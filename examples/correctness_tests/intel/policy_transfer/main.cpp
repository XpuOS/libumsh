#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/opencl.hpp>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>

#include <common/abseil_wrapper.hpp>
#include <umsh/core/accessor.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/compiler.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>
#include <umsh/core/backends/intel/ocl/error.hpp>
#include <umsh/core/core.hpp>
#include <umsh/log/log.hpp>

using namespace umsh;
using namespace umsh::core;
using namespace umsh::backends::intel;

extern char** environ;

ABSL_FLAG(std::string, direction, "cpu_to_gpu",
          "Transfer direction: cpu_to_gpu or gpu_to_cpu");
ABSL_FLAG(std::string, write_type, "Normal",
          "Writer policy: Normal, Bypass, FlushFine, FlushCoarse, "
          "FlushThread, or FlushBlock (processor dependent)");
ABSL_FLAG(std::string, read_type, "Bypass",
          "Reader policy: Normal, Bypass, InvalFine, InvalCoarse, "
          "InvalThread, or InvalBlock (processor dependent)");
ABSL_FLAG(std::string, cpu_cache, "WriteBack",
          "CPU mapping policy: WriteBack or Uncached");
ABSL_FLAG(std::string, gpu_cache, "RuntimeDefault",
          "GPU PTE cache policy; Intel supports RuntimeDefault only");
ABSL_FLAG(std::string, gpu_coherency, "OneWayCC",
          "GPU backing policy; only OneWayCC (legacy Coherent/CC alias) has a "
          "same-backing Intel implementation");
ABSL_FLAG(uint64_t, bytes, 64 * 1024, "Data-plane bytes (multiple of 8)");
ABSL_FLAG(uint32_t, rounds, 8, "Transfers performed by one persistent kernel");
ABSL_FLAG(uint64_t, seed, 0x6a09e667f3bcc909ULL,
          "Deterministic payload seed");
ABSL_FLAG(uint32_t, max_read_attempts, 4,
          "Consumer snapshots in the first adaptive attempt");
ABSL_FLAG(uint64_t, read_backoff_iterations, 256,
          "Initial pause iterations between mismatching snapshots");
ABSL_FLAG(uint32_t, attempts, 4,
          "Adaptive attempts before a final failure or inconclusive verdict");
ABSL_FLAG(uint32_t, confirm_failures, 3,
          "Consecutive tail mismatches required for FAIL_STABLE after all "
          "adaptive attempts");
ABSL_FLAG(uint64_t, timeout_ms, 1000,
          "Initial host timeout for each handshake phase");
ABSL_FLAG(double, timeout_scale, 2.0,
          "Per-attempt multiplier for timeouts and retry budgets");
ABSL_FLAG(uint64_t, gpu_spin_iterations, 2000000,
          "Initial bounded GPU polling iterations per handshake phase");
ABSL_FLAG(bool, allow_unsupported_concurrent, true,
          "Deprecated compatibility flag; shared-USM capability bits are "
          "always advisory for this hardware-observation test");
ABSL_FLAG(bool, list_policies, false,
          "Print the machine-readable policy manifest and exit");
ABSL_FLAG(int, device, 0, "Intel GPU index");
ABSL_FLAG(std::string, kernel_dir, "",
          "Directory containing kernel.cl and generated gpu.cl; by default "
          "search the executable directory, installed resource directory, "
          "and working directory");
ABSL_FLAG(std::string, log_dir, "./logs", "Log directory");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr");

namespace {

constexpr size_t kControlStrideWords = 16;
constexpr size_t kControlCpuStart = 0 * kControlStrideWords;
constexpr size_t kControlCpuWriterIssued = 1 * kControlStrideWords;
constexpr size_t kControlCpuAck = 2 * kControlStrideWords;
constexpr size_t kControlCpuAbort = 3 * kControlStrideWords;
constexpr size_t kControlGpuReady = 4 * kControlStrideWords;
constexpr size_t kControlGpuWriterIssued = 5 * kControlStrideWords;
constexpr size_t kControlGpuVerdictEpoch = 6 * kControlStrideWords;
constexpr size_t kControlGpuVerdictOutcome = kControlGpuVerdictEpoch + 1;
constexpr size_t kControlGpuHeartbeat = 7 * kControlStrideWords;
constexpr size_t kControlGpuStatus = 8 * kControlStrideWords;
constexpr size_t kControlWords = 10 * kControlStrideWords;

constexpr uint32_t kGpuStatusDone = 2;
constexpr uint32_t kGpuStatusAborted = 3;
constexpr uint32_t kGpuStatusWaitStartTimeout = 4;
constexpr uint32_t kGpuStatusWaitAckTimeout = 5;
constexpr uint32_t kGpuStatusDataMismatch = 6;
constexpr uint32_t kGpuStatusPrimeMismatch = 7;
constexpr uint32_t kGpuStatusWaitWriterIssuedTimeout = 8;
constexpr size_t kResultWords = 8;
constexpr size_t kResultPrimeBadCount = 6;
constexpr size_t kResultWriterIssuedObserved = 7;
constexpr uint64_t kOutcomeFail = 0;
constexpr uint64_t kOutcomePassImmediate = 1;
constexpr uint64_t kOutcomePassConverged = 2;
constexpr size_t kMinimumUserptrBackingBytes = 64 * 1024;

constexpr int kExitPass = 0;
constexpr int kExitDataFailure = 1;
constexpr int kExitSkip = 2;
constexpr int kExitError = 3;
#if defined(__UMSH_GPU_INTEL_LNL)
constexpr const char* kBuildGpuArch = "LNL";
constexpr const char* kKernelBuildOptions =
    "-I._-D__UMSH_GPU_INTEL_-DARCH_INTEL_LNL";
constexpr const char* kKernelSourceMode = "GeneratedFullIntelLSC";
constexpr const char* kOpenClCStandard = "runtime_default";
constexpr const char* kControlProtocol =
    "hybrid_host_flush_lsc_uc_atomic";
constexpr const char* kControlAccessImpl =
    "LSC_L1UC_L3UC_LoadStore+GPUGlobalMemFence+HostAtomic32LineFlush";
constexpr const char* kControlVerdictImpl =
    "GpuLSC32OutcomeWeakThenEpochFenced";
constexpr const char* kControlCapabilityGate =
    "USM_ACCESS+CONTROL_LSC_BUILD+LIVE_HANDSHAKE";
constexpr bool kControlUsesLsc = true;
constexpr bool kControlUsesSystemAtomic = false;
constexpr bool kControlBuildSupported = true;
constexpr bool kGpuNormalSupported = true;
constexpr bool kGpuBypassSupported = true;
constexpr bool kGpuWriteFlushSupported = true;
constexpr bool kGpuReadInvalSupported = true;
constexpr const char* kGpuWriteFlushImpl =
    "IGC2.18.5_EvictToMemory_UGM_SYSREL_EVICT";
constexpr const char* kGpuReadInvalImpl =
    "RAW_LSC_UGM_TILE_INVALIDATE";
#elif defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL)
#if defined(__UMSH_GPU_INTEL_ARL)
constexpr const char* kBuildGpuArch = "ARL";
constexpr const char* kKernelBuildOptions =
    "-I._-D__UMSH_GPU_INTEL_-DARCH_INTEL_ARL";
#else
constexpr const char* kBuildGpuArch = "MTL";
constexpr const char* kKernelBuildOptions =
    "-I._-D__UMSH_GPU_INTEL_-DARCH_INTEL_MTL";
#endif
constexpr const char* kKernelSourceMode = "GeneratedFullIntelLSC";
constexpr const char* kOpenClCStandard = "runtime_default";
constexpr const char* kControlProtocol =
    "hybrid_host_flush_lsc_uc_atomic";
constexpr const char* kControlAccessImpl =
    "LSC_L1UC_L3UC_LoadStore+GPUGlobalMemFence+HostAtomic32LineFlush";
constexpr const char* kControlVerdictImpl =
    "GpuLSC32OutcomeWeakThenEpochFenced";
constexpr const char* kControlCapabilityGate =
    "USM_ACCESS+CONTROL_LSC_BUILD+LIVE_HANDSHAKE";
constexpr bool kControlUsesLsc = true;
constexpr bool kControlUsesSystemAtomic = false;
constexpr bool kControlBuildSupported = true;
constexpr bool kGpuNormalSupported = true;
constexpr bool kGpuBypassSupported = true;
constexpr bool kGpuWriteFlushSupported = true;
constexpr bool kGpuReadInvalSupported = true;
constexpr const char* kGpuWriteFlushImpl =
    "RAW_LSC_UGM_TILE_EVICT_THEN_TILE_FLUSHL3";
constexpr const char* kGpuReadInvalImpl =
    "RAW_LSC_UGM_TILE_INVALIDATE";
#elif defined(__UMSH_GPU_INTEL_RPL)
constexpr const char* kBuildGpuArch = "RPL";
constexpr const char* kKernelBuildOptions =
    "-I._-D__UMSH_GPU_INTEL_-DARCH_INTEL_RPL_-cl-std=CL2.0";
constexpr const char* kKernelSourceMode = "RPLMinimalSystemScopeAtomic32";
constexpr const char* kOpenClCStandard = "CL2.0";
constexpr const char* kControlProtocol =
    "rpl_system_scope_atomic_host_line_flush";
constexpr const char* kControlAccessImpl =
    "OpenCLC20Atomic32AllSVMDevices+HostAtomic32LineFlush";
constexpr const char* kControlVerdictImpl =
    "Atomic32OutcomeRelaxedThenEpochReleaseAcquire";
constexpr const char* kControlCapabilityGate =
    "USM_ACCESS+CONTROL_SYSTEM_ATOMIC_BUILD+LIVE_HANDSHAKE";
constexpr bool kControlUsesLsc = false;
constexpr bool kControlUsesSystemAtomic = true;
constexpr bool kControlBuildSupported = true;
constexpr bool kGpuNormalSupported = true;
constexpr bool kGpuBypassSupported = false;
constexpr bool kGpuWriteFlushSupported = false;
constexpr bool kGpuReadInvalSupported = false;
constexpr const char* kGpuWriteFlushImpl = "none";
constexpr const char* kGpuReadInvalImpl = "none";
#else
constexpr const char* kBuildGpuArch = "UNSUPPORTED";
constexpr const char* kKernelBuildOptions = "-I._unsupported_arch";
constexpr const char* kKernelSourceMode = "none";
constexpr const char* kOpenClCStandard = "unsupported";
constexpr const char* kControlProtocol = "none";
constexpr const char* kControlAccessImpl = "none";
constexpr const char* kControlVerdictImpl = "none";
constexpr const char* kControlCapabilityGate = "none";
constexpr bool kControlUsesLsc = false;
constexpr bool kControlUsesSystemAtomic = false;
constexpr bool kControlBuildSupported = false;
constexpr bool kGpuNormalSupported = false;
constexpr bool kGpuBypassSupported = false;
constexpr bool kGpuWriteFlushSupported = false;
constexpr bool kGpuReadInvalSupported = false;
constexpr const char* kGpuWriteFlushImpl = "none";
constexpr const char* kGpuReadInvalImpl = "none";
#endif
constexpr bool gpu_device_matches_build_arch(cl_uint device_id) {
#if defined(__UMSH_GPU_INTEL_LNL)
    switch (device_id) {
        case 0x64a0:
        case 0x6420:
        case 0x64b0:
            return true;
        default:
            return false;
    }
#elif defined(__UMSH_GPU_INTEL_ARL)
    switch (device_id) {
        case 0x7d67:
        case 0x7d41:
        case 0x7d51:
        case 0x7dd1:
            return true;
        default:
            return false;
    }
#elif defined(__UMSH_GPU_INTEL_MTL)
    switch (device_id) {
        case 0x7d40:
        case 0x7d45:
        case 0x7d55:
        case 0x7dd5:
            return true;
        default:
            return false;
    }
#elif defined(__UMSH_GPU_INTEL_RPL)
    // The current RPL test host pairs its Raptor Lake CPU with ADL-S GT1.
    // Add further validated integrated device IDs during platform onboarding.
    return device_id == 0x4680;
#else
    (void)device_id;
    return false;
#endif
}

enum class Direction { CpuToGpu, GpuToCpu };

enum class AttemptKind {
    PassImmediate,
    PassConverged,
    DataMismatch,
    Timeout,
    Inconclusive,
    InfrastructureError,
    Hung,
};

struct CpuPolicy {
    access::AccessMethod method = access::AccessMethod::Alone;
    access::FlushScope scope = access::FlushScope::None;
    binding::CpuCachePolicy cache = binding::CpuCachePolicy::WriteBack;
    std::string name;
};

struct GpuPolicy {
    access::AccessMethod method = access::AccessMethod::Alone;
    access::GPUFlushScope scope = access::GPUFlushScope::None;
    std::string name;
};

struct VerifyResult {
    size_t bad_count = 0;
    size_t old_count = 0;
    size_t first_bad = 0;
    uint64_t first_observed = 0;

    [[nodiscard]] bool exact() const { return bad_count == 0; }

    [[nodiscard]] std::string classification(size_t words) const {
        if (exact()) return "exact";
        if (old_count == words) return "stale";
        if (old_count == bad_count) return "torn";
        return "corrupt";
    }
};

struct AttemptResult {
    AttemptKind kind = AttemptKind::InfrastructureError;
    std::string reason;
    uint32_t completed_rounds = 0;
    uint32_t round = 0;
    uint32_t read_attempts = 0;
    uint32_t post_issue_attempts = 0;
    bool writer_issued_observed = false;
    VerifyResult mismatch;

    AttemptResult() = default;
    AttemptResult(AttemptKind kind_value, std::string reason_value,
                  uint32_t completed_rounds_value = 0,
                  uint32_t round_value = 0)
        : kind(kind_value),
          reason(std::move(reason_value)),
          completed_rounds(completed_rounds_value),
          round(round_value) {}
};

struct MismatchSignature {
    std::string classification;
    size_t bad_count = 0;
    size_t old_count = 0;
    size_t first_bad = 0;

    bool operator==(const MismatchSignature&) const = default;
};

struct RuntimeConfig {
    Direction direction;
    CpuPolicy cpu;
    GpuPolicy gpu;
    binding::Coherency requested_coherency = binding::Coherency::OneWayCC;
    size_t bytes;
    size_t backing_bytes;
    uint32_t rounds;
    uint64_t seed;
    std::string write_name = "none";
    std::string read_name = "none";
    std::string write_implementation_id = "none";
    std::string read_implementation_id = "none";
    std::string implementation_id = "none";
    std::string platform_name = "unknown";
    std::string device_name = "unknown";
    std::string driver_version = "unknown";
    std::string usm_caps_query = "not_queried";
    bool control_kernel_compiled = false;
    std::string control_live_handshake = "not_run";
    std::string kernel_source = "unresolved";
    std::string kernel_directory = "unresolved";
    uint64_t kernel_fnv1a64 = 0;
    uint64_t gpu_header_fnv1a64 = 0;
    cl_device_pci_bus_info_khr pci{};
    bool pci_valid = false;
    cl_uint gpu_device_id = 0;
    bool gpu_device_id_valid = false;
};

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class UnsupportedConfig : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class SharedUsmAllocation {
public:
    SharedUsmAllocation(ocl::Context& context, size_t bytes, size_t alignment)
        : context_(context) {
        cl_int error = CL_SUCCESS;
        ptr_ = context_.clSharedMemAllocINTEL(nullptr, bytes,
                                             static_cast<cl_uint>(alignment),
                                             &error);
        if (error != CL_SUCCESS || ptr_ == nullptr) {
            throw std::runtime_error(
                "control_shared_usm_allocation_failed:" +
                ocl::cl_get_error_string(error));
        }
    }

    ~SharedUsmAllocation() {
        if (ptr_ != nullptr) {
            context_.clMemFreeINTEL(ptr_);
        }
    }

    SharedUsmAllocation(const SharedUsmAllocation&) = delete;
    SharedUsmAllocation& operator=(const SharedUsmAllocation&) = delete;

    [[nodiscard]] void* get() const { return ptr_; }

    // A process-level _Exit follows. Do not free storage an in-flight kernel
    // may still dereference while unwinding back to main.
    void abandon() { ptr_ = nullptr; }

private:
    ocl::Context& context_;
    void* ptr_ = nullptr;
};

class RetainedMemObjectPin {
public:
    explicit RetainedMemObjectPin(cl_mem object) : object_(object) {}

    ~RetainedMemObjectPin() {
        if (object_ != nullptr) clReleaseMemObject(object_);
    }

    RetainedMemObjectPin(const RetainedMemObjectPin&) = delete;
    RetainedMemObjectPin& operator=(const RetainedMemObjectPin&) = delete;

    // A process-level _Exit follows. Keep the retained reference alive when
    // an in-flight kernel may still write the object.
    void abandon() { object_ = nullptr; }

private:
    cl_mem object_ = nullptr;
};

std::string normalize(std::string value) {
    std::string result;
    result.reserve(value.size());
    for (unsigned char ch : value) {
        if (std::isalnum(ch)) {
            result.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return result;
}

std::string token(std::string value) {
    for (char& ch : value) {
        if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' ||
              ch == '-' || ch == '.')) {
            ch = '_';
        }
    }
    return value.empty() ? "none" : value;
}

std::string joined_implementation_id(const std::string& write_id,
                                     const std::string& read_id) {
    return write_id + "__to__" + read_id;
}

std::string requested_gpu_coherency_name() {
    const std::string value = normalize(absl::GetFlag(FLAGS_gpu_coherency));
    if (value == "onewaycc" || value == "oneway" || value == "coherent" ||
        value == "cc") {
        return "OneWayCC";
    }
    return token(absl::GetFlag(FLAGS_gpu_coherency));
}

int print_requested_result(const std::string& status, int exit_code,
                           const std::string& reason) {
    std::cout << "RESULT status=" << status
              << " transfer=unknown backend=Intel"
              << " matrix_kind=canonical result_scope=CANONICAL"
              << " boundary=IntraKernel control_protocol="
              << kControlProtocol
              << " implementation_id=unresolved"
              << " write_implementation_id=unresolved"
              << " read_implementation_id=unresolved"
              << " direction=" << token(absl::GetFlag(FLAGS_direction))
              << " write_type=" << token(absl::GetFlag(FLAGS_write_type))
              << " read_type=" << token(absl::GetFlag(FLAGS_read_type))
              << " cpu_cache=" << token(absl::GetFlag(FLAGS_cpu_cache))
              << " gpu_cache=" << token(absl::GetFlag(FLAGS_gpu_cache))
              << " gpu_coherency_requested="
              << requested_gpu_coherency_name()
              << " gpu_coherency=" << requested_gpu_coherency_name()
              << " data_backing=UserptrUSM page_size=Default"
              << " bytes=" << absl::GetFlag(FLAGS_bytes)
              << " rounds=" << absl::GetFlag(FLAGS_rounds)
              << " seed=0x" << std::hex << absl::GetFlag(FLAGS_seed)
              << std::dec
              << " verdict_scope=persistent_kernel_before_ack"
              << " writer_issued_observed=no post_issue_attempts=0"
              << " reason=" << token(reason) << '\n'
              << std::flush;
    return exit_code;
}

void print_policy_manifest() {
    const auto support = [](bool value) { return value ? "1" : "0"; };
    const bool normal_gpu = kGpuNormalSupported;
    const bool bypass_gpu = kGpuBypassSupported;
    const bool flush_gpu = kGpuWriteFlushSupported;
    const bool inval_gpu = kGpuReadInvalSupported;

    std::cout
        << "MANIFEST backend=Intel build_gpu_arch=" << kBuildGpuArch
        << " control_supported=" << support(kControlBuildSupported)
        << " control_backing=CoherentSharedUSM"
        << " control_protocol=" << kControlProtocol
        << " control_access_impl=" << kControlAccessImpl
        << " control_verdict_impl=" << kControlVerdictImpl
        << " control_capability_gate=" << kControlCapabilityGate
        << " concurrent_capability_gate=ignored"
        << " control_lsc_compile_gate="
        << (kControlUsesLsc ? "kernel_build" : "not_applicable")
        << " control_system_atomic_compile_gate="
        << (kControlUsesSystemAtomic ? "kernel_build" : "not_applicable")
        << " control_lsc_runtime_gate="
        << (kControlUsesLsc ? "live_persistent_handshake" : "not_applicable")
        << " control_system_atomic_runtime_gate="
        << (kControlUsesSystemAtomic ? "live_persistent_handshake"
                                     : "not_applicable")
        << " control_negative_control=NormalNormalMustNotBeForcedPass"
        << " kernel_source_mode=" << kKernelSourceMode
        << " kernel_build_options=" << kKernelBuildOptions
        << " opencl_c_standard=" << kOpenClCStandard
        << '\n'
        << "POLICY backend=Intel axis=cpu_write name=Normal supported=1 "
           "implementation_id=intel.cpu.write.alone\n"
        << "POLICY backend=Intel axis=cpu_write name=FlushFine supported=1 "
           "implementation_id=intel.cpu.clflushopt.flush.fine\n"
        << "POLICY backend=Intel axis=cpu_write name=FlushCoarse supported=1 "
           "implementation_id=intel.cpu.wbinvd.flush.coarse "
           "requirement=writable_wbinvd_device\n"
        << "POLICY backend=Intel axis=cpu_write name=Bypass supported=0 "
           "implementation_id=none "
           "reason=cpu_bypass_requires_registered_DMA\n"
        << "POLICY backend=Intel axis=cpu_read name=Normal supported=1 "
           "implementation_id=intel.cpu.read.alone\n"
        << "POLICY backend=Intel axis=cpu_read name=InvalFine supported=1 "
           "implementation_id=intel.cpu.clflushopt.invalidate.fine\n"
        << "POLICY backend=Intel axis=cpu_read name=InvalCoarse supported=1 "
           "implementation_id=intel.cpu.wbinvd.invalidate.coarse "
           "requirement=writable_wbinvd_device\n"
        << "POLICY backend=Intel axis=cpu_read name=Bypass supported=0 "
           "implementation_id=none "
           "reason=cpu_bypass_requires_registered_DMA\n"
        << "POLICY backend=Intel axis=gpu_read name=Normal supported="
        << support(normal_gpu)
        << " implementation_id=intel.gpu.read.alone\n"
        << "POLICY backend=Intel axis=gpu_read name=Bypass supported="
        << support(bypass_gpu)
        << " implementation_id=intel.gpu.lsc.load.l1uc_l3uc\n"
        << "POLICY backend=Intel axis=gpu_read name=InvalThread supported="
        << support(inval_gpu)
        << " implementation_id=intel.gpu.lsc.invalidate.thread\n"
        << "POLICY backend=Intel axis=gpu_read name=InvalBlock supported=0 "
           "implementation_id=intel.gpu.lsc.invalidate.block "
           "reason=multi_work_item_correctness_harness_not_implemented\n"
        << "POLICY backend=Intel axis=gpu_read name=L1L2 supported=0 "
           "reason=CUDA_PTX_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_read name=L2Only supported=0 "
           "reason=CUDA_PTX_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_read name=Volatile supported=0 "
           "reason=CUDA_PTX_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_write name=Normal supported="
        << support(normal_gpu)
        << " implementation_id=intel.gpu.write.alone\n"
        << "POLICY backend=Intel axis=gpu_write name=Bypass supported="
        << support(bypass_gpu)
        << " implementation_id=intel.gpu.lsc.store.l1uc_l3uc\n"
        << "POLICY backend=Intel axis=gpu_write name=FlushThread supported="
        << support(flush_gpu)
        << " implementation_id=intel.gpu.lsc.evict_to_memory.thread\n"
        << "POLICY backend=Intel axis=gpu_write name=FlushBlock supported=0 "
           "implementation_id=intel.gpu.lsc.evict_to_memory.block "
           "reason=multi_work_item_correctness_harness_not_implemented\n"
        << "POLICY backend=Intel axis=gpu_write name=L2Only supported=0 "
           "reason=CUDA_PTX_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_write name=WriteThrough supported=0 "
           "reason=CUDA_PTX_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_write name=NormalFence supported=0 "
           "reason=CUDA_system_fence_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_write name=L2OnlyFence supported=0 "
           "reason=CUDA_system_fence_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_write name=WriteThroughFence "
           "supported=0 reason=CUDA_system_fence_policy_not_implemented_by_Intel\n"
        << "POLICY backend=Intel axis=gpu_pte_coherency name=RuntimeDefault "
           "supported=1 implementation=runtime_resolves_OneWayCC\n"
        << "POLICY backend=Intel axis=gpu_pte_coherency name=OneWayCC "
           "supported=1 implementation=UserptrUSM\n"
        << "POLICY backend=Intel axis=gpu_pte_coherency name=TwoWayCC "
           "supported=0 reason=Intel_two_way_CC_bind_not_implemented\n"
        << "POLICY backend=Intel axis=gpu_pte_coherency name=NoCC "
           "supported=0 reason=no_same_backing_implementation\n"
        << "POLICY backend=Intel axis=gpu_pte_cache name=RuntimeDefault "
           "supported=1 implementation=runtime_selected\n"
        << "POLICY backend=Intel axis=gpu_pte_cache name=Cached supported=0 "
           "reason=Intel_GPU_PTE_cache_selection_not_implemented\n"
        << "POLICY backend=Intel axis=gpu_pte_cache name=Uncached supported=0 "
           "reason=Intel_GPU_PTE_cache_selection_not_implemented\n";
}

struct KernelLocation {
    std::filesystem::path directory;
    std::string source;
};

bool contains_kernel_resources(const std::filesystem::path& directory) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(directory / "kernel.cl", error) ||
        error) {
        return false;
    }
    error.clear();
    return std::filesystem::is_regular_file(directory / "gpu.cl", error) &&
           !error;
}

std::filesystem::path normalized_path(std::filesystem::path path) {
    std::error_code error;
    auto normalized = std::filesystem::weakly_canonical(path, error);
    return error ? std::move(path) : std::move(normalized);
}

std::optional<KernelLocation> resolve_kernel_location() {
    const std::string requested = absl::GetFlag(FLAGS_kernel_dir);
    if (!requested.empty()) {
        auto directory = normalized_path(requested);
        if (!contains_kernel_resources(directory)) return std::nullopt;
        return KernelLocation{std::move(directory), "Explicit"};
    }

    std::error_code error;
    const auto executable =
        std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) {
        auto executable_directory = normalized_path(executable.parent_path());
        if (contains_kernel_resources(executable_directory)) {
            return KernelLocation{std::move(executable_directory),
                                  "ExecutableDirectory"};
        }
        auto installed_directory = normalized_path(
            executable_directory.parent_path() / "share" / "umsh" /
            "correctness_intel_policy_transfer");
        if (contains_kernel_resources(installed_directory)) {
            return KernelLocation{std::move(installed_directory), "Installed"};
        }
    }

    error.clear();
    auto working_directory = std::filesystem::current_path(error);
    if (!error && contains_kernel_resources(working_directory)) {
        return KernelLocation{normalized_path(std::move(working_directory)),
                              "WorkingDirectory"};
    }
    return std::nullopt;
}

std::optional<std::string> read_text_file(
    const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return std::nullopt;
    std::ostringstream contents;
    contents << file.rdbuf();
    if (file.bad()) return std::nullopt;
    return contents.str();
}

uint64_t fnv1a64(const std::string& value) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

bool probe_wbinvd(std::string& reason) {
    int fd;
    do {
        fd = ::open("/dev/wbinvd_dev", O_WRONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        reason = "wbinvd_probe_open_errno_" + std::to_string(errno);
        return false;
    }

    const char trigger = 1;
    ssize_t written;
    do {
        written = ::write(fd, &trigger, sizeof(trigger));
    } while (written < 0 && errno == EINTR);
    const int write_errno = errno;
    ::close(fd);

    if (written < 0) {
        reason = "wbinvd_probe_write_errno_" + std::to_string(write_errno);
        return false;
    }
    if (written != static_cast<ssize_t>(sizeof(trigger))) {
        reason = "wbinvd_probe_short_write_" + std::to_string(written);
        return false;
    }
    return true;
}

std::string compiler_override_environment() {
    for (char** variable = environ;
         variable != nullptr && *variable != nullptr; ++variable) {
        const char* entry = *variable;
        const char* separator = std::strchr(entry, '=');
        if (separator == nullptr || separator[1] == '\0') continue;

        const size_t name_size = static_cast<size_t>(separator - entry);
        const bool is_igc =
            name_size >= 4 && std::strncmp(entry, "IGC_", 4) == 0;
        const bool is_visa =
            name_size == 12 && std::strncmp(entry, "VISA_OPTIONS", 12) == 0;
        const bool enables_neo_debug_keys =
            name_size == 16 &&
            std::strncmp(entry, "NEOReadDebugKeys", 16) == 0 &&
            std::strcmp(separator + 1, "0") != 0;
        const bool is_neo_ocl =
            name_size >= 8 && std::strncmp(entry, "NEO_OCL_", 8) == 0;
        const bool is_neo_inject =
            name_size >= 10 && std::strncmp(entry, "NEO_Inject", 10) == 0;
        if (is_igc || is_visa || enables_neo_debug_keys || is_neo_ocl ||
            is_neo_inject) {
            return std::string(entry, name_size);
        }
    }
    return {};
}

Direction parse_direction(const std::string& value) {
    const auto key = normalize(value);
    if (key == "cputogpu") return Direction::CpuToGpu;
    if (key == "gputocpu") return Direction::GpuToCpu;
    throw ConfigError("direction must be cpu_to_gpu or gpu_to_cpu");
}

binding::CpuCachePolicy parse_cpu_cache(const std::string& value) {
    const auto key = normalize(value);
    if (key == "writeback" || key == "wb") {
        return binding::CpuCachePolicy::WriteBack;
    }
    if (key == "uncached" || key == "uc") {
        return binding::CpuCachePolicy::Uncached;
    }
    throw ConfigError("cpu_cache must be WriteBack or Uncached");
}

CpuPolicy parse_cpu_write_policy(const std::string& value,
                                 binding::CpuCachePolicy requested_cache) {
    const auto key = normalize(value);
    if (key == "normal" || key == "alone" || key == "alonewriteback") {
        return {access::AccessMethod::Alone, access::FlushScope::None,
                key == "alonewriteback" ? binding::CpuCachePolicy::WriteBack
                                         : requested_cache,
                "Normal"};
    }
    if (key == "aloneuncached") {
        return {access::AccessMethod::Alone, access::FlushScope::None,
                binding::CpuCachePolicy::Uncached, "Normal"};
    }
    if (key == "bypass") {
        throw UnsupportedConfig(
            "CPU_WriteBypass_requires_registered_DMA;"
            "Uncached_plus_ordinary_store_is_WriteAlone");
    }
    if (key == "flushfine") {
        if (requested_cache != binding::CpuCachePolicy::WriteBack) {
            throw UnsupportedConfig(
                "FlushFine_requires_cpu_cache_WriteBack");
        }
        return {access::AccessMethod::Flush, access::FlushScope::FlushFine,
                requested_cache, "FlushFine"};
    }
    if (key == "flushcoarse") {
        if (requested_cache != binding::CpuCachePolicy::WriteBack) {
            throw UnsupportedConfig(
                "FlushCoarse_requires_cpu_cache_WriteBack");
        }
        return {access::AccessMethod::Flush, access::FlushScope::FlushCoarse,
                requested_cache, "FlushCoarse"};
    }
    throw ConfigError(
        "CPU write_type must be Normal, FlushFine, or FlushCoarse; "
        "CPU Bypass has no registered DMA implementation");
}

CpuPolicy parse_cpu_read_policy(const std::string& value,
                                binding::CpuCachePolicy requested_cache) {
    const auto key = normalize(value);
    if (key == "normal" || key == "alone" || key == "alonewriteback") {
        return {access::AccessMethod::Alone, access::FlushScope::None,
                key == "alonewriteback" ? binding::CpuCachePolicy::WriteBack
                                         : requested_cache,
                "Normal"};
    }
    if (key == "aloneuncached") {
        return {access::AccessMethod::Alone, access::FlushScope::None,
                binding::CpuCachePolicy::Uncached, "Normal"};
    }
    if (key == "bypass") {
        throw UnsupportedConfig(
            "CPU_ReadBypass_requires_registered_DMA;"
            "Uncached_plus_ordinary_load_is_ReadAlone");
    }
    if (key == "invalfine" || key == "flushfine") {
        if (requested_cache != binding::CpuCachePolicy::WriteBack) {
            throw UnsupportedConfig(
                "InvalFine_requires_cpu_cache_WriteBack");
        }
        return {access::AccessMethod::Flush, access::FlushScope::FlushFine,
                requested_cache, "InvalFine"};
    }
    if (key == "invalcoarse" || key == "flushcoarse") {
        if (requested_cache != binding::CpuCachePolicy::WriteBack) {
            throw UnsupportedConfig(
                "InvalCoarse_requires_cpu_cache_WriteBack");
        }
        return {access::AccessMethod::Flush, access::FlushScope::FlushCoarse,
                requested_cache, "InvalCoarse"};
    }
    throw ConfigError(
        "CPU read_type must be Normal, InvalFine, or InvalCoarse; "
        "CPU Bypass has no registered DMA implementation");
}

GpuPolicy parse_gpu_write_policy(const std::string& value) {
    const auto key = normalize(value);
    if (key == "normal" || key == "base" || key == "cc" ||
        key == "basecc") {
        return {access::AccessMethod::Alone, access::GPUFlushScope::None,
                "Normal"};
    }
    if (key == "bypass" || key == "bypasscc") {
        return {access::AccessMethod::Bypass, access::GPUFlushScope::None,
                "Bypass"};
    }
    if (key == "flushthread" || key == "instflushthread") {
        return {access::AccessMethod::Flush, access::GPUFlushScope::Thread,
                "FlushThread"};
    }
    if (key == "flushblock" || key == "instflushblock") {
        return {access::AccessMethod::Flush, access::GPUFlushScope::Block,
                "FlushBlock"};
    }
    if (key == "l2only" || key == "writethrough" ||
        key == "normalfence" || key == "l2onlyfence" ||
        key == "writethroughfence") {
        throw UnsupportedConfig(
            "CUDA_GPU_write_policy_not_implemented_by_Intel:" + key);
    }
    throw ConfigError(
        "GPU write_type must be Normal, Bypass, FlushThread, or FlushBlock");
}

GpuPolicy parse_gpu_read_policy(const std::string& value) {
    const auto key = normalize(value);
    if (key == "normal" || key == "base" || key == "cc" ||
        key == "basecc") {
        return {access::AccessMethod::Alone, access::GPUFlushScope::None,
                "Normal"};
    }
    if (key == "bypass" || key == "bypasscc") {
        return {access::AccessMethod::Bypass, access::GPUFlushScope::None,
                "Bypass"};
    }
    if (key == "invalthread" || key == "instflushthread") {
        return {access::AccessMethod::Flush, access::GPUFlushScope::Thread,
                "InvalThread"};
    }
    if (key == "invalblock" || key == "instflushblock") {
        return {access::AccessMethod::Flush, access::GPUFlushScope::Block,
                "InvalBlock"};
    }
    if (key == "l1l2" || key == "l2only" || key == "volatile") {
        throw UnsupportedConfig(
            "CUDA_GPU_read_policy_not_implemented_by_Intel:" + key);
    }
    throw ConfigError(
        "GPU read_type must be Normal, Bypass, InvalThread, or InvalBlock");
}

RuntimeConfig parse_config() {
    RuntimeConfig config;
    config.direction = parse_direction(absl::GetFlag(FLAGS_direction));
    if (absl::GetFlag(FLAGS_gpu_cache) != "RuntimeDefault") {
        throw ConfigError("gpu_cache must be RuntimeDefault");
    }
    const auto requested_cache =
        parse_cpu_cache(absl::GetFlag(FLAGS_cpu_cache));
    if (config.direction == Direction::CpuToGpu) {
        config.cpu = parse_cpu_write_policy(
            absl::GetFlag(FLAGS_write_type), requested_cache);
        config.gpu = parse_gpu_read_policy(absl::GetFlag(FLAGS_read_type));
    } else {
        config.gpu = parse_gpu_write_policy(absl::GetFlag(FLAGS_write_type));
        config.cpu = parse_cpu_read_policy(
            absl::GetFlag(FLAGS_read_type), requested_cache);
    }
    if (config.direction == Direction::CpuToGpu) {
        config.write_name =
            config.cpu.name == "Normal" ? "Alone" : "ThenFlush";
        config.write_implementation_id =
            config.cpu.name == "Normal"
                ? "intel.cpu.write.alone"
                : config.cpu.scope == access::FlushScope::FlushCoarse
                      ? "intel.cpu.wbinvd.flush.coarse"
                      : "intel.cpu.clflushopt.flush.fine";
        config.read_name = config.gpu.name == "Normal"
                               ? "Alone"
                               : config.gpu.name == "Bypass" ? "Bypass"
                                                              : "AfterInvalidate";
        config.read_implementation_id =
            config.gpu.name == "Normal"
                ? "intel.gpu.read.alone"
                : config.gpu.name == "Bypass"
                      ? "intel.gpu.lsc.load.l1uc_l3uc"
                      : config.gpu.scope == access::GPUFlushScope::Block
                            ? "intel.gpu.lsc.invalidate.block"
                            : "intel.gpu.lsc.invalidate.thread";
    } else {
        config.write_name = config.gpu.name == "Normal"
                                ? "Alone"
                                : config.gpu.name == "Bypass" ? "Bypass"
                                                               : "ThenFlush";
        config.write_implementation_id =
            config.gpu.name == "Normal"
                ? "intel.gpu.write.alone"
                : config.gpu.name == "Bypass"
                      ? "intel.gpu.lsc.store.l1uc_l3uc"
                      : config.gpu.scope == access::GPUFlushScope::Block
                            ? "intel.gpu.lsc.evict_to_memory.block"
                            : "intel.gpu.lsc.evict_to_memory.thread";
        config.read_name =
            config.cpu.name == "Normal" ? "Alone" : "AfterInvalidate";
        config.read_implementation_id =
            config.cpu.name == "Normal"
                ? "intel.cpu.read.alone"
                : config.cpu.scope == access::FlushScope::FlushCoarse
                      ? "intel.cpu.wbinvd.invalidate.coarse"
                      : "intel.cpu.clflushopt.invalidate.fine";
    }
    config.implementation_id = joined_implementation_id(
        config.write_implementation_id, config.read_implementation_id);
    config.bytes = static_cast<size_t>(absl::GetFlag(FLAGS_bytes));
    config.backing_bytes =
        std::max(config.bytes, kMinimumUserptrBackingBytes);
    config.rounds = absl::GetFlag(FLAGS_rounds);
    config.seed = absl::GetFlag(FLAGS_seed);

    if (config.bytes == 0 || config.bytes % sizeof(uint64_t) != 0) {
        throw ConfigError("bytes must be a non-zero multiple of 8");
    }
    if (config.rounds == 0) throw ConfigError("rounds must be non-zero");
    if (absl::GetFlag(FLAGS_attempts) == 0) {
        throw ConfigError("attempts must be non-zero");
    }
    if (absl::GetFlag(FLAGS_confirm_failures) == 0) {
        throw ConfigError("confirm_failures must be non-zero");
    }
    if (absl::GetFlag(FLAGS_confirm_failures) >
        absl::GetFlag(FLAGS_attempts)) {
        throw ConfigError("confirm_failures cannot exceed attempts");
    }
    if (absl::GetFlag(FLAGS_max_read_attempts) == 0) {
        throw ConfigError("max_read_attempts must be non-zero");
    }
    if (absl::GetFlag(FLAGS_timeout_ms) == 0 ||
        absl::GetFlag(FLAGS_gpu_spin_iterations) == 0) {
        throw ConfigError("timeout_ms and gpu_spin_iterations must be non-zero");
    }
    const double timeout_scale = absl::GetFlag(FLAGS_timeout_scale);
    if (!std::isfinite(timeout_scale) || timeout_scale < 1.0) {
        throw ConfigError("timeout_scale must be finite and at least 1.0");
    }
    const std::string coherency =
        normalize(absl::GetFlag(FLAGS_gpu_coherency));
    if (coherency == "runtimedefault" || coherency == "default") {
        config.requested_coherency = binding::Coherency::RuntimeDefault;
    } else if (coherency == "onewaycc" || coherency == "oneway" ||
               coherency == "coherent" || coherency == "cc") {
        config.requested_coherency = binding::Coherency::OneWayCC;
    } else {
        if (coherency == "nocc" || coherency == "noncoherent" ||
            coherency == "twowaycc" || coherency == "twoway") {
            throw UnsupportedConfig(
                "Intel_same_backing_implements_OneWayCC_only:" + coherency);
        }
        throw ConfigError("gpu_coherency must be RuntimeDefault or OneWayCC");
    }
    return config;
}

std::string direction_name(Direction direction) {
    return direction == Direction::CpuToGpu ? "cpu_to_gpu" : "gpu_to_cpu";
}

std::optional<std::string> resolve_canonical_policies(
    const IntelCore& core, const SharedMemory& memory, RuntimeConfig& config) {
    const policy::CapabilityQuery query{
        .binding = memory.binding.effective,
        .backing = memory.binding.backing,
        .same_backing = memory.binding.same_backing,
        .direction = config.direction == Direction::CpuToGpu
                         ? policy::Direction::CpuToGpu
                         : policy::Direction::GpuToCpu,
        .boundary = policy::Boundary::IntraKernel,
    };
    const policy::WriteOptions write_options{
        .policy = config.write_name == "Alone"
                      ? policy::WritePolicy::Alone
                      : config.write_name == "Bypass"
                            ? policy::WritePolicy::Bypass
                            : policy::WritePolicy::ThenFlush,
        .implementation = {
            .exact = config.write_implementation_id,
        },
    };
    const policy::ReadOptions read_options{
        .policy = config.read_name == "Alone"
                      ? policy::ReadPolicy::Alone
                      : config.read_name == "Bypass"
                            ? policy::ReadPolicy::Bypass
                            : policy::ReadPolicy::AfterInvalidate,
        .implementation = {
            .exact = config.read_implementation_id,
        },
    };

    const auto write_query = core.query_write_policy(query, write_options);
    auto write = core.resolve_write_policy(query, write_options);
    if (!write) {
        return "write_policy_resolve_" + token(write.error().message()) +
               ":" + token(write_query.detail);
    }
    const auto read_query = core.query_read_policy(query, read_options);
    auto read = core.resolve_read_policy(query, read_options);
    if (!read) {
        return "read_policy_resolve_" + token(read.error().message()) + ":" +
               token(read_query.detail);
    }
    if (write->implementation_id != config.write_implementation_id ||
        read->implementation_id != config.read_implementation_id) {
        return "resolved_implementation_id_mismatch";
    }
    config.write_implementation_id = write->implementation_id;
    config.read_implementation_id = read->implementation_id;
    config.implementation_id = joined_implementation_id(
        config.write_implementation_id, config.read_implementation_id);
    return std::nullopt;
}

uint64_t mix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

uint64_t pattern_value(uint64_t seed, uint64_t transfer, size_t index) {
    return mix64(seed ^ (transfer * 0xd6e8feb86659fd93ULL) ^
                 (static_cast<uint64_t>(index) * 0xa0761d6478bd642fULL));
}

uint32_t control_load(uint32_t* control, size_t index) {
    _mm_clflush(control + index);
    _mm_mfence();
    std::atomic_ref<uint32_t> slot(control[index]);
    return slot.load(std::memory_order_acquire);
}

uint32_t control_load_weak(uint32_t* control, size_t index) {
    _mm_clflush(control + index);
    _mm_mfence();
    std::atomic_ref<uint32_t> slot(control[index]);
    return slot.load(std::memory_order_relaxed);
}

void control_store(uint32_t* control, size_t index, uint32_t value) {
    std::atomic_ref<uint32_t> slot(control[index]);
    slot.store(value, std::memory_order_release);
    _mm_clflush(control + index);
    _mm_mfence();
}

__attribute__((target("clflushopt")))
void control_store_weak(uint32_t* control, size_t index, uint32_t value) {
    std::atomic_ref<uint32_t> slot(control[index]);
    slot.store(value, std::memory_order_relaxed);
    // CLFLUSHOPT is ordered with stores to this mailbox line, but without a
    // following fence it does not publish candidate data on other lines.
    _mm_clflushopt(control + index);
}

void reset_control(uint32_t* control) {
    static_assert(std::atomic_ref<uint32_t>::is_always_lock_free,
                  "control mailbox requires lock-free 32-bit host atomics");
    for (size_t i = 0; i < kControlWords; ++i) {
        std::construct_at(control + i, 0U);
    }
    for (size_t i = 0; i < kControlWords; i += kControlStrideWords) {
        _mm_clflush(control + i);
    }
    _mm_mfence();
}

cl_int event_status(const cl::Event& event) {
    cl_int status = CL_QUEUED;
    const cl_int error = clGetEventInfo(event(),
                                        CL_EVENT_COMMAND_EXECUTION_STATUS,
                                        sizeof(status), &status, nullptr);
    return error == CL_SUCCESS ? status : error;
}

bool wait_event(const cl::Event& event, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const cl_int status = event_status(event);
        if (status == CL_COMPLETE) return true;
        if (status < 0) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return event_status(event) == CL_COMPLETE;
}

enum class WaitResult { Reached, KernelExited, Timeout };

WaitResult active_kernel_before_deadline(
    const cl::Event& kernel_event,
    std::chrono::steady_clock::time_point deadline) {
    const cl_int status = event_status(kernel_event);
    if (status == CL_COMPLETE || status < 0) return WaitResult::KernelExited;
    if (std::chrono::steady_clock::now() >= deadline) {
        return WaitResult::Timeout;
    }
    return WaitResult::Reached;
}

WaitResult wait_control_epoch(uint32_t* control, size_t index,
                              uint32_t expected, const cl::Event& kernel_event,
                              std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    uint64_t polls = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        if (control_load(control, index) == expected) return WaitResult::Reached;
        const cl_int status = event_status(kernel_event);
        if (status == CL_COMPLETE || status < 0) return WaitResult::KernelExited;

        ++polls;
        if (polls < 1024) {
            _mm_pause();
        } else if (polls < 8192) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return WaitResult::Timeout;
}

WaitResult wait_gpu_verdict(uint32_t* control, uint32_t epoch,
                           uint32_t& outcome,
                           const cl::Event& kernel_event,
                           std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    uint64_t polls = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const uint32_t observed_epoch =
            control_load(control, kControlGpuVerdictEpoch);
        const uint32_t encoded_outcome =
            control_load_weak(control, kControlGpuVerdictOutcome);
        if (observed_epoch == epoch && encoded_outcome >= 1 &&
            encoded_outcome <= 3) {
            outcome = encoded_outcome - 1;
            return WaitResult::Reached;
        }
        const cl_int status = event_status(kernel_event);
        if (status == CL_COMPLETE || status < 0) {
            return WaitResult::KernelExited;
        }

        ++polls;
        if (polls < 1024) {
            _mm_pause();
        } else if (polls < 8192) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return WaitResult::Timeout;
}

void cpu_write_pattern(MemoryAccessor<uint64_t>& accessor, uint64_t seed,
                       uint64_t transfer) {
    {
        auto batch = accessor.batch_scope(BatchMode::WO);
        for (size_t i = 0; i < accessor.size(); ++i) {
            accessor[i] = pattern_value(seed, transfer, i);
        }
    }
    // Keep compiler order before the weak writer-issued mailbox store. Any
    // hardware cache maintenance belongs to the selected accessor policy.
    std::atomic_signal_fence(std::memory_order_release);
}

VerifyResult verify_values(const std::vector<uint64_t>& values, uint64_t seed,
                           uint64_t transfer) {
    VerifyResult result;
    for (size_t i = 0; i < values.size(); ++i) {
        const uint64_t expected = pattern_value(seed, transfer, i);
        if (values[i] == expected) continue;
        if (result.bad_count == 0) {
            result.first_bad = i;
            result.first_observed = values[i];
        }
        ++result.bad_count;
        if (values[i] == pattern_value(seed, transfer - 1, i)) {
            ++result.old_count;
        }
    }
    return result;
}

WaitResult cpu_read_snapshot(
    MemoryAccessor<uint64_t>& accessor, std::vector<uint64_t>& values,
    const cl::Event& kernel_event,
    std::chrono::steady_clock::time_point deadline) {
    auto batch = accessor.batch_scope(BatchMode::RO);
    for (size_t i = 0; i < accessor.size(); ++i) {
        if ((i & 0xfffU) == 0) {
            const auto state =
                active_kernel_before_deadline(kernel_event, deadline);
            if (state != WaitResult::Reached) return state;
        }
        values[i] = accessor[i];
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return active_kernel_before_deadline(kernel_event, deadline);
}

WaitResult cpu_backoff(
    uint64_t iterations, const cl::Event& kernel_event,
    std::chrono::steady_clock::time_point deadline) {
    for (uint64_t i = 0; i < iterations; ++i) {
        _mm_pause();
        if ((i & 0xffffU) == 0) {
            const auto state =
                active_kernel_before_deadline(kernel_event, deadline);
            if (state != WaitResult::Reached) return state;
        }
    }
    return active_kernel_before_deadline(kernel_event, deadline);
}

uint64_t scaled_u64(uint64_t base, double scale, uint32_t attempt,
                    uint64_t maximum) {
    long double value = static_cast<long double>(base);
    for (uint32_t i = 0; i < attempt; ++i) value *= scale;
    if (value >= static_cast<long double>(maximum)) return maximum;
    return std::max<uint64_t>(1, static_cast<uint64_t>(value));
}

std::string attempt_kind_name(AttemptKind kind) {
    switch (kind) {
        case AttemptKind::PassImmediate: return "PASS_IMMEDIATE";
        case AttemptKind::PassConverged: return "PASS_CONVERGED";
        case AttemptKind::DataMismatch: return "DATA_MISMATCH";
        case AttemptKind::Timeout: return "TIMEOUT";
        case AttemptKind::Inconclusive: return "INCONCLUSIVE";
        case AttemptKind::InfrastructureError: return "ERROR";
        case AttemptKind::Hung: return "HUNG";
    }
    return "ERROR";
}

std::chrono::milliseconds abort_wait_budget(
    std::chrono::milliseconds phase_timeout) {
    return std::max(phase_timeout * 2, std::chrono::milliseconds(2000));
}

struct ControlProbeResult {
    bool passed = false;
    bool kernel_in_flight = false;
    std::string detail;
};

ControlProbeResult run_control_live_probe(
    ocl::Context& context, cl::Program& program,
    std::chrono::milliseconds timeout, uint64_t gpu_spin_iterations) {
    SharedUsmAllocation allocation(
        context, kControlWords * sizeof(uint32_t), 64);
    auto* control = static_cast<uint32_t*>(allocation.get());
    reset_control(control);

    cl_int error = CL_SUCCESS;
    cl::Kernel kernel(program, "control_live_probe", &error);
    if (error != CL_SUCCESS) {
        return {false, false,
                "kernel_create_" + ocl::cl_get_error_string(error)};
    }
    error = context.clSetKernelArgMemPointerINTEL(kernel(), 0,
                                                  allocation.get());
    if (error != CL_SUCCESS ||
        (error = kernel.setArg(
             1, static_cast<cl_ulong>(gpu_spin_iterations))) != CL_SUCCESS) {
        return {false, false,
                "kernel_arg_" + ocl::cl_get_error_string(error)};
    }

    cl::CommandQueue queue(context, context.get_device(), 0, &error);
    if (error != CL_SUCCESS) {
        return {false, false,
                "queue_create_" + ocl::cl_get_error_string(error)};
    }
    cl::Event event;
    error = queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1),
                                       cl::NDRange(1), nullptr, &event);
    if (error != CL_SUCCESS) {
        return {false, false,
                "kernel_enqueue_" + ocl::cl_get_error_string(error)};
    }
    if ((error = queue.flush()) != CL_SUCCESS) {
        allocation.abandon();
        return {false, true,
                "queue_flush_" + ocl::cl_get_error_string(error)};
    }

    const auto fail = [&](std::string detail) -> ControlProbeResult {
        control_store(control, kControlCpuAbort, 1);
        if (!wait_event(event, abort_wait_budget(timeout))) {
            allocation.abandon();
            detail += "_kernel_in_flight";
            return {false, true, std::move(detail)};
        }
        detail += "_gpu_status_" +
                  std::to_string(control_load(control, kControlGpuStatus));
        return {false, false, std::move(detail)};
    };

    if (wait_control_epoch(control, kControlGpuReady, 1, event, timeout) !=
        WaitResult::Reached) {
        return fail("wait_gpu_ready");
    }
    control_store(control, kControlCpuStart, 1);
    if (wait_control_epoch(control, kControlGpuWriterIssued, 1, event,
                           timeout) != WaitResult::Reached) {
        return fail("wait_gpu_writer_issued");
    }
    uint32_t outcome = 0;
    if (wait_gpu_verdict(control, 1, outcome, event, timeout) !=
            WaitResult::Reached ||
        outcome != kOutcomePassImmediate) {
        return fail("wait_gpu_verdict");
    }
    if (event_status(event) == CL_COMPLETE || event_status(event) < 0) {
        return fail("kernel_completed_before_ack");
    }
    control_store(control, kControlCpuAck, 1);
    if (!wait_event(event, timeout)) {
        return fail("wait_kernel_completion");
    }
    if (control_load(control, kControlGpuStatus) != kGpuStatusDone) {
        return {false, false, "unexpected_final_gpu_status_" +
                                  std::to_string(control_load(
                                      control, kControlGpuStatus))};
    }
    return {true, false, "passed"};
}

AttemptResult stop_after_wait_failure(SharedUsmAllocation& control_allocation,
                                      RetainedMemObjectPin& results_pin,
                                      uint32_t* control,
                                      const cl::Event& kernel_event,
                                      std::chrono::milliseconds timeout,
                                      std::string reason,
                                      uint32_t completed_rounds,
                                      WaitResult wait_result,
                                      AttemptKind stopped_kind =
                                          AttemptKind::Timeout) {
    control_store(control, kControlCpuAbort, 1);
    if (!wait_event(kernel_event, abort_wait_budget(timeout))) {
        const cl_int status = event_status(kernel_event);
        if (status < 0) {
            return {AttemptKind::InfrastructureError,
                    std::move(reason) + "_kernel_execution_status_" +
                        std::to_string(status),
                    completed_rounds};
        }
        control_allocation.abandon();
        results_pin.abandon();
        return {AttemptKind::Hung, std::move(reason), completed_rounds};
    }
    if (wait_result == WaitResult::KernelExited) {
        reason += "_gpu_status_" +
                  std::to_string(control_load(control, kControlGpuStatus));
    }
    return {stopped_kind, std::move(reason), completed_rounds};
}

AttemptResult run_attempt(
    const RuntimeConfig& config, IntelCore& core, ocl::Context& context,
    SharedMemory& memory, cl::Program& program, uint32_t attempt_index,
    uint32_t max_read_attempts, uint64_t read_backoff_iterations,
    std::chrono::milliseconds timeout, uint64_t gpu_spin_iterations) {
    const size_t words = config.bytes / sizeof(uint64_t);
    const uint64_t transfer_base =
        1 + static_cast<uint64_t>(attempt_index) * config.rounds;

    CpuPolicy initial_policy = config.cpu;
    initial_policy.method =
        config.cpu.cache == binding::CpuCachePolicy::WriteBack
                                ? access::AccessMethod::Flush
                                : access::AccessMethod::Alone;
    initial_policy.scope =
        config.cpu.cache == binding::CpuCachePolicy::WriteBack
                               ? access::FlushScope::FlushFine
                               : access::FlushScope::None;
    MemoryAccessor<uint64_t> initializer(memory, core, initial_policy.method,
                                         initial_policy.scope);
    cpu_write_pattern(initializer, config.seed, transfer_base);

    SharedUsmAllocation control_allocation(
        context, kControlWords * sizeof(uint32_t), 64);
    auto* control = static_cast<uint32_t*>(control_allocation.get());
    reset_control(control);

    cl_int error = CL_SUCCESS;
    cl::Buffer results(context, CL_MEM_READ_WRITE,
                       static_cast<size_t>(config.rounds) * kResultWords *
                           sizeof(uint64_t),
                       nullptr, &error);
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "result_buffer_" + ocl::cl_get_error_string(error)};
    }
    error = clRetainMemObject(results());
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "result_buffer_retain_" + ocl::cl_get_error_string(error)};
    }
    RetainedMemObjectPin results_pin(results());

    const char* kernel_name = config.direction == Direction::CpuToGpu
                                  ? "cpu_to_gpu_in_kernel"
                                  : "gpu_to_cpu_in_kernel";
    cl::Kernel kernel(program, kernel_name, &error);
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "kernel_create_" + ocl::cl_get_error_string(error)};
    }

    error = context.clSetKernelArgMemPointerINTEL(kernel(), 0,
                                                  memory.device_ptr);
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "data_arg_" + ocl::cl_get_error_string(error)};
    }
    if ((error = kernel.setArg(1, results)) != CL_SUCCESS ||
        (error = context.clSetKernelArgMemPointerINTEL(
             kernel(), 2, control_allocation.get())) != CL_SUCCESS ||
        (error = kernel.setArg(3, static_cast<cl_ulong>(words))) != CL_SUCCESS ||
        (error = kernel.setArg(4, static_cast<cl_uint>(config.rounds))) !=
            CL_SUCCESS ||
        (error = kernel.setArg(5, static_cast<cl_ulong>(config.seed))) !=
            CL_SUCCESS ||
        (error = kernel.setArg(6, static_cast<cl_ulong>(transfer_base))) !=
            CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "common_kernel_arg_" + ocl::cl_get_error_string(error)};
    }

    int next_arg = 7;
    if ((error = kernel.setArg(next_arg++,
                               static_cast<cl_int>(config.gpu.method))) !=
            CL_SUCCESS ||
        (error = kernel.setArg(next_arg++,
                               static_cast<cl_int>(config.gpu.scope))) !=
            CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "policy_kernel_arg_" + ocl::cl_get_error_string(error)};
    }
    if (config.direction == Direction::CpuToGpu) {
        if ((error = kernel.setArg(next_arg++,
                                   static_cast<cl_uint>(max_read_attempts))) !=
                CL_SUCCESS ||
            (error = kernel.setArg(
                 next_arg++,
                 static_cast<cl_ulong>(read_backoff_iterations))) !=
                CL_SUCCESS) {
            return {AttemptKind::InfrastructureError,
                    "read_retry_kernel_arg_" +
                        ocl::cl_get_error_string(error)};
        }
    }
    if ((error = kernel.setArg(
             next_arg, static_cast<cl_ulong>(gpu_spin_iterations))) !=
        CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "spin_kernel_arg_" + ocl::cl_get_error_string(error)};
    }

    cl::CommandQueue queue(context, context.get_device(), 0, &error);
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "queue_create_" + ocl::cl_get_error_string(error)};
    }

    // Allocate all host-side per-attempt state before the kernel can start.
    MemoryAccessor<uint64_t> cpu_accessor(
        memory, core, config.cpu.method, config.cpu.scope);
    std::vector<uint64_t> cpu_values(words);
    std::vector<uint32_t> gpu_verdict_outcomes(config.rounds);
    AttemptResult aggregate{AttemptKind::PassImmediate, "exact"};
    bool cpu_stopped_after_mismatch = false;
    bool gpu_stopped_after_mismatch = false;

    cl::Event kernel_event;
    error = queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1),
                                       cl::NDRange(1), nullptr, &kernel_event);
    if (error != CL_SUCCESS) {
        return {AttemptKind::InfrastructureError,
                "kernel_enqueue_" + ocl::cl_get_error_string(error)};
    }
    if ((error = queue.flush()) != CL_SUCCESS) {
        control_allocation.abandon();
        results_pin.abandon();
        return {AttemptKind::Hung,
                "queue_flush_" + ocl::cl_get_error_string(error)};
    }

    for (uint32_t round_index = 0; round_index < config.rounds;
         ++round_index) {
        const uint32_t epoch = round_index + 1;
        auto wait = wait_control_epoch(control, kControlGpuReady, epoch,
                                       kernel_event, timeout);
        if (wait != WaitResult::Reached) {
            if (config.direction == Direction::CpuToGpu &&
                wait == WaitResult::KernelExited) {
                const uint32_t gpu_status =
                    control_load(control, kControlGpuStatus);
                if (gpu_status == kGpuStatusPrimeMismatch) {
                    uint64_t prime_bad_count = 0;
                    const size_t result_offset =
                        (static_cast<size_t>(round_index) * kResultWords +
                         kResultPrimeBadCount) *
                        sizeof(uint64_t);
                    error = queue.enqueueReadBuffer(
                        results, CL_TRUE, result_offset,
                        sizeof(prime_bad_count), &prime_bad_count);
                    if (error != CL_SUCCESS) {
                        return {AttemptKind::InfrastructureError,
                                "prime_result_read_" +
                                    ocl::cl_get_error_string(error),
                                aggregate.completed_rounds, round_index};
                    }
                    AttemptResult result{
                        AttemptKind::Inconclusive,
                        "gpu_prime_mismatch_epoch_" +
                            std::to_string(epoch) + "_bad_" +
                            std::to_string(prime_bad_count),
                        aggregate.completed_rounds, round_index};
                    result.mismatch.bad_count = prime_bad_count;
                    return result;
                }
            }
            return stop_after_wait_failure(control_allocation, results_pin,
                                           control, kernel_event, timeout,
                                           "wait_gpu_ready_epoch_" +
                                               std::to_string(epoch),
                                           aggregate.completed_rounds,
                                           wait);
        }

        const uint64_t transfer = transfer_base + epoch;
        if (config.direction == Direction::CpuToGpu) {
            // Start the persistent consumer before touching candidate data.
            control_store(control, kControlCpuStart, epoch);
            cpu_write_pattern(cpu_accessor, config.seed, transfer);
            // Nothing executes between candidate-policy completion and this
            // issue hint. In particular, even coarse-error inspection waits
            // until the GPU has fixed its verdict.
            control_store_weak(control, kControlCpuWriterIssued, epoch);

            wait = wait_gpu_verdict(
                control, epoch, gpu_verdict_outcomes[round_index],
                kernel_event, timeout);
            if (wait != WaitResult::Reached) {
                auto stopped = stop_after_wait_failure(
                    control_allocation, results_pin, control, kernel_event,
                    timeout,
                    "wait_gpu_verdict_epoch_" + std::to_string(epoch),
                    aggregate.completed_rounds, wait);
                if (stopped.kind == AttemptKind::Hung) return stopped;
                if (config.cpu.scope == access::FlushScope::FlushCoarse) {
                    const std::error_code wbinvd_error =
                        core.take_wbinvd_error();
                    if (wbinvd_error) {
                        stopped.kind = AttemptKind::InfrastructureError;
                        stopped.reason =
                            "wbinvd_runtime_error_" +
                            std::to_string(wbinvd_error.value()) + "_after_" +
                            stopped.reason;
                    }
                }
                return stopped;
            }
            if (config.cpu.scope == access::FlushScope::FlushCoarse) {
                const std::error_code wbinvd_error =
                    core.take_wbinvd_error();
                if (wbinvd_error) {
                    return stop_after_wait_failure(
                        control_allocation, results_pin, control, kernel_event,
                        timeout,
                        "wbinvd_runtime_error_" +
                            std::to_string(wbinvd_error.value()),
                        aggregate.completed_rounds, WaitResult::Reached,
                        AttemptKind::InfrastructureError);
                }
            }
        } else {
            const auto prime_deadline =
                std::chrono::steady_clock::now() + timeout;
            const auto prime_state = cpu_read_snapshot(
                cpu_accessor, cpu_values, kernel_event, prime_deadline);
            const std::error_code prime_wbinvd_error =
                core.take_wbinvd_error();
            if (prime_wbinvd_error) {
                return stop_after_wait_failure(
                    control_allocation, results_pin, control, kernel_event,
                    timeout,
                    "wbinvd_prime_error_" +
                        std::to_string(prime_wbinvd_error.value()),
                    aggregate.completed_rounds, WaitResult::Reached,
                    AttemptKind::InfrastructureError);
            }
            if (prime_state != WaitResult::Reached) {
                return stop_after_wait_failure(
                    control_allocation, results_pin, control, kernel_event,
                    timeout,
                    "cpu_prime_snapshot_epoch_" + std::to_string(epoch),
                    aggregate.completed_rounds, prime_state);
            }
            const VerifyResult prime =
                verify_values(cpu_values, config.seed, transfer - 1);
            const auto prime_verify_state =
                active_kernel_before_deadline(kernel_event, prime_deadline);
            if (prime_verify_state != WaitResult::Reached) {
                return stop_after_wait_failure(
                    control_allocation, results_pin, control, kernel_event,
                    timeout,
                    "cpu_prime_verify_epoch_" + std::to_string(epoch),
                    aggregate.completed_rounds, prime_verify_state);
            }
            if (!prime.exact()) {
                auto result = stop_after_wait_failure(
                    control_allocation, results_pin, control, kernel_event,
                    timeout,
                    "cpu_prime_mismatch_epoch_" + std::to_string(epoch) +
                        "_" + prime.classification(words) + "_bad_" +
                        std::to_string(prime.bad_count) + "_old_" +
                        std::to_string(prime.old_count) + "_first_bad_" +
                        std::to_string(prime.first_bad),
                    aggregate.completed_rounds, WaitResult::Reached,
                    AttemptKind::Inconclusive);
                result.round = round_index;
                result.mismatch = prime;
                return result;
            }
            control_store(control, kControlCpuStart, epoch);

            VerifyResult last;
            bool matched = false;
            uint32_t reads_used = 0;
            bool writer_issued_observed = false;
            auto read_deadline = std::chrono::steady_clock::now() + timeout;
            while (reads_used < max_read_attempts) {
                const bool issued_before =
                    control_load_weak(control, kControlGpuWriterIssued) ==
                    epoch;
                if (issued_before && !writer_issued_observed) {
                    writer_issued_observed = true;
                    read_deadline =
                        std::chrono::steady_clock::now() + timeout;
                }

                const auto snapshot_state = cpu_read_snapshot(
                    cpu_accessor, cpu_values, kernel_event, read_deadline);
                const std::error_code wbinvd_error = core.take_wbinvd_error();
                if (wbinvd_error) {
                    return stop_after_wait_failure(
                        control_allocation, results_pin, control, kernel_event,
                        timeout,
                        "wbinvd_runtime_error_" +
                            std::to_string(wbinvd_error.value()),
                        aggregate.completed_rounds,
                        WaitResult::Reached,
                        AttemptKind::InfrastructureError);
                }
                if (snapshot_state != WaitResult::Reached) {
                    return stop_after_wait_failure(
                        control_allocation, results_pin, control, kernel_event,
                        timeout,
                        "cpu_read_snapshot_epoch_" + std::to_string(epoch),
                        aggregate.completed_rounds,
                        snapshot_state);
                }
                last = verify_values(cpu_values, config.seed, transfer);
                const auto verify_state =
                    active_kernel_before_deadline(kernel_event, read_deadline);
                if (verify_state != WaitResult::Reached) {
                    return stop_after_wait_failure(
                        control_allocation, results_pin, control, kernel_event,
                        timeout,
                        "cpu_verify_epoch_" + std::to_string(epoch),
                        aggregate.completed_rounds,
                        verify_state);
                }

                const bool issued_after =
                    control_load_weak(control, kControlGpuWriterIssued) ==
                    epoch;
                if (issued_after && !writer_issued_observed) {
                    writer_issued_observed = true;
                    read_deadline =
                        std::chrono::steady_clock::now() + timeout;
                }

                // Only a full snapshot that began after writer-issued consumes
                // mismatch budget. Any exact full snapshot proves transfer.
                if (issued_before) {
                    ++reads_used;
                }
                if (last.exact()) {
                    matched = true;
                    if (reads_used > 1) {
                        aggregate.kind = AttemptKind::PassConverged;
                    }
                    break;
                }

                if (reads_used < max_read_attempts) {
                    const auto backoff_state = cpu_backoff(
                        read_backoff_iterations, kernel_event, read_deadline);
                    if (backoff_state != WaitResult::Reached) {
                        return stop_after_wait_failure(
                            control_allocation, results_pin, control,
                            kernel_event, timeout,
                            "cpu_read_backoff_epoch_" +
                                std::to_string(epoch),
                            aggregate.completed_rounds,
                            backoff_state);
                    }
                }
            }
            aggregate.writer_issued_observed =
                aggregate.writer_issued_observed || writer_issued_observed;
            aggregate.read_attempts =
                std::max(aggregate.read_attempts, reads_used);
            aggregate.post_issue_attempts =
                std::max(aggregate.post_issue_attempts, reads_used);
            if (!matched && aggregate.kind != AttemptKind::DataMismatch) {
                aggregate.kind = AttemptKind::DataMismatch;
                aggregate.reason = last.classification(words);
                aggregate.round = round_index;
                aggregate.read_attempts = reads_used;
                aggregate.post_issue_attempts = reads_used;
                aggregate.writer_issued_observed = writer_issued_observed;
                aggregate.mismatch = last;
            }
        }

        const cl_int active_status = event_status(kernel_event);
        if (active_status == CL_COMPLETE) {
            const uint32_t gpu_status =
                control_load(control, kControlGpuStatus);
            if (gpu_status == kGpuStatusWaitStartTimeout ||
                gpu_status == kGpuStatusWaitAckTimeout ||
                gpu_status == kGpuStatusWaitWriterIssuedTimeout) {
                return {AttemptKind::Timeout,
                        "kernel_timing_timeout_before_cpu_ack_gpu_status_" +
                            std::to_string(gpu_status),
                        round_index, round_index};
            }
            return {AttemptKind::InfrastructureError,
                    "kernel_completed_before_cpu_ack_gpu_status_" +
                        std::to_string(gpu_status),
                    round_index, round_index};
        }
        if (active_status < 0) {
            return {AttemptKind::InfrastructureError,
                    "kernel_execution_status_before_cpu_ack_" +
                        std::to_string(active_status),
                    round_index, round_index};
        }

        if (config.direction == Direction::GpuToCpu &&
            aggregate.kind == AttemptKind::DataMismatch) {
            control_store(control, kControlCpuAbort, 1);
            cpu_stopped_after_mismatch = true;
            break;
        }
        if (config.direction == Direction::CpuToGpu &&
            gpu_verdict_outcomes[round_index] == kOutcomeFail) {
            control_store(control, kControlCpuAck, epoch);
            gpu_stopped_after_mismatch = true;
            break;
        }
        aggregate.completed_rounds = epoch;
        control_store(control, kControlCpuAck, epoch);
    }

    if (!wait_event(kernel_event, timeout)) {
        const cl_int status_before_abort = event_status(kernel_event);
        if (status_before_abort < 0) {
            return {AttemptKind::InfrastructureError,
                    "kernel_execution_status_" +
                        std::to_string(status_before_abort),
                    aggregate.completed_rounds};
        }
        control_store(control, kControlCpuAbort, 1);
        if (!wait_event(kernel_event, abort_wait_budget(timeout))) {
            const cl_int status_after_abort = event_status(kernel_event);
            if (status_after_abort < 0) {
                return {AttemptKind::InfrastructureError,
                        "kernel_execution_status_" +
                            std::to_string(status_after_abort),
                        aggregate.completed_rounds};
            }
            control_allocation.abandon();
            results_pin.abandon();
            return {AttemptKind::Hung, "kernel_did_not_exit_after_final_ack",
                    aggregate.completed_rounds};
        }
        return {AttemptKind::Timeout, "wait_kernel_completion",
                aggregate.completed_rounds};
    }
    const uint32_t gpu_status = control_load(control, kControlGpuStatus);
    if (gpu_status == kGpuStatusDone) {
        if (cpu_stopped_after_mismatch || gpu_stopped_after_mismatch ||
            aggregate.completed_rounds != config.rounds) {
            return {AttemptKind::InfrastructureError,
                    "gpu_done_with_incomplete_rounds"};
        }
    } else if (gpu_status == kGpuStatusWaitStartTimeout ||
               gpu_status == kGpuStatusWaitAckTimeout ||
               gpu_status == kGpuStatusWaitWriterIssuedTimeout) {
        const uint32_t completed_rounds =
            gpu_status == kGpuStatusWaitAckTimeout &&
                    !gpu_stopped_after_mismatch &&
                    aggregate.completed_rounds > 0
                ? aggregate.completed_rounds - 1
                : aggregate.completed_rounds;
        return {AttemptKind::Timeout,
                "kernel_timing_timeout_after_host_verdict_gpu_status_" +
                    std::to_string(gpu_status),
                completed_rounds};
    } else if (gpu_status == kGpuStatusDataMismatch &&
               config.direction == Direction::CpuToGpu &&
               gpu_stopped_after_mismatch) {
        gpu_stopped_after_mismatch = true;
    } else if (gpu_status == kGpuStatusAborted &&
               config.direction == Direction::GpuToCpu &&
               cpu_stopped_after_mismatch &&
               aggregate.kind == AttemptKind::DataMismatch) {
        // The CPU already completed its full in-kernel snapshot and verdict.
    } else {
        return {AttemptKind::InfrastructureError,
                "unexpected_gpu_status_" +
                    std::to_string(gpu_status)};
    }

    if (config.direction == Direction::CpuToGpu) {
        const uint32_t result_rounds =
            aggregate.completed_rounds + (gpu_stopped_after_mismatch ? 1U : 0U);
        std::vector<uint64_t> host_results(
            static_cast<size_t>(result_rounds) * kResultWords);
        if (host_results.empty()) {
            return {AttemptKind::InfrastructureError,
                    "no_completed_gpu_result_rounds"};
        }
        error = queue.enqueueReadBuffer(results, CL_TRUE, 0,
                                        host_results.size() * sizeof(uint64_t),
                                        host_results.data());
        if (error != CL_SUCCESS) {
            return {AttemptKind::InfrastructureError,
                    "result_read_" + ocl::cl_get_error_string(error)};
        }
        bool saw_mismatch_outcome = false;
        for (uint32_t round_index = 0; round_index < result_rounds;
             ++round_index) {
            const uint32_t epoch = round_index + 1;
            const size_t offset = static_cast<size_t>(epoch - 1) * kResultWords;
            const uint64_t outcome = host_results[offset];
            if (gpu_verdict_outcomes[round_index] != outcome) {
                return {AttemptKind::InfrastructureError,
                        "gpu_verdict_token_result_mismatch_round_" +
                            std::to_string(epoch)};
            }
            const uint32_t post_issue_attempts =
                static_cast<uint32_t>(host_results[offset + 1]);
            if (host_results[offset + kResultPrimeBadCount] != 0) {
                return {AttemptKind::InfrastructureError,
                        "gpu_ready_with_prime_mismatch_round_" +
                            std::to_string(epoch)};
            }
            const bool writer_issued_observed =
                host_results[offset + kResultWriterIssuedObserved] != 0;
            if (post_issue_attempts > 0 && !writer_issued_observed) {
                return {AttemptKind::InfrastructureError,
                        "gpu_post_issue_snapshot_without_marker_round_" +
                            std::to_string(epoch)};
            }
            aggregate.writer_issued_observed =
                aggregate.writer_issued_observed || writer_issued_observed;
            aggregate.post_issue_attempts = std::max(
                aggregate.post_issue_attempts, post_issue_attempts);
            if (outcome == kOutcomePassConverged) {
                if (post_issue_attempts <= 1) {
                    return {AttemptKind::InfrastructureError,
                            "gpu_converged_outcome_without_retries_round_" +
                                std::to_string(epoch)};
                }
                if (aggregate.kind != AttemptKind::DataMismatch) {
                    aggregate.kind = AttemptKind::PassConverged;
                }
                aggregate.read_attempts = std::max(
                    aggregate.read_attempts, post_issue_attempts);
            } else if (outcome == kOutcomePassImmediate) {
                if (post_issue_attempts > 1) {
                    return {AttemptKind::InfrastructureError,
                            "gpu_immediate_outcome_after_retries_round_" +
                                std::to_string(epoch)};
                }
                aggregate.read_attempts = std::max(
                    aggregate.read_attempts, post_issue_attempts);
            } else if (outcome == kOutcomeFail) {
                if (!writer_issued_observed || post_issue_attempts == 0) {
                    return {AttemptKind::InfrastructureError,
                            "gpu_fail_without_post_issue_snapshot_round_" +
                                std::to_string(epoch)};
                }
                if (!gpu_stopped_after_mismatch ||
                    round_index != aggregate.completed_rounds) {
                    return {AttemptKind::InfrastructureError,
                            "gpu_fail_outcome_without_early_stop_round_" +
                                std::to_string(epoch)};
                }
                saw_mismatch_outcome = true;
                if (aggregate.kind != AttemptKind::DataMismatch) {
                    aggregate.kind = AttemptKind::DataMismatch;
                    aggregate.round = round_index;
                    aggregate.read_attempts = post_issue_attempts;
                    aggregate.post_issue_attempts = post_issue_attempts;
                    aggregate.writer_issued_observed = true;
                    aggregate.mismatch.bad_count = host_results[offset + 2];
                    aggregate.mismatch.old_count = host_results[offset + 3];
                    aggregate.mismatch.first_bad = host_results[offset + 4];
                    aggregate.mismatch.first_observed =
                        host_results[offset + 5];
                    aggregate.reason =
                        aggregate.mismatch.classification(words);
                }
            } else {
                return {AttemptKind::InfrastructureError,
                        "unexpected_gpu_outcome_round_" +
                            std::to_string(epoch) + "_value_" +
                            std::to_string(outcome)};
            }
        }
        if (gpu_stopped_after_mismatch && !saw_mismatch_outcome) {
            return {AttemptKind::InfrastructureError,
                    "gpu_mismatch_status_without_fail_outcome"};
        }
    }
    return aggregate;
}

void print_common(const RuntimeConfig& config,
                  cl_device_unified_shared_memory_capabilities_intel caps) {
    std::cout << " backend=Intel"
              << " matrix_kind=canonical"
              << " result_scope=CANONICAL"
              << " implementation_id=" << token(config.implementation_id)
              << " write_implementation_id="
              << token(config.write_implementation_id)
              << " read_implementation_id="
              << token(config.read_implementation_id)
              << " boundary=IntraKernel"
              << " direction=" << direction_name(config.direction)
              << " protocol=prewrite_start_weak_writer_issued"
              << " verdict_scope=persistent_kernel_before_ack"
              << " write_type="
              << token(config.write_name)
              << " read_type="
              << token(config.read_name)
              << " cpu_cache="
              << binding::get_cpu_cache_policy_name(config.cpu.cache)
              << " gpu_cache=RuntimeDefault"
              << " gpu_coherency_requested="
              << binding::get_coherency_name(config.requested_coherency)
              << " gpu_coherency=OneWayCC"
              << " data_backing=UserptrUSM"
              << " control_backing=CoherentSharedUSM"
              << " control_access=" << kControlAccessImpl
              << " control_atomic="
              << (kControlUsesSystemAtomic ? "host_and_gpu" : "host_only")
              << " control_protocol=" << kControlProtocol
              << " build_gpu_arch=" << kBuildGpuArch
              << " control_access_impl=" << kControlAccessImpl
              << " control_verdict_impl=" << kControlVerdictImpl
              << " control_capability_gate=" << kControlCapabilityGate
              << " concurrent_capability_gate=ignored"
              << " control_lsc_compiled="
              << (kControlUsesLsc
                      ? (config.control_kernel_compiled ? "yes" : "no")
                      : "not_applicable")
              << " control_system_atomic_compiled="
              << (kControlUsesSystemAtomic
                      ? (config.control_kernel_compiled ? "yes" : "no")
                      : "not_applicable")
              << " control_lsc_runtime_gate="
              << (kControlUsesLsc ? "live_persistent_handshake"
                                  : "not_applicable")
              << " control_system_atomic_runtime_gate="
              << (kControlUsesSystemAtomic ? "live_persistent_handshake"
                                           : "not_applicable")
              << " control_live_handshake="
              << token(config.control_live_handshake)
              << " control_negative_control=NormalNormalMustNotBeForcedPass"
              << " kernel_source_mode=" << kKernelSourceMode
              << " kernel_build_options=" << kKernelBuildOptions
              << " opencl_c_standard=" << kOpenClCStandard
              << " writer_issued_ordering="
              << (kControlUsesSystemAtomic
                      ? "HostAtomicRelaxedUnfencedCLFLUSHOPT+GpuSystemScopeAtomicRelaxed"
                      : "HostAtomicRelaxedUnfencedCLFLUSHOPT+GpuUnfencedLSC")
              << " gpu_bypass_impl="
              << (kGpuBypassSupported ? "RAW_LSC_L1UC_L3UC_64" : "none")
              << " gpu_write_flush_impl=" << kGpuWriteFlushImpl
              << " gpu_read_inval_impl=" << kGpuReadInvalImpl
              << " gpu_impl_reference_igc=2.18.5"
              << " gpu_global_size=1 gpu_local_size=1"
              << " thread_block_policy_equivalent=no"
              << " gpu_device_id=";
    if (config.gpu_device_id_valid) {
        std::cout << "0x" << std::hex << config.gpu_device_id << std::dec;
    } else {
        std::cout << "unknown";
    }
    std::cout << " pci_domain="
              << (config.pci_valid ? std::to_string(config.pci.pci_domain)
                                   : "unknown")
              << " pci_bus="
              << (config.pci_valid ? std::to_string(config.pci.pci_bus)
                                   : "unknown")
              << " pci_device="
              << (config.pci_valid ? std::to_string(config.pci.pci_device)
                                   : "unknown")
              << " pci_function="
              << (config.pci_valid ? std::to_string(config.pci.pci_function)
                                   : "unknown")
              << " page_size=Default"
              << " platform=" << token(config.platform_name)
              << " device=" << token(config.device_name)
              << " driver=" << token(config.driver_version)
              << " kernel_source=" << config.kernel_source
              << " kernel_dir=" << token(config.kernel_directory)
              << " kernel_fnv1a64=0x" << std::hex << config.kernel_fnv1a64
              << " gpu_header_fnv1a64=0x" << config.gpu_header_fnv1a64
              << std::dec
              << " bytes=" << config.bytes
              << " backing_bytes=" << config.backing_bytes
              << " rounds=" << config.rounds
              << " seed=0x" << std::hex << config.seed << std::dec
              << " usm_caps=0x" << std::hex << caps << std::dec
              << " usm_caps_query=" << token(config.usm_caps_query)
              << " usm_access_gate=required"
              << " usm_access_advertised="
              << ((caps & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL) != 0 ? "yes"
                                                                      : "no")
              << " usm_atomic_access_advertised="
              << ((caps & CL_UNIFIED_SHARED_MEMORY_ATOMIC_ACCESS_INTEL) != 0
                      ? "yes"
                      : "no")
              << " usm_concurrent_access_advertised="
              << ((caps & CL_UNIFIED_SHARED_MEMORY_CONCURRENT_ACCESS_INTEL) != 0
                      ? "yes"
                      : "no")
              << " usm_concurrent_atomic_access_advertised="
              << ((caps &
                   CL_UNIFIED_SHARED_MEMORY_CONCURRENT_ATOMIC_ACCESS_INTEL) != 0
                      ? "yes"
                      : "no")
              << " usm_atomic_access_gates_control=no";
}

int print_result(const std::string& status, const RuntimeConfig& config,
                 cl_device_unified_shared_memory_capabilities_intel caps,
                 int exit_code, const std::string& reason = "none",
                 uint32_t attempts_run = 0,
                 const AttemptResult* attempt_result = nullptr) {
    const char* transfer = exit_code == kExitPass
                               ? "success"
                               : (exit_code == kExitDataFailure ? "failure"
                                                               : "unknown");
    std::cout << "RESULT status=" << status << " transfer=" << transfer;
    print_common(config, caps);
    std::cout << " attempts_run=" << attempts_run
              << " reason=" << token(reason)
              << " writer_issued_observed="
              << (attempt_result != nullptr &&
                          attempt_result->writer_issued_observed
                      ? "yes"
                      : "no")
              << " post_issue_attempts="
              << (attempt_result != nullptr
                      ? attempt_result->post_issue_attempts
                      : 0);
    if (attempt_result != nullptr) {
        std::cout << " completed_rounds=" << attempt_result->completed_rounds
                  << " fail_round=" << attempt_result->round
                  << " mismatch_round=" << attempt_result->round
                  << " read_attempts=" << attempt_result->read_attempts
                  << " failure_eligible="
                  << (attempt_result->kind == AttemptKind::DataMismatch ? "yes"
                                                                        : "no")
                  << " bad_count=" << attempt_result->mismatch.bad_count
                  << " old_count=" << attempt_result->mismatch.old_count
                  << " first_bad=" << attempt_result->mismatch.first_bad
                  << " first_observed=0x" << std::hex
                  << attempt_result->mismatch.first_observed << std::dec
                  << " classification="
                  << attempt_result->mismatch.classification(
                         config.bytes / sizeof(uint64_t));
    }
    std::cout << '\n' << std::flush;
    return exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    absl::ParseCommandLine(argc, argv);
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir),
                                 absl::GetFlag(FLAGS_alsologtostderr));
    if (absl::GetFlag(FLAGS_list_policies)) {
        print_policy_manifest();
        return 0;
    }

    RuntimeConfig config;
    try {
        config = parse_config();
    } catch (const UnsupportedConfig& error) {
        return print_requested_result("SKIP_UNSUPPORTED", kExitSkip,
                                      error.what());
    } catch (const ConfigError& error) {
        return print_requested_result("ERROR", kExitError, error.what());
    } catch (const std::exception& error) {
        return print_requested_result("ERROR", kExitError, error.what());
    }

    auto core_result = umsh::core::create_core();
    if (!core_result) {
        return print_result("ERROR", config, 0, kExitError,
                            "create_core_" + core_result.error().message());
    }
    auto core = std::move(*core_result);
    auto initialize_result = core->initialize(absl::GetFlag(FLAGS_device));
    if (!initialize_result) {
        return print_result("ERROR", config, 0, kExitError,
                            "initialize_" +
                                initialize_result.error().message());
    }
    auto* intel_core = static_cast<IntelCore*>(core.get());
    auto* context = intel_core->get_ocl_context();
    auto& device = context->get_device();
    config.platform_name =
        device.get_cl_platform().getInfo<CL_PLATFORM_NAME>();
    config.device_name = device.get_device_name();
    config.driver_version = device.getInfo<CL_DRIVER_VERSION>();
    config.pci_valid =
        clGetDeviceInfo(device(), CL_DEVICE_PCI_BUS_INFO_KHR,
                        sizeof(config.pci), &config.pci, nullptr) == CL_SUCCESS;
    config.gpu_device_id_valid =
        clGetDeviceInfo(device(), CL_DEVICE_ID_INTEL,
                        sizeof(config.gpu_device_id), &config.gpu_device_id,
                        nullptr) == CL_SUCCESS;

    cl_device_unified_shared_memory_capabilities_intel caps = 0;
    if (!kControlBuildSupported || !kGpuNormalSupported) {
        return print_result(
            "SKIP_CONTROL_UNSUPPORTED", config, caps, kExitSkip,
            "control_protocol_not_enabled_for_build_arch");
    }
    if (!config.pci_valid) {
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "selected_gpu_pci_identity_unavailable");
    }
    if (config.pci.pci_domain != 0 || config.pci.pci_bus != 0 ||
        config.pci.pci_device != 2 || config.pci.pci_function != 0) {
        return print_result(
            "SKIP_UNSUPPORTED", config, caps, kExitSkip,
            "selected_gpu_does_not_match_integrated_build_arch");
    }
    if (!config.gpu_device_id_valid) {
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "selected_gpu_device_id_unavailable");
    }
    if (!gpu_device_matches_build_arch(config.gpu_device_id)) {
        return print_result(
            "SKIP_UNSUPPORTED", config, caps, kExitSkip,
            "selected_gpu_device_id_does_not_match_build_arch_" +
                std::string(kBuildGpuArch));
    }
    if (config.gpu.method == access::AccessMethod::Bypass &&
        !kGpuBypassSupported) {
        return print_result(
            "SKIP_UNSUPPORTED", config, caps, kExitSkip,
            "gpu_bypass_not_implemented_for_build_arch");
    }
    if (config.gpu.method == access::AccessMethod::Flush &&
        config.direction == Direction::GpuToCpu &&
        !kGpuWriteFlushSupported) {
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "gpu_write_flush_not_implemented_for_build_arch");
    }
    if (config.gpu.method == access::AccessMethod::Flush &&
        config.direction == Direction::CpuToGpu &&
        !kGpuReadInvalSupported) {
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "gpu_read_inval_not_implemented_for_build_arch");
    }
    if (config.gpu.scope == access::GPUFlushScope::Block) {
        return print_result(
            "SKIP_UNSUPPORTED", config, caps, kExitSkip,
            "block_correctness_requires_multi_work_item_harness");
    }
    if (const std::string override_name = compiler_override_environment();
        !override_name.empty()) {
        return print_result(
            "SKIP_UNSUPPORTED", config, caps, kExitSkip,
            "compiler_override_environment_present_" + override_name);
    }

    const cl_int caps_error = clGetDeviceInfo(
        device(), CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL,
        sizeof(caps), &caps, nullptr);
    if (caps_error != CL_SUCCESS) {
        caps = 0;
        config.usm_caps_query =
            "unavailable_" + ocl::cl_get_error_string(caps_error);
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "control_shared_usm_capability_query_failed");
    }
    config.usm_caps_query = "ok";
    if ((caps & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL) == 0) {
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            "control_shared_usm_access_not_advertised");
    }
    (void)absl::GetFlag(FLAGS_allow_unsupported_concurrent);
    if (config.cpu.scope == access::FlushScope::FlushCoarse) {
        std::string reason;
        if (!probe_wbinvd(reason)) {
            return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                                reason);
        }
    }

    auto kernel_location = resolve_kernel_location();
    if (!kernel_location) {
        config.kernel_directory = absl::GetFlag(FLAGS_kernel_dir);
        return print_result("ERROR", config, caps, kExitError,
                            "kernel_resources_not_found");
    }
    config.kernel_source = kernel_location->source;
    config.kernel_directory = kernel_location->directory.string();
    auto kernel_source =
        read_text_file(kernel_location->directory / "kernel.cl");
    if (!kernel_source) {
        return print_result("ERROR", config, caps, kExitError,
                            "kernel_resource_read_failed_kernel_cl");
    }
    config.kernel_fnv1a64 = fnv1a64(*kernel_source);
    std::string program_source;
#if defined(__UMSH_GPU_INTEL_RPL)
    config.gpu_header_fnv1a64 = 0;
    program_source.reserve(kernel_source->size() + 32);
    program_source += "#line 1 \"kernel.cl\"\n";
    program_source += *kernel_source;
#else
    auto gpu_header = read_text_file(kernel_location->directory / "gpu.cl");
    if (!gpu_header) {
        return print_result("ERROR", config, caps, kExitError,
                            "kernel_resource_read_failed_gpu_cl");
    }
    config.gpu_header_fnv1a64 = fnv1a64(*gpu_header);
    program_source.reserve(kernel_source->size() + gpu_header->size() + 128);
    program_source += "#define UMSH_POLICY_GPU_HEADER_EMBEDDED 1\n";
    program_source += "#line 1 \"gpu.cl\"\n";
    program_source += *gpu_header;
    program_source += "\n#line 1 \"kernel.cl\"\n";
    program_source += *kernel_source;
#endif
    auto program_handle = ocl::Compiler::build_program_from_source(
        *context, program_source,
#if defined(__UMSH_GPU_INTEL_RPL)
        "-cl-std=CL2.0"
#else
        ""
#endif
    );
    if (program_handle == nullptr) {
#if defined(__UMSH_GPU_INTEL_RPL)
        return print_result("SKIP_CONTROL_UNSUPPORTED", config, caps, kExitSkip,
                            "control_system_atomic_kernel_build_failed");
#else
        return print_result("ERROR", config, caps, kExitError,
                            "kernel_build_failed");
#endif
    }
    config.control_kernel_compiled = true;
    cl::Program program(program_handle);

    ControlProbeResult control_probe;
    try {
        control_probe = run_control_live_probe(
            *context, program,
            std::chrono::milliseconds(absl::GetFlag(FLAGS_timeout_ms)),
            absl::GetFlag(FLAGS_gpu_spin_iterations));
    } catch (const std::exception& error) {
        const std::string detail = error.what();
        config.control_live_handshake = detail;
        if (detail.find("control_shared_usm_allocation_failed") !=
            std::string::npos) {
            return print_result("SKIP_BACKING", config, caps, kExitSkip,
                                detail);
        }
        return print_result("SKIP_CONTROL_UNSUPPORTED", config, caps,
                            kExitSkip, "control_live_handshake_exception");
    }
    config.control_live_handshake = control_probe.detail;
    if (!control_probe.passed) {
        const std::string reason =
            kControlUsesSystemAtomic
                ? "control_system_atomic_live_handshake_failed"
                : "control_lsc_live_handshake_failed";
        const int result = print_result("SKIP_CONTROL_UNSUPPORTED", config,
                                        caps, kExitSkip, reason);
        if (control_probe.kernel_in_flight) std::_Exit(result);
        return result;
    }

    const binding::BindOptions bind_options{
        .page_size = binding::PageSize::Default,
        .cpu_cache = config.cpu.cache,
        .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
        .coherency = config.requested_coherency,
    };
    auto bind_result = core->bind(config.backing_bytes, bind_options);
    if (!bind_result) {
        return print_result("SKIP_BACKING", config, caps, kExitSkip,
                            "bind_" + bind_result.error().message());
    }
    SharedMemory memory = std::move(*bind_result);
    config.backing_bytes = memory.aligned_size;
    memory.size = config.bytes;
    if (auto policy_error =
            resolve_canonical_policies(*intel_core, memory, config)) {
        const auto cleanup = core->unbind(memory);
        if (!cleanup) {
            return print_result(
                "ERROR_UNBIND", config, caps, kExitError,
                *policy_error + ";unbind_" + cleanup.error().message());
        }
        return print_result("SKIP_UNSUPPORTED", config, caps, kExitSkip,
                            *policy_error);
    }

    std::optional<MismatchSignature> stable_signature;
    uint32_t stable_failures = 0;
    uint32_t attempts_run = 0;
    bool saw_timeout = false;
    AttemptResult last_result;
    int final_exit = kExitSkip;
    std::string final_status = "INCONCLUSIVE";

    for (uint32_t attempt = 0; attempt < absl::GetFlag(FLAGS_attempts);
         ++attempt) {
        ++attempts_run;
        const uint64_t reads64 = scaled_u64(
            absl::GetFlag(FLAGS_max_read_attempts),
            absl::GetFlag(FLAGS_timeout_scale), attempt,
            std::numeric_limits<uint32_t>::max());
        const uint32_t reads = static_cast<uint32_t>(reads64);
        const uint64_t backoff = scaled_u64(
            absl::GetFlag(FLAGS_read_backoff_iterations),
            absl::GetFlag(FLAGS_timeout_scale), attempt, 100000000ULL);
        const uint64_t timeout_ms = scaled_u64(
            absl::GetFlag(FLAGS_timeout_ms),
            absl::GetFlag(FLAGS_timeout_scale), attempt, 60000ULL);
        const uint64_t spins = scaled_u64(
            absl::GetFlag(FLAGS_gpu_spin_iterations),
            absl::GetFlag(FLAGS_timeout_scale), attempt,
            32000000ULL);

        try {
            last_result = run_attempt(
                config, *intel_core, *context, memory, program, attempt, reads,
                backoff, std::chrono::milliseconds(timeout_ms), spins);
        } catch (const std::exception& error) {
            last_result = {AttemptKind::InfrastructureError,
                           "exception_" + std::string(error.what())};
        }
        if (attempt > 0 && last_result.kind == AttemptKind::PassImmediate) {
            last_result.kind = AttemptKind::PassConverged;
            last_result.reason += ";later_outer_attempt";
        }

        std::cout << "ATTEMPT index=" << (attempt + 1)
                  << " status=" << attempt_kind_name(last_result.kind)
                  << " gpu_cache=RuntimeDefault"
                  << " timeout_ms=" << timeout_ms
                  << " max_read_attempts=" << reads
                  << " backoff_iterations=" << backoff
                  << " completed_rounds=" << last_result.completed_rounds
                  << " fail_round=" << last_result.round
                  << " mismatch_round=" << last_result.round
                  << " read_attempts=" << last_result.read_attempts
                  << " writer_issued_observed="
                  << (last_result.writer_issued_observed ? "yes" : "no")
                  << " post_issue_attempts="
                  << last_result.post_issue_attempts
                  << " failure_eligible="
                  << (last_result.kind == AttemptKind::DataMismatch ? "yes"
                                                                    : "no")
                  << " bad_count=" << last_result.mismatch.bad_count
                  << " old_count=" << last_result.mismatch.old_count
                  << " first_bad=" << last_result.mismatch.first_bad
                  << " first_observed=0x" << std::hex
                  << last_result.mismatch.first_observed << std::dec
                  << " classification="
                  << last_result.mismatch.classification(
                         config.bytes / sizeof(uint64_t))
                  << " reason=" << token(last_result.reason) << '\n'
                  << std::flush;

        if (last_result.kind == AttemptKind::PassImmediate ||
            last_result.kind == AttemptKind::PassConverged) {
            final_status = attempt > 0 ||
                                   last_result.kind == AttemptKind::PassConverged
                               ? "PASS_CONVERGED"
                               : "PASS_IMMEDIATE";
            final_exit = kExitPass;
            break;
        }
        if (last_result.kind == AttemptKind::DataMismatch) {
            const MismatchSignature signature{
                .classification =
                    last_result.mismatch.classification(
                        config.bytes / sizeof(uint64_t)),
                .bad_count = last_result.mismatch.bad_count,
                .old_count = last_result.mismatch.old_count,
                .first_bad = last_result.mismatch.first_bad,
            };
            if (stable_signature && *stable_signature == signature) {
                ++stable_failures;
            } else {
                stable_signature = signature;
                stable_failures = 1;
            }
            continue;
        }
        if (last_result.kind == AttemptKind::Inconclusive) {
            stable_signature.reset();
            stable_failures = 0;
            final_status = "INCONCLUSIVE_PRIME";
            final_exit = kExitSkip;
            break;
        }
        if (last_result.kind == AttemptKind::Timeout) {
            saw_timeout = true;
            stable_signature.reset();
            stable_failures = 0;
            continue;
        }
        if (last_result.kind == AttemptKind::Hung) {
            print_result("ERROR_HUNG", config, caps, kExitError,
                         last_result.reason, attempts_run, &last_result);
            std::_Exit(kExitError);
        }
        const bool enqueue_out_of_resources =
            last_result.reason.find("kernel_enqueue_CL_OUT_OF_RESOURCES") !=
            std::string::npos;
        const bool enqueue_allocation_failure =
            last_result.reason.find(
                "kernel_enqueue_CL_MEM_OBJECT_ALLOCATION_FAILURE") !=
            std::string::npos;
        if (enqueue_out_of_resources || enqueue_allocation_failure) {
            final_status = "SKIP_BACKING";
            final_exit = kExitSkip;
            last_result.reason =
                enqueue_out_of_resources
                    ? "userptr_import_failed_CL_OUT_OF_RESOURCES"
                    : "userptr_import_failed_"
                      "CL_MEM_OBJECT_ALLOCATION_FAILURE";
            break;
        }
        if (last_result.reason.find(
                "control_shared_usm_allocation_failed") !=
            std::string::npos) {
            final_status = "SKIP_BACKING";
            final_exit = kExitSkip;
            break;
        }
        final_status = "ERROR";
        final_exit = kExitError;
        break;
    }

    if (final_status == "INCONCLUSIVE") {
        if (stable_failures >= absl::GetFlag(FLAGS_confirm_failures)) {
            final_status = "FAIL_STABLE";
            final_exit = kExitDataFailure;
        } else if (stable_failures > 0) {
            final_status = "INCONCLUSIVE_MISMATCH";
        } else if (saw_timeout) {
            final_status = "INCONCLUSIVE_TIMEOUT";
        }
        if (final_status != "FAIL_STABLE") {
            final_exit = kExitSkip;
        }
    }

    auto unbind_result = core->unbind(memory);
    if (!unbind_result) {
        const std::string observed_status = final_status;
        const std::string observed_reason = last_result.reason;
        final_status = "ERROR_UNBIND";
        final_exit = kExitError;
        last_result.reason =
            "unbind_" + unbind_result.error().message() + "_after_" +
            observed_status + "_" + observed_reason;
    }

    return print_result(final_status, config, caps, final_exit,
                        last_result.reason, attempts_run, &last_result);
}
