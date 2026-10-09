#include "protocol.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <cuda_runtime.h>

#include <common/abseil_wrapper.hpp>
#include <umsh/core/backends/cuda/cpu.cuh>
#include <umsh/core/core.hpp>
#include <umsh/types.hpp>
#include <umsh/utils/arm64_attr_mmap.hpp>

using umsh::SharedMemory;
using umsh::backends::cuda::CudaCore;
using namespace umsh::correctness::cuda_policy_transfer;

ABSL_FLAG(std::string, direction, "cpu_to_gpu",
          "Transfer direction: cpu_to_gpu or gpu_to_cpu");
ABSL_FLAG(std::string, matrix_kind, "canonical",
          "Matrix namespace: canonical or raw");
ABSL_FLAG(std::string, write_type, "Alone",
          "Canonical write policy: Alone, ThenFlush, or Bypass");
ABSL_FLAG(std::string, read_type, "Alone",
          "Canonical read policy: Alone, AfterInvalidate, or Bypass");
ABSL_FLAG(std::string, write_implementation, "Auto",
          "Implementation registered under the canonical write policy");
ABSL_FLAG(std::string, read_implementation, "Auto",
          "Implementation registered under the canonical read policy");
ABSL_FLAG(std::string, raw_cpu_write, "None",
          "Raw CPU writer: NativeStore, FineFlush, or CoarseFlush");
ABSL_FLAG(std::string, raw_cpu_read, "None",
          "Raw CPU reader: NativeLoad, FineInvalidate, or CoarseInvalidate");
ABSL_FLAG(std::string, raw_cuda_read, "None",
          "Raw CUDA load: LdGlobal, LdCa, LdCg, or LdCv");
ABSL_FLAG(std::string, raw_cuda_write, "None",
          "Raw CUDA store: StGlobal, StCg, or StWt");
ABSL_FLAG(std::string, raw_cuda_post_write, "None",
          "Raw CUDA post-write ordering: None, DeviceFence, or SystemFence");
ABSL_FLAG(std::string, cpu_cache, "WriteBack",
          "CPU mapping policy: WriteBack, Uncached, or WriteCombined");
ABSL_FLAG(std::string, gpu_coherency, "RuntimeDefault",
          "GPU mapping coherency: RuntimeDefault, OneWayCC, TwoWayCC, or NoCC; "
          "Coherent/TwoWay/NonCoherent are deprecated input aliases");
ABSL_FLAG(std::string, gpu_cache, "RuntimeDefault",
          "GPU PTE cache policy: RuntimeDefault, Cached, or Uncached");
ABSL_FLAG(std::string, data_backing, "Core",
          "Data backing: Core, AttrMmap, or ExternalHost");
ABSL_FLAG(std::string, page_size, "Default",
          "CPU page policy: Default, HugePage, or THP");
ABSL_FLAG(std::string, shareability, "Inner",
          "AttrMmap ARM shareability: Inner or Outer");
ABSL_FLAG(std::uint64_t, bytes, 64 * 1024,
          "Data-plane bytes (positive multiple of 8)");
ABSL_FLAG(std::uint32_t, rounds, 20,
          "Transfers performed by one persistent kernel");
ABSL_FLAG(std::uint64_t, seed, 0x6a09e667f3bcc909ULL,
          "Deterministic payload seed");
ABSL_FLAG(std::uint32_t, max_read_attempts, 4,
          "Consumer snapshots after writer_issued in the first adaptive attempt");
ABSL_FLAG(std::uint64_t, read_backoff_iterations, 256,
          "Initial pause iterations between mismatching snapshots");
ABSL_FLAG(std::uint32_t, attempts, 4,
          "Adaptive attempts before an inconclusive result");
ABSL_FLAG(std::uint32_t, confirm_failures, 3,
          "Matching completed mismatches required for FAIL_STABLE");
ABSL_FLAG(std::uint64_t, timeout_ms, 2000,
          "Initial host timeout for each handshake phase");
ABSL_FLAG(double, timeout_scale, 2.0,
          "Per-attempt multiplier for timeouts and retry budgets");
ABSL_FLAG(std::uint64_t, gpu_spin_iterations, 10000000,
          "Initial bounded GPU polling iterations per handshake phase");
ABSL_FLAG(int, device, 0, "CUDA device index");
ABSL_FLAG(bool, allow_non_integrated, false,
          "Allow a CUDA device not reported as integrated (not an UMA claim)");
ABSL_FLAG(bool, list_policies, false,
          "Print the cross-platform taxonomy and CUDA implementation set");
ABSL_FLAG(std::string, log_dir, "./logs", "Log directory");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr");

namespace {

constexpr int kExitPass = 0;
constexpr int kExitDataFailure = 1;
constexpr int kExitSkip = 2;
constexpr int kExitError = 3;

enum class CpuWritePolicy { Normal, FlushFine };
enum class CpuReadPolicy { Normal, InvalFine };
enum class DataBacking { Core, AttrMmap, ExternalHost };
enum class MatrixKind { Canonical, Raw };

enum class AttemptKind {
    PassImmediate,
    PassConverged,
    DataMismatch,
    Timeout,
    Inconclusive,
    InfrastructureError,
    Hung,
};

struct VerifyResult {
    std::size_t bad_count = 0;
    std::size_t old_count = 0;
    std::size_t first_bad = 0;
    std::uint64_t first_observed = 0;

    [[nodiscard]] bool exact() const { return bad_count == 0; }

    [[nodiscard]] std::string classification(std::size_t words) const {
        if (exact()) return "exact";
        if (old_count == words) return "stale";
        if (old_count == bad_count) return "torn";
        return "corrupt";
    }
};

struct AttemptResult {
    AttemptKind kind = AttemptKind::InfrastructureError;
    std::string reason;
    std::uint32_t completed_rounds = 0;
    std::uint32_t round = 0;
    std::uint64_t read_attempts = 0;
    std::uint64_t post_issue_attempts = 0;
    bool writer_issued_observed = false;
    VerifyResult mismatch;
};

struct RuntimeConfig {
    MatrixKind matrix_kind = MatrixKind::Canonical;
    Direction direction = Direction::CpuToGpu;
    CpuWritePolicy cpu_write = CpuWritePolicy::Normal;
    CpuReadPolicy cpu_read = CpuReadPolicy::Normal;
    GpuReadMode gpu_read = GpuReadMode::Default;
    GpuWriteMode gpu_write = GpuWriteMode::Default;
    PostWriteFence gpu_post_write_fence = PostWriteFence::None;
    umsh::binding::CpuCachePolicy cpu_cache =
        umsh::binding::CpuCachePolicy::WriteBack;
    umsh::binding::GpuCachePolicy gpu_cache =
        umsh::binding::GpuCachePolicy::RuntimeDefault;
    std::optional<umsh::binding::Coherency> gpu_coherency;
    bool gpu_coherency_runtime_default = true;
    umsh::binding::PageSize page_size = umsh::binding::PageSize::Default;
    DataBacking backing = DataBacking::Core;
    umsh::utils::arm64_attr_mmap::Shareability shareability =
        umsh::utils::arm64_attr_mmap::Shareability::Inner;
    std::size_t bytes = 0;
    std::size_t words = 0;
    std::size_t backing_bytes = 0;
    std::size_t mapping_slot_stride = 0;
    std::uint32_t mapping_slots = 1;
    std::uintptr_t mapping_host = 0;
    std::uintptr_t mapping_device = 0;
    std::uint32_t rounds = 0;
    std::uint64_t seed = 0;
    int device = 0;
    std::string write_name;
    std::string read_name;
    std::string write_implementation_id;
    std::string read_implementation_id;
    std::string implementation_id;
    std::string platform_name = "unknown";
    int cuda_driver = 0;
    int cuda_runtime = 0;
    cudaDeviceProp device_prop{};
};

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class UnsupportedConfig : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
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

std::string canonical_requested_coherency(std::string value) {
    const std::string normalized = normalize(value);
    if (normalized == "runtimedefault" || normalized == "default") {
        return "RuntimeDefault";
    }
    if (normalized == "onewaycc" || normalized == "oneway" ||
        normalized == "onewaycoherent" || normalized == "coherent") {
        return "OneWayCC";
    }
    if (normalized == "twowaycc" || normalized == "twoway" ||
        normalized == "twowaycoherent" || normalized == "bidirectional") {
        return "TwoWayCC";
    }
    if (normalized == "nocc" || normalized == "noncoherent") return "NoCC";
    return value;
}

constexpr const char* kBoundary = "IntraKernel";
constexpr const char* kControlProtocol =
    "CoherentMappedSystemScopeAtomics_RelaxedWriterIssued";

const char* matrix_kind_name(MatrixKind kind) {
    return kind == MatrixKind::Canonical ? "canonical" : "raw";
}

const char* result_scope_name(MatrixKind kind) {
    return kind == MatrixKind::Canonical ? "CANONICAL" : "RAW_EXPERIMENTAL";
}

std::string joined_implementation_id(const std::string& write,
                                     const std::string& read) {
    return write + "__to__" + read;
}

struct RequestedPolicyIdentity {
    std::string write_name;
    std::string read_name;
    std::string write_implementation_id;
    std::string read_implementation_id;
};

RequestedPolicyIdentity requested_policy_identity(bool raw,
                                                   bool cpu_to_gpu) {
    RequestedPolicyIdentity identity;
    if (raw) {
        if (cpu_to_gpu) {
            const std::string write =
                normalize(absl::GetFlag(FLAGS_raw_cpu_write));
            const std::string read =
                normalize(absl::GetFlag(FLAGS_raw_cuda_read));
            if (write == "nativestore") {
                identity.write_name = "CpuNativeStore";
                identity.write_implementation_id = "cpu.native-store";
            } else if (write == "fineflush") {
                identity.write_name = "CpuFineFlush";
                identity.write_implementation_id = "cpu.fine-flush";
            }
            if (read == "ldglobal") {
                identity.read_name = "CudaLdGlobal";
                identity.read_implementation_id = "cuda.ld-global";
            } else if (read == "ldca") {
                identity.read_name = "CudaLdCa";
                identity.read_implementation_id = "cuda.ld-global-ca";
            } else if (read == "ldcg") {
                identity.read_name = "CudaLdCg";
                identity.read_implementation_id = "cuda.ld-global-cg";
            } else if (read == "ldcv") {
                identity.read_name = "CudaLdCv";
                identity.read_implementation_id = "cuda.ld-global-cv";
            }
        } else {
            const std::string write =
                normalize(absl::GetFlag(FLAGS_raw_cuda_write));
            const std::string fence =
                normalize(absl::GetFlag(FLAGS_raw_cuda_post_write));
            const std::string read =
                normalize(absl::GetFlag(FLAGS_raw_cpu_read));
            if (write == "stglobal") {
                identity.write_name = "CudaStGlobal";
                identity.write_implementation_id = "cuda.st-global";
            } else if (write == "stcg") {
                identity.write_name = "CudaStCg";
                identity.write_implementation_id = "cuda.st-global-cg";
            } else if (write == "stwt") {
                identity.write_name = "CudaStWt";
                identity.write_implementation_id = "cuda.st-global-wt";
            }
            if (fence == "devicefence") {
                identity.write_name += "DeviceFence";
                identity.write_implementation_id += "-device-fence";
            } else if (fence == "systemfence") {
                identity.write_name += "SystemFence";
                identity.write_implementation_id += "-system-fence";
            }
            if (read == "nativeload") {
                identity.read_name = "CpuNativeLoad";
                identity.read_implementation_id = "cpu.native-load";
            } else if (read == "fineinvalidate") {
                identity.read_name = "CpuFineInvalidate";
                identity.read_implementation_id = "cpu.fine-invalidate";
            }
        }
    } else if (cpu_to_gpu) {
        const std::string write = normalize(absl::GetFlag(FLAGS_write_type));
        const std::string read = normalize(absl::GetFlag(FLAGS_read_type));
        if (write == "alone" || write == "normal" ||
            write == "writealone") {
            identity.write_name = "Alone";
            identity.write_implementation_id = "cuda.cpu.write.alone";
        } else if (write == "thenflush" || write == "flushfine" ||
                   write == "flushcoarse") {
            identity.write_name = "ThenFlush";
            const std::string implementation =
                normalize(absl::GetFlag(FLAGS_write_implementation));
            if (write != "flushcoarse" && implementation != "coarse" &&
                implementation != "coarseflush") {
                identity.write_implementation_id =
                    "cuda.cpu.dc.cvac.flush.fine";
            }
        } else if (write == "bypass") {
            identity.write_name = "Bypass";
        }
        if (read == "alone" || read == "normal" || read == "default" ||
            read == "readalone") {
            identity.read_name = "Alone";
            identity.read_implementation_id = "cuda.gpu.read.alone";
        } else if (read == "afterinvalidate" || read == "invalthread" ||
                   read == "invalblock") {
            identity.read_name = "AfterInvalidate";
        } else if (read == "bypass") {
            identity.read_name = "Bypass";
        }
    } else {
        const std::string write = normalize(absl::GetFlag(FLAGS_write_type));
        const std::string read = normalize(absl::GetFlag(FLAGS_read_type));
        if (write == "alone" || write == "normal" || write == "default" ||
            write == "writealone") {
            identity.write_name = "Alone";
            identity.write_implementation_id = "cuda.gpu.write.alone";
        } else if (write == "thenflush" || write == "flushthread" ||
                   write == "flushblock") {
            identity.write_name = "ThenFlush";
        } else if (write == "bypass") {
            identity.write_name = "Bypass";
        }
        if (read == "alone" || read == "normal" || read == "readalone") {
            identity.read_name = "Alone";
            identity.read_implementation_id = "cuda.cpu.read.alone";
        } else if (read == "afterinvalidate" || read == "invalfine" ||
                   read == "invalcoarse") {
            identity.read_name = "AfterInvalidate";
            const std::string implementation =
                normalize(absl::GetFlag(FLAGS_read_implementation));
            if (read != "invalcoarse" && implementation != "coarse" &&
                implementation != "coarseinvalidate") {
                identity.read_implementation_id =
                    "cuda.cpu.dc.civac.invalidate.fine";
            }
        } else if (read == "bypass") {
            identity.read_name = "Bypass";
        }
    }

    if (identity.write_name.empty()) {
        identity.write_name = raw
                                  ? (cpu_to_gpu
                                         ? absl::GetFlag(FLAGS_raw_cpu_write)
                                         : absl::GetFlag(FLAGS_raw_cuda_write))
                                  : absl::GetFlag(FLAGS_write_type);
    }
    if (identity.read_name.empty()) {
        identity.read_name = raw
                                 ? (cpu_to_gpu
                                        ? absl::GetFlag(FLAGS_raw_cuda_read)
                                        : absl::GetFlag(FLAGS_raw_cpu_read))
                                 : absl::GetFlag(FLAGS_read_type);
    }
    return identity;
}

int print_requested_result(const std::string& status, int exit_code,
                           const std::string& reason) {
    const bool raw = normalize(absl::GetFlag(FLAGS_matrix_kind)) == "raw";
    const bool cpu_to_gpu =
        normalize(absl::GetFlag(FLAGS_direction)) == "cputogpu";
    const RequestedPolicyIdentity identity =
        requested_policy_identity(raw, cpu_to_gpu);
    std::cout << "RESULT status=" << status
              << " transfer=unknown backend=CUDA"
              << " matrix_kind=" << (raw ? "raw" : "canonical")
              << " result_scope="
              << (raw ? "RAW_EXPERIMENTAL" : "CANONICAL")
              << " boundary=" << kBoundary
              << " control_protocol=" << kControlProtocol
              << " direction=" << token(absl::GetFlag(FLAGS_direction))
              << " write_type=" << token(identity.write_name)
              << " read_type=" << token(identity.read_name)
              << " write_implementation_id="
              << token(identity.write_implementation_id)
              << " read_implementation_id="
              << token(identity.read_implementation_id)
              << " implementation_id="
              << token(joined_implementation_id(
                     identity.write_implementation_id,
                     identity.read_implementation_id))
              << " cpu_cache=" << token(absl::GetFlag(FLAGS_cpu_cache))
              << " gpu_coherency_requested="
              << token(canonical_requested_coherency(
                     absl::GetFlag(FLAGS_gpu_coherency)))
              << " gpu_coherency="
              << (canonical_requested_coherency(
                      absl::GetFlag(FLAGS_gpu_coherency)) == "RuntimeDefault"
                      ? "Unresolved"
                      : token(canonical_requested_coherency(
                            absl::GetFlag(FLAGS_gpu_coherency))))
              << " gpu_cache=" << token(absl::GetFlag(FLAGS_gpu_cache))
              << " data_backing="
              << token(absl::GetFlag(FLAGS_data_backing))
              << " page_size=" << token(absl::GetFlag(FLAGS_page_size))
              << " shareability="
              << token(absl::GetFlag(FLAGS_shareability))
              << " bytes=" << absl::GetFlag(FLAGS_bytes)
              << " mapping_host=0"
              << " mapping_device=0"
              << " mapping_backing="
              << token(absl::GetFlag(FLAGS_data_backing))
              << " mapping_bytes=0"
              << " mapping_page_size=unknown"
              << " cpu_backing_semantics=unallocated"
              << " rounds=" << absl::GetFlag(FLAGS_rounds)
              << " seed=0x" << std::hex << absl::GetFlag(FLAGS_seed)
              << std::dec
              << " verdict_scope=persistent_kernel_before_ack"
              << " reason=" << token(reason) << '\n'
              << std::flush;
    return exit_code;
}

std::string cuda_version_string(int version) {
    if (version <= 0) return "unknown";
    std::ostringstream out;
    out << version / 1000 << '.' << (version % 1000) / 10;
    return out.str();
}

std::string cuda_error_string(cudaError_t error) {
    std::ostringstream out;
    out << cudaGetErrorName(error) << ':' << cudaGetErrorString(error);
    return token(out.str());
}

const char* direction_name(Direction direction) {
    return direction == Direction::CpuToGpu ? "cpu_to_gpu" : "gpu_to_cpu";
}

const char* backing_name(DataBacking backing) {
    switch (backing) {
        case DataBacking::Core: return "Core";
        case DataBacking::AttrMmap: return "AttrMmap";
        case DataBacking::ExternalHost: return "ExternalHost";
    }
    return "Unknown";
}

std::string gpu_coherency_name(const RuntimeConfig& config) {
    if (!config.gpu_coherency) return "Unresolved";
    return umsh::binding::get_coherency_name(*config.gpu_coherency);
}

std::string gpu_coherency_requested_name(const RuntimeConfig& config) {
    if (config.gpu_coherency_runtime_default) return "RuntimeDefault";
    if (!config.gpu_coherency) return "Unresolved";
    return umsh::binding::get_coherency_name(*config.gpu_coherency);
}

const char* cpu_backing_semantics(const RuntimeConfig& config) {
    if (config.backing == DataBacking::ExternalHost) {
        return config.cpu_cache ==
                       umsh::binding::CpuCachePolicy::WriteCombined
                   ? "CudaHostAllocMappedWriteCombinedRequested"
                   : "CudaHostAllocMappedRuntimeDefault";
    }
    if (config.backing == DataBacking::AttrMmap) {
        return config.cpu_cache == umsh::binding::CpuCachePolicy::Uncached
                   ? "AttrMmapUncached"
                   : "AttrMmapWriteBack";
    }
    return config.cpu_cache == umsh::binding::CpuCachePolicy::Uncached
               ? "CoreUncachedModule"
               : "CoreWriteBackMmap";
}

const char* shareability_name(
    umsh::utils::arm64_attr_mmap::Shareability shareability) {
    return shareability == umsh::utils::arm64_attr_mmap::Shareability::Inner
               ? "Inner"
               : "Outer";
}

void print_policy_manifest() {
    std::cout
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_write "
           "name=Alone implementation_id=cuda.cpu.write.alone supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_write "
           "name=ThenFlush implementation_id=cuda.cpu.dc.cvac.flush.fine supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_write "
           "name=Bypass implementation_id=none supported=0 "
           "reason=cpu_bypass_requires_registered_DMA\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_read "
           "name=Alone implementation_id=cuda.cpu.read.alone supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_read "
           "name=AfterInvalidate implementation_id=cuda.cpu.dc.civac.invalidate.fine supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=cpu_read "
           "name=Bypass implementation_id=none supported=0 "
           "reason=cpu_bypass_requires_registered_DMA\n"
        << "POLICY backend=CUDA axis=cpu_cache name=WriteBack supported=1\n"
        << "POLICY backend=CUDA axis=cpu_cache name=Uncached supported=1 "
           "implementation=AttrMmap_only_for_stock_path\n"
        << "POLICY backend=CUDA axis=cpu_cache name=WriteCombined "
           "supported=1 implementation=ExternalHost_cudaHostAlloc_flag\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_read "
           "name=Alone implementation_id=cuda.gpu.read.alone supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_read "
           "name=Bypass implementation_id=none supported=0 "
           "reason=ptx_cv_is_not_proven_full_cache_bypass\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_read "
           "name=AfterInvalidate implementation_id=none supported=0 "
           "reason=no_documented_cuda_gpu_invalidate\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_write "
           "name=Alone implementation_id=cuda.gpu.write.alone supported=1\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_write "
           "name=Bypass implementation_id=none supported=0 "
           "reason=ptx_wt_is_not_proven_full_cache_bypass\n"
        << "POLICY backend=CUDA matrix_kind=canonical axis=gpu_write "
           "name=ThenFlush implementation_id=none supported=0 "
           "reason=threadfence_is_ordering_not_documented_cache_flush\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=cpu_write name=NativeStore implementation_id=cpu.native-store supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=cpu_write name=FineFlush implementation_id=cpu.fine-flush supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=cpu_read name=NativeLoad implementation_id=cpu.native-load supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=cpu_read name=FineInvalidate implementation_id=cpu.fine-invalidate supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_read name=LdGlobal implementation_id=cuda.ld-global supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_read name=LdCa implementation_id=cuda.ld-global-ca supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_read name=LdCg implementation_id=cuda.ld-global-cg supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_read name=LdCv implementation_id=cuda.ld-global-cv supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_write name=StGlobal implementation_id=cuda.st-global supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_write name=StCg implementation_id=cuda.st-global-cg supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=gpu_write name=StWt implementation_id=cuda.st-global-wt supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=post_write name=None implementation_id=none supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=post_write name=DeviceFence implementation_id=cuda.device-fence supported=1\n"
        << "POLICY backend=CUDA matrix_kind=raw result_scope=RAW_EXPERIMENTAL "
           "axis=post_write name=SystemFence implementation_id=cuda.system-fence supported=1\n"
        << "POLICY backend=CUDA axis=gpu_pte_coherency name=RuntimeDefault "
           "supported=1 implementation=stock_cuda_runtime\n"
        << "POLICY backend=CUDA axis=gpu_pte_coherency name=OneWayCC "
           "supported=1 implementation=patched_uvm_SYS_NONCOH "
           "semantics=one_way_CC\n"
        << "POLICY backend=CUDA axis=gpu_pte_coherency name=TwoWayCC "
           "supported=1 implementation=patched_uvm_SYS_COH "
           "semantics=two_way_CC\n"
        << "POLICY backend=CUDA axis=gpu_pte_coherency name=NoCC "
           "supported=0 reason=NoCC_mapping_not_implemented\n"
        << "POLICY backend=CUDA axis=gpu_pte_cache name=RuntimeDefault "
           "supported=1 implementation=stock_cuda_runtime\n"
        << "POLICY backend=CUDA axis=gpu_pte_cache name=Cached "
           "supported=1 implementation=patched_uvm_force_cached\n"
        << "POLICY backend=CUDA axis=gpu_pte_cache name=Uncached "
           "supported=1 implementation=patched_uvm_force_uncached\n"
        << "POLICY backend=CUDA axis=data_backing name=Core supported=1\n"
        << "POLICY backend=CUDA axis=data_backing name=AttrMmap supported=1\n"
        << "POLICY backend=CUDA axis=data_backing name=ExternalHost "
           "supported=1 implementation=cudaHostAllocMapped\n";
}

RuntimeConfig parse_config() {
    RuntimeConfig config;
    const std::string matrix_kind =
        normalize(absl::GetFlag(FLAGS_matrix_kind));
    if (matrix_kind == "canonical") {
        config.matrix_kind = MatrixKind::Canonical;
    } else if (matrix_kind == "raw") {
        config.matrix_kind = MatrixKind::Raw;
    } else {
        throw ConfigError("matrix_kind must be canonical or raw");
    }
    const std::string direction = normalize(absl::GetFlag(FLAGS_direction));
    if (direction == "cputogpu") {
        config.direction = Direction::CpuToGpu;
    } else if (direction == "gputocpu") {
        config.direction = Direction::GpuToCpu;
    } else {
        throw ConfigError("direction must be cpu_to_gpu or gpu_to_cpu");
    }

    const std::string cpu_cache = normalize(absl::GetFlag(FLAGS_cpu_cache));
    if (cpu_cache == "writeback" || cpu_cache == "wb") {
        config.cpu_cache = umsh::binding::CpuCachePolicy::WriteBack;
    } else if (cpu_cache == "uncached" || cpu_cache == "uc") {
        config.cpu_cache = umsh::binding::CpuCachePolicy::Uncached;
    } else if (cpu_cache == "writecombined" || cpu_cache == "wc") {
        config.cpu_cache = umsh::binding::CpuCachePolicy::WriteCombined;
    } else {
        throw ConfigError(
            "cpu_cache must be WriteBack, Uncached, or WriteCombined");
    }

    const std::string gpu_cache = normalize(absl::GetFlag(FLAGS_gpu_cache));
    if (gpu_cache == "runtimedefault" || gpu_cache == "default") {
        config.gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault;
    } else if (gpu_cache == "cached") {
        config.gpu_cache = umsh::binding::GpuCachePolicy::Cached;
    } else if (gpu_cache == "uncached") {
        config.gpu_cache = umsh::binding::GpuCachePolicy::Uncached;
    } else {
        throw ConfigError(
            "gpu_cache must be RuntimeDefault, Cached, or Uncached");
    }

    const std::string coherency =
        normalize(absl::GetFlag(FLAGS_gpu_coherency));
    if (coherency == "runtimedefault" || coherency == "default") {
        config.gpu_coherency.reset();
        config.gpu_coherency_runtime_default = true;
    } else if (coherency == "onewaycc" || coherency == "oneway" ||
               coherency == "onewaycoherent" || coherency == "coherent") {
        config.gpu_coherency = umsh::binding::Coherency::OneWayCC;
        config.gpu_coherency_runtime_default = false;
    } else if (coherency == "twowaycc" || coherency == "twoway" ||
               coherency == "twowaycoherent" ||
               coherency == "bidirectional") {
        config.gpu_coherency = umsh::binding::Coherency::TwoWayCC;
        config.gpu_coherency_runtime_default = false;
    } else if (coherency == "nocc" || coherency == "noncoherent") {
        config.gpu_coherency = umsh::binding::Coherency::NoCC;
        config.gpu_coherency_runtime_default = false;
    } else {
        throw ConfigError(
            "gpu_coherency must be RuntimeDefault, OneWayCC, TwoWayCC, or NoCC");
    }

    const std::string backing =
        normalize(absl::GetFlag(FLAGS_data_backing));
    if (backing == "core") {
        config.backing = DataBacking::Core;
    } else if (backing == "attrmmap" || backing == "armattr") {
        config.backing = DataBacking::AttrMmap;
    } else if (backing == "externalhost" || backing == "external") {
        config.backing = DataBacking::ExternalHost;
    } else {
        throw ConfigError(
            "data_backing must be Core, AttrMmap, or ExternalHost");
    }

    const std::string page_size =
        normalize(absl::GetFlag(FLAGS_page_size));
    if (page_size == "default" || page_size == "4k") {
        config.page_size = umsh::binding::PageSize::Default;
    } else if (page_size == "hugepage" || page_size == "2m") {
        config.page_size = umsh::binding::PageSize::HugePage;
    } else if (page_size == "thp") {
        config.page_size = umsh::binding::PageSize::THP;
    } else {
        throw ConfigError("page_size must be Default, HugePage, or THP");
    }

    const std::string shareability =
        normalize(absl::GetFlag(FLAGS_shareability));
    if (shareability == "inner") {
        config.shareability =
            umsh::utils::arm64_attr_mmap::Shareability::Inner;
    } else if (shareability == "outer") {
        config.shareability =
            umsh::utils::arm64_attr_mmap::Shareability::Outer;
    } else {
        throw ConfigError("shareability must be Inner or Outer");
    }

    if (config.backing != DataBacking::Core &&
        config.page_size == umsh::binding::PageSize::THP) {
        throw UnsupportedConfig(
            "selected_data_backing_does_not_implement_THP");
    }
#if !defined(__aarch64__)
    if (config.backing != DataBacking::Core) {
        throw UnsupportedConfig(
            "selected_data_backing_requires_aarch64");
    }
#endif

    const bool runtime_cache =
        config.gpu_cache == umsh::binding::GpuCachePolicy::RuntimeDefault;
    const bool runtime_coherency = !config.gpu_coherency.has_value();
    if (config.gpu_coherency ==
        umsh::binding::Coherency::NoCC) {
        throw UnsupportedConfig(
            "NoCC_mapping_not_implemented");
    }
    if (runtime_cache != runtime_coherency) {
        throw UnsupportedConfig(
            "gpu_cache_and_gpu_coherency_must_both_be_RuntimeDefault_or_explicit");
    }
    if (runtime_cache) {
        if (config.backing == DataBacking::ExternalHost) {
            throw UnsupportedConfig(
                "RuntimeDefault_requires_Core_or_AttrMmap_backing");
        }
        if (config.cpu_cache ==
            umsh::binding::CpuCachePolicy::WriteCombined) {
            throw UnsupportedConfig(
                "WriteCombined_requires_ExternalHost_backing");
        }
    } else {
        if (config.backing != DataBacking::ExternalHost) {
            throw UnsupportedConfig(
                "patched_gpu_mapping_requires_ExternalHost_backing");
        }
        if (config.page_size != umsh::binding::PageSize::Default) {
            throw UnsupportedConfig(
                "ExternalHost_uses_runtime_page_size_and_requires_Default");
        }
        if (config.cpu_cache == umsh::binding::CpuCachePolicy::Uncached) {
            throw UnsupportedConfig(
                "ExternalHost_cannot_request_true_Uncached_CPU_mapping;use_WriteCombined");
        }
    }

    if (config.matrix_kind == MatrixKind::Canonical) {
        const std::string write =
            normalize(absl::GetFlag(FLAGS_write_type));
        const std::string read = normalize(absl::GetFlag(FLAGS_read_type));
        const std::string write_impl =
            normalize(absl::GetFlag(FLAGS_write_implementation));
        const std::string read_impl =
            normalize(absl::GetFlag(FLAGS_read_implementation));

        if (config.direction == Direction::CpuToGpu) {
            if (write == "alone" || write == "normal" ||
                write == "writealone") {
                if (write_impl != "auto" && write_impl != "native" &&
                    write_impl != "nativestore" && write_impl != "normal") {
                    throw UnsupportedConfig(
                        "canonical_WriteAlone_has_no_requested_CPU_implementation:" +
                        write_impl);
                }
                config.cpu_write = CpuWritePolicy::Normal;
                config.write_name = "Alone";
                config.write_implementation_id = "cuda.cpu.write.alone";
            } else if (write == "thenflush" || write == "flushfine" ||
                       write == "flushcoarse") {
                const bool coarse =
                    write == "flushcoarse" || write_impl == "coarse" ||
                    write_impl == "coarseflush";
                if (coarse) {
                    throw UnsupportedConfig(
                        "canonical_CPU_ThenFlush_Coarse_not_implemented");
                }
                if (write_impl != "auto" && write_impl != "fine" &&
                    write_impl != "fineflush") {
                    throw UnsupportedConfig(
                        "canonical_ThenFlush_has_no_requested_CPU_implementation:" +
                        write_impl);
                }
                config.cpu_write = CpuWritePolicy::FlushFine;
                config.write_name = "ThenFlush";
                config.write_implementation_id =
                    "cuda.cpu.dc.cvac.flush.fine";
            } else if (write == "bypass") {
                throw UnsupportedConfig(
                    "canonical_CUDA_CPU_WriteBypass_requires_registered_DMA;"
                    "Uncached_plus_ordinary_store_is_WriteAlone");
            } else {
                throw UnsupportedConfig("unsupported_canonical_CPU_write_type:" +
                                        write);
            }

            if (read == "alone" || read == "normal" || read == "default" ||
                read == "readalone") {
                if (read_impl != "auto" && read_impl != "native" &&
                    read_impl != "nativeload" && read_impl != "normal") {
                    throw UnsupportedConfig(
                        "canonical_ReadAlone_has_no_requested_CUDA_implementation:" +
                        read_impl);
                }
                config.gpu_read = GpuReadMode::Default;
                config.read_name = "Alone";
                config.read_implementation_id = "cuda.gpu.read.alone";
            } else if (read == "bypass") {
                throw UnsupportedConfig(
                    "canonical_CUDA_GPU_ReadBypass_not_supported;no_fallback");
            } else if (read == "afterinvalidate" ||
                       read == "invalthread" || read == "invalblock") {
                throw UnsupportedConfig(
                    "canonical_CUDA_GPU_AfterInvalidate_not_supported;no_fallback");
            } else if (read == "l1l2" || read == "l2only" ||
                       read == "volatile" || read == "cacheall" ||
                       read == "cacheglobal" || read == "cached" ||
                       read == "ca" || read == "cg" || read == "cv") {
                throw UnsupportedConfig(
                    "CUDA_cache_operator_requires_matrix_kind_raw_and_raw_cuda_read");
            } else {
                throw UnsupportedConfig("unsupported_canonical_GPU_read_type:" +
                                        read);
            }
        } else {
            if (write == "alone" || write == "normal" ||
                write == "default" || write == "writealone") {
                if (write_impl != "auto" && write_impl != "native" &&
                    write_impl != "nativestore" && write_impl != "normal") {
                    throw UnsupportedConfig(
                        "canonical_WriteAlone_has_no_requested_CUDA_implementation:" +
                        write_impl);
                }
                config.gpu_write = GpuWriteMode::Default;
                config.write_name = "Alone";
                config.write_implementation_id = "cuda.gpu.write.alone";
            } else if (write == "bypass") {
                throw UnsupportedConfig(
                    "canonical_CUDA_GPU_WriteBypass_not_supported;no_fallback");
            } else if (write == "thenflush" || write == "flushthread" ||
                       write == "flushblock") {
                throw UnsupportedConfig(
                    "canonical_CUDA_GPU_ThenFlush_not_supported;"
                    "threadfence_is_not_cache_flush;no_fallback");
            } else if (write == "l2only" || write == "writethrough" ||
                       write == "cg" || write == "wt" ||
                       write == "normalfence" ||
                       write == "l2onlyfence" ||
                       write == "cacheglobalfence" ||
                       write == "writethroughfence") {
                throw UnsupportedConfig(
                    "CUDA_cache_operator_or_fence_requires_matrix_kind_raw_and_raw_cuda_write");
            } else {
                throw UnsupportedConfig("unsupported_canonical_GPU_write_type:" +
                                        write);
            }

            if (read == "alone" || read == "normal" ||
                read == "readalone") {
                if (read_impl != "auto" && read_impl != "native" &&
                    read_impl != "nativeload" && read_impl != "normal") {
                    throw UnsupportedConfig(
                        "canonical_ReadAlone_has_no_requested_CPU_implementation:" +
                        read_impl);
                }
                config.cpu_read = CpuReadPolicy::Normal;
                config.read_name = "Alone";
                config.read_implementation_id = "cuda.cpu.read.alone";
            } else if (read == "afterinvalidate" || read == "invalfine" ||
                       read == "invalcoarse") {
                const bool coarse =
                    read == "invalcoarse" || read_impl == "coarse" ||
                    read_impl == "coarseinvalidate";
                if (coarse) {
                    throw UnsupportedConfig(
                        "canonical_CPU_AfterInvalidate_Coarse_not_implemented");
                }
                if (read_impl != "auto" && read_impl != "fine" &&
                    read_impl != "fineinvalidate") {
                    throw UnsupportedConfig(
                        "canonical_AfterInvalidate_has_no_requested_CPU_implementation:" +
                        read_impl);
                }
                config.cpu_read = CpuReadPolicy::InvalFine;
                config.read_name = "AfterInvalidate";
                config.read_implementation_id =
                    "cuda.cpu.dc.civac.invalidate.fine";
            } else if (read == "bypass") {
                throw UnsupportedConfig(
                    "canonical_CUDA_CPU_ReadBypass_requires_registered_DMA;"
                    "Uncached_plus_ordinary_load_is_ReadAlone");
            } else {
                throw UnsupportedConfig("unsupported_canonical_CPU_read_type:" +
                                        read);
            }
        }
    } else {
        if (normalize(absl::GetFlag(FLAGS_write_type)) != "alone" ||
            normalize(absl::GetFlag(FLAGS_read_type)) != "alone" ||
            normalize(absl::GetFlag(FLAGS_write_implementation)) != "auto" ||
            normalize(absl::GetFlag(FLAGS_read_implementation)) != "auto") {
            throw ConfigError(
                "raw_matrix_does_not_accept_canonical_write_type_read_type_"
                "or_implementation_flags");
        }

        const std::string raw_cpu_write =
            normalize(absl::GetFlag(FLAGS_raw_cpu_write));
        const std::string raw_cpu_read =
            normalize(absl::GetFlag(FLAGS_raw_cpu_read));
        const std::string raw_cuda_read =
            normalize(absl::GetFlag(FLAGS_raw_cuda_read));
        const std::string raw_cuda_write =
            normalize(absl::GetFlag(FLAGS_raw_cuda_write));
        const std::string raw_post_write =
            normalize(absl::GetFlag(FLAGS_raw_cuda_post_write));

        if (config.direction == Direction::CpuToGpu) {
            if (raw_cpu_read != "none" || raw_cuda_write != "none" ||
                raw_post_write != "none") {
                throw ConfigError(
                    "cpu_to_gpu_raw_matrix_accepts_only_raw_cpu_write_and_raw_cuda_read");
            }
            if (raw_cpu_write == "nativestore") {
                config.cpu_write = CpuWritePolicy::Normal;
                config.write_name = "CpuNativeStore";
                config.write_implementation_id = "cpu.native-store";
            } else if (raw_cpu_write == "fineflush") {
                config.cpu_write = CpuWritePolicy::FlushFine;
                config.write_name = "CpuFineFlush";
                config.write_implementation_id = "cpu.fine-flush";
            } else if (raw_cpu_write == "coarseflush") {
                throw UnsupportedConfig("raw_CPU_CoarseFlush_not_implemented");
            } else {
                throw ConfigError(
                    "raw_cpu_write must be NativeStore, FineFlush, or CoarseFlush");
            }

            if (raw_cuda_read == "ldglobal") {
                config.gpu_read = GpuReadMode::Default;
                config.read_name = "CudaLdGlobal";
                config.read_implementation_id = "cuda.ld-global";
            } else if (raw_cuda_read == "ldca") {
                config.gpu_read = GpuReadMode::L1L2;
                config.read_name = "CudaLdCa";
                config.read_implementation_id = "cuda.ld-global-ca";
            } else if (raw_cuda_read == "ldcg") {
                config.gpu_read = GpuReadMode::L2Only;
                config.read_name = "CudaLdCg";
                config.read_implementation_id = "cuda.ld-global-cg";
            } else if (raw_cuda_read == "ldcv") {
                config.gpu_read = GpuReadMode::Volatile;
                config.read_name = "CudaLdCv";
                config.read_implementation_id = "cuda.ld-global-cv";
            } else {
                throw ConfigError(
                    "raw_cuda_read must be LdGlobal, LdCa, LdCg, or LdCv");
            }
        } else {
            if (raw_cpu_write != "none" || raw_cuda_read != "none") {
                throw ConfigError(
                    "gpu_to_cpu_raw_matrix_accepts_only_raw_cuda_write_"
                    "raw_cuda_post_write_and_raw_cpu_read");
            }
            if (raw_cuda_write == "stglobal") {
                config.gpu_write = GpuWriteMode::Default;
                config.write_name = "CudaStGlobal";
                config.write_implementation_id = "cuda.st-global";
            } else if (raw_cuda_write == "stcg") {
                config.gpu_write = GpuWriteMode::L2Only;
                config.write_name = "CudaStCg";
                config.write_implementation_id = "cuda.st-global-cg";
            } else if (raw_cuda_write == "stwt") {
                config.gpu_write = GpuWriteMode::WriteThrough;
                config.write_name = "CudaStWt";
                config.write_implementation_id = "cuda.st-global-wt";
            } else {
                throw ConfigError(
                    "raw_cuda_write must be StGlobal, StCg, or StWt");
            }

            if (raw_post_write == "none") {
                config.gpu_post_write_fence = PostWriteFence::None;
            } else if (raw_post_write == "devicefence") {
                config.gpu_post_write_fence = PostWriteFence::Device;
                config.write_name += "DeviceFence";
                config.write_implementation_id += "-device-fence";
            } else if (raw_post_write == "systemfence") {
                config.gpu_post_write_fence = PostWriteFence::System;
                config.write_name += "SystemFence";
                config.write_implementation_id += "-system-fence";
            } else {
                throw ConfigError(
                    "raw_cuda_post_write must be None, DeviceFence, or SystemFence");
            }

            if (raw_cpu_read == "nativeload") {
                config.cpu_read = CpuReadPolicy::Normal;
                config.read_name = "CpuNativeLoad";
                config.read_implementation_id = "cpu.native-load";
            } else if (raw_cpu_read == "fineinvalidate") {
                config.cpu_read = CpuReadPolicy::InvalFine;
                config.read_name = "CpuFineInvalidate";
                config.read_implementation_id = "cpu.fine-invalidate";
            } else if (raw_cpu_read == "coarseinvalidate") {
                throw UnsupportedConfig(
                    "raw_CPU_CoarseInvalidate_not_implemented");
            } else {
                throw ConfigError(
                    "raw_cpu_read must be NativeLoad, FineInvalidate, or CoarseInvalidate");
            }
        }
    }

    if (config.cpu_cache != umsh::binding::CpuCachePolicy::WriteBack &&
        config.cpu_write == CpuWritePolicy::FlushFine) {
        throw UnsupportedConfig("FineFlush_requires_WriteBack_CPU_mapping");
    }
    if (config.cpu_cache != umsh::binding::CpuCachePolicy::WriteBack &&
        config.cpu_read == CpuReadPolicy::InvalFine) {
        throw UnsupportedConfig(
            "FineInvalidate_requires_WriteBack_CPU_mapping");
    }
    config.implementation_id = joined_implementation_id(
        config.write_implementation_id, config.read_implementation_id);

    const std::uint64_t bytes = absl::GetFlag(FLAGS_bytes);
    if (bytes == 0 || (bytes % sizeof(std::uint64_t)) != 0 ||
        bytes > std::numeric_limits<std::size_t>::max()) {
        throw ConfigError("bytes must be a positive multiple of 8");
    }
    if (absl::GetFlag(FLAGS_rounds) == 0 ||
        absl::GetFlag(FLAGS_attempts) == 0 ||
        absl::GetFlag(FLAGS_max_read_attempts) == 0 ||
        absl::GetFlag(FLAGS_confirm_failures) == 0) {
        throw ConfigError(
            "rounds, attempts, max_read_attempts, and confirm_failures must be non-zero");
    }
    if (absl::GetFlag(FLAGS_confirm_failures) >
        absl::GetFlag(FLAGS_attempts)) {
        throw ConfigError("confirm_failures cannot exceed attempts");
    }
    if (absl::GetFlag(FLAGS_timeout_ms) == 0 ||
        absl::GetFlag(FLAGS_gpu_spin_iterations) == 0) {
        throw ConfigError("timeout_ms and gpu_spin_iterations must be non-zero");
    }
    const double timeout_scale = absl::GetFlag(FLAGS_timeout_scale);
    if (!std::isfinite(timeout_scale) || timeout_scale < 1.0) {
        throw ConfigError("timeout_scale must be finite and at least 1.0");
    }
    const auto attempts = absl::GetFlag(FLAGS_attempts);
    const auto rounds = absl::GetFlag(FLAGS_rounds);
    const unsigned __int128 last_transfer =
        1 + static_cast<unsigned __int128>(attempts - 1) *
                (static_cast<unsigned __int128>(rounds) + 2) +
        rounds;
    if (last_transfer > std::numeric_limits<std::uint32_t>::max()) {
        throw ConfigError(
            "attempts and rounds make the 32-bit handshake epoch wrap");
    }

    config.bytes = static_cast<std::size_t>(bytes);
    config.words = config.bytes / sizeof(std::uint64_t);
    config.rounds = absl::GetFlag(FLAGS_rounds);
    config.seed = absl::GetFlag(FLAGS_seed);
    config.device = absl::GetFlag(FLAGS_device);
    return config;
}

std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::uint64_t pattern_value(std::uint64_t seed, std::uint64_t transfer,
                            std::size_t index) {
    return mix64(seed ^ (transfer * 0xd6e8feb86659fd93ULL) ^
                 (index * 0xa0761d6478bd642fULL));
}

template <typename T>
T cpu_control_load(const T* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

template <typename T>
void cpu_control_store(T* ptr, T value) {
    __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}

template <typename T>
T cpu_control_load_relaxed(const T* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

template <typename T>
void cpu_control_store_relaxed(T* ptr, T value) {
    __atomic_store_n(ptr, value, __ATOMIC_RELAXED);
}

template <typename T>
class CudaMappedHostAllocation {
public:
    explicit CudaMappedHostAllocation(std::size_t count) : count_(count) {
        cudaError_t error = cudaHostAlloc(
            reinterpret_cast<void**>(&host_), sizeof(T) * count_,
            cudaHostAllocMapped);
        if (error != cudaSuccess) {
            throw std::runtime_error("cudaHostAlloc_control:" +
                                     cuda_error_string(error));
        }
        error = cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&device_), host_, 0);
        if (error != cudaSuccess) {
            cudaFreeHost(host_);
            host_ = nullptr;
            throw std::runtime_error("cudaHostGetDevicePointer_control:" +
                                     cuda_error_string(error));
        }
        std::memset(host_, 0, sizeof(T) * count_);
    }

    ~CudaMappedHostAllocation() {
        if (host_ != nullptr) cudaFreeHost(host_);
    }

    CudaMappedHostAllocation(const CudaMappedHostAllocation&) = delete;
    CudaMappedHostAllocation& operator=(const CudaMappedHostAllocation&) =
        delete;

    [[nodiscard]] T* host() const { return host_; }
    [[nodiscard]] T* device() const { return device_; }
    [[nodiscard]] std::size_t count() const { return count_; }
    void clear() { std::memset(host_, 0, sizeof(T) * count_); }
    void abandon() { host_ = nullptr; }

private:
    T* host_ = nullptr;
    T* device_ = nullptr;
    std::size_t count_ = 0;
};

class DataAllocation {
public:
    DataAllocation(CudaCore& core, const RuntimeConfig& config)
        : core_(core),
          backing_(config.backing) {
        if (!config.gpu_coherency) {
            throw ConfigError("effective_GPU_coherency_not_resolved");
        }
        const umsh::binding::BindOptions bind_options{
            .page_size = config.page_size,
            .cpu_cache = config.cpu_cache,
            .gpu_cache = config.gpu_cache,
            .coherency = *config.gpu_coherency,
        };
        memory_.size = config.bytes;
        memory_.binding = {
            .requested = bind_options,
            .effective = bind_options,
            .backing = umsh::binding::BackingKind::CudaRegisteredHost,
            .verification =
                umsh::binding::BindingVerification::BackendContract,
            .same_backing = true,
        };

        if (backing_ == DataBacking::ExternalHost) {
            constexpr std::size_t kAttemptSlotAlignment = 4096;
            const auto attempt_slots = absl::GetFlag(FLAGS_attempts);
            if (attempt_slots == 0 ||
                config.bytes > std::numeric_limits<std::size_t>::max() -
                                   (kAttemptSlotAlignment - 1)) {
                throw UnsupportedConfig("external_attempt_slots_overflow");
            }
            attempt_stride_ =
                (config.bytes + kAttemptSlotAlignment - 1) &
                ~(kAttemptSlotAlignment - 1);
            if (attempt_stride_ >
                std::numeric_limits<std::size_t>::max() / attempt_slots) {
                throw UnsupportedConfig("external_attempt_slots_overflow");
            }
            attempt_slots_ = attempt_slots;
            allocation_size_ = attempt_stride_ * attempt_slots_;
            auto allocation = core_.bind(allocation_size_, bind_options);
            if (!allocation) {
                throw UnsupportedConfig(
                    "umsh_explicit_policy_bind_failed:" +
                    token(allocation.error().message()));
            }
            memory_ = std::move(*allocation);
            allocation_host_ptr_ = memory_.host_ptr;
            allocation_device_ptr_ = memory_.device_ptr;
            memory_.size = config.bytes;
            core_bound_ = true;
            return;
        }

        if (backing_ == DataBacking::Core) {
            memory_.aligned_size =
                core_.get_aligned_size_external(config.bytes,
                                                config.page_size);
            auto allocation = core_.cpu_allocate_external(memory_);
            if (!allocation) {
                throw UnsupportedConfig("core_cpu_allocation_failed:" +
                                        token(allocation.error().message()));
            }
            cpu_allocated_ = true;
        } else {
            auto manager =
                umsh::utils::arm64_attr_mmap::AttrMmapManager::create();
            if (!manager) {
                throw UnsupportedConfig("attr_mmap_manager_unavailable:" +
                                        token(manager.error().message()));
            }
            attr_manager_ = std::move(*manager);
            const auto page_kind =
                config.page_size == umsh::binding::PageSize::HugePage
                    ? umsh::utils::arm64_attr_mmap::PageKind::Page2M
                    : umsh::utils::arm64_attr_mmap::PageKind::Page4K;
            const auto attr =
                config.cpu_cache == umsh::binding::CpuCachePolicy::Uncached
                    ? umsh::utils::arm64_attr_mmap::Attr::Uncached
                    : umsh::utils::arm64_attr_mmap::Attr::WriteBack;
            auto allocation = attr_manager_->alloc(config.bytes, page_kind,
                                                    config.shareability, attr);
            if (!allocation) {
                throw UnsupportedConfig("attr_mmap_allocation_failed:" +
                                        token(allocation.error().message()));
            }
            memory_.host_ptr = *allocation;
            memory_.aligned_size = attr_manager_->get_size(*allocation);
            memory_.binding.backing =
                umsh::binding::BackingKind::ArmAttrMmap;
            attr_allocated_ = true;
        }

        auto registration = core_.gpu_register_external(memory_);
        if (!registration) {
            const auto cleanup = release_cpu_backing();
            throw UnsupportedConfig("cuda_host_register_failed:" +
                                    token(registration.error().message()) +
                                    (cleanup ? ";cleanup:" + *cleanup : ""));
        }
        gpu_registered_ = true;
    }

    ~DataAllocation() {
        if (!closed_ && !abandoned_) (void)close();
    }

    DataAllocation(const DataAllocation&) = delete;
    DataAllocation& operator=(const DataAllocation&) = delete;

    [[nodiscard]] SharedMemory& memory() { return memory_; }
    [[nodiscard]] std::size_t backing_bytes() const {
        return memory_.aligned_size;
    }
    [[nodiscard]] std::size_t attempt_stride() const {
        return attempt_stride_;
    }
    [[nodiscard]] std::uint32_t attempt_slots() const {
        return attempt_slots_;
    }

    void select_attempt(std::uint32_t index) {
        if (!core_bound_) return;
        if (index >= attempt_slots_) {
            throw std::out_of_range("external_attempt_slot_out_of_range");
        }
        const std::size_t offset = attempt_stride_ * index;
        memory_.host_ptr = static_cast<std::byte*>(allocation_host_ptr_) + offset;
        memory_.device_ptr =
            static_cast<std::byte*>(allocation_device_ptr_) + offset;
    }

    std::optional<std::string> finish_external_mapping_override() {
        // Explicit-policy Core::bind establishes the PTE and resets the
        // process-wide override before it returns.
        return std::nullopt;
    }

    std::optional<std::string> close() {
        if (closed_) return std::nullopt;
        if (core_bound_) {
            memory_.host_ptr = allocation_host_ptr_;
            memory_.device_ptr = allocation_device_ptr_;
            memory_.size = allocation_size_;
            auto result = core_.unbind(memory_);
            if (!result) {
                return "umsh_explicit_policy_unbind_failed:" +
                       token(result.error().message());
            }
            core_bound_ = false;
            closed_ = true;
            return std::nullopt;
        }
        if (gpu_registered_) {
            auto result = core_.gpu_unregister_external(memory_);
            if (!result) {
                abandoned_ = true;
                closed_ = true;
                if (attr_manager_) (void)attr_manager_.release();
                return "cuda_host_unregister_failed:" +
                       token(result.error().message());
            }
            gpu_registered_ = false;
        }
        auto cleanup = release_cpu_backing();
        if (!cleanup) closed_ = true;
        return cleanup;
    }

    void abandon() {
        abandoned_ = true;
        closed_ = true;
        if (attr_manager_) (void)attr_manager_.release();
    }

private:
    std::optional<std::string> release_cpu_backing() {
        if (attr_allocated_ && attr_manager_) {
            auto result = attr_manager_->free(memory_.host_ptr);
            if (!result) {
                return "attr_mmap_free_failed:" +
                       token(result.error().message());
            }
            attr_allocated_ = false;
        }
        if (cpu_allocated_) {
            auto result = core_.cpu_deallocate_external(memory_);
            if (!result) {
                return "core_cpu_deallocation_failed:" +
                       token(result.error().message());
            }
            cpu_allocated_ = false;
        }
        return std::nullopt;
    }

    CudaCore& core_;
    DataBacking backing_;
    SharedMemory memory_{};
    umsh::utils::arm64_attr_mmap::AttrMmapManager::ptr attr_manager_;
    void* allocation_host_ptr_ = nullptr;
    void* allocation_device_ptr_ = nullptr;
    std::size_t allocation_size_ = 0;
    std::size_t attempt_stride_ = 0;
    std::uint32_t attempt_slots_ = 1;
    bool core_bound_ = false;
    bool cpu_allocated_ = false;
    bool attr_allocated_ = false;
    bool gpu_registered_ = false;
    bool closed_ = false;
    bool abandoned_ = false;
};

std::optional<std::string> resolve_canonical_policies(
    const CudaCore& core, const SharedMemory& memory, RuntimeConfig& config) {
    if (config.matrix_kind != MatrixKind::Canonical) return std::nullopt;

    const umsh::policy::CapabilityQuery query{
        .binding = memory.binding.effective,
        .backing = memory.binding.backing,
        .same_backing = memory.binding.same_backing,
        .direction = config.direction == Direction::CpuToGpu
                         ? umsh::policy::Direction::CpuToGpu
                         : umsh::policy::Direction::GpuToCpu,
        .boundary = umsh::policy::Boundary::IntraKernel,
    };
    const umsh::policy::WriteOptions write_options{
        .policy = config.write_name == "Alone"
                      ? umsh::policy::WritePolicy::Alone
                      : config.write_name == "Bypass"
                            ? umsh::policy::WritePolicy::Bypass
                            : umsh::policy::WritePolicy::ThenFlush,
        .implementation = {
            .exact = config.write_implementation_id,
        },
    };
    const umsh::policy::ReadOptions read_options{
        .policy = config.read_name == "Alone"
                      ? umsh::policy::ReadPolicy::Alone
                      : config.read_name == "Bypass"
                            ? umsh::policy::ReadPolicy::Bypass
                            : umsh::policy::ReadPolicy::AfterInvalidate,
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

std::uint64_t write_pattern_cpu(CudaCore& core, SharedMemory& memory,
                                CpuWritePolicy policy, std::uint64_t seed,
                                std::uint64_t transfer) {
    auto* ptr = static_cast<std::uint64_t*>(memory.host_ptr);
    std::uint64_t dependency = 0;
    for (std::size_t i = 0; i < memory.size / sizeof(*ptr); ++i) {
        const std::uint64_t value = pattern_value(seed, transfer, i);
        ptr[i] = value;
        dependency ^= value;
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (policy == CpuWritePolicy::FlushFine) {
        core.impl_flush_for_write(memory.host_ptr, memory.size,
                                  umsh::access::FlushScope::FlushFine);
    }
    return dependency;
}

void initialize_pattern(CudaCore& core, SharedMemory& memory,
                        std::uint64_t seed, std::uint64_t transfer) {
    (void)write_pattern_cpu(core, memory, CpuWritePolicy::Normal, seed,
                            transfer);
    if (memory.binding.effective.cpu_cache ==
        umsh::binding::CpuCachePolicy::WriteBack) {
        core.impl_flush_for_write(memory.host_ptr, memory.size,
                                  umsh::access::FlushScope::FlushFine);
    }
}

bool snapshot_cpu(
    const SharedMemory& memory, std::vector<std::uint64_t>& snapshot,
    std::chrono::steady_clock::time_point deadline) {
    const auto* ptr = static_cast<const volatile std::uint64_t*>(
        memory.host_ptr);
    for (std::size_t i = 0; i < memory.size / sizeof(std::uint64_t); ++i) {
        if ((i & 4095U) == 0U &&
            std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        snapshot[i] = ptr[i];
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return std::chrono::steady_clock::now() < deadline;
}

VerifyResult verify_values(const std::vector<std::uint64_t>& values,
                           std::uint64_t seed, std::uint64_t transfer) {
    VerifyResult result;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint64_t expected = pattern_value(seed, transfer, i);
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

void cpu_backoff(std::uint64_t iterations) {
    for (std::uint64_t i = 0; i < iterations; ++i) {
#if defined(__aarch64__)
        asm volatile("yield" : : : "memory");
#elif defined(__x86_64__)
        asm volatile("pause" : : : "memory");
#else
        std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
    }
}

bool event_is_active(cudaEvent_t event, std::string& reason) {
    const cudaError_t query = cudaEventQuery(event);
    if (query == cudaErrorNotReady) return true;
    if (query == cudaSuccess) {
        reason = "kernel_completed_before_fixed_verdict_stop";
        return false;
    }
    reason = "cudaEventQuery:" + cuda_error_string(query);
    return false;
}

bool wait_event(cudaEvent_t event, std::chrono::milliseconds timeout,
                std::string& reason) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const cudaError_t query = cudaEventQuery(event);
        if (query == cudaSuccess) return true;
        if (query != cudaErrorNotReady) {
            reason = "cudaEventQuery:" + cuda_error_string(query);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    reason = "kernel_event_timeout";
    return false;
}

bool gpu_status_is_terminal_error(std::uint32_t status) {
    return status == kGpuStatusAborted ||
           status == kGpuStatusWaitStartTimeout ||
           status == kGpuStatusWaitStopTimeout ||
           status == kGpuStatusPrimeMismatch ||
           status == kGpuStatusWaitWriterIssuedTimeout;
}

bool wait_control(const std::uint32_t* control, std::size_t index,
                  std::uint32_t value, cudaEvent_t event,
                  std::chrono::milliseconds timeout, bool acquire_target,
                  std::string& reason) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::uint64_t polls = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const std::uint32_t observed =
            acquire_target ? cpu_control_load(control + index)
                           : cpu_control_load_relaxed(control + index);
        if (observed == value) return true;
        const std::uint32_t status =
            cpu_control_load_relaxed(control + kControlGpuStatus);
        if (gpu_status_is_terminal_error(status)) {
            // Terminal status is release-published only after the candidate
            // path has stopped. Acquire it before inspecting result words.
            (void)cpu_control_load(control + kControlGpuStatus);
            reason = "gpu_control_status:" + std::to_string(status);
            return false;
        }
        if ((++polls & 0xff) == 0) {
            const cudaError_t query = cudaEventQuery(event);
            if (query == cudaSuccess) {
                reason = "kernel_completed_before_control_value";
                return false;
            }
            if (query != cudaErrorNotReady) {
                reason = "cudaEventQuery:" + cuda_error_string(query);
                return false;
            }
        }
        std::this_thread::yield();
    }
    reason = "control_timeout:index_" + std::to_string(index) +
             ":value_" + std::to_string(value);
    return false;
}

std::uint64_t load_result_word(const std::uint64_t* result,
                               std::size_t index) {
    return cpu_control_load(result + index);
}

AttemptResult result_from_gpu(const std::uint64_t* result) {
    AttemptResult attempt;
    const std::uint64_t outcome = load_result_word(result, kResultOutcome);
    attempt.completed_rounds = static_cast<std::uint32_t>(
        load_result_word(result, kResultCompletedRounds));
    attempt.round =
        static_cast<std::uint32_t>(load_result_word(result, kResultRound));
    attempt.read_attempts = load_result_word(result, kResultReadAttempts);
    attempt.post_issue_attempts =
        load_result_word(result, kResultPostIssueAttempts);
    attempt.writer_issued_observed =
        load_result_word(result, kResultWriterIssuedObserved) != 0;
    attempt.mismatch.bad_count = static_cast<std::size_t>(
        load_result_word(result, kResultBadCount));
    attempt.mismatch.old_count = static_cast<std::size_t>(
        load_result_word(result, kResultOldCount));
    attempt.mismatch.first_bad = static_cast<std::size_t>(
        load_result_word(result, kResultFirstBad));
    attempt.mismatch.first_observed =
        load_result_word(result, kResultFirstObserved);
    if (outcome == kOutcomePassImmediate) {
        attempt.kind = AttemptKind::PassImmediate;
        attempt.reason = "exact_in_kernel_snapshot";
    } else if (outcome == kOutcomePassConverged) {
        attempt.kind = AttemptKind::PassConverged;
        attempt.reason = "exact_after_in_kernel_snapshot_retry";
    } else {
        attempt.kind = AttemptKind::DataMismatch;
        attempt.reason = "completed_in_kernel_snapshot_mismatch";
    }
    return attempt;
}

const char* attempt_kind_name(AttemptKind kind) {
    switch (kind) {
        case AttemptKind::PassImmediate: return "PASS_IMMEDIATE";
        case AttemptKind::PassConverged: return "PASS_CONVERGED";
        case AttemptKind::DataMismatch: return "DATA_MISMATCH";
        case AttemptKind::Timeout: return "TIMEOUT";
        case AttemptKind::Inconclusive: return "INCONCLUSIVE_PRIME";
        case AttemptKind::InfrastructureError: return "ERROR";
        case AttemptKind::Hung: return "HUNG";
    }
    return "ERROR";
}

AttemptResult control_failure_result(const std::uint32_t* control,
                                     const std::uint64_t* result,
                                     std::string reason,
                                     std::uint32_t round) {
    const std::uint32_t status =
        cpu_control_load_relaxed(control + kControlGpuStatus);
    if (status == kGpuStatusPrimeMismatch) {
        AttemptResult failure = result_from_gpu(result);
        failure.kind = AttemptKind::Inconclusive;
        failure.reason = "gpu_prime_previous_epoch_mismatch";
        return failure;
    }

    AttemptResult failure;
    failure.completed_rounds = round;
    failure.round = round;
    if (status == kGpuStatusAborted ||
        status == kGpuStatusWaitStartTimeout ||
        status == kGpuStatusWaitStopTimeout ||
        status == kGpuStatusWaitWriterIssuedTimeout ||
        reason.starts_with("control_timeout:")) {
        failure.kind = AttemptKind::Timeout;
    } else {
        failure.kind = AttemptKind::InfrastructureError;
    }
    failure.reason = std::move(reason);
    return failure;
}

bool wait_stream(cudaStream_t stream, std::chrono::milliseconds timeout,
                 std::string& reason) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const cudaError_t query = cudaStreamQuery(stream);
        if (query == cudaSuccess) return true;
        if (query != cudaErrorNotReady) {
            reason = "cudaStreamQuery:" + cuda_error_string(query);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    reason = "kernel_stream_timeout";
    return false;
}

AttemptResult run_attempt(RuntimeConfig& config, CudaCore& core,
                          DataAllocation& data,
                          CudaMappedHostAllocation<std::uint32_t>& control,
                          CudaMappedHostAllocation<std::uint64_t>& result,
                          std::uint64_t transfer_base,
                          std::uint32_t read_attempts,
                          std::uint64_t backoff_iterations,
                          std::chrono::milliseconds timeout,
                          std::uint64_t gpu_spin_iterations) {
    control.clear();
    result.clear();
    initialize_pattern(core, data.memory(), config.seed, transfer_base);
    // Allocate all fallible host-side storage before launching a persistent
    // kernel so an allocation exception cannot strand a live GPU dereference.
    std::vector<std::uint64_t> snapshot(config.words);

    cudaStream_t stream = nullptr;
    cudaEvent_t completion = nullptr;
    cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
        AttemptResult failure;
        failure.kind = AttemptKind::InfrastructureError;
        failure.reason = "cudaStreamCreate:" + cuda_error_string(error);
        if (auto cleanup = data.finish_external_mapping_override()) {
            failure.reason += ";" + *cleanup;
        }
        return failure;
    }
    error = cudaEventCreateWithFlags(&completion, cudaEventDisableTiming);
    if (error != cudaSuccess) {
        cudaStreamDestroy(stream);
        AttemptResult failure;
        failure.kind = AttemptKind::InfrastructureError;
        failure.reason = "cudaEventCreate:" + cuda_error_string(error);
        if (auto cleanup = data.finish_external_mapping_override()) {
            failure.reason += ";" + *cleanup;
        }
        return failure;
    }

    KernelConfig kernel_config{
        .words = config.words,
        .seed = config.seed,
        .transfer_base = transfer_base,
        .spin_limit = gpu_spin_iterations,
        .backoff_iterations = backoff_iterations,
        .rounds = config.rounds,
        .read_attempts = read_attempts,
        .direction = config.direction,
        .read_mode = config.gpu_read,
        .write_mode = config.gpu_write,
        .post_write_fence = config.gpu_post_write_fence,
    };
    launch_cuda_policy_transfer_kernel(
        static_cast<std::uint64_t*>(data.memory().device_ptr),
        control.device(), result.device(), kernel_config, stream);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        const auto override_cleanup =
            data.finish_external_mapping_override();
        cudaEventDestroy(completion);
        cudaStreamDestroy(stream);
        AttemptResult failure;
        failure.kind = AttemptKind::InfrastructureError;
        failure.reason = "kernel_launch:" + cuda_error_string(error);
        if (override_cleanup) failure.reason += ";" + *override_cleanup;
        return failure;
    }
    error = cudaEventRecord(completion, stream);
    if (error != cudaSuccess) {
        const auto override_cleanup =
            data.finish_external_mapping_override();
        cpu_control_store(control.host() + kControlCpuAbort, 1U);
        std::string wait_reason;
        if (!wait_stream(stream, timeout, wait_reason)) {
            AttemptResult hung;
            hung.kind = AttemptKind::Hung;
            hung.reason = "cudaEventRecord:" + cuda_error_string(error) +
                          ";abort_failed:" + wait_reason;
            if (override_cleanup) hung.reason += ";" + *override_cleanup;
            return hung;
        }
        const cudaError_t sync_error = cudaStreamSynchronize(stream);
        cudaEventDestroy(completion);
        cudaStreamDestroy(stream);
        AttemptResult failure;
        failure.kind = AttemptKind::InfrastructureError;
        failure.reason = "cudaEventRecord:" + cuda_error_string(error);
        if (override_cleanup) failure.reason += ";" + *override_cleanup;
        if (sync_error != cudaSuccess) {
            failure.reason += ";cudaStreamSynchronize:" +
                              cuda_error_string(sync_error);
        }
        return failure;
    }

    auto finish = [&](AttemptResult attempt) {
        if (auto cleanup = data.finish_external_mapping_override()) {
            attempt.kind = AttemptKind::InfrastructureError;
            attempt.reason += ";" + *cleanup;
        }
        std::string wait_reason;
        if (!wait_event(completion, timeout, wait_reason)) {
            cpu_control_store(control.host() + kControlCpuAbort, 1U);
            std::string abort_reason;
            if (!wait_event(completion, timeout, abort_reason)) {
                attempt.kind = AttemptKind::Hung;
                attempt.reason = wait_reason + ";abort_failed:" + abort_reason;
                // The caller abandons every allocation and immediately exits.
                // CUDA handle destruction is intentionally skipped because it
                // may wait for the kernel that was just classified as hung.
                return attempt;
            }
            if (attempt.kind != AttemptKind::DataMismatch &&
                attempt.kind != AttemptKind::PassImmediate &&
                attempt.kind != AttemptKind::PassConverged) {
                attempt.kind = AttemptKind::Timeout;
                attempt.reason = wait_reason;
            }
        }
        const cudaError_t event_error = cudaEventSynchronize(completion);
        if (event_error != cudaSuccess && attempt.kind != AttemptKind::Hung) {
            attempt.kind = AttemptKind::InfrastructureError;
            attempt.reason = "cudaEventSynchronize:" +
                             cuda_error_string(event_error);
        }
        cudaEventDestroy(completion);
        cudaStreamDestroy(stream);
        return attempt;
    };

    VerifyResult last_mismatch;
    bool any_cpu_converged = false;
    std::uint64_t max_cpu_read_attempts = 0;
    std::uint64_t max_cpu_post_issue_attempts = 0;
    bool any_cpu_writer_issued = false;
    for (std::uint32_t round = 0; round < config.rounds; ++round) {
        const std::uint64_t transfer = transfer_base + round + 1;
        std::string reason;
        if (!wait_control(control.host(), kControlGpuReady,
                          static_cast<std::uint32_t>(transfer), completion,
                          timeout, false, reason)) {
            cpu_control_store(control.host() + kControlCpuAbort, 1U);
            return finish(control_failure_result(
                control.host(), result.host(), std::move(reason), round));
        }

        if (config.direction == Direction::CpuToGpu) {
            // Start precedes the one candidate write pass. Neither Start nor
            // WriterIssued is a data-visibility release operation.
            cpu_control_store_relaxed(control.host() + kControlCpuStart,
                                      static_cast<std::uint32_t>(transfer));
            std::atomic_signal_fence(std::memory_order_seq_cst);
            const std::uint64_t issued_dependency = write_pattern_cpu(
                core, data.memory(), config.cpu_write, config.seed, transfer);
            asm volatile("" : : "r"(issued_dependency) : "memory");
            cpu_control_store_relaxed(
                control.host() + kControlWriterIssued,
                static_cast<std::uint32_t>(transfer));
        } else {
            // Prime only after the GPU is parked at Ready, and validate the
            // complete previous epoch before allowing the one GPU write pass.
            if (config.cpu_read == CpuReadPolicy::InvalFine) {
                core.impl_invalidate_for_read(
                    data.memory().host_ptr, data.memory().size,
                    umsh::access::FlushScope::InvalFine);
            }
            const auto prime_deadline =
                std::chrono::steady_clock::now() + timeout;
            if (!snapshot_cpu(data.memory(), snapshot, prime_deadline)) {
                cpu_control_store(control.host() + kControlCpuAbort, 1U);
                AttemptResult failure;
                failure.kind = AttemptKind::Timeout;
                failure.reason = "cpu_prime_snapshot_deadline";
                failure.completed_rounds = round;
                failure.round = round;
                return finish(std::move(failure));
            }
            VerifyResult prime =
                verify_values(snapshot, config.seed, transfer - 1);
            if (std::chrono::steady_clock::now() >= prime_deadline) {
                cpu_control_store(control.host() + kControlCpuAbort, 1U);
                AttemptResult failure;
                failure.kind = AttemptKind::Timeout;
                failure.reason = "cpu_prime_verify_deadline";
                failure.completed_rounds = round;
                failure.round = round;
                failure.mismatch = prime;
                return finish(std::move(failure));
            }
            if (!prime.exact()) {
                cpu_control_store(control.host() + kControlCpuAbort, 1U);
                AttemptResult failure;
                failure.kind = AttemptKind::Inconclusive;
                failure.reason = "cpu_prime_previous_epoch_mismatch";
                failure.completed_rounds = round;
                failure.round = round;
                failure.read_attempts = 1;
                failure.mismatch = prime;
                return finish(std::move(failure));
            }
            cpu_control_store_relaxed(control.host() + kControlCpuStart,
                                      static_cast<std::uint32_t>(transfer));
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }

        if (config.direction == Direction::CpuToGpu) {
            if (!wait_control(control.host(), kControlVerdict,
                              static_cast<std::uint32_t>(transfer), completion,
                              timeout, true, reason)) {
                cpu_control_store(control.host() + kControlCpuAbort, 1U);
                return finish(control_failure_result(
                    control.host(), result.host(), std::move(reason), round));
            }
            if (!event_is_active(completion, reason)) {
                cpu_control_store(control.host() + kControlCpuAbort, 1U);
                return finish(control_failure_result(
                    control.host(), result.host(), std::move(reason), round));
            }
            AttemptResult observed = result_from_gpu(result.host());
            cpu_control_store(control.host() + kControlCpuStop,
                              static_cast<std::uint32_t>(transfer));
            if (observed.kind == AttemptKind::DataMismatch) {
                if (!observed.writer_issued_observed ||
                    observed.post_issue_attempts < read_attempts) {
                    observed.kind = AttemptKind::InfrastructureError;
                    observed.reason =
                        "ineligible_gpu_mismatch_without_post_issue_budget";
                }
                return finish(std::move(observed));
            }
        } else {
            bool exact = false;
            bool writer_issued = false;
            std::uint64_t total_attempts = 0;
            std::uint64_t post_issue_attempts = 0;
            auto snapshot_deadline =
                std::chrono::steady_clock::now() + timeout;
            while (true) {
                if (std::chrono::steady_clock::now() >= snapshot_deadline) {
                    cpu_control_store(control.host() + kControlCpuAbort, 1U);
                    AttemptResult failure;
                    failure.kind = AttemptKind::Timeout;
                    failure.reason = writer_issued
                                         ? "cpu_post_issue_snapshot_deadline"
                                         : "cpu_wait_writer_issued_deadline";
                    failure.completed_rounds = round;
                    failure.round = round;
                    failure.read_attempts = total_attempts;
                    failure.post_issue_attempts = post_issue_attempts;
                    failure.writer_issued_observed = writer_issued;
                    failure.mismatch = last_mismatch;
                    return finish(std::move(failure));
                }
                if (!writer_issued &&
                    cpu_control_load_relaxed(
                        control.host() + kControlWriterIssued) ==
                        static_cast<std::uint32_t>(transfer)) {
                    writer_issued = true;
                    snapshot_deadline =
                        std::chrono::steady_clock::now() + timeout;
                }
                if (config.cpu_read == CpuReadPolicy::InvalFine) {
                    core.impl_invalidate_for_read(
                        data.memory().host_ptr, data.memory().size,
                        umsh::access::FlushScope::InvalFine);
                }
                if (!snapshot_cpu(data.memory(), snapshot,
                                  snapshot_deadline)) {
                    cpu_control_store(control.host() + kControlCpuAbort, 1U);
                    AttemptResult failure;
                    failure.kind = AttemptKind::Timeout;
                    failure.reason = writer_issued
                                         ? "cpu_post_issue_snapshot_deadline"
                                         : "cpu_wait_writer_issued_deadline";
                    failure.completed_rounds = round;
                    failure.round = round;
                    failure.read_attempts = total_attempts;
                    failure.post_issue_attempts = post_issue_attempts;
                    failure.writer_issued_observed = writer_issued;
                    failure.mismatch = last_mismatch;
                    return finish(std::move(failure));
                }
                ++total_attempts;
                if (writer_issued) ++post_issue_attempts;
                last_mismatch = verify_values(snapshot, config.seed, transfer);
                if (std::chrono::steady_clock::now() >= snapshot_deadline) {
                    cpu_control_store(control.host() + kControlCpuAbort, 1U);
                    AttemptResult failure;
                    failure.kind = AttemptKind::Timeout;
                    failure.reason = writer_issued
                                         ? "cpu_post_issue_verify_deadline"
                                         : "cpu_wait_writer_issued_deadline";
                    failure.completed_rounds = round;
                    failure.round = round;
                    failure.read_attempts = total_attempts;
                    failure.post_issue_attempts = post_issue_attempts;
                    failure.writer_issued_observed = writer_issued;
                    failure.mismatch = last_mismatch;
                    return finish(std::move(failure));
                }
                if (!event_is_active(completion, reason)) {
                    cpu_control_store(control.host() + kControlCpuAbort, 1U);
                    AttemptResult failure = control_failure_result(
                        control.host(), result.host(), std::move(reason), round);
                    failure.read_attempts = total_attempts;
                    failure.post_issue_attempts = post_issue_attempts;
                    failure.writer_issued_observed = writer_issued;
                    failure.mismatch = last_mismatch;
                    return finish(std::move(failure));
                }
                if (last_mismatch.exact()) {
                    exact = true;
                    break;
                }
                if (writer_issued) {
                    if (post_issue_attempts >= read_attempts) break;
                }
                cpu_backoff(backoff_iterations);
            }

            if (!exact) {
                // Publish the fixed host verdict before Stop so the persistent
                // kernel can terminate without reaching another task boundary.
                cpu_control_store(control.host() + kControlVerdict,
                                  static_cast<std::uint32_t>(transfer));
            }
            cpu_control_store(control.host() + kControlCpuStop,
                              static_cast<std::uint32_t>(transfer));
            if (!exact) {
                AttemptResult failure;
                failure.kind = AttemptKind::DataMismatch;
                failure.reason = "completed_cpu_snapshot_mismatch";
                failure.completed_rounds = round;
                failure.round = round;
                failure.read_attempts = total_attempts;
                failure.post_issue_attempts = post_issue_attempts;
                failure.writer_issued_observed = writer_issued;
                failure.mismatch = last_mismatch;
                return finish(std::move(failure));
            }
            any_cpu_converged =
                any_cpu_converged || post_issue_attempts > 1;
            max_cpu_read_attempts =
                std::max(max_cpu_read_attempts, total_attempts);
            max_cpu_post_issue_attempts =
                std::max(max_cpu_post_issue_attempts, post_issue_attempts);
            any_cpu_writer_issued = any_cpu_writer_issued || writer_issued;
        }
    }

    AttemptResult success;
    success.kind = AttemptKind::PassImmediate;
    success.reason = "all_rounds_exact_while_kernel_active";
    success.completed_rounds = config.rounds;
    if (config.direction == Direction::CpuToGpu) {
        const AttemptResult observed = result_from_gpu(result.host());
        success.read_attempts = observed.read_attempts;
        success.post_issue_attempts = observed.post_issue_attempts;
        success.writer_issued_observed = observed.writer_issued_observed;
        if (observed.kind == AttemptKind::PassConverged) {
            success.kind = AttemptKind::PassConverged;
        }
    } else {
        success.read_attempts = max_cpu_read_attempts;
        success.post_issue_attempts = max_cpu_post_issue_attempts;
        success.writer_issued_observed = any_cpu_writer_issued;
        if (any_cpu_converged) {
            success.kind = AttemptKind::PassConverged;
        }
    }
    return finish(std::move(success));
}

std::uint64_t scaled_u64(std::uint64_t base, double scale,
                         std::uint32_t attempt, std::uint64_t cap) {
    long double value = static_cast<long double>(base);
    for (std::uint32_t i = 0; i < attempt; ++i) value *= scale;
    if (value >= static_cast<long double>(cap)) return cap;
    return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(value));
}

struct MismatchSignature {
    std::string classification;
    std::size_t bad_count = 0;
    std::size_t old_count = 0;
    std::size_t first_bad = 0;

    bool operator==(const MismatchSignature&) const = default;
};

int print_result(const std::string& status, const RuntimeConfig& config,
                 int exit_code, const std::string& reason,
                 const AttemptResult* attempt = nullptr) {
    const char* transfer = exit_code == kExitPass
                               ? "success"
                               : (exit_code == kExitDataFailure ? "failure"
                                                               : "unknown");
    std::cout << "RESULT status=" << status
              << " transfer=" << transfer
              << " backend=CUDA"
              << " matrix_kind=" << matrix_kind_name(config.matrix_kind)
              << " result_scope=" << result_scope_name(config.matrix_kind)
              << " implementation_id=" << token(config.implementation_id)
              << " write_implementation_id="
              << token(config.write_implementation_id)
              << " read_implementation_id="
              << token(config.read_implementation_id)
              << " boundary=" << kBoundary
              << " control_protocol=" << kControlProtocol
              << " direction=" << direction_name(config.direction)
              << " write_type=" << token(config.write_name)
              << " read_type=" << token(config.read_name)
              << " cpu_cache="
              << umsh::binding::get_cpu_cache_policy_name(config.cpu_cache)
              << " gpu_coherency_requested="
              << gpu_coherency_requested_name(config)
              << " gpu_coherency=" << gpu_coherency_name(config)
              << " gpu_cache="
              << umsh::binding::get_gpu_cache_policy_name(config.gpu_cache)
              << " data_backing=" << backing_name(config.backing)
              << " page_size="
              << umsh::binding::get_page_size_name(config.page_size)
              << " shareability=" << shareability_name(config.shareability)
              << " bytes=" << config.bytes
              << " backing_bytes=" << config.backing_bytes
              << " mapping_host=0x" << std::hex << config.mapping_host
              << " mapping_device=0x" << config.mapping_device << std::dec
              << " mapping_backing=" << backing_name(config.backing)
              << " mapping_bytes=" << config.backing_bytes
              << " mapping_slot_stride=" << config.mapping_slot_stride
              << " mapping_slots=" << config.mapping_slots
              << " mapping_page_size="
              << (config.backing == DataBacking::ExternalHost
                      ? "RuntimeDefault"
                      : umsh::binding::get_page_size_name(config.page_size))
              << " cpu_backing_semantics="
              << cpu_backing_semantics(config)
              << " rounds=" << config.rounds
              << " seed=0x" << std::hex << config.seed << std::dec
              << " device=" << token(config.device_prop.name)
              << " compute_capability=" << config.device_prop.major << '.'
              << config.device_prop.minor
              << " integrated=" << config.device_prop.integrated
              << " host_native_atomic_advisory="
              << config.device_prop.hostNativeAtomicSupported
              << " pageable_memory_access="
              << config.device_prop.pageableMemoryAccess
              << " pageable_uses_host_pt="
              << config.device_prop.pageableMemoryAccessUsesHostPageTables
              << " cuda_driver=" << cuda_version_string(config.cuda_driver)
              << " cuda_runtime=" << cuda_version_string(config.cuda_runtime)
              << " verdict_scope=persistent_kernel_before_ack"
              << " reason=" << token(reason);
    if (attempt != nullptr) {
        std::cout << " completed_rounds=" << attempt->completed_rounds
                  << " mismatch_round=" << attempt->round
                  << " read_attempts=" << attempt->read_attempts
                  << " post_issue_attempts="
                  << attempt->post_issue_attempts
                  << " writer_issued_observed="
                  << (attempt->writer_issued_observed ? 1 : 0)
                  << " failure_eligible="
                  << (attempt->kind == AttemptKind::DataMismatch ? 1 : 0)
                  << " bad_count=" << attempt->mismatch.bad_count
                  << " old_count=" << attempt->mismatch.old_count
                  << " first_bad=" << attempt->mismatch.first_bad
                  << " first_observed=0x" << std::hex
                  << attempt->mismatch.first_observed << std::dec
                  << " classification="
                  << attempt->mismatch.classification(config.words);
    }
    std::cout << '\n' << std::flush;
    return exit_code;
}

int run(RuntimeConfig config) {
    cudaError_t cuda_error = cudaGetDeviceProperties(&config.device_prop,
                                                     config.device);
    if (cuda_error != cudaSuccess) {
        return print_result("SKIP_UNSUPPORTED", config, kExitSkip,
                            "cudaGetDeviceProperties:" +
                                cuda_error_string(cuda_error));
    }
    (void)cudaDriverGetVersion(&config.cuda_driver);
    (void)cudaRuntimeGetVersion(&config.cuda_runtime);
    if (config.device_prop.canMapHostMemory == 0 ||
        config.device_prop.unifiedAddressing == 0) {
        return print_result(
            "SKIP_UNSUPPORTED", config, kExitSkip,
            "device_requires_canMapHostMemory_and_unifiedAddressing");
    }
    if (config.device_prop.integrated == 0 &&
        !absl::GetFlag(FLAGS_allow_non_integrated)) {
        return print_result("SKIP_UNSUPPORTED", config, kExitSkip,
                            "device_not_reported_as_integrated_UMA");
    }

    auto core_result = umsh::core::create_core();
    if (!core_result) {
        return print_result("ERROR", config, kExitError,
                            "create_core:" +
                                token(core_result.error().message()));
    }
    auto core = std::move(*core_result);
    auto initialized = core->initialize(config.device);
    if (!initialized) {
        return print_result("ERROR", config, kExitError,
                            "initialize_core:" +
                                token(initialized.error().message()));
    }

    if (config.gpu_coherency_runtime_default) {
        auto runtime_coherency = core->runtime_default_coherency();
        if (!runtime_coherency) {
            return print_result(
                "ERROR", config, kExitError,
                "runtime_default_coherency:" +
                    token(runtime_coherency.error().message()));
        }
        config.gpu_coherency = *runtime_coherency;
    }

    // Explicit-policy bind establishes the data PTE and resets the patched
    // UVM override before the default coherent control plane is allocated.
    std::unique_ptr<DataAllocation> data;
    try {
        data = std::make_unique<DataAllocation>(*core, config);
        config.backing_bytes = data->backing_bytes();
        config.mapping_slot_stride = data->attempt_stride();
        config.mapping_slots = data->attempt_slots();
        config.mapping_host = reinterpret_cast<std::uintptr_t>(
            data->memory().host_ptr);
        config.mapping_device = reinterpret_cast<std::uintptr_t>(
            data->memory().device_ptr);
    } catch (const UnsupportedConfig& error) {
        return print_result("SKIP_BACKING", config, kExitSkip, error.what());
    } catch (const std::exception& error) {
        return print_result("ERROR", config, kExitError, error.what());
    }

    if (auto policy_error =
            resolve_canonical_policies(*core, data->memory(), config)) {
        const auto cleanup = data->close();
        if (cleanup) {
            return print_result("ERROR_UNBIND", config, kExitError,
                                *policy_error + ";" + *cleanup);
        }
        return print_result("SKIP_UNSUPPORTED", config, kExitSkip,
                            *policy_error);
    }

    std::unique_ptr<CudaMappedHostAllocation<std::uint32_t>> control;
    std::unique_ptr<CudaMappedHostAllocation<std::uint64_t>> result;
    try {
        control = std::make_unique<
            CudaMappedHostAllocation<std::uint32_t>>(kControlWords);
        result = std::make_unique<
            CudaMappedHostAllocation<std::uint64_t>>(kResultWords);
    } catch (const std::exception& error) {
        return print_result("ERROR", config, kExitError,
                            error.what());
    }

    if (config.backing == DataBacking::ExternalHost) {
        cuda_error = cudaMemset(
            control->device(), 0,
            sizeof(std::uint32_t) * control->count());
        if (cuda_error == cudaSuccess) {
            cuda_error = cudaMemset(
                result->device(), 0,
                sizeof(std::uint64_t) * result->count());
        }
        if (cuda_error == cudaSuccess) {
            cuda_error = cudaDeviceSynchronize();
        }
        if (cuda_error != cudaSuccess) {
            return print_result(
                "ERROR", config, kExitError,
                "prime_default_control_mapping:" +
                    cuda_error_string(cuda_error));
        }
    }

    std::optional<MismatchSignature> stable_signature;
    std::uint32_t stable_failures = 0;
    bool saw_timeout = false;
    AttemptResult final_attempt;
    std::string final_status = "INCONCLUSIVE";
    std::string final_reason = "attempt_budget_exhausted";
    int final_exit = kExitSkip;

    for (std::uint32_t attempt_index = 0;
         attempt_index < absl::GetFlag(FLAGS_attempts); ++attempt_index) {
        data->select_attempt(attempt_index);
        const std::uint32_t read_attempts = static_cast<std::uint32_t>(
            scaled_u64(absl::GetFlag(FLAGS_max_read_attempts),
                       absl::GetFlag(FLAGS_timeout_scale), attempt_index,
                       1000000));
        const std::uint64_t backoff = scaled_u64(
            absl::GetFlag(FLAGS_read_backoff_iterations),
            absl::GetFlag(FLAGS_timeout_scale), attempt_index, 100000000);
        const std::uint64_t timeout_ms = scaled_u64(
            absl::GetFlag(FLAGS_timeout_ms),
            absl::GetFlag(FLAGS_timeout_scale), attempt_index, 60000);
        const std::uint64_t spins = scaled_u64(
            absl::GetFlag(FLAGS_gpu_spin_iterations),
            absl::GetFlag(FLAGS_timeout_scale), attempt_index,
            std::numeric_limits<std::uint32_t>::max());
        const std::uint64_t transfer_base =
            1 + static_cast<std::uint64_t>(attempt_index) *
                    (static_cast<std::uint64_t>(config.rounds) + 2);

        AttemptResult observed = run_attempt(
            config, *core, *data, *control, *result, transfer_base,
            read_attempts, backoff, std::chrono::milliseconds(timeout_ms),
            spins);
        if (attempt_index > 0 &&
            observed.kind == AttemptKind::PassImmediate) {
            observed.kind = AttemptKind::PassConverged;
            observed.reason += ";later_outer_attempt";
        }
        final_attempt = observed;
        std::cout << "ATTEMPT index=" << (attempt_index + 1)
                  << " status=" << attempt_kind_name(observed.kind)
                  << " read_budget=" << read_attempts
                  << " backoff=" << backoff
                  << " timeout_ms=" << timeout_ms
                  << " gpu_spin_iterations=" << spins
                  << " completed_rounds=" << observed.completed_rounds
                  << " mismatch_round=" << observed.round
                  << " read_attempts=" << observed.read_attempts
                  << " post_issue_attempts="
                  << observed.post_issue_attempts
                  << " writer_issued_observed="
                  << (observed.writer_issued_observed ? 1 : 0)
                  << " failure_eligible="
                  << (observed.kind == AttemptKind::DataMismatch ? 1 : 0)
                  << " bad_count=" << observed.mismatch.bad_count
                  << " old_count=" << observed.mismatch.old_count
                  << " first_bad=" << observed.mismatch.first_bad
                  << " first_observed=0x" << std::hex
                  << observed.mismatch.first_observed << std::dec
                  << " classification="
                  << observed.mismatch.classification(config.words)
                  << " reason=" << token(observed.reason) << '\n'
                  << std::flush;

        if (observed.kind == AttemptKind::PassImmediate ||
            observed.kind == AttemptKind::PassConverged) {
            const bool converged = attempt_index > 0 ||
                                   observed.kind == AttemptKind::PassConverged;
            final_status = converged ? "PASS_CONVERGED" : "PASS_IMMEDIATE";
            final_reason = observed.reason;
            final_exit = kExitPass;
            break;
        }
        if (observed.kind == AttemptKind::DataMismatch) {
            const MismatchSignature signature{
                .classification =
                    observed.mismatch.classification(config.words),
                .bad_count = observed.mismatch.bad_count,
                .old_count = observed.mismatch.old_count,
                .first_bad = observed.mismatch.first_bad,
            };
            if (stable_signature && *stable_signature == signature) {
                ++stable_failures;
            } else {
                stable_signature = signature;
                stable_failures = 1;
            }
            final_reason = observed.reason;
            continue;
        }
        if (observed.kind == AttemptKind::Inconclusive) {
            stable_signature.reset();
            stable_failures = 0;
            final_status = "INCONCLUSIVE_PRIME";
            final_reason = observed.reason;
            final_exit = kExitSkip;
            break;
        }
        if (observed.kind == AttemptKind::Timeout) {
            saw_timeout = true;
            stable_signature.reset();
            stable_failures = 0;
            final_reason = observed.reason;
            continue;
        }
        if (observed.kind == AttemptKind::Hung) {
            data->abandon();
            control->abandon();
            result->abandon();
            print_result("ERROR_HUNG", config, kExitError, observed.reason,
                         &observed);
            std::_Exit(kExitError);
        }
        final_status = "ERROR";
        final_reason = observed.reason;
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
    }

    const auto cleanup = data->close();
    if (cleanup) {
        const std::string observed_status = final_status;
        const std::string observed_reason = final_reason;
        final_status = "ERROR_UNBIND";
        final_reason = *cleanup + ";observed_status=" + observed_status +
                       ";observed_reason=" + observed_reason;
        final_exit = kExitError;
    }
    return print_result(final_status, config, final_exit, final_reason,
                        &final_attempt);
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

    try {
        return run(parse_config());
    } catch (const UnsupportedConfig& error) {
        return print_requested_result("SKIP_UNSUPPORTED", kExitSkip,
                                      error.what());
    } catch (const ConfigError& error) {
        return print_requested_result("ERROR", kExitError, error.what());
    } catch (const std::exception& error) {
        return print_requested_result("ERROR", kExitError, error.what());
    }
}
