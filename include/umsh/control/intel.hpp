#pragma once

#include <umsh/control.hpp>
#include <umsh/default_config.hpp>
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <immintrin.h>
#include <limits>
#include <new>

namespace umsh::control::intel {

inline constexpr const char* implementation_id = "intel.intra.default.signal.v1";

#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_LNL)
// Select the existing intra-kernel endpoint operations, not the inter-kernel
// driver-command paths. The control backing is independently owned shared USM;
// this does not claim to instantiate a payload's NoCC binding profile.
using SendPlan = defaults::platform_plan_t<defaults::platform::current,
    policy::Direction::CpuToGpu, policy::Boundary::IntraKernel>;
using ReceivePlan = defaults::platform_plan_t<defaults::platform::current,
    policy::Direction::GpuToCpu, policy::Boundary::IntraKernel>;
static_assert(SendPlan::writer::policy == policy::WritePolicy::Alone);
static_assert(SendPlan::reader::policy == policy::ReadPolicy::Bypass);
static_assert(ReceivePlan::writer::policy == policy::WritePolicy::Bypass);
#endif

// Explicit payload dependencies for the LSC protocol. The caller owns the
// range exclusively while cleaning/invalidation is in progress. Never use
// these on a live lock shared with another writer.
inline void publish_range(const void* data, std::size_t bytes) {
    if (bytes == 0) return;
    const auto first = reinterpret_cast<std::uintptr_t>(data) & ~std::uintptr_t(63);
    const auto last = (reinterpret_cast<std::uintptr_t>(data) + bytes - 1) & ~std::uintptr_t(63);
    for (auto p = first;; p += 64) {
        _mm_clflush(reinterpret_cast<const void*>(p));
        if (p == last) break;
    }
    _mm_mfence();
}
inline void observe_range(const void* data, std::size_t bytes) { publish_range(data, bytes); }

class SharedWords;
class SignalRef {
public:
    std::uint32_t read() const {
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_LNL)
        if constexpr (ReceivePlan::reader::policy == policy::ReadPolicy::AfterInvalidate) {
            invalidate();
        }
#endif
        return __atomic_load_n(ptr_, __ATOMIC_ACQUIRE);
    }
    void write(std::uint32_t value) const {
        __atomic_store_n(ptr_, value, __ATOMIC_RELEASE);
    }
    // No try_acquire/release: this backend does not claim CPU/GPU RMW support.
private:
    friend class SharedWords;
    __attribute__((target("clflushopt"))) void invalidate() const {
        _mm_clflushopt(ptr_);
        _mm_mfence();
    }
    explicit SignalRef(std::uint32_t* ptr) : ptr_(ptr) {}
    std::uint32_t* ptr_;
};

class SharedWords {
public:
    static policy::PolicyCapability query(cl_device_id device) {
        cl_device_unified_shared_memory_capabilities_intel caps = 0;
        const auto error = clGetDeviceInfo(device,
            CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL,
            sizeof(caps), &caps, nullptr);
        cl_uint id = 0;
        cl_uint vendor = 0;
        const bool identified =
            clGetDeviceInfo(device, CL_DEVICE_ID_INTEL, sizeof(id), &id, nullptr) == CL_SUCCESS &&
            clGetDeviceInfo(device, CL_DEVICE_VENDOR_ID, sizeof(vendor), &vendor, nullptr) == CL_SUCCESS &&
            vendor == 0x8086;
#if defined(__UMSH_GPU_INTEL_ARL)
        const bool architecture = identified &&
            (id == 0x7d67 || id == 0x7d41 || id == 0x7d51 || id == 0x7dd1);
#elif defined(__UMSH_GPU_INTEL_LNL)
        const bool architecture = identified &&
            (id == 0x64a0 || id == 0x6420 || id == 0x64b0);
#else
        (void)identified;
        const bool architecture = false;
#endif
        const bool available = architecture && error == CL_SUCCESS &&
            (caps & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL);
        return {available ? policy::SupportLevel::Experimental : policy::SupportLevel::Unsupported,
                available ? policy::UnsupportedCause::None : policy::UnsupportedCause::Binding,
                implementation_id,
                available ? "intra-kernel default endpoint operations; no cross-device RMW contract"
                          : "requires Arrow/Lunar build and shared USM allocation support"};
    }

    SharedWords(cl_context context, cl_device_id device, std::size_t count,
                const policy::ControlOptions& options) : context_(context), count_(count) {
        control::detail::require_options(options, implementation_id);
        if (!query(device).is_available() || !options.exact)
            throw std::runtime_error("control: Intel LSC signaling requires explicit experimental implementation");
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(Word))
            throw std::invalid_argument("control: invalid word count");
        cl_platform_id platform = nullptr;
        check(clGetDeviceInfo(device, CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr));
        const auto alloc = reinterpret_cast<clSharedMemAllocINTEL_fn>(
            clGetExtensionFunctionAddressForPlatform(platform, "clSharedMemAllocINTEL"));
        free_ = reinterpret_cast<clMemFreeINTEL_fn>(
            clGetExtensionFunctionAddressForPlatform(platform, "clMemFreeINTEL"));
        if (!alloc || !free_) throw std::runtime_error("control: Intel USM entrypoints unavailable");
        cl_int error = CL_SUCCESS;
        words_ = static_cast<Word*>(alloc(context, device, nullptr, count * sizeof(Word), alignof(Word), &error));
        check(error);
        if (!words_) throw std::bad_alloc();
        error = clRetainContext(context_);
        if (error != CL_SUCCESS) { free_(context_, words_); check(error); }
        for (std::size_t i = 0; i < count; ++i) ::new (words_ + i) Word{};
        publish_range(words_, count * sizeof(Word));
    }
    ~SharedWords() { free_(context_, words_); clReleaseContext(context_); }
    SharedWords(const SharedWords&) = delete;
    SharedWords& operator=(const SharedWords&) = delete;
    SignalRef host_ref(std::size_t index) const { return SignalRef(device_ptr(index)); }
    std::uint32_t* device_ptr(std::size_t index) const {
        if (index >= count_) throw std::out_of_range("control: word index");
        return &words_[index].value;
    }
private:
    static void check(cl_int error) {
        if (error != CL_SUCCESS)
            throw std::runtime_error("control: OpenCL error " + std::to_string(error));
    }
    cl_context context_;
    std::size_t count_;
    Word* words_ = nullptr;
    clMemFreeINTEL_fn free_ = nullptr;
};

} // namespace umsh::control::intel
