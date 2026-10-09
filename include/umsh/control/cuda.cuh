#pragma once

#include <umsh/control.hpp>
#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#endif
#include <limits>
#include <new>
#include <string>
#include <filesystem>
#include <fstream>
#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace umsh::control::cuda {

inline constexpr const char* implementation_id = "cuda.system.atomic.mapped.v1";

namespace detail {
inline void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("control: ") + cudaGetErrorString(error));
}

// Cooperate with UMSH's patched-UVM allocator while creating the control
// mapping. Do not reset global driver settings owned by another allocation.
class StockMappingWindow {
public:
    StockMappingWindow() {
#ifdef __linux__
        const std::string root = "/sys/module/nvidia_uvm/parameters/";
        if (!std::filesystem::exists(root + "uvm_external_override_cached") &&
            !std::filesystem::exists(root + "uvm_external_override_aperture")) return;
        fd_ = open("/run/lock/umsh_cuda_external_override.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (fd_ < 0 || flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (fd_ >= 0) close(fd_);
            fd_ = -1;
            throw std::runtime_error("control: patched-UVM allocation window unavailable");
        }
        for (const char* name : {"uvm_external_override_cached", "uvm_external_override_aperture"}) {
            std::ifstream parameter(root + name);
            int value = 0;
            if (!(parameter >> value) || value != -1) {
                flock(fd_, LOCK_UN);
                close(fd_);
                fd_ = -1;
                throw std::runtime_error("control: disable UVM attribute overrides before allocating control words");
            }
        }
#endif
    }
    ~StockMappingWindow() {
#ifdef __linux__
        if (fd_ >= 0) { flock(fd_, LOCK_UN); close(fd_); }
#endif
    }
    StockMappingWindow(const StockMappingWindow&) = delete;
    StockMappingWindow& operator=(const StockMappingWindow&) = delete;
private:
    int fd_ = -1;
};
} // namespace detail

class MappedWords;

// Trivially copyable, non-owning view. Pass device_ref() by value to kernels;
// host_ref() and device_ref() may contain different virtual addresses.
class WordRef {
public:
    UMSH_CONTROL_HD std::uint32_t read() const {
#ifdef __CUDA_ARCH__
        return atomic().load(::cuda::memory_order_acquire);
#else
        return __atomic_load_n(ptr_, __ATOMIC_ACQUIRE);
#endif
    }
    UMSH_CONTROL_HD void write(std::uint32_t value) const {
#ifdef __CUDA_ARCH__
        atomic().store(value, ::cuda::memory_order_release);
#else
        __atomic_store_n(ptr_, value, __ATOMIC_RELEASE);
#endif
    }
    UMSH_CONTROL_HD bool try_acquire() const {
        std::uint32_t expected = 0;
#ifdef __CUDA_ARCH__
        return atomic().compare_exchange_strong(expected, 1,
            ::cuda::memory_order_acquire, ::cuda::memory_order_relaxed);
#else
        return __atomic_compare_exchange_n(ptr_, &expected, 1, false,
                                           __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
#endif
    }
    UMSH_CONTROL_HD void release() const { write(0); }

private:
    friend class MappedWords;
    explicit WordRef(std::uint32_t* ptr) : ptr_(ptr) {}
#ifdef __CUDACC__
    __device__ ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> atomic() const {
        return ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system>(*ptr_);
    }
#endif
    std::uint32_t* ptr_;
};

// Dedicated stock CUDA mapping: never place these words in a NoCC/UC payload
// allocation or under a patched UVM attribute override. Complete all kernels
// and host users before destroying this allocation.
class MappedWords {
public:
    static policy::PolicyCapability query() {
        int device;
        cudaDeviceProp prop{};
        detail::check(cudaGetDevice(&device));
        detail::check(cudaGetDeviceProperties(&prop, device));
        const bool scope_supported = prop.major >= 6 &&
            (!prop.integrated || prop.major > 7 ||
             (prop.major == 7 && prop.minor >= 2));
        const bool supported = scope_supported && prop.canMapHostMemory &&
            prop.unifiedAddressing && prop.hostNativeAtomicSupported;
        return {supported ? policy::SupportLevel::Supported
                          : policy::SupportLevel::Unsupported,
                supported ? policy::UnsupportedCause::None
                          : policy::UnsupportedCause::Binding,
                implementation_id,
                supported ? "mapped host memory supports system-scope RMW"
                          : "requires system scope, mapped host memory and host-native atomics"};
    }

    explicit MappedWords(std::size_t count,
                        const policy::ControlOptions& options = {}) : count_(count) {
        control::detail::require_options(options, implementation_id);
        const auto capability = query();
        if (!capability.usable_by_default())
            throw std::runtime_error("control: unsupported: " + capability.detail);
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(Word))
            throw std::invalid_argument("control: invalid word count");
        static_assert(__atomic_always_lock_free(sizeof(std::uint32_t), nullptr));
        detail::StockMappingWindow stock_mapping;
        detail::check(cudaHostAlloc(reinterpret_cast<void**>(&host_),
                                   count * sizeof(Word), cudaHostAllocMapped));
        const auto error = cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0);
        if (error != cudaSuccess) {
            cudaFreeHost(host_);
            host_ = nullptr;
            detail::check(error);
        }
        for (std::size_t i = 0; i < count; ++i) ::new (host_ + i) Word{};
    }
    ~MappedWords() { if (host_) cudaFreeHost(host_); }
    MappedWords(const MappedWords&) = delete;
    MappedWords& operator=(const MappedWords&) = delete;

    WordRef host_ref(std::size_t index) const { check_index(index); return WordRef(&host_[index].value); }
    WordRef device_ref(std::size_t index) const { check_index(index); return WordRef(&device_[index].value); }

private:
    void check_index(std::size_t index) const {
        if (index >= count_) throw std::out_of_range("control: word index");
    }
    std::size_t count_;
    Word* host_ = nullptr;
    Word* device_ = nullptr;
};

} // namespace umsh::control::cuda
