#pragma once

#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <unordered_map>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <umsh/log/log.hpp>
#include <umsh/types.hpp>
#include <umsh/utils/error.hpp>

namespace umsh::utils::cuda_external_override {

enum class CacheMode {
    Cached,
    Uncached,
};

enum class ApertureMode {
    SysNonCoherent,
    SysCoherent,
};

inline std::string get_cache_mode_name(CacheMode mode) {
    switch (mode) {
        case CacheMode::Cached: return "cached";
        case CacheMode::Uncached: return "uncached";
        default: return "unknown";
    }
}

inline std::string get_aperture_mode_name(ApertureMode mode) {
    switch (mode) {
        case ApertureMode::SysNonCoherent: return "SYS_NONCOH";
        case ApertureMode::SysCoherent: return "SYS_COH";
        default: return "unknown";
    }
}

class ExternalOverrideController {
public:
    using ptr = std::unique_ptr<ExternalOverrideController>;

    [[nodiscard]]
    static Result<ptr> create(
        std::string sysfs_root = "/sys/module/nvidia_uvm/parameters",
        std::string lock_path =
            "/run/lock/umsh_cuda_external_override.lock") {
#if !defined(__aarch64__)
        (void)sysfs_root;
        (void)lock_path;
        return std::unexpected(std::make_error_code(std::errc::operation_not_supported));
#else
        return ptr(new ExternalOverrideController(std::move(sysfs_root),
                                                  std::move(lock_path)));
#endif
    }

    ~ExternalOverrideController() {
        auto reset_result = reset();
        if (!reset_result) {
            ULOG(ERROR) << "Final NVIDIA UVM override reset failed; global "
                           "parameters may remain active: "
                        << reset_result.error().message();
            // The object cannot retain an advisory flock after its lifetime.
            // The strict runner performs a separate post-process reset and
            // treats any cleanup failure as an infrastructure error.
            (void)release_lock();
        }
    }

    ExternalOverrideController(const ExternalOverrideController&) = delete;
    ExternalOverrideController& operator=(const ExternalOverrideController&) = delete;

    [[nodiscard]]
    Result<void> begin_default_mapping_window() {
        if (active_ || lock_held_) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_in_progress));
        }
        if (auto lock = acquire_lock(); !lock) return lock;

        auto cleared = write_reset_values();
        if (!cleared) {
            // A later destructor retry should attempt to neutralize every
            // parameter again if this partial reset left any override active.
            active_ = true;
            return cleared;
        }
        // Keep the lock held while default control mappings are allocated.
        active_ = false;
        return {};
    }

    [[nodiscard]]
    Result<void> arm_external_mapping(
        void* device_ptr,
        size_t va_size,
        CacheMode cache_mode,
        ApertureMode aperture_mode,
        size_t page_size = 0) {
        if (va_size == 0) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
        if (active_) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_in_progress));
        }
        if (auto lock = acquire_lock(); !lock) return lock;

        // A null alias arms the allocation window by size before cudaHostAlloc.
        // Once CUDA returns the alias, narrow_external_mapping() restricts any
        // lazy PTE creation to the exact data mapping.
        active_ = true;
        const auto write_or_reset = [this](const char* name,
                                           std::string value) -> Result<void> {
            auto result = write_value(name, value);
            if (!result) reset_best_effort();
            return result;
        };

        if (auto res = write_or_reset("uvm_debug_external_map", "1"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_length", "0"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_page_size", std::to_string(page_size)); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_va_start", std::to_string(reinterpret_cast<std::uintptr_t>(device_ptr))); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_va_size", std::to_string(va_size)); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_host_start", "0"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_host_size", "0"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_host_length", "0"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_cached", cache_mode == CacheMode::Cached ? "1" : "0"); !res) return res;
        if (auto res = write_or_reset("uvm_external_override_aperture", aperture_mode == ApertureMode::SysCoherent ? "0" : "1"); !res) return res;
        return {};
    }

    [[nodiscard]]
    Result<void> narrow_external_mapping(void* device_ptr) {
        if (!active_ || !lock_held_ || device_ptr == nullptr) {
            return std::unexpected(
                std::make_error_code(std::errc::invalid_argument));
        }
        auto result = write_value(
            "uvm_external_override_va_start",
            std::to_string(reinterpret_cast<std::uintptr_t>(device_ptr)));
        if (!result) reset_best_effort();
        return result;
    }

    [[nodiscard]]
    Result<void> reset() {
        if (!active_) return release_lock();

        if (!lock_held_) {
            auto lock = acquire_lock();
            if (!lock) return lock;
        }

        auto cleared = write_reset_values();
        if (!cleared) {
            // Keep cooperative peers excluded until a destructor retry or the
            // runner's post-process cleanup neutralizes the global override.
            active_ = true;
            return cleared;
        }
        active_ = false;
        auto unlocked = release_lock();
        if (!unlocked) return unlocked;
        return {};
    }

    void reset_best_effort() {
        (void)reset();
    }

private:
    ExternalOverrideController(std::string sysfs_root, std::string lock_path)
        : sysfs_root_(std::move(sysfs_root)),
          lock_path_(std::move(lock_path)) {}

    [[nodiscard]]
    Result<void> acquire_lock() {
        if (lock_held_) return {};
        lock_fd_ = ::open(lock_path_.c_str(),
                          O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (lock_fd_ < 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "open(" << lock_path_ << ") failed: "
                        << ec.message();
            return std::unexpected(ec);
        }

        int status;
        do {
            status = ::flock(lock_fd_, LOCK_EX);
        } while (status != 0 && errno == EINTR);
        if (status != 0) {
            std::error_code ec(errno, std::generic_category());
            ::close(lock_fd_);
            lock_fd_ = -1;
            ULOG(ERROR) << "flock(" << lock_path_ << ") failed: "
                        << ec.message();
            return std::unexpected(ec);
        }
        lock_held_ = true;
        return {};
    }

    [[nodiscard]]
    Result<void> release_lock() {
        if (!lock_held_) return {};

        std::error_code first_error;
        int status;
        do {
            status = ::flock(lock_fd_, LOCK_UN);
        } while (status != 0 && errno == EINTR);
        if (status != 0) first_error = {errno, std::generic_category()};
        if (::close(lock_fd_) != 0 && !first_error) {
            first_error = {errno, std::generic_category()};
        }
        lock_fd_ = -1;
        lock_held_ = false;
        if (first_error) return std::unexpected(first_error);
        return {};
    }

    [[nodiscard]]
    Result<void> write_value(const std::string& name, const std::string& value) {
        const std::string path = sysfs_root_ + "/" + name;
        const int fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
        if (fd < 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "open(" << path << ") failed: " << ec.message();
            return std::unexpected(ec);
        }

        const ssize_t written = ::write(fd, value.c_str(), value.size());
        const int saved_errno = errno;
        ::close(fd);

        if (written != static_cast<ssize_t>(value.size())) {
            std::error_code ec(saved_errno ? saved_errno : EIO, std::generic_category());
            ULOG(ERROR) << "write(" << path << ") failed: " << ec.message();
            return std::unexpected(ec);
        }

        return {};
    }

    [[nodiscard]]
    Result<void> write_reset_values() {
        std::error_code first_error;
        const auto reset_value = [this, &first_error](const char* name,
                                                      const char* value) {
            auto result = write_value(name, value);
            if (!result && !first_error) first_error = result.error();
        };

        // Disable policy bits first so no mapping can match partially-cleared
        // filters while this process owns the cooperative global lock.
        reset_value("uvm_external_override_cached", "-1");
        reset_value("uvm_external_override_aperture", "-1");
        reset_value("uvm_external_override_length", "0");
        reset_value("uvm_external_override_page_size", "0");
        reset_value("uvm_external_override_va_start", "0");
        reset_value("uvm_external_override_va_size", "0");
        reset_value("uvm_external_override_host_start", "0");
        reset_value("uvm_external_override_host_size", "0");
        reset_value("uvm_external_override_host_length", "0");
        reset_value("uvm_debug_external_map", "0");
        if (first_error) return std::unexpected(first_error);
        return {};
    }

    std::string sysfs_root_;
    std::string lock_path_;
    int lock_fd_ = -1;
    bool lock_held_ = false;
    bool active_ = false;
};

class ExternalMappedMemoryManager {
public:
    using ptr = std::unique_ptr<ExternalMappedMemoryManager>;

    struct MemoryRegion {
        void* host_ptr = nullptr;
        void* device_ptr = nullptr;
        size_t size = 0;
        size_t aligned_size = 0;
        CacheMode cache_mode = CacheMode::Cached;
        ApertureMode aperture_mode = ApertureMode::SysNonCoherent;
    };

    [[nodiscard]]
    static Result<ptr> create(
        std::string sysfs_root = "/sys/module/nvidia_uvm/parameters",
        std::string lock_path =
            "/run/lock/umsh_cuda_external_override.lock") {
#if !defined(__aarch64__)
        (void)sysfs_root;
        (void)lock_path;
        return std::unexpected(std::make_error_code(std::errc::operation_not_supported));
#else
        auto override_ctl = ExternalOverrideController::create(
            std::move(sysfs_root), std::move(lock_path));
        if (!override_ctl) {
            return std::unexpected(override_ctl.error());
        }
        return ptr(new ExternalMappedMemoryManager(std::move(*override_ctl)));
#endif
    }

    ~ExternalMappedMemoryManager() {
        free_all();
    }

    ExternalMappedMemoryManager(const ExternalMappedMemoryManager&) = delete;
    ExternalMappedMemoryManager& operator=(const ExternalMappedMemoryManager&) = delete;

    [[nodiscard]]
    Result<void> begin_default_mapping_window() {
        return override_controller_->begin_default_mapping_window();
    }

    [[nodiscard]]
    Result<void> finish_mapping_window() {
        return override_controller_->reset();
    }

    [[nodiscard]]
    Result<MemoryRegion> alloc(size_t size_bytes,
                               binding::CpuCachePolicy cpu_cache_policy,
                               CacheMode cache_mode,
                               ApertureMode aperture_mode) {
        if (size_bytes == 0) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
        if (cpu_cache_policy == binding::CpuCachePolicy::Uncached) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_supported));
        }

        constexpr size_t kExternalAlignment = 2 * 1024 * 1024;
        if (size_bytes >
            std::numeric_limits<size_t>::max() - (kExternalAlignment - 1)) {
            return std::unexpected(
                std::make_error_code(std::errc::value_too_large));
        }
        const size_t aligned_size =
            (size_bytes + kExternalAlignment - 1) & ~(kExternalAlignment - 1);

        auto armed = override_controller_->arm_external_mapping(
            nullptr, aligned_size, cache_mode, aperture_mode);
        if (!armed) return std::unexpected(armed.error());

        void* host_ptr = nullptr;
        unsigned int flags = cudaHostAllocMapped;
        if (cpu_cache_policy == binding::CpuCachePolicy::WriteCombined) {
            flags |= cudaHostAllocWriteCombined;
        }
        cudaError_t cuda_err = cudaHostAlloc(&host_ptr,
                                             aligned_size,
                                             flags);
        if (cuda_err != cudaSuccess) {
            ULOG(ERROR) << "cudaHostAlloc failed: " << cudaGetErrorString(cuda_err);
            auto reset = override_controller_->reset();
            if (!reset) {
                ULOG(ERROR) << "override reset after cudaHostAlloc failure "
                               "also failed: "
                            << reset.error().message();
            }
            return std::unexpected(std::make_error_code(std::errc::not_enough_memory));
        }

        MemoryRegion region{
            .host_ptr = host_ptr,
            .device_ptr = nullptr,
            .size = size_bytes,
            .aligned_size = aligned_size,
            .cache_mode = cache_mode,
            .aperture_mode = aperture_mode,
        };
        auto region_it = regions_.end();
        bool inserted = false;
        try {
            auto insertion = regions_.try_emplace(host_ptr, region);
            region_it = insertion.first;
            inserted = insertion.second;
        } catch (const std::bad_alloc&) {
            override_controller_->reset_best_effort();
            cudaError_t cleanup_err = cudaFreeHost(host_ptr);
            if (cleanup_err != cudaSuccess) {
                ULOG(ERROR) << "cudaFreeHost after region tracking failure failed: "
                            << cudaGetErrorString(cleanup_err);
            }
            return std::unexpected(
                std::make_error_code(std::errc::not_enough_memory));
        }
        if (!inserted) {
            override_controller_->reset_best_effort();
            (void)cudaFreeHost(host_ptr);
            return std::unexpected(
                std::make_error_code(std::errc::address_in_use));
        }

        void* device_ptr = nullptr;
        cuda_err = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
        if (cuda_err != cudaSuccess) {
            ULOG(ERROR) << "cudaHostGetDevicePointer failed: " << cudaGetErrorString(cuda_err);
            auto cleanup = free(host_ptr);
            if (!cleanup) {
                ULOG(ERROR) << "cleanup after cudaHostGetDevicePointer failure "
                               "also failed: "
                            << cleanup.error().message();
            }
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        region_it->second.device_ptr = device_ptr;

        auto narrowed = override_controller_->narrow_external_mapping(device_ptr);
        if (!narrowed) {
            const auto primary_error = narrowed.error();
            auto cleanup = free(host_ptr);
            if (!cleanup) {
                ULOG(ERROR) << "cleanup after mapping-narrow failure also "
                               "failed: "
                            << cleanup.error().message();
            }
            return std::unexpected(primary_error);
        }

        return region_it->second;
    }

    Result<void> free(void* host_ptr) {
        auto it = regions_.find(host_ptr);
        if (it == regions_.end()) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }

        override_controller_->reset_best_effort();

        cudaError_t cuda_err = cudaFreeHost(it->second.host_ptr);
        if (cuda_err != cudaSuccess) {
            ULOG(ERROR) << "cudaFreeHost failed: " << cudaGetErrorString(cuda_err);
            return std::unexpected(std::make_error_code(std::errc::io_error));
        }

        regions_.erase(it);
        return {};
    }

    void free_all() {
        override_controller_->reset_best_effort();
        for (auto& [host_ptr, region] : regions_) {
            (void)host_ptr;
            if (region.host_ptr != nullptr) {
                cudaError_t cuda_err = cudaFreeHost(region.host_ptr);
                if (cuda_err != cudaSuccess) {
                    ULOG(ERROR) << "cudaFreeHost during manager destruction failed: "
                                << cudaGetErrorString(cuda_err);
                }
            }
        }
        regions_.clear();
    }

private:
    explicit ExternalMappedMemoryManager(ExternalOverrideController::ptr override_controller)
        : override_controller_(std::move(override_controller)) {}

    ExternalOverrideController::ptr override_controller_;
    std::unordered_map<void*, MemoryRegion> regions_;
};

}  // namespace umsh::utils::cuda_external_override
