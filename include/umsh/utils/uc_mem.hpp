#pragma once

#include <cstddef>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <unordered_map>
#include <memory>
#include <expected>
#include <system_error>
#include <optional>

#include <umsh/log/log.hpp>
#include <umsh/utils/error.hpp>

namespace umsh::utils::uc_mem {

/**
 * @struct MemoryRegion
 * @brief Represents a single allocated memory region
 */
struct MemoryRegion {
    void* addr;
    size_t size;
    int fd;
    
    MemoryRegion() : addr(nullptr), size(0), fd(-1) {}
    MemoryRegion(void* a, size_t s, int f) : addr(a), size(s), fd(f) {}
};

/**
 * @class UCMemoryManager
 * @brief A C++ wrapper class for managing multiple uncacheable memory regions.
 * * Uses the "Fallible Factory" pattern to ensure the instance is only created
 * if the underlying device driver is accessible.
 */
class UCMemoryManager {
public:
    using ptr = std::unique_ptr<UCMemoryManager>;

    /**
     * @brief Static Factory Method to create a UCMemoryManager instance.
     * * @param device_path Path to the uc_mem device (default: "/dev/uc_mem")
     * @return std::expected containing a unique_ptr to the manager, or an error code.
     * * This method performs an early check to ensure the device path is accessible.
     */
    [[nodiscard]] 
    static Result<ptr> create(std::string device_path = "/dev/uc_mem") {
        // 1. Pre-flight check: Verify the device exists and is accessible.
        // We use access() to avoid opening a file descriptor just to close it immediately.
        if (::access(device_path.c_str(), R_OK | W_OK) != 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "Failed to access device " << device_path << ": " << ec.message();
            return std::unexpected(ec);
        }

        // 2. Construct the object on the heap.
        return ptr(new UCMemoryManager(std::move(device_path)));
    }
    
    /**
     * @brief Destructor - automatically frees all allocated memory
     */
    ~UCMemoryManager() {
        free_all();
    }
    
    // Disable copy (Unique ownership logic)
    UCMemoryManager(const UCMemoryManager&) = delete;
    UCMemoryManager& operator=(const UCMemoryManager&) = delete;
    
    // Enable move (Required for std::expected return)
    UCMemoryManager(UCMemoryManager&& other) noexcept
        : device_path_(std::move(other.device_path_)),
          memory_regions_(std::move(other.memory_regions_)) {
        other.memory_regions_.clear();
    }
    
    UCMemoryManager& operator=(UCMemoryManager&& other) noexcept {
        if (this != &other) {
            free_all();
            device_path_ = std::move(other.device_path_);
            memory_regions_ = std::move(other.memory_regions_);
            other.memory_regions_.clear();
        }
        return *this;
    }
    
    /**
     * @brief Allocate uncacheable memory
     * @param size_bytes Size in bytes (must be multiple of 2MB)
     * @return std::expected containing the address or an error code
     */
    [[nodiscard]]
    Result<void*> alloc(size_t size_bytes) {
        // 1. Validate size
        if (auto err = validate_size(size_bytes); err) {
            return std::unexpected(*err);
        }
        
        UDLOG(INFO) << "Opening device for allocation: " << device_path_;
        
        // 2. Open device
        int fd = ::open(device_path_.c_str(), O_RDWR);
        if (fd < 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "open() failed: " << ec.message();
            return std::unexpected(ec);
        }
        
        // 3. Map memory
        UDLOG(INFO) << "Mapping " << size_bytes << " bytes...";
        void* mapped_addr = ::mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        
        if (mapped_addr == MAP_FAILED) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "mmap() failed: " << ec.message();
            ::close(fd); // Clean up fd immediately
            return std::unexpected(ec);
        }
        
        UDLOG(INFO) << "mmap successful at: " << mapped_addr;
        
        // 4. Store metadata
        memory_regions_.emplace(mapped_addr, MemoryRegion(mapped_addr, size_bytes, fd));
        
        // 5. Pre-fault (Optional: You might want to return error if this crashes, 
        // but typically pre-faulting is safe on valid mmap)
        prefault_memory(mapped_addr, size_bytes);
        
        return mapped_addr;
    }
    
    /**
     * @brief Free a specific allocated memory region
     * @return true if found and freed, false if pointer not managed
     */
    Result<void> free(void* ptr) {
        auto it = memory_regions_.find(ptr);
        if (it == memory_regions_.end()) {
            ULOG(WARNING) << "Attempted to free unknown memory region: " << ptr;
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
        
        const MemoryRegion& region = it->second;
        UDLOG(INFO) << "Unmapping " << region.size << " bytes at " << ptr;
        
        std::error_code cleanup_error;
        if (::munmap(region.addr, region.size) == -1) {
            cleanup_error = {errno, std::generic_category()};
            ULOG(ERROR) << "munmap failed: " << cleanup_error.message();
        }
        
        if (region.fd >= 0 && ::close(region.fd) == -1) {
            std::error_code close_error(errno, std::generic_category());
            ULOG(ERROR) << "close failed: " << close_error.message();
            if (!cleanup_error) {
                cleanup_error = close_error;
            }
        }
        
        memory_regions_.erase(it);
        if (cleanup_error) {
            return std::unexpected(cleanup_error);
        }
        return {};
    }
    
    void free_all() {
        if (memory_regions_.empty()) return;
        
        UDLOG(INFO) << "Freeing all " << memory_regions_.size() << " regions...";
        for (auto& [ptr, region] : memory_regions_) {
            if (::munmap(region.addr, region.size) == -1) {
                 ULOG(WARNING) << "munmap failed for " << ptr;
            }
            if (region.fd >= 0) {
                ::close(region.fd);
            }
        }
        memory_regions_.clear();
    }
    
    // Getters
    bool is_allocated() const { return !memory_regions_.empty(); }
    size_t get_allocation_count() const { return memory_regions_.size(); }
    const std::string& get_device_path() const { return device_path_; }
    
    size_t get_size(void* ptr) const {
        auto it = memory_regions_.find(ptr);
        return (it != memory_regions_.end()) ? it->second.size : 0;
    }

private:
    static constexpr size_t HUGE_PAGE_SIZE = 2 * 1024 * 1024;
    static constexpr size_t PAGE_SIZE = 4 * 1024;
    
    std::string device_path_;
    std::unordered_map<void*, MemoryRegion> memory_regions_;
    
    // Private Constructor (Enforces Factory Pattern)
    explicit UCMemoryManager(std::string path) : device_path_(std::move(path)) {}
    
    /**
     * @brief Internal helper for size validation
     * @return std::optional error code (nullopt if valid)
     */
    std::optional<std::error_code> validate_size(size_t size_bytes) const {
        if (size_bytes == 0) {
            return std::make_error_code(std::errc::invalid_argument);
        }
        if (size_bytes % HUGE_PAGE_SIZE != 0) {
            // Note: Ideally we would return a custom error code here, 
            // but for simplicity we use invalid_argument + log
            ULOG(ERROR) << "Size " << size_bytes << " is not a multiple of 2MB";
            return std::make_error_code(std::errc::invalid_argument);
        }
        return std::nullopt;
    }

    void prefault_memory(void* addr, size_t size) {
        if (!addr || size == 0) return;
        
        volatile char* uc_addr = static_cast<volatile char*>(addr);
        volatile char dummy = 0;
        for (size_t i = 0; i < size; i += PAGE_SIZE) {
            dummy += uc_addr[i];
        }
        (void)dummy;
    }
};

}  // namespace umsh::utils::uc_mem
