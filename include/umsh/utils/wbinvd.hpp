#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <memory>
#include <expected>
#include <system_error>

#include <umsh/log/log.hpp>
#include <umsh/utils/error.hpp>

namespace umsh::utils::wbinvd {

/**
 * @class WbinvdHelper
 * @brief A C++ wrapper class for executing the WBINVD instruction via kernel module.
 * 
 * This class provides a safe interface to trigger cache write-back and invalidation
 * through the wbinvd kernel module character device at /dev/wbinvd_dev.
 * 
 * WARNING: WBINVD is a privileged instruction that invalidates all caches on all CPU cores.
 * This can cause severe system performance degradation. Use only if you fully understand
 * the consequences.
 * 
 * Uses the "Fallible Factory" pattern to ensure the instance is only created
 * if the underlying device driver is accessible and can be opened.
 */
class WbinvdHelper {
public:
    using ptr = std::unique_ptr<WbinvdHelper>;

    /**
     * @brief Static Factory Method to create a WbinvdHelper instance.
     * Opens the device immediately upon creation.
     * 
     * @param device_path Path to the wbinvd device (default: "/dev/wbinvd_dev")
     * @return std::expected containing a unique_ptr to the helper, or an error code.
     */
    [[nodiscard]] 
    static Result<ptr> create(const char* device_path = "/dev/wbinvd_dev") {
        // Open device
        int fd = ::open(device_path, O_WRONLY);
        if (fd < 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "Failed to open device " << device_path << ": " << ec.message();
            return std::unexpected(ec);
        }

        UDLOG(INFO) << "Successfully opened wbinvd device: " << device_path;

        // Construct the object on the heap.
        return ptr(new WbinvdHelper(fd));
    }
    
    /**
     * @brief Destructor - closes the device file descriptor
     */
    ~WbinvdHelper() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    
    // Disable copy (Unique ownership logic)
    WbinvdHelper(const WbinvdHelper&) = delete;
    WbinvdHelper& operator=(const WbinvdHelper&) = delete;
    
    // Enable move (Required for std::expected return)
    WbinvdHelper(WbinvdHelper&& other) noexcept : fd_(other.fd_) {
        other.fd_ = -1;
    }
    
    WbinvdHelper& operator=(WbinvdHelper&& other) noexcept {
        if (this != &other) {
            if (fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }
    
    /**
     * @brief Execute the WBINVD instruction via the kernel module.
     * 
     * Writes a single byte to the wbinvd device, which triggers
     * the kernel module to execute the WBINVD instruction.
     * 
     * @return Success, or the write error that prevented WBINVD execution.
     */
    [[nodiscard]] Result<void> flush() {
        const char data = 1;
        ssize_t written;
        do {
            written = ::write(fd_, &data, sizeof(data));
        } while (written < 0 && errno == EINTR);

        if (written < 0) {
            return std::unexpected(
                std::error_code(errno, std::generic_category()));
        }
        if (written != static_cast<ssize_t>(sizeof(data))) {
            return std::unexpected(
                std::make_error_code(std::errc::io_error));
        }
        return {};
    }

private:
    int fd_;
    
    // Private Constructor (Enforces Factory Pattern)
    explicit WbinvdHelper(int fd) : fd_(fd) {}
};

}  // namespace umsh::utils::wbinvd


#endif  // __UMSH_BACKEND_INTEL
