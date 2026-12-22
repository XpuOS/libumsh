#include <umsh/scenarios/file_loader.hpp>
#include <umsh/log/log.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace umsh::scenarios {

namespace {

using Clock = std::chrono::steady_clock;

std::string errno_message(std::string_view action, int error) {
    return std::string(action) + ": " +
           std::error_code(error, std::generic_category()).message();
}

class ScopedFd {
public:
    explicit ScopedFd(int fd) : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) ::close(fd_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }

private:
    int fd_;
};

int open_readonly(const std::string& path, int extra_flags = 0) {
    int fd;
    do {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | extra_flags);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

std::expected<size_t, std::string> resolve_read_size(
    int fd, const FileLoader::LoadConfig& config) {
    struct stat info {};
    if (::fstat(fd, &info) != 0) {
        const int error = errno;
        return std::unexpected(errno_message("fstat failed", error));
    }
    if (!S_ISREG(info.st_mode)) {
        return std::unexpected("not a regular file");
    }
    if (info.st_size < 0 ||
        static_cast<std::uintmax_t>(info.st_size) >
            std::numeric_limits<size_t>::max()) {
        return std::unexpected("file size is outside the supported range");
    }

    const auto file_size = static_cast<size_t>(info.st_size);
    if (config.offset > file_size) {
        return std::unexpected(
            "offset " + std::to_string(config.offset) +
            " exceeds file size " + std::to_string(file_size));
    }
    const auto remaining = file_size - config.offset;
    return config.size == 0 ? remaining : std::min(config.size, remaining);
}

std::expected<void, std::string> seek_to_offset(int fd, size_t offset) {
    if (offset > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
        return std::unexpected("offset does not fit in off_t");
    }
    off_t position;
    do {
        position = ::lseek(fd, static_cast<off_t>(offset), SEEK_SET);
    } while (position == static_cast<off_t>(-1) && errno == EINTR);
    if (position == static_cast<off_t>(-1)) {
        const int error = errno;
        return std::unexpected(errno_message("lseek failed", error));
    }
    if (static_cast<size_t>(position) != offset) {
        return std::unexpected("lseek returned an unexpected file offset");
    }
    return {};
}

struct ReadOutcome {
    size_t bytes = 0;
    std::string error;
};

ReadOutcome read_fully(int fd, char* destination, size_t count) {
    size_t bytes = 0;
    while (bytes < count) {
        const auto remaining = count - bytes;
        const auto chunk = std::min(
            remaining,
            static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
        ssize_t result;
        do {
            result = ::read(fd, destination + bytes, chunk);
        } while (result < 0 && errno == EINTR);
        if (result < 0) {
            const int error = errno;
            return {bytes, errno_message("read failed", error)};
        }
        if (result == 0) break;
        bytes += static_cast<size_t>(result);
    }
    return {bytes, {}};
}

void set_duration(FileLoader::LoadResult& result, Clock::time_point start) {
    result.duration_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

}  // namespace

void FileLoader::flush_system_cache() {
    // This usually requires root, we try but don't fail if it doesn't work
    int ret = system("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null 2>&1");
    if (ret != 0) {
        static bool warned = false;
        if (!warned) {
            ULOG(WARNING) << "Failed to flush system cache. Results may be affected by OS caching. Run with sudo for better accuracy.";
            warned = true;
        }
    }
}

FileLoader::LoadResult FileLoader::load(const LoadConfig& config, SharedMemory& mem) {
    if (config.flush_cache) {
        flush_system_cache();
    }

    switch (config.method) {
        case LoadMethod::Direct:
            return load_direct(config, mem);
        case LoadMethod::Copy:
            return load_copy(config, mem);
        case LoadMethod::Mmap:
            return load_mmap(config, mem);
        default:
            return {false, "Unknown load method", 0, 0};
    }
}

FileLoader::LoadResult FileLoader::load_direct(const LoadConfig& config, SharedMemory& mem) {
    LoadResult result;
    const auto start = Clock::now();

    // Direct IO requires O_DIRECT and aligned buffers.
    int fd = open_readonly(config.file_path, O_DIRECT);
    if (fd < 0) {
        UDLOG(INFO) << "O_DIRECT open failed for " << config.file_path
                    << ", falling back to normal open.";
        fd = open_readonly(config.file_path);
    }
    if (fd < 0) {
        const int error = errno;
        result.error_msg =
            "Failed to open file " + config.file_path + ": " +
            std::error_code(error, std::generic_category()).message();
        set_duration(result, start);
        return result;
    }
    ScopedFd file(fd);

    const auto resolved_size = resolve_read_size(file.get(), config);
    if (!resolved_size) {
        result.error_msg = "Cannot read file " + config.file_path + ": " +
                           resolved_size.error();
        set_duration(result, start);
        return result;
    }
    const size_t read_size = *resolved_size;
    if (read_size > mem.size) {
        result.error_msg =
            "Memory buffer too small for requested file read size";
        set_duration(result, start);
        return result;
    }
    if (read_size == 0) {
        result.success = true;
        set_duration(result, start);
        return result;
    }
    if (!mem.host_ptr) {
        result.error_msg = "SharedMemory host_ptr is null";
        set_duration(result, start);
        return result;
    }

    if (const auto sought = seek_to_offset(file.get(), config.offset); !sought) {
        result.error_msg = sought.error();
        set_duration(result, start);
        return result;
    }

    auto* const destination = static_cast<char*>(mem.host_ptr);
    const auto read = read_fully(file.get(), destination, read_size);
    result.bytes_loaded = read.bytes;
    if (!read.error.empty()) {
        result.error_msg = read.error;
    } else if (read.bytes != read_size) {
        result.error_msg =
            "Short read from file: expected " + std::to_string(read_size) +
            " bytes, read " + std::to_string(read.bytes) + " bytes";
    } else {
        result.success = true;
    }
    set_duration(result, start);
    return result;
}

FileLoader::LoadResult FileLoader::load_copy(const LoadConfig& config, SharedMemory& mem) {
    LoadResult result;
    const auto start = Clock::now();

    const int fd = open_readonly(config.file_path);
    if (fd < 0) {
        const int error = errno;
        result.error_msg =
            "Failed to open file " + config.file_path + ": " +
            std::error_code(error, std::generic_category()).message();
        set_duration(result, start);
        return result;
    }
    ScopedFd file(fd);

    const auto resolved_size = resolve_read_size(file.get(), config);
    if (!resolved_size) {
        result.error_msg = "Cannot read file " + config.file_path + ": " +
                           resolved_size.error();
        set_duration(result, start);
        return result;
    }
    const size_t read_size = *resolved_size;
    if (read_size > mem.size) {
        result.error_msg =
            "Memory buffer too small for requested file read size";
        set_duration(result, start);
        return result;
    }
    if (read_size == 0) {
        result.success = true;
        set_duration(result, start);
        return result;
    }
    if (!mem.host_ptr) {
        result.error_msg = "SharedMemory host_ptr is null";
        set_duration(result, start);
        return result;
    }

    void* const buffer = ::mmap(nullptr, read_size, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
                                -1, 0);
    if (buffer == MAP_FAILED) {
        const int error = errno;
        result.error_msg =
            errno_message("Failed to allocate temporary CPU buffer", error);
        set_duration(result, start);
        return result;
    }

    if (const auto sought = seek_to_offset(file.get(), config.offset); !sought) {
        ::munmap(buffer, read_size);
        result.error_msg = sought.error();
        set_duration(result, start);
        return result;
    }

    const auto read =
        read_fully(file.get(), static_cast<char*>(buffer), read_size);
    result.bytes_loaded = read.bytes;
    if (!read.error.empty()) {
        ::munmap(buffer, read_size);
        result.error_msg = read.error;
        set_duration(result, start);
        return result;
    }
    if (read.bytes != read_size) {
        ::munmap(buffer, read_size);
        result.error_msg =
            "Short read from file: expected " + std::to_string(read_size) +
            " bytes, read " + std::to_string(read.bytes) + " bytes";
        set_duration(result, start);
        return result;
    }

    std::memcpy(mem.host_ptr, buffer, read_size);
    const int unmap_result = ::munmap(buffer, read_size);
    if (unmap_result != 0) {
        const int error = errno;
        result.error_msg =
            errno_message("Failed to release temporary CPU buffer", error);
        set_duration(result, start);
        return result;
    }
    result.success = true;
    set_duration(result, start);
    return result;
}

FileLoader::LoadResult FileLoader::load_mmap(const LoadConfig& config, SharedMemory& mem) {
    LoadResult result;
    const auto start = Clock::now();

    const int fd = open_readonly(config.file_path);
    if (fd < 0) {
        const int error = errno;
        result.error_msg =
            "Failed to open file " + config.file_path + ": " +
            std::error_code(error, std::generic_category()).message();
        set_duration(result, start);
        return result;
    }
    ScopedFd file(fd);

    const auto resolved_size = resolve_read_size(file.get(), config);
    if (!resolved_size) {
        result.error_msg = "Cannot read file " + config.file_path + ": " +
                           resolved_size.error();
        set_duration(result, start);
        return result;
    }
    const size_t read_size = *resolved_size;
    if (read_size > mem.size) {
        result.error_msg =
            "Memory buffer too small for requested file read size";
        set_duration(result, start);
        return result;
    }
    if (read_size == 0) {
        result.success = true;
        set_duration(result, start);
        return result;
    }
    if (!mem.host_ptr) {
        result.error_msg = "SharedMemory host_ptr is null";
        set_duration(result, start);
        return result;
    }

    const long page_size_value = ::sysconf(_SC_PAGE_SIZE);
    if (page_size_value <= 0) {
        const int error = errno;
        result.error_msg = errno_message("Failed to get page size", error);
        set_duration(result, start);
        return result;
    }
    const auto page_size = static_cast<size_t>(page_size_value);
    if (config.offset > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
        result.error_msg = "offset does not fit in off_t";
        set_duration(result, start);
        return result;
    }
    const size_t delta = config.offset % page_size;
    const size_t map_offset = config.offset - delta;
    if (read_size > std::numeric_limits<size_t>::max() - delta) {
        result.error_msg = "mapped range overflows size_t";
        set_duration(result, start);
        return result;
    }
    const size_t map_length = delta + read_size;

    void* const mapped =
        ::mmap(nullptr, map_length, PROT_READ, MAP_PRIVATE, file.get(),
               static_cast<off_t>(map_offset));
    if (mapped == MAP_FAILED) {
        const int error = errno;
        result.error_msg = errno_message("mmap failed", error);
        set_duration(result, start);
        return result;
    }

    std::memcpy(mem.host_ptr, static_cast<const char*>(mapped) + delta,
                read_size);
    result.bytes_loaded = read_size;
    if (::munmap(mapped, map_length) != 0) {
        const int error = errno;
        result.error_msg = errno_message("munmap failed", error);
        set_duration(result, start);
        return result;
    }
    result.success = true;
    set_duration(result, start);
    return result;
}

bool FileLoader::has_capacity(
    const SharedMemory& mem, size_t expected_size) const noexcept {
    return mem.host_ptr != nullptr && mem.size >= expected_size;
}

bool FileLoader::verify_load(
    const SharedMemory& mem, const LoadConfig& config) const {
    if (mem.host_ptr == nullptr) return false;
    const int fd = open_readonly(config.file_path);
    if (fd < 0) return false;
    ScopedFd file(fd);

    const auto resolved_size = resolve_read_size(file.get(), config);
    if (!resolved_size || *resolved_size > mem.size) return false;
    const size_t expected_size = *resolved_size;
    if (expected_size == 0) return true;
    if (!seek_to_offset(file.get(), config.offset)) return false;

    const auto* const expected = static_cast<const char*>(mem.host_ptr);
    std::array<char, 16 * 1024> actual;
    size_t compared = 0;
    while (compared < expected_size) {
        const size_t chunk =
            std::min(expected_size - compared, actual.size());
        const auto read = read_fully(file.get(), actual.data(), chunk);
        if (!read.error.empty() || read.bytes != chunk) return false;
        if (std::memcmp(actual.data(), expected + compared, chunk) != 0) {
            return false;
        }
        compared += chunk;
    }
    return true;
}

bool FileLoader::verify_load(const SharedMemory& mem, size_t expected_size) {
    return has_capacity(mem, expected_size);
}

}  // namespace umsh::scenarios
