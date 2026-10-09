#include <umsh/scenarios/file_loader.hpp>
#include <umsh/log/log.hpp>
#include <chrono>
#include <filesystem>
#include <cstring>
#include <algorithm>

namespace umsh::scenarios {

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

size_t FileLoader::get_read_size(const LoadConfig& config, const std::string& file_path) {
    std::error_code ec;
    size_t file_size = std::filesystem::file_size(file_path, ec);
    if (ec) {
        return 0;
    }
    
    if (config.size > 0) {
        return std::min(config.size, file_size - config.offset);
    }
    return file_size - config.offset;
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
    auto start = std::chrono::high_resolution_clock::now();

    // Direct IO requires O_DIRECT and aligned buffers
    int flags = O_RDONLY;
    // Check if O_DIRECT is supported or appropriate
    int fd = open(config.file_path.c_str(), flags | O_DIRECT);
    if (fd < 0) {
        UDLOG(INFO) << "O_DIRECT open failed for " << config.file_path << ", falling back to normal open.";
        fd = open(config.file_path.c_str(), flags);
    }

    if (fd < 0) {
        result.error_msg = "Failed to open file: " + config.file_path;
        return result;
    }

    if (config.offset > 0) {
        if (lseek(fd, config.offset, SEEK_SET) == (off_t)-1) {
            close(fd);
            result.error_msg = "Failed to seek in file";
            return result;
        }
    }

    size_t read_size = get_read_size(config, config.file_path);
    if (read_size > mem.size) {
        close(fd);
        result.error_msg = "Memory buffer too small for requested file read size";
        return result;
    }

    size_t bytes_read = 0;
    char* curr_ptr = static_cast<char*>(mem.host_ptr);
    while (bytes_read < read_size) {
        ssize_t res = read(fd, curr_ptr + bytes_read, read_size - bytes_read);
        if (res < 0) {
            result.error_msg = "Error reading file: " + std::string(strerror(errno));
            close(fd);
            return result;
        }
        if (res == 0) break;
        bytes_read += res;
    }
    close(fd);

    auto end = std::chrono::high_resolution_clock::now();
    result.duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.bytes_loaded = bytes_read;
    result.success = true;
    return result;
}

FileLoader::LoadResult FileLoader::load_copy(const LoadConfig& config, SharedMemory& mem) {
    LoadResult result;
    auto start = std::chrono::high_resolution_clock::now();

    int fd = open(config.file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        result.error_msg = "Failed to open file: " + config.file_path;
        return result;
    }

    size_t read_size = get_read_size(config, config.file_path);
    if (read_size > mem.size) {
        close(fd);
        result.error_msg = "Memory buffer too small for requested file read size";
        return result;
    }

    // Allocate temporary CPU buffer
    void* host_ptr = mmap(nullptr, read_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (host_ptr == MAP_FAILED) {
        close(fd);
        result.error_msg = "Failed to allocate temporary CPU buffer";
        return result;
    }

    if (config.offset > 0) {
        lseek(fd, config.offset, SEEK_SET);
    }

    size_t bytes_read = 0;
    char* curr_ptr = static_cast<char*>(host_ptr);
    while (bytes_read < read_size) {
        ssize_t res = read(fd, curr_ptr + bytes_read, read_size - bytes_read);
        if (res <= 0) break;
        bytes_read += res;
    }
    close(fd);

    std::memcpy(mem.host_ptr, host_ptr, bytes_read);
    munmap(host_ptr, read_size);

    auto end = std::chrono::high_resolution_clock::now();
    result.duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.bytes_loaded = bytes_read;
    result.success = true;
    return result;
}

FileLoader::LoadResult FileLoader::load_mmap(const LoadConfig& config, SharedMemory& mem) {
    LoadResult result;
    auto start = std::chrono::high_resolution_clock::now();

    int fd = open(config.file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        result.error_msg = "Failed to open file: " + config.file_path;
        return result;
    }

    size_t read_size = get_read_size(config, config.file_path);
    if (read_size > mem.size) {
        close(fd);
        result.error_msg = "Memory buffer too small for requested file read size";
        return result;
    }

    void* mmap_ptr = mmap(nullptr, read_size, PROT_READ, MAP_PRIVATE, fd, config.offset);
    if (mmap_ptr != MAP_FAILED) {
        std::memcpy(mem.host_ptr, mmap_ptr, read_size);
        munmap(mmap_ptr, read_size);
        result.bytes_loaded = read_size;
        result.success = true;
    } else {
        result.error_msg = "mmap failed: " + std::string(strerror(errno));
    }
    close(fd);

    auto end = std::chrono::high_resolution_clock::now();
    result.duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    return result;
}

bool FileLoader::verify_load(const SharedMemory& mem, size_t expected_size) {
    return mem.host_ptr != nullptr && mem.size >= expected_size;
}

}  // namespace umsh::scenarios
