#pragma once

#include <umsh/core/core.hpp>
#include <umsh/core/backend_select.hpp>
#include <umsh/types.hpp>
#include <umsh/utils/error.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <string>
#include <memory>

namespace umsh::scenarios {

/**
 * @class FileLoader
 * @brief High-level wrapper for loading files into shared memory using various methods.
 * 
 * FileLoader provides a simplified interface for loading file data into pre-bound
 * shared memory using different access patterns (Direct, Copy, Mmap).
 * 
 * Usage pattern:
 * 1. User binds shared memory first using core->bind()
 * 2. Pass file info and the bound memory to FileLoader
 * 3. FileLoader handles the file I/O and data movement
 */
class FileLoader {
public:
    enum class LoadMethod {
        Direct, // Direct read to USM (O_DIRECT if supported)
        Copy,   // Read to CPU buffer, then copy to USM
        Mmap    // Mmap file, then copy to USM
    };

    static std::string get_method_name(LoadMethod method) {
        switch (method) {
            case LoadMethod::Direct: return "Direct";
            case LoadMethod::Copy: return "Copy";
            case LoadMethod::Mmap: return "Mmap";
            default: return "Unknown";
        }
    }

    /**
     * @brief File loading configuration
     */
    struct LoadConfig {
        std::string file_path;      // Path to the file
        size_t offset = 0;          // Byte offset in the file to start reading
        size_t size = 0;            // Bytes to read; 0 reads from offset to EOF
        LoadMethod method = LoadMethod::Direct;
        bool flush_cache = true;    // Whether to flush system cache before loading
    };

    /**
     * @brief Result of file loading operation
     */
    struct LoadResult {
        // True only when the complete effective range was loaded.
        bool success = false;
        std::string error_msg;
        // Actual bytes transferred; may be nonzero when an I/O error or a
        // short read makes the load fail.
        size_t bytes_loaded = 0;
        double duration_ms = 0;     // Operation duration in milliseconds
    };

    /**
     * @brief Constructor
     * @param core Pointer to the Core instance (must remain valid during FileLoader lifetime)
     */
    explicit FileLoader(core::PlatformCore* core) : m_core(core) {
        if (!core) {
            throw std::invalid_argument("Core pointer cannot be null");
        }
    }

    /**
     * @brief Load file into pre-bound shared memory
     * 
     * @param config File loading configuration
     * @param mem Pre-bound shared memory (must be bound with core->bind())
     * @return LoadResult containing success status and operation details
     */
    LoadResult load(const LoadConfig& config, SharedMemory& mem);

    /**
     * @brief Check whether memory has space for expected_size bytes
     * @param mem Memory to inspect
     * @param expected_size Required capacity in bytes
     */
    [[nodiscard]] bool has_capacity(
        const SharedMemory& mem, size_t expected_size) const noexcept;

    /**
     * @brief Verify memory against the file range selected by config
     *
     * Re-reads the source file and compares bytes without modifying memory.
     * Returns false for an invalid range, an I/O failure, insufficient
     * capacity, or any byte mismatch. config.method and config.flush_cache
     * are ignored.
     */
    [[nodiscard]] bool verify_load(
        const SharedMemory& mem, const LoadConfig& config) const;

    /**
     * @deprecated Only checked capacity and never compared bytes. Use
     * has_capacity() for that check or verify_load(mem, config) for content
     * verification.
     */
    [[deprecated("verify_load(size_t) only checked capacity; use has_capacity() or verify_load(mem, config)")]]
    [[nodiscard]] bool verify_load(const SharedMemory& mem, size_t expected_size);

private:
    core::PlatformCore* m_core;

    // Private helper methods
    void flush_system_cache();
    
    LoadResult load_direct(const LoadConfig& config, SharedMemory& mem);
    LoadResult load_copy(const LoadConfig& config, SharedMemory& mem);
    LoadResult load_mmap(const LoadConfig& config, SharedMemory& mem);
};

}  // namespace umsh::scenarios
