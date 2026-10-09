#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>
#include <common/benchmark/subprocess.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <immintrin.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

class IntelSsdLoadBenchmark : public IntelBenchmark {
private:
    // ARL/LNL compute-runtime external-host-pointer USM uses 64 KiB backing.
    static constexpr size_t kGpuImportGranularity = 64 * KB;

    enum class DropCachesAccess {
        Unchecked,
        Direct,
        Sudo,
    };

    CpuCoreManager::ptr m_core_manager;
    cl_command_queue m_queue = nullptr;
    DropCachesAccess m_drop_caches_access = DropCachesAccess::Unchecked;

public:
    enum class CacheFlushMethod {
        Fadvise,
        DropCaches,
    };

    enum class TestType {
        Direct, // Direct read to USM
        Copy,   // Read to Host USM, then copy on the GPU
        Mmap    // Mmap the file, then copy on the GPU
    };

    static std::string get_test_type_name(TestType type) {
        switch (type) {
            case TestType::Direct: return "Direct";
            case TestType::Copy: return "Copy";
            case TestType::Mmap: return "Mmap";
            default: return "Unknown";
        }
    }

    static std::string get_cache_flush_method_name(CacheFlushMethod method) {
        switch (method) {
            case CacheFlushMethod::Fadvise: return "fadvise";
            case CacheFlushMethod::DropCaches: return "drop_caches";
            default: return "unknown";
        }
    }

    struct SsdLoadTest : public IntelBenchmark::TestCase {
        size_t buffer_size;
        size_t iterations = 1;
        TestType type;
        std::string temp_file_path = "./tmp/umsh_ssd_test.dat";
        CacheFlushMethod cache_flush_method = CacheFlushMethod::Fadvise;
        size_t direct_io_memory_alignment = 0;
        size_t direct_io_offset_alignment = 0;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            return {{
                .page_size = binding::PageSize::THP,
                .bytes_per_mapping = buffer_size,
                .concurrent_mappings = 1,
            }};
        }
    };

    struct SsdLoadResult : public IntelBenchmark::TestResult {
        SsdLoadTest test;
        double latency_ms = 0;
        double bandwidth_gbs = 0;
        binding::BindingInfo binding_info;
        bool payload_verified = false;
        CsvDict to_csv_dict() const override {
            return {
                {"buffer_size", std::to_string(test.buffer_size)},
                {"iterations", std::to_string(test.iterations)},
                {"type", get_test_type_name(test.type)},
                {"cache_flush_method", get_cache_flush_method_name(test.cache_flush_method)},
                {"direct_io", test.type == TestType::Direct
                    ? "required" : "not_applicable"},
                {"requested_page_size", binding::get_page_size_name(
                    binding_info.requested.page_size)},
                {"requested_cpu_cache", binding::get_cpu_cache_policy_name(
                    binding_info.requested.cpu_cache)},
                {"requested_gpu_cache", binding::get_gpu_cache_policy_name(
                    binding_info.requested.gpu_cache)},
                {"requested_coherency", binding::get_coherency_name(
                    binding_info.requested.coherency)},
                {"effective_page_size", binding::get_page_size_name(
                    binding_info.effective.page_size)},
                {"effective_cpu_cache", binding::get_cpu_cache_policy_name(
                    binding_info.effective.cpu_cache)},
                {"effective_gpu_cache", binding::get_gpu_cache_policy_name(
                    binding_info.effective.gpu_cache)},
                {"effective_coherency", binding::get_coherency_name(
                    binding_info.effective.coherency)},
                {"backing", binding::get_backing_kind_name(binding_info.backing)},
                {"binding_verification", binding::get_binding_verification_name(
                    binding_info.verification)},
                {"same_backing", binding_info.same_backing ? "true" : "false"},
                {"payload_verified", payload_verified ? "true" : "false"},
                {"status", status ? "Success" : "Failure"},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)}
            };
        }
    };

    struct Config : public IntelBenchmark::Config {
        int core_id = 1;
        size_t file_size = 1 * GB;
        std::string temp_file_path = "./tmp/umsh_ssd_test.dat";
        bool reuse_existing = false;
    };

    IntelSsdLoadBenchmark(core::Core<IntelCore>* core, Config config)
        : IntelBenchmark(core, std::move(static_cast<IntelBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
        create_temp_file(
            get_gpu_import_size(config.file_size), config.temp_file_path,
            config.reuse_existing
        );
        auto affinity_result = m_core_manager->bind();
        if (!affinity_result) {
            ULOG(FATAL) << "Failed to pin SSD benchmark to CPU core "
                        << config.core_id << ": "
                        << affinity_result.error().message();
        }
        cl_int error = CL_SUCCESS;
        m_queue = clCreateCommandQueueWithProperties(
            m_context->get(), m_context->get_device()(), nullptr, &error
        );
        if (error != CL_SUCCESS || !m_queue) {
            ULOG(FATAL) << "Failed to create the GPU copy command queue: "
                        << ocl::cl_get_error_string(error);
        }
    }

    ~IntelSsdLoadBenchmark() override {
        if (m_queue) {
            clReleaseCommandQueue(m_queue);
        }
    }

protected:
    void create_temp_file(size_t size, const std::string& path,
                          bool reuse_existing) {
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::error_code directory_error;
            std::filesystem::create_directories(parent, directory_error);
            if (directory_error) {
                ULOG(FATAL) << "Failed to create temporary file directory "
                            << parent << ": " << directory_error.message();
            }
        }
        if (std::filesystem::exists(path)) {
            if (!std::filesystem::is_regular_file(path)) {
                ULOG(FATAL) << "Existing SSD data path is not a regular file: "
                            << path;
            }
            auto current_size = std::filesystem::file_size(path);
            if (!reuse_existing) {
                ULOG(FATAL) << "Refusing to overwrite existing SSD data file "
                            << path << "; pass --reuse_existing=true only for "
                            << "a benchmark-owned file";
            }
            if (current_size != size) {
                ULOG(FATAL) << "Existing SSD data file has size "
                            << current_size << " bytes, expected exactly "
                            << size << "; refusing to truncate or extend it";
            }
            return;
        }

        ULOG(INFO) << "Creating temp file: " << path << " size: " << format_size(size);
        const int ret = umsh::tools::benchmark::run_interruptible_process({
            "/bin/dd",
            "if=/dev/urandom",
            "of=" + path,
            "bs=1M",
            "count=" + std::to_string(size),
            "iflag=count_bytes",
            "conv=excl,fsync",
            "status=none",
        });
        if (ret != 0) {
            ULOG(FATAL) << "Failed to create temp file with dd: " << path
                        << " (exit code " << ret << ")";
        }

        std::error_code file_size_error;
        const auto actual_size = std::filesystem::file_size(path, file_size_error);
        if (file_size_error || actual_size != size) {
            ULOG(FATAL) << "Temporary file has unexpected size: " << path
                        << " (expected " << size << " bytes, got "
                        << (file_size_error ? 0 : actual_size) << " bytes)";
        }
    }

    void ensure_drop_caches_access() {
        if (m_drop_caches_access != DropCachesAccess::Unchecked) {
            return;
        }

        if (geteuid() == 0) {
            m_drop_caches_access = DropCachesAccess::Direct;
            ULOG(INFO) << "Cache flush method=drop_caches (direct root access)";
            return;
        }

        const int sudo_check = umsh::tools::benchmark::run_interruptible_process({
            "/bin/sh",
            "-c",
            "/usr/bin/sudo -n -l /usr/bin/tee /proc/sys/vm/drop_caches "
            "> /dev/null 2>&1",
        });
        if (sudo_check != 0) {
            ULOG(FATAL) << "cache_flush_method=drop_caches requires root or "
                        << "non-interactive sudo permission for: "
                        << "/usr/bin/tee /proc/sys/vm/drop_caches. "
                        << "Run sudo -v before the benchmark or select "
                        << "--cache_flush_method=fadvise";
        }

        m_drop_caches_access = DropCachesAccess::Sudo;
        ULOG(INFO) << "Cache flush method=drop_caches (non-interactive sudo)";
    }

    void drop_system_caches() {
        ensure_drop_caches_access();
        const char* command = m_drop_caches_access == DropCachesAccess::Direct
            ? "/bin/sync; echo 3 > /proc/sys/vm/drop_caches"
            : "/bin/sync; echo 3 | /usr/bin/sudo -n /usr/bin/tee "
              "/proc/sys/vm/drop_caches > /dev/null 2>&1";
        const int ret = umsh::tools::benchmark::run_interruptible_process({
            "/bin/sh",
            "-c",
            command,
        });
        if (ret != 0) {
            ULOG(FATAL) << "Failed to execute cache_flush_method=drop_caches "
                        << "(exit code " << ret << "); no fallback was requested";
        }
    }

    static size_t get_iteration_count(const SsdLoadTest& test) {
        return std::max<size_t>(test.iterations, 1);
    }

    static size_t get_gpu_import_size(size_t size) {
        return ((size + kGpuImportGranularity - 1) / kGpuImportGranularity) *
               kGpuImportGranularity;
    }

    static void read_exact(int fd, void* destination, size_t size,
                           const std::string& path) {
        size_t bytes_read = 0;
        auto* current = static_cast<char*>(destination);
        while (bytes_read < size) {
            const ssize_t result = read(fd, current + bytes_read, size - bytes_read);
            if (result > 0) {
                bytes_read += static_cast<size_t>(result);
                continue;
            }
            if (result < 0 && errno == EINTR) {
                continue;
            }
            if (result == 0) {
                ULOG(FATAL) << "Unexpected end of file while reading " << path
                            << " (expected " << size << " bytes, got "
                            << bytes_read << " bytes)";
            }
            const std::error_code error(errno, std::generic_category());
            ULOG(FATAL) << "Failed to read " << path << ": " << error.message();
        }
    }

    const char* get_usm_type_name(const void* pointer) {
        cl_unified_shared_memory_type_intel type = CL_MEM_TYPE_UNKNOWN_INTEL;
        const cl_int error = m_context->clGetMemAllocInfoINTEL(
            m_context->get(),
            pointer,
            CL_MEM_ALLOC_TYPE_INTEL,
            sizeof(type),
            &type,
            nullptr
        );
        if (error != CL_SUCCESS) {
            return "query-failed";
        }
        switch (type) {
            case CL_MEM_TYPE_HOST_INTEL: return "host";
            case CL_MEM_TYPE_DEVICE_INTEL: return "device";
            case CL_MEM_TYPE_SHARED_INTEL: return "shared";
            case CL_MEM_TYPE_UNKNOWN_INTEL: return "unknown";
            default: return "invalid";
        }
    }

    void enqueue_gpu_copy(void* destination, const void* source, size_t size) {
        if (!destination || !source) {
            ULOG(FATAL) << "GPU copy received a null USM pointer";
        }

        const cl_int error = m_context->clEnqueueMemcpyINTEL(
            m_queue,
            CL_TRUE,
            destination,
            source,
            size,
            0,
            nullptr,
            nullptr
        );
        if (error != CL_SUCCESS) {
            ULOG(FATAL) << "clEnqueueMemcpyINTEL failed: "
                        << ocl::cl_get_error_string(error)
                        << " (source USM type=" << get_usm_type_name(source)
                        << ", destination USM type="
                        << get_usm_type_name(destination) << ")";
        }
    }

    void verify_gpu_visible_payload(const SharedMemory& memory, size_t size,
                                    const std::string& path) {
        constexpr size_t kVerificationChunkSize = 1 * MB;
        std::vector<unsigned char> expected(
            std::min(size, kVerificationChunkSize)
        );
        cl_int allocation_error = CL_SUCCESS;
        void* actual = m_context->clHostMemAllocINTEL(
            nullptr, expected.size(), 0, &allocation_error
        );
        if (allocation_error != CL_SUCCESS || !actual) {
            ULOG(FATAL) << "Failed to allocate Direct GPU verification USM: "
                        << ocl::cl_get_error_string(allocation_error);
        }
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            const std::error_code error(errno, std::generic_category());
            free_usm(actual, "SSD GPU verification Host USM");
            ULOG(FATAL) << "Failed to open " << path
                        << " for Direct verification: " << error.message();
        }

        const auto* device_bytes =
            static_cast<const unsigned char*>(memory.device_ptr);
        size_t verified = 0;
        bool source_has_nonzero_byte = false;
        while (verified < size) {
            const size_t chunk = std::min(expected.size(), size - verified);
            read_exact(fd, expected.data(), chunk, path);
            enqueue_gpu_copy(actual, device_bytes + verified, chunk);
            const auto* actual_bytes =
                static_cast<const unsigned char*>(actual);
            for (size_t i = 0; i < chunk; ++i) {
                source_has_nonzero_byte = source_has_nonzero_byte || expected[i] != 0;
                if (actual_bytes[i] != expected[i]) {
                    close(fd);
                    free_usm(actual, "SSD GPU verification Host USM");
                    ULOG(FATAL) << "SSD GPU-visible verification failed at byte "
                                << verified + i << " (expected "
                                << static_cast<unsigned>(expected[i]) << ", got "
                                << static_cast<unsigned>(actual_bytes[i])
                                << ")";
                }
            }
            verified += chunk;
        }
        if (!source_has_nonzero_byte) {
            close(fd);
            free_usm(actual, "SSD GPU verification Host USM");
            ULOG(FATAL) << "SSD verification source is all zero; "
                           "refusing a vacuous payload check";
        }
        if (close(fd) != 0) {
            const std::error_code error(errno, std::generic_category());
            free_usm(actual, "SSD GPU verification Host USM");
            ULOG(FATAL) << "Failed to close " << path
                        << " after Direct verification: " << error.message();
        }
        free_usm(actual, "SSD GPU verification Host USM");
    }

    void poison_destination(const SharedMemory& memory, size_t size) {
        constexpr unsigned char kPoison = 0xa5;
        const cl_int fill_error = m_context->clEnqueueMemFillINTEL(
            m_queue, memory.device_ptr, &kPoison, sizeof(kPoison), size,
            0, nullptr, nullptr
        );
        if (fill_error != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to poison SSD destination through the GPU: "
                        << ocl::cl_get_error_string(fill_error);
        }
        const cl_int finish_error = clFinish(m_queue);
        if (finish_error != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to complete SSD destination poison: "
                        << ocl::cl_get_error_string(finish_error);
        }
    }

    void free_usm(void* pointer, const char* description) {
        if (!pointer) {
            return;
        }
        const cl_int error = m_context->clMemFreeINTEL(pointer);
        if (error != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to free " << description << ": "
                        << ocl::cl_get_error_string(error);
        }
    }

    void advise_file_access_pattern(int fd, size_t size) {
#if defined(POSIX_FADV_SEQUENTIAL)
        (void)posix_fadvise(fd, 0, static_cast<off_t>(size), POSIX_FADV_SEQUENTIAL);
#else
        (void)fd;
        (void)size;
#endif
#if defined(POSIX_FADV_NOREUSE)
        (void)posix_fadvise(fd, 0, static_cast<off_t>(size), POSIX_FADV_NOREUSE);
#endif
    }

    void evict_file_cache(int fd, size_t size) {
#if defined(POSIX_FADV_DONTNEED)
        const long system_page_size = sysconf(_SC_PAGESIZE);
        const size_t page_size = system_page_size > 0
            ? static_cast<size_t>(system_page_size)
            : 4096;
        const size_t aligned_size = ((size + page_size - 1) / page_size) * page_size;
        int ret = posix_fadvise(
            fd,
            0,
            static_cast<off_t>(aligned_size),
            POSIX_FADV_DONTNEED
        );
        if (ret != 0) {
            const std::error_code error(ret, std::generic_category());
            ULOG(FATAL) << "cache_flush_method=fadvise failed: "
                        << error.message() << "; no fallback was requested";
        }
#else
        (void)fd;
        (void)size;
        ULOG(FATAL) << "cache_flush_method=fadvise is unsupported on this platform";
#endif
    }

    void evict_file_cache(const std::string& path, size_t size) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            const std::error_code error(errno, std::generic_category());
            ULOG(FATAL) << "cache_flush_method=fadvise failed to open "
                        << path << ": " << error.message()
                        << "; no fallback was requested";
        }
        evict_file_cache(fd, size);
        close(fd);
    }

    void flush_file_cache(const SsdLoadTest& test, size_t size) {
        switch (test.cache_flush_method) {
            case CacheFlushMethod::Fadvise:
                evict_file_cache(test.temp_file_path, size);
                return;
            case CacheFlushMethod::DropCaches:
                drop_system_caches();
                return;
        }
        ULOG(FATAL) << "Unknown cache flush method";
    }

    std::unique_ptr<TestResult> run_case(const TestCase& test_case) override {
        const auto& test = static_cast<const SsdLoadTest&>(test_case);
        auto result = std::make_unique<SsdLoadResult>();
        result->test = test;
        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                  << ", Iterations=" << get_iteration_count(test)
                  << ", Type=" << get_test_type_name(test.type)
                  << ", Cache Flush=" << get_cache_flush_method_name(test.cache_flush_method);

        if (test.cache_flush_method == CacheFlushMethod::DropCaches) {
            ensure_drop_caches_access();
        }

        if (test.type == TestType::Direct &&
            (test.direct_io_offset_alignment == 0 ||
             test.buffer_size % test.direct_io_offset_alignment != 0)) {
            result->status = std::unexpected(
                std::make_error_code(std::errc::invalid_argument)
            );
            return result;
        }

        const binding::BindOptions bind_options{
            .page_size = binding::PageSize::THP,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = binding::Coherency::OneWayCC,
        };
        result->binding_info.requested = bind_options;
        auto res_mem = m_core->bind(
            get_gpu_import_size(test.buffer_size),
            bind_options
        );
        if (!res_mem) {
            result->status = std::unexpected(res_mem.error());
            return result;
        }
        SharedMemory usm_mem = std::move(*res_mem);
        result->binding_info = usm_mem.binding;

        if (test.type == TestType::Direct &&
            (test.direct_io_memory_alignment == 0 ||
             reinterpret_cast<std::uintptr_t>(usm_mem.host_ptr) %
                 test.direct_io_memory_alignment != 0)) {
            result->status = std::unexpected(
                std::make_error_code(std::errc::invalid_argument)
            );
            (void)m_core->unbind(usm_mem);
            return result;
        }
        poison_destination(usm_mem, test.buffer_size);

        double duration_ms = 0;
        if (test.type == TestType::Mmap) {
            duration_ms = run_mmap(test, usm_mem);
        } else if (test.type == TestType::Direct) {
            duration_ms = run_direct(test, usm_mem);
        } else {
            duration_ms = run_base(test, usm_mem);
        }
        verify_gpu_visible_payload(
            usm_mem, test.buffer_size, test.temp_file_path
        );
        result->payload_verified = true;

        auto unbind_result = m_core->unbind(usm_mem);
        if (!unbind_result) {
            result->status = std::unexpected(unbind_result.error());
            return result;
        }
        result->latency_ms = duration_ms;
        result->bandwidth_gbs = (1.0 * test.buffer_size / GB) / (duration_ms / 1000.0);
        result->status = {};

        ULOG(INFO) << "Test completed: Latency=" << result->latency_ms << " ms, Bandwidth=" << result->bandwidth_gbs << " GB/s";

        return result;
    }

    double run_base(const SsdLoadTest& test, SharedMemory& usm_mem) {
        cl_int allocation_error = CL_SUCCESS;
        void* source_usm = m_context->clHostMemAllocINTEL(
            nullptr, test.buffer_size, 0, &allocation_error
        );
        if (allocation_error != CL_SUCCESS || !source_usm) {
            ULOG(FATAL) << "Failed to allocate the GPU-copy source Host USM: "
                        << ocl::cl_get_error_string(allocation_error);
        }

        double total_ms = 0;
        size_t completed_iterations = 0;
        const size_t iters = get_iteration_count(test);
        for (size_t i = 0; i < iters; ++i) {
            flush_file_cache(test, test.buffer_size);

            int fd = open(test.temp_file_path.c_str(), O_RDONLY);
            if (fd < 0) {
                const std::error_code error(errno, std::generic_category());
                ULOG(FATAL) << "Failed to open " << test.temp_file_path
                            << ": " << error.message();
            }
            advise_file_access_pattern(fd, test.buffer_size);

            auto start = std::chrono::steady_clock::now();
            
            read_exact(fd, source_usm, test.buffer_size, test.temp_file_path);
            close(fd);

            enqueue_gpu_copy(
                usm_mem.device_ptr, source_usm, test.buffer_size
            );

            auto end = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(end - start).count();
            ++completed_iterations;
        }

        free_usm(source_usm, "GPU-copy source Host USM");
        return completed_iterations == 0 ? 0 : total_ms / completed_iterations;
    }

    double run_direct(const SsdLoadTest& test, SharedMemory& usm_mem) {
        double total_ms = 0;
        size_t completed_iterations = 0;
        const size_t iters = get_iteration_count(test);

        for (size_t i = 0; i < iters; ++i) {
            flush_file_cache(test, test.buffer_size);

            // Direct IO requires O_DIRECT and aligned buffers
            int fd = open(test.temp_file_path.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) {
                const std::error_code error(errno, std::generic_category());
                ULOG(FATAL) << "Failed to open " << test.temp_file_path
                            << " with O_DIRECT: " << error.message()
                            << "; refusing buffered fallback for a Direct row";
            }
            advise_file_access_pattern(fd, test.buffer_size);

            auto start = std::chrono::steady_clock::now();

            read_exact(fd, usm_mem.host_ptr, test.buffer_size, test.temp_file_path);
            close(fd);

            auto end = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(end - start).count();
            ++completed_iterations;
        }

        return completed_iterations == 0 ? 0 : total_ms / completed_iterations;
    }

    double run_mmap(const SsdLoadTest& test, SharedMemory& usm_mem) {
        double total_ms = 0;
        size_t completed_iterations = 0;
        const size_t iters = get_iteration_count(test);

        for (size_t i = 0; i < iters; ++i) {
            flush_file_cache(test, get_gpu_import_size(test.buffer_size));

            int fd = open(test.temp_file_path.c_str(), O_RDONLY);
            if (fd < 0) {
                const std::error_code error(errno, std::generic_category());
                ULOG(FATAL) << "Failed to open " << test.temp_file_path
                            << ": " << error.message();
            }
            advise_file_access_pattern(fd, test.buffer_size);

            auto start = std::chrono::steady_clock::now();

            const size_t mapped_size = get_gpu_import_size(test.buffer_size);
            void* mmap_ptr = mmap(
                nullptr,
                mapped_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE,
                fd,
                0
            );
            if (mmap_ptr == MAP_FAILED) {
                const std::error_code error(errno, std::generic_category());
                close(fd);
                ULOG(FATAL) << "Failed to mmap " << test.temp_file_path
                            << ": " << error.message();
            }

            SharedMemory mapped_mem {
                .host_ptr = mmap_ptr,
                .device_ptr = nullptr,
                .size = test.buffer_size,
                .aligned_size = mapped_size,
                .binding = {
                    .requested = {
                        .page_size = binding::PageSize::Default,
                        .cpu_cache = binding::CpuCachePolicy::WriteBack,
                        .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                        .coherency = binding::Coherency::OneWayCC,
                    },
                    .effective = {
                        .page_size = binding::PageSize::Default,
                        .cpu_cache = binding::CpuCachePolicy::WriteBack,
                        .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                        .coherency = binding::Coherency::OneWayCC,
                    },
                    .backing = binding::BackingKind::IntelUserptrUsm,
                    .verification = binding::BindingVerification::BackendContract,
                    .same_backing = true,
                },
                .context = nullptr,
            };
            auto register_result = m_core->gpu_register_external(mapped_mem);
            if (!register_result) {
                munmap(mmap_ptr, mapped_size);
                close(fd);
                ULOG(FATAL) << "Failed to register the mmap source as USM: "
                            << register_result.error().message();
            }

            enqueue_gpu_copy(
                usm_mem.device_ptr, mapped_mem.device_ptr, test.buffer_size
            );

            auto unregister_result = m_core->gpu_unregister_external(mapped_mem);
            if (!unregister_result) {
                ULOG(FATAL) << "Failed to unregister the mmap source USM: "
                            << unregister_result.error().message();
            }
            munmap(mmap_ptr, mapped_size);
            close(fd);

            auto end = std::chrono::steady_clock::now();
            total_ms +=
                std::chrono::duration<double, std::milli>(end - start).count();
            ++completed_iterations;
        }

        return completed_iterations == 0 ? 0 : total_ms / completed_iterations;
    }
};

#endif // __UMSH_BACKEND_INTEL
