#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/cpu.cuh>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/cuda.hpp>
#include <common/benchmark/subprocess.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <cerrno>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

cudaError_t launch_cuda_ssd_payload_compare(
    const unsigned char* actual, const unsigned char* expected,
    size_t count, unsigned long long* first_mismatch
);

class CudaSsdLoadBenchmark : public CudaBenchmark {
private:
    struct OperationFailure {
        std::error_code error;
        std::string stage;
        std::string detail;
    };

    template <typename T>
    using OperationResult = std::expected<T, OperationFailure>;

    CpuCoreManager::ptr m_core_manager;

public:
    enum class CacheFlushMethod {
        Fadvise,
        DropCaches,
    };

    enum class TestType {
        Direct,
        Copy,
        Mmap,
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

    struct SsdLoadTest : public CudaBenchmark::TestCase {
        size_t buffer_size;
        size_t iterations = 1;
        TestType type;
        std::string temp_file_path = "./tmp/umsh_ssd_test.dat";
        CacheFlushMethod cache_flush_method = CacheFlushMethod::Fadvise;
        size_t direct_io_memory_alignment = 0;
        size_t direct_io_offset_alignment = 0;
    };

    struct SsdLoadResult : public CudaBenchmark::TestResult {
        SsdLoadTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
        binding::BindingInfo binding_info;
        bool payload_verified = false;

        CsvDict to_csv_dict() const override {
            return {
                {"buffer_size", std::to_string(test.buffer_size)},
                {"iterations", std::to_string(test.iterations)},
                {"type", get_test_type_name(test.type)},
                {"cache_flush_method",
                 get_cache_flush_method_name(test.cache_flush_method)},
                {"direct_io",
                 test.type == TestType::Direct ? "required" : "not_applicable"},
                {"requested_page_size",
                 binding::get_page_size_name(binding_info.requested.page_size)},
                {"requested_cpu_cache",
                 binding::get_cpu_cache_policy_name(
                     binding_info.requested.cpu_cache)},
                {"requested_gpu_cache",
                 binding::get_gpu_cache_policy_name(
                     binding_info.requested.gpu_cache)},
                {"requested_coherency",
                 binding::get_coherency_name(
                     binding_info.requested.coherency)},
                {"effective_page_size",
                 binding::get_page_size_name(binding_info.effective.page_size)},
                {"effective_cpu_cache",
                 binding::get_cpu_cache_policy_name(
                     binding_info.effective.cpu_cache)},
                {"effective_gpu_cache",
                 binding::get_gpu_cache_policy_name(
                     binding_info.effective.gpu_cache)},
                {"effective_coherency",
                 binding::get_coherency_name(
                     binding_info.effective.coherency)},
                {"backing",
                 binding::get_backing_kind_name(binding_info.backing)},
                {"binding_verification",
                 binding::get_binding_verification_name(
                     binding_info.verification)},
                {"same_backing",
                 binding_info.same_backing ? "true" : "false"},
                {"payload_verified", payload_verified ? "true" : "false"},
                {"status", status ? "Success" : "Failure"},
                {"failure_stage", failure_stage},
                {"error_detail", error_detail},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)},
            };
        }
    };

    struct Config : public CudaBenchmark::Config {
        int core_id = 1;
        size_t file_size = 1 * GB;
        std::string temp_file_path = "./tmp/umsh_ssd_test.dat";
        bool reuse_existing = false;
    };

    CudaSsdLoadBenchmark(core::Core<CudaCore>* core, Config config)
        : CudaBenchmark(
              core,
              std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
        auto file_result = create_temp_file(
            config.file_size, config.temp_file_path, config.reuse_existing
        );
        if (!file_result) {
            ULOG(FATAL) << file_result.error().stage << " failed: "
                        << file_result.error().detail;
        }
    }

protected:
    static OperationFailure system_failure(std::string stage,
                                           std::error_code error,
                                           std::string detail = {}) {
        if (detail.empty()) detail = error.message();
        return {error, std::move(stage), std::move(detail)};
    }

    static OperationFailure cuda_failure(std::string stage,
                                         cudaError_t error) {
        return system_failure(
            std::move(stage), std::make_error_code(std::errc::io_error),
            cudaGetErrorString(error));
    }

    static void append_failure(OperationFailure& primary,
                               const OperationFailure& secondary) {
        primary.stage += "+" + secondary.stage;
        primary.detail += ";" + secondary.stage + ":" + secondary.detail;
    }

    static size_t get_iteration_count(const SsdLoadTest& test) {
        return std::max<size_t>(test.iterations, 1);
    }

    OperationResult<void> create_temp_file(size_t size,
                                           const std::string& path,
                                           bool reuse_existing) {
        std::error_code filesystem_error;
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, filesystem_error);
            if (filesystem_error) {
                return std::unexpected(system_failure(
                    "temp_file_directory", filesystem_error));
            }
        }
        const bool exists = std::filesystem::exists(path, filesystem_error);
        if (filesystem_error) {
            return std::unexpected(system_failure(
                "temp_file_exists", filesystem_error));
        }
        if (exists) {
            if (!std::filesystem::is_regular_file(path, filesystem_error) ||
                filesystem_error) {
                return std::unexpected(system_failure(
                    "temp_file_type",
                    filesystem_error ? filesystem_error
                                     : std::make_error_code(
                                           std::errc::invalid_argument),
                    "existing SSD data path is not a regular file"));
            }
            const auto current_size =
                std::filesystem::file_size(path, filesystem_error);
            if (filesystem_error) {
                return std::unexpected(system_failure(
                    "temp_file_size", filesystem_error));
            }
            if (!reuse_existing) {
                return std::unexpected(system_failure(
                    "temp_file_exists",
                    std::make_error_code(std::errc::file_exists),
                    "refusing to overwrite an existing SSD data file; pass "
                    "--reuse_existing=true only for a benchmark-owned file"));
            }
            if (current_size != size) {
                return std::unexpected(system_failure(
                    "temp_file_size",
                    std::make_error_code(std::errc::invalid_argument),
                    "existing file size " + std::to_string(current_size) +
                        " does not exactly match " + std::to_string(size) +
                        "; refusing to truncate or extend it"));
            }
            return {};
        }

        ULOG(INFO) << "Creating temp file: " << path
                   << " size: " << format_size(size);
        const int status =
            umsh::tools::benchmark::run_interruptible_process({
                "/bin/dd",
                "if=/dev/urandom",
                "of=" + path,
                "bs=1M",
                "count=" + std::to_string(size),
                "iflag=count_bytes",
                "conv=excl,fsync",
                "status=none",
            });
        if (status != 0) {
            return std::unexpected(system_failure(
                "temp_file_create",
                std::make_error_code(std::errc::io_error),
                "dd exited with status " + std::to_string(status) +
                    "; no fallback was requested"));
        }

        const auto actual_size =
            std::filesystem::file_size(path, filesystem_error);
        if (filesystem_error) {
            return std::unexpected(system_failure(
                "temp_file_verify_size", filesystem_error));
        }
        if (actual_size != size) {
            return std::unexpected(system_failure(
                "temp_file_verify_size",
                std::make_error_code(std::errc::io_error),
                "expected " + std::to_string(size) + " bytes but found " +
                    std::to_string(actual_size)));
        }
        return {};
    }

    OperationResult<void> flush_system_cache() {
        const char* command =
            geteuid() == 0
                ? "/bin/sync && echo 3 > /proc/sys/vm/drop_caches"
                : "/bin/sync && echo 3 | /usr/bin/sudo -n /usr/bin/tee "
                  "/proc/sys/vm/drop_caches > /dev/null 2>&1";
        const int status =
            umsh::tools::benchmark::run_interruptible_process(
                {"/bin/sh", "-c", command});
        if (status != 0) {
            return std::unexpected(system_failure(
                "drop_caches",
                std::make_error_code(std::errc::operation_not_permitted),
                "cache drop exited with status " + std::to_string(status) +
                    "; no fallback was requested"));
        }
        return {};
    }

    static OperationResult<void> advise_file_access_pattern(int fd,
                                                             size_t size) {
#if defined(POSIX_FADV_SEQUENTIAL)
        const int sequential_status = posix_fadvise(
            fd, 0, static_cast<off_t>(size), POSIX_FADV_SEQUENTIAL);
        if (sequential_status != 0) {
            return std::unexpected(system_failure(
                "fadvise_sequential",
                std::error_code(sequential_status, std::generic_category())));
        }
#else
        (void)fd;
        (void)size;
#endif
#if defined(POSIX_FADV_NOREUSE)
        const int noreuse_status = posix_fadvise(
            fd, 0, static_cast<off_t>(size), POSIX_FADV_NOREUSE);
        if (noreuse_status != 0) {
            return std::unexpected(system_failure(
                "fadvise_noreuse",
                std::error_code(noreuse_status, std::generic_category())));
        }
#endif
        return {};
    }

    static OperationResult<void> close_file(int fd, std::string stage) {
        if (close(fd) == 0) return {};
        const std::error_code error(errno, std::generic_category());
        return std::unexpected(system_failure(std::move(stage), error));
    }

    static OperationResult<void> evict_file_cache(int fd, size_t size) {
#if defined(POSIX_FADV_DONTNEED)
        const long system_page_size = sysconf(_SC_PAGESIZE);
        const size_t page_size = system_page_size > 0
            ? static_cast<size_t>(system_page_size)
            : 4096;
        const size_t aligned_size =
            ((size + page_size - 1) / page_size) * page_size;
        const int status = posix_fadvise(
            fd, 0, static_cast<off_t>(aligned_size), POSIX_FADV_DONTNEED);
        if (status != 0) {
            return std::unexpected(system_failure(
                "fadvise_dontneed",
                std::error_code(status, std::generic_category()),
                "POSIX_FADV_DONTNEED failed; no fallback was requested"));
        }
        return {};
#else
        (void)fd;
        (void)size;
        return std::unexpected(system_failure(
            "fadvise_dontneed",
            std::make_error_code(std::errc::operation_not_supported),
            "POSIX_FADV_DONTNEED is unavailable; no fallback was requested"));
#endif
    }

    static OperationResult<void> evict_file_cache(const std::string& path,
                                                  size_t size) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return std::unexpected(system_failure(
                "fadvise_open",
                std::error_code(errno, std::generic_category())));
        }
        auto result = evict_file_cache(fd, size);
        auto close_result = close_file(fd, "fadvise_close");
        if (!result && !close_result) {
            append_failure(result.error(), close_result.error());
        } else if (result && !close_result) {
            return std::unexpected(close_result.error());
        }
        return result;
    }

    OperationResult<void> flush_file_cache(const SsdLoadTest& test) {
        switch (test.cache_flush_method) {
            case CacheFlushMethod::Fadvise:
                return evict_file_cache(test.temp_file_path, test.buffer_size);
            case CacheFlushMethod::DropCaches:
                return flush_system_cache();
        }
        return std::unexpected(system_failure(
            "cache_flush_method",
            std::make_error_code(std::errc::invalid_argument),
            "unknown cache flush method"));
    }

    static OperationResult<void> read_exact(int fd, void* destination,
                                            size_t size,
                                            const std::string& stage) {
        size_t bytes_read = 0;
        auto* current = static_cast<char*>(destination);
        while (bytes_read < size) {
            const ssize_t count =
                read(fd, current + bytes_read, size - bytes_read);
            if (count > 0) {
                bytes_read += static_cast<size_t>(count);
                continue;
            }
            if (count < 0 && errno == EINTR) continue;
            if (count == 0) {
                return std::unexpected(system_failure(
                    stage, std::make_error_code(std::errc::io_error),
                    "unexpected EOF after " + std::to_string(bytes_read) +
                        " of " + std::to_string(size) + " bytes"));
            }
            return std::unexpected(system_failure(
                stage, std::error_code(errno, std::generic_category())));
        }
        return {};
    }

    static OperationResult<void> verify_payload(
        const SsdLoadTest& test, const SharedMemory& usm_mem) {
        if (usm_mem.device_ptr == nullptr) {
            return std::unexpected(system_failure(
                "verify_destination",
                std::make_error_code(std::errc::bad_address),
                "shared-memory device pointer is null"));
        }

        const int fd = open(test.temp_file_path.c_str(), O_RDONLY);
        if (fd < 0) {
            return std::unexpected(system_failure(
                "verify_open",
                std::error_code(errno, std::generic_category())));
        }

        constexpr size_t kVerificationChunk = 16 * MB;
        std::vector<unsigned char> expected(
            std::min(test.buffer_size, kVerificationChunk));
        unsigned char* expected_device = nullptr;
        unsigned long long* mismatch_device = nullptr;
        cudaError_t cuda_error = cudaMalloc(
            reinterpret_cast<void**>(&expected_device), expected.size()
        );
        if (cuda_error == cudaSuccess) {
            cuda_error = cudaMalloc(
                reinterpret_cast<void**>(&mismatch_device),
                sizeof(*mismatch_device)
            );
        }
        if (cuda_error != cudaSuccess) {
            if (expected_device != nullptr) (void)cudaFree(expected_device);
            (void)close_file(fd, "verify_close_after_cuda_alloc");
            return std::unexpected(cuda_failure(
                "verify_cuda_alloc", cuda_error));
        }
        const auto* device_bytes =
            static_cast<const unsigned char*>(usm_mem.device_ptr);
        size_t verified = 0;
        bool source_has_nonzero_byte = false;
        OperationResult<void> outcome;
        while (verified < test.buffer_size) {
            const size_t count =
                std::min(expected.size(), test.buffer_size - verified);
            auto read_result = read_exact(
                fd, expected.data(), count, "verify_read");
            if (!read_result) {
                outcome = std::unexpected(std::move(read_result.error()));
                break;
            }
            source_has_nonzero_byte = source_has_nonzero_byte ||
                std::ranges::any_of(
                    expected.begin(), expected.begin() + count,
                    [](unsigned char byte) { return byte != 0; });
            cuda_error = cudaMemcpy(
                expected_device, expected.data(), count,
                cudaMemcpyHostToDevice);
            if (cuda_error == cudaSuccess) {
                cuda_error = cudaMemset(
                    mismatch_device, 0xff, sizeof(*mismatch_device)
                );
            }
            if (cuda_error == cudaSuccess) {
                cuda_error = launch_cuda_ssd_payload_compare(
                    device_bytes + verified, expected_device, count,
                    mismatch_device
                );
            }
            if (cuda_error == cudaSuccess) {
                cuda_error = cudaDeviceSynchronize();
            }
            unsigned long long first_mismatch =
                std::numeric_limits<unsigned long long>::max();
            if (cuda_error == cudaSuccess) {
                cuda_error = cudaMemcpy(
                    &first_mismatch, mismatch_device,
                    sizeof(first_mismatch), cudaMemcpyDeviceToHost
                );
            }
            if (cuda_error != cudaSuccess) {
                outcome = std::unexpected(cuda_failure(
                    "verify_cuda_kernel", cuda_error));
                break;
            }
            if (first_mismatch !=
                std::numeric_limits<unsigned long long>::max()) {
                const size_t mismatch_offset = verified +
                    static_cast<size_t>(first_mismatch);
                outcome = std::unexpected(system_failure(
                    "verify_payload",
                    std::make_error_code(std::errc::io_error),
                    "payload mismatch at byte " +
                        std::to_string(mismatch_offset)));
                break;
            }
            verified += count;
        }
        if (outcome && !source_has_nonzero_byte) {
            outcome = std::unexpected(system_failure(
                "verify_payload",
                std::make_error_code(std::errc::invalid_argument),
                "source payload is all zero; refusing a vacuous verification"));
        }

        const cudaError_t mismatch_free = cudaFree(mismatch_device);
        const cudaError_t expected_free = cudaFree(expected_device);
        if (outcome && mismatch_free != cudaSuccess) {
            outcome = std::unexpected(cuda_failure(
                "verify_cuda_free_mismatch", mismatch_free));
        } else if (!outcome && mismatch_free != cudaSuccess) {
            append_failure(outcome.error(), cuda_failure(
                "verify_cuda_free_mismatch", mismatch_free));
        }
        if (outcome && expected_free != cudaSuccess) {
            outcome = std::unexpected(cuda_failure(
                "verify_cuda_free_expected", expected_free));
        } else if (!outcome && expected_free != cudaSuccess) {
            append_failure(outcome.error(), cuda_failure(
                "verify_cuda_free_expected", expected_free));
        }

        auto close_result = close_file(fd, "verify_close");
        if (!outcome && !close_result) {
            append_failure(outcome.error(), close_result.error());
        } else if (outcome && !close_result) {
            return std::unexpected(std::move(close_result.error()));
        }
        return outcome;
    }

    std::unique_ptr<TestResult> run_case(
        const UmshBenchmark::TestCase& test_case) override {
        const auto& test = static_cast<const SsdLoadTest&>(test_case);
        auto result = std::make_unique<SsdLoadResult>();
        result->test = test;

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                   << ", Iterations=" << get_iteration_count(test)
                   << ", Type=" << get_test_type_name(test.type);

        bool failed = false;
        auto record_failure = [&](OperationFailure failure) {
            ULOG(ERROR) << failure.stage << " failed: " << failure.detail;
            if (!failed) {
                result->status = std::unexpected(failure.error);
                result->failure_stage = std::move(failure.stage);
                result->error_detail = std::move(failure.detail);
            } else {
                result->failure_stage += "+" + failure.stage;
                result->error_detail +=
                    ";" + failure.stage + ":" + failure.detail;
            }
            failed = true;
        };

        bool affinity_bound = false;
        bool memory_bound = false;
        SharedMemory usm_mem;
        double duration_ms = 0.0;
        double bandwidth_gbs = 0.0;
        binding::BindOptions bind_options{
            .page_size = binding::PageSize::Default,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = binding::Coherency::RuntimeDefault,
        };
        result->binding_info.requested = bind_options;

        do {
            if (test.buffer_size == 0 || test.iterations == 0 ||
                test.temp_file_path.empty()) {
                record_failure(system_failure(
                    "validate_test",
                    std::make_error_code(std::errc::invalid_argument),
                    "buffer size, iterations, and temporary path must be nonzero/nonempty"));
                break;
            }

            if (test.type == TestType::Direct &&
                (test.direct_io_offset_alignment == 0 ||
                 test.buffer_size % test.direct_io_offset_alignment != 0)) {
                record_failure(system_failure(
                    "direct_length_alignment",
                    std::make_error_code(std::errc::invalid_argument),
                    "Direct row length is incompatible with reported "
                    "O_DIRECT offset alignment"));
                break;
            }

            auto affinity_result = m_core_manager->bind();
            if (!affinity_result) {
                record_failure(system_failure(
                    "affinity_bind", affinity_result.error()));
                break;
            }
            affinity_bound = true;

            auto runtime_coherency = m_core->runtime_default_coherency();
            if (!runtime_coherency) {
                record_failure(system_failure(
                    "runtime_coherency", runtime_coherency.error()));
                break;
            }
            bind_options.coherency = *runtime_coherency;
            result->binding_info.requested = bind_options;
            auto memory_result = m_core->bind(
                test.buffer_size,
                bind_options);
            if (!memory_result) {
                record_failure(system_failure(
                    "memory_bind", memory_result.error()));
                break;
            }
            usm_mem = std::move(*memory_result);
            memory_bound = true;
            result->binding_info = usm_mem.binding;

            if (test.type == TestType::Direct &&
                (test.direct_io_memory_alignment == 0 ||
                 reinterpret_cast<std::uintptr_t>(usm_mem.host_ptr) %
                     test.direct_io_memory_alignment != 0)) {
                record_failure(system_failure(
                    "direct_buffer_alignment",
                    std::make_error_code(std::errc::invalid_argument),
                    "UMSH host pointer is incompatible with reported "
                    "O_DIRECT memory alignment"));
                break;
            }
            cudaError_t poison_error = cudaMemset(
                usm_mem.device_ptr, 0xa5, test.buffer_size
            );
            if (poison_error == cudaSuccess) {
                poison_error = cudaDeviceSynchronize();
            }
            if (poison_error != cudaSuccess) {
                record_failure(cuda_failure(
                    "poison_destination", poison_error));
                break;
            }

            OperationResult<double> measurement =
                std::unexpected(system_failure(
                    "select_test_type",
                    std::make_error_code(std::errc::invalid_argument)));
            switch (test.type) {
                case TestType::Direct:
                    measurement = run_direct(test, usm_mem);
                    break;
                case TestType::Copy:
                    measurement = run_copy(test, usm_mem);
                    break;
                case TestType::Mmap:
                    measurement = run_mmap(test, usm_mem);
                    break;
            }
            if (!measurement) {
                record_failure(std::move(measurement.error()));
                break;
            }
            duration_ms = *measurement;
            auto verification = verify_payload(test, usm_mem);
            if (!verification) {
                record_failure(std::move(verification.error()));
                break;
            }
            result->payload_verified = true;
            bandwidth_gbs =
                (static_cast<double>(test.buffer_size) / GB) /
                (duration_ms / 1000.0);
            if (!(duration_ms > 0.0) || !std::isfinite(duration_ms) ||
                !std::isfinite(bandwidth_gbs)) {
                record_failure(system_failure(
                    "validate_measurement",
                    std::make_error_code(std::errc::result_out_of_range),
                    "timing produced a non-finite or non-positive result"));
            }
        } while (false);

        if (memory_bound) {
            auto unbind_result = m_core->unbind(usm_mem);
            if (!unbind_result) {
                record_failure(system_failure(
                    "memory_unbind", unbind_result.error()));
            }
        }
        if (affinity_bound) {
            auto affinity_result = m_core_manager->unbind();
            if (!affinity_result) {
                record_failure(system_failure(
                    "affinity_unbind", affinity_result.error()));
            }
        }

        if (!failed) {
            result->latency_ms = duration_ms;
            result->bandwidth_gbs = bandwidth_gbs;
            result->status = {};
        }

        ULOG(INFO) << "Test completed: Latency=" << result->latency_ms
                   << " ms, Bandwidth=" << result->bandwidth_gbs << " GB/s";
        return result;
    }

    OperationResult<double> run_copy(const SsdLoadTest& test,
                                     SharedMemory& usm_mem) {
        void* host_pointer = mmap(
            nullptr, test.buffer_size, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (host_pointer == MAP_FAILED) {
            return std::unexpected(system_failure(
                "copy_host_mmap",
                std::error_code(errno, std::generic_category())));
        }

        OperationResult<double> outcome = 0.0;
        double total_ms = 0.0;
        for (size_t i = 0; i < get_iteration_count(test); ++i) {
            auto cache_result = flush_file_cache(test);
            if (!cache_result) {
                outcome = std::unexpected(std::move(cache_result.error()));
                break;
            }

            const int fd = open(test.temp_file_path.c_str(), O_RDONLY);
            if (fd < 0) {
                outcome = std::unexpected(system_failure(
                    "copy_open",
                    std::error_code(errno, std::generic_category())));
                break;
            }
            auto advise_result =
                advise_file_access_pattern(fd, test.buffer_size);
            if (!advise_result) {
                auto close_result = close_file(fd, "copy_close_after_fadvise");
                if (!close_result) {
                    append_failure(advise_result.error(), close_result.error());
                }
                outcome = std::unexpected(std::move(advise_result.error()));
                break;
            }

            const auto start = std::chrono::steady_clock::now();
            auto read_result = read_exact(
                fd, host_pointer, test.buffer_size, "copy_read");
            auto close_result = close_file(fd, "copy_close");
            if (!read_result) {
                if (!close_result) {
                    append_failure(read_result.error(), close_result.error());
                }
                outcome = std::unexpected(std::move(read_result.error()));
                break;
            }
            if (!close_result) {
                outcome = std::unexpected(std::move(close_result.error()));
                break;
            }

            const cudaError_t cuda_error = cudaMemcpy(
                usm_mem.device_ptr, host_pointer, test.buffer_size,
                cudaMemcpyDefault);
            if (cuda_error != cudaSuccess) {
                outcome = std::unexpected(cuda_failure(
                    "copy_cuda_memcpy", cuda_error));
                break;
            }

            const auto end = std::chrono::steady_clock::now();
            total_ms +=
                std::chrono::duration<double, std::milli>(end - start).count();
        }
        if (outcome) {
            outcome = total_ms /
                      static_cast<double>(get_iteration_count(test));
        }

        if (munmap(host_pointer, test.buffer_size) != 0) {
            auto cleanup_failure = system_failure(
                "copy_host_munmap",
                std::error_code(errno, std::generic_category()));
            if (outcome) {
                outcome = std::unexpected(std::move(cleanup_failure));
            } else {
                append_failure(outcome.error(), cleanup_failure);
            }
        }
        return outcome;
    }

    OperationResult<double> run_direct(const SsdLoadTest& test,
                                       SharedMemory& usm_mem) {
        double total_ms = 0.0;
        for (size_t i = 0; i < get_iteration_count(test); ++i) {
            auto cache_result = flush_file_cache(test);
            if (!cache_result) {
                return std::unexpected(std::move(cache_result.error()));
            }

            const int fd =
                open(test.temp_file_path.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) {
                return std::unexpected(system_failure(
                    "direct_open_odirect",
                    std::error_code(errno, std::generic_category()),
                    "O_DIRECT open failed; no buffered fallback was requested"));
            }
            auto advise_result =
                advise_file_access_pattern(fd, test.buffer_size);
            if (!advise_result) {
                auto close_result =
                    close_file(fd, "direct_close_after_fadvise");
                if (!close_result) {
                    append_failure(advise_result.error(), close_result.error());
                }
                return std::unexpected(std::move(advise_result.error()));
            }

            const auto start = std::chrono::steady_clock::now();
            auto read_result = read_exact(
                fd, usm_mem.host_ptr, test.buffer_size, "direct_read");
            auto close_result = close_file(fd, "direct_close");
            if (!read_result) {
                if (!close_result) {
                    append_failure(read_result.error(), close_result.error());
                }
                return std::unexpected(std::move(read_result.error()));
            }
            if (!close_result) {
                return std::unexpected(std::move(close_result.error()));
            }

            const auto end = std::chrono::steady_clock::now();
            total_ms +=
                std::chrono::duration<double, std::milli>(end - start).count();
        }
        return total_ms / static_cast<double>(get_iteration_count(test));
    }

    OperationResult<double> run_mmap(const SsdLoadTest& test,
                                     SharedMemory& usm_mem) {
        double total_ms = 0.0;
        for (size_t i = 0; i < get_iteration_count(test); ++i) {
            auto cache_result = flush_file_cache(test);
            if (!cache_result) {
                return std::unexpected(std::move(cache_result.error()));
            }

            const int fd = open(test.temp_file_path.c_str(), O_RDONLY);
            if (fd < 0) {
                return std::unexpected(system_failure(
                    "mmap_open",
                    std::error_code(errno, std::generic_category())));
            }
            auto advise_result =
                advise_file_access_pattern(fd, test.buffer_size);
            if (!advise_result) {
                auto close_result = close_file(fd, "mmap_close_after_fadvise");
                if (!close_result) {
                    append_failure(advise_result.error(), close_result.error());
                }
                return std::unexpected(std::move(advise_result.error()));
            }

            const auto start = std::chrono::steady_clock::now();
            void* mapped_pointer = mmap(
                nullptr, test.buffer_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped_pointer == MAP_FAILED) {
                auto failure = system_failure(
                    "mmap_map",
                    std::error_code(errno, std::generic_category()));
                auto close_result = close_file(fd, "mmap_close_after_map");
                if (!close_result) {
                    append_failure(failure, close_result.error());
                }
                return std::unexpected(std::move(failure));
            }

            OperationResult<void> copy_result;
            const cudaError_t cuda_error = cudaMemcpy(
                usm_mem.device_ptr, mapped_pointer, test.buffer_size,
                cudaMemcpyDefault);
            if (cuda_error != cudaSuccess) {
                copy_result = std::unexpected(cuda_failure(
                    "mmap_cuda_memcpy", cuda_error));
            }

            OperationResult<void> unmap_result;
            if (munmap(mapped_pointer, test.buffer_size) != 0) {
                unmap_result = std::unexpected(system_failure(
                    "mmap_unmap",
                    std::error_code(errno, std::generic_category())));
            }
            auto close_result = close_file(fd, "mmap_close");

            if (!copy_result) {
                if (!unmap_result) {
                    append_failure(copy_result.error(), unmap_result.error());
                }
                if (!close_result) {
                    append_failure(copy_result.error(), close_result.error());
                }
                return std::unexpected(std::move(copy_result.error()));
            }
            if (!unmap_result) {
                if (!close_result) {
                    append_failure(unmap_result.error(), close_result.error());
                }
                return std::unexpected(std::move(unmap_result.error()));
            }
            if (!close_result) {
                return std::unexpected(std::move(close_result.error()));
            }

            const auto end = std::chrono::steady_clock::now();
            total_ms +=
                std::chrono::duration<double, std::milli>(end - start).count();
        }
        return total_ms / static_cast<double>(get_iteration_count(test));
    }
};

#endif  // __UMSH_BACKEND_CUDA
