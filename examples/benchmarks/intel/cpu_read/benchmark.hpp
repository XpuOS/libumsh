#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>

class IntelCpuReadBenchmark : public IntelBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class ReadType {
        AloneUncached,
        AloneWriteBack,
        FlushFine,
        FlushCoarse,
    };

    static std::string get_read_type_name(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneUncached: return "AloneUncached";
            case ReadType::AloneWriteBack: return "AloneWriteBack";
            case ReadType::FlushFine: return "FlushFine";
            case ReadType::FlushCoarse: return "FlushCoarse";
            default: return "Unknown";
        }
    }

    static std::string get_read_policy_name(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneWriteBack:
            case ReadType::AloneUncached: return "Alone";
            case ReadType::FlushFine:
            case ReadType::FlushCoarse: return "AfterInvalidate";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneWriteBack:
            case ReadType::AloneUncached: return "intel.cpu.read.alone";
            case ReadType::FlushFine:
                return "intel.cpu.clflushopt.invalidate.fine";
            case ReadType::FlushCoarse:
                return "intel.cpu.wbinvd.invalidate.coarse";
            default: return "intel.cpu.read.unknown";
        }
    }

    struct ReadTest : public IntelBenchmark::TestCase {
        size_t warmup;
        size_t iterations;
        size_t buffer_size;
        ReadType read_type;
        binding::PageSize page_size;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            const auto effective_page_size =
                read_type == ReadType::AloneUncached
                    ? binding::PageSize::Default
                    : page_size;
            return {{
                .page_size = effective_page_size,
                .bytes_per_mapping = buffer_size,
                .concurrent_mappings = 1,
            }};
        }
    };

    struct ReadResult : public IntelBenchmark::TestResult {
        ReadTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        CsvDict to_csv_dict() const override {
            return {
                {"warmup", std::to_string(test.warmup)},
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"read_type", get_read_type_name(test.read_type)},
                {"read_policy", get_read_policy_name(test.read_type)},
                {"implementation_id", get_implementation_id(test.read_type)},
                {"result_scope", "CANONICAL"},
                {"cpu_cache", test.read_type == ReadType::AloneUncached
                                  ? "Uncached"
                                  : "WriteBack"},
                {"page_size", umsh::binding::get_page_size_name(test.page_size)},
                {"status", status ? "Success" : "Failure"},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)}
            };
        }
    };

    struct Config : public IntelBenchmark::Config {
        int core_id = 1;
    };

    IntelCpuReadBenchmark(core::Core<IntelCore>* core, Config config)
        : IntelBenchmark(core, std::move(static_cast<IntelBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

private:
    inline Result<void> flush_clear_buffer(SharedMemory* buffer, int pattern) {
        std::memset(buffer->host_ptr, pattern, buffer->size);
        // Initialization is outside the timed interval. Use the portable fine
        // path so the primary matrix does not depend on the optional WBINVD
        // helper; FlushCoarse remains an explicit auxiliary implementation.
        m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size,
                                     access::FlushScope::FlushFine);
        return {};
    }

    inline void prepare_clean_read_cache(SharedMemory* buffer, int pattern) {
        std::memset(buffer->host_ptr, pattern, buffer->size);
        m_core->impl_flush_for_write(
            buffer->host_ptr, buffer->aligned_size,
            access::FlushScope::FlushFine
        );

        // Reload only after the dirty data has been written back. The timed
        // invalidate therefore starts from clean cache state where capacity
        // permits, never from dirty lines created by the precondition itself.
        auto* ptr = static_cast<long*>(buffer->host_ptr);
        const size_t count = buffer->size / sizeof(long);
        volatile long observed = 0;
        for (size_t i = 0; i < count; ++i) {
            observed = ptr[i];
        }
        (void)observed;
    }

    Result<double> read_(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        long* ptr = static_cast<long*>(buffer->host_ptr);
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            memset(buffer->host_ptr, loop, buffer->size);
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushFine);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            for (size_t i = 0; i < count; ++i) {
                dummy = ptr[i];
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    Result<double> read(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        auto ptr = MemoryAccessor<long>{
            *buffer, 
            *m_core, 
            umsh::access::AccessMethod::Alone
        };
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            memset(buffer->host_ptr, loop, buffer->size);
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushFine);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::RO);
                for (size_t i = 0; i < count; ++i) {
                    dummy = ptr[i];
                }
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    Result<double> read_inval_fine_(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        long* ptr = static_cast<long*>(buffer->host_ptr);
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            prepare_clean_read_cache(buffer, loop);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushFine);
            for (size_t i = 0; i < count; ++i) {
                dummy = ptr[i];
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    Result<double> read_inval_fine(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        auto ptr = MemoryAccessor<long>{
            *buffer, 
            *m_core, 
            umsh::access::AccessMethod::Flush,
            umsh::access::FlushScope::FlushFine
        };
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            prepare_clean_read_cache(buffer, loop);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::RO);
                for (size_t i = 0; i < count; ++i) {
                    dummy = ptr[i];
                }
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    Result<double> read_inval_coarse_(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        long* ptr = static_cast<long*>(buffer->host_ptr);
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            prepare_clean_read_cache(buffer, loop);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushCoarse);
            for (size_t i = 0; i < count; ++i) {
                dummy = ptr[i];
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (const auto error = m_core->take_wbinvd_error(); error) {
                return std::unexpected(error);
            }
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    Result<double> read_inval_coarse(SharedMemory* buffer, const ReadTest& test) {
        if (auto clear_result = flush_clear_buffer(buffer, 0); !clear_result) {
            return std::unexpected(clear_result.error());
        }

        auto ptr = MemoryAccessor<long>{
            *buffer, 
            *m_core, 
            umsh::access::AccessMethod::Flush,
            umsh::access::FlushScope::FlushCoarse
        };
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < test.iterations + test.warmup; ++loop) {
            prepare_clean_read_cache(buffer, loop);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::RO);
                for (size_t i = 0; i < count; ++i) {
                    dummy = ptr[i];
                }
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (const auto error = m_core->take_wbinvd_error(); error) {
                return std::unexpected(error);
            }
            if (loop >= test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    std::unique_ptr<TestResult> run_case(const TestCase& base_case) override {
        const auto& test_case = static_cast<const ReadTest&>(base_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test_case.buffer_size)
                  << ", Read Type=" << get_read_type_name(test_case.read_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test_case.page_size);

        auto result = std::make_unique<ReadResult>();
        result->test = test_case;
        result->status = std::unexpected(std::make_error_code(std::errc::not_supported));

        auto affinity_result = m_core_manager->bind();
        if (!affinity_result) {
            ULOG(ERROR) << "CPU affinity setup failed: "
                        << affinity_result.error().message();
            result->status = std::unexpected(affinity_result.error());
            return result;
        }
        
        // Create buffer
        binding::CpuCachePolicy cache_policy;

        switch (test_case.read_type) {
            case ReadType::AloneUncached:
                cache_policy = binding::CpuCachePolicy::Uncached;
                break;
            case ReadType::AloneWriteBack:
                cache_policy = binding::CpuCachePolicy::WriteBack;
                break;
            case ReadType::FlushFine:
            case ReadType::FlushCoarse:
                cache_policy = binding::CpuCachePolicy::WriteBack;
                break;
            default:
                ULOG(ERROR) << "Unknown read type.";
                return result;
        }
        auto bind_result = m_core->bind(
            test_case.buffer_size,
            binding::BindOptions{
                .page_size = test_case.page_size,
                .cpu_cache = cache_policy,
                .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                .coherency = binding::Coherency::OneWayCC,
            }
        );
        if (!bind_result) {
            ULOG(ERROR) << "Memory bind failed: " << bind_result.error().message();
            return result;
        }
        SharedMemory mem = *bind_result;

        // Read benchmark
        Result<double> benchmark_result =
            std::unexpected(std::make_error_code(std::errc::not_supported));
        switch (test_case.read_type) {
            case ReadType::AloneUncached:
                benchmark_result = read(&mem, test_case);
                break;
            case ReadType::AloneWriteBack:
                benchmark_result = read(&mem, test_case);
                break;
            case ReadType::FlushFine:
                benchmark_result = read_inval_fine(&mem, test_case);
                break;
            case ReadType::FlushCoarse:
                benchmark_result = read_inval_coarse(&mem, test_case);
                break;
            default:
                ULOG(ERROR) << "Unknown read type.";
        }

        // Unbind memory
        auto unbind_result = m_core->unbind(mem);
        if (!unbind_result) {
            ULOG(ERROR) << "Memory unbind failed: " << unbind_result.error().message();
        }

        if (!benchmark_result) {
            ULOG(ERROR) << "Read benchmark failed: "
                        << benchmark_result.error().message();
            result->status = std::unexpected(benchmark_result.error());
            return result;
        }
        if (!unbind_result) {
            result->status = std::unexpected(unbind_result.error());
            return result;
        }

        const double latency_ms = *benchmark_result;
        result->latency_ms = latency_ms;
        result->bandwidth_gbs = (static_cast<double>(test_case.buffer_size) / (1024.0 * 1024.0 * 1024.0)) / (latency_ms / 1000.0);
        result->status = {};

        ULOG(INFO) << "Test completed: Buffer Size=" << format_size(test_case.buffer_size)
                  << ", Read Type=" << get_read_type_name(test_case.read_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test_case.page_size)
                  << ", Latency=" << latency_ms << " ms"
                  << ", Bandwidth=" << result->bandwidth_gbs << " GB/s";

        return result;
    }

};

#endif // __UMSH_BACKEND_INTEL
