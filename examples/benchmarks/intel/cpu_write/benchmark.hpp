#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>

class IntelCpuWriteBenchmark : public IntelBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class WriteType {
        AloneUncached,
        AloneWriteBack,
        FlushFine,
        FlushCoarse,
    };

    static std::string get_write_type_name(WriteType write_type) {
        switch (write_type) {
            case WriteType::AloneUncached: return "AloneUncached";
            case WriteType::AloneWriteBack: return "AloneWriteBack";
            case WriteType::FlushFine: return "FlushFine";
            case WriteType::FlushCoarse: return "FlushCoarse";
            default: return "Unknown";
        }
    }

    static std::string get_write_policy_name(WriteType write_type) {
        switch (write_type) {
            case WriteType::AloneWriteBack:
            case WriteType::AloneUncached: return "Alone";
            case WriteType::FlushFine:
            case WriteType::FlushCoarse: return "ThenFlush";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(WriteType write_type) {
        switch (write_type) {
            case WriteType::AloneWriteBack:
            case WriteType::AloneUncached: return "intel.cpu.write.alone";
            case WriteType::FlushFine:
                return "intel.cpu.clflushopt.flush.fine";
            case WriteType::FlushCoarse:
                return "intel.cpu.wbinvd.flush.coarse";
            default: return "intel.cpu.write.unknown";
        }
    }

    struct WriteTest : public IntelBenchmark::TestCase {
        size_t warmup;
        size_t iterations;
        size_t buffer_size;
        WriteType write_type;
        binding::PageSize page_size;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            const auto effective_page_size =
                write_type == WriteType::AloneUncached
                    ? binding::PageSize::Default
                    : page_size;
            return {{
                .page_size = effective_page_size,
                .bytes_per_mapping = buffer_size,
                .concurrent_mappings = 1,
            }};
        }
    };

    struct WriteResult : public IntelBenchmark::TestResult {
        WriteTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        CsvDict to_csv_dict() const override {
            return {
                {"warmup", std::to_string(test.warmup)},
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"write_type", get_write_type_name(test.write_type)},
                {"write_policy", get_write_policy_name(test.write_type)},
                {"implementation_id", get_implementation_id(test.write_type)},
                {"result_scope", "CANONICAL"},
                {"cpu_cache", test.write_type == WriteType::AloneUncached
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

    IntelCpuWriteBenchmark(core::Core<IntelCore>* core, Config config)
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

    Result<double> write(SharedMemory* buffer, const WriteTest& test) {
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
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::WO);
                for (size_t i = 0; i < count; ++i) {
                    ptr[i] = static_cast<long>(i);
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

    Result<double> write_flush_fine(SharedMemory* buffer, const WriteTest& test) {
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
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::WO);
                for (size_t i = 0; i < count; ++i) {
                    ptr[i] = static_cast<long>(i);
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

    Result<double> write_flush_coarse(SharedMemory* buffer, const WriteTest& test) {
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
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::WO);
                for (size_t i = 0; i < count; ++i) {
                    ptr[i] = static_cast<long>(i);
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
        const auto& test_case = static_cast<const WriteTest&>(base_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test_case.buffer_size)
                  << ", Write Type=" << get_write_type_name(test_case.write_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test_case.page_size);

        auto result = std::make_unique<WriteResult>();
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

        switch (test_case.write_type) {
            case WriteType::AloneUncached:
                cache_policy = binding::CpuCachePolicy::Uncached;
                break;
            case WriteType::AloneWriteBack:
                cache_policy = binding::CpuCachePolicy::WriteBack;
                break;
            case WriteType::FlushFine:
            case WriteType::FlushCoarse:
                cache_policy = binding::CpuCachePolicy::WriteBack;
                break;
            default:
                ULOG(ERROR) << "Unknown write type.";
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

        Result<double> benchmark_result =
            std::unexpected(std::make_error_code(std::errc::not_supported));
        switch (test_case.write_type) {
            case WriteType::AloneUncached:
            case WriteType::AloneWriteBack:
                benchmark_result = write(&mem, test_case);
                break;
            case WriteType::FlushFine:
                benchmark_result = write_flush_fine(&mem, test_case);
                break;
            case WriteType::FlushCoarse:
                benchmark_result = write_flush_coarse(&mem, test_case);
                break;
        }

        // Unbind memory
        auto unbind_result = m_core->unbind(mem);
        if (!unbind_result) {
            ULOG(ERROR) << "Memory unbind failed: " << unbind_result.error().message();
        }

        if (!benchmark_result) {
            ULOG(ERROR) << "Write benchmark failed: "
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
                  << ", Write Type=" << get_write_type_name(test_case.write_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test_case.page_size)
                  << ", Latency=" << latency_ms << " ms"
                  << ", Bandwidth=" << result->bandwidth_gbs << " GB/s";

        return result;
    }

};

#endif
