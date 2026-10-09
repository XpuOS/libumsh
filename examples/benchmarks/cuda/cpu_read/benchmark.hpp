#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/cpu.cuh>
#include <umsh/core/accessor.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/memory.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/cuda.hpp>

#include <cmath>

class CudaCpuReadBenchmark : public CudaBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class ReadType {
        AloneUncached,
        AloneWriteBack,
        FlushFine,
    };

    static std::string get_read_type_name(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneUncached: return "AloneUncached";
            case ReadType::AloneWriteBack: return "AloneWriteBack";
            case ReadType::FlushFine: return "FlushFine";
            default: return "Unknown";
        }
    }

    static std::string get_read_policy_name(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneWriteBack:
            case ReadType::AloneUncached: return "Alone";
            case ReadType::FlushFine: return "AfterInvalidate";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(ReadType read_type) {
        switch (read_type) {
            case ReadType::AloneWriteBack:
            case ReadType::AloneUncached: return "cuda.cpu.read.alone";
#if defined(__aarch64__)
            case ReadType::FlushFine: return "cuda.cpu.dc.civac.invalidate.fine";
#else
            case ReadType::FlushFine: return "cuda.cpu.clflush.invalidate.fine";
#endif
            default: return "cuda.cpu.read.unknown";
        }
    }

    struct ReadTest : public CudaBenchmark::TestCase {
        size_t warmup;
        size_t iterations;
        size_t buffer_size;
        ReadType read_type;
        binding::PageSize page_size;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            return {{
                .page_size = page_size,
                .bytes_per_mapping = buffer_size,
                .concurrent_mappings = 1,
            }};
        }
    };

    struct ReadResult : public CudaBenchmark::TestResult {
        ReadTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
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
                {"failure_stage", failure_stage},
                {"error_detail", error_detail},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)}
            };
        }
    };

    struct Config : public CudaBenchmark::Config {
        int core_id = 1;
    };

    CudaCpuReadBenchmark(core::Core<CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

private:
    inline void flush_clear_buffer(SharedMemory* buffer, int pattern) {
        umsh::tools::memory::fill(
            buffer->host_ptr,
            buffer->size,
            static_cast<unsigned char>(pattern),
            buffer->binding.effective.cpu_cache
        );
        m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size,
                                     access::FlushScope::FlushFine);
    }

    double read_(SharedMemory* buffer, const ReadTest& test) {
        flush_clear_buffer(buffer, 0);

        long* ptr = static_cast<long*>(buffer->host_ptr);
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < (int)(test.iterations + test.warmup); ++loop) {
            umsh::tools::memory::fill(
                buffer->host_ptr,
                buffer->size,
                static_cast<unsigned char>(loop),
                buffer->binding.effective.cpu_cache
            );
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushFine);
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            for (size_t i = 0; i < count; ++i) {
                dummy = ptr[i];
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= (int)test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    double read_accessor(SharedMemory* buffer, const ReadTest& test) {
        flush_clear_buffer(buffer, 0);

        auto ptr = MemoryAccessor<long, CudaCore>{
            *buffer, 
            *m_core, 
            umsh::access::AccessMethod::Flush,
            access::FlushScope::FlushFine
        };
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        
        for (int loop = 0; loop < (int)(test.iterations + test.warmup); ++loop) {
            umsh::tools::memory::fill(
                buffer->host_ptr,
                buffer->size,
                static_cast<unsigned char>(loop),
                buffer->binding.effective.cpu_cache
            );
            m_core->impl_flush_for_write(buffer->host_ptr,
                                         buffer->aligned_size,
                                         access::FlushScope::FlushFine);
            
            volatile long dummy;
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::RO);
                for (size_t i = 0; i < count; ++i) {
                    dummy = ptr[i];
                }
            }
            auto end = std::chrono::high_resolution_clock::now();
            if (loop >= (int)test.warmup) {
                std::chrono::duration<double, std::milli> duration = end - start;
                durations += duration.count();
            }
        }

        return durations / test.iterations;
    }

    std::unique_ptr<TestResult> run_case(const UmshBenchmark::TestCase& test_case) override {
        const auto& test = static_cast<const ReadTest&>(test_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size) 
                  << ", Read Type=" << get_read_type_name(test.read_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test.page_size);

        auto result = std::make_unique<ReadResult>();
        result->test = test;
        bool failed = false;
        auto record_error = [&](std::string stage, std::error_code error) {
            ULOG(ERROR) << stage << " failed: " << error.message();
            if (!failed) {
                result->status = std::unexpected(error);
                result->failure_stage = std::move(stage);
                result->error_detail = error.message();
            } else {
                result->failure_stage += "+" + stage;
                result->error_detail += ";" + stage + ":" + error.message();
            }
            failed = true;
        };

        bool affinity_bound = false;
        bool memory_allocated = false;

        SharedMemory mem;
        double avg_latency = 0;
        double bandwidth_gbs = 0;
        do {
            if (test.buffer_size == 0 || test.iterations == 0) {
                record_error(
                    "validate_test",
                    std::make_error_code(std::errc::invalid_argument));
                break;
            }

            auto affinity_result = m_core_manager->bind();
            if (!affinity_result) {
                record_error("affinity_bind", affinity_result.error());
                break;
            }
            affinity_bound = true;

            mem.size = test.buffer_size;
            mem.aligned_size = m_core->get_aligned_size_external(
                test.buffer_size, test.page_size);
            const binding::BindOptions options{
                .page_size = test.page_size,
                .cpu_cache = test.read_type == ReadType::AloneUncached
                                 ? binding::CpuCachePolicy::Uncached
                                 : binding::CpuCachePolicy::WriteBack,
                .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                .coherency = binding::Coherency::OneWayCC,
            };
            mem.binding = {
                .requested = options,
                .effective = options,
                .backing = binding::BackingKind::HostOnly,
                .verification = binding::BindingVerification::BackendContract,
                .same_backing = false,
            };

            auto allocation_result = m_core->cpu_allocate_external(mem);
            if (!allocation_result) {
                record_error("cpu_allocate", allocation_result.error());
                break;
            }
            memory_allocated = true;

            if (test.read_type == ReadType::AloneUncached ||
                test.read_type == ReadType::AloneWriteBack) {
                avg_latency = read_(&mem, test);
            } else {
                avg_latency = read_accessor(&mem, test);
            }
            bandwidth_gbs =
                (static_cast<double>(test.buffer_size) /
                 (1024.0 * 1024.0 * 1024.0)) /
                (avg_latency / 1000.0);
            if (!(avg_latency > 0.0) || !std::isfinite(avg_latency) ||
                !std::isfinite(bandwidth_gbs)) {
                record_error(
                    "validate_measurement",
                    std::make_error_code(std::errc::result_out_of_range));
            }
        } while (false);

        if (memory_allocated) {
            auto deallocate_result = m_core->cpu_deallocate_external(mem);
            if (!deallocate_result) {
                record_error("cpu_deallocate", deallocate_result.error());
            }
        }
        if (affinity_bound) {
            auto affinity_result = m_core_manager->unbind();
            if (!affinity_result) {
                record_error("affinity_unbind", affinity_result.error());
            }
        }

        if (!failed) {
            result->latency_ms = avg_latency;
            result->bandwidth_gbs = bandwidth_gbs;
            result->status = {};
        }

        ULOG(INFO) << "Result: " << result->latency_ms << " ms, " << result->bandwidth_gbs << " GB/s";

        return result;
    }
};

#endif // __UMSH_BACKEND_CUDA
