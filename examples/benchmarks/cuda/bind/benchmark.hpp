#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/cpu.cuh>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/cuda.hpp>

class CudaBindBenchmark : public CudaBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class BindType {
        CPU,
        GPU,
        All,
    };

    static std::string get_bind_type_name(BindType type) {
        switch (type) {
            case BindType::CPU: return "CPU";
            case BindType::GPU: return "GPU";
            case BindType::All: return "All";
            default: return "Unknown";
        }
    }

    struct BindTest : public CudaBenchmark::TestCase {
        size_t warmup;
        size_t iterations;
        size_t buffer_size;
        size_t chunk_count;
        BindType bind_type;
        binding::PageSize page_size;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            return {{
                .page_size = page_size,
                .bytes_per_mapping = buffer_size,
                .concurrent_mappings = chunk_count,
            }};
        }
    };

    struct BindResult : public CudaBenchmark::TestResult {
        BindTest test;
        double avg_time_ms;
        CsvDict to_csv_dict() const override {
            return {
                {"warmup", std::to_string(test.warmup)},
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"chunk_count", std::to_string(test.chunk_count)},
                {"bind_type", get_bind_type_name(test.bind_type)},
                {"page_size", umsh::binding::get_page_size_name(test.page_size)},
                {"status", status ? "Success" : "Failure"},
                {"avg_time_ms", std::to_string(avg_time_ms)}
            };
        }
    };

    struct Config : public CudaBenchmark::Config {
        int core_id = 1;
    };

    CudaBindBenchmark(core::Core<CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

protected:
    std::unique_ptr<TestResult> run_case(const UmshBenchmark::TestCase& test_case) override {
        const auto& test = static_cast<const BindTest&>(test_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                  << ", Chunk Count=" << test.chunk_count
                  << ", Bind Type=" << get_bind_type_name(test.bind_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test.page_size);

        auto result = std::make_unique<BindResult>();
        result->test = test;
        result->avg_time_ms = 0.0;
        result->status = std::unexpected(
            std::make_error_code(std::errc::operation_canceled));
        
        auto affinity_result = m_core_manager->bind();
        if (!affinity_result) {
            result->status = std::unexpected(affinity_result.error());
            return result;
        }

        auto runtime_coherency = m_core->runtime_default_coherency();
        if (!runtime_coherency) {
            result->status = std::unexpected(runtime_coherency.error());
            return result;
        }
        const binding::BindOptions bind_options{
            .page_size = test.page_size,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = *runtime_coherency,
        };

        std::vector<SharedMemory> memories(test.chunk_count);
        for (auto& mem : memories) {
            mem.size = test.buffer_size;
            mem.aligned_size = m_core->get_aligned_size_external(test.buffer_size, test.page_size);
            mem.binding = {
                .requested = bind_options,
                .effective = bind_options,
                .backing = binding::BackingKind::HostOnly,
                .verification = binding::BindingVerification::BackendContract,
                .same_backing = false,
            };
        }

        auto cleanup = [&](size_t operation_count,
                           size_t cpu_allocation_count) -> Result<void> {
            std::error_code first_error;
            if (test.bind_type == BindType::All) {
                for (size_t i = 0; i < operation_count; ++i) {
                    auto cleanup_result = m_core->unbind_external(memories[i]);
                    if (!cleanup_result && !first_error) {
                        first_error = cleanup_result.error();
                    }
                }
            } else if (test.bind_type == BindType::GPU) {
                for (size_t i = 0; i < operation_count; ++i) {
                    auto cleanup_result =
                        m_core->gpu_unregister_external(memories[i]);
                    if (!cleanup_result && !first_error) {
                        first_error = cleanup_result.error();
                    }
                }
                for (size_t i = 0; i < cpu_allocation_count; ++i) {
                    auto cleanup_result =
                        m_core->cpu_deallocate_external(memories[i]);
                    if (!cleanup_result && !first_error) {
                        first_error = cleanup_result.error();
                    }
                }
            } else {
                for (size_t i = 0; i < operation_count; ++i) {
                    auto cleanup_result =
                        m_core->cpu_deallocate_external(memories[i]);
                    if (!cleanup_result && !first_error) {
                        first_error = cleanup_result.error();
                    }
                }
            }
            if (first_error) return std::unexpected(first_error);
            return {};
        };

        auto run_once = [&]() -> Result<double> {
            size_t cpu_allocation_count = 0;
            if (test.bind_type == BindType::GPU) {
                for (size_t i = 0; i < test.chunk_count; ++i) {
                    auto allocation = m_core->cpu_allocate_external(memories[i]);
                    if (!allocation) {
                        (void)cleanup(0, cpu_allocation_count);
                        return std::unexpected(allocation.error());
                    }
                    ++cpu_allocation_count;
                }
            }

            auto start = std::chrono::high_resolution_clock::now();
            size_t operation_count = 0;
            for (size_t i = 0; i < test.chunk_count; ++i) {
                Result<void> operation;
                switch (test.bind_type) {
                    case BindType::CPU:
                        operation = m_core->cpu_allocate_external(memories[i]);
                        break;
                    case BindType::GPU:
                        operation = m_core->gpu_register_external(memories[i]);
                        break;
                    case BindType::All: {
                        auto bound = m_core->bind_external(
                            test.buffer_size, bind_options);
                        if (!bound) {
                            operation = std::unexpected(bound.error());
                        } else {
                            memories[i] = std::move(*bound);
                            operation = {};
                        }
                        break;
                    }
                }
                if (!operation) {
                    (void)cleanup(operation_count, cpu_allocation_count);
                    return std::unexpected(operation.error());
                }
                ++operation_count;
            }
            auto end = std::chrono::high_resolution_clock::now();

            auto cleanup_result = cleanup(operation_count, cpu_allocation_count);
            if (!cleanup_result) {
                return std::unexpected(cleanup_result.error());
            }
            std::chrono::duration<double, std::milli> duration = end - start;
            return duration.count();
        };

        // Warmup
        for (size_t i = 0; i < test.warmup; ++i) {
            auto duration = run_once();
            if (!duration) {
                result->status = std::unexpected(duration.error());
                return result;
            }
        }

        // Real test
        double total_time = 0;
        for (size_t i = 0; i < test.iterations; ++i) {
            auto duration = run_once();
            if (!duration) {
                result->status = std::unexpected(duration.error());
                return result;
            }
            total_time += *duration;
        }

        result->avg_time_ms = total_time / (test.iterations * test.chunk_count);
        result->status = {};

        ULOG(INFO) << "Result: " << result->avg_time_ms << " ms per bind";

        return result;
    }
};

#endif // __UMSH_BACKEND_CUDA
