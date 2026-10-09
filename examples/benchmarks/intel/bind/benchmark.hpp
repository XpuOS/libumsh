#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>

class IntelBindBenchmark : public IntelBenchmark {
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

    struct BindTest : public IntelBenchmark::TestCase {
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

    struct BindResult : public IntelBenchmark::TestResult {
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

    struct Config : public IntelBenchmark::Config {
        int core_id = 1;
    };

    IntelBindBenchmark(core::Core<IntelCore>* core, Config config)
        : IntelBenchmark(core, std::move(static_cast<IntelBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

protected:
    std::unique_ptr<TestResult> run_case(const TestCase& test_case) override {
        const auto& test = static_cast<const BindTest&>(test_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                  << ", Chunk Count=" << test.chunk_count
                  << ", Bind Type=" << get_bind_type_name(test.bind_type)
                  << ", Page Size=" << umsh::binding::get_page_size_name(test.page_size);

        auto result = std::make_unique<BindResult>();
        result->test = test;
        result->avg_time_ms = 0.0;
        result->status = std::unexpected(
            std::make_error_code(std::errc::operation_canceled)
        );

        auto affinity_result = m_core_manager->bind();
        if (!affinity_result) {
            result->status = std::unexpected(affinity_result.error());
            return result;
        }

        std::vector<SharedMemory> memories(test.chunk_count);
        const binding::BindOptions bind_options{
            .page_size = test.page_size,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = binding::Coherency::OneWayCC,
        };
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

        auto teardown = [&](size_t count) -> Result<void> {
            std::error_code first_error;
            for (size_t i = 0; i < count; ++i) {
                Result<void> cleanup_result;
                switch (test.bind_type) {
                    case BindType::CPU:
                        cleanup_result = m_core->cpu_deallocate_external(memories[i]);
                        break;
                    case BindType::GPU:
                        cleanup_result = m_core->gpu_unregister_external(memories[i]);
                        break;
                    case BindType::All:
                        cleanup_result = m_core->unbind(memories[i]);
                        break;
                }
                if (!cleanup_result && !first_error) {
                    first_error = cleanup_result.error();
                }
            }
            if (first_error) {
                return std::unexpected(first_error);
            }
            return {};
        };

        auto run_once = [&]() -> Result<double> {
            auto start = std::chrono::high_resolution_clock::now();
            for (size_t i = 0; i < test.chunk_count; ++i) {
                Result<void> operation_result;
                switch (test.bind_type) {
                    case BindType::CPU:
                        operation_result = m_core->cpu_allocate_external(memories[i]);
                        break;
                    case BindType::GPU:
                        operation_result = m_core->gpu_register_external(memories[i]);
                        break;
                    case BindType::All: {
                        auto bind_result = m_core->bind(
                            test.buffer_size,
                            bind_options
                        );
                        if (!bind_result) {
                            operation_result = std::unexpected(bind_result.error());
                        } else {
                            memories[i] = std::move(*bind_result);
                        }
                        break;
                    }
                }
                if (!operation_result) {
                    auto cleanup_result = teardown(i);
                    if (!cleanup_result) {
                        ULOG(ERROR) << "Cleanup after bind failure also failed: "
                                    << cleanup_result.error().message();
                    }
                    return std::unexpected(operation_result.error());
                }
            }
            auto end = std::chrono::high_resolution_clock::now();

            auto cleanup_result = teardown(test.chunk_count);
            if (!cleanup_result) {
                return std::unexpected(cleanup_result.error());
            }

            return std::chrono::duration<double, std::milli>(end - start).count();
        };

        // For GPU-only test, we need pre-allocated CPU memory
        if (test.bind_type == BindType::GPU) {
            for (size_t i = 0; i < test.chunk_count; ++i) {
                auto allocation_result = m_core->cpu_allocate_external(memories[i]);
                if (!allocation_result) {
                    for (size_t j = 0; j < i; ++j) {
                        auto cleanup_result =
                            m_core->cpu_deallocate_external(memories[j]);
                        if (!cleanup_result) {
                            ULOG(ERROR)
                                << "Cleanup after host allocation failure also failed: "
                                << cleanup_result.error().message();
                        }
                    }
                    result->status = std::unexpected(allocation_result.error());
                    return result;
                }
            }
        }

        auto cleanup_gpu_host_memory = [&]() -> Result<void> {
            if (test.bind_type != BindType::GPU) {
                return {};
            }
            std::error_code first_error;
            for (auto& memory : memories) {
                if (memory.device_ptr) {
                    ULOG(ERROR) << "Keeping host mapping because GPU unregistration "
                                << "did not complete";
                    if (!first_error) {
                        first_error = std::make_error_code(
                            std::errc::device_or_resource_busy
                        );
                    }
                    continue;
                }
                auto cleanup_result = m_core->cpu_deallocate_external(memory);
                if (!cleanup_result && !first_error) {
                    first_error = cleanup_result.error();
                }
            }
            if (first_error) {
                return std::unexpected(first_error);
            }
            return {};
        };

        // Warmup
        for (size_t i = 0; i < test.warmup; ++i) {
            auto run_result = run_once();
            if (!run_result) {
                auto cleanup_result = cleanup_gpu_host_memory();
                if (!cleanup_result) {
                    ULOG(ERROR) << "Cleanup after warmup failure also failed: "
                                << cleanup_result.error().message();
                }
                result->status = std::unexpected(run_result.error());
                return result;
            }
        }

        // Measure
        double total_time_ms = 0;
        for (size_t i = 0; i < test.iterations; ++i) {
            auto run_result = run_once();
            if (!run_result) {
                auto cleanup_result = cleanup_gpu_host_memory();
                if (!cleanup_result) {
                    ULOG(ERROR) << "Cleanup after measurement failure also failed: "
                                << cleanup_result.error().message();
                }
                result->status = std::unexpected(run_result.error());
                return result;
            }
            total_time_ms += *run_result;
        }

        // Cleanup for GPU-only test
        auto cleanup_result = cleanup_gpu_host_memory();
        if (!cleanup_result) {
            result->status = std::unexpected(cleanup_result.error());
            return result;
        }

        result->avg_time_ms = total_time_ms / test.iterations / test.chunk_count;
        result->status = {};

        ULOG(INFO) << "Test completed: Avg Time per Bind=" << result->avg_time_ms << " ms";

        // m_core_manager->teardown();
        return result;
    }
};

#endif  // __UMSH_BACKEND_INTEL
