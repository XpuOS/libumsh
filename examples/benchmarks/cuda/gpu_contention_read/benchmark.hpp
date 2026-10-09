#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/types.hpp>
#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/gpu.cuh>
#include <common/benchmark/cuda.hpp>
#include <common/utils/string.hpp>

class CudaGpuContentionReadBenchmark : public CudaBenchmark {
public:
    enum class ContentionType {
        Thread,
        Block,
        Grid,
        Kernel,
    };

    static std::string get_contention_type_name(ContentionType type) {
        switch (type) {
            case ContentionType::Thread: return "Thread";
            case ContentionType::Block: return "Block";
            case ContentionType::Grid: return "Grid";
            case ContentionType::Kernel: return "Kernel";
            default: return "Unknown";
        }
    }

    struct GpuContentionReadTest : public CudaBenchmark::TestCase {
        size_t global_work_size;
        size_t local_work_size;
        size_t warmup;
        size_t iterations;
        ContentionType type = ContentionType::Thread;
    };

    struct GpuContentionReadResult : public CudaBenchmark::TestResult {
        GpuContentionReadTest test;
        double avg_time_ms = 0.0;
        double throughput_group_ops = 0.0;
        double throughput_read_ops = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
        CsvDict to_csv_dict() const override {
            return {
                {"platform", "CUDA"},
                {"global_work_size", std::to_string(test.global_work_size)},
                {"local_work_size", std::to_string(test.local_work_size)},
                {"type", get_contention_type_name(test.type)},
                {"iterations", std::to_string(test.iterations)},
                {"status", status ? "Success" : "Failure"},
                {"failure_stage", failure_stage},
                {"error_detail", error_detail},
                {"avg_latency_us", std::to_string(avg_time_ms * 1000.0)},
                {"avg_time_ms", std::to_string(avg_time_ms)},
                {"throughput_group_ops", std::to_string(throughput_group_ops)},
                {"throughput_read_ops", std::to_string(throughput_read_ops)}
            };
        }
    };

    struct Config : public CudaBenchmark::Config {
        int core_id = 1;
    };

    CudaGpuContentionReadBenchmark(umsh::core::Core<umsh::backends::cuda::CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))) {
    }

protected:
    std::unique_ptr<CudaBenchmark::TestResult> run_case(const CudaBenchmark::TestCase& base_case) override;
};

#endif // __UMSH_BACKEND_CUDA
