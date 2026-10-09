#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/types.hpp>
#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/gpu.cuh>
#include <common/benchmark/cuda.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>

class CudaGpuWriteBenchmark : public CudaBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class WriteType {
        StGlobal,
        StCg,
        StWt,
        StGlobalSystemFence,
        StGlobalDeviceFence,
    };

    static std::string get_write_type_name(WriteType type) {
        switch (type) {
            case WriteType::StGlobal: return "StGlobal";
            case WriteType::StCg: return "StCg";
            case WriteType::StWt: return "StWt";
            case WriteType::StGlobalSystemFence: return "StGlobalSystemFence";
            case WriteType::StGlobalDeviceFence: return "StGlobalDeviceFence";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(WriteType type) {
        switch (type) {
            case WriteType::StGlobal: return "cuda.raw.st.global";
            case WriteType::StCg: return "cuda.raw.st.global.cg";
            case WriteType::StWt: return "cuda.raw.st.global.wt";
            case WriteType::StGlobalSystemFence:
                return "cuda.raw.st.global+system_fence";
            case WriteType::StGlobalDeviceFence:
                return "cuda.raw.st.global+device_fence";
            default: return "cuda.raw.unknown";
        }
    }

    struct GpuWriteTest : public CudaBenchmark::TestCase {
        size_t buffer_size;
        WriteType type;
        size_t warmup;
        size_t iterations;
    };

    struct GpuWriteResult : public CudaBenchmark::TestResult {
        GpuWriteTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
        CsvDict to_csv_dict() const override {
            return {
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"write_type", get_write_type_name(test.type)},
                {"implementation_id", get_implementation_id(test.type)},
                {"result_scope", "RAW_EXPERIMENTAL"},
                {"backing", "CudaRegisteredHost"},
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

    CudaGpuWriteBenchmark(umsh::core::Core<umsh::backends::cuda::CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

protected:
    std::unique_ptr<CudaBenchmark::TestResult> run_case(const CudaBenchmark::TestCase& base_case) override;
};

#endif // __UMSH_BACKEND_CUDA
