#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/types.hpp>
#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/gpu.cuh>
#include <common/benchmark/cuda.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>

class CudaGpuReadBenchmark : public CudaBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;

public:
    enum class ReadType {
        LdGlobal,
        LdCa,
        LdCg,
        LdCv,
    };

    static std::string get_read_type_name(ReadType type) {
        switch (type) {
            case ReadType::LdGlobal: return "LdGlobal";
            case ReadType::LdCa: return "LdCa";
            case ReadType::LdCg: return "LdCg";
            case ReadType::LdCv: return "LdCv";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(ReadType type) {
        switch (type) {
            case ReadType::LdGlobal: return "cuda.raw.ld.global";
            case ReadType::LdCa: return "cuda.raw.ld.global.ca";
            case ReadType::LdCg: return "cuda.raw.ld.global.cg";
            case ReadType::LdCv: return "cuda.raw.ld.global.cv";
            default: return "cuda.raw.unknown";
        }
    }

    struct GpuReadTest : public CudaBenchmark::TestCase {
        size_t buffer_size;
        ReadType type;
        size_t warmup;
        size_t iterations;
    };

    struct GpuReadResult : public CudaBenchmark::TestResult {
        GpuReadTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
        CsvDict to_csv_dict() const override {
            return {
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"read_type", get_read_type_name(test.type)},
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

    CudaGpuReadBenchmark(umsh::core::Core<umsh::backends::cuda::CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
    }

protected:
    std::unique_ptr<CudaBenchmark::TestResult> run_case(const CudaBenchmark::TestCase& base_case) override;
};

#endif // __UMSH_BACKEND_CUDA
