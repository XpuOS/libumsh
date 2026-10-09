#include "benchmark.hpp"
#include <map>
#include <cstdint>
#include <string>
#include <memory>
#include <vector>
#include <limits>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <umsh/core/core.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/benchmark/intel.hpp>

ABSL_FLAG(std::string, output, "results/intel_gpu_write_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");
ABSL_FLAG(std::string, maintenance_scope, "none",
          "Experimental cache-maintenance scope: none, block, or thread");
ABSL_FLAG(uint64_t, max_buffer_bytes, 0,
          "Largest buffer size to test in bytes; zero keeps the full matrix");

int main(int argc, char* argv[]) {
    // Parse command-line flags
    absl::ParseCommandLine(argc, argv);

    // Initialize abseil logging with UMSH configuration
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), 
                                 absl::GetFlag(FLAGS_alsologtostderr));

    // Create Core
    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    IntelGpuWriteBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    std::map<size_t, size_t> size_iterations = {
        { 64, 10000 },
        { 256, 10000 },
        { 1 * umsh::KB, 10000 },
        { 4 * umsh::KB, 10000 },
        { 16 * umsh::KB, 10000 },
        { 64 * umsh::KB, 10000 },
        { 256 * umsh::KB, 1000 },
        { 1 * umsh::MB, 1000 },
        { 4 * umsh::MB, 1000 },
        { 16 * umsh::MB, 1000 },
        { 64 * umsh::MB, 1000 },
        { 256 * umsh::MB, 500 },
        { 1 * umsh::GB, 500 },
    };

    std::map<IntelGpuWriteBenchmark::WriteType, size_t> type_max_iterations = {
        { IntelGpuWriteBenchmark::WriteType::Base, std::numeric_limits<size_t>::max() },
        { IntelGpuWriteBenchmark::WriteType::CC, std::numeric_limits<size_t>::max() },
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
        { IntelGpuWriteBenchmark::WriteType::Bypass, std::numeric_limits<size_t>::max() },
#endif
    };

#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
    const std::string maintenance_scope =
        absl::GetFlag(FLAGS_maintenance_scope);
    if (maintenance_scope == "block") {
        type_max_iterations.emplace(
            IntelGpuWriteBenchmark::WriteType::InstFlushBlock, 50
        );
    } else if (maintenance_scope == "thread") {
        type_max_iterations.emplace(
            IntelGpuWriteBenchmark::WriteType::InstFlushThread, 50
        );
    } else if (maintenance_scope != "none") {
        LOG(ERROR) << "--maintenance_scope must be none, block, or thread";
        return 2;
    }
#endif

    const uint64_t max_buffer_bytes = absl::GetFlag(FLAGS_max_buffer_bytes);
    for (auto [size, iterations] : size_iterations ) {
        if (max_buffer_bytes != 0 && size > max_buffer_bytes) continue;
        for (auto [type, max_iterations] : type_max_iterations) {
            size_t use_iterations = (iterations > max_iterations) ? max_iterations : iterations;
            auto test = std::make_unique<IntelGpuWriteBenchmark::GpuWriteTest>();
            test->buffer_size = size;
            test->type = type;
            test->warmup = std::max(use_iterations / 10, size_t(2));
            test->iterations = use_iterations;
            config.tests.push_back(std::move(test));
        }
    }

    if (config.tests.empty()) {
        LOG(ERROR) << "--max_buffer_bytes excludes the entire benchmark matrix";
        return 2;
    }

    LOG(INFO) << "Total tests: " << config.tests.size();
    
    IntelGpuWriteBenchmark benchmark(static_cast<umsh::backends::intel::IntelCore*>(core.get()), std::move(config));
    const bool success = benchmark.run();
    
    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    return success ? 0 : 1;
}
