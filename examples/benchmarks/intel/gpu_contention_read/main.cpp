#include "benchmark.hpp"
#include <string>
#include <memory>
#include <vector>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <umsh/core/core.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/benchmark/intel.hpp>

ABSL_FLAG(std::string, output, "results/intel_gpu_contention_read_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

int main(int argc, char* argv[]) {
    // Parse command-line flags
    absl::ParseCommandLine(argc, argv);

    // Initialize abseil logging with UMSH configuration
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), 
                                 absl::GetFlag(FLAGS_alsologtostderr));

    // Create Core
    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    IntelGpuContentionReadBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    // Define test cases: {global_size, local_size}
    std::vector<std::pair<size_t, size_t>> sizes = {
        {1, 1},
        {4, 4},
        {16, 16},
        {64, 64},
        {256, 256},
        {4 * 256, 256},
        {16 * 256, 256},
        {64 * 256, 256}
    };
    
    size_t iterations = 100;
    size_t warmup = 10;

    for (auto [global, local] : sizes) {
        auto test = std::make_unique<IntelGpuContentionReadBenchmark::GpuContentionReadTest>();
        test->global_work_size = global;
        test->local_work_size = local;
        test->iterations = iterations;
        test->warmup = warmup;
        config.tests.push_back(std::move(test));
    }

    LOG(INFO) << "Total tests: " << config.tests.size();
    
    IntelGpuContentionReadBenchmark benchmark(static_cast<umsh::backends::intel::IntelCore*>(core.get()), std::move(config));
    const bool success = benchmark.run();
    
    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    return success ? 0 : 1;
}
