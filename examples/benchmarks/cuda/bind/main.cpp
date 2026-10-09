#include "benchmark.hpp"
#include <iostream>
#include <map>
#include <string>
#include <memory>
#include <cstring>
#include <vector>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/benchmark/cuda.hpp>

ABSL_FLAG(std::string, output, "results/cuda_bind_results.csv", "Output file for results");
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

    CudaBindBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    std::vector<size_t> sizes = {
        64, 128, 256, 512,
        1 * KB, 2 * KB, 4 * KB, 8 * KB,
        16 * KB, 32 * KB, 64 * KB, 128 * KB,
        256 * KB, 512 * KB,
        1 * MB, 2 * MB, 4 * MB, 8 * MB,
        16 * MB, 32 * MB, 64 * MB, 128 * MB,
        256 * MB, 512 * MB,
        1 * GB
    };

    std::vector<CudaBindBenchmark::BindType> types = { 
        // CudaBindBenchmark::BindType::CPU, 
        CudaBindBenchmark::BindType::GPU, 
        // CudaBindBenchmark::BindType::All 
    };

    std::vector<umsh::binding::PageSize> page_sizes = {
        umsh::binding::PageSize::Default,
        umsh::binding::PageSize::HugePage,
        umsh::binding::PageSize::THP
    };

    for (auto size : sizes) {
        for (auto type : types) {
            for (auto page_size : page_sizes) {
                auto test = std::make_unique<CudaBindBenchmark::BindTest>();
                test->warmup = 2;
                test->iterations = 10;
                test->buffer_size = size;
                test->chunk_count = (size > 256 * MB) ? 1 : 10;
                test->bind_type = type;
                test->page_size = page_size;
                config.tests.push_back(std::move(test));
            }
        }
    }

    LOG(INFO) << "Total tests: " << config.tests.size();
    
    CudaBindBenchmark benchmark(core.get(), std::move(config));
    const bool success = benchmark.run();
    const auto& results = benchmark.get_results();

    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    LOG(INFO) << "Total test configurations: " << results.size();
    
    return success ? 0 : 1;
}
