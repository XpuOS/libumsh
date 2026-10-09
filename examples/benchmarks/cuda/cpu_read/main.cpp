#include "benchmark.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <memory>
#include <cstring>
#include <sys/mman.h>
#include <sys/types.h>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <umsh/utils/uc_mem.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/benchmark/cuda.hpp>


ABSL_FLAG(std::string, output, "results/cuda_cpu_read_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(bool, include_uncached, false,
          "Include Read-Alone rows on an uncached CPU mapping");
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

    CudaCpuReadBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    std::map<size_t, size_t> size_iterations = {
        { 64, 1000 },
        { 256, 500 },
        { 1 * KB, 200 },
        { 4 * KB, 100 },
        { 16 * KB, 100 },
        { 64 * KB, 100 },
        { 256 * KB, 100 },
        { 1 * MB, 100 },
        { 4 * MB, 50 },
        { 16 * MB, 50 },
        { 64 * MB, 50 },
        { 256 * MB, 50 },
        { 1 * GB, 50 },
    };
    std::map<CudaCpuReadBenchmark::ReadType, size_t> type_max_iterations = {
        { CudaCpuReadBenchmark::ReadType::AloneWriteBack, std::numeric_limits<size_t>::max() },
        { CudaCpuReadBenchmark::ReadType::FlushFine, std::numeric_limits<size_t>::max() },
    };
    if (absl::GetFlag(FLAGS_include_uncached)) {
        type_max_iterations.emplace(
            CudaCpuReadBenchmark::ReadType::AloneUncached, 1);
    }

    for (auto [size, iterations] : size_iterations ) {
        for (auto [type, max_iterations] : type_max_iterations) {
            if (type == CudaCpuReadBenchmark::ReadType::AloneUncached && size > 256 * MB) {
                continue;
            }

            size_t use_iterations = iterations > max_iterations ? max_iterations : iterations;
            auto test = std::make_unique<CudaCpuReadBenchmark::ReadTest>();
            test->warmup = std::max(use_iterations / 10, size_t(2));
            test->iterations = use_iterations;
            test->buffer_size = size;
            test->read_type = type;
            test->page_size =
                type == CudaCpuReadBenchmark::ReadType::AloneUncached
                    ? umsh::binding::PageSize::Default
                    : umsh::binding::PageSize::HugePage;
            config.tests.push_back(std::move(test));
        }
    }

    LOG(INFO) << "Total tests: " << config.tests.size();
    
    CudaCpuReadBenchmark benchmark(core.get(), std::move(config));
    const bool success = benchmark.run();
    const auto& results = benchmark.get_results();

    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    LOG(INFO) << "Total test configurations: " << results.size();
    std::cout << "\n=== CUDA CPU Read Test Summary ===" << std::endl;
    std::cout << "  Core id: " << absl::GetFlag(FLAGS_core_id) << std::endl;
    std::cout << "  Total configurations tested: " << results.size() << std::endl;
    return success ? 0 : 1;
}
