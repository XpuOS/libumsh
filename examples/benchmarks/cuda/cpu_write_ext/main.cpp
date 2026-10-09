#include "benchmark.hpp"

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>
#include <absl/log/log.h>

#include <umsh/log/log.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/benchmark/cuda.hpp>
#include <common/cpu_core_manager.hpp>

ABSL_FLAG(std::string, output, "results/cuda_cpu_write_ext_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

int main(int argc, char* argv[]) {
    using PageKind = umsh::utils::arm64_attr_mmap::PageKind;
    using Shareability = umsh::utils::arm64_attr_mmap::Shareability;
    using Attr = umsh::utils::arm64_attr_mmap::Attr;

    absl::ParseCommandLine(argc, argv);

    umsh::tools::InitAbslLogging(argc, argv,
                                 absl::GetFlag(FLAGS_log_dir),
                                 absl::GetFlag(FLAGS_alsologtostderr));

    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    CudaCpuWriteExtBenchmark::Config config;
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

    std::vector<CudaCpuWriteExtBenchmark::WriteType> write_types = {
        CudaCpuWriteExtBenchmark::WriteType::Alone,
        CudaCpuWriteExtBenchmark::WriteType::FlushFine,
    };
    std::vector<PageKind> page_kinds = {
        PageKind::Page2M,
    };
    std::vector<Shareability> shareabilities = {
        Shareability::Inner,
        Shareability::Outer,
    };
    std::vector<Attr> attrs = {
        Attr::WriteBack,
        Attr::Uncached,
    };

    for (auto [size, iterations] : size_iterations) {
        for (auto write_type : write_types) {
            for (auto page_kind : page_kinds) {
                for (auto shareability : shareabilities) {
                    for (auto attr : attrs) {
                        if (size >= 256 * MB && attr == Attr::Uncached) {
                            continue;
                        }
                        
                        auto test = std::make_unique<CudaCpuWriteExtBenchmark::WriteTest>();
                        test->warmup = std::max(iterations / 10, size_t(2));
                        test->iterations = iterations;
                        test->buffer_size = size;
                        test->write_type = write_type;
                        test->page_kind = page_kind;
                        test->shareability = shareability;
                        test->attr = attr;
                        config.tests.push_back(std::move(test));
                    }
                }
            }
        }
    }

    LOG(INFO) << "Total tests: " << config.tests.size();

    CudaCpuWriteExtBenchmark benchmark(core.get(), std::move(config));
    const bool success = benchmark.run();
    const auto& results = benchmark.get_results();

    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    LOG(INFO) << "Total test configurations: " << results.size();
    std::cout << "\n=== CUDA CPU Write Ext Test Summary ===" << std::endl;
    std::cout << "  Core id: " << absl::GetFlag(FLAGS_core_id) << std::endl;
    std::cout << "  Total configurations tested: " << results.size() << std::endl;
    return success ? 0 : 1;
}
