#include "benchmark.hpp"
#include <algorithm>
#include <iostream>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <memory>
#include <cstring>
#include <optional>
#include <vector>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>
#include <common/benchmark/cuda.hpp>
#include <common/benchmark/storage_report.hpp>

ABSL_FLAG(std::string, output, "results/cuda_ssd_load_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");
ABSL_FLAG(std::string, temp_file, "./tmp/umsh_ssd_test.dat", "Temporary file path for SSD testing");
ABSL_FLAG(std::string, storage_metadata, "", "Storage metadata JSON path; defaults to <output>.storage.json");
ABSL_FLAG(bool, require_ssd, true, "Require a verified physical SSD and working O_DIRECT before running");
ABSL_FLAG(bool, reuse_existing, false, "Reuse an existing benchmark-owned data file of exactly the selected size");
ABSL_FLAG(std::string, cache_flush_method, "fadvise", "Cache eviction method: fadvise or drop_caches");
ABSL_FLAG(uint64_t, max_size, 1 * GB, "Largest tested transfer size in bytes");
ABSL_FLAG(uint64_t, iterations_override, 0, "Iterations for every row; zero selects the size-dependent default");

namespace {

size_t get_iterations_for_size(size_t size) {
    if (size <= 32 * KB) return 20;
    if (size <= 512 * KB) return 20;
    if (size <= 8 * MB) return 20;
    if (size <= 64 * MB) return 10;
    return 3;
}

std::optional<CudaSsdLoadBenchmark::CacheFlushMethod>
parse_cache_flush_method(std::string_view method) {
    if (method == "fadvise") {
        return CudaSsdLoadBenchmark::CacheFlushMethod::Fadvise;
    }
    if (method == "drop_caches") {
        return CudaSsdLoadBenchmark::CacheFlushMethod::DropCaches;
    }
    return std::nullopt;
}

}  // namespace

int main(int argc, char* argv[]) {
    // Parse command-line flags
    absl::ParseCommandLine(argc, argv);

    // Initialize abseil logging with UMSH configuration
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), 
                                 absl::GetFlag(FLAGS_alsologtostderr));

    const auto cache_flush_method = parse_cache_flush_method(
        absl::GetFlag(FLAGS_cache_flush_method));
    if (!cache_flush_method) {
        LOG(ERROR) << "Invalid --cache_flush_method="
                   << absl::GetFlag(FLAGS_cache_flush_method)
                   << "; expected fadvise or drop_caches";
        return 2;
    }

    const std::uint64_t max_size = absl::GetFlag(FLAGS_max_size);
    if (max_size == 0 || max_size > std::numeric_limits<size_t>::max()) {
        LOG(ERROR) << "--max_size must fit in size_t and be greater than zero";
        return 2;
    }
    const std::uint64_t iterations_override =
        absl::GetFlag(FLAGS_iterations_override);
    if (iterations_override > std::numeric_limits<size_t>::max()) {
        LOG(ERROR) << "--iterations_override does not fit in size_t";
        return 2;
    }

    std::vector<size_t> sizes = {
        512,
        2 * KB,
        8 * KB,
        32 * KB,
        128 * KB,
        512 * KB,
        2 * MB,
        4 * MB,
        8 * MB,
        16 * MB,
        32 * MB,
        64 * MB,
        128 * MB,
        256 * MB,
        512 * MB,
        1 * GB,
    };
    std::erase_if(sizes, [max_size](size_t size) {
        return static_cast<std::uint64_t>(size) > max_size;
    });
    if (sizes.empty()) {
        LOG(ERROR) << "--max_size is smaller than the minimum 512-byte test";
        return 2;
    }

    const std::string output = absl::GetFlag(FLAGS_output);
    std::string storage_metadata = absl::GetFlag(FLAGS_storage_metadata);
    if (storage_metadata.empty()) storage_metadata = output + ".storage.json";
    const auto collect_storage_report = [&](const std::string& test_file) {
        return umsh::tools::benchmark::write_storage_report({
            .test_file = test_file,
            .output = storage_metadata,
            .backend = "cuda",
            .cache_flush_method =
                CudaSsdLoadBenchmark::get_cache_flush_method_name(
                    *cache_flush_method),
            .required_free_bytes = static_cast<std::uint64_t>(sizes.back()),
            .direct_io_probe_size = sizes.front(),
        });
    };
    auto storage_report = collect_storage_report(
        absl::GetFlag(FLAGS_temp_file)
    );
    if (!storage_report) {
        LOG(ERROR) << "Storage preflight failed: " << storage_report.error();
        return 2;
    }
    LOG(INFO) << "Storage metadata saved to " << storage_metadata
              << "; test file="
              << storage_report->resolved_test_file.string();
    if (absl::GetFlag(FLAGS_require_ssd) &&
        !storage_report->ssd_eligible) {
        LOG(ERROR) << "Storage preflight did not verify an eligible "
                      "physical SSD; metadata: "
                   << storage_metadata;
        for (const auto& reason : storage_report->reasons) {
            LOG(ERROR) << "Storage preflight reason: " << reason;
        }
        return 2;
    }

    // Create Core
    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    CudaSsdLoadBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = output;
    config.file_size = sizes.back();
    config.temp_file_path = storage_report->resolved_test_file.string();
    config.reuse_existing = absl::GetFlag(FLAGS_reuse_existing);
    std::vector<CudaSsdLoadBenchmark::TestType> types = { 
        CudaSsdLoadBenchmark::TestType::Direct, 
        CudaSsdLoadBenchmark::TestType::Copy, 
        CudaSsdLoadBenchmark::TestType::Mmap 
    };

    for (auto size : sizes) {
        for (auto type : types) {
            auto test = std::make_unique<CudaSsdLoadBenchmark::SsdLoadTest>();
            test->buffer_size = size;
            test->iterations = iterations_override == 0
                ? get_iterations_for_size(size)
                : static_cast<size_t>(iterations_override);
            test->type = type;
            test->temp_file_path = config.temp_file_path;
            test->cache_flush_method = *cache_flush_method;
            test->direct_io_memory_alignment =
                storage_report->direct_io_memory_alignment;
            test->direct_io_offset_alignment =
                storage_report->direct_io_offset_alignment;
            config.tests.push_back(std::move(test));
        }
    }

    LOG(INFO) << "Total tests: " << config.tests.size();
    
    CudaSsdLoadBenchmark benchmark(core.get(), std::move(config));
    auto final_storage_report = collect_storage_report(
        storage_report->resolved_test_file.string()
    );
    if (!final_storage_report ||
        (absl::GetFlag(FLAGS_require_ssd) &&
         !final_storage_report->ssd_eligible)) {
        LOG(ERROR) << "Final storage report failed after data-file setup";
        return 2;
    }
    const bool success = benchmark.run();
    const auto& results = benchmark.get_results();

    LOG(INFO) << "Benchmark completed. Results saved to " << absl::GetFlag(FLAGS_output);
    LOG(INFO) << "Total test configurations: " << results.size();
    
    return success ? 0 : 1;
}
