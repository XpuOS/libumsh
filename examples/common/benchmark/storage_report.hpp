#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace umsh::tools::benchmark {

struct StorageReportRequest {
    std::filesystem::path test_file;
    std::filesystem::path output;
    std::string backend;
    std::string cache_flush_method;
    std::uint64_t required_free_bytes = 0;
    std::uint64_t direct_io_probe_size = 0;
};

struct StorageReportSummary {
    std::filesystem::path resolved_test_file;
    std::string mount_source;
    std::string filesystem_type;
    std::uint64_t available_bytes = 0;
    std::uint64_t benchmark_capacity_bytes = 0;
    std::uint64_t direct_io_memory_alignment = 0;
    std::uint64_t direct_io_offset_alignment = 0;
    std::uint64_t direct_io_probe_size = 0;
    bool physical_ssd = false;
    bool direct_io_supported = false;
    bool ssd_eligible = false;
    std::vector<std::string> reasons;
};

// Inspect the filesystem which will contain test_file, perform an untimed
// O_DIRECT probe, and write a self-contained JSON evidence sidecar.
std::expected<StorageReportSummary, std::string> write_storage_report(
    const StorageReportRequest& request
);

}  // namespace umsh::tools::benchmark
