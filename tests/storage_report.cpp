#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <unistd.h>

#include <common/benchmark/storage_report.hpp>

namespace {

bool require(bool condition, const std::string& message) {
    if (!condition) std::cerr << message << '\n';
    return condition;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() /
        ("umsh-storage-report-test-" + std::to_string(getpid()));
    const fs::path test_file = root / "nested" / "data.dat";
    const fs::path metadata = root / "storage-metadata.json";

    auto report = umsh::tools::benchmark::write_storage_report({
        .test_file = test_file,
        .output = metadata,
        .backend = "test",
        .cache_flush_method = "fadvise",
        .required_free_bytes = 4096,
        .direct_io_probe_size = 512,
    });

    bool valid = require(report.has_value(),
                         report ? "" : "storage report failed: " + report.error());
    valid &= require(fs::exists(metadata), "storage metadata was not created");
    if (report) {
        valid &= require(report->resolved_test_file.filename() == "data.dat",
                         "resolved test file is incorrect");
        valid &= require(!report->filesystem_type.empty(),
                         "filesystem type was not detected");
    }

    std::ifstream stream(metadata);
    std::ostringstream payload;
    payload << stream.rdbuf();
    valid &= require(payload.str().find("\"schema_version\": 1") !=
                         std::string::npos,
                     "metadata schema marker is missing");
    valid &= require(payload.str().find("\"direct_io_probe\"") !=
                         std::string::npos,
                     "O_DIRECT probe evidence is missing");
    valid &= require(payload.str().find(
                         "\"requested_direct_io_probe_size\": 512") !=
                         std::string::npos,
                     "requested O_DIRECT probe size is missing");
    valid &= require(payload.str().find("\"block_stack\"") !=
                         std::string::npos,
                     "block-device stack evidence is missing");
    valid &= require(payload.str().find("\"has_virtual_block_layer\"") !=
                         std::string::npos,
                     "virtual block-layer evidence is missing");
    valid &= require(payload.str().find("\"fully_allocated\"") !=
                         std::string::npos,
                     "file-allocation evidence is missing");
    valid &= require(payload.str().find("\"benchmark_capacity_bytes\"") !=
                         std::string::npos,
                     "benchmark-capacity evidence is missing");
    valid &= require(payload.str().find("\"classification\"") !=
                         std::string::npos,
                     "storage classification is missing");
    valid &= require(payload.str().find("\"primary_device\"") !=
                         std::string::npos,
                     "primary-device evidence is missing");

    {
        std::ofstream data(test_file, std::ios::binary | std::ios::trunc);
        const std::string contents(4096, 'x');
        data.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        valid &= require(static_cast<bool>(data), "cannot create allocated test file");
    }
    auto final_report = umsh::tools::benchmark::write_storage_report({
        .test_file = test_file,
        .output = metadata,
        .backend = "test",
        .cache_flush_method = "fadvise",
        .required_free_bytes = 4096,
        .direct_io_probe_size = 512,
    });
    valid &= require(final_report.has_value(),
                     final_report ? "" : "final storage report failed: " +
                         final_report.error());
    if (final_report) {
        valid &= require(
            final_report->benchmark_capacity_bytes >=
                final_report->available_bytes,
            "existing test file was not counted as reusable capacity"
        );
    }
    std::ifstream final_stream(metadata);
    std::ostringstream final_payload;
    final_payload << final_stream.rdbuf();
    valid &= require(final_payload.str().find("\"fully_allocated\": true") !=
                         std::string::npos,
                     "allocated test file was not reported as fully allocated");

    const fs::path dangling_link = root / "dangling.dat";
    std::error_code symlink_error;
    fs::create_symlink(root / "missing-target.dat", dangling_link, symlink_error);
    valid &= require(!symlink_error,
                     "cannot create dangling-symlink fixture: " +
                         symlink_error.message());
    if (!symlink_error) {
        auto dangling_report = umsh::tools::benchmark::write_storage_report({
            .test_file = dangling_link,
            .output = root / "dangling-storage.json",
            .backend = "test",
            .cache_flush_method = "fadvise",
            .required_free_bytes = 4096,
        });
        valid &= require(!dangling_report.has_value(),
                         "dangling test-file symlink was accepted");
    }

    for (const auto& entry : fs::directory_iterator(test_file.parent_path())) {
        valid &= require(
            !entry.path().filename().string().starts_with(".umsh-odirect-probe-"),
            "O_DIRECT probe file was not removed"
        );
    }

    std::error_code cleanup_error;
    fs::remove_all(root, cleanup_error);
    valid &= require(!cleanup_error, "test cleanup failed: " + cleanup_error.message());
    return valid ? 0 : 1;
}
