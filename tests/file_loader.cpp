#include <umsh/core/core.hpp>
#include <umsh/scenarios/file_loader.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <string>
#include <system_error>

#include <unistd.h>

namespace {

namespace fs = std::filesystem;

using umsh::SharedMemory;
using umsh::scenarios::FileLoader;

constexpr std::size_t kBufferSize = 16 * 1024;
constexpr unsigned char kSentinel = 0x5a;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

class AlignedBuffer {
public:
    AlignedBuffer() {
        if (::posix_memalign(&data_, 4096, kBufferSize) != 0 || !data_) {
            throw std::bad_alloc();
        }
        reset();
    }

    ~AlignedBuffer() { std::free(data_); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    void reset() { std::memset(data_, kSentinel, kBufferSize); }

    unsigned char* bytes() { return static_cast<unsigned char*>(data_); }
    const unsigned char* bytes() const {
        return static_cast<const unsigned char*>(data_);
    }

    SharedMemory shared_memory() {
        SharedMemory memory{};
        memory.host_ptr = data_;
        memory.size = kBufferSize;
        memory.aligned_size = kBufferSize;
        return memory;
    }

private:
    void* data_ = nullptr;
};

unsigned char pattern_byte(std::size_t offset) {
    return static_cast<unsigned char>('A' + (offset % 23));
}

void write_pattern(const fs::path& path, std::size_t size) {
    std::string data(size, '\0');
    for (std::size_t i = 0; i < size; ++i) {
        data[i] = static_cast<char>(pattern_byte(i));
    }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(data.data(), static_cast<std::streamsize>(data.size()));
    stream.close();
    expect(static_cast<bool>(stream), "create test file " + path.string());
}

bool matches_pattern(const AlignedBuffer& buffer, std::size_t offset,
                     std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        if (buffer.bytes()[i] != pattern_byte(offset + i)) return false;
    }
    return true;
}

FileLoader::LoadConfig config_for(const fs::path& path,
                                  FileLoader::LoadMethod method,
                                  std::size_t offset, std::size_t size) {
    FileLoader::LoadConfig config{};
    config.file_path = path.string();
    config.offset = offset;
    config.size = size;
    config.method = method;
    config.flush_cache = false;
    return config;
}

void check_failure(const FileLoader::LoadResult& result,
                   const std::string& label) {
    expect(!result.success, label + " must not report success");
    expect(!result.error_msg.empty(), label + " must report an error message");
}

void test_regular_file_loads(FileLoader& loader, const fs::path& root,
                             AlignedBuffer& buffer) {
    const auto path = root / "pattern.bin";
    write_pattern(path, 8192);
    SharedMemory memory = buffer.shared_memory();

    for (const auto method : {FileLoader::LoadMethod::Direct,
                              FileLoader::LoadMethod::Copy,
                              FileLoader::LoadMethod::Mmap}) {
        buffer.reset();
        const auto result = loader.load(
            config_for(path, method, 0, 4096), memory);
        const std::string label = FileLoader::get_method_name(method);
        expect(result.success, label + " loads a valid range");
        expect(result.bytes_loaded == 4096,
               label + " reports the loaded byte count");
        expect(result.error_msg.empty(), label + " has no error on success");
        expect(matches_pattern(buffer, 0, 4096),
               label + " copies the expected bytes");
        expect(buffer.bytes()[4096] == kSentinel,
               label + " does not write beyond the requested range");
    }
}

void test_offset_beyond_eof_is_rejected(FileLoader& loader, const fs::path& root,
                                       AlignedBuffer& buffer) {
    const auto path = root / "hundred-bytes.bin";
    write_pattern(path, 100);

    for (const auto method : {FileLoader::LoadMethod::Direct,
                              FileLoader::LoadMethod::Copy,
                              FileLoader::LoadMethod::Mmap}) {
        buffer.reset();
        SharedMemory memory = buffer.shared_memory();
        const auto result = loader.load(
            config_for(path, method, 4096, 4096), memory);
        const std::string label = FileLoader::get_method_name(method);
        check_failure(result, label + " with offset beyond EOF");
        expect(result.bytes_loaded == 0,
               label + " must not report bytes from a rejected offset");
        expect(buffer.bytes()[0] == kSentinel,
               label + " must not modify the caller buffer");
    }
}

void test_mmap_unaligned_offset(FileLoader& loader, const fs::path& root,
                                 AlignedBuffer& buffer) {
    const auto path = root / "pattern-for-mmap.bin";
    write_pattern(path, 8192);
    SharedMemory memory = buffer.shared_memory();
    buffer.reset();
    const auto result = loader.load(
        config_for(path, FileLoader::LoadMethod::Mmap, 4097, 512), memory);
    expect(result.success, "Mmap handles a non-page-aligned byte offset");
    expect(result.bytes_loaded == 512, "Mmap reports the requested byte count");
    expect(matches_pattern(buffer, 4097, 512),
           "Mmap copies bytes starting at the requested file offset");
}

void test_empty_file_methods(FileLoader& loader, const fs::path& root,
                             AlignedBuffer& buffer) {
    const auto path = root / "empty.bin";
    write_pattern(path, 0);

    for (const auto method : {FileLoader::LoadMethod::Direct,
                              FileLoader::LoadMethod::Copy,
                              FileLoader::LoadMethod::Mmap}) {
        buffer.reset();
        SharedMemory memory = buffer.shared_memory();
        const auto result = loader.load(
            config_for(path, method, 0, 4096), memory);
        const std::string label = FileLoader::get_method_name(method);
        expect(result.success, label + " accepts an empty file");
        expect(result.bytes_loaded == 0, label + " loads zero bytes");
        expect(result.error_msg.empty(), label + " has no error on empty input");
        expect(buffer.bytes()[0] == kSentinel,
               label + " does not modify the buffer for an empty file");
    }
}

void test_request_past_eof_clamps(FileLoader& loader, const fs::path& root,
                                  AlignedBuffer& buffer) {
    const auto path = root / "tail-clamped.bin";
    write_pattern(path, 8192);
    SharedMemory memory = buffer.shared_memory();
    buffer.reset();
    const auto result = loader.load(
        config_for(path, FileLoader::LoadMethod::Copy, 4096, 12000), memory);
    expect(result.success, "a request extending past EOF loads the tail");
    expect(result.bytes_loaded == 4096,
           "a request past EOF reports only bytes available to EOF");
    expect(matches_pattern(buffer, 4096, 4096),
           "a request past EOF copies the expected tail bytes");
    expect(loader.verify_load(memory,
                              config_for(path, FileLoader::LoadMethod::Copy,
                                         4096, 12000)),
           "verify_load compares the clamped range against the source");
}

void test_verify_load_compares_bytes(FileLoader& loader, const fs::path& root,
                                      AlignedBuffer& buffer) {
    const auto path = root / "verify.bin";
    write_pattern(path, 8192);
    SharedMemory memory = buffer.shared_memory();
    buffer.reset();
    auto config =
        config_for(path, FileLoader::LoadMethod::Copy, 4096, 2048);

    const auto loaded = loader.load(config, memory);
    expect(loaded.success, "load succeeds before verify_load checks");
    expect(loader.verify_load(memory, config),
           "verify_load accepts a buffer matching the selected file range");

    buffer.bytes()[0] ^= 0xff;
    expect(!loader.verify_load(memory, config),
           "verify_load detects a mismatch in the first loaded byte");
    buffer.bytes()[0] ^= 0xff;
    buffer.bytes()[2047] ^= 0xff;
    expect(!loader.verify_load(memory, config),
           "verify_load detects a mismatch in the last loaded byte");
    buffer.bytes()[2047] ^= 0xff;
    expect(loader.verify_load(memory, config),
           "verify_load succeeds again after restoring the bytes");

    auto wrong_offset = config;
    wrong_offset.offset = 4095;
    expect(!loader.verify_load(memory, wrong_offset),
           "verify_load rejects a different source range");
    auto invalid_range = config;
    invalid_range.offset = 9000;
    expect(!loader.verify_load(memory, invalid_range),
           "verify_load rejects an invalid source range");
    auto too_small = memory;
    too_small.size = 1024;
    expect(!loader.verify_load(too_small, config),
           "verify_load rejects a buffer smaller than the source range");

    buffer.reset();
    auto whole_config =
        config_for(path, FileLoader::LoadMethod::Copy, 0, 4096);
    expect(loader.load(whole_config, memory).success,
           "whole-range load succeeds before verifying only that range");
    buffer.bytes()[4096] ^= 0xff;
    expect(loader.verify_load(memory, whole_config),
           "verify_load ignores bytes outside the selected range");

    buffer.reset();
    auto missing = config;
    missing.file_path = (root / "missing-verify-source.bin").string();
    expect(!loader.verify_load(memory, missing),
           "verify_load returns false when the source cannot be opened");

    expect(loader.has_capacity(memory, kBufferSize),
           "has_capacity accepts exact capacity");
    expect(!loader.has_capacity(memory, kBufferSize + 1),
           "has_capacity rejects insufficient capacity");
    SharedMemory null_memory{};
    expect(!loader.has_capacity(null_memory, 0),
           "has_capacity rejects a null mapping");
}

void test_short_read_is_rejected(FileLoader& loader, AlignedBuffer& buffer) {
    const fs::path path = "/sys/devices/system/cpu/online";
    std::error_code error;
    const auto reported_size = fs::file_size(path, error);
    if (error || reported_size == 0 || reported_size > kBufferSize) {
        std::cout << "SKIP: no sized sysfs fixture for short-read check\n";
        return;
    }
    std::ifstream source(path, std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(source)),
                              std::istreambuf_iterator<char>());
    if (content.size() >= reported_size) {
        std::cout << "SKIP: sysfs fixture is not a short-read fixture here\n";
        return;
    }

    buffer.reset();
    SharedMemory memory = buffer.shared_memory();
    const auto result = loader.load(
        config_for(path, FileLoader::LoadMethod::Copy, 0, reported_size),
        memory);
    check_failure(result, "Copy with a short read");
    expect(result.bytes_loaded == content.size(),
           "Copy reports the bytes actually read before the short read");
}

}  // namespace

int main() {
    const fs::path root =
        fs::temp_directory_path() /
        ("umsh-file-loader-test-" + std::to_string(::getpid()));
    std::error_code cleanup_error;
    fs::remove_all(root, cleanup_error);
    if (!fs::create_directories(root, cleanup_error)) {
        std::cerr << "cannot create test directory: "
                  << cleanup_error.message() << '\n';
        return 2;
    }

    auto core = umsh::core::create_core();
    if (!core) {
        std::cerr << "create_core failed\n";
        return 2;
    }
    FileLoader loader(core->get());
    AlignedBuffer buffer;

    test_regular_file_loads(loader, root, buffer);
    test_offset_beyond_eof_is_rejected(loader, root, buffer);
    test_mmap_unaligned_offset(loader, root, buffer);
    test_empty_file_methods(loader, root, buffer);
    test_request_past_eof_clamps(loader, root, buffer);
    test_verify_load_compares_bytes(loader, root, buffer);
    test_short_read_is_rejected(loader, buffer);

    fs::remove_all(root, cleanup_error);
    expect(!cleanup_error, "test cleanup succeeded");
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: file_loader boundaries, error reporting, and verification\n";
    return 0;
}
