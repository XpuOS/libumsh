#include <umsh/scenarios/file_loader.hpp>
#include <umsh/log/log.hpp>
#include <umsh/core/core.hpp>
#include <iostream>
#include <vector>
#include <fstream>

using namespace umsh;
using namespace umsh::scenarios;

void create_dummy_file(const std::string& path, size_t size) {
    std::ofstream ofs(path, std::ios::binary | std::ios::out);
    std::vector<char> data(1024 * 1024, 'A'); // 1MB chunk
    size_t written = 0;
    while (written < size) {
        size_t to_write = std::min(data.size(), size - written);
        ofs.write(data.data(), to_write);
        written += to_write;
    }
    ofs.close();
}

int main() {
    // 1. Initialize UMSH Core
    auto core_res = core::create_core();
    if (!core_res) {
        std::cerr << "Failed to create core: " << core_res.error().message() << std::endl;
        return 1;
    }
    auto core = std::move(*core_res);
    UMSH_CHECK(core->initialize(0));

    // 2. Prepare a test file
    std::string test_file = "/tmp/file_loader_test.bin";
    size_t test_size = 16 * 1024 * 1024; // 16MB
    create_dummy_file(test_file, test_size);
    ULOG(INFO) << "Created test file: " << test_file << " (" << test_size << " bytes)";

    // 3. User binds shared memory first
    const auto runtime_coherency = UMSH_CHECK(core->runtime_default_coherency());
    auto mem_res = core->bind(
        test_size,
        binding::BindOptions{
            .page_size = binding::PageSize::THP,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = runtime_coherency,
        }
    );

    if (!mem_res) {
        ULOG(FATAL) << "Failed to bind shared memory: " << mem_res.error().message();
    }
    SharedMemory mem = std::move(*mem_res);
    ULOG(INFO) << "Bound shared memory at " << mem.host_ptr << " with size " << mem.size;

    // 4. Use FileLoader to load file
    FileLoader loader(core.get());
    
    // Demonstrate different methods
    std::vector<FileLoader::LoadMethod> methods = {
        FileLoader::LoadMethod::Copy,
        FileLoader::LoadMethod::Mmap,
        FileLoader::LoadMethod::Direct
    };

    for (auto method : methods) {
        FileLoader::LoadConfig config;
        config.file_path = test_file;
        config.method = method;
        config.size = test_size;
        config.flush_cache = true;

        ULOG(INFO) << "Loading file using " << FileLoader::get_method_name(method) << " ...";
        auto result = loader.load(config, mem);

        if (result.success) {
            ULOG(INFO) << "Successfully loaded " << result.bytes_loaded << " bytes in " 
                      << result.duration_ms << " ms (" 
                      << (result.bytes_loaded / 1024.0 / 1024.0) / (result.duration_ms / 1000.0) 
                      << " MB/s)";
        } else {
            ULOG(ERROR) << "Failed to load file: " << result.error_msg;
        }
    }

    // 5. Cleanup
    UMSH_CHECK(core->unbind(mem));
    std::remove(test_file.c_str());
    ULOG(INFO) << "Cleanup done.";

    return 0;
}
