#include <umsh/core/core.hpp>

#include <iostream>
#include <system_error>

int main() {
    auto core = umsh::core::create_core();
    if (!core) {
        std::cerr << "FAIL: create_core failed\n";
        return 2;
    }
    const auto initialized = (*core)->initialize(0);
    if (!initialized) {
        std::cerr << "FAIL: initialize(0) failed: "
                  << initialized.error().message() << '\n';
        return 2;
    }

    const umsh::binding::BindOptions options{
        .page_size = umsh::binding::PageSize::Default,
        .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
        .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
        .coherency = umsh::binding::Coherency::RuntimeDefault,
    };
    auto memory = (*core)->bind(4096, options);
    if (!memory) {
        std::cerr << "FAIL: bind failed: " << memory.error().message() << '\n';
        return 2;
    }
    if (!(*core)->unbind(*memory)) {
        std::cerr << "FAIL: unbind failed\n";
        return 1;
    }
    if (memory->host_ptr != nullptr || memory->device_ptr != nullptr ||
        memory->size != 0 || memory->aligned_size != 0 ||
        memory->context != nullptr) {
        std::cerr << "FAIL: unbind left a non-empty handle\n";
        return 1;
    }

    const auto second = (*core)->unbind(*memory);
    if (second ||
        second.error() != std::make_error_code(std::errc::invalid_argument)) {
        std::cerr << "FAIL: second unbind did not reject the empty handle\n";
        return 1;
    }

    auto again = (*core)->bind(4096, options);
    if (!again || !(*core)->unbind(*again)) {
        std::cerr << "FAIL: core did not bind/unbind again after cleanup\n";
        return 1;
    }
    std::cout << "PASS: CUDA unbind clears the handle and rejects reuse\n";
    return 0;
}
