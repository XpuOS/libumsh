#include <umsh/core/core.hpp>

#include <iostream>

int main() {
    auto core = umsh::core::create_core();
    if (!core) {
        std::cerr << "FAIL: create_core failed\n";
        return 2;
    }

    const auto initialized = (*core)->initialize(-1);
    if (initialized) {
        std::cerr << "FAIL: initialize accepted an invalid device index\n";
        return 1;
    }
    if (initialized.error() !=
        std::make_error_code(std::errc::no_such_device)) {
        std::cerr << "FAIL: unexpected error for invalid device index: "
                  << initialized.error().message() << '\n';
        return 1;
    }
    std::cout << "PASS: invalid device index returns an error\n";
    return 0;
}
