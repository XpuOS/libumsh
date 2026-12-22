#include <umsh/core/core.hpp>
#include <umsh/utils/alignment.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

}  // namespace

int main() {
    using umsh::utils::checked_align_up;

    expect(checked_align_up(0, 4096) == 0,
           "zero rounds to zero");
    expect(checked_align_up(1, 4096) == 4096,
           "small value rounds to one page");
    expect(checked_align_up(4096, 4096) == 4096,
           "aligned value is unchanged");
    expect(checked_align_up(4097, 4096) == 8192,
           "unaligned value rounds up");
    expect(checked_align_up(1024 * 1024, 2 * 1024 * 1024) ==
               2 * 1024 * 1024,
           "THP boundary rounds to 2 MiB");
    expect(!checked_align_up(1, 0).has_value(),
           "zero alignment is rejected");
    expect(!checked_align_up(1, 3).has_value(),
           "non-power-of-two alignment is rejected");

    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    expect(!checked_align_up(max - 100, 4096).has_value(),
           "large value that would wrap is rejected");
    expect(checked_align_up(max - 4095, 4096).has_value(),
           "largest value that fits after rounding is accepted");
    expect(!checked_align_up(max - 4094, 4096).has_value(),
           "first value past the rounding limit is rejected");
    expect(!checked_align_up(max, 2 * 1024 * 1024).has_value(),
           "maximum value cannot align to 2 MiB");

    auto core = umsh::core::create_core();
    if (!core) {
        std::cerr << "FAIL: create_core failed\n";
        return 2;
    }
    bool threw = false;
    try {
        (void)(*core)->get_aligned_size_external(
            max - 100, umsh::binding::PageSize::Default);
    } catch (const std::overflow_error&) {
        threw = true;
    }
    expect(threw, "active backend rejects overflowing external alignment");
    expect((*core)->get_aligned_size_external(
               4097, umsh::binding::PageSize::Default) == 8192,
           "active backend still aligns normal requests");

    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: checked alignment rejects overflow\n";
    return 0;
}
