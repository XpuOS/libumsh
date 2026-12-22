#pragma once

#include <cstddef>
#include <limits>
#include <optional>

namespace umsh::utils {

/**
 * @brief Round value up to a power-of-two alignment without wrapping
 * @return the aligned value, or nullopt when alignment is invalid or the
 *         rounded value would exceed size_t
 */
[[nodiscard]] constexpr std::optional<std::size_t> checked_align_up(
    std::size_t value, std::size_t alignment) noexcept {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return std::nullopt;
    }
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        return std::nullopt;
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace umsh::utils
