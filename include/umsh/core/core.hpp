#pragma once

#include <umsh/core/base.hpp>
#include <umsh/core/backend_select.hpp>
#include <umsh/core/accessor.hpp>
#include <umsh/core/bound_memory.hpp>

namespace umsh::core {

/**
 * @brief Factory method now returns the concrete type directly.
 * Since the type is known at compile time, we avoid unique_ptr<Base>.
 */
[[nodiscard]] inline Result<PlatformCorePtr> create_core() {
    auto res = PlatformCore::create();
    if (!res) {
        return std::unexpected(res.error());
    }
    return std::move(*res);
}

}  // namespace umsh::core
