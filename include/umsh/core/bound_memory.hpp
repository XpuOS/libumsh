#pragma once

#include <umsh/core/base.hpp>
#include <umsh/log/log.hpp>
#include <umsh/types.hpp>
#include <umsh/utils/error.hpp>

#include <cstddef>
#include <utility>

namespace umsh::core {

/**
 * @brief Move-only owner of a SharedMemory binding
 *
 * BoundMemory calls core->unbind() from its destructor. The Core must outlive
 * this object. Use close() to handle cleanup errors explicitly, or release()
 * to transfer the raw binding to the caller.
 */
template <typename CoreType>
class BoundMemory {
public:
    BoundMemory() noexcept = default;

    BoundMemory(CoreType& core, SharedMemory memory) noexcept
        : core_(&core), memory_(memory) {}

    ~BoundMemory() {
        if (!core_) return;
        auto result = close();
        if (!result) {
            ULOG(WARNING) << "BoundMemory destructor could not unbind shared "
                             "memory: "
                          << result.error().message();
        }
    }

    BoundMemory(const BoundMemory&) = delete;
    BoundMemory& operator=(const BoundMemory&) = delete;

    BoundMemory(BoundMemory&& other) noexcept
        : core_(std::exchange(other.core_, nullptr)),
          memory_(std::exchange(other.memory_, SharedMemory{})) {}

    BoundMemory& operator=(BoundMemory&& other) noexcept {
        if (this == &other) return *this;
        if (core_) {
            auto result = close();
            if (!result) {
                ULOG(WARNING) << "BoundMemory move assignment could not unbind "
                                 "its previous allocation: "
                              << result.error().message();
            }
        }
        core_ = std::exchange(other.core_, nullptr);
        memory_ = std::exchange(other.memory_, SharedMemory{});
        return *this;
    }

    [[nodiscard]] bool active() const noexcept { return core_ != nullptr; }
    explicit operator bool() const noexcept { return active(); }

    [[nodiscard]] SharedMemory& get() & noexcept { return memory_; }
    [[nodiscard]] const SharedMemory& get() const& noexcept { return memory_; }
    SharedMemory* operator->() noexcept { return &memory_; }
    const SharedMemory* operator->() const noexcept { return &memory_; }
    SharedMemory& operator*() & noexcept { return memory_; }
    const SharedMemory& operator*() const& noexcept { return memory_; }

    /**
     * @brief Unbind the allocation, if still active
     *
     * Returns an error and keeps ownership when unbind fails, so close() can
     * be retried. Calling close() on an inactive object succeeds without
     * touching the core.
     */
    [[nodiscard]] Result<void> close() {
        if (!core_) return {};
        auto result = core_->unbind(memory_);
        if (!result) return std::unexpected(result.error());
        core_ = nullptr;
        memory_ = SharedMemory{};
        return {};
    }

    /**
     * @brief Relinquish ownership and return the raw binding
     *
     * The caller becomes responsible for unbinding the returned handle.
     */
    [[nodiscard]] SharedMemory release() noexcept {
        core_ = nullptr;
        return std::exchange(memory_, SharedMemory{});
    }

private:
    CoreType* core_ = nullptr;
    SharedMemory memory_{};
};

/**
 * @brief Bind memory and return an owning handle
 *
 * Failure to bind is returned unchanged. On success the returned BoundMemory
 * is the sole owner of the binding.
 */
template <typename CoreType>
[[nodiscard]] Result<BoundMemory<CoreType>> bind_owned(
    CoreType& core, std::size_t size, const binding::BindOptions& options) {
    auto memory = core.bind(size, options);
    if (!memory) return std::unexpected(memory.error());
    return BoundMemory<CoreType>(core, *memory);
}

}  // namespace umsh::core
