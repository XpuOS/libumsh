#pragma once

#include <umsh/policy.hpp>
#include <umsh/utils/error.hpp>

#include <cstddef>
#include <system_error>

namespace umsh::core {

/**
 * @brief Direction, binding, and requested policies for a transfer query
 */
struct TransferRequest {
    policy::CapabilityQuery query{};
    policy::ReadOptions read{};
    policy::WriteOptions write{};
};

/**
 * @brief Result of resolving both endpoints of a requested transfer
 *
 * The reader and writer capabilities are always populated from the registry,
 * including when error is set. error identifies the first endpoint that was
 * not selectable (writer first, then reader) using the same rules as
 * Core::resolve_read_policy and Core::resolve_write_policy.
 */
struct TransferResolution {
    policy::PolicyCapability writer{};
    policy::PolicyCapability reader{};
    std::error_code error{};

    [[nodiscard]] bool usable() const noexcept { return !error; }
    explicit operator bool() const noexcept { return usable(); }
};

namespace detail {

inline std::error_code resolve_policy_error(
    const policy::PolicyCapability& capability,
    const policy::ImplementationChoice& choice) noexcept {
    if (capability.usable_by_default() ||
        (capability.is_available() && choice.is_explicit())) {
        return {};
    }
    if (capability.is_available()) {
        return make_error_code(Error::UnsupportedImplementation);
    }
    switch (capability.unsupported_cause) {
        case policy::UnsupportedCause::Implementation:
            return make_error_code(Error::UnsupportedImplementation);
        case policy::UnsupportedCause::Binding:
            return make_error_code(Error::UnsupportedBinding);
        case policy::UnsupportedCause::None:
        case policy::UnsupportedCause::Policy:
        default:
            return make_error_code(Error::UnsupportedPolicy);
    }
}

}  // namespace detail

/**
 * @brief Resolve a read/write endpoint pair against a Core's registry
 *
 * A zero error means both endpoints are selectable under the resolver rules:
 * Supported, or Experimental with an explicitly selected implementation.
 * It does not prove that the pair forms a correctness-validated protocol.
 * Writer errors take precedence over reader errors when both fail.
 */
template <typename CoreType>
[[nodiscard]] TransferResolution resolve_transfer(
    const CoreType& core, const TransferRequest& request) {
    TransferResolution resolution{};
    resolution.writer =
        core.query_write_policy(request.query, request.write);
    resolution.reader =
        core.query_read_policy(request.query, request.read);
    resolution.error = detail::resolve_policy_error(
        resolution.writer, request.write.implementation);
    if (!resolution.error) {
        resolution.error = detail::resolve_policy_error(
            resolution.reader, request.read.implementation);
    }
    return resolution;
}

}  // namespace umsh::core
