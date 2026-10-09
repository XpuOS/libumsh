#pragma once

#include <umsh/common.hpp>
#include <umsh/utils/error.hpp>
#include <umsh/types.hpp>
#include <umsh/policy.hpp>

namespace umsh {

namespace core {

/**
 * @class Core
 * @brief CRTP Base for unified memory binding operations.
 * 
 * Removes vtable overhead. Derived classes must implement:
 * - impl_initialize
 * - impl_bind
 * - impl_unbind
 * - impl_flush_for_write
 * - impl_invalidate_for_read
 */
template <typename Derived>
class Core {
public:
    // No virtual destructor needed if we don't delete via base pointer.
    // Protected destructor prevents accidental deletion.
    
    // Disable copy
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;
    
    // Allow move (delegate to derived if specific logic needed, usually default is fine)
    Core(Core&&) = default;
    Core& operator=(Core&&) = default;

    /**
     * @brief Initialize the Core with specified device index
     */
    [[nodiscard]] Result<void> initialize(int device_index) {
        return derived().impl_initialize(device_index);
    }
    
    /**
     * @brief Bind (allocate) memory
     */
    [[nodiscard]] Result<SharedMemory> bind(
        size_t size, const binding::BindOptions& options
    ) {
        return derived().impl_bind(size, options);
    }
    
    /**
     * @brief Unbind (deallocate) memory
     */
    Result<void> unbind(SharedMemory& mem) {
        return derived().impl_unbind(mem);
    }

    [[nodiscard]] const binding::BindingInfo& binding_info(
        const SharedMemory& mem
    ) const noexcept {
        return mem.binding;
    }

    // Reports the exact coherency mode used by the backend's stock runtime
    // mapping. Explicit policy tests should still pass a concrete mode to bind.
    [[nodiscard]] Result<binding::Coherency> runtime_default_coherency() const {
        return derived().impl_runtime_default_coherency();
    }

    [[nodiscard]] policy::PolicyCapability query_read_policy(
        const policy::CapabilityQuery& query,
        const policy::ReadOptions& options
    ) const {
        return derived().impl_query_read_policy(query, options);
    }

    [[nodiscard]] policy::PolicyCapability query_write_policy(
        const policy::CapabilityQuery& query,
        const policy::WriteOptions& options
    ) const {
        return derived().impl_query_write_policy(query, options);
    }

    [[nodiscard]] Result<policy::PolicyCapability> resolve_read_policy(
        const policy::CapabilityQuery& query,
        const policy::ReadOptions& options
    ) const {
        auto capability = query_read_policy(query, options);
        if (capability.usable_by_default() ||
            (capability.is_available() &&
             options.implementation.is_explicit())) {
            return capability;
        }
        if (capability.is_available()) {
            return std::unexpected(
                make_error_code(Error::UnsupportedImplementation));
        }
        const auto error = capability.unsupported_cause ==
                                   policy::UnsupportedCause::Implementation
                               ? Error::UnsupportedImplementation
                               : capability.unsupported_cause ==
                                         policy::UnsupportedCause::Binding
                                     ? Error::UnsupportedBinding
                                     : Error::UnsupportedPolicy;
        return std::unexpected(make_error_code(error));
    }

    [[nodiscard]] Result<policy::PolicyCapability> resolve_write_policy(
        const policy::CapabilityQuery& query,
        const policy::WriteOptions& options
    ) const {
        auto capability = query_write_policy(query, options);
        if (capability.usable_by_default() ||
            (capability.is_available() &&
             options.implementation.is_explicit())) {
            return capability;
        }
        if (capability.is_available()) {
            return std::unexpected(
                make_error_code(Error::UnsupportedImplementation));
        }
        const auto error = capability.unsupported_cause ==
                                   policy::UnsupportedCause::Implementation
                               ? Error::UnsupportedImplementation
                               : capability.unsupported_cause ==
                                         policy::UnsupportedCause::Binding
                                     ? Error::UnsupportedBinding
                                     : Error::UnsupportedPolicy;
        return std::unexpected(make_error_code(error));
    }

    template <policy::Direction Direction, policy::ReadPolicy Policy>
    [[nodiscard]] static consteval bool statically_supports_read_policy() {
        return Derived::template static_read_policy_possible<Direction, Policy>;
    }

    template <policy::Direction Direction, policy::WritePolicy Policy>
    [[nodiscard]] static consteval bool statically_supports_write_policy() {
        return Derived::template static_write_policy_possible<Direction, Policy>;
    }

    template <policy::Direction Direction, policy::ReadPolicy Policy>
    static consteval void require_read_policy() {
        static_assert(
            statically_supports_read_policy<Direction, Policy>(),
            "canonical read policy is impossible on this backend; use an "
            "explicit testing::raw primitive only for characterization");
    }

    template <policy::Direction Direction, policy::WritePolicy Policy>
    static consteval void require_write_policy() {
        static_assert(
            statically_supports_write_policy<Direction, Policy>(),
            "canonical write policy is impossible on this backend; use an "
            "explicit testing::raw primitive only for characterization");
    }

    /**
     * @brief Flush cache for write operations (Hot Path - Inlineable)
     */
    __attribute__((always_inline)) 
    void flush_for_write(void* addr, size_t size, access::FlushScope scope) {
        derived().impl_flush_for_write(addr, size, scope);
    }

    /**
     * @brief Invalidate cache for read operations (Hot Path - Inlineable)
     */
    __attribute__((always_inline)) 
    void invalidate_for_read(void* addr, size_t size, access::FlushScope scope) {
        derived().impl_invalidate_for_read(addr, size, scope);
    }

    // Helper to cast to derived type
    Derived& derived() { return *static_cast<Derived*>(this); }
    const Derived& derived() const { return *static_cast<const Derived*>(this); }
    Derived* derived_ptr() { return static_cast<Derived*>(this); }
    const Derived* derived_ptr() const { return static_cast<const Derived*>(this); }

protected:
    Core() = default;
    ~Core() = default;
};

}  // namespace core

}  // namespace umsh
