#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <utility>

#include <umsh/types.hpp>

namespace umsh::policy {

enum class Direction {
    CpuToGpu = 0,
    GpuToCpu,
};

enum class Boundary {
    IO = 0,
    IntraKernel,
    InterKernel,
};

enum class ReadPolicy {
    Alone = 0,
    AfterInvalidate,
    Bypass,
};

enum class WritePolicy {
    Alone = 0,
    ThenFlush,
    Bypass,
};

enum class Mechanism {
    Auto = 0,
    Native,
    CacheAttribute,
    Instruction,
    DriverCommand,
    DMA,
};

enum class Granularity {
    Auto = 0,
    Fine,
    Coarse,
};

enum class CooperationScope {
    Auto = 0,
    Thread,
    Block,
    Grid,
};

enum class MemoryScope {
    Device = 0,
    System,
};

using ImplementationId = std::string;

struct ImplementationChoice {
    Mechanism mechanism = Mechanism::Auto;
    Granularity granularity = Granularity::Auto;
    CooperationScope scope = CooperationScope::Auto;
    std::optional<ImplementationId> exact;

    [[nodiscard]] bool is_explicit() const noexcept {
        return mechanism != Mechanism::Auto ||
               granularity != Granularity::Auto ||
               scope != CooperationScope::Auto || exact.has_value();
    }
};

struct ReadOptions {
    ReadPolicy policy = ReadPolicy::Alone;
    ImplementationChoice implementation{};
};

struct WriteOptions {
    WritePolicy policy = WritePolicy::Alone;
    ImplementationChoice implementation{};
};

struct ControlOptions {
    MemoryScope memory_scope = MemoryScope::System;
    CooperationScope participation = CooperationScope::Auto;
    std::optional<ImplementationId> exact;
};

struct CapabilityQuery {
    binding::BindOptions binding{};
    binding::BackingKind backing = binding::BackingKind::Unknown;
    bool same_backing = true;
    Direction direction = Direction::CpuToGpu;
    Boundary boundary = Boundary::InterKernel;
};

enum class SupportLevel {
    Unsupported = 0,
    Experimental,
    Supported,
};

enum class UnsupportedCause {
    None = 0,
    Binding,
    Policy,
    Implementation,
};

struct PolicyCapability {
    SupportLevel support = SupportLevel::Unsupported;
    UnsupportedCause unsupported_cause = UnsupportedCause::Policy;
    ImplementationId implementation_id;
    std::string detail;

    [[nodiscard]] bool is_available() const noexcept {
        return support != SupportLevel::Unsupported;
    }

    [[nodiscard]] bool usable_by_default() const noexcept {
        return support == SupportLevel::Supported;
    }
};

struct ImplementationCandidate {
    PolicyCapability capability;
    Mechanism mechanism = Mechanism::Native;
    Granularity granularity = Granularity::Fine;
    CooperationScope scope = CooperationScope::Thread;
};

inline std::string get_direction_name(Direction direction) {
    return direction == Direction::CpuToGpu ? "CpuToGpu" : "GpuToCpu";
}

inline std::string get_boundary_name(Boundary boundary) {
    switch (boundary) {
        case Boundary::IO: return "IO";
        case Boundary::IntraKernel: return "IntraKernel";
        case Boundary::InterKernel: return "InterKernel";
        default: return "Unknown";
    }
}

inline std::string get_read_policy_name(ReadPolicy policy) {
    switch (policy) {
        case ReadPolicy::Alone: return "Alone";
        case ReadPolicy::AfterInvalidate: return "AfterInvalidate";
        case ReadPolicy::Bypass: return "Bypass";
        default: return "Unknown";
    }
}

inline std::string get_write_policy_name(WritePolicy policy) {
    switch (policy) {
        case WritePolicy::Alone: return "Alone";
        case WritePolicy::ThenFlush: return "ThenFlush";
        case WritePolicy::Bypass: return "Bypass";
        default: return "Unknown";
    }
}

inline std::string get_support_level_name(SupportLevel support) {
    switch (support) {
        case SupportLevel::Unsupported: return "Unsupported";
        case SupportLevel::Experimental: return "Experimental";
        case SupportLevel::Supported: return "Supported";
        default: return "Unknown";
    }
}

inline PolicyCapability supported(std::string implementation_id,
                                  std::string detail = {}) {
    return {
        .support = SupportLevel::Supported,
        .unsupported_cause = UnsupportedCause::None,
        .implementation_id = std::move(implementation_id),
        .detail = std::move(detail),
    };
}

inline PolicyCapability experimental(std::string implementation_id,
                                     std::string detail) {
    return {
        .support = SupportLevel::Experimental,
        .unsupported_cause = UnsupportedCause::None,
        .implementation_id = std::move(implementation_id),
        .detail = std::move(detail),
    };
}

inline PolicyCapability unsupported(UnsupportedCause cause,
                                    std::string detail) {
    return {
        .support = SupportLevel::Unsupported,
        .unsupported_cause = cause,
        .implementation_id = {},
        .detail = std::move(detail),
    };
}

inline PolicyCapability downgrade_to_experimental(
    PolicyCapability capability, std::string detail) {
    if (!capability.is_available()) return capability;

    capability.support = SupportLevel::Experimental;
    if (!capability.detail.empty() && !detail.empty()) {
        capability.detail += "; ";
    }
    capability.detail += std::move(detail);
    return capability;
}

inline PolicyCapability mark_unvalidated_boundary(
    PolicyCapability capability, Boundary boundary,
    Boundary validated_boundary = Boundary::IntraKernel) {
    if (!capability.is_available() || boundary == validated_boundary) {
        return capability;
    }
    return downgrade_to_experimental(
        std::move(capability),
        "implementation is registered, but canonical correctness is not "
        "validated for the " +
            get_boundary_name(boundary) + " boundary");
}

inline PolicyCapability require_exact(PolicyCapability capability,
                                      const ImplementationChoice& choice) {
    if (capability.is_available() && choice.exact &&
        *choice.exact != capability.implementation_id) {
        return unsupported(
            UnsupportedCause::Implementation,
            "requested implementation is not registered for this policy query");
    }
    return capability;
}

inline PolicyCapability select_implementation(
    PolicyCapability capability, const ImplementationChoice& choice,
    Mechanism mechanism, Granularity granularity,
    CooperationScope scope = CooperationScope::Thread) {
    const bool mechanism_matches = choice.mechanism == Mechanism::Auto ||
                                   choice.mechanism == mechanism;
    const bool granularity_matches = choice.granularity == Granularity::Auto ||
                                     choice.granularity == granularity;
    const bool scope_matches = choice.scope == CooperationScope::Auto ||
                               choice.scope == scope;
    if (!mechanism_matches || !granularity_matches || !scope_matches) {
        return unsupported(
            UnsupportedCause::Implementation,
            "requested mechanism, granularity, or scope is unavailable");
    }
    return require_exact(std::move(capability), choice);
}

inline PolicyCapability select_implementation(
    const ImplementationChoice& choice,
    std::initializer_list<ImplementationCandidate> candidates) {
    for (const auto& candidate : candidates) {
        const bool exact_matches =
            !choice.exact ||
            *choice.exact == candidate.capability.implementation_id;
        const bool mechanism_matches =
            choice.mechanism == Mechanism::Auto ||
            choice.mechanism == candidate.mechanism;
        const bool granularity_matches =
            choice.granularity == Granularity::Auto ||
            choice.granularity == candidate.granularity;
        const bool scope_matches =
            choice.scope == CooperationScope::Auto ||
            choice.scope == candidate.scope;
        if (exact_matches && mechanism_matches && granularity_matches &&
            scope_matches) {
            return candidate.capability;
        }
    }
    return unsupported(
        UnsupportedCause::Implementation,
        "no registered implementation matches the requested exact ID, "
        "mechanism, granularity, and scope");
}

}  // namespace umsh::policy
