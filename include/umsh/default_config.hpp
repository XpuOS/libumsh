#pragma once

#include <concepts>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <umsh/policy.hpp>
#include <umsh/types.hpp>

namespace umsh::defaults {

namespace platform {

#if (defined(__UMSH_PLATFORM_RAPTOR) + defined(__UMSH_PLATFORM_ARROW) +       \
     defined(__UMSH_PLATFORM_LUNAR) + defined(__UMSH_PLATFORM_METEOR) +       \
     defined(__UMSH_PLATFORM_ORIN) + defined(__UMSH_PLATFORM_SPARK)) > 1
#error "multiple UMSH compile-time platforms are defined"
#endif

struct Raptor {
    static constexpr std::string_view name = "Raptor";
};

struct Arrow {
    static constexpr std::string_view name = "Arrow";
};

struct Lunar {
    static constexpr std::string_view name = "Lunar";
};

struct Meteor {
    static constexpr std::string_view name = "Meteor";
};

struct Orin {
    static constexpr std::string_view name = "Orin";
};

struct Spark {
    static constexpr std::string_view name = "Spark";
};

struct Unknown {
    static constexpr std::string_view name = "Unknown";
};

#if defined(__UMSH_PLATFORM_RAPTOR)
using current = Raptor;
#elif defined(__UMSH_PLATFORM_ARROW)
using current = Arrow;
#elif defined(__UMSH_PLATFORM_LUNAR)
using current = Lunar;
#elif defined(__UMSH_PLATFORM_METEOR)
using current = Meteor;
#elif defined(__UMSH_PLATFORM_ORIN)
using current = Orin;
#elif defined(__UMSH_PLATFORM_SPARK)
using current = Spark;
#else
using current = Unknown;
#endif

}  // namespace platform

enum class ProfileStatus {
    Specified = 0,
    NotApplicable,
    NotSpecified,
};

enum class ProfileProvenance {
    None = 0,
    PaperTable2,
    Extension,
};

// Availability of the Table 2 binding/read/write configuration. Control-plane
// registration and construction-time evidence are separate gates.
enum class DataAccessAvailability {
    RequiresRuntimeValidation = 0,
    MissingBinding,
    MissingWriteImplementation,
    MissingReadImplementation,
    NoProfile,
};

// The paper's WB/UC superscript describes the effective mapping at the
// endpoint performing that operation. CPU mapping is represented directly by
// BindOptions; some GPU backends must request RuntimeDefault and verify the
// effective mapping later.
enum class GpuCacheRequirement {
    WriteBack = 0,
    Uncached,
};

// Orin uses -dlcm=cg in the paper to avoid L1 allocation. This remains an L1
// compilation property of Read-Alone, not canonical full-hierarchy Bypass.
enum class GpuL1Policy {
    RuntimeDefault = 0,
    BypassL1,
};

namespace validation {

template <policy::Boundary Boundary>
struct Unrecorded {
    static constexpr auto boundary = Boundary;
    static constexpr bool recorded = false;
    static constexpr std::string_view id = {};
};

struct IntelIntraKernelHandshake {
    static constexpr auto boundary = policy::Boundary::IntraKernel;
    static constexpr bool recorded = true;
    static constexpr std::string_view id =
        "hybrid_host_flush_lsc_uc_atomic";
};

struct CudaIntraKernelHandshake {
    static constexpr auto boundary = policy::Boundary::IntraKernel;
    static constexpr bool recorded = true;
    static constexpr std::string_view id =
        "CoherentMappedSystemScopeAtomics_RelaxedWriterIssued";
};

}  // namespace validation

namespace implementation {

template <policy::WritePolicy Policy, policy::Mechanism Mechanism,
          policy::Granularity Granularity,
          policy::CooperationScope Scope =
              policy::CooperationScope::Thread>
struct WriteDescriptor {
    static constexpr auto policy = Policy;
    static constexpr auto mechanism = Mechanism;
    static constexpr auto granularity = Granularity;
    static constexpr auto scope = Scope;
};

template <policy::ReadPolicy Policy, policy::Mechanism Mechanism,
          policy::Granularity Granularity,
          policy::CooperationScope Scope =
              policy::CooperationScope::Thread>
struct ReadDescriptor {
    static constexpr auto policy = Policy;
    static constexpr auto mechanism = Mechanism;
    static constexpr auto granularity = Granularity;
    static constexpr auto scope = Scope;
};

struct CpuDmaWriteBypass
    : WriteDescriptor<policy::WritePolicy::Bypass, policy::Mechanism::DMA,
                      policy::Granularity::Coarse> {
    static constexpr bool registered = false;
    static constexpr std::string_view id = {};
};

struct IntelCpuWriteAlone
    : WriteDescriptor<policy::WritePolicy::Alone, policy::Mechanism::Native,
                      policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "intel.cpu.write.alone";
};

struct IntelCpuReadAlone
    : ReadDescriptor<policy::ReadPolicy::Alone, policy::Mechanism::Native,
                     policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "intel.cpu.read.alone";
};

struct IntelCpuWriteThenFlush
    : WriteDescriptor<policy::WritePolicy::ThenFlush,
                      policy::Mechanism::Instruction,
                      policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "intel.cpu.clflushopt.flush.fine";
};

struct IntelGpuDriverReadAfterInvalidate
    : ReadDescriptor<policy::ReadPolicy::AfterInvalidate,
                     policy::Mechanism::DriverCommand,
                     policy::Granularity::Coarse,
                     policy::CooperationScope::Auto> {
    static constexpr bool registered = false;
    static constexpr std::string_view id = {};
};

struct IntelGpuDriverWriteThenFlush
    : WriteDescriptor<policy::WritePolicy::ThenFlush,
                      policy::Mechanism::DriverCommand,
                      policy::Granularity::Coarse,
                      policy::CooperationScope::Auto> {
    static constexpr bool registered = false;
    static constexpr std::string_view id = {};
};

struct IntelGpuLscReadBypass
    : ReadDescriptor<policy::ReadPolicy::Bypass,
                     policy::Mechanism::Instruction,
                     policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id =
        "intel.gpu.lsc.load.l1uc_l3uc";
};

struct IntelGpuLscWriteBypass
    : WriteDescriptor<policy::WritePolicy::Bypass,
                      policy::Mechanism::Instruction,
                      policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id =
        "intel.gpu.lsc.store.l1uc_l3uc";
};

struct IntelCpuReadAfterInvalidate
    : ReadDescriptor<policy::ReadPolicy::AfterInvalidate,
                     policy::Mechanism::Instruction,
                     policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id =
        "intel.cpu.clflushopt.invalidate.fine";
};

struct CudaCpuWriteAlone
    : WriteDescriptor<policy::WritePolicy::Alone, policy::Mechanism::Native,
                      policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "cuda.cpu.write.alone";
};

struct CudaGpuReadAlone
    : ReadDescriptor<policy::ReadPolicy::Alone, policy::Mechanism::Native,
                     policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "cuda.gpu.read.alone";
};

struct CudaGpuReadAloneL1Bypass
    : ReadDescriptor<policy::ReadPolicy::Alone, policy::Mechanism::Instruction,
                     policy::Granularity::Fine> {
    // The paper's -dlcm=cg variant is not yet exposed by the canonical typed
    // operation facade. The raw PTX diagnostic does not count as registration.
    static constexpr bool registered = false;
    static constexpr std::string_view id = {};
};

struct CudaGpuWriteAlone
    : WriteDescriptor<policy::WritePolicy::Alone,
                      policy::Mechanism::Native,
                      policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "cuda.gpu.write.alone";
};

struct CudaCpuReadAlone
    : ReadDescriptor<policy::ReadPolicy::Alone, policy::Mechanism::Native,
                     policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "cuda.cpu.read.alone";
};

}  // namespace implementation

namespace detail {

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
inline constexpr bool is_paper_table2_coordinate_v = [] {
    constexpr bool common_intel =
        std::is_same_v<Platform, platform::Raptor> ||
        std::is_same_v<Platform, platform::Arrow> ||
        std::is_same_v<Platform, platform::Lunar>;
    constexpr bool arrow_or_lunar =
        std::is_same_v<Platform, platform::Arrow> ||
        std::is_same_v<Platform, platform::Lunar>;

    if constexpr (common_intel) {
        return (Direction == policy::Direction::CpuToGpu &&
                (Boundary == policy::Boundary::IO ||
                 Boundary == policy::Boundary::InterKernel)) ||
               (Direction == policy::Direction::GpuToCpu &&
                Boundary == policy::Boundary::InterKernel) ||
               (arrow_or_lunar &&
                Boundary == policy::Boundary::IntraKernel);
    } else if constexpr (std::is_same_v<Platform, platform::Orin>) {
        return Direction == policy::Direction::CpuToGpu ||
               (Direction == policy::Direction::GpuToCpu &&
                Boundary != policy::Boundary::IO);
    } else {
        return false;
    }
}();

}  // namespace detail

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary, typename Writer, typename Reader,
          binding::PageSize PageSize, binding::CpuCachePolicy CpuCache,
          binding::GpuCachePolicy GpuCacheRequest,
          GpuCacheRequirement RequiredGpuCache,
          binding::Coherency Coherency, GpuL1Policy GpuL1,
          bool BindingImplemented = true,
          typename ValidationProtocol = validation::Unrecorded<Boundary>>
struct StaticTransferPlan {
    using platform_type = Platform;
    using writer = Writer;
    using reader = Reader;
    using validation_protocol = ValidationProtocol;

    static constexpr auto profile_status = ProfileStatus::Specified;
    static constexpr auto profile_provenance =
        detail::is_paper_table2_coordinate_v<Platform, Direction, Boundary>
            ? ProfileProvenance::PaperTable2
            : ProfileProvenance::Extension;
    static constexpr auto direction = Direction;
    static constexpr auto boundary = Boundary;
    static constexpr auto required_gpu_cache = RequiredGpuCache;
    static constexpr auto gpu_l1_policy = GpuL1;
    // This covers whether bind_options can be requested. Effective GPU cache,
    // coherency, backing, and same-backing remain construction-time contracts.
    static constexpr bool binding_implemented = BindingImplemented;
    static constexpr bool write_implementation_registered = Writer::registered;
    static constexpr bool read_implementation_registered = Reader::registered;
    static constexpr bool validation_protocol_recorded =
        ValidationProtocol::recorded;

    static constexpr binding::BindOptions bind_options{
        .page_size = PageSize,
        .cpu_cache = CpuCache,
        .gpu_cache = GpuCacheRequest,
        .coherency = Coherency,
    };

    static constexpr DataAccessAvailability data_access_availability = [] {
        if constexpr (!Writer::registered) {
            return DataAccessAvailability::MissingWriteImplementation;
        } else if constexpr (!Reader::registered) {
            return DataAccessAvailability::MissingReadImplementation;
        } else if constexpr (!BindingImplemented) {
            return DataAccessAvailability::MissingBinding;
        } else {
            return DataAccessAvailability::RequiresRuntimeValidation;
        }
    }();

    static constexpr bool compile_time_selectable =
        data_access_availability ==
        DataAccessAvailability::RequiresRuntimeValidation;

    [[nodiscard]] static policy::WriteOptions make_write_options()
        requires(Writer::registered)
    {
        policy::ImplementationChoice choice{
            .mechanism = Writer::mechanism,
            .granularity = Writer::granularity,
            .scope = Writer::scope,
            .exact = std::string(Writer::id),
        };
        return {
            .policy = Writer::policy,
            .implementation = std::move(choice),
        };
    }

    [[nodiscard]] static policy::ReadOptions make_read_options()
        requires(Reader::registered)
    {
        policy::ImplementationChoice choice{
            .mechanism = Reader::mechanism,
            .granularity = Reader::granularity,
            .scope = Reader::scope,
            .exact = std::string(Reader::id),
        };
        return {
            .policy = Reader::policy,
            .implementation = std::move(choice),
        };
    }
};

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary, ProfileStatus Status>
struct UnavailablePlan {
    using platform_type = Platform;
    static constexpr auto profile_status = Status;
    static constexpr auto profile_provenance = ProfileProvenance::None;
    static constexpr auto direction = Direction;
    static constexpr auto boundary = Boundary;
    static constexpr auto data_access_availability =
        DataAccessAvailability::NoProfile;
    static constexpr bool compile_time_selectable = false;
};

// Public customization point for a new platform profile. Specializations must
// provide `template <binding::PageSize> using plan = ...`.
template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
struct PlatformDefault {
    template <binding::PageSize>
    using plan = UnavailablePlan<Platform, Direction, Boundary,
                                 ProfileStatus::NotSpecified>;
};

namespace detail {

template <typename Platform>
concept PaperIntelPlatform =
    std::is_same_v<Platform, platform::Raptor> ||
    std::is_same_v<Platform, platform::Arrow> ||
    std::is_same_v<Platform, platform::Lunar>;

template <typename Platform>
inline constexpr binding::Coherency intel_default_coherency =
    binding::Coherency::OneWayCC;

}  // namespace detail

// Intel I/O: DMA Write-Bypass -> Read-after-Inval. Table 2 specifies the
// policy; using the same driver-command implementation as the inter-kernel
// path is the default-implementation inference from the paper prose.
template <detail::PaperIntelPlatform Platform>
struct PlatformDefault<Platform, policy::Direction::CpuToGpu,
                       policy::Boundary::IO> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        Platform, policy::Direction::CpuToGpu, policy::Boundary::IO,
        implementation::CpuDmaWriteBypass,
        implementation::IntelGpuDriverReadAfterInvalidate, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack,
        detail::intel_default_coherency<Platform>,
        GpuL1Policy::RuntimeDefault>;
};

// Intel inter-kernel CPU -> GPU: Arrow uses Write-then-Flush ->
// Read-after-Inval; Raptor/Lunar retain Write-Alone -> Read-after-Inval.
template <detail::PaperIntelPlatform Platform>
struct PlatformDefault<Platform, policy::Direction::CpuToGpu,
                       policy::Boundary::InterKernel> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        Platform, policy::Direction::CpuToGpu,
        policy::Boundary::InterKernel,
        std::conditional_t<std::is_same_v<Platform, platform::Arrow>,
                           implementation::IntelCpuWriteThenFlush,
                           implementation::IntelCpuWriteAlone>,
        implementation::IntelGpuDriverReadAfterInvalidate, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack,
        detail::intel_default_coherency<Platform>,
        GpuL1Policy::RuntimeDefault>;
};

// Intel inter-kernel GPU -> CPU: driver flush -> ordinary CPU read.
template <detail::PaperIntelPlatform Platform>
struct PlatformDefault<Platform, policy::Direction::GpuToCpu,
                       policy::Boundary::InterKernel> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        Platform, policy::Direction::GpuToCpu,
        policy::Boundary::InterKernel,
        implementation::IntelGpuDriverWriteThenFlush,
        implementation::IntelCpuReadAlone, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack,
        detail::intel_default_coherency<Platform>,
        GpuL1Policy::RuntimeDefault>;
};

template <>
struct PlatformDefault<platform::Raptor, policy::Direction::CpuToGpu,
                       policy::Boundary::IntraKernel> {
    template <binding::PageSize>
    using plan = UnavailablePlan<platform::Raptor,
                                 policy::Direction::CpuToGpu,
                                 policy::Boundary::IntraKernel,
                                 ProfileStatus::NotApplicable>;
};

template <>
struct PlatformDefault<platform::Raptor, policy::Direction::GpuToCpu,
                       policy::Boundary::IntraKernel> {
    template <binding::PageSize>
    using plan = UnavailablePlan<platform::Raptor,
                                 policy::Direction::GpuToCpu,
                                 policy::Boundary::IntraKernel,
                                 ProfileStatus::NotApplicable>;
};

template <typename Platform>
    requires(std::is_same_v<Platform, platform::Arrow> ||
             std::is_same_v<Platform, platform::Lunar>)
struct PlatformDefault<Platform, policy::Direction::CpuToGpu,
                       policy::Boundary::IntraKernel> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        Platform, policy::Direction::CpuToGpu,
        policy::Boundary::IntraKernel,
        implementation::IntelCpuWriteAlone,
        implementation::IntelGpuLscReadBypass, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack, binding::Coherency::OneWayCC,
        GpuL1Policy::RuntimeDefault, true,
        validation::IntelIntraKernelHandshake>;
};

// Arrow disables GPU CC for this Table 2 row. The current Intel same-backing
// bind path cannot materialize NoCC, so the profile is visible but unavailable.
template <>
struct PlatformDefault<platform::Arrow, policy::Direction::GpuToCpu,
                       policy::Boundary::IntraKernel> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        platform::Arrow, policy::Direction::GpuToCpu,
        policy::Boundary::IntraKernel,
        implementation::IntelGpuLscWriteBypass,
        implementation::IntelCpuReadAfterInvalidate, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack, binding::Coherency::NoCC,
        GpuL1Policy::RuntimeDefault, false,
        validation::IntelIntraKernelHandshake>;
};

template <>
struct PlatformDefault<platform::Lunar, policy::Direction::GpuToCpu,
                       policy::Boundary::IntraKernel> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        platform::Lunar, policy::Direction::GpuToCpu,
        policy::Boundary::IntraKernel,
        implementation::IntelGpuLscWriteBypass,
        implementation::IntelCpuReadAlone, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::WriteBack, binding::Coherency::OneWayCC,
        GpuL1Policy::RuntimeDefault, true,
        validation::IntelIntraKernelHandshake>;
};

template <policy::Boundary Boundary>
    requires(Boundary == policy::Boundary::InterKernel ||
             Boundary == policy::Boundary::IntraKernel)
struct PlatformDefault<platform::Orin, policy::Direction::CpuToGpu,
                       Boundary> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        platform::Orin, policy::Direction::CpuToGpu, Boundary,
        implementation::CudaCpuWriteAlone,
        implementation::CudaGpuReadAloneL1Bypass, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::Uncached, binding::Coherency::OneWayCC,
        GpuL1Policy::BypassL1, true,
        std::conditional_t<Boundary == policy::Boundary::IntraKernel,
                           validation::CudaIntraKernelHandshake,
                           validation::Unrecorded<Boundary>>>;
};

template <>
struct PlatformDefault<platform::Orin, policy::Direction::CpuToGpu,
                       policy::Boundary::IO> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        platform::Orin, policy::Direction::CpuToGpu,
        policy::Boundary::IO, implementation::CpuDmaWriteBypass,
        implementation::CudaGpuReadAloneL1Bypass, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::Uncached, binding::Coherency::OneWayCC,
        GpuL1Policy::BypassL1>;
};

template <policy::Boundary Boundary>
    requires(Boundary == policy::Boundary::InterKernel ||
             Boundary == policy::Boundary::IntraKernel)
struct PlatformDefault<platform::Orin, policy::Direction::GpuToCpu,
                       Boundary> {
    template <binding::PageSize PageSize>
    using plan = StaticTransferPlan<
        platform::Orin, policy::Direction::GpuToCpu, Boundary,
        implementation::CudaGpuWriteAlone,
        implementation::CudaCpuReadAlone, PageSize,
        binding::CpuCachePolicy::WriteBack,
        binding::GpuCachePolicy::RuntimeDefault,
        GpuCacheRequirement::Uncached, binding::Coherency::OneWayCC,
        GpuL1Policy::RuntimeDefault, true,
        std::conditional_t<Boundary == policy::Boundary::IntraKernel,
                           validation::CudaIntraKernelHandshake,
                           validation::Unrecorded<Boundary>>>;
};

namespace detail {

template <typename>
inline constexpr bool is_static_transfer_plan_v = false;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary, typename Writer, typename Reader,
          binding::PageSize PageSize, binding::CpuCachePolicy CpuCache,
          binding::GpuCachePolicy GpuCacheRequest,
          GpuCacheRequirement RequiredGpuCache,
          binding::Coherency Coherency, GpuL1Policy GpuL1,
          bool BindingImplemented, typename ValidationProtocol>
inline constexpr bool is_static_transfer_plan_v<StaticTransferPlan<
    Platform, Direction, Boundary, Writer, Reader, PageSize, CpuCache,
    GpuCacheRequest, RequiredGpuCache, Coherency, GpuL1, BindingImplemented,
    ValidationProtocol>> = true;

template <typename>
inline constexpr bool is_unavailable_plan_v = false;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary, ProfileStatus Status>
inline constexpr bool is_unavailable_plan_v<
    UnavailablePlan<Platform, Direction, Boundary, Status>> = true;

template <typename Descriptor>
concept WriteImplementationDescriptor = requires {
    Descriptor::registered;
    Descriptor::policy;
    Descriptor::mechanism;
    Descriptor::granularity;
    Descriptor::scope;
    Descriptor::id;
} && std::same_as<std::remove_cv_t<decltype(Descriptor::registered)>, bool> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::policy)>,
                 policy::WritePolicy> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::mechanism)>,
                 policy::Mechanism> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::granularity)>,
                 policy::Granularity> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::scope)>,
                 policy::CooperationScope> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::id)>, std::string_view>;

template <typename Descriptor>
concept ReadImplementationDescriptor = requires {
    Descriptor::registered;
    Descriptor::policy;
    Descriptor::mechanism;
    Descriptor::granularity;
    Descriptor::scope;
    Descriptor::id;
} && std::same_as<std::remove_cv_t<decltype(Descriptor::registered)>, bool> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::policy)>,
                 policy::ReadPolicy> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::mechanism)>,
                 policy::Mechanism> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::granularity)>,
                 policy::Granularity> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::scope)>,
                 policy::CooperationScope> &&
    std::same_as<std::remove_cv_t<decltype(Descriptor::id)>, std::string_view>;

template <typename Protocol>
concept ValidationProtocolDescriptor = requires {
    Protocol::boundary;
    Protocol::recorded;
    Protocol::id;
} && std::same_as<std::remove_cv_t<decltype(Protocol::boundary)>,
                 policy::Boundary> &&
    std::same_as<std::remove_cv_t<decltype(Protocol::recorded)>, bool> &&
    std::same_as<std::remove_cv_t<decltype(Protocol::id)>, std::string_view>;

template <typename Plan>
concept PlanCoordinates = requires {
    typename Plan::platform_type;
    Plan::profile_status;
    Plan::profile_provenance;
    Plan::direction;
    Plan::boundary;
};

template <typename Plan, typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
struct ValidatePlatformPlan {
private:
    static consteval bool validate() {
        static_assert(PlanCoordinates<Plan>,
                      "PlatformDefault must return a UMSH plan type");
        if constexpr (PlanCoordinates<Plan>) {
            static_assert(
                std::same_as<typename Plan::platform_type, Platform>,
                "PlatformDefault plan platform does not match the requested "
                "platform");
            static_assert(
                Plan::direction == Direction,
                "PlatformDefault plan direction does not match the requested "
                "direction");
            static_assert(
                Plan::boundary == Boundary,
                "PlatformDefault plan boundary does not match the requested "
                "boundary");

            if constexpr (Plan::profile_status == ProfileStatus::Specified) {
                static_assert(
                    is_static_transfer_plan_v<Plan>,
                    "a specified PlatformDefault must return "
                    "StaticTransferPlan");
                static_assert(
                    Plan::profile_provenance != ProfileProvenance::None,
                    "a specified plan must declare its provenance");
                static_assert(requires {
                    typename Plan::writer;
                    typename Plan::reader;
                    typename Plan::validation_protocol;
                }, "a specified plan must provide writer, reader, and "
                   "validation_protocol descriptors");
                if constexpr (requires {
                                  typename Plan::writer;
                                  typename Plan::reader;
                                  typename Plan::validation_protocol;
                              }) {
                    static_assert(
                        WriteImplementationDescriptor<typename Plan::writer>,
                        "the plan writer is not a write implementation "
                        "descriptor");
                    static_assert(
                        ReadImplementationDescriptor<typename Plan::reader>,
                        "the plan reader is not a read implementation "
                        "descriptor");
                    static_assert(ValidationProtocolDescriptor<
                                      typename Plan::validation_protocol>,
                                  "the plan validation protocol is not a "
                                  "validation descriptor");
                    static_assert(
                        Plan::validation_protocol::boundary == Boundary,
                        "the validation protocol boundary does not match the "
                        "requested boundary");
                    static_assert(
                        !Plan::writer::registered ||
                            !Plan::writer::id.empty(),
                        "a registered writer must have an exact implementation "
                        "ID");
                    static_assert(
                        !Plan::reader::registered ||
                            !Plan::reader::id.empty(),
                        "a registered reader must have an exact implementation "
                        "ID");
                    static_assert(
                        !Plan::validation_protocol::recorded ||
                            !Plan::validation_protocol::id.empty(),
                        "a recorded validation protocol must have an ID");
                }
            } else {
                static_assert(
                    is_unavailable_plan_v<Plan>,
                    "an unavailable PlatformDefault must return "
                    "UnavailablePlan");
                static_assert(
                    Plan::profile_provenance == ProfileProvenance::None,
                    "an unavailable plan cannot declare profile provenance");
            }
        }
        return true;
    }

    static_assert(validate());

public:
    using type = Plan;
};

}  // namespace detail

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
using platform_plan_t = typename detail::ValidatePlatformPlan<
    typename PlatformDefault<Platform, Direction, Boundary>::template plan<
        PageSize>,
    Platform, Direction, Boundary>::type;

namespace detail {

template <typename Plan>
struct RequireDataAccessPlan {
private:
    static consteval bool validate() {
        if constexpr (std::is_same_v<typename Plan::platform_type,
                                     platform::Unknown>) {
            static_assert(
                !std::is_same_v<typename Plan::platform_type,
                                platform::Unknown>,
                "UMSH target platform is unknown; set "
                "-DUMSH_TARGET_PLATFORM=<platform> at configure time");
        } else if constexpr (Plan::profile_status !=
                             ProfileStatus::Specified) {
            static_assert(
                Plan::profile_status == ProfileStatus::Specified,
                "the selected platform has no default profile for this "
                "direction and boundary");
        } else if constexpr (!Plan::write_implementation_registered) {
            static_assert(
                Plan::write_implementation_registered,
                "the selected write implementation is not registered by UMSH");
        } else if constexpr (!Plan::read_implementation_registered) {
            static_assert(
                Plan::read_implementation_registered,
                "the selected read implementation is not registered by UMSH");
        } else if constexpr (!Plan::binding_implemented) {
            static_assert(Plan::binding_implemented,
                          "the selected binding is not implemented by UMSH");
        }
        return true;
    }

    static_assert(validate());

public:
    using type = Plan;
};

}  // namespace detail

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
using platform_default_plan_t =
    typename detail::RequireDataAccessPlan<
        platform_plan_t<Platform, Direction, Boundary, PageSize>>::type;

template <policy::Direction Direction, policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
using default_plan_t = platform_default_plan_t<
    platform::current, Direction, Boundary, PageSize>;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
inline constexpr ProfileStatus profile_status_v =
    platform_plan_t<Platform, Direction, Boundary>::profile_status;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
inline constexpr bool has_paper_default_v =
    profile_status_v<Platform, Direction, Boundary> ==
        ProfileStatus::Specified &&
    platform_plan_t<Platform, Direction, Boundary>::profile_provenance ==
        ProfileProvenance::PaperTable2;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
inline constexpr bool has_default_profile_v =
    profile_status_v<Platform, Direction, Boundary> ==
    ProfileStatus::Specified;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
inline constexpr bool compile_time_selectable_v =
    platform_plan_t<Platform, Direction, Boundary>::compile_time_selectable;

// Inspect a Table 2 row even when its implementation is not registered yet.
template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
[[nodiscard]] consteval auto paper_config() {
    using Plan = platform_plan_t<Platform, Direction, Boundary, PageSize>;
    static_assert(Plan::profile_status == ProfileStatus::Specified,
                  "the paper has no Table 2 default for this platform, "
                  "direction, and boundary");
    static_assert(Plan::profile_provenance == ProfileProvenance::PaperTable2,
                  "the selected profile is not sourced from paper Table 2");
    return Plan{};
}

// Strict selector for a compile-time platform supplied by an extension.
template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
[[nodiscard]] consteval auto platform_default_config() {
    using Plan = platform_default_plan_t<Platform, Direction, Boundary,
                                         PageSize>;
    return Plan{};
}

// Compile-time data-access selector. Platform, direction, boundary, page
// policy, read/write policies, and implementation tags are fixed in the type.
template <policy::Direction Direction, policy::Boundary Boundary,
          binding::PageSize PageSize = binding::PageSize::THP>
[[nodiscard]] consteval auto default_config() {
    using Plan = default_plan_t<Direction, Boundary, PageSize>;
    return Plan{};
}

}  // namespace umsh::defaults
