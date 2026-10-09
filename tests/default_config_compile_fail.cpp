#if UMSH_COMPILE_FAIL_CASE == 2
#define __UMSH_PLATFORM_RAPTOR
#elif UMSH_COMPILE_FAIL_CASE == 3
#define __UMSH_PLATFORM_LUNAR
#elif UMSH_COMPILE_FAIL_CASE == 4
#define __UMSH_PLATFORM_ARROW
#define __UMSH_PLATFORM_LUNAR
#elif UMSH_COMPILE_FAIL_CASE == 6
#define __UMSH_PLATFORM_ARROW
#elif UMSH_COMPILE_FAIL_CASE == 7 || UMSH_COMPILE_FAIL_CASE == 8
#define __UMSH_PLATFORM_LUNAR
#endif

#include <umsh/default_config.hpp>

#if UMSH_COMPILE_FAIL_CASE == 1
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel>;
#elif UMSH_COMPILE_FAIL_CASE == 2
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel>;
#elif UMSH_COMPILE_FAIL_CASE == 3
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::InterKernel>;
#elif UMSH_COMPILE_FAIL_CASE == 4
using MustFail = int;
#elif UMSH_COMPILE_FAIL_CASE == 5
struct MyPlatform {
    static constexpr std::string_view name = "MyPlatform";
};

template <>
struct umsh::defaults::PlatformDefault<
    MyPlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel> {
    template <umsh::binding::PageSize>
    using plan = umsh::defaults::UnavailablePlan<
        MyPlatform,
        umsh::policy::Direction::GpuToCpu,
        umsh::policy::Boundary::IO,
        umsh::defaults::ProfileStatus::NotSpecified>;
};

using MustFail = umsh::defaults::platform_plan_t<
    MyPlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel>;
#elif UMSH_COMPILE_FAIL_CASE == 6
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::GpuToCpu,
    umsh::policy::Boundary::IntraKernel>;
#elif UMSH_COMPILE_FAIL_CASE == 7
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IO>;
#elif UMSH_COMPILE_FAIL_CASE == 8
using MustFail = umsh::defaults::default_plan_t<
    umsh::policy::Direction::GpuToCpu,
    umsh::policy::Boundary::IO>;
#elif UMSH_COMPILE_FAIL_CASE == 9
struct ExtensionPlatform {
    static constexpr std::string_view name = "ExtensionPlatform";
};

template <>
struct umsh::defaults::PlatformDefault<
    ExtensionPlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel> {
    template <umsh::binding::PageSize PageSize>
    using plan = umsh::defaults::StaticTransferPlan<
        ExtensionPlatform,
        umsh::policy::Direction::CpuToGpu,
        umsh::policy::Boundary::IntraKernel,
        umsh::defaults::implementation::IntelCpuWriteAlone,
        umsh::defaults::implementation::IntelGpuLscReadBypass,
        PageSize,
        umsh::binding::CpuCachePolicy::WriteBack,
        umsh::binding::GpuCachePolicy::RuntimeDefault,
        umsh::defaults::GpuCacheRequirement::WriteBack,
        umsh::binding::Coherency::OneWayCC,
        umsh::defaults::GpuL1Policy::RuntimeDefault>;
};

using MustFail = decltype(umsh::defaults::paper_config<
                          ExtensionPlatform,
                          umsh::policy::Direction::CpuToGpu,
                          umsh::policy::Boundary::IntraKernel>());
#elif UMSH_COMPILE_FAIL_CASE == 10
struct FakePlatform {
    static constexpr std::string_view name = "FakePlatform";
};

struct FakePlan {
    using platform_type = FakePlatform;
    static constexpr auto profile_status =
        umsh::defaults::ProfileStatus::Specified;
    static constexpr auto profile_provenance =
        umsh::defaults::ProfileProvenance::Extension;
    static constexpr auto direction = umsh::policy::Direction::CpuToGpu;
    static constexpr auto boundary = umsh::policy::Boundary::IntraKernel;
};

template <>
struct umsh::defaults::PlatformDefault<
    FakePlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel> {
    template <umsh::binding::PageSize>
    using plan = FakePlan;
};

using MustFail = umsh::defaults::platform_plan_t<
    FakePlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel>;
#else
#error "unknown UMSH_COMPILE_FAIL_CASE"
#endif

static_assert(sizeof(MustFail) > 0);
