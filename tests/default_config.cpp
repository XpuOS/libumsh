#include <type_traits>

#include <umsh/default_config.hpp>

struct TestPlatform {
    static constexpr std::string_view name = "TestPlatform";
};

struct TestCpuWriter
    : umsh::defaults::implementation::WriteDescriptor<
          umsh::policy::WritePolicy::Alone,
          umsh::policy::Mechanism::Native,
          umsh::policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "test.cpu.write.alone";
};

struct TestGpuReader
    : umsh::defaults::implementation::ReadDescriptor<
          umsh::policy::ReadPolicy::Alone,
          umsh::policy::Mechanism::Native,
          umsh::policy::Granularity::Fine> {
    static constexpr bool registered = true;
    static constexpr std::string_view id = "test.gpu.read.alone";
};

template <>
struct umsh::defaults::PlatformDefault<
    TestPlatform,
    umsh::policy::Direction::CpuToGpu,
    umsh::policy::Boundary::IntraKernel> {
    template <umsh::binding::PageSize PageSize>
    using plan = umsh::defaults::StaticTransferPlan<
        TestPlatform,
        umsh::policy::Direction::CpuToGpu,
        umsh::policy::Boundary::IntraKernel,
        TestCpuWriter,
        TestGpuReader,
        PageSize,
        umsh::binding::CpuCachePolicy::WriteBack,
        umsh::binding::GpuCachePolicy::RuntimeDefault,
        umsh::defaults::GpuCacheRequirement::WriteBack,
        umsh::binding::Coherency::OneWayCC,
        umsh::defaults::GpuL1Policy::RuntimeDefault>;
};

namespace {

using namespace umsh;
using namespace umsh::defaults;

template <typename Platform, policy::Direction Direction,
          policy::Boundary Boundary>
using Plan = platform_plan_t<Platform, Direction, Boundary>;

template <typename Platform>
consteval bool has_common_intel_rows() {
    return has_paper_default_v<Platform, policy::Direction::CpuToGpu,
                               policy::Boundary::IO> &&
           has_paper_default_v<Platform, policy::Direction::CpuToGpu,
                               policy::Boundary::InterKernel> &&
           !has_paper_default_v<Platform, policy::Direction::GpuToCpu,
                                policy::Boundary::IO> &&
           has_paper_default_v<Platform, policy::Direction::GpuToCpu,
                               policy::Boundary::InterKernel>;
}

template <typename Platform>
consteval bool has_no_rows() {
    return !has_paper_default_v<Platform, policy::Direction::CpuToGpu,
                                policy::Boundary::IO> &&
           !has_paper_default_v<Platform, policy::Direction::CpuToGpu,
                                policy::Boundary::InterKernel> &&
           !has_paper_default_v<Platform, policy::Direction::CpuToGpu,
                                policy::Boundary::IntraKernel> &&
           !has_paper_default_v<Platform, policy::Direction::GpuToCpu,
                                policy::Boundary::IO> &&
           !has_paper_default_v<Platform, policy::Direction::GpuToCpu,
                                policy::Boundary::InterKernel> &&
           !has_paper_default_v<Platform, policy::Direction::GpuToCpu,
                                policy::Boundary::IntraKernel>;
}

static_assert(has_common_intel_rows<platform::Raptor>());
static_assert(has_common_intel_rows<platform::Arrow>());
static_assert(has_common_intel_rows<platform::Lunar>());
static_assert(has_no_rows<platform::Meteor>());
static_assert(has_no_rows<platform::Spark>());

static_assert(has_default_profile_v<TestPlatform,
                                    policy::Direction::CpuToGpu,
                                    policy::Boundary::IntraKernel>);
static_assert(!has_paper_default_v<TestPlatform,
                                   policy::Direction::CpuToGpu,
                                   policy::Boundary::IntraKernel>);
using ExtensionPlan = platform_default_plan_t<
    TestPlatform,
    policy::Direction::CpuToGpu,
    policy::Boundary::IntraKernel>;
constexpr auto extension_config = platform_default_config<
    TestPlatform,
    policy::Direction::CpuToGpu,
    policy::Boundary::IntraKernel>();
static_assert(ExtensionPlan::profile_provenance ==
              ProfileProvenance::Extension);
static_assert(std::is_same_v<decltype(extension_config), const ExtensionPlan>);

static_assert(profile_status_v<platform::Raptor,
                               policy::Direction::CpuToGpu,
                               policy::Boundary::IntraKernel> ==
              ProfileStatus::NotApplicable);
static_assert(profile_status_v<platform::Raptor,
                               policy::Direction::GpuToCpu,
                               policy::Boundary::IntraKernel> ==
              ProfileStatus::NotApplicable);
static_assert(profile_status_v<platform::Arrow,
                               policy::Direction::GpuToCpu,
                               policy::Boundary::IO> ==
              ProfileStatus::NotSpecified);
static_assert(profile_status_v<platform::Orin,
                               policy::Direction::GpuToCpu,
                               policy::Boundary::IO> ==
              ProfileStatus::NotSpecified);
using IntelIo = Plan<platform::Arrow, policy::Direction::CpuToGpu,
                     policy::Boundary::IO>;
static_assert(IntelIo::writer::policy == policy::WritePolicy::Bypass);
static_assert(IntelIo::writer::mechanism == policy::Mechanism::DMA);
static_assert(IntelIo::reader::policy ==
              policy::ReadPolicy::AfterInvalidate);
static_assert(IntelIo::required_gpu_cache ==
              GpuCacheRequirement::WriteBack);
static_assert(IntelIo::reader::scope == policy::CooperationScope::Auto);
static_assert(IntelIo::data_access_availability ==
              DataAccessAvailability::MissingWriteImplementation);

using IntelInter = Plan<platform::Lunar, policy::Direction::CpuToGpu,
                        policy::Boundary::InterKernel>;
static_assert(IntelInter::writer::policy == policy::WritePolicy::Alone);
static_assert(IntelInter::reader::policy ==
              policy::ReadPolicy::AfterInvalidate);
static_assert(IntelInter::reader::mechanism ==
              policy::Mechanism::DriverCommand);
static_assert(IntelInter::reader::scope == policy::CooperationScope::Auto);
static_assert(IntelInter::data_access_availability ==
              DataAccessAvailability::MissingReadImplementation);

using IntelGpuToCpuInter =
    Plan<platform::Raptor, policy::Direction::GpuToCpu,
         policy::Boundary::InterKernel>;
static_assert(IntelGpuToCpuInter::writer::policy ==
              policy::WritePolicy::ThenFlush);
static_assert(IntelGpuToCpuInter::writer::mechanism ==
              policy::Mechanism::DriverCommand);
static_assert(IntelGpuToCpuInter::reader::policy ==
              policy::ReadPolicy::Alone);
static_assert(IntelGpuToCpuInter::writer::scope ==
              policy::CooperationScope::Auto);
static_assert(IntelGpuToCpuInter::data_access_availability ==
              DataAccessAvailability::MissingWriteImplementation);

using ArrowCpuToGpuInter = Plan<platform::Arrow, policy::Direction::CpuToGpu,
                               policy::Boundary::InterKernel>;
static_assert(ArrowCpuToGpuInter::writer::policy == policy::WritePolicy::ThenFlush);
static_assert(ArrowCpuToGpuInter::writer::id == "intel.cpu.clflushopt.flush.fine");
static_assert(ArrowCpuToGpuInter::reader::policy == policy::ReadPolicy::AfterInvalidate);
static_assert(ArrowCpuToGpuInter::reader::mechanism == policy::Mechanism::DriverCommand);
static_assert(ArrowCpuToGpuInter::data_access_availability ==
              DataAccessAvailability::MissingReadImplementation);

using ArrowCpuToGpu = Plan<platform::Arrow,
                           policy::Direction::CpuToGpu,
                           policy::Boundary::IntraKernel>;
static_assert(ArrowCpuToGpu::writer::policy == policy::WritePolicy::Alone);
static_assert(ArrowCpuToGpu::reader::policy == policy::ReadPolicy::Bypass);
static_assert(ArrowCpuToGpu::bind_options.cpu_cache ==
              binding::CpuCachePolicy::WriteBack);
static_assert(ArrowCpuToGpu::required_gpu_cache ==
              GpuCacheRequirement::WriteBack);
static_assert(ArrowCpuToGpu::bind_options.coherency ==
              binding::Coherency::OneWayCC);
static_assert(ArrowCpuToGpu::compile_time_selectable);
static_assert(ArrowCpuToGpu::profile_provenance ==
              ProfileProvenance::PaperTable2);
static_assert(std::is_same_v<ArrowCpuToGpu::validation_protocol,
                             validation::IntelIntraKernelHandshake>);
static_assert(ArrowCpuToGpu::validation_protocol_recorded);

using ArrowGpuToCpu = Plan<platform::Arrow,
                           policy::Direction::GpuToCpu,
                           policy::Boundary::IntraKernel>;
static_assert(ArrowGpuToCpu::writer::policy == policy::WritePolicy::Bypass);
static_assert(ArrowGpuToCpu::reader::policy ==
              policy::ReadPolicy::AfterInvalidate);
static_assert(ArrowGpuToCpu::bind_options.coherency ==
              binding::Coherency::NoCC);
static_assert(ArrowGpuToCpu::data_access_availability ==
              DataAccessAvailability::MissingBinding);

using LunarGpuToCpu = Plan<platform::Lunar,
                           policy::Direction::GpuToCpu,
                           policy::Boundary::IntraKernel>;
static_assert(LunarGpuToCpu::writer::policy == policy::WritePolicy::Bypass);
static_assert(LunarGpuToCpu::reader::policy == policy::ReadPolicy::Alone);
static_assert(LunarGpuToCpu::compile_time_selectable);

using OrinCpuToGpu = Plan<platform::Orin,
                          policy::Direction::CpuToGpu,
                          policy::Boundary::IntraKernel>;
static_assert(OrinCpuToGpu::writer::policy == policy::WritePolicy::Alone);
static_assert(OrinCpuToGpu::reader::policy == policy::ReadPolicy::Alone);
static_assert(OrinCpuToGpu::required_gpu_cache ==
              GpuCacheRequirement::Uncached);
static_assert(OrinCpuToGpu::gpu_l1_policy == GpuL1Policy::BypassL1);
static_assert(OrinCpuToGpu::bind_options.coherency ==
              binding::Coherency::OneWayCC);
static_assert(OrinCpuToGpu::data_access_availability ==
              DataAccessAvailability::MissingReadImplementation);
static_assert(std::is_same_v<OrinCpuToGpu::validation_protocol,
                             validation::CudaIntraKernelHandshake>);
static_assert(OrinCpuToGpu::validation_protocol_recorded);

using OrinIo = Plan<platform::Orin, policy::Direction::CpuToGpu,
                    policy::Boundary::IO>;
static_assert(OrinIo::writer::policy == policy::WritePolicy::Bypass);
static_assert(OrinIo::writer::mechanism == policy::Mechanism::DMA);
static_assert(OrinIo::reader::policy == policy::ReadPolicy::Alone);
static_assert(OrinIo::data_access_availability ==
              DataAccessAvailability::MissingWriteImplementation);

using OrinGpuToCpu = Plan<platform::Orin,
                          policy::Direction::GpuToCpu,
                          policy::Boundary::InterKernel>;
static_assert(OrinGpuToCpu::writer::policy == policy::WritePolicy::Alone);
static_assert(OrinGpuToCpu::reader::policy == policy::ReadPolicy::Alone);
static_assert(OrinGpuToCpu::gpu_l1_policy == GpuL1Policy::RuntimeDefault);
static_assert(OrinGpuToCpu::required_gpu_cache ==
              GpuCacheRequirement::Uncached);
static_assert(OrinGpuToCpu::bind_options.cpu_cache ==
              binding::CpuCachePolicy::WriteBack);
static_assert(OrinGpuToCpu::compile_time_selectable);
static_assert(std::is_same_v<
              OrinGpuToCpu::validation_protocol,
              validation::Unrecorded<policy::Boundary::InterKernel>>);

using OrinCpuToGpuInter =
    Plan<platform::Orin, policy::Direction::CpuToGpu,
         policy::Boundary::InterKernel>;
static_assert(OrinCpuToGpuInter::writer::policy ==
              policy::WritePolicy::Alone);
static_assert(OrinCpuToGpuInter::reader::policy == policy::ReadPolicy::Alone);
static_assert(OrinCpuToGpuInter::gpu_l1_policy == GpuL1Policy::BypassL1);

using OrinGpuToCpuIntra =
    Plan<platform::Orin, policy::Direction::GpuToCpu,
         policy::Boundary::IntraKernel>;
static_assert(OrinGpuToCpuIntra::writer::policy ==
              policy::WritePolicy::Alone);
static_assert(OrinGpuToCpuIntra::reader::policy == policy::ReadPolicy::Alone);
static_assert(std::is_same_v<
              OrinGpuToCpuIntra::validation_protocol,
              validation::CudaIntraKernelHandshake>);

static_assert(has_paper_default_v<platform::Orin,
                                  policy::Direction::CpuToGpu,
                                  policy::Boundary::IO>);
static_assert(has_paper_default_v<platform::Orin,
                                  policy::Direction::CpuToGpu,
                                  policy::Boundary::InterKernel>);
static_assert(has_paper_default_v<platform::Orin,
                                  policy::Direction::CpuToGpu,
                                  policy::Boundary::IntraKernel>);
static_assert(!has_paper_default_v<platform::Orin,
                                   policy::Direction::GpuToCpu,
                                   policy::Boundary::IO>);
static_assert(has_paper_default_v<platform::Orin,
                                  policy::Direction::GpuToCpu,
                                  policy::Boundary::InterKernel>);
static_assert(has_paper_default_v<platform::Orin,
                                  policy::Direction::GpuToCpu,
                                  policy::Boundary::IntraKernel>);

using DefaultPage = Plan<platform::Lunar,
                         policy::Direction::CpuToGpu,
                         policy::Boundary::IntraKernel>;
using FourKiB = platform_plan_t<platform::Lunar,
                                policy::Direction::CpuToGpu,
                                policy::Boundary::IntraKernel,
                                binding::PageSize::Default>;
static_assert(DefaultPage::bind_options.page_size == binding::PageSize::THP);
static_assert(FourKiB::bind_options.page_size == binding::PageSize::Default);

#if defined(__UMSH_PLATFORM_ARROW) || defined(__UMSH_PLATFORM_LUNAR)
using CurrentCpuToGpu = default_plan_t<policy::Direction::CpuToGpu,
                                       policy::Boundary::IntraKernel>;
constexpr auto current_cpu_to_gpu =
    default_config<policy::Direction::CpuToGpu,
                   policy::Boundary::IntraKernel>();
static_assert(std::is_same_v<decltype(current_cpu_to_gpu),
                             const CurrentCpuToGpu>);
#elif defined(__UMSH_PLATFORM_ORIN)
using CurrentGpuToCpu = default_plan_t<policy::Direction::GpuToCpu,
                                       policy::Boundary::IntraKernel>;
constexpr auto current_gpu_to_cpu =
    default_config<policy::Direction::GpuToCpu,
                   policy::Boundary::IntraKernel>();
static_assert(std::is_same_v<decltype(current_gpu_to_cpu),
                             const CurrentGpuToCpu>);
#endif

}  // namespace

int main() {
    const auto write = ArrowCpuToGpu::make_write_options();
    const auto read = ArrowCpuToGpu::make_read_options();
    return write.implementation.exact == ArrowCpuToGpu::writer::id &&
                   read.implementation.exact == ArrowCpuToGpu::reader::id
               ? 0
               : 1;
}
