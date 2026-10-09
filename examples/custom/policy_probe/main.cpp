#include <cstdlib>
#include <iostream>
#include <string>

#include <umsh/core/core.hpp>
#include <umsh/policy.hpp>

namespace {

static_assert(!umsh::core::PlatformCore::template static_read_policy_possible<
              umsh::policy::Direction::GpuToCpu,
              umsh::policy::ReadPolicy::Bypass>);
static_assert(!umsh::core::PlatformCore::template static_write_policy_possible<
              umsh::policy::Direction::CpuToGpu,
              umsh::policy::WritePolicy::Bypass>);

#if defined(__UMSH_BACKEND_CUDA)
static_assert(!umsh::core::PlatformCore::template static_read_policy_possible<
              umsh::policy::Direction::CpuToGpu,
              umsh::policy::ReadPolicy::Bypass>);
static_assert(!umsh::core::PlatformCore::template static_write_policy_possible<
              umsh::policy::Direction::GpuToCpu,
              umsh::policy::WritePolicy::Bypass>);
#elif defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
static_assert(umsh::core::PlatformCore::template static_read_policy_possible<
              umsh::policy::Direction::CpuToGpu,
              umsh::policy::ReadPolicy::Bypass>);
static_assert(umsh::core::PlatformCore::template static_write_policy_possible<
              umsh::policy::Direction::GpuToCpu,
              umsh::policy::WritePolicy::Bypass>);
#elif defined(__UMSH_GPU_INTEL_RPL)
static_assert(!umsh::core::PlatformCore::template static_read_policy_possible<
              umsh::policy::Direction::CpuToGpu,
              umsh::policy::ReadPolicy::Bypass>);
static_assert(!umsh::core::PlatformCore::template static_write_policy_possible<
              umsh::policy::Direction::GpuToCpu,
              umsh::policy::WritePolicy::Bypass>);
#endif

void print_capability(const char* kind, const std::string& policy_name,
                      const umsh::policy::CapabilityQuery& query,
                      const umsh::policy::PolicyCapability& capability) {
    std::cout << "CAPABILITY"
              << " kind=" << kind
              << " direction="
              << umsh::policy::get_direction_name(query.direction)
              << " boundary="
              << umsh::policy::get_boundary_name(query.boundary)
              << " policy=" << policy_name
              << " support="
              << umsh::policy::get_support_level_name(capability.support)
              << " implementation_id="
              << (capability.implementation_id.empty()
                      ? "none"
                      : capability.implementation_id)
              << " detail=";
    for (const char character : capability.detail) {
        std::cout << (character == ' ' ? '_' : character);
    }
    std::cout << '\n';
}

}  // namespace

int main() {
    auto core_result = umsh::core::create_core();
    if (!core_result) {
        std::cerr << "PROBE status=FAIL stage=create error="
                  << core_result.error().message() << '\n';
        return EXIT_FAILURE;
    }
    auto core = std::move(*core_result);

    if (auto initialized = core->initialize(0); !initialized) {
        std::cerr << "PROBE status=FAIL stage=initialize error="
                  << initialized.error().message() << '\n';
        return EXIT_FAILURE;
    }

    auto coherency = core->runtime_default_coherency();
    if (!coherency) {
        std::cerr << "PROBE status=FAIL stage=runtime_coherency error="
                  << coherency.error().message() << '\n';
        return EXIT_FAILURE;
    }

    const umsh::binding::BindOptions bind_options{
        .page_size = umsh::binding::PageSize::Default,
        .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
        .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
        .coherency = umsh::binding::Coherency::RuntimeDefault,
    };
    auto memory_result = core->bind(4096, bind_options);
    if (!memory_result) {
        std::cerr << "PROBE status=FAIL stage=bind error="
                  << memory_result.error().message() << '\n';
        return EXIT_FAILURE;
    }
    auto memory = std::move(*memory_result);
    const auto& info = core->binding_info(memory);
    if (info.requested.coherency !=
            umsh::binding::Coherency::RuntimeDefault ||
        info.effective.coherency != *coherency) {
        std::cerr << "PROBE status=FAIL stage=runtime_coherency_resolution\n";
        return EXIT_FAILURE;
    }
    std::cout << "BINDING status=PASS"
              << " backing="
              << umsh::binding::get_backing_kind_name(info.backing)
              << " same_backing=" << (info.same_backing ? 1 : 0)
              << " verification="
              << umsh::binding::get_binding_verification_name(
                     info.verification)
              << " cpu_cache="
              << umsh::binding::get_cpu_cache_policy_name(
                     info.effective.cpu_cache)
              << " gpu_cache="
              << umsh::binding::get_gpu_cache_policy_name(
                     info.effective.gpu_cache)
              << " coherency="
              << umsh::binding::get_coherency_name(info.effective.coherency)
              << '\n';

    auto impossible_binding = info.effective;
    impossible_binding.coherency = umsh::binding::Coherency::NoCC;
    const umsh::policy::CapabilityQuery impossible_query{
        .binding = impossible_binding,
        .backing = info.backing,
        .same_backing = info.same_backing,
        .direction = umsh::policy::Direction::CpuToGpu,
        .boundary = umsh::policy::Boundary::IntraKernel,
    };
    const auto impossible_capability = core->query_read_policy(
        impossible_query,
        umsh::policy::ReadOptions{.policy =
                                      umsh::policy::ReadPolicy::Alone});
    if (impossible_capability.unsupported_cause !=
        umsh::policy::UnsupportedCause::Binding) {
        std::cerr << "PROBE status=FAIL stage=impossible_binding_query\n";
        return EXIT_FAILURE;
    }
    auto reference_query = impossible_query;
    reference_query.binding = info.effective;
    reference_query.same_backing = false;
    const auto reference_capability = core->query_read_policy(
        reference_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::Alone});
    if (reference_capability.unsupported_cause !=
        umsh::policy::UnsupportedCause::Binding) {
        std::cerr << "PROBE status=FAIL stage=reference_backing_query\n";
        return EXIT_FAILURE;
    }

    auto cpu_writer_query = impossible_query;
    cpu_writer_query.binding = info.effective;
    const auto cpu_write_bypass = core->query_write_policy(
        cpu_writer_query,
        umsh::policy::WriteOptions{
            .policy = umsh::policy::WritePolicy::Bypass});
    if (cpu_write_bypass.is_available() ||
        cpu_write_bypass.unsupported_cause !=
            umsh::policy::UnsupportedCause::Implementation) {
        std::cerr << "PROBE status=FAIL stage=cpu_write_bypass_query\n";
        return EXIT_FAILURE;
    }

    auto cpu_reader_query = impossible_query;
    cpu_reader_query.binding = info.effective;
    cpu_reader_query.direction = umsh::policy::Direction::GpuToCpu;
    const auto cpu_read_bypass = core->query_read_policy(
        cpu_reader_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::Bypass});
    if (cpu_read_bypass.is_available() ||
        cpu_read_bypass.unsupported_cause !=
            umsh::policy::UnsupportedCause::Implementation) {
        std::cerr << "PROBE status=FAIL stage=cpu_read_bypass_query\n";
        return EXIT_FAILURE;
    }

#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
    const umsh::policy::CapabilityQuery experimental_query{
        .binding = info.effective,
        .backing = info.backing,
        .same_backing = info.same_backing,
        .direction = umsh::policy::Direction::CpuToGpu,
        .boundary = umsh::policy::Boundary::IntraKernel,
    };
    const auto automatic_experimental = core->resolve_read_policy(
        experimental_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::AfterInvalidate});
    if (automatic_experimental ||
        automatic_experimental.error() !=
            umsh::make_error_code(umsh::Error::UnsupportedImplementation)) {
        std::cerr << "PROBE status=FAIL stage=experimental_auto_query\n";
        return EXIT_FAILURE;
    }
    const auto explicit_experimental = core->resolve_read_policy(
        experimental_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::AfterInvalidate,
            .implementation = {
                .mechanism = umsh::policy::Mechanism::Instruction,
                .granularity = umsh::policy::Granularity::Coarse,
                .scope = umsh::policy::CooperationScope::Thread,
            },
        });
    if (!explicit_experimental ||
        explicit_experimental->support !=
            umsh::policy::SupportLevel::Experimental) {
        std::cerr << "PROBE status=FAIL stage=experimental_explicit_query\n";
        return EXIT_FAILURE;
    }

    const auto exact_block_experimental = core->resolve_read_policy(
        experimental_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::AfterInvalidate,
            .implementation = {
                .exact = "intel.gpu.lsc.invalidate.block",
            },
        });
    if (!exact_block_experimental ||
        exact_block_experimental->support !=
            umsh::policy::SupportLevel::Experimental ||
        exact_block_experimental->implementation_id !=
            "intel.gpu.lsc.invalidate.block") {
        std::cerr << "PROBE status=FAIL stage=experimental_exact_block_query\n";
        return EXIT_FAILURE;
    }

    const umsh::policy::CapabilityQuery intel_cpu_reader_query{
        .binding = info.effective,
        .backing = info.backing,
        .same_backing = info.same_backing,
        .direction = umsh::policy::Direction::GpuToCpu,
        .boundary = umsh::policy::Boundary::IntraKernel,
    };
    const auto driver_invalidate = core->query_read_policy(
        intel_cpu_reader_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::AfterInvalidate,
            .implementation = {
                .mechanism = umsh::policy::Mechanism::DriverCommand,
            },
        });
    if (driver_invalidate.is_available() &&
        driver_invalidate.implementation_id !=
            "intel.cpu.wbinvd.invalidate.coarse") {
        std::cerr << "PROBE status=FAIL stage=driver_mechanism_query\n";
        return EXIT_FAILURE;
    }

    const auto conflicting_choice = core->query_read_policy(
        experimental_query,
        umsh::policy::ReadOptions{
            .policy = umsh::policy::ReadPolicy::AfterInvalidate,
            .implementation = {
                .mechanism = umsh::policy::Mechanism::DriverCommand,
                .exact = "intel.gpu.lsc.invalidate.block",
            },
        });
    if (conflicting_choice.is_available() ||
        conflicting_choice.unsupported_cause !=
            umsh::policy::UnsupportedCause::Implementation) {
        std::cerr << "PROBE status=FAIL stage=conflicting_choice_query\n";
        return EXIT_FAILURE;
    }
#endif

    constexpr umsh::policy::Direction directions[] = {
        umsh::policy::Direction::CpuToGpu,
        umsh::policy::Direction::GpuToCpu,
    };
    constexpr umsh::policy::Boundary boundaries[] = {
        umsh::policy::Boundary::IO,
        umsh::policy::Boundary::IntraKernel,
        umsh::policy::Boundary::InterKernel,
    };
    constexpr umsh::policy::ReadPolicy read_policies[] = {
        umsh::policy::ReadPolicy::Alone,
        umsh::policy::ReadPolicy::AfterInvalidate,
        umsh::policy::ReadPolicy::Bypass,
    };
    constexpr umsh::policy::WritePolicy write_policies[] = {
        umsh::policy::WritePolicy::Alone,
        umsh::policy::WritePolicy::ThenFlush,
        umsh::policy::WritePolicy::Bypass,
    };

    for (const auto direction : directions) {
        for (const auto boundary : boundaries) {
            const umsh::policy::CapabilityQuery query{
                .binding = info.effective,
                .backing = info.backing,
                .same_backing = info.same_backing,
                .direction = direction,
                .boundary = boundary,
            };
            for (const auto read_policy : read_policies) {
                const umsh::policy::ReadOptions options{.policy = read_policy};
                print_capability(
                    "read", umsh::policy::get_read_policy_name(read_policy),
                    query, core->query_read_policy(query, options));
            }
            for (const auto write_policy : write_policies) {
                const umsh::policy::WriteOptions options{.policy = write_policy};
                print_capability(
                    "write", umsh::policy::get_write_policy_name(write_policy),
                    query, core->query_write_policy(query, options));
            }
        }
    }

    if (auto unbound = core->unbind(memory); !unbound) {
        std::cerr << "PROBE status=FAIL stage=unbind error="
                  << unbound.error().message() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "PROBE status=PASS\n";
    return EXIT_SUCCESS;
}
