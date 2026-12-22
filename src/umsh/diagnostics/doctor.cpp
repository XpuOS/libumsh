#include <umsh/diagnostics/doctor.hpp>

#include <umsh/core/core.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace umsh::diagnostics {

namespace {

std::string compiled_platform() {
#if defined(__UMSH_PLATFORM_RAPTOR)
    return "RAPTOR";
#elif defined(__UMSH_PLATFORM_ARROW)
    return "ARROW";
#elif defined(__UMSH_PLATFORM_LUNAR)
    return "LUNAR";
#elif defined(__UMSH_PLATFORM_METEOR)
    return "METEOR";
#elif defined(__UMSH_PLATFORM_ORIN)
    return "ORIN";
#elif defined(__UMSH_PLATFORM_SPARK)
    return "SPARK";
#else
    return "UNKNOWN";
#endif
}

std::string compiled_backend() {
#if defined(__UMSH_BACKEND_INTEL)
    return "intel";
#elif defined(__UMSH_BACKEND_CUDA)
    return "cuda";
#elif defined(__UMSH_BACKEND_ROCM)
    return "rocm";
#else
    return "unknown";
#endif
}

std::string_view unsupported_cause_name(policy::UnsupportedCause cause) {
    switch (cause) {
        case policy::UnsupportedCause::None:
            return "None";
        case policy::UnsupportedCause::Binding:
            return "Binding";
        case policy::UnsupportedCause::Policy:
            return "Policy";
        case policy::UnsupportedCause::Implementation:
            return "Implementation";
        default:
            return "Unknown";
    }
}

std::string json_quote(std::string_view value) {
    std::string output;
    output.reserve(value.size() + 2);
    output.push_back('"');
    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char character : value) {
        switch (character) {
            case '"':
                output += "\\\"";
                break;
            case '\\':
                output += "\\\\";
                break;
            case '\b':
                output += "\\b";
                break;
            case '\f':
                output += "\\f";
                break;
            case '\n':
                output += "\\n";
                break;
            case '\r':
                output += "\\r";
                break;
            case '\t':
                output += "\\t";
                break;
            default:
                if (character < 0x20) {
                    output += "\\u00";
                    output.push_back(hex[character >> 4]);
                    output.push_back(hex[character & 0x0f]);
                } else {
                    output.push_back(static_cast<char>(character));
                }
        }
    }
    output.push_back('"');
    return output;
}

void append_bind_options_json(std::string& output,
                              const binding::BindOptions& options) {
    output += "{\"page_size\": ";
    output += json_quote(binding::get_page_size_name(options.page_size));
    output += ", \"cpu_cache\": ";
    output += json_quote(binding::get_cpu_cache_policy_name(options.cpu_cache));
    output += ", \"gpu_cache\": ";
    output += json_quote(binding::get_gpu_cache_policy_name(options.gpu_cache));
    output += ", \"coherency\": ";
    output += json_quote(binding::get_coherency_name(options.coherency));
    output += "}";
}

}  // namespace

DoctorReport run_doctor(const DoctorOptions& options) {
    DoctorReport report;
    report.backend = compiled_backend();
    report.platform = compiled_platform();
    report.device_index = options.device_index;

    report.stage = "create_core";
    auto core_result = core::create_core();
    if (!core_result) {
        report.error = core_result.error().message();
        return report;
    }
    auto& core = *core_result;

    report.stage = "initialize";
    auto initialized = core->initialize(options.device_index);
    if (!initialized) {
        report.error = initialized.error().message();
        return report;
    }
    report.initialized = true;

    report.stage = "runtime_coherency";
    auto coherency = core->runtime_default_coherency();
    if (!coherency) {
        report.error = coherency.error().message();
        return report;
    }
    report.runtime_coherency = *coherency;

    report.stage = "bind";
    auto memory = core->bind(options.probe_size, options.requested);
    if (!memory) {
        report.error = memory.error().message();
        return report;
    }
    report.binding = core->binding_info(*memory);
    const auto& effective = report.binding->effective;

    constexpr std::array directions{
        policy::Direction::CpuToGpu,
        policy::Direction::GpuToCpu,
    };
    constexpr std::array boundaries{
        policy::Boundary::IO,
        policy::Boundary::IntraKernel,
        policy::Boundary::InterKernel,
    };
    constexpr std::array read_policies{
        policy::ReadPolicy::Alone,
        policy::ReadPolicy::AfterInvalidate,
        policy::ReadPolicy::Bypass,
    };
    constexpr std::array write_policies{
        policy::WritePolicy::Alone,
        policy::WritePolicy::ThenFlush,
        policy::WritePolicy::Bypass,
    };

    for (const auto direction : directions) {
        for (const auto boundary : boundaries) {
            const policy::CapabilityQuery query{
                .binding = effective,
                .backing = report.binding->backing,
                .same_backing = report.binding->same_backing,
                .direction = direction,
                .boundary = boundary,
            };
            for (const auto read_policy : read_policies) {
                report.capabilities.push_back({
                    .direction = direction,
                    .boundary = boundary,
                    .is_write = false,
                    .policy_name = policy::get_read_policy_name(read_policy),
                    .capability = core->query_read_policy(
                        query, policy::ReadOptions{.policy = read_policy}),
                });
            }
            for (const auto write_policy : write_policies) {
                report.capabilities.push_back({
                    .direction = direction,
                    .boundary = boundary,
                    .is_write = true,
                    .policy_name = policy::get_write_policy_name(write_policy),
                    .capability = core->query_write_policy(
                        query, policy::WriteOptions{.policy = write_policy}),
                });
            }
        }
    }

    report.stage = "unbind";
    auto unbound = core->unbind(*memory);
    if (!unbound) {
        report.error = unbound.error().message();
        return report;
    }
    report.stage = "ready";
    return report;
}

std::string format_doctor_text(const DoctorReport& report) {
    std::string output;
    output += "umsh doctor\n";
    output += "schema_version: " +
              std::to_string(doctor_report_schema_version) + "\n";
    output += "backend: " + report.backend + "\n";
    output += "platform: " + report.platform + "\n";
    output += "device_index: " + std::to_string(report.device_index) + "\n";
    output += "initialized: ";
    output += report.initialized ? "true" : "false";
    output += "\nstage: " + report.stage + "\n";
    output += "error: " + json_quote(report.error) + "\n";
    if (report.runtime_coherency) {
        output += "runtime_coherency: " +
                  binding::get_coherency_name(*report.runtime_coherency) + "\n";
    } else {
        output += "runtime_coherency: unknown\n";
    }
    if (report.binding) {
        output += "binding.backing: " +
                  binding::get_backing_kind_name(report.binding->backing) + "\n";
        output += "binding.verification: " +
                  binding::get_binding_verification_name(
                      report.binding->verification) +
                  "\n";
        output += "binding.same_backing: ";
        output += report.binding->same_backing ? "true" : "false";
        output += "\n";
        output += "binding.requested: " +
                  json_quote(
                      "page_size=" +
                      binding::get_page_size_name(
                          report.binding->requested.page_size) +
                      ", cpu_cache=" +
                      binding::get_cpu_cache_policy_name(
                          report.binding->requested.cpu_cache) +
                      ", gpu_cache=" +
                      binding::get_gpu_cache_policy_name(
                          report.binding->requested.gpu_cache) +
                      ", coherency=" +
                      binding::get_coherency_name(
                          report.binding->requested.coherency)) +
                  "\n";
        output += "binding.effective: " +
                  json_quote(
                      "page_size=" +
                      binding::get_page_size_name(
                          report.binding->effective.page_size) +
                      ", cpu_cache=" +
                      binding::get_cpu_cache_policy_name(
                          report.binding->effective.cpu_cache) +
                      ", gpu_cache=" +
                      binding::get_gpu_cache_policy_name(
                          report.binding->effective.gpu_cache) +
                      ", coherency=" +
                      binding::get_coherency_name(
                          report.binding->effective.coherency)) +
                  "\n";
    } else {
        output += "binding: none\n";
    }
    output += "capabilities: " + std::to_string(report.capabilities.size()) +
              "\n";
    for (const auto& entry : report.capabilities) {
        output += "capability: ";
        output += entry.is_write ? "write" : "read";
        output += " direction=" + policy::get_direction_name(entry.direction);
        output += " boundary=" + policy::get_boundary_name(entry.boundary);
        output += " policy=" + entry.policy_name;
        output += " support=" +
                  policy::get_support_level_name(entry.capability.support);
        output += " cause=" +
                  std::string(unsupported_cause_name(
                      entry.capability.unsupported_cause));
        output += " implementation_id=" +
                  (entry.capability.implementation_id.empty()
                       ? std::string("none")
                       : entry.capability.implementation_id);
        output += " detail=" + json_quote(entry.capability.detail) + "\n";
    }
    return output;
}

std::string format_doctor_json(const DoctorReport& report) {
    std::string output;
    output += "{\n";
    output += "  \"schema_version\": " +
              std::to_string(doctor_report_schema_version) + ",\n";
    output += "  \"backend\": " + json_quote(report.backend) + ",\n";
    output += "  \"platform\": " + json_quote(report.platform) + ",\n";
    output += "  \"device_index\": " + std::to_string(report.device_index) +
              ",\n";
    output += "  \"initialized\": ";
    output += report.initialized ? "true" : "false";
    output += ",\n";
    output += "  \"stage\": " + json_quote(report.stage) + ",\n";
    output += "  \"error\": " + json_quote(report.error) + ",\n";
    if (report.runtime_coherency) {
        output += "  \"runtime_coherency\": " +
                  json_quote(binding::get_coherency_name(
                      *report.runtime_coherency)) +
                  ",\n";
    } else {
        output += "  \"runtime_coherency\": null,\n";
    }
    if (report.binding) {
        output += "  \"binding\": {\n";
        output += "    \"backing\": " +
                  json_quote(
                      binding::get_backing_kind_name(report.binding->backing)) +
                  ",\n";
        output += "    \"verification\": " +
                  json_quote(binding::get_binding_verification_name(
                      report.binding->verification)) +
                  ",\n";
        output += "    \"same_backing\": ";
        output += report.binding->same_backing ? "true" : "false";
        output += ",\n";
        output += "    \"requested\": ";
        append_bind_options_json(output, report.binding->requested);
        output += ",\n";
        output += "    \"effective\": ";
        append_bind_options_json(output, report.binding->effective);
        output += "\n  },\n";
    } else {
        output += "  \"binding\": null,\n";
    }
    output += "  \"capabilities\": [\n";
    for (std::size_t i = 0; i < report.capabilities.size(); ++i) {
        const auto& entry = report.capabilities[i];
        output += "    {";
        output += "\"role\": ";
        output += entry.is_write ? "\"write\"" : "\"read\"";
        output += ", \"direction\": ";
        output += json_quote(policy::get_direction_name(entry.direction));
        output += ", \"boundary\": ";
        output += json_quote(policy::get_boundary_name(entry.boundary));
        output += ", \"policy\": " + json_quote(entry.policy_name);
        output += ", \"support\": ";
        output += json_quote(
            policy::get_support_level_name(entry.capability.support));
        output += ", \"cause\": ";
        output += json_quote(unsupported_cause_name(
            entry.capability.unsupported_cause));
        output += ", \"implementation_id\": ";
        output += json_quote(entry.capability.implementation_id);
        output += ", \"detail\": ";
        output += json_quote(entry.capability.detail);
        output += "}";
        if (i + 1 != report.capabilities.size()) output += ",";
        output += "\n";
    }
    output += "  ]\n}\n";
    return output;
}

}  // namespace umsh::diagnostics
