#include <umsh/diagnostics/doctor.hpp>

#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void expect_contains(const std::string& value, const std::string& needle,
                     const char* message) {
    expect(value.find(needle) != std::string::npos, message);
}

umsh::diagnostics::DoctorReport ready_report() {
    using namespace umsh;
    diagnostics::DoctorReport report;
    report.backend = "intel";
    report.platform = "RAPTOR";
    report.device_index = 2;
    report.initialized = true;
    report.stage = "ready";
    report.runtime_coherency = binding::Coherency::OneWayCC;
    report.binding = binding::BindingInfo{
        .requested = {},
        .effective = {
            .page_size = binding::PageSize::Default,
            .cpu_cache = binding::CpuCachePolicy::WriteBack,
            .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
            .coherency = binding::Coherency::OneWayCC,
        },
        .backing = binding::BackingKind::IntelUserptrUsm,
        .verification = binding::BindingVerification::BackendContract,
        .same_backing = true,
    };
    report.capabilities.push_back({
        .direction = policy::Direction::CpuToGpu,
        .boundary = policy::Boundary::IntraKernel,
        .is_write = false,
        .policy_name = "Bypass",
        .capability = policy::supported(
            "intel.gpu.lsc.load.l1uc_l3uc", "read \"detail\"\\next\tline"),
    });
    report.capabilities.push_back({
        .direction = policy::Direction::GpuToCpu,
        .boundary = policy::Boundary::InterKernel,
        .is_write = true,
        .policy_name = "ThenFlush",
        .capability = policy::unsupported(
            policy::UnsupportedCause::Implementation,
            "missing driver-command flush"),
    });
    return report;
}

void test_ready_report_formats() {
    const auto report = ready_report();
    const auto text = umsh::diagnostics::format_doctor_text(report);
    const auto json = umsh::diagnostics::format_doctor_json(report);

    expect(report.ready(), "ready report is reported as ready");
    expect_contains(text, "backend: intel\n", "text contains backend");
    expect_contains(text, "platform: RAPTOR\n", "text contains platform");
    expect_contains(text, "runtime_coherency: OneWayCC\n",
                    "text contains resolved coherency");
    expect_contains(text, "binding.backing: IntelUserptrUsm\n",
                    "text contains binding kind");
    expect_contains(text, "capabilities: 2\n", "text contains row count");
    expect_contains(text, "capability: read direction=CpuToGpu "
                           "boundary=IntraKernel policy=Bypass support=Supported "
                           "cause=None implementation_id=intel.gpu.lsc.load.l1uc_l3uc",
                    "text contains read row fields");

    expect_contains(json, "\"schema_version\": 1,", "JSON has schema version");
    expect_contains(json, "\"backend\": \"intel\",", "JSON has backend");
    expect_contains(json, "\"runtime_coherency\": \"OneWayCC\",",
                    "JSON has coherency");
    expect_contains(json, "\"backing\": \"IntelUserptrUsm\",",
                    "JSON has backing kind");
    expect_contains(json, "\"role\": \"write\", \"direction\": \"GpuToCpu\"",
                    "JSON has write capability entry");
    expect_contains(json, "read \\\"detail\\\"\\\\next\\tline",
                    "JSON escapes detail characters");
    expect_contains(json, "\"support\": \"Unsupported\"",
                    "JSON has unsupported row");
    expect_contains(json, "\"cause\": \"Implementation\"",
                    "JSON has unsupported cause");
}

void test_failed_report_formats_nulls_and_escapes() {
    umsh::diagnostics::DoctorReport report;
    report.backend = "cuda";
    report.platform = "ORIN";
    report.device_index = 7;
    report.stage = "initialize";
    report.error = "bad \"quote\"\nline\\next";

    expect(!report.ready(), "failed report is not ready");
    const auto text = umsh::diagnostics::format_doctor_text(report);
    const auto json = umsh::diagnostics::format_doctor_json(report);
    expect_contains(text, "initialized: false\n", "text marks init failure");
    expect_contains(text, "stage: initialize\n", "text contains failure stage");
    expect_contains(text, "binding: none\n", "text marks missing binding");
    expect_contains(text, "capabilities: 0\n",
                    "text marks empty capability list");
    expect_contains(text, "line\\\\next", "text escapes control characters");
    expect_contains(json, "\"runtime_coherency\": null",
                    "JSON uses null for missing coherency");
    expect_contains(json, "\"binding\": null", "JSON uses null for no binding");
    expect_contains(json, "bad \\\"quote\\\"\\nline\\\\next",
                    "JSON escapes error text");
    expect_contains(json, "\"capabilities\": [\n  ]",
                    "JSON has an empty capability array");
}

}  // namespace

int main() {
    test_ready_report_formats();
    test_failed_report_formats_nulls_and_escapes();
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: doctor report formatting\n";
    return 0;
}
