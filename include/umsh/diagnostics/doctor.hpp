#pragma once

#include <umsh/policy.hpp>
#include <umsh/types.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace umsh::diagnostics {

inline constexpr int doctor_report_schema_version = 1;

struct DoctorOptions {
    int device_index = 0;
    std::size_t probe_size = 4096;
    binding::BindOptions requested{};
};

struct DoctorCapability {
    policy::Direction direction = policy::Direction::CpuToGpu;
    policy::Boundary boundary = policy::Boundary::IO;
    bool is_write = false;
    std::string policy_name;
    policy::PolicyCapability capability;
};

/**
 * @brief Structured result of one diagnostic run
 *
 * stage is the first stage that failed, or "ready" when initialization,
 * binding, and capability enumeration all completed. reader/writer rows are
 * registry capabilities, not proof that a complete transfer protocol is valid.
 */
struct DoctorReport {
    std::string backend;
    std::string platform;
    int device_index = 0;
    bool initialized = false;
    std::string stage = "not_run";
    std::string error;
    std::optional<binding::Coherency> runtime_coherency;
    std::optional<binding::BindingInfo> binding;
    std::vector<DoctorCapability> capabilities;

    [[nodiscard]] bool ready() const noexcept { return stage == "ready"; }
};

/**
 * @brief Initialize Core, probe a binding, and enumerate endpoint capabilities
 *
 * Uses the currently compiled backend and platform. A failure at any stage is
 * captured in the returned report rather than thrown. The function creates a
 * small binding through Core::bind; it does not run GPU kernels or check a
 * complete sender/receiver protocol.
 */
[[nodiscard]] DoctorReport run_doctor(const DoctorOptions& options = {});

[[nodiscard]] std::string format_doctor_text(const DoctorReport& report);
[[nodiscard]] std::string format_doctor_json(const DoctorReport& report);

}  // namespace umsh::diagnostics
