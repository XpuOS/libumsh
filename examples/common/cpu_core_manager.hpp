#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#pragma once

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <sched.h>

#include <umsh/log/log.hpp>
#include <umsh/utils/error.hpp>

namespace umsh {

class CpuCoreManager {
public:
    using ptr = std::unique_ptr<CpuCoreManager>;

    CpuCoreManager(int core_id) : core_id(core_id) {}

    ~CpuCoreManager() {}
    
    Result<void> setup() {
        return check_root()
            .and_then([this]() { return pin_to_core(); })
            .and_then([this]() { return setup_core(); });
    }

    Result<void> bind() {
        return pin_to_core();
    }

    Result<void> unbind() {
        return {};
    }

    Result<void> teardown() {
        if (!teardown_core()) {
            ULOG(ERROR) << "Failed to teardown core " << core_id;
        }
        return {};
    }

private:
    int core_id;
    size_t core_freq_ = 0;
    size_t original_core_min_freq_ = 0;
    std::string original_core_governor_;

    Result<void> check_root() {
        if (geteuid() != 0) {
            ULOG(FATAL) << "This benchmark requires root privileges. Please run as root.";
            exit(EXIT_FAILURE);
        }
        ULOG(INFO) << "Running with root privileges.";
        return {};
    }

    Result<void> pin_to_core() {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(core_id, &cpuset);
        if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == -1) {
            auto err_code = std::error_code(errno, std::generic_category());
            ULOG(ERROR) << "Failed to set CPU affinity for core " << core_id 
                      << ": " << strerror(err_code.value());
            return std::unexpected(err_code);
        }
        ULOG(INFO) << "Pinned to core " << core_id;
        return {};
    }

    Result<void> setup_core() {
        std::filesystem::path cpu_path = "/sys/devices/system/cpu/cpu" + std::to_string(core_id);
        if (!std::filesystem::exists(cpu_path)) {
            ULOG(ERROR) << "Core " << core_id << " does not exist.";
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }

        std::filesystem::path min_freq_path = cpu_path / "cpufreq" / "scaling_min_freq";
        std::filesystem::path max_freq_path = cpu_path / "cpufreq" / "scaling_max_freq";
        std::filesystem::path governor_path = cpu_path / "cpufreq" / "scaling_governor";

        if (!std::filesystem::exists(min_freq_path) || !std::filesystem::exists(max_freq_path) || !std::filesystem::exists(governor_path)) {
            ULOG(ERROR) << "Frequency scaling files do not exist for core " << core_id;
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }

        std::ifstream min_freq_file(min_freq_path);
        if (!min_freq_file.is_open()) {
            ULOG(ERROR) << "Failed to open min frequency file for core " << core_id;
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }
        min_freq_file >> original_core_min_freq_;

        std::ifstream max_freq_file(max_freq_path);
        if (!max_freq_file.is_open()) {
            ULOG(ERROR) << "Failed to open max frequency file for core " << core_id;
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }
        max_freq_file >> core_freq_;

        std::ifstream governor_file(governor_path);
        if (!governor_file.is_open()) {
            ULOG(ERROR) << "Failed to open governor file for core " << core_id;
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }
        governor_file >> original_core_governor_;

        // Set the governor to "performance" for consistent frequency
        if (!write_to_system_file(governor_path, "performance")) {
            ULOG(ERROR) << "Failed to set governor to 'performance' for core " << core_id;
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        // Verify the governor was set correctly
        std::ifstream governor_verify(governor_path);
        if (governor_verify.is_open()) {
            std::string current_governor;
            governor_verify >> current_governor;
            if (current_governor != "performance") {
                ULOG(ERROR) << "Failed to set governor to 'performance' for core " << core_id;
                return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
            }
        }
        
        // Set the minimum frequency to the maximum frequency for consistent performance
        if (auto result = write_to_system_file(min_freq_path, std::to_string(core_freq_)); !result) {
            ULOG(ERROR) << "Failed to set minimum frequency to maximum frequency for core " << core_id;
            return std::unexpected(result.error());
        }

        // Verify the minimum frequency was set correctly
        std::ifstream min_freq_verify(min_freq_path);
        if (min_freq_verify.is_open()) {
            size_t new_min_freq;
            min_freq_verify >> new_min_freq;
            if (new_min_freq != core_freq_) {
                ULOG(ERROR) << "Failed to set minimum frequency to maximum frequency for core " << core_id;
                return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
            }
        }

        ULOG(INFO) << "Core " << core_id << " setup complete: "
                  << "Min Frequency: change from " << original_core_min_freq_ 
                  << " to " << core_freq_
                  << ", Max Frequency: " << core_freq_ 
                  << ", Governor: changed from " << original_core_governor_ 
                  << " to performance";
        return {};
    }

    Result<void> teardown_core() {
        std::filesystem::path cpu_path = "/sys/devices/system/cpu/cpu" + std::to_string(core_id);
        if (!std::filesystem::exists(cpu_path)) {
            ULOG(ERROR) << "Core " << core_id << " does not exist.";
            return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));
        }

        std::filesystem::path min_freq_path = cpu_path / "cpufreq" / "scaling_min_freq";
        std::filesystem::path governor_path = cpu_path / "cpufreq" / "scaling_governor";

        // Restore the original governor
        if (auto result = write_to_system_file(governor_path, original_core_governor_); !result) {
            ULOG(ERROR) << "Failed to restore governor for core " << core_id;
            return std::unexpected(result.error());
        }

        // Restore the original minimum frequency
        if (auto result = write_to_system_file(min_freq_path, std::to_string(original_core_min_freq_)); !result) {
            ULOG(ERROR) << "Failed to restore minimum frequency for core " << core_id;
            return std::unexpected(result.error());
        }

        ULOG(INFO) << "Core " << core_id << " torn down: "
                  << "Min Frequency: " << original_core_min_freq_ 
                  << ", Governor: " << original_core_governor_;
        return {};
    }

    // Helper function to execute sudo commands
    Result<void> execute_sudo_command(const std::string& command) {
        std::string full_command = "sudo -S " + command;
        FILE* pipe = popen(full_command.c_str(), "w");
        if (!pipe) {
            ULOG(ERROR) << "Failed to execute sudo command: " << command;
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        
        // Note: This assumes passwordless sudo is configured
        // or you need to handle password input differently
        int result = pclose(pipe);
        if (result != 0) {
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        return {};
    }

    // Alternative: Write value directly to file with proper error handling
    Result<void> write_to_system_file(const std::filesystem::path& file_path, const std::string& value) {
        std::string command = "echo '" + value + "' | tee " + file_path.string() + " > /dev/null";
        int result = system(command.c_str());
        if (result != 0) {
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        return {};
    }
};

}  // namespace umsh