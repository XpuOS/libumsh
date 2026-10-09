#include "abseil_wrapper.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <cstdlib>
#include <unistd.h>
#include <chrono>

namespace umsh {
namespace tools {

// Global file stream for logging
static std::ofstream g_log_file;
static std::string g_log_dir;
static bool g_use_color = false;

// ANSI color codes
namespace Color {
    const char* RESET = "\033[0m";
    const char* BRIGHT_CYAN = "\033[1;36m";
    const char* BRIGHT_YELLOW = "\033[1;33m";
    const char* BRIGHT_RED = "\033[1;31m";
    const char* BRIGHT_MAGENTA = "\033[1;35m";
}

// Abseil bridge callback: convert abseil to UMSH's LogLevel
static void AbslBridgeCallback(LogLevel level, const char* file, int line, 
                               const std::string& message) {
    // Get timestamp with milliseconds
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    auto tm = *std::localtime(&now_time_t);
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    
    char timestamp[32];
    std::strftime(timestamp, sizeof(timestamp), "%H:%M:%S", &tm);
    
    // Append milliseconds
    std::ostringstream timestamp_oss;
    timestamp_oss << timestamp << "." << std::setfill('0') << std::setw(3) << milliseconds.count();
    std::string full_timestamp = timestamp_oss.str();

    // Map UMSH LogLevel to severity string and color
    const char* severity_str = "I";
    const char* color_code = "";
    switch (level) {
        case LogLevel::INFO:    severity_str = "I"; color_code = ""; break;
        case LogLevel::WARNING: severity_str = "W"; color_code = Color::BRIGHT_YELLOW; break;
        case LogLevel::ERROR:   severity_str = "E"; color_code = Color::BRIGHT_RED; break;
        case LogLevel::FATAL:   severity_str = "F"; color_code = Color::BRIGHT_MAGENTA; break;
    }

    // Extract relative path from full path (keep only last few components)
    std::string file_path(file);
    size_t umsh_pos = file_path.find("/umsh/");
    std::string relative_file = (umsh_pos != std::string::npos) 
        ? file_path.substr(umsh_pos + 6)  // +6 to skip "/umsh/"
        : file_path.substr(file_path.find_last_of("/\\") + 1);  // fallback to filename only

    // Format log message for file (no color)
    std::ostringstream oss_file;
    oss_file << full_timestamp << " " << severity_str << " [" << relative_file << ":" << line << "] " << message;
    std::string log_msg_file = oss_file.str();

    // Format log message for stderr (with color if TTY)
    std::ostringstream oss_stderr;
    if (g_use_color) {
        oss_stderr << color_code << full_timestamp << " " << severity_str << " [" << relative_file << ":" << line << "] " 
                   << message << Color::RESET;
    } else {
        oss_stderr << log_msg_file;
    }
    std::string log_msg_stderr = oss_stderr.str();

    // Log to file (always without color)
    if (g_log_file.is_open()) {
        g_log_file << log_msg_file << std::endl;
        g_log_file.flush();
    }
    
    // Log to stderr (with color if TTY)
    std::cerr << log_msg_stderr << std::endl;
}

void InitAbslLogging(int argc, char** argv, 
                     const std::string& log_dir,
                     bool alsologtostderr) {
    g_log_dir = log_dir;

    // Check if stderr is a TTY and enable color output accordingly
    g_use_color = isatty(fileno(stderr)) == 1;

    // Enable all log levels for abseil (INFO and above)
    // Set environment variable to show INFO level logs
    setenv("ABSL_FLAGS_stderrthreshold", "0", 1);  // 0=INFO, 1=WARNING, 2=ERROR, 3=FATAL

    // Initialize abseil logging
    absl::InitializeLog();

    // Create log directory if it doesn't exist
    try {
        std::filesystem::create_directories(log_dir);
        
        // Open log file
        auto now = std::time(nullptr);
        auto tm = *std::localtime(&now);
        char filename[256];
        std::strftime(filename, sizeof(filename), "%Y%m%d_%H%M%S.log", &tm);
        
        std::string log_path = log_dir + "/" + filename;
        g_log_file.open(log_path, std::ios::app);
        
        if (!g_log_file.is_open()) {
            std::cerr << "Warning: Failed to open log file: " << log_path << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "Warning: Failed to create log directory: " << e.what() << std::endl;
    }

    // Set UMSH log handler to use abseil
    umsh::SetLogHandler(AbslBridgeCallback);

    ULOG(INFO) << "UMSH tools initialized with abseil logging (log directory: " << log_dir << ")";
}

void ShutdownAbslLogging() {
    if (g_log_file.is_open()) {
        g_log_file.close();
    }
}

} // namespace tools
} // namespace umsh
