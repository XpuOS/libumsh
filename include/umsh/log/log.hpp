#pragma once

#include <sstream>
#include <functional>
#include <string>

namespace umsh {

// Define log levels matching common standards
enum class LogLevel {
    INFO,
    WARNING,
    ERROR,
    FATAL
};

// Callback function signature: level, filename, line number, message
using LogCallback = std::function<void(LogLevel level, const char* file, int line, const std::string& message)>;

/**
 * @brief Sets a custom log handler.
 * * Users of the library can call this to redirect logs to glog, spdlog, etc.
 * If not set, logs will default to std::cerr.
 */
void SetLogHandler(LogCallback callback);

// ----------------------------------------------------------------------
// Internal Log Message Class (RAII Pattern)
// ----------------------------------------------------------------------
class LogMessage {
public:
    LogMessage(LogLevel level, const char* file, int line);
    ~LogMessage(); // Trigger logging output upon destruction

    // Support streaming operator for various types
    template <typename T>
    LogMessage& operator<<(const T& val) {
        stream_ << val;
        return *this;
    }

private:
    LogLevel level_;
    const char* file_;
    int line_;
    std::ostringstream stream_;
};

// ----------------------------------------------------------------------
// Helper for stripping Debug logs in Release mode
// ----------------------------------------------------------------------
class LogMessageVoidify {
public:
    // This operator does nothing, effectively swallowing the stream
    // Template version to handle any type (including LogMessage)
    template <typename T>
    void operator&(const T&) {}
};

} // namespace umsh

// ----------------------------------------------------------------------
// Macros Definition (ULOG & UDLOG)
// ----------------------------------------------------------------------

// 1. Standard Logging Macro: ULOG
#define ULOG(severity) \
    umsh::LogMessage(umsh::LogLevel::severity, __FILE__, __LINE__)

// 2. Debug Logging Macro: UDLOG
// In Release mode (NDEBUG defined), code after '?' is not evaluated.
// This ensures zero overhead and that functions inside << are not called.
#ifndef NDEBUG
    #define UDLOG(severity) ULOG(severity)
#else
    #define UDLOG(severity) \
        true ? (void)0 : umsh::LogMessageVoidify() & ULOG(severity)
#endif