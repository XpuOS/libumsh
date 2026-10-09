#include "umsh/log/log.hpp"

#include <iostream>
#include <cstdlib> // for std::abort

namespace umsh {

// Global callback pointer, defaults to nullptr
static LogCallback g_log_callback = nullptr;

void SetLogHandler(LogCallback callback) {
    g_log_callback = callback;
}

LogMessage::LogMessage(LogLevel level, const char* file, int line)
    : level_(level), file_(file), line_(line) {}

LogMessage::~LogMessage() {
    // 1. If a custom callback is set (e.g., glog bridge), use it.
    if (g_log_callback) {
        g_log_callback(level_, file_, line_, stream_.str());
    } 
    // 2. Default behavior: Log to std::cerr (iostream)
    else {
        const char* level_str = "INFO";
        switch (level_) {
            case LogLevel::INFO:    level_str = "I"; break;
            case LogLevel::WARNING: level_str = "W"; break;
            case LogLevel::ERROR:   level_str = "E"; break;
            case LogLevel::FATAL:   level_str = "F"; break;
        }

        // Format: [Level] [File:Line] Message
        std::cerr << "[" << level_str << "] " 
                  << "[" << file_ << ":" << line_ << "] " 
                  << stream_.str() << std::endl;
    }

    // 3. Handle FATAL level: Abort the program
    if (level_ == LogLevel::FATAL) {
        std::abort();
    }
}

} // namespace umsh