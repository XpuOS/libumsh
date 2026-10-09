#pragma once

#include <absl/log/initialize.h>
#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <umsh/log/log.hpp>
#include <string>

namespace umsh {
namespace tools {

/**
 * @brief Initialize abseil logging with common settings for UMSH tools.
 * 
 * This function:
 * - Sets up abseil logging to files and console
 * - Configures log severity levels
 * - Sets the log directory
 * - Integrates abseil with UMSH's custom logging callback
 * 
 * @param argc Reference to program argument count
 * @param argv Program argument array
 * @param log_dir Directory to store log files (default: "./logs")
 * @param alsologtostderr If true, logs will be printed to stderr in addition to files
 */
void InitAbslLogging(int argc, char** argv, 
                      const std::string& log_dir = "./logs",
                      bool alsologtostderr = true);

/**
 * @brief Shutdown abseil logging properly.
 */
void ShutdownAbslLogging();

} // namespace tools
} // namespace umsh
