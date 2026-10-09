# tools/common/CMakeLists.txt
# Common utilities and configuration for UMSH tools

# Create a library for common tool utilities
add_library(umsh_tools_common STATIC
    abseil_wrapper.cpp
    benchmark/page_system_check.cpp
    benchmark/storage_report.cpp
    benchmark/subprocess.cpp
)

# Link dependencies (abseil is already fetched by AddUmshTools)
target_link_libraries(umsh_tools_common
    PUBLIC
        absl::log
        absl::log_initialize
        absl::flags
        umsh
)

# Include directories
target_include_directories(umsh_tools_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Export the library
set(umsh_tools_common_FOUND TRUE PARENT_SCOPE)
