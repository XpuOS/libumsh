# AddUmshTools.cmake
# Helper function to add UMSH tools and examples with common logging setup
# Usage: add_umsh_tool(NAME <name> SOURCES <src1> <src2> ... [INSTALL_ENABLED])

include(FetchContent)

function(umsh_setup_tool_dependencies)
    if(TARGET absl::log)
        return()
    endif()

    FetchContent_Declare(
        absl
        URL ${GITHUB_MIRROR}https://github.com/abseil/abseil-cpp/releases/download/20250814.1/abseil-cpp-20250814.1.tar.gz
        URL_HASH SHA256=1692f77d1739bacf3f94337188b78583cf09bab7e420d2dc6c5605a4f86785a1
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(absl)
endfunction()

function(add_umsh_tool)
    cmake_parse_arguments(ARG "INSTALL_ENABLED" "NAME" "SOURCES" ${ARGN})
    
    if(NOT ARG_NAME OR NOT ARG_SOURCES)
        message(FATAL_ERROR "add_umsh_tool: NAME and SOURCES are required")
    endif()

    set(UMSH_TOOL_USES_CUDA FALSE)
    foreach(UMSH_TOOL_SOURCE IN LISTS ARG_SOURCES)
        if(UMSH_TOOL_SOURCE MATCHES "\\.cu$")
            set(UMSH_TOOL_USES_CUDA TRUE)
        endif()
    endforeach()
    if(UMSH_TOOL_USES_CUDA AND NOT CMAKE_CUDA_COMPILER_LOADED)
        message(FATAL_ERROR
            "add_umsh_tool: ${ARG_NAME} contains CUDA sources; enable CUDA "
            "in project(... LANGUAGES CXX CUDA) before calling this helper")
    endif()

    # Keep find_package(umsh) network-free. Tool-only dependencies are fetched
    # lazily when a project actually calls add_umsh_tool().
    umsh_setup_tool_dependencies()

    if(TARGET umsh::umsh)
        set(UMSH_TOOL_LIBRARY umsh::umsh)
    elseif(TARGET umsh)
        set(UMSH_TOOL_LIBRARY umsh)
    else()
        message(FATAL_ERROR
            "add_umsh_tool: neither umsh::umsh nor umsh target exists")
    endif()
    
    # Create executable
    add_executable(${ARG_NAME} ${ARG_SOURCES})
    if(UMSH_TOOL_USES_CUDA)
        set_target_properties(${ARG_NAME} PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF
        )
    endif()
    
    # Link with libumsh, abseil, and common tools library
    target_link_libraries(${ARG_NAME} PRIVATE
        ${UMSH_TOOL_LIBRARY}
        absl::log
        absl::log_initialize
        absl::flags
        absl::flags_parse
    )
    if(TARGET umsh_tools_common)
        target_link_libraries(${ARG_NAME} PRIVATE umsh_tools_common)
    endif()
    
    # Include directories
    target_include_directories(${ARG_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
    
    # Optional: install tool as binary
    if(ARG_INSTALL_ENABLED OR UMSH_BUILD_EXAMPLES)
        install(TARGETS ${ARG_NAME}
            RUNTIME DESTINATION bin
        )
        message(STATUS "Tool '${ARG_NAME}' - build and install enabled")
    else()
        message(STATUS "Tool '${ARG_NAME}' - build enabled (local execution only)")
    endif()
endfunction()

# Export for external use
set(add_umsh_tool_FOUND TRUE)
