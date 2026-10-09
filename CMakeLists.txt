cmake_minimum_required(VERSION 3.24)

project(umsh VERSION 2.0)

include(CTest)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)


if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "Configuring for Debug build")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -g")
    # Check clang
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fstandalone-debug")
    endif()
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
    message(STATUS "Configuring for Release build")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
endif()


set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# GitHub mirror prefix (e.g., https://ghproxy.net/)
set(GITHUB_MIRROR "" CACHE STRING "Prefix URL for GitHub downloads (e.g., https://ghproxy.net/)")

if (NOT GITHUB_MIRROR STREQUAL "")
    message(STATUS "Using GitHub mirror prefix: ${GITHUB_MIRROR}")
endif()

# Add cmake module path for CPU and GPU detection
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Include CPU and GPU detection logic
include(DetectCPUAndGPU)

# Include AddUmshTools helper for external projects
include(AddUmshTools)

# =====================================================================
# Optional Kernel Modules
# =====================================================================

# Option to enable/disable kernel module build
option(UMSH_BUILD_KERNEL_MODULE "Build architecture-appropriate helper kernel modules" OFF)
option(
    UMSH_BUILD_NVIDIA_UVM_MODULE
    "Build the vendored Spark UVM overlay (requires exact NVIDIA_OGKM_SOURCE_DIR)"
    OFF
)

if(UMSH_BUILD_NVIDIA_UVM_MODULE AND NOT UMSH_BUILD_KERNEL_MODULE)
    message(FATAL_ERROR
        "UMSH_BUILD_NVIDIA_UVM_MODULE=ON requires UMSH_BUILD_KERNEL_MODULE=ON")
endif()

if(UMSH_BUILD_NVIDIA_UVM_MODULE AND NOT UMSH_GPU_CUDA)
    message(FATAL_ERROR
        "UMSH_BUILD_NVIDIA_UVM_MODULE=ON requires the CUDA backend")
endif()

if(UMSH_BUILD_NVIDIA_UVM_MODULE AND
   NOT UMSH_RESOLVED_TARGET_PLATFORM STREQUAL "SPARK")
    message(FATAL_ERROR
        "UMSH_BUILD_NVIDIA_UVM_MODULE=ON is supported only for "
        "UMSH_TARGET_PLATFORM=SPARK (resolved platform: "
        "${UMSH_RESOLVED_TARGET_PLATFORM})")
endif()

if(UMSH_BUILD_KERNEL_MODULE)
    # --------- module_uc_mem ---------
    if(IS_X86_CPU)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/module_uc_mem
                         ${CMAKE_CURRENT_BINARY_DIR}/external/module_uc_mem)
    else()
        message(STATUS "Skipping module_uc_mem (x86 only) on non-x86 architecture")
    endif()

    # --------- module_arm64_attr_mmap ---------
    if(IS_ARM_CPU)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/module_arm64_attr_mmap
                         ${CMAKE_CURRENT_BINARY_DIR}/external/module_arm64_attr_mmap)
    else()
        message(STATUS "Skipping module_arm64_attr_mmap (ARM64 only) on non-ARM architecture")
    endif()
    
    # --------- module_wbinvd ---------
    if(IS_X86_CPU)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/module_wbinvd 
                        ${CMAKE_CURRENT_BINARY_DIR}/external/module_wbinvd)
    else()
        message(STATUS "Skipping module_wbinvd (x86 only) on non-x86 architecture")
    endif()

    # --------- module_nvidia_uvm ---------
    if(UMSH_BUILD_NVIDIA_UVM_MODULE)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/module_nvidia_uvm
                         ${CMAKE_CURRENT_BINARY_DIR}/external/module_nvidia_uvm)
    else()
        message(STATUS "Skipping experimental module_nvidia_uvm (set UMSH_BUILD_NVIDIA_UVM_MODULE=ON to enable)")
    endif()
    
    message(STATUS "Kernel module build enabled")
else()
    message(STATUS "Kernel module build disabled (set UMSH_BUILD_KERNEL_MODULE=ON to enable)")
endif()

# =====================================================================
# Library: libumsh
# =====================================================================

# Collect library source files
file(GLOB_RECURSE UMSH_LIB_SOURCES 
    "${CMAKE_CURRENT_SOURCE_DIR}/src/umsh/*.cpp"
)

# Only compile sources for the backends that were actually detected.
# This avoids pulling in optional dependencies such as OpenCL headers when
# building a different backend (for example ARM + CUDA).
if(NOT UMSH_GPU_INTEL)
    list(FILTER UMSH_LIB_SOURCES EXCLUDE REGEX ".*/src/umsh/core/intel/.*\\.cpp$")
endif()

if(NOT UMSH_GPU_CUDA)
    list(FILTER UMSH_LIB_SOURCES EXCLUDE REGEX ".*/src/umsh/core/cuda/.*\\.(cpp|cu)$")
endif()

if(NOT UMSH_GPU_AMD)
    list(FILTER UMSH_LIB_SOURCES EXCLUDE REGEX ".*/src/umsh/core/rocm/.*\\.(cpp|cu)$")
endif()

# Create library
add_library(umsh SHARED ${UMSH_LIB_SOURCES})
target_compile_features(umsh PUBLIC cxx_std_23)

# Set library properties
set_target_properties(umsh PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 2
)

# Include directories for library
target_include_directories(umsh PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_definitions(umsh PUBLIC ${UMSH_PUBLIC_COMPILE_DEFINITIONS})

# Link required libraries based on GPU support
if(UMSH_GPU_INTEL)
    # Link OpenCL for Intel GPU support
    target_link_libraries(umsh PUBLIC OpenCL::OpenCL)
    # Define OpenCL version to suppress pragma message warnings
    target_compile_definitions(umsh PUBLIC 
        CL_TARGET_OPENCL_VERSION=300
        CL_HPP_TARGET_OPENCL_VERSION=300
    )
    message(STATUS "Linking OpenCL library for Intel GPU support")
endif()

# Link required libraries based on CUDA support
if(UMSH_GPU_CUDA)
    # Link CUDA Runtime for NVIDIA GPU support
    target_link_libraries(umsh PUBLIC CUDA::cudart)
    message(STATUS "Linking CUDA library for NVIDIA GPU support")
endif()

# =====================================================================
# Installation: libumsh and headers
# =====================================================================

# Install library with export
install(TARGETS umsh
    EXPORT umshTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install headers
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/umsh
    DESTINATION include
)

# Ship the license texts and scope with installed libraries and headers.
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE
    ${CMAKE_CURRENT_SOURCE_DIR}/LICENSES.md
    DESTINATION share/licenses/umsh
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/LICENSES/
    DESTINATION share/licenses/umsh/LICENSES
)

# Install CMake config files for easy integration
install(FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DetectCPUAndGPU.cmake
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/AddUmshTools.cmake
    DESTINATION lib/cmake/umsh
)

# Create and install CMake config file. Backend/platform definitions are part of
# the exported target; re-detecting the consumer host could select a different
# header-only PlatformCore than the library was built with.
set(UMSH_CONFIG_DEPENDENCIES "")
if(UMSH_GPU_INTEL)
    string(APPEND UMSH_CONFIG_DEPENDENCIES "find_dependency(OpenCL)\n")
endif()
if(UMSH_GPU_CUDA)
    string(APPEND UMSH_CONFIG_DEPENDENCIES "find_dependency(CUDAToolkit)\n")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/umshConfig.cmake "
include(CMakeFindDependencyMacro)
${UMSH_CONFIG_DEPENDENCIES}
include(\${CMAKE_CURRENT_LIST_DIR}/umshTargets.cmake)
include(\${CMAKE_CURRENT_LIST_DIR}/AddUmshTools.cmake)
")

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/umshConfig.cmake
    DESTINATION lib/cmake/umsh
)

# Export targets for CMake (install time)
install(EXPORT umshTargets
    FILE umshTargets.cmake
    NAMESPACE umsh::
    DESTINATION lib/cmake/umsh
)

# Create and install a version file that also handles find_package(umsh)
# without an explicit requested version.
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/umshConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/umshConfigVersion.cmake
    DESTINATION lib/cmake/umsh
)

# =====================================================================
# Binaries: Examples
# =====================================================================

# Enable by option
option(UMSH_BUILD_EXAMPLES "Build UMSH tools and examples" ON)

if(UMSH_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

# =====================================================================
# Summary
# =====================================================================

message(STATUS "")
message(STATUS "===== UMSH Build Configuration =====")
message(STATUS "Library: libumsh (shared)")
message(STATUS "Build Examples: ${UMSH_BUILD_EXAMPLES}")
message(STATUS "Install Prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "====================================")
message(STATUS "")
