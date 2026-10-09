cmake_minimum_required(VERSION 3.12)

project(module_arm64_attr_mmap VERSION 1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# =====================================================================
# Vendored Sources And Shared UAPI
# =====================================================================

set(ATTR_MMAP_MODULE_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/arm64_attr_mmap.c")
set(ATTR_MMAP_TEST_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/attr_mmap_test.c")
set(ATTR_MMAP_MODULE_MAKEFILE
    "${CMAKE_CURRENT_SOURCE_DIR}/Makefile")
get_filename_component(ATTR_MMAP_UAPI_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include/umsh/uapi" ABSOLUTE)
set(ATTR_MMAP_UAPI_HEADER
    "${ATTR_MMAP_UAPI_DIR}/arm64_attr_mmap_ioctl.h")

foreach(required_file IN ITEMS
        "${ATTR_MMAP_MODULE_SOURCE}"
        "${ATTR_MMAP_TEST_SOURCE}"
        "${ATTR_MMAP_MODULE_MAKEFILE}"
        "${ATTR_MMAP_UAPI_HEADER}")
    if(NOT EXISTS "${required_file}")
        message(FATAL_ERROR "Required arm64_attr_mmap file not found: ${required_file}")
    endif()
endforeach()

# =====================================================================
# Kernel Module Configuration
# =====================================================================

if(NOT DEFINED KDIR)
    execute_process(
        COMMAND uname -r
        OUTPUT_VARIABLE KERNEL_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(KDIR "/lib/modules/${KERNEL_VERSION}/build" CACHE PATH "Path to kernel source/headers")
    message(STATUS "Auto-detected KDIR: ${KDIR}")
else()
    message(STATUS "Using provided KDIR: ${KDIR}")
endif()

if(NOT EXISTS "${KDIR}/Makefile")
    message(FATAL_ERROR "KDIR is not a configured kernel build tree: ${KDIR}")
endif()

# =====================================================================
# Kernel Module Target
# =====================================================================

set(KERNEL_MODULE_NAME arm64_attr_mmap)
set(KERNEL_MODULE_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_MODULE_NAME}.ko)
set(ATTR_MMAP_BUILD_SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/module-src)

set(ATTR_MMAP_KERNEL_DEPENDS ${KDIR}/Makefile)
if(EXISTS "${KDIR}/Module.symvers")
    list(APPEND ATTR_MMAP_KERNEL_DEPENDS ${KDIR}/Module.symvers)
endif()
if(EXISTS "${KDIR}/include/config/auto.conf")
    list(APPEND ATTR_MMAP_KERNEL_DEPENDS ${KDIR}/include/config/auto.conf)
endif()

add_custom_target(arm64_attr_mmap ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ATTR_MMAP_BUILD_SOURCE_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ATTR_MMAP_MODULE_SOURCE}
            ${ATTR_MMAP_BUILD_SOURCE_DIR}/${KERNEL_MODULE_NAME}.c
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ATTR_MMAP_MODULE_MAKEFILE}
            ${ATTR_MMAP_BUILD_SOURCE_DIR}/Makefile
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ATTR_MMAP_UAPI_HEADER}
            ${ATTR_MMAP_BUILD_SOURCE_DIR}/arm64_attr_mmap_ioctl.h
    COMMAND make -C ${KDIR} M=${ATTR_MMAP_BUILD_SOURCE_DIR} modules
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ATTR_MMAP_BUILD_SOURCE_DIR}/${KERNEL_MODULE_NAME}.ko
            ${KERNEL_MODULE_OUTPUT}
    BYPRODUCTS ${KERNEL_MODULE_OUTPUT}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS
        ${ATTR_MMAP_MODULE_SOURCE}
        ${ATTR_MMAP_MODULE_MAKEFILE}
        ${ATTR_MMAP_UAPI_HEADER}
        ${ATTR_MMAP_KERNEL_DEPENDS}
    COMMENT "Building kernel module: ${KERNEL_MODULE_NAME}"
    VERBATIM
)

# =====================================================================
# Kernel Module Load Target
# =====================================================================

add_custom_target(arm64_attr_mmap_insmod
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/load_module.sh ${KERNEL_MODULE_OUTPUT}
    DEPENDS arm64_attr_mmap
    COMMENT "Loading kernel module: ${KERNEL_MODULE_NAME}"
)

add_custom_target(arm64_attr_mmap_rmmod
    COMMAND sudo rmmod ${KERNEL_MODULE_NAME}
    COMMENT "Unloading kernel module: ${KERNEL_MODULE_NAME}"
)

# =====================================================================
# User-Space Test Program
# =====================================================================

add_executable(arm64_attr_mmap_test ${ATTR_MMAP_TEST_SOURCE})
target_include_directories(arm64_attr_mmap_test PRIVATE ${ATTR_MMAP_UAPI_DIR})
target_compile_options(arm64_attr_mmap_test PRIVATE -Wall -Wextra)

install(TARGETS arm64_attr_mmap_test
    RUNTIME DESTINATION bin/module_arm64_attr_mmap
)

# =====================================================================
# Installation Targets
# =====================================================================

install(FILES ${KERNEL_MODULE_OUTPUT}
    DESTINATION lib/modules/kernel/drivers/misc
    COMPONENT arm64_attr_mmap_kernel
)

# =====================================================================
# Build Summary
# =====================================================================

message(STATUS "")
message(STATUS "===== module_arm64_attr_mmap Build Configuration =====")
message(STATUS "Source: ${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS "Build source: ${ATTR_MMAP_BUILD_SOURCE_DIR}")
message(STATUS "Shared UAPI: ${ATTR_MMAP_UAPI_HEADER}")
message(STATUS "Kernel Module: ${KERNEL_MODULE_NAME}")
message(STATUS "KDIR: ${KDIR}")
message(STATUS "")
message(STATUS "Available targets:")
message(STATUS "  - arm64_attr_mmap         : Build kernel module")
message(STATUS "  - arm64_attr_mmap_insmod  : Load kernel module (requires sudo)")
message(STATUS "  - arm64_attr_mmap_rmmod   : Unload kernel module (requires sudo)")
message(STATUS "  - arm64_attr_mmap_test    : Build user-space test program")
message(STATUS "======================================================")
message(STATUS "")
