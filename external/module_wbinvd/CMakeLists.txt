cmake_minimum_required(VERSION 3.12)

project(module_wbinvd VERSION 1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(WBINVD_MODULE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT EXISTS "${WBINVD_MODULE_SOURCE_DIR}/wbinvd_mod.c" OR
   NOT EXISTS "${WBINVD_MODULE_SOURCE_DIR}/Makefile")
    message(FATAL_ERROR
        "wbinvd kernel module source is incomplete in ${WBINVD_MODULE_SOURCE_DIR}")
endif()

if(NOT DEFINED KDIR)
    execute_process(
        COMMAND uname -r
        OUTPUT_VARIABLE KERNEL_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(KDIR "/lib/modules/${KERNEL_VERSION}/build" CACHE PATH
        "Path to kernel source/headers")
    message(STATUS "Auto-detected KDIR: ${KDIR}")
else()
    message(STATUS "Using provided KDIR: ${KDIR}")
endif()

if(NOT EXISTS "${KDIR}/Makefile")
    message(FATAL_ERROR "KDIR is not a configured kernel build tree: ${KDIR}")
endif()

set(KERNEL_MODULE_NAME wbinvd_mod)
set(KERNEL_MODULE_OUTPUT
    "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_MODULE_NAME}.ko")
set(WBINVD_BUILD_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/module-src")

set(WBINVD_KERNEL_DEPENDS "${KDIR}/Makefile")
if(EXISTS "${KDIR}/Module.symvers")
    list(APPEND WBINVD_KERNEL_DEPENDS "${KDIR}/Module.symvers")
endif()
if(EXISTS "${KDIR}/include/config/auto.conf")
    list(APPEND WBINVD_KERNEL_DEPENDS "${KDIR}/include/config/auto.conf")
endif()

add_custom_target(wbinvd_mod ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "${WBINVD_BUILD_SOURCE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${WBINVD_MODULE_SOURCE_DIR}/${KERNEL_MODULE_NAME}.c"
            "${WBINVD_BUILD_SOURCE_DIR}/${KERNEL_MODULE_NAME}.c"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${WBINVD_MODULE_SOURCE_DIR}/Makefile"
            "${WBINVD_BUILD_SOURCE_DIR}/Makefile"
    COMMAND make -C "${KDIR}" M=${WBINVD_BUILD_SOURCE_DIR} modules
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${WBINVD_BUILD_SOURCE_DIR}/${KERNEL_MODULE_NAME}.ko"
            "${KERNEL_MODULE_OUTPUT}"
    BYPRODUCTS "${KERNEL_MODULE_OUTPUT}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS
        "${WBINVD_MODULE_SOURCE_DIR}/${KERNEL_MODULE_NAME}.c"
        "${WBINVD_MODULE_SOURCE_DIR}/Makefile"
        ${WBINVD_KERNEL_DEPENDS}
    COMMENT "Building kernel module: ${KERNEL_MODULE_NAME}"
    VERBATIM
)

add_custom_target(wbinvd_mod_insmod
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/load_module.sh"
            "${KERNEL_MODULE_OUTPUT}"
    DEPENDS wbinvd_mod
    COMMENT "Loading kernel module: ${KERNEL_MODULE_NAME}"
    VERBATIM
)

add_custom_target(wbinvd_mod_rmmod
    COMMAND sudo rmmod ${KERNEL_MODULE_NAME}
    COMMENT "Unloading kernel module: ${KERNEL_MODULE_NAME}"
    VERBATIM
)

install(FILES "${KERNEL_MODULE_OUTPUT}"
    DESTINATION lib/modules/kernel/drivers/misc
    COMPONENT wbinvd_kernel
)

message(STATUS "module_wbinvd source: ${WBINVD_MODULE_SOURCE_DIR}")
message(STATUS "module_wbinvd KDIR: ${KDIR}")
