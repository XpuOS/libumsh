cmake_minimum_required(VERSION 3.12)

project(module_nvidia_uvm VERSION 1.0 LANGUAGES NONE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_map_external.c")
    message(FATAL_ERROR "Vendored nvidia_uvm overlay is incomplete in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()

set(NVIDIA_OGKM_SOURCE_DIR "" CACHE PATH "Path to a complete open-gpu-kernel-modules source tree")
if(NOT EXISTS "${NVIDIA_OGKM_SOURCE_DIR}/Makefile")
    message(FATAL_ERROR "NVIDIA_OGKM_SOURCE_DIR must point to a complete open-gpu-kernel-modules tree")
endif()

set(MODULE_NVIDIA_UVM_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/work)
set(MODULE_NVIDIA_UVM_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/out)
set(MODULE_NVIDIA_UVM_OUTPUT ${MODULE_NVIDIA_UVM_OUTPUT_DIR}/nvidia-uvm.ko)

add_custom_command(
    OUTPUT ${MODULE_NVIDIA_UVM_OUTPUT}
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_module.sh
            --ogkm-source ${NVIDIA_OGKM_SOURCE_DIR}
            --build-dir ${MODULE_NVIDIA_UVM_BUILD_DIR}
            --output-dir ${MODULE_NVIDIA_UVM_OUTPUT_DIR}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_module.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_map_external.c
        ${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_populate_pageable.c
        ${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_ats_faults.c
        ${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_migrate_pageable.c
        ${CMAKE_CURRENT_SOURCE_DIR}/overlay/kernel-open/nvidia-uvm/uvm_debug_correlation.h
    COMMENT "Building patched nvidia-uvm.ko from ${NVIDIA_OGKM_SOURCE_DIR}"
    VERBATIM
)

add_custom_target(nvidia_uvm_ext ALL DEPENDS ${MODULE_NVIDIA_UVM_OUTPUT})

add_custom_target(nvidia_uvm_ext_check
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_module_params.sh
    COMMENT "Checking patched nvidia_uvm module parameters"
)
