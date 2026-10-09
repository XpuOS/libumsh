# AddUmshOcl.cmake

function(umsh_gen_intel_ocl_header OUTPUT_FILE INPUT_TEMPLATE)
    find_package(Python3 REQUIRED)
    set(GEN_SCRIPT ${CMAKE_SOURCE_DIR}/scripts/gen_gpu_intel_header.py)
    
    add_custom_command(
        OUTPUT ${OUTPUT_FILE}
        COMMAND ${Python3_EXECUTABLE} ${GEN_SCRIPT} -i ${INPUT_TEMPLATE} -o ${OUTPUT_FILE}
        DEPENDS ${INPUT_TEMPLATE} ${GEN_SCRIPT}
        COMMENT "Generating OpenCL header from ${INPUT_TEMPLATE}"
    )
endfunction()

function(add_umsh_ocl_tool)
    cmake_parse_arguments(ARG "INSTALL_ENABLED" "NAME" "SOURCES;KERNELS" "" ${ARGN})
    
    if(NOT ARG_NAME OR NOT ARG_SOURCES)
        message(FATAL_ERROR "add_umsh_ocl_tool: NAME and SOURCES are required")
    endif()

    # Generate gpu.cl in the current binary directory
    set(GPU_CL_IN ${CMAKE_SOURCE_DIR}/include/umsh/core/backends/intel/gpu.cl.in)
    set(GPU_CL ${CMAKE_CURRENT_BINARY_DIR}/gpu.cl)
    umsh_gen_intel_ocl_header(${GPU_CL} ${GPU_CL_IN})

    # Prepare kernels
    set(GENERATED_KERNELS "")
    foreach(KERNEL ${ARG_KERNELS})
        get_filename_component(KERNEL_NAME ${KERNEL} NAME)
        configure_file(${KERNEL} ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME} COPYONLY)
        list(APPEND GENERATED_KERNELS ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME})
    endforeach()

    # Prepare install flag
    set(INSTALL_FLAG "")
    if(ARG_INSTALL_ENABLED)
        set(INSTALL_FLAG "INSTALL_ENABLED")
    endif()

    # Add the tool using the base helper
    add_umsh_tool(
        NAME ${ARG_NAME}
        SOURCES ${ARG_SOURCES}
        ${INSTALL_FLAG}
    )

    # Add dependency on generated GPU header and copied kernels
    add_custom_target(${ARG_NAME}_gen_ocl DEPENDS ${GPU_CL} ${GENERATED_KERNELS})
    add_dependencies(${ARG_NAME} ${ARG_NAME}_gen_ocl)

    # Include binary dir
    target_include_directories(${ARG_NAME} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
endfunction()
