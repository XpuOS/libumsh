include(AddUmshOcl)

add_umsh_ocl_tool(
    NAME correctness_intel_control
    SOURCES main.cpp
    KERNELS kernel.cl
    INSTALL_ENABLED
)

configure_file(
    ${PROJECT_SOURCE_DIR}/include/umsh/control/intel.cl
    ${CMAKE_CURRENT_BINARY_DIR}/control.cl
    COPYONLY
)

install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/kernel.cl
        ${CMAKE_CURRENT_BINARY_DIR}/gpu.cl
        ${CMAKE_CURRENT_BINARY_DIR}/control.cl
    DESTINATION share/umsh/correctness_intel_control
)
