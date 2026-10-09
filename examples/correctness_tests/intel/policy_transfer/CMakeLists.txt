include(AddUmshOcl)

add_umsh_ocl_tool(
    NAME correctness_intel_policy_transfer
    SOURCES main.cpp
    KERNELS kernel.cl
    INSTALL_ENABLED
)

install(
    FILES
        README.md
        ${CMAKE_CURRENT_BINARY_DIR}/kernel.cl
        ${CMAKE_CURRENT_BINARY_DIR}/gpu.cl
    DESTINATION share/umsh/correctness_intel_policy_transfer
)
