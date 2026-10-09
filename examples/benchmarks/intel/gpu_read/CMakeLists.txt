include(AddUmshOcl)

add_umsh_ocl_tool(
    NAME benchmark_intel_gpu_read
    SOURCES main.cpp
    KERNELS kernel.cl
    INSTALL_ENABLED
)
