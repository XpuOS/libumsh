add_umsh_tool(
    NAME benchmark_cuda_gpu_access_spark
    SOURCES main.cpp kernel.cu
    INSTALL_ENABLED
)

add_umsh_tool(
    NAME benchmark_cuda_gpu_host_l2
    SOURCES host_l2_main.cpp host_l2_kernel.cu
    INSTALL_ENABLED
)
