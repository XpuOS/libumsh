add_umsh_tool(
    NAME correctness_cuda_policy_transfer
    SOURCES main.cpp kernel.cu
    INSTALL_ENABLED
)

set_target_properties(correctness_cuda_policy_transfer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

install(
    FILES README.md
    DESTINATION share/umsh/correctness_cuda_policy_transfer
)
