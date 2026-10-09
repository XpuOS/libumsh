#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

constexpr size_t CUDA_GPU_HOST_L2_SECTOR_BYTES = 32;

struct CudaGpuHostL2Timing {
    unsigned long long cycles;
    unsigned long long elapsed_ns;
    unsigned int final_index;
};

void launch_cuda_gpu_host_l2_chase(const void *base,
                                   size_t stride_bytes,
                                   unsigned int start_index,
                                   unsigned long long warmup_accesses,
                                   unsigned long long measured_accesses,
                                   CudaGpuHostL2Timing *timing);

#endif
