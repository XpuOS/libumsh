#include "host_l2_benchmark.hpp"

#ifdef __UMSH_BACKEND_CUDA

__device__ __forceinline__ static unsigned int load_l2(const char *address)
{
    unsigned int value;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ static unsigned long long read_globaltimer()
{
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

__global__ static void cuda_gpu_host_l2_chase_kernel(const char *base,
                                                     size_t stride_bytes,
                                                     unsigned int start_index,
                                                     unsigned long long warmup_accesses,
                                                     unsigned long long measured_accesses,
                                                     CudaGpuHostL2Timing *timing)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;

    unsigned int index = start_index;
    for (unsigned long long i = 0; i < warmup_accesses; ++i)
        index = load_l2(base + static_cast<size_t>(index) * stride_bytes);

    unsigned long long start_ns = read_globaltimer();
    unsigned long long start_cycles = clock64();
    for (unsigned long long i = 0; i < measured_accesses; ++i)
        index = load_l2(base + static_cast<size_t>(index) * stride_bytes);
    unsigned long long stop_cycles = clock64();
    unsigned long long stop_ns = read_globaltimer();

    timing->cycles = stop_cycles - start_cycles;
    timing->elapsed_ns = stop_ns - start_ns;
    timing->final_index = index;
}

void launch_cuda_gpu_host_l2_chase(const void *base,
                                   size_t stride_bytes,
                                   unsigned int start_index,
                                   unsigned long long warmup_accesses,
                                   unsigned long long measured_accesses,
                                   CudaGpuHostL2Timing *timing)
{
    cuda_gpu_host_l2_chase_kernel<<<1, 1>>>(static_cast<const char *>(base),
                                            stride_bytes,
                                            start_index,
                                            warmup_accesses,
                                            measured_accesses,
                                            timing);
}

#endif
