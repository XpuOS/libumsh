#include <umsh/core/backends/cuda/gpu.cuh>

using namespace umsh::testing::raw::cuda;

template <CudaRawLoadOp Op>
__global__ void cuda_gpu_read_kernel(long* buffer, size_t count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    
    long val = cuda_read_long(buffer, idx, Op);
    // Use val to prevent optimization
    if (val == -1234567) {
       buffer[idx] = val;
    }
}

cudaError_t launch_gpu_read_kernel(int blocks, int threads, long* buffer,
                                   size_t count, CudaRawLoadOp op) {
    switch (op) {
        case CudaRawLoadOp::LdCa:
            cuda_gpu_read_kernel<CudaRawLoadOp::LdCa><<<blocks, threads>>>(buffer, count);
            break;
        case CudaRawLoadOp::LdCg:
            cuda_gpu_read_kernel<CudaRawLoadOp::LdCg><<<blocks, threads>>>(buffer, count);
            break;
        case CudaRawLoadOp::LdCv:
            cuda_gpu_read_kernel<CudaRawLoadOp::LdCv><<<blocks, threads>>>(buffer, count);
            break;
        case CudaRawLoadOp::LdGlobal:
        default:
            cuda_gpu_read_kernel<CudaRawLoadOp::LdGlobal><<<blocks, threads>>>(buffer, count);
            break;
    }
    return cudaGetLastError();
}
