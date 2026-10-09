#include <umsh/core/backends/cuda/gpu.cuh>

using namespace umsh::testing::raw::cuda;

template <CudaRawStoreOp StoreOp, CudaRawFence PostWriteFence>
__global__ void cuda_gpu_write_kernel(long* buffer, size_t count, long val) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    
    cuda_write_long(buffer, idx, val, StoreOp, PostWriteFence);
}

cudaError_t launch_gpu_write_kernel(int blocks, int threads, long* buffer,
                                    size_t count, long val,
                                    CudaRawStoreOp store_op,
                                    CudaRawFence post_write_fence) {
    if (post_write_fence == CudaRawFence::System) {
        cuda_gpu_write_kernel<CudaRawStoreOp::StGlobal, CudaRawFence::System>
            <<<blocks, threads>>>(buffer, count, val);
        return cudaGetLastError();
    }
    if (post_write_fence == CudaRawFence::Device) {
        cuda_gpu_write_kernel<CudaRawStoreOp::StGlobal, CudaRawFence::Device>
            <<<blocks, threads>>>(buffer, count, val);
        return cudaGetLastError();
    }

    switch (store_op) {
        case CudaRawStoreOp::StCg:
            cuda_gpu_write_kernel<CudaRawStoreOp::StCg, CudaRawFence::None>
                <<<blocks, threads>>>(buffer, count, val);
            break;
        case CudaRawStoreOp::StWt:
            cuda_gpu_write_kernel<CudaRawStoreOp::StWt, CudaRawFence::None>
                <<<blocks, threads>>>(buffer, count, val);
            break;
        case CudaRawStoreOp::StGlobal:
        default:
            cuda_gpu_write_kernel<CudaRawStoreOp::StGlobal, CudaRawFence::None>
                <<<blocks, threads>>>(buffer, count, val);
            break;
    }
    return cudaGetLastError();
}
