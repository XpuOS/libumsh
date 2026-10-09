#include <umsh/core/backends/cuda/gpu.cuh>
#include "config.cuh"

#include <limits>

using namespace umsh::testing::raw::cuda;

__global__ void contention_read_thread_kernel(long* data, long count) {
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;

    // All threads read from the same address (index 0)
    volatile long* read_p = &data[0];
    
    for (int i = 0; i < kContentionInnerIterations; ++i) {
        long x = cuda_load(read_p, CudaRawLoadOp::LdCv);
        if (x == -1234567) data[gid] = x + i;
    }
}

__global__ void contention_read_block_kernel(long* data, long count) {
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = gid < static_cast<size_t>(count);

    __shared__ long block_value;
    volatile long* read_p = &data[0];

    for (int i = 0; i < kContentionInnerIterations; ++i) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            block_value = cuda_load(read_p, CudaRawLoadOp::LdCv);
        }
        __syncthreads();

        long x = block_value;
        if (active && x == -1234567) data[gid] = x + i;

        __syncthreads();
    }
}

__global__ void contention_read_grid_kernel(long* data, long count) {
    cg::grid_group grid = cg::this_grid();

    volatile long* read_p = &data[0];
    for (int i = 0; i < kContentionInnerIterations; ++i) {
        if (grid.thread_rank() == 0) {
            long x = cuda_load(read_p, CudaRawLoadOp::LdCv);
            if (x == -1234567) data[0] = x + i;
        }
        grid.sync();
    }
}

__global__ void contention_read_kernel_leader_kernel(long* data) {
    volatile long* read_p = &data[0];
    for (int i = 0; i < kContentionInnerIterations; ++i) {
        long x = cuda_load(read_p, CudaRawLoadOp::LdCv);
        if (x == -1234567) data[0] = x + i;
    }
}

__global__ void contention_read_kernel_follow_kernel(long* data, long count) {
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;

    if (gid == count + 1) {
        data[gid] = 0;
    }
}

cudaError_t launch_contention_read_thread_kernel(int blocks, int threads,
                                                 long* data, long count) {
    contention_read_thread_kernel<<<blocks, threads>>>(data, count);
    return cudaGetLastError();
}

cudaError_t launch_contention_read_block_kernel(int blocks, int threads,
                                                long* data, long count) {
    contention_read_block_kernel<<<blocks, threads>>>(data, count);
    return cudaGetLastError();
}

cudaError_t query_contention_read_grid_capacity(int threads,
                                                bool* cooperative_supported,
                                                int* max_blocks) {
    if (threads <= 0 || cooperative_supported == nullptr || max_blocks == nullptr) {
        return cudaErrorInvalidValue;
    }

    *cooperative_supported = false;
    *max_blocks = 0;

    int device = 0;
    int cooperative_launch = 0;
    int multiprocessor_count = 0;
    int active_blocks_per_sm = 0;

    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return error;
    }
    error = cudaDeviceGetAttribute(
        &cooperative_launch, cudaDevAttrCooperativeLaunch, device);
    if (error != cudaSuccess) {
        return error;
    }
    if (!cooperative_launch) {
        return cudaSuccess;
    }
    *cooperative_supported = true;

    error = cudaDeviceGetAttribute(
        &multiprocessor_count, cudaDevAttrMultiProcessorCount, device);
    if (error != cudaSuccess) {
        return error;
    }
    error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm, contention_read_grid_kernel, threads, 0);
    if (error != cudaSuccess) {
        return error;
    }

    const long long capacity =
        static_cast<long long>(active_blocks_per_sm) * multiprocessor_count;
    if (capacity <= 0 || capacity > std::numeric_limits<int>::max()) {
        return cudaErrorInvalidConfiguration;
    }
    *max_blocks = static_cast<int>(capacity);
    return cudaSuccess;
}

cudaError_t launch_contention_read_grid_kernel(int blocks, int threads, long* data, long count) {
    void* args[] = { &data, &count };
    return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(contention_read_grid_kernel),
                                       dim3(blocks),
                                       dim3(threads),
                                       args,
                                       0,
                                       nullptr);
}

cudaError_t launch_contention_read_kernel_mode_kernel(int blocks, int threads,
                                                      long* data, long count) {
    contention_read_kernel_leader_kernel<<<1, 1>>>(data);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return error;
    }
    contention_read_kernel_follow_kernel<<<blocks, threads>>>(data, count);
    return cudaGetLastError();
}
