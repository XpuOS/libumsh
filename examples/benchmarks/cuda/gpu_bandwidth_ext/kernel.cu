#include "benchmark.hpp"

#ifdef __UMSH_BACKEND_CUDA

__global__ static void cuda_gpu_bandwidth_ext_prime_kernel(uint4 *ptr, size_t count)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < count; i += stride) {
        ptr[i] = make_uint4(static_cast<unsigned>(i),
                            static_cast<unsigned>(i ^ 0x11111111u),
                            static_cast<unsigned>(i ^ 0x22222222u),
                            static_cast<unsigned>(i ^ 0x33333333u));
    }
}

__global__ static void cuda_gpu_bandwidth_ext_l2_flush_kernel(const uint4 *ptr,
                                                              size_t count,
                                                              unsigned long long *sink)
{
    unsigned long long local = 0;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < count; i += stride) {
        uint4 v = ptr[i];
        local += static_cast<unsigned long long>(v.x);
        local += static_cast<unsigned long long>(v.y);
        local += static_cast<unsigned long long>(v.z);
        local += static_cast<unsigned long long>(v.w);
    }

    atomicAdd(sink, local);
}

__device__ __forceinline__ static size_t cuda_gpu_bandwidth_ext_wrap_index(size_t index, size_t total_count)
{
    return index < total_count ? index : index - total_count;
}

__global__ static void cuda_gpu_bandwidth_ext_read_kernel(const uint4 *ptr,
                                                          size_t total_vec4_count,
                                                          size_t window_vec4_count,
                                                          size_t launch_index,
                                                          unsigned long long *sink)
{
    __shared__ unsigned long long block_sum[256];

    unsigned long long local = 0;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    size_t base = (launch_index * window_vec4_count) % total_vec4_count;
    for (size_t i = idx; i < window_vec4_count; i += stride) {
        size_t access_index = cuda_gpu_bandwidth_ext_wrap_index(base + i, total_vec4_count);
        uint4 v = ptr[access_index];
        local += static_cast<unsigned long long>(v.x);
        local += static_cast<unsigned long long>(v.y);
        local += static_cast<unsigned long long>(v.z);
        local += static_cast<unsigned long long>(v.w);
    }

    block_sum[threadIdx.x] = local;
    __syncthreads();

    for (unsigned offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + offset];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(sink, block_sum[0]);
}

__global__ static void cuda_gpu_bandwidth_ext_write_kernel(uint4 *ptr,
                                                           size_t total_vec4_count,
                                                           size_t window_vec4_count,
                                                           size_t launch_index,
                                                           unsigned seed)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    size_t base = (launch_index * window_vec4_count) % total_vec4_count;
    for (size_t i = idx; i < window_vec4_count; i += stride) {
        size_t access_index = cuda_gpu_bandwidth_ext_wrap_index(base + i, total_vec4_count);
        unsigned value_base = static_cast<unsigned>(i + launch_index + seed);
        ptr[access_index] = make_uint4(value_base,
                                       value_base ^ 0x9e3779b9u,
                                       value_base ^ 0x7f4a7c15u,
                                       value_base ^ 0x13579bdfu);
    }
}

__device__ __forceinline__ static uint4 cuda_gpu_bandwidth_ext_payload_value(size_t index,
                                                                             unsigned seed)
{
    unsigned value_base = static_cast<unsigned>(index) + seed;
    return make_uint4(value_base,
                      value_base ^ 0x9e3779b9u,
                      value_base ^ 0x7f4a7c15u,
                      value_base ^ 0x13579bdfu);
}

__global__ static void cuda_gpu_bandwidth_ext_verify_kernel(
    const uint4 *ptr,
    size_t count,
    unsigned seed,
    CudaGpuBandwidthExtPayloadResult *result)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < count; i += stride) {
        uint4 actual = ptr[i];
        uint4 expected = cuda_gpu_bandwidth_ext_payload_value(i, seed);
        if (actual.x == expected.x && actual.y == expected.y &&
            actual.z == expected.z && actual.w == expected.w)
            continue;

        atomicAdd(&result->mismatches, 1ull);
        if (atomicCAS(&result->first_index, ~0ull,
                      static_cast<unsigned long long>(i)) == ~0ull) {
            result->expected = expected;
            result->actual = actual;
        }
    }
}

void launch_cuda_gpu_bandwidth_ext_prime(uint4 *ptr, size_t count)
{
    cuda_gpu_bandwidth_ext_prime_kernel<<<320, 256>>>(ptr, count);
}

void launch_cuda_gpu_bandwidth_ext_l2_flush(const uint4 *ptr, size_t count, unsigned long long *sink)
{
    int blocks = static_cast<int>((count + 255) / 256);
    if (blocks == 0)
        blocks = 1;
    if (blocks > 4096)
        blocks = 4096;
    cuda_gpu_bandwidth_ext_l2_flush_kernel<<<blocks, 256>>>(ptr, count, sink);
}

void launch_cuda_gpu_bandwidth_ext_read(const uint4 *ptr,
                                        size_t total_vec4_count,
                                        size_t window_vec4_count,
                                        size_t launch_index,
                                        unsigned long long *sink)
{
    int blocks = static_cast<int>((window_vec4_count + 255) / 256);
    if (blocks == 0)
        blocks = 1;
    if (blocks > 4096)
        blocks = 4096;
    cuda_gpu_bandwidth_ext_read_kernel<<<blocks, 256>>>(ptr,
                                                        total_vec4_count,
                                                        window_vec4_count,
                                                        launch_index,
                                                        sink);
}

void launch_cuda_gpu_bandwidth_ext_write(uint4 *ptr,
                                         size_t total_vec4_count,
                                         size_t window_vec4_count,
                                         size_t launch_index,
                                         unsigned seed)
{
    int blocks = static_cast<int>((window_vec4_count + 255) / 256);
    if (blocks == 0)
        blocks = 1;
    if (blocks > 4096)
        blocks = 4096;
    cuda_gpu_bandwidth_ext_write_kernel<<<blocks, 256>>>(ptr,
                                                         total_vec4_count,
                                                         window_vec4_count,
                                                         launch_index,
                                                         seed);
}

void launch_cuda_gpu_bandwidth_ext_verify(const uint4 *ptr,
                                          size_t count,
                                          unsigned seed,
                                          CudaGpuBandwidthExtPayloadResult *result)
{
    int blocks = static_cast<int>((count + 255) / 256);
    if (blocks == 0)
        blocks = 1;
    if (blocks > 4096)
        blocks = 4096;
    cuda_gpu_bandwidth_ext_verify_kernel<<<blocks, 256>>>(ptr, count, seed, result);
}

#endif
