#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

constexpr size_t CUDA_GPU_BW_EXT_KB = 1024ull;
constexpr size_t CUDA_GPU_BW_EXT_MB = 1024ull * CUDA_GPU_BW_EXT_KB;
constexpr size_t CUDA_GPU_BW_EXT_GB = 1024ull * CUDA_GPU_BW_EXT_MB;

constexpr size_t CUDA_GPU_BW_EXT_DEFAULT_BUFFER_BYTES = 1024ull * 1024ull * 1024ull;
constexpr size_t CUDA_GPU_BW_EXT_DEFAULT_L2_FLUSH_BYTES = 128ull * CUDA_GPU_BW_EXT_MB;

struct CudaGpuBandwidthExtSizeIteration {
    size_t size_bytes;
    size_t iterations;
};

static constexpr CudaGpuBandwidthExtSizeIteration kCudaGpuBandwidthExtSizeIterations[] = {
    { 64, 500 },
    { 256, 500 },
    { 1 * CUDA_GPU_BW_EXT_KB, 500 },
    { 4 * CUDA_GPU_BW_EXT_KB, 500 },
    { 64 * CUDA_GPU_BW_EXT_KB, 200 },
    { 1 * CUDA_GPU_BW_EXT_MB, 100 },
    { 4 * CUDA_GPU_BW_EXT_MB, 50 },
    { 64 * CUDA_GPU_BW_EXT_MB, 10 },
    { 256 * CUDA_GPU_BW_EXT_MB, 5 },
    { 512 * CUDA_GPU_BW_EXT_MB, 3 },
    { 1 * CUDA_GPU_BW_EXT_GB, 2 },
};

struct CudaGpuBandwidthExtOptions {
    bool probe_only = false;
    bool touch_only = false;
    bool pause_before_alloc = false;
    bool pause_before_map = false;
    bool pause_after_alloc = false;
    bool discover_alias_stage = false;
    bool prime_full_buffer = true;
    bool flush_l2_before_each_launch = true;
    size_t buffer_bytes = CUDA_GPU_BW_EXT_DEFAULT_BUFFER_BYTES;
    size_t l2_flush_bytes = CUDA_GPU_BW_EXT_DEFAULT_L2_FLUSH_BYTES;
    int device = 0;
    int warmup_launches = 1;
    int measured_launches = 1;
    std::string csv_out;
};

struct CudaGpuBandwidthExtCaseResult {
    const char *type = nullptr;
    size_t size_bytes = 0;
    size_t launches_per_batch = 0;
    size_t measured_batches = 0;
    size_t total_launches = 0;
    double total_ms = 0.0;
    double avg_ms = 0.0;
    double bandwidth_gb_s = 0.0;
};

struct CudaGpuBandwidthExtPayloadResult {
    unsigned long long mismatches = 0;
    unsigned long long first_index = ~0ull;
    uint4 expected = {};
    uint4 actual = {};
};

void launch_cuda_gpu_bandwidth_ext_prime(uint4 *ptr, size_t count);
void launch_cuda_gpu_bandwidth_ext_l2_flush(const uint4 *ptr, size_t count, unsigned long long *sink);
void launch_cuda_gpu_bandwidth_ext_read(const uint4 *ptr,
                                        size_t total_vec4_count,
                                        size_t window_vec4_count,
                                        size_t launch_index,
                                        unsigned long long *sink);
void launch_cuda_gpu_bandwidth_ext_write(uint4 *ptr,
                                         size_t total_vec4_count,
                                         size_t window_vec4_count,
                                         size_t launch_index,
                                         unsigned seed);
void launch_cuda_gpu_bandwidth_ext_verify(const uint4 *ptr,
                                          size_t count,
                                          unsigned seed,
                                          CudaGpuBandwidthExtPayloadResult *result);

#endif
