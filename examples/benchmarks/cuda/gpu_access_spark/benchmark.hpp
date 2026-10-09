#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <cuda_runtime.h>

#include <cstddef>
#include <string>

constexpr size_t CUDA_GPU_ACCESS_SPARK_KB = 1024ull;
constexpr size_t CUDA_GPU_ACCESS_SPARK_MB = 1024ull * CUDA_GPU_ACCESS_SPARK_KB;
constexpr size_t CUDA_GPU_ACCESS_SPARK_GB = 1024ull * CUDA_GPU_ACCESS_SPARK_MB;

constexpr size_t CUDA_GPU_ACCESS_SPARK_DEFAULT_BUFFER_BYTES = CUDA_GPU_ACCESS_SPARK_GB;

struct CudaGpuAccessSparkSizeIteration {
    size_t size_bytes;
    size_t iterations;
};

static constexpr CudaGpuAccessSparkSizeIteration kCudaGpuAccessSparkSizeIterations[] = {
    { 64, 10000 },
    { 256, 10000 },
    { 1 * CUDA_GPU_ACCESS_SPARK_KB, 10000 },
    { 4 * CUDA_GPU_ACCESS_SPARK_KB, 10000 },
    { 64 * CUDA_GPU_ACCESS_SPARK_KB, 10000 },
    { 1 * CUDA_GPU_ACCESS_SPARK_MB, 1000 },
    { 4 * CUDA_GPU_ACCESS_SPARK_MB, 1000 },
    { 64 * CUDA_GPU_ACCESS_SPARK_MB, 100 },
    { 256 * CUDA_GPU_ACCESS_SPARK_MB, 100 },
    { 1 * CUDA_GPU_ACCESS_SPARK_GB, 10 },
};

struct CudaGpuAccessSparkOptions {
    bool probe_only = false;
    bool touch_only = false;
    bool pause_before_alloc = false;
    bool pause_before_map = false;
    bool pause_before_touch = false;
    bool prime_full_buffer = true;
    size_t buffer_bytes = CUDA_GPU_ACCESS_SPARK_DEFAULT_BUFFER_BYTES;
    int device = 0;
    int warmup_divisor = 10;
    size_t min_warmup_iterations = 2;
    std::string csv_out;
};

struct CudaGpuAccessSparkCaseResult {
    const char *type = nullptr;
    size_t size_bytes = 0;
    size_t iterations = 0;
    size_t warmup_iterations = 0;
    double total_ms = 0.0;
    double avg_ms = 0.0;
    double bandwidth_gb_s = 0.0;
};

struct CudaGpuAccessSparkPayloadResult {
    unsigned long long mismatches = 0;
    unsigned long long first_index = ~0ull;
    uint4 expected = {};
    uint4 actual = {};
};

void launch_cuda_gpu_access_spark_prime(uint4 *ptr, size_t count);
void launch_cuda_gpu_access_spark_read(const uint4 *ptr,
                                       size_t total_vec4_count,
                                       size_t window_vec4_count,
                                       size_t launch_index,
                                       unsigned long long *sink);
void launch_cuda_gpu_access_spark_write(uint4 *ptr,
                                        size_t total_vec4_count,
                                        size_t window_vec4_count,
                                        size_t launch_index,
                                        unsigned seed);
void launch_cuda_gpu_access_spark_verify(const uint4 *ptr,
                                         size_t count,
                                         unsigned seed,
                                         CudaGpuAccessSparkPayloadResult *result);

#endif
