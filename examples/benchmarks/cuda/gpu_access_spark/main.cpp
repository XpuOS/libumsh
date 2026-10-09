#include "benchmark.hpp"

#ifdef __UMSH_BACKEND_CUDA

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <common/abseil_wrapper.hpp>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

ABSL_FLAG(bool, probe_only, false, "Allocate and print pointers, then exit");
ABSL_FLAG(bool, touch_only, false, "Allocate, touch full buffer once, then exit");
ABSL_FLAG(bool, pause_before_alloc, false, "Pause before cudaHostAlloc");
ABSL_FLAG(bool, pause_before_map, false, "Pause before cudaHostGetDevicePointer");
ABSL_FLAG(bool, pause_before_touch, false, "Pause after printing device_ptr and before first GPU touch");
ABSL_FLAG(bool, no_prime_full_buffer, false, "Do not initialize the full target buffer before testing");
ABSL_FLAG(size_t, buffer_bytes, CUDA_GPU_ACCESS_SPARK_DEFAULT_BUFFER_BYTES, "Target host buffer size");
ABSL_FLAG(int32_t, device, 0, "CUDA device index");
ABSL_FLAG(int32_t, warmup_divisor, 10, "Warmup iterations are max(iterations / warmup_divisor, min_warmup_iterations)");
ABSL_FLAG(size_t, min_warmup_iterations, 2, "Minimum warmup launches per size/type");
ABSL_FLAG(std::string, csv_out, "", "Optional CSV output path");

static void wait_for_enter(const char *label)
{
    printf("%s=1\n", label);
    std::fflush(stdout);
    (void)getchar();
}

static size_t warmup_iterations_for(size_t iterations, const CudaGpuAccessSparkOptions &options)
{
    if (options.warmup_divisor <= 0)
        return options.min_warmup_iterations;
    return std::max(iterations / static_cast<size_t>(options.warmup_divisor), options.min_warmup_iterations);
}

static double run_read_case(const uint4 *device_ptr,
                            size_t total_buffer_bytes,
                            size_t size_bytes,
                            size_t iterations,
                            size_t warmup_iterations,
                            unsigned long long *sink)
{
    size_t total_vec4_count = total_buffer_bytes / sizeof(uint4);
    size_t window_vec4_count = size_bytes / sizeof(uint4);

    CHECK_CUDA(cudaMemset(sink, 0, sizeof(*sink)));
    for (size_t launch = 0; launch < warmup_iterations; ++launch) {
        launch_cuda_gpu_access_spark_read(device_ptr,
                                          total_vec4_count,
                                          window_vec4_count,
                                          launch,
                                          sink);
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaMemset(sink, 0, sizeof(*sink)));
    CHECK_CUDA(cudaEventRecord(start));
    for (size_t launch = 0; launch < iterations; ++launch) {
        launch_cuda_gpu_access_spark_read(device_ptr,
                                          total_vec4_count,
                                          window_vec4_count,
                                          launch + warmup_iterations,
                                          sink);
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaEventDestroy(start));
    return static_cast<double>(ms);
}

static double run_write_case(uint4 *device_ptr,
                             size_t total_buffer_bytes,
                             size_t size_bytes,
                             size_t iterations,
                             size_t warmup_iterations)
{
    size_t total_vec4_count = total_buffer_bytes / sizeof(uint4);
    size_t window_vec4_count = size_bytes / sizeof(uint4);

    for (size_t launch = 0; launch < warmup_iterations; ++launch) {
        launch_cuda_gpu_access_spark_write(device_ptr,
                                           total_vec4_count,
                                           window_vec4_count,
                                           launch,
                                           0x1000u);
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (size_t launch = 0; launch < iterations; ++launch) {
        launch_cuda_gpu_access_spark_write(device_ptr,
                                           total_vec4_count,
                                           window_vec4_count,
                                           launch + warmup_iterations,
                                           0x2000u);
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaEventDestroy(start));
    return static_cast<double>(ms);
}

static uint4 payload_value(size_t index, unsigned seed)
{
    unsigned value_base = static_cast<unsigned>(index) + seed;
    return make_uint4(value_base,
                      value_base ^ 0x9e3779b9u,
                      value_base ^ 0x7f4a7c15u,
                      value_base ^ 0x13579bdfu);
}

static bool payload_equal(const uint4 &lhs, const uint4 &rhs)
{
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w;
}

static bool verify_payload_transfers(uint4 *host_ptr, uint4 *device_ptr, size_t bytes)
{
    constexpr unsigned kCpuToGpuSeed = 0x51a70000u;
    constexpr unsigned kGpuToCpuSeed = 0xa19e0000u;
    const size_t count = bytes / sizeof(uint4);

    for (size_t i = 0; i < count; ++i)
        host_ptr[i] = payload_value(i, kCpuToGpuSeed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    CudaGpuAccessSparkPayloadResult initial = {};
    initial.first_index = ~0ull;
    CudaGpuAccessSparkPayloadResult observed = {};
    CudaGpuAccessSparkPayloadResult *device_result = nullptr;
    CHECK_CUDA(cudaMalloc(&device_result, sizeof(*device_result)));
    CHECK_CUDA(cudaMemcpy(device_result, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    launch_cuda_gpu_access_spark_verify(device_ptr, count, kCpuToGpuSeed, device_result);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaMemcpy(&observed, device_result, sizeof(observed), cudaMemcpyDeviceToHost));

    bool cpu_to_gpu_ok = observed.mismatches == 0;
    printf("PAYLOAD_VERIFY_CPU_TO_GPU=%s bytes=%zu mismatches=%llu",
           cpu_to_gpu_ok ? "PASS" : "FAIL", bytes, observed.mismatches);
    if (!cpu_to_gpu_ok) {
        printf(" first_mismatch=%llu expected=%08x:%08x:%08x:%08x actual=%08x:%08x:%08x:%08x",
               observed.first_index,
               observed.expected.x, observed.expected.y, observed.expected.z, observed.expected.w,
               observed.actual.x, observed.actual.y, observed.actual.z, observed.actual.w);
    }
    printf("\n");

    launch_cuda_gpu_access_spark_write(device_ptr, count, count, 0, kGpuToCpuSeed);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::atomic_thread_fence(std::memory_order_seq_cst);

    unsigned long long cpu_mismatches = 0;
    size_t first_index = 0;
    uint4 first_expected = {};
    uint4 first_actual = {};
    const volatile uint4 *cpu_view = host_ptr;
    for (size_t i = 0; i < count; ++i) {
        uint4 actual = make_uint4(cpu_view[i].x, cpu_view[i].y, cpu_view[i].z, cpu_view[i].w);
        uint4 expected = payload_value(i, kGpuToCpuSeed);
        if (payload_equal(actual, expected))
            continue;
        if (cpu_mismatches == 0) {
            first_index = i;
            first_expected = expected;
            first_actual = actual;
        }
        ++cpu_mismatches;
    }

    bool gpu_to_cpu_ok = cpu_mismatches == 0;
    printf("PAYLOAD_VERIFY_GPU_TO_CPU=%s bytes=%zu mismatches=%llu",
           gpu_to_cpu_ok ? "PASS" : "FAIL", bytes, cpu_mismatches);
    if (!gpu_to_cpu_ok) {
        printf(" first_mismatch=%zu expected=%08x:%08x:%08x:%08x actual=%08x:%08x:%08x:%08x",
               first_index,
               first_expected.x, first_expected.y, first_expected.z, first_expected.w,
               first_actual.x, first_actual.y, first_actual.z, first_actual.w);
    }
    printf("\n");

    CHECK_CUDA(cudaFree(device_result));
    bool ok = cpu_to_gpu_ok && gpu_to_cpu_ok;
    printf("PAYLOAD_VERIFY=%s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

static void append_result(std::vector<CudaGpuAccessSparkCaseResult> *results,
                          const char *type,
                          size_t size_bytes,
                          size_t iterations,
                          size_t warmup_iterations,
                          double total_ms)
{
    double avg_ms = total_ms / static_cast<double>(iterations);
    double bandwidth_gb_s =
        (static_cast<double>(size_bytes) * static_cast<double>(iterations)) /
        (total_ms * 1.0e6);

    results->push_back({
        .type = type,
        .size_bytes = size_bytes,
        .iterations = iterations,
        .warmup_iterations = warmup_iterations,
        .total_ms = total_ms,
        .avg_ms = avg_ms,
        .bandwidth_gb_s = bandwidth_gb_s,
    });
}

int main(int argc, char **argv)
{
    absl::ParseCommandLine(argc, argv);
    absl::InitializeLog();

    CudaGpuAccessSparkOptions options;
    options.probe_only = absl::GetFlag(FLAGS_probe_only);
    options.touch_only = absl::GetFlag(FLAGS_touch_only);
    options.pause_before_alloc = absl::GetFlag(FLAGS_pause_before_alloc);
    options.pause_before_map = absl::GetFlag(FLAGS_pause_before_map);
    options.pause_before_touch = absl::GetFlag(FLAGS_pause_before_touch);
    options.prime_full_buffer = !absl::GetFlag(FLAGS_no_prime_full_buffer);
    options.buffer_bytes = absl::GetFlag(FLAGS_buffer_bytes);
    options.device = absl::GetFlag(FLAGS_device);
    options.warmup_divisor = absl::GetFlag(FLAGS_warmup_divisor);
    options.min_warmup_iterations = absl::GetFlag(FLAGS_min_warmup_iterations);
    options.csv_out = absl::GetFlag(FLAGS_csv_out);

    if (options.buffer_bytes == 0 || (options.buffer_bytes % (2 * CUDA_GPU_ACCESS_SPARK_MB)) != 0) {
        fprintf(stderr, "--buffer_bytes must be a positive multiple of 2 MiB\n");
        return EXIT_FAILURE;
    }
    if (options.buffer_bytes < CUDA_GPU_ACCESS_SPARK_GB) {
        fprintf(stderr, "--buffer_bytes must be at least 1 GiB for the requested size sweep\n");
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaSetDevice(options.device));

    cudaDeviceProp prop = {};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, options.device));

    if (options.pause_before_alloc)
        wait_for_enter("pause_before_alloc");

    void *host_ptr = nullptr;
    CHECK_CUDA(cudaHostAlloc(&host_ptr,
                             options.buffer_bytes,
                             cudaHostAllocMapped | cudaHostAllocWriteCombined));

    printf("device_name=%s\n", prop.name);
    printf("buffer_bytes=%zu\n", options.buffer_bytes);
    printf("host_ptr=%p\n", host_ptr);
    printf("prime_full_buffer=%d\n", options.prime_full_buffer ? 1 : 0);
    printf("warmup_divisor=%d\n", options.warmup_divisor);
    printf("min_warmup_iterations=%zu\n", options.min_warmup_iterations);
    std::fflush(stdout);

    if (options.pause_before_map)
        wait_for_enter("pause_before_map");

    void *device_ptr_void = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&device_ptr_void, host_ptr, 0));

    printf("device_ptr=%p\n", device_ptr_void);
    std::fflush(stdout);

    if (options.probe_only) {
        CHECK_CUDA(cudaFreeHost(host_ptr));
        return 0;
    }

    if (options.pause_before_touch)
        wait_for_enter("pause_before_touch");

    uint4 *device_ptr = static_cast<uint4 *>(device_ptr_void);
    if (options.touch_only) {
        if (options.prime_full_buffer) {
            size_t vec4_count = options.buffer_bytes / sizeof(uint4);
            launch_cuda_gpu_access_spark_prime(device_ptr, vec4_count);
            CHECK_CUDA(cudaPeekAtLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            printf("full_buffer_touch=1\n");
            printf("elements=%zu\n", vec4_count);
            std::fflush(stdout);
        }
        CHECK_CUDA(cudaFreeHost(host_ptr));
        return 0;
    }

    if (!verify_payload_transfers(static_cast<uint4 *>(host_ptr), device_ptr,
                                  options.buffer_bytes)) {
        CHECK_CUDA(cudaFreeHost(host_ptr));
        return EXIT_FAILURE;
    }

    if (options.prime_full_buffer) {
        size_t vec4_count = options.buffer_bytes / sizeof(uint4);
        launch_cuda_gpu_access_spark_prime(device_ptr, vec4_count);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        printf("full_buffer_touch=1\n");
        printf("elements=%zu\n", vec4_count);
        std::fflush(stdout);
    }

    unsigned long long *read_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&read_sink, sizeof(*read_sink)));

    std::vector<CudaGpuAccessSparkCaseResult> results;
    results.reserve(std::size(kCudaGpuAccessSparkSizeIterations) * 2);

    for (const auto &entry : kCudaGpuAccessSparkSizeIterations) {
        size_t warmup_iterations = warmup_iterations_for(entry.iterations, options);

        double read_ms = run_read_case(device_ptr,
                                       options.buffer_bytes,
                                       entry.size_bytes,
                                       entry.iterations,
                                       warmup_iterations,
                                       read_sink);
        append_result(&results, "read", entry.size_bytes, entry.iterations, warmup_iterations, read_ms);

        double write_ms = run_write_case(device_ptr,
                                         options.buffer_bytes,
                                         entry.size_bytes,
                                         entry.iterations,
                                         warmup_iterations);
        append_result(&results, "write", entry.size_bytes, entry.iterations, warmup_iterations, write_ms);
    }

    FILE *csv = stdout;
    if (!options.csv_out.empty()) {
        csv = fopen(options.csv_out.c_str(), "w");
        if (csv == nullptr) {
            perror("fopen csv_out");
            CHECK_CUDA(cudaFree(read_sink));
            CHECK_CUDA(cudaFreeHost(host_ptr));
            return EXIT_FAILURE;
        }
    }

    fprintf(csv, "type,size_bytes,iterations,warmup_iterations,total_ms,avg_ms,bandwidth_gb_s\n");
    for (const auto &row : results) {
        fprintf(csv, "%s,%zu,%zu,%zu,%.6f,%.9f,%.6f\n",
                row.type,
                row.size_bytes,
                row.iterations,
                row.warmup_iterations,
                row.total_ms,
                row.avg_ms,
                row.bandwidth_gb_s);
    }

    if (csv != stdout)
        fclose(csv);

    CHECK_CUDA(cudaFree(read_sink));
    CHECK_CUDA(cudaFreeHost(host_ptr));
    return 0;
}

#endif
