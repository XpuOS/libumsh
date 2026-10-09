#include "benchmark.hpp"

#ifdef __UMSH_BACKEND_CUDA

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
ABSL_FLAG(bool, pause_after_alloc, false, "Pause after allocation and mapping");
ABSL_FLAG(bool, no_prime_full_buffer, false, "Do not initialize full target buffer before testing");
ABSL_FLAG(bool, no_l2_flush, false, "Disable L2 flush before each launch");
ABSL_FLAG(size_t, buffer_bytes, CUDA_GPU_BW_EXT_DEFAULT_BUFFER_BYTES, "Target host buffer size");
ABSL_FLAG(size_t, l2_flush_bytes, CUDA_GPU_BW_EXT_DEFAULT_L2_FLUSH_BYTES, "Device-memory L2 flush buffer size");
ABSL_FLAG(int32_t, device, 0, "CUDA device index");
ABSL_FLAG(int32_t, warmup_launches, 1, "Warmup launch count per case");
ABSL_FLAG(int32_t, measured_launches, 1, "Repeated measured batches per case");
ABSL_FLAG(std::string, csv_out, "", "Optional CSV output path");

static int choose_grid_size(size_t vec4_count)
{
    size_t blocks = (vec4_count + 255) / 256;
    if (blocks == 0)
        blocks = 1;
    if (blocks > 4096)
        blocks = 4096;
    return static_cast<int>(blocks);
}

static void flush_l2_if_enabled(const uint4 *flush_buffer,
                                size_t flush_vec4_count,
                                unsigned long long *flush_sink,
                                bool enabled)
{
    if (!enabled)
        return;

    CHECK_CUDA(cudaMemset(flush_sink, 0, sizeof(*flush_sink)));
    launch_cuda_gpu_bandwidth_ext_l2_flush(flush_buffer, flush_vec4_count, flush_sink);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
}

static double run_read_batch(const uint4 *device_ptr,
                             const uint4 *flush_buffer,
                             size_t flush_vec4_count,
                             unsigned long long *flush_sink,
                             bool flush_l2_before_each_launch,
                             size_t total_buffer_bytes,
                             size_t size_bytes,
                             size_t launches_per_batch,
                             size_t measured_batches,
                             int warmup_launches)
{
    size_t total_vec4_count = total_buffer_bytes / sizeof(uint4);
    size_t window_vec4_count = size_bytes / sizeof(uint4);
    unsigned long long *device_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&device_sink, sizeof(*device_sink)));

    float total_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (size_t launch = 0; launch < static_cast<size_t>(warmup_launches); ++launch) {
        flush_l2_if_enabled(flush_buffer, flush_vec4_count, flush_sink, flush_l2_before_each_launch);
        CHECK_CUDA(cudaMemset(device_sink, 0, sizeof(*device_sink)));
        launch_cuda_gpu_bandwidth_ext_read(device_ptr,
                                           total_vec4_count,
                                           window_vec4_count,
                                           launch,
                                           device_sink);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    for (size_t batch = 0; batch < measured_batches; ++batch) {
        for (size_t launch = 0; launch < launches_per_batch; ++launch) {
            size_t launch_index = static_cast<size_t>(warmup_launches) +
                                  batch * launches_per_batch + launch;
            flush_l2_if_enabled(flush_buffer, flush_vec4_count, flush_sink,
                                flush_l2_before_each_launch);
            CHECK_CUDA(cudaMemset(device_sink, 0, sizeof(*device_sink)));
            CHECK_CUDA(cudaEventRecord(start));
            launch_cuda_gpu_bandwidth_ext_read(device_ptr,
                                               total_vec4_count,
                                               window_vec4_count,
                                               launch_index,
                                               device_sink);
            CHECK_CUDA(cudaPeekAtLastError());
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            total_ms += ms;
        }
    }

    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaFree(device_sink));
    return total_ms;
}

static double run_write_batch(uint4 *device_ptr,
                              const uint4 *flush_buffer,
                              size_t flush_vec4_count,
                              unsigned long long *flush_sink,
                              bool flush_l2_before_each_launch,
                              size_t total_buffer_bytes,
                              size_t size_bytes,
                              size_t launches_per_batch,
                              size_t measured_batches,
                              int warmup_launches)
{
    size_t total_vec4_count = total_buffer_bytes / sizeof(uint4);
    size_t window_vec4_count = size_bytes / sizeof(uint4);

    float total_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (size_t launch = 0; launch < static_cast<size_t>(warmup_launches); ++launch) {
        flush_l2_if_enabled(flush_buffer, flush_vec4_count, flush_sink, flush_l2_before_each_launch);
        launch_cuda_gpu_bandwidth_ext_write(device_ptr,
                                            total_vec4_count,
                                            window_vec4_count,
                                            launch,
                                            0x1000u);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    for (size_t batch = 0; batch < measured_batches; ++batch) {
        for (size_t launch = 0; launch < launches_per_batch; ++launch) {
            size_t launch_index = static_cast<size_t>(warmup_launches) +
                                  batch * launches_per_batch + launch;
            flush_l2_if_enabled(flush_buffer, flush_vec4_count, flush_sink,
                                flush_l2_before_each_launch);
            CHECK_CUDA(cudaEventRecord(start));
            launch_cuda_gpu_bandwidth_ext_write(device_ptr,
                                                total_vec4_count,
                                                window_vec4_count,
                                                launch_index,
                                                0x2000u);
            CHECK_CUDA(cudaPeekAtLastError());
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            total_ms += ms;
        }
    }

    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaEventDestroy(start));
    return total_ms;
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

    CudaGpuBandwidthExtPayloadResult initial = {};
    initial.first_index = ~0ull;
    CudaGpuBandwidthExtPayloadResult observed = {};
    CudaGpuBandwidthExtPayloadResult *device_result = nullptr;
    CHECK_CUDA(cudaMalloc(&device_result, sizeof(*device_result)));
    CHECK_CUDA(cudaMemcpy(device_result, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    launch_cuda_gpu_bandwidth_ext_verify(device_ptr, count, kCpuToGpuSeed, device_result);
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

    launch_cuda_gpu_bandwidth_ext_write(device_ptr, count, count, 0, kGpuToCpuSeed);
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

int main(int argc, char **argv)
{
    absl::ParseCommandLine(argc, argv);
    absl::InitializeLog();

    CudaGpuBandwidthExtOptions options;
    options.probe_only = absl::GetFlag(FLAGS_probe_only);
    options.touch_only = absl::GetFlag(FLAGS_touch_only);
    options.pause_before_alloc = absl::GetFlag(FLAGS_pause_before_alloc);
    options.pause_before_map = absl::GetFlag(FLAGS_pause_before_map);
    options.pause_after_alloc = absl::GetFlag(FLAGS_pause_after_alloc);
    options.prime_full_buffer = !absl::GetFlag(FLAGS_no_prime_full_buffer);
    options.flush_l2_before_each_launch = !absl::GetFlag(FLAGS_no_l2_flush);
    options.buffer_bytes = absl::GetFlag(FLAGS_buffer_bytes);
    options.l2_flush_bytes = absl::GetFlag(FLAGS_l2_flush_bytes);
    options.device = absl::GetFlag(FLAGS_device);
    options.warmup_launches = absl::GetFlag(FLAGS_warmup_launches);
    options.measured_launches = absl::GetFlag(FLAGS_measured_launches);
    options.csv_out = absl::GetFlag(FLAGS_csv_out);

    if (options.buffer_bytes == 0 || (options.buffer_bytes % (2 * CUDA_GPU_BW_EXT_MB)) != 0) {
        fprintf(stderr, "--buffer_bytes must be a positive multiple of 2 MiB\n");
        return EXIT_FAILURE;
    }
    if (options.l2_flush_bytes == 0 || (options.l2_flush_bytes % sizeof(uint4)) != 0) {
        fprintf(stderr, "--l2_flush_bytes must be positive and aligned to %zu bytes\n", sizeof(uint4));
        return EXIT_FAILURE;
    }
    if (options.warmup_launches < 0 || options.measured_launches <= 0) {
        fprintf(stderr, "--warmup_launches must be >= 0 and --measured_launches > 0\n");
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaSetDevice(options.device));

    cudaDeviceProp prop = {};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, options.device));

    if (options.pause_before_alloc)
        (void)getchar();

    void *host_ptr = nullptr;
    CHECK_CUDA(cudaHostAlloc(&host_ptr,
                             options.buffer_bytes,
                             cudaHostAllocMapped | cudaHostAllocWriteCombined));

    printf("device_name=%s\n", prop.name);
    printf("buffer_bytes=%zu\n", options.buffer_bytes);
    printf("host_ptr=%p\n", host_ptr);
    printf("warmup_launches=%d\n", options.warmup_launches);
    printf("measured_launches=%d\n", options.measured_launches);
    printf("prime_full_buffer=%d\n", options.prime_full_buffer ? 1 : 0);
    printf("touch_only=%d\n", options.touch_only ? 1 : 0);
    printf("flush_l2_before_each_launch=%d\n", options.flush_l2_before_each_launch ? 1 : 0);
    printf("l2_flush_bytes=%zu\n", options.l2_flush_bytes);
    printf("pause_before_alloc=%d\n", options.pause_before_alloc ? 1 : 0);
    printf("pause_before_map=%d\n", options.pause_before_map ? 1 : 0);
    printf("pause_after_alloc=%d\n", options.pause_after_alloc ? 1 : 0);
    std::fflush(stdout);

    if (options.pause_before_map)
        (void)getchar();

    void *device_ptr_void = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&device_ptr_void, host_ptr, 0));

    printf("device_ptr=%p\n", device_ptr_void);
    std::fflush(stdout);

    if (options.probe_only) {
        CHECK_CUDA(cudaFreeHost(host_ptr));
        return 0;
    }

    if (options.pause_after_alloc)
        (void)getchar();

    uint4 *device_ptr = static_cast<uint4 *>(device_ptr_void);
    if (options.touch_only) {
        if (options.prime_full_buffer) {
            size_t vec4_count = options.buffer_bytes / sizeof(uint4);
            launch_cuda_gpu_bandwidth_ext_prime(device_ptr, vec4_count);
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
        launch_cuda_gpu_bandwidth_ext_prime(device_ptr, vec4_count);
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        printf("full_buffer_touch=1\n");
        printf("elements=%zu\n", vec4_count);
        std::fflush(stdout);
    }

    uint4 *flush_buffer = nullptr;
    unsigned long long *flush_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&flush_buffer, options.l2_flush_bytes));
    CHECK_CUDA(cudaMalloc(&flush_sink, sizeof(*flush_sink)));
    launch_cuda_gpu_bandwidth_ext_prime(flush_buffer, options.l2_flush_bytes / sizeof(uint4));
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<CudaGpuBandwidthExtCaseResult> results;
    results.reserve(std::size(kCudaGpuBandwidthExtSizeIterations) * 2);

    for (const auto &entry : kCudaGpuBandwidthExtSizeIterations) {
        if (entry.size_bytes > options.buffer_bytes)
            continue;

        double read_ms = run_read_batch(device_ptr,
                                        flush_buffer,
                                        options.l2_flush_bytes / sizeof(uint4),
                                        flush_sink,
                                        options.flush_l2_before_each_launch,
                                        options.buffer_bytes,
                                        entry.size_bytes,
                                        entry.iterations,
                                        static_cast<size_t>(options.measured_launches),
                                        options.warmup_launches);
        size_t read_total_launches = entry.iterations *
                                     static_cast<size_t>(options.measured_launches);
        double read_gb_s =
            (static_cast<double>(entry.size_bytes) * static_cast<double>(read_total_launches)) /
            (read_ms * 1.0e6);
        results.push_back({"read", entry.size_bytes, entry.iterations,
                           static_cast<size_t>(options.measured_launches),
                           read_total_launches, read_ms,
                           read_ms / static_cast<double>(read_total_launches), read_gb_s});

        double write_ms = run_write_batch(device_ptr,
                                          flush_buffer,
                                          options.l2_flush_bytes / sizeof(uint4),
                                          flush_sink,
                                          options.flush_l2_before_each_launch,
                                          options.buffer_bytes,
                                          entry.size_bytes,
                                          entry.iterations,
                                          static_cast<size_t>(options.measured_launches),
                                          options.warmup_launches);
        size_t write_total_launches = entry.iterations *
                                      static_cast<size_t>(options.measured_launches);
        double write_gb_s =
            (static_cast<double>(entry.size_bytes) * static_cast<double>(write_total_launches)) /
            (write_ms * 1.0e6);
        results.push_back({"write", entry.size_bytes, entry.iterations,
                           static_cast<size_t>(options.measured_launches),
                           write_total_launches, write_ms,
                           write_ms / static_cast<double>(write_total_launches), write_gb_s});
    }

    FILE *csv = stdout;
    if (!options.csv_out.empty()) {
        csv = fopen(options.csv_out.c_str(), "w");
        if (csv == nullptr) {
            perror("fopen csv_out");
            CHECK_CUDA(cudaFree(flush_sink));
            CHECK_CUDA(cudaFree(flush_buffer));
            CHECK_CUDA(cudaFreeHost(host_ptr));
            return EXIT_FAILURE;
        }
    }

    fprintf(csv,
            "type,size_bytes,iterations,measured_launches,launches_per_batch,"
            "measured_batches,total_launches,total_ms,avg_ms,bandwidth_gb_s\n");
    for (const auto &row : results) {
        fprintf(csv, "%s,%zu,%zu,%zu,%zu,%zu,%zu,%.6f,%.9f,%.6f\n",
                row.type,
                row.size_bytes,
                row.launches_per_batch,
                row.measured_batches,
                row.launches_per_batch,
                row.measured_batches,
                row.total_launches,
                row.total_ms,
                row.avg_ms,
                row.bandwidth_gb_s);
    }

    if (csv != stdout)
        fclose(csv);

    CHECK_CUDA(cudaFree(flush_sink));
    CHECK_CUDA(cudaFree(flush_buffer));
    CHECK_CUDA(cudaFreeHost(host_ptr));
    return 0;
}

#endif
