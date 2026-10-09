#include "benchmark.hpp"
#include <map>
#include <string>
#include <memory>
#include <vector>
#include <limits>
#include <cmath>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <umsh/core/core.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>

using namespace umsh::testing::raw::cuda;

ABSL_FLAG(std::string, output, "results/cuda_gpu_write_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

extern cudaError_t launch_gpu_write_kernel(int blocks, int threads,
                                           long* buffer, size_t count,
                                           long val,
                                           CudaRawStoreOp store_op,
                                           CudaRawFence post_write_fence);

std::unique_ptr<CudaBenchmark::TestResult> CudaGpuWriteBenchmark::run_case(const CudaBenchmark::TestCase& base_case) {
    const auto& test = static_cast<const GpuWriteTest&>(base_case);
    ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
              << ", Write Type=" << get_write_type_name(test.type);

    auto result = std::make_unique<GpuWriteResult>();
    result->test = test;
    bool failed = false;
    auto record_error = [&](std::string stage, std::error_code error,
                            std::string detail) {
        ULOG(ERROR) << stage << " failed: " << detail;
        if (!failed) {
            result->status = std::unexpected(error);
            result->failure_stage = std::move(stage);
            result->error_detail = std::move(detail);
        } else {
            result->failure_stage += "+" + stage;
            result->error_detail += ";" + stage + ":" + detail;
        }
        failed = true;
    };
    auto check_cuda = [&](cudaError_t error, std::string stage) {
        if (error == cudaSuccess) return true;
        record_error(std::move(stage),
                     std::make_error_code(std::errc::io_error),
                     cudaGetErrorString(error));
        return false;
    };

    bool affinity_bound = false;
    bool memory_bound = false;
    bool work_submitted = false;
    SharedMemory device_mem;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    double latency_ms = 0.0;
    double bandwidth_gbs = 0.0;

    do {
        if (test.buffer_size == 0 ||
            test.buffer_size % sizeof(long) != 0 || test.iterations == 0) {
            record_error("validate_test",
                         std::make_error_code(std::errc::invalid_argument),
                         "buffer size must be a nonzero long multiple and iterations must be nonzero");
            break;
        }

        auto affinity_result = m_core_manager->bind();
        if (!affinity_result) {
            record_error("affinity_bind", affinity_result.error(),
                         affinity_result.error().message());
            break;
        }
        affinity_bound = true;

        auto runtime_coherency = m_core->runtime_default_coherency();
        if (!runtime_coherency) {
            record_error("runtime_coherency", runtime_coherency.error(),
                         runtime_coherency.error().message());
            break;
        }
        auto device_mem_result = m_core->bind(
            test.buffer_size,
            umsh::binding::BindOptions{
                .page_size = umsh::binding::PageSize::THP,
                .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
                .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
                .coherency = *runtime_coherency,
            }
        );
        if (!device_mem_result) {
            record_error("memory_bind", device_mem_result.error(),
                         device_mem_result.error().message());
            break;
        }
        device_mem = std::move(*device_mem_result);
        memory_bound = true;
        auto* device_pointer = static_cast<long*>(device_mem.device_ptr);

        if (!check_cuda(cudaMemset(device_pointer, 0, test.buffer_size),
                        "cuda_memset")) {
            break;
        }
        work_submitted = true;
        if (!check_cuda(cudaDeviceSynchronize(),
                        "cuda_memset_completion")) {
            break;
        }
        work_submitted = false;

        CudaRawStoreOp store_op = CudaRawStoreOp::StGlobal;
        CudaRawFence post_write_fence = CudaRawFence::None;
        switch (test.type) {
            case WriteType::StGlobal:
                break;
            case WriteType::StCg:
                store_op = CudaRawStoreOp::StCg;
                break;
            case WriteType::StWt:
                store_op = CudaRawStoreOp::StWt;
                break;
            case WriteType::StGlobalSystemFence:
                post_write_fence = CudaRawFence::System;
                break;
            case WriteType::StGlobalDeviceFence:
                post_write_fence = CudaRawFence::Device;
                break;
        }

        constexpr int threads_per_block = 256;
        const size_t count = test.buffer_size / sizeof(long);
        const size_t blocks =
            (count + static_cast<size_t>(threads_per_block) - 1) /
            static_cast<size_t>(threads_per_block);
        if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
            record_error("validate_launch_geometry",
                         std::make_error_code(std::errc::value_too_large),
                         "grid dimension exceeds int range");
            break;
        }
        const int blocks_per_grid = static_cast<int>(blocks);

        if (!check_cuda(cudaEventCreate(&start), "cuda_event_create_start")) {
            break;
        }
        if (!check_cuda(cudaEventCreate(&stop), "cuda_event_create_stop")) {
            break;
        }

        for (size_t i = 0; i < test.warmup; ++i) {
            if (!check_cuda(
                    launch_gpu_write_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        count, static_cast<long>(i), store_op,
                        post_write_fence),
                    "warmup_launch_" + std::to_string(i))) {
                break;
            }
            work_submitted = true;
        }
        if (failed) break;
        if (!check_cuda(cudaDeviceSynchronize(), "warmup_completion")) {
            break;
        }
        work_submitted = false;

        if (!check_cuda(cudaEventRecord(start), "cuda_event_record_start")) {
            break;
        }
        for (size_t i = 0; i < test.iterations; ++i) {
            if (!check_cuda(
                    launch_gpu_write_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        count, static_cast<long>(i), store_op,
                        post_write_fence),
                    "measurement_launch_" + std::to_string(i))) {
                break;
            }
            work_submitted = true;
        }
        if (failed) break;
        if (!check_cuda(cudaEventRecord(stop), "cuda_event_record_stop")) {
            break;
        }
        if (!check_cuda(cudaEventSynchronize(stop),
                        "measurement_completion")) {
            break;
        }
        work_submitted = false;

        float milliseconds = 0.0F;
        if (!check_cuda(cudaEventElapsedTime(&milliseconds, start, stop),
                        "cuda_event_elapsed_time")) {
            break;
        }
        latency_ms = static_cast<double>(milliseconds) /
                     static_cast<double>(test.iterations);
        bandwidth_gbs =
            (static_cast<double>(test.buffer_size) / (1024.0 * 1024.0 * 1024.0)) /
            (latency_ms / 1000.0);
        if (!(latency_ms > 0.0) || !std::isfinite(latency_ms) ||
            !std::isfinite(bandwidth_gbs)) {
            record_error("validate_measurement",
                         std::make_error_code(std::errc::result_out_of_range),
                         "CUDA event timing produced a non-finite or non-positive result");
        }
    } while (false);

    if (work_submitted) {
        (void)check_cuda(cudaDeviceSynchronize(), "cleanup_completion");
    }
    if (stop != nullptr) {
        (void)check_cuda(cudaEventDestroy(stop), "cuda_event_destroy_stop");
    }
    if (start != nullptr) {
        (void)check_cuda(cudaEventDestroy(start), "cuda_event_destroy_start");
    }
    if (memory_bound) {
        auto unbind_result = m_core->unbind(device_mem);
        if (!unbind_result) {
            record_error("memory_unbind", unbind_result.error(),
                         unbind_result.error().message());
        }
    }
    if (affinity_bound) {
        auto affinity_result = m_core_manager->unbind();
        if (!affinity_result) {
            record_error("affinity_unbind", affinity_result.error(),
                         affinity_result.error().message());
        }
    }

    if (!failed) {
        result->latency_ms = latency_ms;
        result->bandwidth_gbs = bandwidth_gbs;
        result->status = {};
    }

    ULOG(INFO) << "Test end: Latency=" << result->latency_ms << " ms, Bandwidth=" << result->bandwidth_gbs << " GB/s";

    return result;
}

int main(int argc, char* argv[]) {
    absl::ParseCommandLine(argc, argv);
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), absl::GetFlag(FLAGS_alsologtostderr));

    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    CudaGpuWriteBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    std::map<size_t, size_t> size_iterations = {
        { 64, 10000 },
        { 256, 10000 },
        { 1 * KB, 10000 },
        { 4 * KB, 10000 },
        { 64 * KB, 10000 },
        { 1 * MB, 1000 },
        { 4 * MB, 1000 },
        { 64 * MB, 100 },
        { 256 * MB, 100 },
        { 1 * GB, 10 },
    };

    std::vector<CudaGpuWriteBenchmark::WriteType> types = {
        CudaGpuWriteBenchmark::WriteType::StGlobal,
        CudaGpuWriteBenchmark::WriteType::StCg,
        CudaGpuWriteBenchmark::WriteType::StWt,
        CudaGpuWriteBenchmark::WriteType::StGlobalSystemFence,
        CudaGpuWriteBenchmark::WriteType::StGlobalDeviceFence,
    };

    for (auto [size, iterations] : size_iterations ) {
        for (auto type : types) {
            auto test = std::make_unique<CudaGpuWriteBenchmark::GpuWriteTest>();
            test->buffer_size = size;
            test->type = type;
            test->warmup = std::max(iterations / 10, size_t(2));
            test->iterations = iterations;
            config.tests.push_back(std::move(test));
        }
    }

    CudaGpuWriteBenchmark benchmark(core.get(), std::move(config));
    return benchmark.run() ? EXIT_SUCCESS : EXIT_FAILURE;
}
