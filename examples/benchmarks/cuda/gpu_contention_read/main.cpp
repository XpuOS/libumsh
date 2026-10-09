#include "benchmark.hpp"
#include "config.cuh"
#include <map>
#include <string>
#include <memory>
#include <vector>
#include <limits>
#include <cmath>
#include <set>
#include <system_error>

#include <absl/log/log.h>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <umsh/log/log.hpp>
#include <umsh/core/core.hpp>

#include <common/abseil_wrapper.hpp>
#include <common/cpu_core_manager.hpp>

ABSL_FLAG(std::string, output, "results/cuda_gpu_contention_read_results.csv", "Output file for results");
ABSL_FLAG(int32_t, core_id, 1, "CPU core id to bind for the test");
ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

extern cudaError_t launch_contention_read_thread_kernel(int blocks, int threads, long* data, long count);
extern cudaError_t launch_contention_read_block_kernel(int blocks, int threads, long* data, long count);
extern cudaError_t query_contention_read_grid_capacity(
    int threads, bool* cooperative_supported, int* max_blocks);
extern cudaError_t launch_contention_read_grid_kernel(int blocks, int threads, long* data, long count);
extern cudaError_t launch_contention_read_kernel_mode_kernel(int blocks, int threads, long* data, long count);

std::unique_ptr<CudaBenchmark::TestResult> CudaGpuContentionReadBenchmark::run_case(const CudaBenchmark::TestCase& base_case) {
    const auto& test = static_cast<const GpuContentionReadTest&>(base_case);
    ULOG(INFO) << "Test start: Global Work Size=" << test.global_work_size
              << ", Local Work Size=" << test.local_work_size
              << ", Type=" << get_contention_type_name(test.type);

    auto result = std::make_unique<GpuContentionReadResult>();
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

    bool memory_bound = false;
    bool work_submitted = false;
    SharedMemory device_mem;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    double avg_time_ms = 0.0;
    double throughput_group_ops = 0.0;
    double throughput_read_ops = 0.0;

    do {
        if (test.global_work_size == 0 || test.local_work_size == 0 ||
            test.iterations == 0 ||
            test.local_work_size > test.global_work_size ||
            test.local_work_size >
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            test.global_work_size >
                static_cast<size_t>(std::numeric_limits<long>::max()) ||
            test.global_work_size >
                std::numeric_limits<size_t>::max() / sizeof(long)) {
            record_error(
                "validate_test", std::make_error_code(std::errc::invalid_argument),
                "work sizes and iterations must be nonzero and fit the CUDA launch/count ranges");
            break;
        }

        const int threads_per_block = static_cast<int>(test.local_work_size);
        const size_t blocks =
            1 + (test.global_work_size - 1) / test.local_work_size;
        if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
            record_error("validate_launch_geometry",
                         std::make_error_code(std::errc::value_too_large),
                         "grid dimension exceeds int range");
            break;
        }
        const int blocks_per_grid = static_cast<int>(blocks);

        if (test.type == ContentionType::Grid) {
            bool cooperative_supported = false;
            int max_resident_blocks = 0;
            if (!check_cuda(
                    query_contention_read_grid_capacity(
                        threads_per_block, &cooperative_supported,
                        &max_resident_blocks),
                    "query_grid_residency")) {
                break;
            }
            if (!cooperative_supported) {
                record_error(
                    "validate_grid_support",
                    std::make_error_code(std::errc::operation_not_supported),
                    "device does not support cooperative grid launch");
                break;
            }
            if (blocks_per_grid > max_resident_blocks) {
                record_error(
                    "validate_grid_residency",
                    std::make_error_code(std::errc::invalid_argument),
                    "requested cooperative grid has " +
                        std::to_string(blocks_per_grid) +
                        " blocks but the resident limit is " +
                        std::to_string(max_resident_blocks));
                break;
            }
        }

        auto runtime_coherency = m_core->runtime_default_coherency();
        if (!runtime_coherency) {
            record_error("runtime_coherency", runtime_coherency.error(),
                         runtime_coherency.error().message());
            break;
        }
        auto device_mem_result = m_core->bind(
            sizeof(long) * test.global_work_size,
            umsh::binding::BindOptions{
                .page_size = umsh::binding::PageSize::THP,
                .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
                .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
                .coherency = *runtime_coherency,
            });
        if (!device_mem_result) {
            record_error("memory_bind", device_mem_result.error(),
                         device_mem_result.error().message());
            break;
        }
        device_mem = std::move(*device_mem_result);
        memory_bound = true;
        auto* device_pointer = static_cast<long*>(device_mem.device_ptr);

        if (!check_cuda(
                cudaMemset(device_pointer, 0,
                           sizeof(long) * test.global_work_size),
                "cuda_memset")) {
            break;
        }
        work_submitted = true;
        if (!check_cuda(cudaDeviceSynchronize(), "cuda_memset_completion")) {
            break;
        }
        work_submitted = false;

        if (!check_cuda(cudaEventCreate(&start), "cuda_event_create_start")) {
            break;
        }
        if (!check_cuda(cudaEventCreate(&stop), "cuda_event_create_stop")) {
            break;
        }

        auto launch_once = [&]() -> cudaError_t {
            switch (test.type) {
                case ContentionType::Thread:
                    return launch_contention_read_thread_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        static_cast<long>(test.global_work_size));
                case ContentionType::Block:
                    return launch_contention_read_block_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        static_cast<long>(test.global_work_size));
                case ContentionType::Grid:
                    return launch_contention_read_grid_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        static_cast<long>(test.global_work_size));
                case ContentionType::Kernel:
                    return launch_contention_read_kernel_mode_kernel(
                        blocks_per_grid, threads_per_block, device_pointer,
                        static_cast<long>(test.global_work_size));
            }
            return cudaErrorInvalidValue;
        };

        for (size_t i = 0; i < test.warmup; ++i) {
            // Kernel mode launches two kernels. Mark work outstanding first so
            // a failure in the second launch still drains the first one.
            work_submitted = true;
            if (!check_cuda(launch_once(),
                            "warmup_launch_" + std::to_string(i))) {
                break;
            }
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
            work_submitted = true;
            if (!check_cuda(launch_once(),
                            "measurement_launch_" + std::to_string(i))) {
                break;
            }
        }
        if (failed) break;
        if (!check_cuda(cudaEventRecord(stop), "cuda_event_record_stop")) {
            break;
        }
        if (!check_cuda(cudaEventSynchronize(stop), "measurement_completion")) {
            break;
        }
        work_submitted = false;

        float milliseconds = 0.0F;
        if (!check_cuda(cudaEventElapsedTime(&milliseconds, start, stop),
                        "cuda_event_elapsed_time")) {
            break;
        }
        avg_time_ms = static_cast<double>(milliseconds) /
                      static_cast<double>(test.iterations);
        throughput_group_ops =
            static_cast<double>(kContentionInnerIterations) * 1000.0 /
            avg_time_ms;
        double reader_groups = 1.0;
        switch (test.type) {
            case ContentionType::Thread:
                reader_groups = static_cast<double>(test.global_work_size);
                break;
            case ContentionType::Block:
                reader_groups = static_cast<double>(blocks_per_grid);
                break;
            case ContentionType::Grid:
            case ContentionType::Kernel:
                break;
        }
        throughput_read_ops = throughput_group_ops * reader_groups;
        if (!(avg_time_ms > 0.0) || !std::isfinite(avg_time_ms) ||
            !std::isfinite(throughput_group_ops) ||
            !std::isfinite(throughput_read_ops)) {
            record_error(
                "validate_measurement",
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

    if (!failed) {
        result->avg_time_ms = avg_time_ms;
        result->throughput_group_ops = throughput_group_ops;
        result->throughput_read_ops = throughput_read_ops;
        result->status = {};
    }

    ULOG(INFO) << "Test end: Avg Time=" << result->avg_time_ms
               << " ms, Group Throughput=" << result->throughput_group_ops
               << " ops/s, Read Throughput=" << result->throughput_read_ops
               << " ops/s";

    return result;
}

int main(int argc, char* argv[]) {
    absl::ParseCommandLine(argc, argv);
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), absl::GetFlag(FLAGS_alsologtostderr));

    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    CudaGpuContentionReadBenchmark::Config config;
    config.core_id = absl::GetFlag(FLAGS_core_id);
    config.output = absl::GetFlag(FLAGS_output);

    std::vector<size_t> global_sizes = { 
        1, 
        4, 
        16, 
        64, 
        256, 
        1024, 
        4096, 
        16384,
        65536,
        262144,
        1048576,
        4194304,
    };
    std::vector<CudaGpuContentionReadBenchmark::ContentionType> types = {
        CudaGpuContentionReadBenchmark::ContentionType::Thread,
        CudaGpuContentionReadBenchmark::ContentionType::Block,
        CudaGpuContentionReadBenchmark::ContentionType::Grid,
        CudaGpuContentionReadBenchmark::ContentionType::Kernel,
    };

    std::set<std::pair<size_t, size_t>> generated_grid_geometries;
    bool logged_grid_unsupported = false;
    for (auto type : types) {
        for (auto gs : global_sizes) {
            auto ls = std::min<size_t>(256, gs);
            if (type == CudaGpuContentionReadBenchmark::ContentionType::Grid) {
                bool cooperative_supported = false;
                int max_resident_blocks = 0;
                const cudaError_t error = query_contention_read_grid_capacity(
                    static_cast<int>(ls), &cooperative_supported,
                    &max_resident_blocks);
                if (error != cudaSuccess) {
                    ULOG(ERROR) << "Failed to query cooperative grid capacity: "
                                << cudaGetErrorString(error);
                    return EXIT_FAILURE;
                }
                if (!cooperative_supported) {
                    if (!logged_grid_unsupported) {
                        ULOG(WARNING) << "Cooperative grid launch is unsupported; "
                                         "Grid contention rows are omitted";
                        logged_grid_unsupported = true;
                    }
                    continue;
                }

                const size_t resident_threads =
                    static_cast<size_t>(max_resident_blocks) * ls;
                if (gs > resident_threads) {
                    ULOG(INFO) << "Clamping Grid contention size from " << gs
                               << " to resident capacity " << resident_threads;
                    gs = resident_threads;
                }
                if (!generated_grid_geometries.emplace(gs, ls).second) {
                    continue;
                }
            }
            auto test = std::make_unique<CudaGpuContentionReadBenchmark::GpuContentionReadTest>();
            test->global_work_size = gs;
            test->local_work_size = ls;
            test->type = type;
            test->warmup = 10;
            test->iterations = 100;
            config.tests.push_back(std::move(test));
        }
    }

    CudaGpuContentionReadBenchmark benchmark(core.get(), std::move(config));
    return benchmark.run() ? EXIT_SUCCESS : EXIT_FAILURE;
}
