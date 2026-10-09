#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/types.hpp>
#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>
#include <umsh/core/backends/intel/ocl/compiler.hpp>
#include <umsh/core/backends/intel/ocl/error.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <cmath>
#include <limits>
#include <system_error>

class IntelGpuContentionReadBenchmark : public IntelBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;
    cl_command_queue m_queue = nullptr;
    cl_program m_program = nullptr;
    cl_kernel m_kernel = nullptr;
    const int INNER_ITERATIONS = 100;

public:
    struct GpuContentionReadTest : public IntelBenchmark::TestCase {
        size_t global_work_size;
        size_t local_work_size;
        size_t warmup;
        size_t iterations;
        binding::PageSize page_size = binding::PageSize::THP;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            return {};
        }
    };

    struct GpuContentionReadResult : public IntelBenchmark::TestResult {
        GpuContentionReadTest test;
        double avg_time_ms = 0.0;
        double throughput_group_ops = 0.0;
        double throughput_read_ops = 0.0;
        std::string failure_stage = "none";
        std::string error_detail = "none";
        CsvDict to_csv_dict() const override {
            return {
                {"global_work_size", std::to_string(test.global_work_size)},
                {"local_work_size", std::to_string(test.local_work_size)},
                {"iterations", std::to_string(test.iterations)},
                {"backing", "IntelDeviceUsm"},
                {"result_scope", "DEVICE_LOCAL_REFERENCE"},
                {"status", status ? "Success" : "Failure"},
                {"failure_stage", failure_stage},
                {"error_detail", error_detail},
                {"avg_time_ms", std::to_string(avg_time_ms)},
                {"throughput_group_ops", std::to_string(throughput_group_ops)},
                {"throughput_read_ops", std::to_string(throughput_read_ops)}
            };
        }
    };

    struct Config : public IntelBenchmark::Config {
        int core_id = 1;
    };

    IntelGpuContentionReadBenchmark(umsh::backends::intel::IntelCore* core, Config config)
        : IntelBenchmark(core, std::move(static_cast<IntelBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
        
        cl_int err;
        const cl_queue_properties properties[] = {
            CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
        m_queue = clCreateCommandQueueWithProperties(
            (*m_context)(), m_context->get_device()(), properties, &err);
        if (err != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to create command queue: " << err;
        }

        load_kernel();
    }

    [[nodiscard]] bool run() {
        const bool rows_succeeded = IntelBenchmark::run();
        const bool teardown_succeeded = release_opencl_resources();
        return rows_succeeded && teardown_succeeded;
    }

    ~IntelGpuContentionReadBenchmark() {
        (void)release_opencl_resources();
    }

protected:
    bool release_opencl_resources() {
        bool succeeded = true;
        auto release_checked = [&](cl_int error, const char* operation) {
            if (error != CL_SUCCESS) {
                ULOG(ERROR) << operation << " failed during benchmark teardown: "
                            << ocl::cl_get_error_string(error)
                            << " (" << error << ")";
                succeeded = false;
            }
        };
        if (m_kernel) {
            release_checked(clReleaseKernel(m_kernel), "clReleaseKernel");
            m_kernel = nullptr;
        }
        if (m_program) {
            release_checked(clReleaseProgram(m_program), "clReleaseProgram");
            m_program = nullptr;
        }
        if (m_queue) {
            release_checked(clReleaseCommandQueue(m_queue),
                            "clReleaseCommandQueue");
            m_queue = nullptr;
        }
        return succeeded;
    }

    void load_kernel() {
        m_program = ocl::Compiler::build_program_from_file(*m_context, "kernel.cl");
        if (!m_program) {
            ULOG(FATAL) << "Failed to load/build kernel from kernel.cl";
        }

        cl_int err;
        m_kernel = clCreateKernel(m_program, "contention_read", &err);
        if (err != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to create kernel: " << err;
        }
    }

    std::unique_ptr<IntelBenchmark::TestResult> run_case(const IntelBenchmark::TestCase& base_case) override {
        const auto& test = static_cast<const GpuContentionReadTest&>(base_case);
        ULOG(INFO) << "Test start: Global Work Size=" << test.global_work_size
                  << ", Local Work Size=" << test.local_work_size;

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
        auto check_cl = [&](cl_int error, std::string stage) {
            if (error == CL_SUCCESS) return true;
            record_error(
                std::move(stage), std::make_error_code(std::errc::io_error),
                ocl::cl_get_error_string(error) + " (" +
                    std::to_string(error) + ")");
            return false;
        };

        void* device_ptr = nullptr;
        bool work_submitted = false;
        std::vector<cl_event> events;
        double avg_time_ms = 0.0;
        double throughput_group_ops = 0.0;
        double throughput_read_ops = 0.0;

        do {
            if (test.global_work_size == 0 || test.local_work_size == 0 ||
                test.iterations == 0 ||
                test.local_work_size > test.global_work_size ||
                test.global_work_size >
                    static_cast<size_t>(std::numeric_limits<long>::max()) ||
                test.global_work_size >
                    std::numeric_limits<size_t>::max() / sizeof(long) ||
                test.iterations >
                    static_cast<size_t>(std::numeric_limits<cl_uint>::max())) {
                record_error(
                    "validate_test",
                    std::make_error_code(std::errc::invalid_argument),
                    "work sizes and iterations must be nonzero and fit the OpenCL count ranges");
                break;
            }

            const size_t buffer_size = std::max(
                test.global_work_size * sizeof(long), static_cast<size_t>(4096));
            cl_int error = CL_SUCCESS;
            device_ptr = m_context->clDeviceMemAllocINTEL(
                nullptr, buffer_size, 0, &error);
            if (!check_cl(error, "clDeviceMemAllocINTEL")) {
                break;
            }
            if (device_ptr == nullptr) {
                record_error("clDeviceMemAllocINTEL",
                             std::make_error_code(std::errc::not_enough_memory),
                             "allocation returned a null pointer");
                break;
            }

            const long zero = 0;
            if (!check_cl(
                    m_context->clEnqueueMemFillINTEL(
                        m_queue, device_ptr, &zero, sizeof(zero), buffer_size,
                        0, nullptr, nullptr),
                    "clEnqueueMemFillINTEL")) {
                break;
            }
            work_submitted = true;
            if (!check_cl(clFinish(m_queue), "clFinish(initialization)")) {
                break;
            }
            work_submitted = false;

            const long count = static_cast<long>(test.global_work_size);
            if (!check_cl(
                    m_context->clSetKernelArgMemPointerINTEL(
                        m_kernel, 0, device_ptr),
                    "clSetKernelArgMemPointerINTEL(data)")) {
                break;
            }
            if (!check_cl(clSetKernelArg(m_kernel, 1, sizeof(count), &count),
                          "clSetKernelArg(count)")) {
                break;
            }

            for (size_t i = 0; i < test.warmup; ++i) {
                if (!check_cl(
                        clEnqueueNDRangeKernel(
                            m_queue, m_kernel, 1, nullptr,
                            &test.global_work_size, &test.local_work_size, 0,
                            nullptr, nullptr),
                        "clEnqueueNDRangeKernel(warmup_" +
                            std::to_string(i) + ")")) {
                    break;
                }
                work_submitted = true;
            }
            if (failed) break;
            if (!check_cl(clFinish(m_queue), "clFinish(warmup)")) {
                break;
            }
            work_submitted = false;

            events.assign(test.iterations, nullptr);
            for (size_t i = 0; i < test.iterations; ++i) {
                if (!check_cl(
                        clEnqueueNDRangeKernel(
                            m_queue, m_kernel, 1, nullptr,
                            &test.global_work_size, &test.local_work_size, 0,
                            nullptr, &events[i]),
                        "clEnqueueNDRangeKernel(measurement_" +
                            std::to_string(i) + ")")) {
                    break;
                }
                work_submitted = true;
            }
            if (failed) break;

            if (!check_cl(
                    clWaitForEvents(static_cast<cl_uint>(events.size()),
                                    events.data()),
                    "clWaitForEvents(measurement)")) {
                break;
            }
            if (!check_cl(clFinish(m_queue), "clFinish(measurement)")) {
                break;
            }
            work_submitted = false;

            long double total_duration_ns = 0.0L;
            for (size_t i = 0; i < events.size(); ++i) {
                cl_ulong start_time = 0;
                cl_ulong end_time = 0;
                if (!check_cl(
                        clGetEventProfilingInfo(
                            events[i], CL_PROFILING_COMMAND_START,
                            sizeof(start_time), &start_time, nullptr),
                        "clGetEventProfilingInfo(start_" +
                            std::to_string(i) + ")")) {
                    break;
                }
                if (!check_cl(
                        clGetEventProfilingInfo(
                            events[i], CL_PROFILING_COMMAND_END,
                            sizeof(end_time), &end_time, nullptr),
                        "clGetEventProfilingInfo(end_" +
                            std::to_string(i) + ")")) {
                    break;
                }
                if (end_time < start_time) {
                    record_error(
                        "validate_event_timing_" + std::to_string(i),
                        std::make_error_code(std::errc::result_out_of_range),
                        "OpenCL event end precedes start");
                    break;
                }
                total_duration_ns +=
                    static_cast<long double>(end_time - start_time);
            }
            if (failed) break;

            avg_time_ms = static_cast<double>(
                total_duration_ns /
                static_cast<long double>(test.iterations) / 1.0e6L);
            throughput_group_ops =
                static_cast<double>(INNER_ITERATIONS) * 1000.0 /
                avg_time_ms;
            throughput_read_ops =
                throughput_group_ops *
                static_cast<double>(test.global_work_size);
            if (!(avg_time_ms > 0.0) || !std::isfinite(avg_time_ms) ||
                !std::isfinite(throughput_group_ops) ||
                !std::isfinite(throughput_read_ops)) {
                record_error(
                    "validate_measurement",
                    std::make_error_code(std::errc::result_out_of_range),
                    "OpenCL event timing produced a non-finite or non-positive result");
            }
        } while (false);

        if (work_submitted) {
            if (check_cl(clFinish(m_queue), "clFinish(cleanup)")) {
                work_submitted = false;
            }
        }
        for (size_t i = 0; i < events.size(); ++i) {
            if (events[i] != nullptr) {
                const cl_int release_error = clReleaseEvent(events[i]);
                events[i] = nullptr;
                (void)check_cl(
                    release_error,
                    "clReleaseEvent(" + std::to_string(i) + ")");
            }
        }
        if (device_ptr != nullptr) {
            const cl_int free_error = m_context->clMemFreeINTEL(device_ptr);
            device_ptr = nullptr;
            (void)check_cl(free_error, "clMemFreeINTEL");
        }

        if (!failed) {
            result->avg_time_ms = avg_time_ms;
            result->throughput_group_ops = throughput_group_ops;
            result->throughput_read_ops = throughput_read_ops;
            result->status = {};
        }

        ULOG(INFO) << "Test completed: Avg Time=" << result->avg_time_ms << " ms"
                  << ", Group Throughput=" << result->throughput_group_ops << " ops/s"
                  << ", Read Throughput=" << result->throughput_read_ops << " ops/s";

        return result;
    }
};

#endif
