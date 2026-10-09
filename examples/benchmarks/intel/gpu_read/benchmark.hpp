#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/types.hpp>
#include <umsh/core/core.hpp>
#include <umsh/core/backends/intel/cpu.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>
#include <umsh/core/backends/intel/ocl/compiler.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/intel.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <immintrin.h>

class IntelGpuReadBenchmark : public IntelBenchmark {
private:
    CpuCoreManager::ptr m_core_manager;
    cl_command_queue m_queue = nullptr;
    cl_program m_program = nullptr;
    cl_kernel m_kernel = nullptr;

public:
    enum class ReadType {
        Base,
        CC,
        Bypass,
        InstFlushKernel,
        InstFlushBlock,
        InstFlushThread,
    };

    static std::string get_read_type_name(ReadType type) {
        switch (type) {
            case ReadType::Base: return "Base";
            case ReadType::CC: return "CC";
            case ReadType::Bypass: return "Bypass";
            case ReadType::InstFlushKernel: return "InstFlushKernel";
            case ReadType::InstFlushBlock: return "InstFlushBlock";
            case ReadType::InstFlushThread: return "InstFlushThread";
            default: return "Unknown";
        }
    }

    static std::string get_read_policy_name(ReadType type) {
        switch (type) {
            case ReadType::Base: return "";
            case ReadType::CC: return "Alone";
            case ReadType::Bypass: return "Bypass";
            case ReadType::InstFlushKernel:
            case ReadType::InstFlushBlock:
            case ReadType::InstFlushThread: return "AfterInvalidate";
            default: return "Unknown";
        }
    }

    static std::string get_implementation_id(ReadType type) {
        switch (type) {
            case ReadType::Base: return "intel.gpu.device_local.reference";
            case ReadType::CC: return "intel.gpu.read.alone";
            case ReadType::Bypass: return "intel.gpu.lsc.load.l1uc_l3uc";
            case ReadType::InstFlushKernel:
                return "intel.gpu.lsc.invalidate.grid";
            case ReadType::InstFlushBlock:
                return "intel.gpu.lsc.invalidate.block";
            case ReadType::InstFlushThread:
                return "intel.gpu.lsc.invalidate.thread";
            default: return "intel.gpu.read.unknown";
        }
    }

    struct GpuReadTest : public IntelBenchmark::TestCase {
        size_t buffer_size;
        ReadType type;
        size_t warmup;
        size_t iterations;
        binding::PageSize page_size = binding::PageSize::THP;

        std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const override {
            if (type == ReadType::Base) return {};
            return {{
                .page_size = page_size,
                .bytes_per_mapping =
                    std::max(buffer_size, static_cast<size_t>(64 * 1024)),
                .concurrent_mappings = 1,
            }};
        }
    };

    struct GpuReadResult : public IntelBenchmark::TestResult {
        GpuReadTest test;
        double latency_ms = 0.0;
        double bandwidth_gbs = 0.0;
        binding::BackingKind backing = binding::BackingKind::Unknown;
        CsvDict to_csv_dict() const override {
            return {
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"read_type", get_read_type_name(test.type)},
                {"read_policy", get_read_policy_name(test.type)},
                {"implementation_id", get_implementation_id(test.type)},
                {"policy_scope", test.type == ReadType::Base
                                     ? "REFERENCE"
                                     : (test.type == ReadType::CC ||
                                        test.type == ReadType::Bypass
                                            ? "CANONICAL"
                                            : "EXPERIMENTAL")},
                {"backing", binding::get_backing_kind_name(backing)},
                {"result_scope", backing == binding::BackingKind::IntelUserptrUsm
                                     ? "SHARED_BINDING"
                                     : "DEVICE_LOCAL_REFERENCE"},
                {"status", status ? "Success" : "Failure"},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)}
            };
        }
    };

    struct Config : public IntelBenchmark::Config {
        int core_id = 1;
    };

    IntelGpuReadBenchmark(umsh::backends::intel::IntelCore* core, Config config)
        : IntelBenchmark(core, std::move(static_cast<IntelBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
        
        cl_int err;
        // m_context is umsh::backends::intel::ocl::Context*
        m_queue = clCreateCommandQueueWithProperties((*m_context)(), m_context->get_device()(), nullptr, &err);
        if (err != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to create command queue: " << err;
        }

        load_kernel();
    }

    ~IntelGpuReadBenchmark() {
        if (m_kernel) clReleaseKernel(m_kernel);
        if (m_program) clReleaseProgram(m_program);
        if (m_queue) clReleaseCommandQueue(m_queue);
    }

protected:
    void load_kernel() {
        m_program = ocl::Compiler::build_program_from_file(*m_context, "kernel.cl");
        if (!m_program) {
            ULOG(FATAL) << "Failed to load/build kernel from kernel.cl";
        }

        cl_int err;
        m_kernel = clCreateKernel(m_program, "intel_gpu_read_kernel", &err);
        if (err != CL_SUCCESS) {
            ULOG(FATAL) << "Failed to create kernel: " << err;
        }
    }

    std::unique_ptr<IntelBenchmark::TestResult> run_case(const IntelBenchmark::TestCase& base_case) override {
        const auto& test = static_cast<const GpuReadTest&>(base_case);
        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                  << ", Read Type=" << get_read_type_name(test.type);

        auto result = std::make_unique<GpuReadResult>();
        result->test = test;

        size_t count = test.buffer_size / sizeof(long);
        
        cl_int err = CL_SUCCESS;
        SharedMemory device_mem{};
        // Every policy row uses the same imported userptr backing. Base is the
        // only device-local reference and must never be compared as a policy
        // implementation without accounting for that backing difference.
        const bool shared_binding = test.type != ReadType::Base;
        const size_t allocation_bytes = shared_binding
            ? std::max(test.buffer_size, static_cast<size_t>(64 * 1024))
            : test.buffer_size;
        void* device_ptr = nullptr;
        void* host_ptr = nullptr;
        void* sync_ptr = nullptr;
        if (shared_binding) {
            auto device_mem_res = m_core->bind(
                allocation_bytes,
                binding::BindOptions{
                    .page_size = test.page_size,
                    .cpu_cache = binding::CpuCachePolicy::WriteBack,
                    .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                    .coherency = binding::Coherency::OneWayCC,
                });
            if (!device_mem_res) {
                result->status = std::unexpected(device_mem_res.error());
                return result;
            }
            device_mem = std::move(*device_mem_res);
            device_ptr = device_mem.device_ptr;
            result->backing = binding::BackingKind::IntelUserptrUsm;
        } else {
            device_ptr = m_context->clDeviceMemAllocINTEL(
                nullptr, test.buffer_size, 0, &err);
            if (err != CL_SUCCESS || device_ptr == nullptr) {
                result->status = std::unexpected(
                    std::make_error_code(std::errc::not_enough_memory));
                return result;
            }
            result->backing = binding::BackingKind::IntelDeviceUsm;
        }
        
        bool queue_may_have_work = false;
        auto release_allocations = [&]() -> Result<void> {
            Result<void> first_error;
            if (shared_binding && device_ptr) {
                auto unbind_result = m_core->unbind(device_mem);
                if (!unbind_result) {
                    ULOG(ERROR) << "m_core->unbind cleanup failed: "
                                << unbind_result.error().message();
                    first_error = std::unexpected(unbind_result.error());
                }
                device_ptr = nullptr;
            } else if (device_ptr) {
                const cl_int free_error =
                    m_context->clMemFreeINTEL(device_ptr);
                if (free_error != CL_SUCCESS) {
                    ULOG(ERROR) << "clMemFreeINTEL(device) cleanup failed: "
                                << ocl::cl_get_error_string(free_error);
                    if (first_error) {
                        first_error = std::unexpected(
                            std::make_error_code(std::errc::io_error));
                    }
                }
                device_ptr = nullptr;
            }
            if (host_ptr) {
                const cl_int free_error = m_context->clMemFreeINTEL(host_ptr);
                if (free_error != CL_SUCCESS) {
                    ULOG(ERROR) << "clMemFreeINTEL(host) cleanup failed: "
                                << ocl::cl_get_error_string(free_error);
                    if (first_error) {
                        first_error = std::unexpected(
                            std::make_error_code(std::errc::io_error));
                    }
                }
            }
            host_ptr = nullptr;
            if (sync_ptr) {
                const cl_int free_error = m_context->clMemFreeINTEL(sync_ptr);
                if (free_error != CL_SUCCESS) {
                    ULOG(ERROR) << "clMemFreeINTEL(sync) cleanup failed: "
                                << ocl::cl_get_error_string(free_error);
                    if (first_error) {
                        first_error = std::unexpected(
                            std::make_error_code(std::errc::io_error));
                    }
                }
            }
            sync_ptr = nullptr;
            return first_error;
        };
        auto drain_and_release_allocations = [&]() -> Result<void> {
            Result<void> first_error;
            if (queue_may_have_work) {
                // clFinish is a completion boundary even when it reports a
                // command execution error. Never release USM while an earlier
                // successfully enqueued kernel may still address it.
                const cl_int finish_error = clFinish(m_queue);
                queue_may_have_work = false;
                if (finish_error != CL_SUCCESS) {
                    ULOG(ERROR) << "clFinish(cleanup) failed: "
                                << ocl::cl_get_error_string(finish_error);
                    first_error = std::unexpected(
                        std::make_error_code(std::errc::io_error));
                }
            }
            auto release_result = release_allocations();
            if (!release_result && first_error) {
                first_error = std::unexpected(release_result.error());
            }
            return first_error;
        };
        auto cleanup_after_failure = [&]() {
            auto cleanup_result = drain_and_release_allocations();
            if (!cleanup_result) {
                result->status = std::unexpected(cleanup_result.error());
            }
        };
        auto command_failed = [&](cl_int error, const char* operation) {
            if (error == CL_SUCCESS) return false;
            ULOG(ERROR) << operation << " failed: "
                        << ocl::cl_get_error_string(error);
            result->status = std::unexpected(
                std::make_error_code(std::errc::io_error));
            return true;
        };

        if (!shared_binding) {
            host_ptr = m_context->clHostMemAllocINTEL(
                nullptr, test.buffer_size, 0, &err);
            const bool host_allocation_failed =
                command_failed(err, "clHostMemAllocINTEL");
            if (!host_ptr || host_allocation_failed) {
                if (!host_ptr && !host_allocation_failed) {
                    result->status = std::unexpected(
                        std::make_error_code(std::errc::not_enough_memory));
                }
                cleanup_after_failure();
                return result;
            }
        }
        sync_ptr = m_context->clSharedMemAllocINTEL(
            nullptr, sizeof(int), 0, &err);
        const bool sync_allocation_failed =
            command_failed(err, "clSharedMemAllocINTEL");
        if (!sync_ptr || sync_allocation_failed) {
            if (!sync_ptr && !sync_allocation_failed) {
                result->status = std::unexpected(
                    std::make_error_code(std::errc::not_enough_memory));
            }
            cleanup_after_failure();
            return result;
        }

        // Initialize host memory
        long* host_long_ptr = static_cast<long*>(
            shared_binding ? device_mem.host_ptr : host_ptr);
        for (size_t i = 0; i < count; ++i) {
            host_long_ptr[i] = (long)i;
        }

        if (shared_binding) {
            m_core->flush_for_write(
                device_mem.host_ptr, device_mem.aligned_size,
                access::FlushScope::FlushFine);
        } else {
            if (command_failed(
                    m_context->clEnqueueMemcpyINTEL(
                        m_queue, CL_TRUE, device_ptr, host_ptr,
                        test.buffer_size, 0, nullptr, nullptr),
                    "clEnqueueMemcpyINTEL")) {
                cleanup_after_failure();
                return result;
            }
        }

        // Map ReadType to mode and scope
        int mode, scope;

        switch (test.type) {
            case ReadType::Base:
                mode = static_cast<int>(access::AccessMethod::Alone); 
                scope = static_cast<int>(access::GPUFlushScope::None);
                break;
            case ReadType::CC:
                mode = static_cast<int>(access::AccessMethod::Alone); 
                scope = static_cast<int>(access::GPUFlushScope::None);
                break;
            case ReadType::Bypass:
                mode = static_cast<int>(access::AccessMethod::Bypass); 
                scope = static_cast<int>(access::GPUFlushScope::None);
                break;
            case ReadType::InstFlushKernel:
                mode = static_cast<int>(access::AccessMethod::Flush); 
                scope = static_cast<int>(access::GPUFlushScope::Kernel);
                break;
            case ReadType::InstFlushBlock:
                mode = static_cast<int>(access::AccessMethod::Flush); 
                scope = static_cast<int>(access::GPUFlushScope::Block);
                break;
            case ReadType::InstFlushThread:
                mode = static_cast<int>(access::AccessMethod::Flush); 
                scope = static_cast<int>(access::GPUFlushScope::Thread);
                break;
        }

        size_t global_work_size = count;
        size_t local_work_size = 256;
        if (global_work_size < local_work_size) local_work_size = global_work_size;
        
        const cl_int arg_errors[] = {
            m_context->clSetKernelArgMemPointerINTEL(m_kernel, 0, device_ptr),
            clSetKernelArg(m_kernel, 1, sizeof(long), &count),
            clSetKernelArg(m_kernel, 2, sizeof(int), &mode),
            clSetKernelArg(m_kernel, 3, sizeof(int), &scope),
            m_context->clSetKernelArgMemPointerINTEL(m_kernel, 4, sync_ptr),
            clSetKernelArg(m_kernel, 5, sizeof(long), &global_work_size),
        };
        for (const cl_int arg_error : arg_errors) {
            if (command_failed(arg_error, "clSetKernelArg")) {
                cleanup_after_failure();
                return result;
            }
        }

        // Warmup
        for (int i = 0; i < test.warmup; ++i) {
            *static_cast<int*>(sync_ptr) = 0;
            const cl_int enqueue_error = clEnqueueNDRangeKernel(
                m_queue, m_kernel, 1, nullptr, &global_work_size,
                &local_work_size, 0, nullptr, nullptr);
            if (enqueue_error == CL_SUCCESS) queue_may_have_work = true;
            if (command_failed(
                    enqueue_error, "clEnqueueNDRangeKernel(warmup)")) {
                cleanup_after_failure();
                return result;
            }
        }
        const cl_int warmup_finish_error = clFinish(m_queue);
        queue_may_have_work = false;
        if (command_failed(warmup_finish_error, "clFinish(warmup)")) {
            cleanup_after_failure();
            return result;
        }

        // Benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < test.iterations; ++i) {
            *static_cast<int*>(sync_ptr) = 0;
            const cl_int enqueue_error = clEnqueueNDRangeKernel(
                m_queue, m_kernel, 1, nullptr, &global_work_size,
                &local_work_size, 0, nullptr, nullptr);
            if (enqueue_error == CL_SUCCESS) queue_may_have_work = true;
            if (command_failed(
                    enqueue_error, "clEnqueueNDRangeKernel(measured)")) {
                cleanup_after_failure();
                return result;
            }
        }
        const cl_int measured_finish_error = clFinish(m_queue);
        queue_may_have_work = false;
        if (command_failed(measured_finish_error, "clFinish(measured)")) {
            cleanup_after_failure();
            return result;
        }
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double, std::milli> duration = end - start;
        result->latency_ms = duration.count() / test.iterations;
        result->bandwidth_gbs = (test.buffer_size / (1024.0 * 1024.0 * 1024.0)) / (result->latency_ms / 1000.0);
        auto release_result = drain_and_release_allocations();
        if (!release_result) {
            result->status = std::unexpected(release_result.error());
        } else {
            result->status = {};
        }

        ULOG(INFO) << "Test completed: Latency=" << result->latency_ms << " ms, Bandwidth=" << result->bandwidth_gbs << " GB/s";

        return result;
    }
};

#endif
