#include <umsh/control/intel.hpp>
#include <umsh/core/backends/intel/ocl/compiler.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>

namespace ctl = umsh::control;
namespace ocl = umsh::backends::intel::ocl;
constexpr unsigned words = 257;

void check(cl_int error) {
    if (error != CL_SUCCESS) throw std::runtime_error("OpenCL error " + std::to_string(error));
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
std::uint32_t pattern(unsigned epoch, unsigned index) {
    return (epoch * 2654435761U) ^ (index * 2246822519U) ^ 0x9e3779b9U;
}

int main(int argc, char** argv) {
    try {
        const unsigned rounds = argc >= 2 ? std::stoul(argv[1]) : 10000;
        require(rounds > 0 && rounds <= 1000000, "rounds must be 1..1000000");
        ocl::Context context;
        auto& device = context.get_device();
        if (!ctl::intel::SharedWords::query(device()).is_available()) {
            std::cout << "SKIP control signaling is unsupported on this build/device\n";
            return 77;
        }
        std::cout << "device=" << device.get_device_name()
                  << " implementation=" << ctl::intel::implementation_id
                  << " support=Experimental\n";
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_LNL)
        std::cout << "cpu_to_gpu=" << ctl::intel::SendPlan::writer::id << ","
                  << ctl::intel::SendPlan::reader::id << " gpu_to_cpu="
                  << ctl::intel::ReceivePlan::writer::id << ","
                  << ctl::intel::ReceivePlan::reader::id << '\n';
#endif
        umsh::policy::ControlOptions options;
        options.exact = ctl::intel::implementation_id;
        ctl::intel::SharedWords flags(context(), device(), 3, options);
        const auto request = flags.host_ref(0);
        const auto reply = flags.host_ref(1);
        require(!ctl::wait(request, 7, 128), "CPU bounded wait incorrectly succeeded");

        cl_int error;
        auto* payload = static_cast<std::uint32_t*>(context.clSharedMemAllocINTEL(
            nullptr, 2 * words * sizeof(std::uint32_t), 128, &error));
        check(error);
        require(payload != nullptr, "payload allocation failed");
        for (unsigned i = 0; i < 2 * words; ++i) std::construct_at(payload + i, 0U);
        ctl::intel::publish_range(payload, 2 * words * sizeof(std::uint32_t));
        // argv[2] also allows installed kernels in share/umsh/... .
        const std::string source = argc >= 3 ? argv[2] : "kernel.cl";
        cl::Program program(ocl::Compiler::build_program_from_file(context, source));
        require(program() != nullptr, "control kernel compilation failed");
        cl::CommandQueue queue(context, device, 0, &error);
        check(error);
        cl::Kernel timeout_kernel(program, "wait_timeout", &error);
        check(error);
        check(context.clSetKernelArgMemPointerINTEL(timeout_kernel(), 0, flags.device_ptr(0)));
        check(context.clSetKernelArgMemPointerINTEL(timeout_kernel(), 1, flags.device_ptr(1)));
        check(queue.enqueueNDRangeKernel(timeout_kernel, cl::NullRange, cl::NDRange(1), cl::NDRange(1)));
        check(queue.finish());
        require(ctl::read(reply) == 1, "GPU bounded wait incorrectly succeeded");
        ctl::set(reply, 0);
        std::cout << "PASS wait_timeouts\n";

        cl::Kernel kernel(program, "exchange", &error);
        check(error);
        for (unsigned i = 0; i < 3; ++i)
            check(context.clSetKernelArgMemPointerINTEL(kernel(), i, flags.device_ptr(i)));
        check(context.clSetKernelArgMemPointerINTEL(kernel(), 3, payload));
        check(kernel.setArg(4, rounds));
        check(kernel.setArg(5, cl_ulong(100000000)));
        check(queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(1), cl::NDRange(1)));
        check(queue.flush());
        bool ok = true;
        for (unsigned epoch = 1; epoch <= rounds; ++epoch) {
            for (unsigned i = 0; i < words; ++i) payload[i] = pattern(epoch, i);
            ctl::set(request, epoch);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!ctl::wait(reply, epoch, 256)) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    // Do not free memory while a failed persistent kernel may
                    // still be using it. The outer runner bounds process life.
                    std::cerr << "FAIL wait_set timeout epoch=" << epoch << std::endl;
                    std::_Exit(1);
                }
            }
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_LNL)
            if constexpr (ctl::intel::ReceivePlan::reader::policy == umsh::policy::ReadPolicy::AfterInvalidate)
                ctl::intel::observe_range(payload + words, words * sizeof(std::uint32_t));
#endif
            for (unsigned i = 0; i < words; ++i)
                if (payload[words + i] != ~pattern(epoch, i)) ok = false;
        }
        check(queue.finish());
        require(ok && ctl::read(flags.host_ref(2)) == 0, "bidirectional payload publication failed");
        check(context.clMemFreeINTEL(payload));
        std::cout << "PASS wait_set rounds=" << rounds << " words_per_direction=" << words << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
