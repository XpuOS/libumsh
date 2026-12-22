#ifdef __UMSH_BACKEND_INTEL

#include "umsh/core/backends/intel/ocl/context.hpp"

#include <CL/opencl.hpp>
#include <CL/cl_platform.h>

#include <string>
#include <system_error>

#include <umsh/log/log.hpp>

#include <umsh/core/backends/intel/ocl/device.hpp>

namespace umsh::backends::intel::ocl {

Context::Context(Device device)
    : cl::Context(device), m_device(std::move(device))
{
    // check intel extensions
    std::string extensions = m_device.getInfo<CL_DEVICE_EXTENSIONS>();
    if (extensions.find("cl_intel_unified_shared_memory") != std::string::npos) {
        UDLOG(INFO) << "Intel Unified Shared Memory is supported";
        init_intel_api();
    } else {
        throw std::system_error(
            std::make_error_code(std::errc::operation_not_supported),
            "Intel Unified Shared Memory is not supported on this device");
    }
    UDLOG(INFO) << "Context created for device: " << m_device.get_device_name();
}

Context::Context(int index /* = 0 */) : Context(Device::find_gpu_device(index)) {}

Context::Context(cl_uint platform_id, cl_uint device_id)
    : Context(Device{platform_id, device_id}) {}

Context::~Context() {}

void Context::init_intel_api() {
    auto platform = m_device.get_cl_platform()();

    m_clHostMemAllocINTEL = (clHostMemAllocINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clHostMemAllocINTEL");
    m_clDeviceMemAllocINTEL = (clDeviceMemAllocINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clDeviceMemAllocINTEL");
    m_clSharedMemAllocINTEL = (clSharedMemAllocINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clSharedMemAllocINTEL");
    m_clMemFreeINTEL = (clMemFreeINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clMemFreeINTEL");
    m_clMemBlockingFreeINTEL = (clMemBlockingFreeINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clMemBlockingFreeINTEL");

    m_clEnqueueMemFillINTEL = (clEnqueueMemFillINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueMemFillINTEL");
    m_clSetKernelArgMemPointerINTEL = (clSetKernelArgMemPointerINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clSetKernelArgMemPointerINTEL");
    m_clEnqueueMemcpyINTEL = (clEnqueueMemcpyINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueMemcpyINTEL");
    m_clGetMemAllocInfoINTEL = (clGetMemAllocInfoINTEL_fn)clGetExtensionFunctionAddressForPlatform(platform, "clGetMemAllocInfoINTEL");

    std::string missing;
    const auto require = [&missing](const auto& function, const char* name) {
        if (function) return;
        if (!missing.empty()) missing += ", ";
        missing += name;
    };
    require(m_clHostMemAllocINTEL, "clHostMemAllocINTEL");
    require(m_clDeviceMemAllocINTEL, "clDeviceMemAllocINTEL");
    require(m_clSharedMemAllocINTEL, "clSharedMemAllocINTEL");
    require(m_clMemFreeINTEL, "clMemFreeINTEL");
    require(m_clMemBlockingFreeINTEL, "clMemBlockingFreeINTEL");
    require(m_clEnqueueMemFillINTEL, "clEnqueueMemFillINTEL");
    require(m_clSetKernelArgMemPointerINTEL, "clSetKernelArgMemPointerINTEL");
    require(m_clEnqueueMemcpyINTEL, "clEnqueueMemcpyINTEL");
    require(m_clGetMemAllocInfoINTEL, "clGetMemAllocInfoINTEL");
    if (!missing.empty()) {
        throw std::system_error(
            std::make_error_code(std::errc::operation_not_supported),
            "Missing required Intel USM entry points: " + missing);
    }
    UDLOG(INFO) << "Intel API initialized successfully";
}

// Intel API implementations
void* Context::clHostMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret) {
    return m_clHostMemAllocINTEL(object_, properties, size, alignment, errcode_ret);
}

void* Context::clDeviceMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret) {
    return m_clDeviceMemAllocINTEL(object_, m_device(), properties, size, alignment, errcode_ret);
}

void* Context::clSharedMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret) {
    return m_clSharedMemAllocINTEL(object_, m_device(), properties, size, alignment, errcode_ret);
}

cl_int Context::clMemFreeINTEL(void* ptr) {
    return m_clMemFreeINTEL(object_, ptr);
}

cl_int Context::clMemBlockingFreeINTEL(void* ptr) {
    return m_clMemBlockingFreeINTEL(object_, ptr);
}

cl_int Context::clEnqueueMemFillINTEL(cl_command_queue command_queue, void* dst_ptr, const void* pattern, size_t pattern_size, size_t size, cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event) {
    return m_clEnqueueMemFillINTEL(command_queue, dst_ptr, pattern, pattern_size, size, num_events_in_wait_list, event_wait_list, event);
}

cl_int Context::clSetKernelArgMemPointerINTEL(cl_kernel kernel, cl_uint index, void* addr) {
    return m_clSetKernelArgMemPointerINTEL(kernel, index, addr);
}

cl_int Context::clEnqueueMemcpyINTEL(cl_command_queue command_queue, cl_bool blocking, void* dst_ptr, const void* src_ptr, size_t size, cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event) {
    return m_clEnqueueMemcpyINTEL(command_queue, blocking, dst_ptr, src_ptr, size, num_events_in_wait_list, event_wait_list, event);
}

cl_int Context::clGetMemAllocInfoINTEL(cl_context context, const void* ptr, cl_mem_info_intel param_name, size_t param_value_size, void* param_value, size_t* param_value_size_ret) {
    return m_clGetMemAllocInfoINTEL(context, ptr, param_name, param_value_size, param_value, param_value_size_ret);
}

} // namespace umsh::backends::intel::ocl

#endif  // __UMSH_BACKEND_INTEL
