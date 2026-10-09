#pragma once
#ifdef __UMSH_BACKEND_INTEL

#include <memory>
#include <CL/cl_ext.h>

#include "device.hpp"

namespace umsh::backends::intel::ocl {

class Context : public cl::Context {
public:
    using ptr = std::unique_ptr<Context>;

    Context(Device device);
    Context(int index = 0);
    Context(cl_uint platform_id, cl_uint device_id);

    ~Context();

    Device& get_device() { return m_device; }

    // Intel API methods
    void* clHostMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret);
    void* clDeviceMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret);
    void* clSharedMemAllocINTEL(const cl_mem_properties_intel* properties, size_t size, cl_uint alignment, cl_int* errcode_ret);
    cl_int clMemFreeINTEL(void* ptr);
    cl_int clMemBlockingFreeINTEL(void* ptr);
    cl_int clEnqueueMemFillINTEL(cl_command_queue command_queue, void* dst_ptr, const void* pattern, size_t pattern_size, size_t size, cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);
    cl_int clSetKernelArgMemPointerINTEL(cl_kernel kernel, cl_uint index, void* addr);
    cl_int clEnqueueMemcpyINTEL(cl_command_queue command_queue, cl_bool blocking, void* dst_ptr, const void* src_ptr, size_t size, cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);
    cl_int clGetMemAllocInfoINTEL(cl_context context, const void* ptr, cl_mem_info_intel param_name, size_t param_value_size, void* param_value, size_t* param_value_size_ret);

private:
    Device m_device;
    void init_intel_api();

    // Intel API function pointers
    using clHostMemAllocINTEL_fn = void* (*)(cl_context, const cl_mem_properties_intel*, size_t, cl_uint, cl_int*);
    using clDeviceMemAllocINTEL_fn = void* (*)(cl_context, cl_device_id, const cl_mem_properties_intel*, size_t, cl_uint, cl_int*);
    using clSharedMemAllocINTEL_fn = void* (*)(cl_context, cl_device_id, const cl_mem_properties_intel*, size_t, cl_uint, cl_int*);
    using clMemFreeINTEL_fn = cl_int (*)(cl_context, void*);
    using clMemBlockingFreeINTEL_fn = cl_int (*)(cl_context, void*);
    using clEnqueueMemFillINTEL_fn = cl_int (*)(cl_command_queue, void*, const void*, size_t, size_t, cl_uint, const cl_event*, cl_event*);
    using clSetKernelArgMemPointerINTEL_fn = cl_int (*)(cl_kernel, cl_uint, void*);
    using clEnqueueMemcpyINTEL_fn = cl_int (*)(cl_command_queue, cl_bool, void*, const void*, size_t, cl_uint, const cl_event*, cl_event*);
    using clGetMemAllocInfoINTEL_fn = cl_int (*)(cl_context, const void*, cl_mem_info_intel, size_t, void*, size_t*);

    clHostMemAllocINTEL_fn m_clHostMemAllocINTEL = nullptr;
    clDeviceMemAllocINTEL_fn m_clDeviceMemAllocINTEL = nullptr;
    clSharedMemAllocINTEL_fn m_clSharedMemAllocINTEL = nullptr;
    clMemFreeINTEL_fn m_clMemFreeINTEL = nullptr;
    clMemBlockingFreeINTEL_fn m_clMemBlockingFreeINTEL = nullptr;
    clEnqueueMemFillINTEL_fn m_clEnqueueMemFillINTEL = nullptr;
    clSetKernelArgMemPointerINTEL_fn m_clSetKernelArgMemPointerINTEL = nullptr;
    clEnqueueMemcpyINTEL_fn m_clEnqueueMemcpyINTEL = nullptr;
    clGetMemAllocInfoINTEL_fn m_clGetMemAllocInfoINTEL = nullptr;
};

}  // namespace umsh::backends::intel::ocl

#endif // __UMSH_BACKEND_INTEL