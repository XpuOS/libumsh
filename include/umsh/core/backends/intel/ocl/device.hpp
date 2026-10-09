#pragma once
#ifdef __UMSH_BACKEND_INTEL

#include <memory>
#include <string>

#include <CL/cl.h>
#include <CL/opencl.hpp>

namespace umsh::backends::intel::ocl {

class Device : public cl::Device {
public:
    using ptr = std::unique_ptr<Device>;

    Device(cl_uint platform_id, cl_uint device_id);

    static void print_all_devices();
    static Device find_gpu_device(size_t index = 0);
    static Device find_first_um_gpu_device();

    cl::Platform &get_cl_platform() { return m_platform; }

    std::string get_platform_name();
    const std::string& get_device_name() const { return m_device_name; }
    const std::string get_device_type() const;

private:
    cl::Platform m_platform;
    std::string m_platform_name;
    std::string m_device_name;
    cl_device_type m_device_type;
};

}  // namespace umsh::backends::intel::ocl

#endif  // __UMSH_BACKEND_INTEL