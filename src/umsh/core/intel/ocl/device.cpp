#ifdef __UMSH_BACKEND_INTEL

#include "umsh/core/backends/intel/ocl/device.hpp"

#include <CL/opencl.hpp>
#include <string>
#include <system_error>
#include <vector>

#include <umsh/log/log.hpp>


namespace umsh::backends::intel::ocl {

Device::Device(cl_uint platform_id, cl_uint device_id)
    : cl::Device(), m_platform(), m_platform_name(), m_device_name(), m_device_type(0)
{
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platform_id >= platforms.size()) {
        throw std::system_error(
            std::make_error_code(std::errc::no_such_device),
            "Invalid OpenCL platform ID: " + std::to_string(platform_id));
    }
    m_platform = platforms[platform_id];

    m_platform.getInfo(CL_PLATFORM_NAME, &m_platform_name);

    std::vector<cl::Device> devices;
    m_platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
    if (device_id >= devices.size()) {
        throw std::system_error(
            std::make_error_code(std::errc::no_such_device),
            "Invalid OpenCL device ID: " + std::to_string(device_id));
    }
    
    // Assign the device to the base class cl::Device
    *static_cast<cl::Device*>(this) = devices[device_id];

    this->getInfo(CL_DEVICE_NAME, &m_device_name);
    this->getInfo(CL_DEVICE_TYPE, &m_device_type);
}

const std::string Device::get_device_type() const {
    switch (m_device_type) {
        case CL_DEVICE_TYPE_CPU:
            return "CPU";
        case CL_DEVICE_TYPE_GPU:
            return "GPU";
        case CL_DEVICE_TYPE_ACCELERATOR:
            return "Accelerator";
        case CL_DEVICE_TYPE_CUSTOM:
            return "Custom";
        default:
            return "Unknown";
    }
}

void Device::print_all_devices() {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    ULOG(INFO) << "Number of platforms: " << platforms.size();

    for (size_t platform_id = 0; platform_id < platforms.size(); ++platform_id) {
        std::string platformName;
        platforms[platform_id].getInfo(CL_PLATFORM_NAME, &platformName);
        ULOG(INFO) << "Platform [" << platform_id << "]: " << platformName;

        std::vector<cl::Device> devices;
        platforms[platform_id].getDevices(CL_DEVICE_TYPE_ALL, &devices);

        for (size_t device_id = 0; device_id < devices.size(); ++device_id) {
            std::string deviceName;
            devices[device_id].getInfo(CL_DEVICE_NAME, &deviceName);

            cl_device_type deviceType;
            devices[device_id].getInfo(CL_DEVICE_TYPE, &deviceType);

            std::string deviceTypeStr;
            switch (deviceType) {
                case CL_DEVICE_TYPE_CPU:
                    deviceTypeStr = "CPU";
                    break;
                case CL_DEVICE_TYPE_GPU:
                    deviceTypeStr = "GPU";
                    break;
                case CL_DEVICE_TYPE_ACCELERATOR:
                    deviceTypeStr = "Accelerator";
                    break;
                case CL_DEVICE_TYPE_CUSTOM:
                    deviceTypeStr = "Custom";
                    break;
                default:
                    deviceTypeStr = "Unknown";
            }
            ULOG(INFO) << "\tDevice[" << device_id << "]: " << deviceName << " (" << deviceTypeStr << ")";
        }
    }
}

Device Device::find_gpu_device(size_t index) {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);

    size_t gpu_count = 0;
    for (size_t platform_id = 0; platform_id < platforms.size(); ++platform_id) {
        std::vector<cl::Device> devices;
        platforms[platform_id].getDevices(CL_DEVICE_TYPE_GPU, &devices);
        for (size_t device_id = 0; device_id < devices.size(); ++device_id) {
            if (gpu_count == index) {
                std::string device_name;
                devices[device_id].getInfo(CL_DEVICE_NAME, &device_name);
                UDLOG(INFO) << "Found GPU device: " << device_name << " at platform " << platform_id << ", device " << device_id;
                return Device(platform_id, device_id);
            }
            ++gpu_count;
        }
    }

    throw std::system_error(
        std::make_error_code(std::errc::no_such_device),
        "No GPU device found at index: " + std::to_string(index));
}

Device Device::find_first_um_gpu_device() {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);

    for (size_t platform_id = 0; platform_id < platforms.size(); ++platform_id) {
        std::vector<cl::Device> devices;
        platforms[platform_id].getDevices(CL_DEVICE_TYPE_GPU, &devices);
        for (size_t device_id = 0; device_id < devices.size(); ++device_id) {
            cl_device_type device_type;
            devices[device_id].getInfo(CL_DEVICE_TYPE, &device_type);
            if (device_type == CL_DEVICE_TYPE_GPU) {
                std::string device_name;
                devices[device_id].getInfo(CL_DEVICE_NAME, &device_name);

                if (device_name.find("NVIDIA") == std::string::npos) {
                    UDLOG(INFO) << "Found UM GPU device: " << device_name << " at platform " << platform_id << ", device " << device_id;
                    return Device(platform_id, device_id);
                }
            }
        }
    }

    throw std::system_error(
        std::make_error_code(std::errc::no_such_device),
        "No integrated GPU device found");
}

} // namespace umsh::backends::intel::ocl

#endif  // __UMSH_BACKEND_INTEL
