#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/backends/intel/ocl/context.hpp>
#include <umsh/log/log.hpp>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <vector>
#include <string>

namespace umsh::backends::intel::ocl {

class Compiler {
public:
    static std::string get_default_build_options() {
        std::string opts = "-I .";
#if defined(__UMSH_GPU_INTEL)
        opts += " -D__UMSH_GPU_INTEL";
#endif
#if defined(__UMSH_GPU_INTEL_ARL)
        opts += " -DARCH_INTEL_ARL";
#endif
#if defined(__UMSH_GPU_INTEL_MTL)
        opts += " -DARCH_INTEL_MTL";
#endif
#if defined(__UMSH_GPU_INTEL_RPL)
        opts += " -DARCH_INTEL_RPL";
#endif
#if defined(__UMSH_GPU_INTEL_LNL)
        opts += " -DARCH_INTEL_LNL";
#endif
        return opts;
    }

    static cl_program build_program_from_source(Context& context, const std::string& source, const std::string& options = "") {
        const char* source_ptr = source.c_str();
        size_t source_size = source.size();
        cl_int err;
        
        cl_program program = clCreateProgramWithSource(context(), 1, &source_ptr, &source_size, &err);
        if (err != CL_SUCCESS) {
            ULOG(ERROR) << "Failed to create program from source: " << err;
            return nullptr;
        }

        std::string build_opts = get_default_build_options();
        if (!options.empty()) {
            build_opts += " " + options;
        }

        err = clBuildProgram(program, 0, nullptr, build_opts.c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size;
            clGetProgramBuildInfo(program, context.get_device()(), CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::vector<char> log(log_size);
            clGetProgramBuildInfo(program, context.get_device()(), CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            ULOG(ERROR) << "OpenCL Kernel Build Log:\n" << log.data();
            clReleaseProgram(program);
            return nullptr;
        }

        return program;
    }

    static cl_program build_program_from_file(Context& context, const std::string& filename, const std::string& options = "") {
        namespace fs = std::filesystem;
        fs::path source_path(filename);
        std::error_code error;
        if (!source_path.is_absolute() &&
            !fs::is_regular_file(source_path, error)) {
            error.clear();
            const fs::path executable = fs::read_symlink("/proc/self/exe", error);
            if (!error) {
                const fs::path beside_executable =
                    executable.parent_path() / source_path;
                if (fs::is_regular_file(beside_executable, error)) {
                    source_path = beside_executable;
                }
            }
        }

        std::ifstream file(source_path);
        if (!file.is_open()) {
            ULOG(INFO) << "Could not open kernel file: " << source_path;
            return nullptr;
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        std::string source_options = options;
        const fs::path source_directory = source_path.parent_path();
        if (!source_directory.empty()) {
            source_options += " -I\"" + source_directory.string() + "\"";
        }
        return build_program_from_source(context, buffer.str(), source_options);
    }
};

} // namespace umsh::backends::intel::ocl

#endif
