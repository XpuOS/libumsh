
#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <string>
#include <CL/cl.h>

#include <umsh/log/log.hpp>

namespace umsh::backends::intel::ocl {

const std::string cl_get_error_string(cl_int error);

#define CL_CHECK(err) \
    if (err != CL_SUCCESS) { \
        ULOG(FATAL) << "OpenCL error " << ocl::cl_get_error_string(err) << \
        " at " << __FILE__ << ":" << __LINE__; \
    }

}  // namespace umsh::backends::intel::ocl

#endif  // __UMSH_BACKEND_INTEL