#pragma once

#include <memory>

// Include backend implementations to get complete type definitions
#if defined(__UMSH_BACKEND_CUDA)
    #include <umsh/core/backends/cuda/cpu.cuh>
#elif defined(__UMSH_BACKEND_INTEL)
    #include <umsh/core/backends/intel/cpu.hpp>
#elif defined(__UMSH_BACKEND_ROCM)
    #include <umsh/core/backends/rocm/cpu.hpp>
#endif

namespace umsh::core {

// Backend Selection Strategy
#if defined(__UMSH_BACKEND_CUDA)
    using PlatformCore = umsh::backends::cuda::CudaCore;
#elif defined(__UMSH_BACKEND_INTEL)
    using PlatformCore = umsh::backends::intel::IntelCore;
#elif defined(__UMSH_BACKEND_ROCM)
    using PlatformCore = umsh::backends::rocm::RocmCore;
#else
    #error "No backend specified. Define one of: __UMSH_BACKEND_CUDA, __UMSH_BACKEND_INTEL, or __UMSH_BACKEND_ROCM"
#endif

using PlatformCorePtr = std::unique_ptr<PlatformCore>;

}  // namespace umsh::core
