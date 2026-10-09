#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/core/core.hpp>
#include <common/benchmark/base.hpp>

using namespace umsh;
using namespace umsh::core;
using namespace umsh::backends::cuda;

class CudaBenchmark : public UmshBenchmark<CudaCore> {
public:
    CudaBenchmark(Core<CudaCore>* core, Config config) 
        : UmshBenchmark<CudaCore>(core, std::move(config)) {
    }
    
    virtual ~CudaBenchmark() = default;

protected:
    // Cuda specific context or state if needed

private:
    CudaBenchmark(const CudaBenchmark&) = delete;
    CudaBenchmark& operator=(const CudaBenchmark&) = delete;
};

#endif  // __UMSH_BACKEND_CUDA
