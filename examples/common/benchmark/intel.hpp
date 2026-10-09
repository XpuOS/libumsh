#pragma once

#ifdef __UMSH_BACKEND_INTEL

#include <umsh/core/core.hpp>
#include <common/benchmark/base.hpp>

using namespace umsh;
using namespace umsh::core;
using namespace umsh::backends::intel;

class IntelBenchmark : public UmshBenchmark<IntelCore> {
public:
    IntelBenchmark(Core<IntelCore>* core, Config config) 
        : UmshBenchmark<IntelCore>(core, std::move(config)) {
        m_context = m_core->get_ocl_context();
    }
    
    virtual ~IntelBenchmark() = default;

protected:
    ocl::Context* m_context;

private:
    IntelBenchmark(const IntelBenchmark&) = delete;
    IntelBenchmark& operator=(const IntelBenchmark&) = delete;
};

#endif  // __UMSH_BACKEND_INTEL