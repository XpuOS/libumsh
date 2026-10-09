#pragma once

#include <cstddef>
#include <cstring>

#include <umsh/types.hpp>

namespace umsh::tools::memory {

inline void fill(void* addr, size_t size, unsigned char value,
                 umsh::binding::CpuCachePolicy cache_policy) {
#if defined(__aarch64__)
    if (cache_policy == umsh::binding::CpuCachePolicy::Uncached) {
        // Avoid glibc's dc zva memset path on UC mappings, which can SIGBUS on AArch64.
        volatile unsigned char* bytes = static_cast<volatile unsigned char*>(addr);
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = value;
        }
        return;
    }
#endif

    std::memset(addr, value, size);
}

}  // namespace umsh::tools::memory
