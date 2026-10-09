#pragma once

#ifdef __UMSH_GPU_CUDA

#include <cuda_runtime.h>

#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif

namespace umsh::testing::raw::cuda {

// CUDA cache operators are raw implementation choices. They are not the
// canonical Read/Write policies from the paper.
enum class CudaRawLoadOp {
    LdGlobal = 0,
    LdCa,
    LdCg,
    LdCv,
};

enum class CudaRawStoreOp {
    StGlobal = 0,
    StCg,
    StWt,
};

enum class CudaRawFence {
    None = 0,
    Device,
    System,
};

// ============================================================
// 2. Memory Primitives - Applicable to Scenario 2
// ============================================================
#define PTX_ASM_LOAD(op, type_asm, reg_constraint) \
    asm volatile(op "." type_asm " %0, [%1];" : "=" reg_constraint (val) : "l"(ptr))

#define PTX_ASM_STORE(op, type_asm, reg_constraint) \
    asm volatile(op "." type_asm " [%0], %1;" : : "l"(ptr), reg_constraint (val))

#ifdef __CUDACC__
template <typename T>
__device__ __forceinline__ T cuda_load(
    volatile T* ptr, CudaRawLoadOp op = CudaRawLoadOp::LdGlobal) {
    T val;
    
    if constexpr (sizeof(T) == 8) {
        switch (op) {
            case CudaRawLoadOp::LdCa:
                asm volatile("ld.global.ca.s64 %0, [%1];" : "=l"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdCg:
                asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdCv:
                asm volatile("ld.global.cv.s64 %0, [%1];" : "=l"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdGlobal:
            default:
                val = *ptr;
                break;
        }
    } else if constexpr (sizeof(T) == 4) {
        switch (op) {
            case CudaRawLoadOp::LdCa:
                asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdCg:
                asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdCv:
                asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
                break;
            case CudaRawLoadOp::LdGlobal:
            default:
                val = *ptr;
                break;
        }
    } else {
        val = *ptr;
    }
    
    return val;
}

template <typename T>
__device__ __forceinline__ void cuda_store(
    volatile T* ptr, T val, CudaRawStoreOp op = CudaRawStoreOp::StGlobal) {
    if constexpr (sizeof(T) == 8) {
        switch (op) {
            case CudaRawStoreOp::StCg:
                asm volatile("st.global.cg.s64 [%0], %1;" : : "l"(ptr), "l"(val));
                break;
            case CudaRawStoreOp::StWt:
                asm volatile("st.global.wt.s64 [%0], %1;" : : "l"(ptr), "l"(val));
                break;
            case CudaRawStoreOp::StGlobal:
            default:
                asm volatile("st.global.s64 [%0], %1;" : : "l"(ptr), "l"(val));
                break;
        }
    } else if constexpr (sizeof(T) == 4) {
        switch (op) {
            case CudaRawStoreOp::StCg:
                asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(ptr), "r"(val));
                break;
            case CudaRawStoreOp::StWt:
                asm volatile("st.global.wt.s32 [%0], %1;" : : "l"(ptr), "r"(val));
                break;
            case CudaRawStoreOp::StGlobal:
            default:
                asm volatile("st.global.s32 [%0], %1;" : : "l"(ptr), "r"(val));
                break;
        }
    } else {
        *ptr = val;
    }
}
#endif

#ifdef __CUDACC__
__device__ __forceinline__ void cuda_raw_fence(CudaRawFence fence) {
    if (fence == CudaRawFence::System) {
        __threadfence_system();
    } else if (fence == CudaRawFence::Device) {
        __threadfence();
    }
}

__device__ __forceinline__ long cuda_read_long(
    volatile long* base, size_t idx, CudaRawLoadOp op) {
    return cuda_load(base + idx, op);
}

__device__ __forceinline__ void cuda_write_long(
    long* base, size_t idx, long value, CudaRawStoreOp op,
    CudaRawFence post_write_fence = CudaRawFence::None) {
    cuda_store(base + idx, value, op);
    cuda_raw_fence(post_write_fence);
}
#endif

}  // namespace umsh::testing::raw::cuda

#endif  // __UMSH_GPU_CUDA
