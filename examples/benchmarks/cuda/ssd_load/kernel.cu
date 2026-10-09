#include <cstddef>

#include <cuda_runtime.h>

namespace {

__global__ void compare_payload(const unsigned char* actual,
                                const unsigned char* expected,
                                size_t count,
                                unsigned long long* first_mismatch) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count && actual[index] != expected[index]) {
        atomicMin(first_mismatch, static_cast<unsigned long long>(index));
    }
}

}  // namespace

cudaError_t launch_cuda_ssd_payload_compare(
    const unsigned char* actual, const unsigned char* expected,
    size_t count, unsigned long long* first_mismatch
) {
    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        (count + kThreads - 1) / kThreads
    );
    compare_payload<<<blocks, kThreads>>>(
        actual, expected, count, first_mismatch
    );
    return cudaGetLastError();
}
