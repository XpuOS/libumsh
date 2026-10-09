#include "gpu.cl"

__kernel void intel_gpu_write_kernel(
    __global long* data, 
    long count, 
    int mode, 
    int scope, 
    volatile __global int* global_sync_ptr, 
    long total_threads
) {
    size_t gid = get_global_id(0);
    if (gid >= count) return;

    // Use the generated functions from gpu.cl
    intel_write_long(data, gid, (long)gid, (AccessMode)mode, (Scope)scope, global_sync_ptr, total_threads);
}
