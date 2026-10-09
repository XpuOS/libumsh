#include "gpu.cl"

__kernel void intel_gpu_read_kernel(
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
    long val = intel_read_long(data, gid, (AccessMode)mode, (Scope)scope, global_sync_ptr, total_threads);
    
    // Prevent optimization
    if (val == -1) {
        data[gid] = val + 1;
    }
}
