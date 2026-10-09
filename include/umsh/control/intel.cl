#ifndef UMSH_CONTROL_INTEL_CL
#define UMSH_CONTROL_INTEL_CL

// Include the generated gpu.cl first. One work item participates in each
// operation; callers must separately synchronize any work group/grid peers.
#if !defined(ARCH_INTEL_ARL) && !defined(ARCH_INTEL_LNL)
#error "UMSH Intel control signaling requires Arrow or Lunar"
#endif

inline uint umsh_control_read(__global uint* flag) {
    const uint value = intel_load_uint(flag, 0, ACCESS_BYPASS);
    // Order following payload accesses and discard stale private-cache data.
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    _intel_raw_flush(true);
    return value;
}

inline void umsh_control_write(__global uint* flag, uint value) {
    // Complete prior payload writes before publishing the flag.
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    _intel_raw_flush(false);
    intel_store_uint(flag, 0, value, ACCESS_BYPASS);
    mem_fence(CLK_GLOBAL_MEM_FENCE);
}

inline bool umsh_wait(__global uint* flag, uint expected, ulong polls) {
    for (ulong n = 0; polls == 0 || n < polls; ++n)
        if (umsh_control_read(flag) == expected) return true;
    return false;
}

inline void umsh_set(__global uint* flag, uint value) {
    umsh_control_write(flag, value);
}

#endif
