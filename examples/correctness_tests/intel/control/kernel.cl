#include <gpu.cl>
#include <control.cl>

#define WORDS 257
inline uint pattern(uint epoch, uint index) {
    return (epoch * 2654435761U) ^ (index * 2246822519U) ^ 0x9e3779b9U;
}

__kernel void exchange(__global uint* request, __global uint* reply,
                       __global uint* errors, __global uint* payload,
                       uint rounds, ulong spin_budget) {
    for (uint epoch = 1; epoch <= rounds; ++epoch) {
        if (!umsh_wait(request, epoch, spin_budget)) {
            umsh_set(errors, 1);
            return;
        }
        for (uint i = 0; i < WORDS; ++i) {
            if (intel_load_uint(payload, i, ACCESS_BYPASS) != pattern(epoch, i))
                umsh_set(errors, 2);
            intel_store_uint(payload, WORDS + i, ~pattern(epoch, i), ACCESS_BYPASS);
        }
        umsh_set(reply, epoch);
    }
}

__kernel void wait_timeout(__global uint* flag, __global uint* result) {
    umsh_set(result, umsh_wait(flag, 7, 128) ? 2 : 1);
}
