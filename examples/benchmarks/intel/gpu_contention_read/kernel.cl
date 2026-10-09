typedef enum {
    LSC_FS_THREAD_GROUP,
    LSC_FS_LOCAL,
    LSC_FS_TILE,
    LSC_FS_GPU,
    LSC_FS_GPUs,
    LSC_FS_SYSTEM_RELEASE,
    LSC_FS_SYSTEM_ACQUIRE
} LSC_FS;

typedef enum {
    LSC_FT_DEFAULT,
    LSC_FT_EVICT,
    LSC_FT_INVALIDATE,
    LSC_FT_DISCARD,
    LSC_FT_CLEAN,
    LSC_FT_L3
} LSC_FT;

enum LSC_LDCC {
    LSC_LDCC_DEFAULT      = 0,
    LSC_LDCC_L1UC_L3UC    = 1,   // Override to L1 uncached and L3 uncached
    LSC_LDCC_L1UC_L3C     = 2,   // Override to L1 uncached and L3 cached
    LSC_LDCC_L1C_L3UC     = 3,   // Override to L1 cached and L3 uncached
    LSC_LDCC_L1C_L3C      = 4,   // Override to L1 cached and L3 cached
    LSC_LDCC_L1S_L3UC     = 5,   // Override to L1 streaming load and L3 uncached
    LSC_LDCC_L1S_L3C      = 6,   // Override to L1 streaming load and L3 cached
    LSC_LDCC_L1IAR_L3C    = 7,   // Override to L1 invalidate-after-read, and L3 cached
};

ulong __builtin_IB_lsc_load_global_ulong(const __global ulong *base, int immElemOff, enum LSC_LDCC cacheOpt);

__kernel void contention_read(__global long* data, long count) {
    size_t gid = get_global_id(0);
    if (gid >= count) return;

    // All threads read from the same address (index 0)
    __global ulong* read_p = (__global ulong*)&data[0];
    
    for (int i = 0; i < 100; ++i) {
        ulong x = __builtin_IB_lsc_load_global_ulong(read_p, 0, LSC_LDCC_L1UC_L3UC);
        if (x == -1) data[gid] = i + 1;
    }
}
