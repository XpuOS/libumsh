#if defined(ARCH_INTEL_RPL)
// RPL's integrated GPU does not advertise cl_khr_fp64 or LSC. Keep this test's
// RPL source limited to standard 32-bit OpenCL system-scope atomics for the
// isolated control mailbox; candidate data supports ordinary global access
// only.
typedef enum {
    SCOPE_NONE = 0,
    SCOPE_THREAD = 1,
    SCOPE_BLOCK = 2,
    SCOPE_KERNEL = 3
} Scope;

typedef enum {
    ACCESS_ALONE = 0,
    ACCESS_FLUSH = 1,
    ACCESS_BYPASS = 2
} AccessMode;

#elif !defined(UMSH_POLICY_GPU_HEADER_EMBEDDED)
#include <gpu.cl>
#endif

#define CONTROL_STRIDE 16
#define CONTROL_CPU_START (0 * CONTROL_STRIDE)
#define CONTROL_CPU_WRITER_ISSUED (1 * CONTROL_STRIDE)
#define CONTROL_CPU_ACK (2 * CONTROL_STRIDE)
#define CONTROL_CPU_ABORT (3 * CONTROL_STRIDE)
#define CONTROL_GPU_READY (4 * CONTROL_STRIDE)
#define CONTROL_GPU_WRITER_ISSUED (5 * CONTROL_STRIDE)
#define CONTROL_GPU_VERDICT_EPOCH (6 * CONTROL_STRIDE)
#define CONTROL_GPU_VERDICT_OUTCOME (CONTROL_GPU_VERDICT_EPOCH + 1)
#define CONTROL_GPU_HEARTBEAT (7 * CONTROL_STRIDE)
#define CONTROL_GPU_STATUS (8 * CONTROL_STRIDE)

#define GPU_STATUS_RUNNING 1
#define GPU_STATUS_DONE 2
#define GPU_STATUS_ABORTED 3
#define GPU_STATUS_WAIT_START_TIMEOUT 4
#define GPU_STATUS_WAIT_ACK_TIMEOUT 5
#define GPU_STATUS_DATA_MISMATCH 6
#define GPU_STATUS_PRIME_MISMATCH 7
#define GPU_STATUS_WAIT_WRITER_ISSUED_TIMEOUT 8

#define RESULT_WORDS 8
#define RESULT_OUTCOME 0
#define RESULT_READ_ATTEMPTS 1
#define RESULT_BAD_COUNT 2
#define RESULT_OLD_COUNT 3
#define RESULT_FIRST_BAD 4
#define RESULT_FIRST_OBSERVED 5
#define RESULT_PRIME_BAD_COUNT 6
#define RESULT_WRITER_ISSUED_OBSERVED 7

#define OUTCOME_FAIL 0
#define OUTCOME_PASS_IMMEDIATE 1
#define OUTCOME_PASS_CONVERGED 2

inline ulong mix64(ulong value) {
    value += 0x9e3779b97f4a7c15UL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9UL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebUL;
    return value ^ (value >> 31);
}

inline ulong pattern_value(ulong seed, ulong transfer, ulong index) {
    return mix64(seed ^ (transfer * 0xd6e8feb86659fd93UL) ^
                 (index * 0xa0761d6478bd642fUL));
}

inline uint control_load(volatile __global uint *control, uint index) {
#if defined(ARCH_INTEL_RPL)
    return atomic_load_explicit(
        (volatile __global atomic_uint *)(control + index),
        memory_order_acquire, memory_scope_all_svm_devices);
#else
    const uint value = intel_load_uint((__global uint *)control, index,
                                       ACCESS_BYPASS);
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    return value;
#endif
}

inline uint control_load_weak(volatile __global uint *control, uint index) {
#if defined(ARCH_INTEL_RPL)
    return atomic_load_explicit(
        (volatile __global atomic_uint *)(control + index),
        memory_order_relaxed, memory_scope_all_svm_devices);
#else
    return intel_load_uint((__global uint *)control, index, ACCESS_BYPASS);
#endif
}

inline void control_store(volatile __global uint *control, uint index,
                          uint value) {
#if defined(ARCH_INTEL_RPL)
    atomic_store_explicit(
        (volatile __global atomic_uint *)(control + index), value,
        memory_order_release, memory_scope_all_svm_devices);
#else
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    intel_store_uint((__global uint *)control, index, value, ACCESS_BYPASS);
#endif
}

inline void control_store_weak(volatile __global uint *control, uint index,
                               uint value) {
#if defined(ARCH_INTEL_RPL)
    atomic_store_explicit(
        (volatile __global atomic_uint *)(control + index), value,
        memory_order_relaxed, memory_scope_all_svm_devices);
#else
    intel_store_uint((__global uint *)control, index, value, ACCESS_BYPASS);
#endif
}

inline void verdict_store(volatile __global uint *control, uint epoch,
                          uint outcome) {
    control_store_weak(control, CONTROL_GPU_VERDICT_OUTCOME, outcome + 1U);
    control_store(control, CONTROL_GPU_VERDICT_EPOCH, epoch);
}

inline void heartbeat(volatile __global uint *control) {
    uint value = control_load_weak(control, CONTROL_GPU_HEARTBEAT);
    control_store_weak(control, CONTROL_GPU_HEARTBEAT, value + 1U);
}

inline int abort_requested(volatile __global uint *control) {
    return control_load(control, CONTROL_CPU_ABORT) != 0U;
}

inline void report_aborted(volatile __global uint *control) {
    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_ABORTED);
}

inline int wait_for_control(volatile __global uint *control, uint index,
                            uint expected, ulong spin_limit) {
    for (ulong spin = 0; spin < spin_limit; ++spin) {
        if (abort_requested(control)) return -1;
        if (control_load(control, index) == expected) return 1;
        if ((spin & 0xfffffUL) == 0UL) {
            heartbeat(control);
        }
    }
    return 0;
}

inline void policy_before_read(AccessMode mode, Scope scope) {
#if defined(ARCH_INTEL_ARL) || defined(ARCH_INTEL_MTL) || \
    defined(ARCH_INTEL_LNL)
    if (mode == ACCESS_FLUSH) intel_flush_scope(scope, 0, 1, true);
#else
    (void)mode;
    (void)scope;
#endif
}

inline ulong policy_read(volatile __global ulong *data, ulong index,
                         AccessMode mode) {
#if defined(ARCH_INTEL_ARL) || defined(ARCH_INTEL_MTL) || \
    defined(ARCH_INTEL_LNL)
    if (mode == ACCESS_BYPASS) {
        return intel_load_ulong((__global ulong *)data, index, mode);
    }
#else
    (void)mode;
#endif
    return data[index];
}

inline void policy_write(volatile __global ulong *data, ulong index,
                         ulong value, AccessMode mode) {
#if defined(ARCH_INTEL_ARL) || defined(ARCH_INTEL_MTL) || \
    defined(ARCH_INTEL_LNL)
    if (mode == ACCESS_BYPASS) {
        intel_store_ulong((__global ulong *)data, index, value, mode);
    } else {
        data[index] = value;
    }
#else
    (void)mode;
    data[index] = value;
#endif
}

inline void policy_after_write(AccessMode mode, Scope scope) {
#if defined(ARCH_INTEL_ARL) || defined(ARCH_INTEL_MTL) || \
    defined(ARCH_INTEL_LNL)
    if (mode == ACCESS_FLUSH) intel_flush_scope(scope, 0, 1, false);
#else
    (void)mode;
    (void)scope;
#endif
}

inline void result_store(__global ulong *results, uint epoch, uint field,
                         ulong value) {
    results[((ulong)(epoch - 1U) * RESULT_WORDS) + field] = value;
}

__kernel void control_live_probe(volatile __global uint *control,
                                 ulong spin_limit) {
    if (get_global_id(0) != 0) return;

    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_RUNNING);
    control_store(control, CONTROL_GPU_READY, 1U);
    const int start = wait_for_control(control, CONTROL_CPU_START, 1U,
                                       spin_limit);
    if (start <= 0) {
        control_store(control, CONTROL_GPU_STATUS,
                      start < 0 ? GPU_STATUS_ABORTED
                                : GPU_STATUS_WAIT_START_TIMEOUT);
        return;
    }

    control_store_weak(control, CONTROL_GPU_WRITER_ISSUED, 1U);
    verdict_store(control, 1U, OUTCOME_PASS_IMMEDIATE);
    const int ack = wait_for_control(control, CONTROL_CPU_ACK, 1U, spin_limit);
    if (ack <= 0) {
        control_store(control, CONTROL_GPU_STATUS,
                      ack < 0 ? GPU_STATUS_ABORTED
                              : GPU_STATUS_WAIT_ACK_TIMEOUT);
        return;
    }
    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_DONE);
}

__kernel void cpu_to_gpu_in_kernel(
    volatile __global ulong *data,
    __global ulong *results,
    volatile __global uint *control,
    ulong words,
    uint rounds,
    ulong seed,
    ulong transfer_base,
    int read_mode,
    int read_scope,
    uint max_read_attempts,
    ulong read_backoff_iterations,
    ulong spin_limit) {
    if (get_global_id(0) != 0) return;

    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_RUNNING);
    for (uint round_index = 0; round_index < rounds; ++round_index) {
        const uint epoch = round_index + 1U;
        const ulong transfer = transfer_base + (ulong)epoch;
        ulong prime_bad = 0;

        policy_before_read((AccessMode)read_mode, (Scope)read_scope);
        for (ulong i = 0; i < words; ++i) {
            if ((i & 0xfffUL) == 0UL && abort_requested(control)) {
                report_aborted(control);
                return;
            }
            const ulong observed =
                policy_read(data, i, (AccessMode)read_mode);
            const ulong expected = pattern_value(seed, transfer - 1UL, i);
            prime_bad += observed != expected;
        }
        result_store(results, epoch, RESULT_PRIME_BAD_COUNT, prime_bad);

        // Exact comparison covers every word. The ready token has a true data
        // dependency on the complete prime verdict: mismatch publishes a
        // non-epoch token and terminates this kernel before candidate data.
        const uint prime_failed = prime_bad != 0UL;
        const uint ready_value = epoch ^ prime_failed;
        control_store(control, CONTROL_GPU_READY, ready_value);
        if (prime_failed) {
            control_store(control, CONTROL_GPU_STATUS,
                          GPU_STATUS_PRIME_MISMATCH);
            return;
        }

        int wait_result = wait_for_control(
            control, CONTROL_CPU_START, epoch, spin_limit);
        if (wait_result <= 0) {
            control_store(control, CONTROL_GPU_STATUS,
                          wait_result < 0 ? GPU_STATUS_ABORTED
                                          : GPU_STATUS_WAIT_START_TIMEOUT);
            return;
        }

        ulong final_bad = words;
        ulong final_old = 0;
        ulong first_bad = 0;
        ulong first_observed = 0;
        uint attempts_used = 0;
        uint outcome = OUTCOME_FAIL;
        bool writer_issued_observed = false;
        ulong preissue_snapshots = 0;

        // Observe before and during the producer write. Transitional snapshots
        // do not consume the mismatch budget, but any exact complete snapshot
        // proves transfer. A mismatch counts only when the snapshot started
        // after writer-issued was already visible.
        while (attempts_used < max_read_attempts) {
            const bool issued_before =
                control_load_weak(control, CONTROL_CPU_WRITER_ISSUED) == epoch;
            ulong bad = 0;
            ulong old = 0;
            ulong attempt_first_bad = 0;
            ulong attempt_first_observed = 0;

            policy_before_read((AccessMode)read_mode, (Scope)read_scope);

            for (ulong i = 0; i < words; ++i) {
                if ((i & 0xfffUL) == 0UL && abort_requested(control)) {
                    report_aborted(control);
                    return;
                }
                ulong observed = policy_read(data, i,
                                             (AccessMode)read_mode);
                ulong expected = pattern_value(seed, transfer, i);
                if (observed != expected) {
                    if (bad == 0) {
                        attempt_first_bad = i;
                        attempt_first_observed = observed;
                    }
                    ++bad;
                    if (observed == pattern_value(seed, transfer - 1UL, i)) {
                        ++old;
                    }
                }
            }

            const bool issued_after =
                control_load_weak(control, CONTROL_CPU_WRITER_ISSUED) == epoch;
            writer_issued_observed =
                writer_issued_observed || issued_before || issued_after;
            heartbeat(control);

            if (issued_before) {
                ++attempts_used;
            }
            if (bad == 0) {
                final_bad = bad;
                final_old = old;
                first_bad = attempt_first_bad;
                first_observed = attempt_first_observed;
                // This outcome describes convergence inside this outer
                // attempt. The host also promotes any later-attempt success.
                outcome = attempts_used > 1 ? OUTCOME_PASS_CONVERGED
                                            : OUTCOME_PASS_IMMEDIATE;
                break;
            }
            if (issued_before) {
                final_bad = bad;
                final_old = old;
                first_bad = attempt_first_bad;
                first_observed = attempt_first_observed;
            } else if (!issued_after &&
                       ++preissue_snapshots >= spin_limit) {
                control_store(control, CONTROL_GPU_STATUS,
                              GPU_STATUS_WAIT_WRITER_ISSUED_TIMEOUT);
                return;
            }

            for (volatile ulong delay = 0; delay < read_backoff_iterations;
                 ++delay) {
                if ((delay & 0xffffUL) == 0UL &&
                    abort_requested(control)) {
                    report_aborted(control);
                    return;
                }
            }
        }

        result_store(results, epoch, RESULT_OUTCOME, outcome);
        result_store(results, epoch, RESULT_READ_ATTEMPTS, attempts_used);
        result_store(results, epoch, RESULT_BAD_COUNT, final_bad);
        result_store(results, epoch, RESULT_OLD_COUNT, final_old);
        result_store(results, epoch, RESULT_FIRST_BAD, first_bad);
        result_store(results, epoch, RESULT_FIRST_OBSERVED, first_observed);
        result_store(results, epoch, RESULT_WRITER_ISSUED_OBSERVED,
                     writer_issued_observed ? 1UL : 0UL);
        // Publish outcome with the weak control store, then order and publish
        // epoch with the strong control store. The host refreshes and observes
        // epoch before consuming outcome, avoiding a 64-bit token.
        verdict_store(control, epoch, outcome);

        wait_result = wait_for_control(control, CONTROL_CPU_ACK, epoch,
                                       spin_limit);
        if (wait_result <= 0) {
            control_store(control, CONTROL_GPU_STATUS,
                          wait_result < 0 ? GPU_STATUS_ABORTED
                                          : GPU_STATUS_WAIT_ACK_TIMEOUT);
            return;
        }
        if (outcome == OUTCOME_FAIL) {
            control_store(control, CONTROL_GPU_STATUS,
                          GPU_STATUS_DATA_MISMATCH);
            return;
        }
    }
    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_DONE);
}

__kernel void gpu_to_cpu_in_kernel(
    volatile __global ulong *data,
    __global ulong *results,
    volatile __global uint *control,
    ulong words,
    uint rounds,
    ulong seed,
    ulong transfer_base,
    int write_mode,
    int write_scope,
    ulong spin_limit) {
    if (get_global_id(0) != 0) return;
    (void)results;

    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_RUNNING);
    for (uint round_index = 0; round_index < rounds; ++round_index) {
        const uint epoch = round_index + 1U;
        control_store(control, CONTROL_GPU_READY, epoch);
        int wait_result = wait_for_control(
            control, CONTROL_CPU_START, epoch, spin_limit);
        if (wait_result <= 0) {
            control_store(control, CONTROL_GPU_STATUS,
                          wait_result < 0 ? GPU_STATUS_ABORTED
                                          : GPU_STATUS_WAIT_START_TIMEOUT);
            return;
        }

        const ulong transfer = transfer_base + (ulong)epoch;
        for (ulong i = 0; i < words; ++i) {
            if ((i & 0xfffUL) == 0UL && abort_requested(control)) {
                report_aborted(control);
                return;
            }
            policy_write(data, i, pattern_value(seed, transfer, i),
                         (AccessMode)write_mode);
        }
        policy_after_write((AccessMode)write_mode, (Scope)write_scope);

        // This is an issue-complete hint, not a visibility release. Keep it a
        // relaxed/weak control store so it does not order candidate data.
        control_store_weak(control, CONTROL_GPU_WRITER_ISSUED, epoch);

        wait_result = wait_for_control(control, CONTROL_CPU_ACK, epoch,
                                       spin_limit);
        if (wait_result <= 0) {
            control_store(control, CONTROL_GPU_STATUS,
                          wait_result < 0 ? GPU_STATUS_ABORTED
                                          : GPU_STATUS_WAIT_ACK_TIMEOUT);
            return;
        }
    }
    control_store(control, CONTROL_GPU_STATUS, GPU_STATUS_DONE);
}
