#include "protocol.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda/atomic>

namespace umsh::correctness::cuda_policy_transfer {
namespace {

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

__device__ __forceinline__ std::uint64_t pattern_value(
    std::uint64_t seed, std::uint64_t transfer, std::uint64_t index) {
    return mix64(seed ^ (transfer * 0xd6e8feb86659fd93ULL) ^
                 (index * 0xa0761d6478bd642fULL));
}

__device__ __forceinline__ std::uint32_t control_load_relaxed(
    const std::uint32_t* ptr) {
    auto& value = *const_cast<std::uint32_t*>(ptr);
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> flag(value);
    return flag.load(cuda::memory_order_relaxed);
}

__device__ __forceinline__ std::uint32_t control_load_acquire(
    const std::uint32_t* ptr) {
    auto& value = *const_cast<std::uint32_t*>(ptr);
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> flag(value);
    return flag.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void control_store_relaxed(std::uint32_t* ptr,
                                                       std::uint32_t value) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> flag(*ptr);
    flag.store(value, cuda::memory_order_relaxed);
}

__device__ __forceinline__ void control_store_release(std::uint32_t* ptr,
                                                       std::uint32_t value) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> flag(*ptr);
    flag.store(value, cuda::memory_order_release);
}

__device__ __forceinline__ void result_store_relaxed(std::uint64_t* ptr,
                                                      std::uint64_t value) {
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system> word(*ptr);
    word.store(value, cuda::memory_order_relaxed);
}

__device__ __forceinline__ void compiler_dependency(std::uint64_t value) {
    asm volatile("" : : "l"(value) : "memory");
}

template <GpuReadMode Mode>
__device__ __forceinline__ std::uint64_t data_load(
    const std::uint64_t* ptr) {
    std::uint64_t value;
    if constexpr (Mode == GpuReadMode::L1L2) {
        asm volatile("ld.global.ca.u64 %0, [%1];"
                     : "=l"(value) : "l"(ptr) : "memory");
    } else if constexpr (Mode == GpuReadMode::L2Only) {
        asm volatile("ld.global.cg.u64 %0, [%1];"
                     : "=l"(value) : "l"(ptr) : "memory");
    } else if constexpr (Mode == GpuReadMode::Volatile) {
        asm volatile("ld.global.cv.u64 %0, [%1];"
                     : "=l"(value) : "l"(ptr) : "memory");
    } else {
        asm volatile("ld.global.u64 %0, [%1];"
                     : "=l"(value) : "l"(ptr) : "memory");
    }
    return value;
}

template <GpuWriteMode Mode>
__device__ __forceinline__ void data_store(std::uint64_t* ptr,
                                           std::uint64_t value) {
    if constexpr (Mode == GpuWriteMode::L2Only) {
        asm volatile("st.global.cg.u64 [%0], %1;"
                     : : "l"(ptr), "l"(value) : "memory");
    } else if constexpr (Mode == GpuWriteMode::WriteThrough) {
        asm volatile("st.global.wt.u64 [%0], %1;"
                     : : "l"(ptr), "l"(value) : "memory");
    } else {
        asm volatile("st.global.u64 [%0], %1;"
                     : : "l"(ptr), "l"(value) : "memory");
    }
}

template <PostWriteFence Fence>
__device__ __forceinline__ void apply_post_write_fence() {
    if constexpr (Fence == PostWriteFence::Device) {
        __threadfence();
    } else if constexpr (Fence == PostWriteFence::System) {
        __threadfence_system();
    }
}

__device__ __forceinline__ void gpu_pause(std::uint64_t iterations) {
    for (std::uint64_t i = 0; i < iterations; ++i) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#else
        asm volatile("nop;");
#endif
    }
}

__device__ int wait_for_control(const std::uint32_t* control,
                                std::size_t index,
                                std::uint32_t value,
                                std::uint64_t spin_limit,
                                bool acquire_target) {
    for (std::uint64_t spin = 0; spin < spin_limit; ++spin) {
        if (control_load_relaxed(control + kControlCpuAbort) != 0) return -1;
        const std::uint32_t observed =
            acquire_target ? control_load_acquire(control + index)
                           : control_load_relaxed(control + index);
        if (observed == value) return 1;
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    return 0;
}

__device__ void publish_result(std::uint64_t* result,
                               std::uint64_t outcome,
                               std::uint64_t completed_rounds,
                               std::uint64_t round,
                               std::uint64_t read_attempts,
                               std::uint64_t bad_count,
                               std::uint64_t old_count,
                               std::uint64_t first_bad,
                               std::uint64_t first_observed,
                               std::uint64_t post_issue_attempts,
                               std::uint64_t writer_issued_observed) {
    result_store_relaxed(result + kResultOutcome, outcome);
    result_store_relaxed(result + kResultCompletedRounds, completed_rounds);
    result_store_relaxed(result + kResultRound, round);
    result_store_relaxed(result + kResultReadAttempts, read_attempts);
    result_store_relaxed(result + kResultBadCount, bad_count);
    result_store_relaxed(result + kResultOldCount, old_count);
    result_store_relaxed(result + kResultFirstBad, first_bad);
    result_store_relaxed(result + kResultFirstObserved, first_observed);
    result_store_relaxed(result + kResultPostIssueAttempts,
                         post_issue_attempts);
    result_store_relaxed(result + kResultWriterIssuedObserved,
                         writer_issued_observed);
}

template <Direction TransferDirection,
          GpuReadMode ReadMode,
          GpuWriteMode WriteMode,
          PostWriteFence WriteFence>
__global__ void policy_transfer_kernel(std::uint64_t* data,
                                       std::uint32_t* control,
                                       std::uint64_t* result,
                                       KernelConfig config) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    control_store_relaxed(control + kControlGpuStatus, kGpuStatusRunning);
    control_store_relaxed(control + kControlGpuHeartbeat, 1);

    bool any_converged = false;
    std::uint64_t max_read_attempts = 0;
    std::uint64_t max_post_issue_attempts = 0;
    bool any_writer_issued_observed = false;
    for (std::uint32_t round = 0; round < config.rounds; ++round) {
        const std::uint64_t transfer = config.transfer_base + round + 1;

        if constexpr (TransferDirection == Direction::CpuToGpu) {
            // Verify and prime the selected read path with the previous epoch.
            // Ready is a relaxed marker whose execution is control-dependent
            // on this complete validation. There is intentionally no system
            // fence between these loads and the candidate loads below.
            std::uint64_t prime_bad = 0;
            std::uint64_t prime_older = 0;
            std::uint64_t prime_first_bad = 0;
            std::uint64_t prime_first_observed = 0;
            std::uint64_t prime_dependency = 0;
            for (std::uint64_t i = 0; i < config.words; ++i) {
                const std::uint64_t observed = data_load<ReadMode>(data + i);
                prime_dependency ^= observed;
                if (observed !=
                    pattern_value(config.seed, transfer - 1, i)) {
                    if (prime_bad == 0) {
                        prime_first_bad = i;
                        prime_first_observed = observed;
                    }
                    ++prime_bad;
                    if (observed ==
                        pattern_value(config.seed, transfer - 2, i)) {
                        ++prime_older;
                    }
                }
            }
            compiler_dependency(prime_dependency ^ prime_bad);
            if (prime_bad != 0) {
                publish_result(result, kOutcomeFail, round, round, 1,
                               prime_bad, prime_older, prime_first_bad,
                               prime_first_observed, 0, 0);
                control_store_release(control + kControlGpuStatus,
                                      kGpuStatusPrimeMismatch);
                return;
            }
        }

        control_store_relaxed(control + kControlGpuReady,
                              static_cast<std::uint32_t>(transfer));
        control_store_relaxed(control + kControlGpuHeartbeat, round + 2);

        const int start = wait_for_control(
            control, kControlCpuStart, static_cast<std::uint32_t>(transfer),
            config.spin_limit, false);
        if (start <= 0) {
            control_store_release(
                control + kControlGpuStatus,
                start < 0 ? kGpuStatusAborted : kGpuStatusWaitStartTimeout);
            return;
        }

        if constexpr (TransferDirection == Direction::CpuToGpu) {
            std::uint64_t last_bad = config.words;
            std::uint64_t last_old = 0;
            std::uint64_t last_first_bad = 0;
            std::uint64_t last_first_observed = 0;
            std::uint64_t total_attempts = 0;
            std::uint64_t post_issue_attempts = 0;
            std::uint64_t pre_issue_snapshots = 0;
            bool writer_issued = false;
            bool exact = false;

            while (true) {
                if (control_load_relaxed(control + kControlCpuAbort) != 0) {
                    control_store_release(control + kControlGpuStatus,
                                          kGpuStatusAborted);
                    return;
                }
                if (!writer_issued &&
                    control_load_relaxed(control + kControlWriterIssued) ==
                        static_cast<std::uint32_t>(transfer)) {
                    writer_issued = true;
                }

                std::uint64_t bad = 0;
                std::uint64_t old = 0;
                std::uint64_t first_bad = 0;
                std::uint64_t first_observed = 0;

                for (std::uint64_t i = 0; i < config.words; ++i) {
                    const std::uint64_t observed =
                        data_load<ReadMode>(data + i);
                    const std::uint64_t expected =
                        pattern_value(config.seed, transfer, i);
                    if (observed != expected) {
                        if (bad == 0) {
                            first_bad = i;
                            first_observed = observed;
                        }
                        ++bad;
                        if (observed ==
                            pattern_value(config.seed, transfer - 1, i)) {
                            ++old;
                        }
                    }
                }

                ++total_attempts;
                if (writer_issued) ++post_issue_attempts;
                last_bad = bad;
                last_old = old;
                last_first_bad = first_bad;
                last_first_observed = first_observed;
                if (bad == 0) {
                    exact = true;
                    any_converged =
                        any_converged || post_issue_attempts > 1;
                    break;
                }
                if (writer_issued) {
                    if (post_issue_attempts >= config.read_attempts) break;
                } else {
                    ++pre_issue_snapshots;
                    if (pre_issue_snapshots >= config.spin_limit) {
                        control_store_release(
                            control + kControlGpuStatus,
                            kGpuStatusWaitWriterIssuedTimeout);
                        return;
                    }
                }
                gpu_pause(config.backoff_iterations);
            }

            if (exact) {
                if (total_attempts > max_read_attempts) {
                    max_read_attempts = total_attempts;
                }
                if (post_issue_attempts > max_post_issue_attempts) {
                    max_post_issue_attempts = post_issue_attempts;
                }
                any_writer_issued_observed =
                    any_writer_issued_observed || writer_issued;
            }
            publish_result(
                result,
                exact ? (any_converged ? kOutcomePassConverged
                                       : kOutcomePassImmediate)
                      : kOutcomeFail,
                exact ? round + 1 : round,
                round,
                exact ? max_read_attempts : total_attempts,
                last_bad,
                last_old,
                last_first_bad,
                last_first_observed,
                exact ? max_post_issue_attempts : post_issue_attempts,
                exact ? (any_writer_issued_observed ? 1 : 0)
                      : (writer_issued ? 1 : 0));
            control_store_relaxed(control + kControlGpuStatus,
                                  exact ? kGpuStatusRunning
                                        : kGpuStatusDataMismatch);
            // Release is permitted here: the complete candidate verdict is
            // already fixed, so any ordering/cache side effect cannot change it.
            control_store_release(control + kControlVerdict,
                                  static_cast<std::uint32_t>(transfer));

            const int stop = wait_for_control(
                control, kControlCpuStop,
                static_cast<std::uint32_t>(transfer), config.spin_limit,
                true);
            if (stop <= 0) {
                control_store_release(
                    control + kControlGpuStatus,
                    stop < 0 ? kGpuStatusAborted
                             : kGpuStatusWaitStopTimeout);
                return;
            }
            if (!exact) return;
        } else {
            std::uint64_t issued_dependency = 0;
            for (std::uint64_t i = 0; i < config.words; ++i) {
                const std::uint64_t value =
                    pattern_value(config.seed, transfer, i);
                data_store<WriteMode>(data + i, value);
                issued_dependency ^= value;
            }
            apply_post_write_fence<WriteFence>();
            compiler_dependency(issued_dependency);
            // This relaxed marker only says that the producer issued its one
            // store pass. It is intentionally not a visibility/release event.
            control_store_relaxed(control + kControlWriterIssued,
                                  static_cast<std::uint32_t>(transfer));
            control_store_relaxed(control + kControlGpuHeartbeat, round + 2);

            const int stop = wait_for_control(
                control, kControlCpuStop,
                static_cast<std::uint32_t>(transfer), config.spin_limit,
                true);
            if (stop <= 0) {
                control_store_release(
                    control + kControlGpuStatus,
                    stop < 0 ? kGpuStatusAborted
                             : kGpuStatusWaitStopTimeout);
                return;
            }
            if (control_load_relaxed(control + kControlVerdict) ==
                static_cast<std::uint32_t>(transfer)) {
                return;
            }
        }
    }

    control_store_release(control + kControlGpuStatus, kGpuStatusDone);
}

template <GpuReadMode ReadMode>
void launch_reader_variant(std::uint64_t* data,
                           std::uint32_t* control,
                           std::uint64_t* result,
                           KernelConfig config,
                           cudaStream_t stream) {
    policy_transfer_kernel<Direction::CpuToGpu, ReadMode,
                           GpuWriteMode::Default,
                           PostWriteFence::None>
        <<<1, 1, 0, stream>>>(data, control, result, config);
}

void launch_reader(std::uint64_t* data,
                   std::uint32_t* control,
                   std::uint64_t* result,
                   KernelConfig config,
                   cudaStream_t stream) {
    switch (config.read_mode) {
        case GpuReadMode::L1L2:
            launch_reader_variant<GpuReadMode::L1L2>(
                data, control, result, config, stream);
            break;
        case GpuReadMode::L2Only:
            launch_reader_variant<GpuReadMode::L2Only>(
                data, control, result, config, stream);
            break;
        case GpuReadMode::Volatile:
            launch_reader_variant<GpuReadMode::Volatile>(
                data, control, result, config, stream);
            break;
        case GpuReadMode::Default:
        default:
            launch_reader_variant<GpuReadMode::Default>(
                data, control, result, config, stream);
            break;
    }
}

template <GpuWriteMode WriteMode, PostWriteFence WriteFence>
void launch_writer_variant(std::uint64_t* data,
                           std::uint32_t* control,
                           std::uint64_t* result,
                           KernelConfig config,
                           cudaStream_t stream) {
    policy_transfer_kernel<Direction::GpuToCpu, GpuReadMode::Default,
                           WriteMode, WriteFence>
        <<<1, 1, 0, stream>>>(data, control, result, config);
}

template <GpuWriteMode WriteMode>
void launch_writer_fence_variant(std::uint64_t* data,
                                 std::uint32_t* control,
                                 std::uint64_t* result,
                                 KernelConfig config,
                                 cudaStream_t stream) {
    switch (config.post_write_fence) {
        case PostWriteFence::Device:
            launch_writer_variant<WriteMode, PostWriteFence::Device>(
                data, control, result, config, stream);
            break;
        case PostWriteFence::System:
            launch_writer_variant<WriteMode, PostWriteFence::System>(
                data, control, result, config, stream);
            break;
        case PostWriteFence::None:
        default:
            launch_writer_variant<WriteMode, PostWriteFence::None>(
                data, control, result, config, stream);
            break;
    }
}

void launch_writer(std::uint64_t* data,
                   std::uint32_t* control,
                   std::uint64_t* result,
                   KernelConfig config,
                   cudaStream_t stream) {
    switch (config.write_mode) {
        case GpuWriteMode::L2Only:
            launch_writer_fence_variant<GpuWriteMode::L2Only>(
                data, control, result, config, stream);
            break;
        case GpuWriteMode::WriteThrough:
            launch_writer_fence_variant<GpuWriteMode::WriteThrough>(
                data, control, result, config, stream);
            break;
        case GpuWriteMode::Default:
        default:
            launch_writer_fence_variant<GpuWriteMode::Default>(
                data, control, result, config, stream);
            break;
    }
}

}  // namespace

extern "C" void launch_cuda_policy_transfer_kernel(
    std::uint64_t* data,
    std::uint32_t* control,
    std::uint64_t* result,
    KernelConfig config,
    cudaStream_t stream) {
    if (config.direction == Direction::CpuToGpu) {
        launch_reader(data, control, result, config, stream);
    } else {
        launch_writer(data, control, result, config, stream);
    }
}

}  // namespace umsh::correctness::cuda_policy_transfer
