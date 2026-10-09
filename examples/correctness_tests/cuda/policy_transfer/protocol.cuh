#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace umsh::correctness::cuda_policy_transfer {

inline constexpr std::size_t kControlStrideWords = 16;
inline constexpr std::size_t kControlCpuStart = 0 * kControlStrideWords;
inline constexpr std::size_t kControlCpuStop = 1 * kControlStrideWords;
inline constexpr std::size_t kControlCpuAbort = 2 * kControlStrideWords;
inline constexpr std::size_t kControlGpuReady = 3 * kControlStrideWords;
// Written by the data producer after its one candidate write pass. This is a
// relaxed progress marker, not a release operation and not proof of visibility.
inline constexpr std::size_t kControlWriterIssued = 4 * kControlStrideWords;
// GPU publishes the CPU-to-GPU snapshot here. In the reverse direction the
// CPU writes this flag only to tell the waiting kernel that a fixed mismatch
// terminates the attempt. It still has one writer in any process invocation.
inline constexpr std::size_t kControlVerdict = 5 * kControlStrideWords;
inline constexpr std::size_t kControlGpuHeartbeat = 6 * kControlStrideWords;
inline constexpr std::size_t kControlGpuStatus = 7 * kControlStrideWords;
inline constexpr std::size_t kControlWords = 8 * kControlStrideWords;

inline constexpr std::size_t kResultOutcome = 0;
inline constexpr std::size_t kResultCompletedRounds = 1;
inline constexpr std::size_t kResultRound = 2;
inline constexpr std::size_t kResultReadAttempts = 3;
inline constexpr std::size_t kResultBadCount = 4;
inline constexpr std::size_t kResultOldCount = 5;
inline constexpr std::size_t kResultFirstBad = 6;
inline constexpr std::size_t kResultFirstObserved = 7;
inline constexpr std::size_t kResultPostIssueAttempts = 8;
inline constexpr std::size_t kResultWriterIssuedObserved = 9;
inline constexpr std::size_t kResultWords = 10;

inline constexpr std::uint32_t kGpuStatusInit = 0;
inline constexpr std::uint32_t kGpuStatusRunning = 1;
inline constexpr std::uint32_t kGpuStatusDone = 2;
inline constexpr std::uint32_t kGpuStatusAborted = 3;
inline constexpr std::uint32_t kGpuStatusWaitStartTimeout = 4;
inline constexpr std::uint32_t kGpuStatusWaitStopTimeout = 5;
inline constexpr std::uint32_t kGpuStatusDataMismatch = 6;
inline constexpr std::uint32_t kGpuStatusPrimeMismatch = 7;
inline constexpr std::uint32_t kGpuStatusWaitWriterIssuedTimeout = 8;

inline constexpr std::uint64_t kOutcomeFail = 0;
inline constexpr std::uint64_t kOutcomePassImmediate = 1;
inline constexpr std::uint64_t kOutcomePassConverged = 2;

enum class Direction : int {
    CpuToGpu = 0,
    GpuToCpu = 1,
};

// These names describe PTX cache operators, not undocumented GPU PTE policy.
enum class GpuReadMode : int {
    Default = 0,
    L1L2 = 1,       // ld.global.ca
    L2Only = 2,     // ld.global.cg
    Volatile = 3,   // ld.global.cv
};

enum class GpuWriteMode : int {
    Default = 0,
    L2Only = 1,       // st.global.cg
    WriteThrough = 2, // st.global.wt
};

enum class PostWriteFence : int {
    None = 0,
    Device = 1,
    System = 2,
};

struct KernelConfig {
    std::uint64_t words;
    std::uint64_t seed;
    std::uint64_t transfer_base;
    std::uint64_t spin_limit;
    std::uint64_t backoff_iterations;
    std::uint32_t rounds;
    std::uint32_t read_attempts;
    Direction direction;
    GpuReadMode read_mode;
    GpuWriteMode write_mode;
    PostWriteFence post_write_fence;
};

extern "C" void launch_cuda_policy_transfer_kernel(
    std::uint64_t* data,
    std::uint32_t* control,
    std::uint64_t* result,
    KernelConfig config,
    cudaStream_t stream);

}  // namespace umsh::correctness::cuda_policy_transfer
