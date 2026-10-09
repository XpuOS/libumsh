#pragma once

#include <cstdint>
#include <stdexcept>
#include <umsh/policy.hpp>

#ifdef __CUDACC__
#define UMSH_CONTROL_HD __host__ __device__
#else
#define UMSH_CONTROL_HD
#endif

namespace umsh::control {

// One independently owned flag per cache line (including NVIDIA's 128B lines).
// Initialize before launching any participant; never reset a live word.
struct alignas(128) Word {
    std::uint32_t value = 0;
};

namespace detail {
inline void require_options(const policy::ControlOptions& options,
                            const char* implementation) {
    if (options.memory_scope != policy::MemoryScope::System ||
        (options.participation != policy::CooperationScope::Auto &&
         options.participation != policy::CooperationScope::Thread)) {
        throw std::invalid_argument(
            "control: only System scope and Thread participation are implemented");
    }
    if (options.exact && *options.exact != implementation) {
        throw std::invalid_argument("control: unsupported implementation ID");
    }
}

UMSH_CONTROL_HD inline void pause() {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}
} // namespace detail

// Backend read/write carry acquire/release ordering. They operate on control
// words, independently of the payload's canonical ReadOptions/WriteOptions.
template <class Ref>
UMSH_CONTROL_HD inline std::uint32_t read(Ref word) { return word.read(); }

template <class Ref>
UMSH_CONTROL_HD inline void write(Ref word, std::uint32_t value) {
    word.write(value);
}

// The paper's ACQUIRE: one non-spurious atomic attempt to change 0 -> 1.
// Success acquires ownership and prior owner's writes; failure is relaxed.
template <class Ref>
[[nodiscard]] UMSH_CONTROL_HD inline bool acquire(Ref word) {
    return word.try_acquire();
}

// Only the owner may release a mutex word. A release publishes prior writes.
template <class Ref>
UMSH_CONTROL_HD inline void release(Ref word) { word.release(); }

// Higher-level helpers. Zero budget means unbounded; a nonzero budget limits
// attempts, not wall-clock time. A timeout never grants ownership or visibility.
template <class Ref>
[[nodiscard]] UMSH_CONTROL_HD inline bool lock(Ref word,
                                             std::uint64_t attempts = 0) {
    for (std::uint64_t n = 0; attempts == 0 || n < attempts; ++n) {
        if (acquire(word)) return true;
        detail::pause();
    }
    return false;
}

template <class Ref>
UMSH_CONTROL_HD inline void unlock(Ref word) { release(word); }

template <class Ref>
[[nodiscard]] UMSH_CONTROL_HD inline bool wait(Ref flag, std::uint32_t expected,
                                             std::uint64_t polls = 0) {
    for (std::uint64_t n = 0; polls == 0 || n < polls; ++n) {
        if (read(flag) == expected) return true;
        detail::pause();
    }
    return false;
}

template <class Ref>
UMSH_CONTROL_HD inline void set(Ref flag, std::uint32_t value = 1) {
    write(flag, value);
}

} // namespace umsh::control
