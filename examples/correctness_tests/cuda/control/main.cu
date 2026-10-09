#include <umsh/control/cuda.cuh>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

namespace ctl = umsh::control;
using Ref = ctl::cuda::WordRef;
constexpr unsigned words = 257;
constexpr std::uint64_t spin_budget = 10000000;

void check(cudaError_t error) { ctl::cuda::detail::check(error); }
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class T> struct Mapped {
    T* host = nullptr;
    T* device = nullptr;
    Mapped() {
        check(cudaHostAlloc(reinterpret_cast<void**>(&host), sizeof(T), cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0));
        ::new (host) T{};
    }
    ~Mapped() { cudaFreeHost(host); }
};

struct Payload {
    alignas(128) std::uint32_t request[words];
    alignas(128) std::uint32_t response[words];
    alignas(128) std::uint32_t errors = 0;
};

__host__ __device__ std::uint32_t pattern(unsigned epoch, unsigned index) {
    return (epoch * 2654435761U) ^ (index * 2246822519U) ^ 0x9e3779b9U;
}

__global__ void exchange(Ref request, Ref reply, Payload* payload, unsigned rounds) {
    for (unsigned epoch = 1; epoch <= rounds; ++epoch) {
        if (!ctl::wait(request, epoch, spin_budget)) { payload->errors = 1; return; }
        for (unsigned i = 0; i < words; ++i) {
            if (payload->request[i] != pattern(epoch, i)) payload->errors = 2;
            payload->response[i] = ~pattern(epoch, i);
        }
        ctl::set(reply, epoch);
    }
}

// Both primitives must fail while a CPU thread owns the mutex; neither may
// accidentally clear it. Signal-only words never act as mutex words here.
__global__ void held_mutex(Ref mutex, Ref result) {
    bool bad = ctl::acquire(mutex);
    if (bad) ctl::release(mutex);
    bool locked = ctl::lock(mutex, 128);
    if (locked) ctl::unlock(mutex);
    ctl::set(result, (!bad && !locked) ? 1 : 2);
}

struct Counters {
    alignas(128) unsigned long long value = 0;
    unsigned long long inverse = ~0ULL;
    alignas(128) std::uint32_t inside = 0;
    alignas(128) std::uint32_t errors = 0;
};

__host__ __device__ void increment(Counters* counter) {
#ifdef __CUDA_ARCH__
    ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> inside(counter->inside);
    ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> errors(counter->errors);
    const auto previous = inside.fetch_add(1, ::cuda::memory_order_relaxed);
    if (previous != 0 || counter->inverse != ~counter->value)
        errors.fetch_add(1, ::cuda::memory_order_relaxed);
#else
    const auto previous = __atomic_fetch_add(&counter->inside, 1, __ATOMIC_RELAXED);
    if (previous != 0 || counter->inverse != ~counter->value)
        __atomic_fetch_add(&counter->errors, 1, __ATOMIC_RELAXED);
#endif
    ++counter->value;
    counter->inverse = ~counter->value;
#ifdef __CUDA_ARCH__
    inside.fetch_sub(1, ::cuda::memory_order_relaxed);
#else
    __atomic_fetch_sub(&counter->inside, 1, __ATOMIC_RELAXED);
#endif
}

template <bool HighLevel>
__host__ __device__ bool enter(Ref mutex) {
    if constexpr (HighLevel) {
        return ctl::lock(mutex, spin_budget);
    } else {
        for (std::uint64_t n = 0; n < spin_budget; ++n) {
            if (ctl::acquire(mutex)) return true;
            ctl::detail::pause();
        }
        return false;
    }
}

template <bool HighLevel>
__host__ __device__ void leave(Ref mutex) {
    if constexpr (HighLevel) ctl::unlock(mutex);
    else ctl::release(mutex);
}

template <bool HighLevel>
__global__ void contend(Ref mutex, Ref start, Counters* counter, unsigned rounds) {
    if (!ctl::wait(start, 1, spin_budget)) {
        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system>(counter->errors).fetch_add(1);
        return;
    }
    for (unsigned i = 0; i < rounds; ++i) {
        if (!enter<HighLevel>(mutex)) {
            ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system>(counter->errors).fetch_add(1);
            return;
        }
        increment(counter);
        leave<HighLevel>(mutex);
    }
}

template <bool HighLevel>
void test_contention(unsigned rounds) {
    ctl::cuda::MappedWords flags(2);
    Mapped<Counters> counters;
    // Independent blocks avoid warp lockstep assumptions and exercise GPU/GPU
    // as well as CPU/GPU contention. Two CPU threads contend simultaneously.
    contend<HighLevel><<<4, 1>>>(flags.device_ref(0), flags.device_ref(1), counters.device, rounds);
    check(cudaGetLastError());
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 2; ++t) {
        threads.emplace_back([&] {
            if (!ctl::wait(flags.host_ref(1), 1, spin_budget)) {
                __atomic_fetch_add(&counters.host->errors, 1, __ATOMIC_RELAXED);
                return;
            }
            for (unsigned i = 0; i < rounds; ++i) {
                if (!enter<HighLevel>(flags.host_ref(0))) {
                    __atomic_fetch_add(&counters.host->errors, 1, __ATOMIC_RELAXED);
                    return;
                }
                increment(counters.host);
                leave<HighLevel>(flags.host_ref(0));
            }
        });
    }
    ctl::set(flags.host_ref(1));
    for (auto& thread : threads) thread.join();
    check(cudaDeviceSynchronize());
    require(counters.host->errors == 0, "mutual exclusion/visibility/timeout failure");
    require(counters.host->value == 6ULL * rounds, "lost critical-section updates");
    require(counters.host->inverse == ~counters.host->value, "stale critical-section payload");
    require(ctl::acquire(flags.host_ref(0)), "mutex was not released");
    ctl::release(flags.host_ref(0));
    std::cout << "PASS " << (HighLevel ? "lock_unlock" : "acquire_release")
              << " cpu_threads=2 gpu_blocks=4 iterations=" << rounds
              << " updates=" << counters.host->value << '\n';
}

int main(int argc, char** argv) {
    try {
        const unsigned rounds = argc == 2 ? std::stoul(argv[1]) : 10000;
        require(rounds > 0 && rounds <= 1000000, "rounds must be 1..1000000");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        std::cout << "device=" << prop.name << " sm=" << prop.major << prop.minor
                  << " hostNativeAtomicSupported=" << prop.hostNativeAtomicSupported << '\n';
        ctl::cuda::MappedWords flags(3);
        require(!ctl::wait(flags.host_ref(0), 7, 128), "wait timeout returned success");
        require(ctl::acquire(flags.host_ref(2)), "initial acquire failed");
        require(!ctl::acquire(flags.host_ref(2)), "acquire is not exclusive");
        held_mutex<<<1, 1>>>(flags.device_ref(2), flags.device_ref(0));
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        require(ctl::read(flags.host_ref(0)) == 1, "GPU acquired CPU-held mutex");
        require(!ctl::lock(flags.host_ref(2), 128), "bounded lock incorrectly succeeded");
        ctl::release(flags.host_ref(2));
        ctl::set(flags.host_ref(0), 0);
        std::cout << "PASS held_mutex_and_timeouts\n";

        Mapped<Payload> payload;
        exchange<<<1, 1>>>(flags.device_ref(0), flags.device_ref(1), payload.device, rounds);
        check(cudaGetLastError());
        bool ok = true;
        for (unsigned epoch = 1; epoch <= rounds; ++epoch) {
            for (unsigned i = 0; i < words; ++i) payload.host->request[i] = pattern(epoch, i);
            ctl::set(flags.host_ref(0), epoch);
            if (!ctl::wait(flags.host_ref(1), epoch, spin_budget)) { ok = false; break; }
            for (unsigned i = 0; i < words; ++i)
                if (payload.host->response[i] != ~pattern(epoch, i)) ok = false;
        }
        check(cudaDeviceSynchronize());
        require(ok && payload.host->errors == 0, "bidirectional payload publication failed");
        std::cout << "PASS wait_set rounds=" << rounds << " words_per_direction=" << words << '\n';
        test_contention<false>(rounds);
        test_contention<true>(rounds);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
