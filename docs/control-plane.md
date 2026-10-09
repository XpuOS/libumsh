# Control-plane operations

`<umsh/control.hpp>` provides two layers. `acquire` and `release` are the
ownership primitives; `lock/unlock` and `wait/set` are higher-level helpers.
Control words use a dedicated allocation, independent of the payload binding.

| Operation | Contract |
| --- | --- |
| `acquire(word)` | One strong CAS from 0 to 1. Returns `true` only after acquiring ownership; successful CAS has acquire ordering, failure is relaxed. |
| `release(word)` | The owner publishes preceding writes and stores 0 with release ordering. |
| `lock(word, attempts = 0)` | Retries `acquire`; returns whether ownership was obtained. |
| `unlock(word)` | Calls `release`. |
| `wait(flag, expected, polls = 0)` | Repeatedly calls the backend's control `read`; success orders subsequent accesses after the matching publication. |
| `set(flag, value = 1)` | Calls the backend's control `write`, publishing the flag after preceding work. |

Zero budget means unbounded waiting. A nonzero budget limits attempts, not
elapsed time. Check the return value: timing out does not grant ownership or
permission to consume a payload. Mutex words start at zero, are nonrecursive,
and must only be released by their owner. There is no fairness guarantee.

The current implementations accept `MemoryScope::System` and
`CooperationScope::Thread` (`Auto` resolves to Thread). Block/Grid participation
and Device scope are rejected at construction. Synchronizing other GPU threads
with a participating leader remains the caller's responsibility. All
participants must be able to make forward progress; these helpers do not make
an oversubscribed grid barrier safe.

Use a request/acknowledgement or equivalent lifetime protocol so that a
producer cannot overwrite a payload before its consumer finishes. Epoch flags
must not skip the expected value or wrap while an old epoch is outstanding.
Release/acquire ordering is part of control synchronization, not a replacement
for the payload's cache policy or required cache maintenance.

## CUDA: Orin and Spark

Include `<umsh/control/cuda.cuh>` and construct `umsh::control::cuda::MappedWords`.
It owns zero-initialized, 128-byte-separated flags in stock
`cudaHostAllocMapped` memory. `query()` reports the device capability; allocation
requires mapped host memory, system-scope atomics, and
`hostNativeAtomicSupported`. Unsupported devices fail before launching kernels.

GPU references use `cuda::atomic_ref<uint32_t, cuda::thread_scope_system>`;
CPU references use lock-free compiler atomics. This supplies explicit
acquire/release ordering as well as system-wide atomicity. A legacy
`atomicCAS_system` by itself would only supply relaxed ordering.

```cpp
#include <umsh/control/cuda.cuh>
namespace ctl = umsh::control;

__global__ void consume(ctl::cuda::WordRef ready, ctl::cuda::WordRef done,
                        unsigned* payload) {
    if (!ctl::wait(ready, 1, 10000000)) return;
    payload[0] += 1;
    ctl::set(done, 1);
}

// payload_host/payload_device refer to the same CUDA-compatible mapped payload.
ctl::cuda::MappedWords flags(2);
consume<<<1, 1>>>(flags.device_ref(0), flags.device_ref(1), payload_device);
payload_host[0] = 41;
ctl::set(flags.host_ref(0), 1);
if (ctl::wait(flags.host_ref(1), 1, 10000000)) {
    // payload_host[0] is now 42.
}
cudaDeviceSynchronize(); // complete all users before flags is destroyed
```

For a mutex, allocate another word and call `lock(ref)` / `unlock(ref)` on
each side around its critical section. `acquire(ref)` is useful when the
application wants to manage retries itself. Pass `device_ref()` to kernels and
use `host_ref()` on the CPU; their virtual addresses need not be equal.

The implementation ID is `cuda.system.atomic.mapped.v1`. Attribute-overridden
NoCC/UC payload allocations must not hold its control words. On the patched
Spark UVM driver, allocation checks that the attribute overrides are disabled
and holds the existing UMSH allocation lock while mapping the words. It does
not reset driver settings. Finish all host and GPU users before destruction.

## Intel: Arrow and Lunar

Raptor has no default intra-kernel read/write profile and is unsupported for
these `wait/set` helpers. Intel cross-device `acquire/release/lock/unlock` are
also not implemented by this backend.

The host header is `<umsh/control/intel.hpp>`. The GPU header is
`include/umsh/control/intel.cl`; include the generated `gpu.cl` before it.
GPU helpers are `umsh_wait(flag, expected, polls)` and `umsh_set(flag, value)`.
The host uses the generic `umsh::control::wait/set` functions.

Endpoint read/write choices come from the existing intra-kernel default plans:

| Platform | CPU -> GPU | GPU -> CPU |
| --- | --- | --- |
| Arrow | CPU Write-Alone, GPU LSC Read-Bypass | GPU LSC Write-Bypass, CPU Read-after-Inval |
| Lunar | CPU Write-Alone, GPU LSC Read-Bypass | GPU LSC Write-Bypass, CPU Read-Alone |

GPU ordering/cache maintenance surrounds the flag operations to order payload
dependencies. The host's Arrow read invalidates the flag line before loading
it; Lunar uses an ordinary acquire load. For payload ranges requiring CPU
maintenance, `publish_range` / `observe_range` provide explicit cache-line
maintenance. Only call these while the protocol gives that endpoint ownership
of the entire range, including any shared boundary cache lines.

`SharedWords` allocates stock shared USM control memory and verifies that the
live Intel device matches the compiled Arrow/Lunar implementation. This selects
the default **endpoint operations**; it does not instantiate the data plane's
entire binding profile or claim Arrow's unavailable same-backing NoCC binding.
The protocol remains `Experimental`: in particular, the tested Arrow runtime
does not advertise concurrent USM access. Select it explicitly:

```cpp
umsh::policy::ControlOptions options;
options.exact = umsh::control::intel::implementation_id;
umsh::control::intel::SharedWords flags(context, device, 2, options);
// context/device are cl_context/cl_device_id.
// Bind flags.device_ptr(i) with clSetKernelArgMemPointerINTEL.
umsh::control::set(flags.host_ref(0), 1);
bool complete = umsh::control::wait(flags.host_ref(1), 1, 10000000);
```

Its ID is `intel.intra.default.signal.v1`. `query(device)` reports availability;
omitting the explicit experimental selection fails instead of silently
substituting a protocol. Wait for the queue and host users before destroying the
allocation.

Arrow's separate **inter-kernel CPU -> GPU** default is now
`W_F^WB -> R_I^WB`: CPU fine-grained flush followed by GPU Read-after-Inval.
Raptor/Lunar inter-kernel defaults are unchanged. The GPU driver-command
invalidate descriptor remains unregistered, so its strict data-plan selector
continues to report the missing implementation. It is not used by `wait/set`.

## Run the control-operation tests

Build with the platform's normal userspace configuration. These executable
tests exercise the public interfaces; the older `policy_transfer` tests remain
separate because their deliberately weak handshake measures data policies.

On Orin or Spark:

```bash
cmake --build build-release --target correctness_cuda_control --parallel
timeout 120s build-release/examples/correctness_tests/cuda/control/\
correctness_cuda_control 10000
```

On Arrow or Lunar:

```bash
cmake --build build-release --target correctness_intel_control --parallel
timeout 120s build-release/examples/correctness_tests/intel/control/\
correctness_intel_control 10000
```

The integer argument is the iteration count (default 10000). Every test must
exit 0 and print all its `PASS` lines. Exit 77 from the Intel test means an
unsupported build/device, not a pass. A runner timeout or `FAIL` is a failure.
The GPU tests are invoked explicitly, not by the host-only `ctest` suite.

CUDA checks bounded failure while the CPU holds a mutex, double acquisition,
both low-level ownership primitives and high-level locks under contention from
two CPU threads and four independent GPU blocks, exact shared counter/checksum
updates, and bidirectional publication. Intel checks bounded waits and
bidirectional publication using the default endpoint operations. Each
publication verifies 257 changing 32-bit words in each direction over multiple
cache lines, before kernel completion can provide synchronization.

For installed Intel binaries, supply the kernel path as the second argument:

```bash
correctness_intel_control 10000 \
  /path/to/prefix/share/umsh/correctness_intel_control/kernel.cl
```
