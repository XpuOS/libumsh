# Implementation status

This document describes the implementations exposed by the current libumsh
code. For deployment, use the [Intel](intel.md) or [NVIDIA](nvidia.md) guide.
For synchronization contracts and examples, see [control-plane operations](control-plane.md).

The main paper evaluates Raptor, Arrow, Lunar, and Orin; Spark is the extension
covered in Section 5.2 and Appendix B. Meteor is recognized by the backend but
is outside that evaluation.

## Reading the support tables

A working backend does not make every combination of memory attributes and
operations available. The tables below distinguish allocation paths,
individual read/write implementations, complete default transfer plans, and
control protocols.

The data-policy capability API returns three support levels:

| Level | Meaning |
| --- | --- |
| `Supported` | The registry accepts this implementation for the queried configuration. |
| `Experimental` | The implementation is exposed, but requires explicit selection and validation for the intended use. |
| `Unsupported` | The requested binding, policy, or implementation is unavailable; the result reports which requirement failed. |

`Supported` describes one endpoint operation, not proof that an arbitrary
sender/receiver pair forms a correct protocol. The runtime queries take the
binding, backing kind, `same_backing`, transfer direction, and boundary into
account. Implementation selection additionally checks mechanism, granularity,
cooperation scope, and any exact implementation ID.

Both data backends currently downgrade available operations to `Experimental`
for `IO` and `InterKernel` queries. Their registered validation boundary is
`IntraKernel`. An available experimental result is not automatically usable:
`resolve_read_policy` and `resolve_write_policy` require an explicit
implementation choice before accepting it.

## Memory binding: bind and unbind

[`BindOptions`](../include/umsh/types.hpp) separates page size, CPU cache
policy, GPU cache policy, and coherency. The ordinary `Core::bind` paths are:

| Configuration | Intel: Raptor / Arrow / Lunar / Meteor | CUDA: Orin / Spark |
| --- | --- | --- |
| Shared allocation | Host allocation imported through OpenCL userptr USM | Host allocation registered with CUDA |
| WB host pages | `Default`, `HugePage`, and `THP` allocation paths | `Default`, `HugePage`, and `THP` allocation paths |
| CPU `WriteBack` | Implemented | Implemented |
| CPU `Uncached` | Requires the `uc_mem` helper; CPU mapping is UC-minus | Not supplied by the stock ARM64 path; see the separate attribute helper below |
| CPU `WriteCombined` | Rejected | Rejected by the ordinary registration path; available in the Spark extension below |
| GPU `RuntimeDefault` | Implemented | Implemented |
| GPU `Cached` / `Uncached` requested explicitly | Rejected by this binding path | Orin: unavailable; Spark: requires the patched-UVM extension |
| `RuntimeDefault` coherency | Resolves to `OneWayCC` | Orin: `OneWayCC`; Spark: `TwoWayCC` |
| Explicit coherency with the stock GPU mapping | `OneWayCC` only | Must match the platform's runtime default |
| `NoCC` | No same-backing implementation | No implementation in the exposed `Core::bind` paths |

For WB allocations, `Default` uses ordinary pages, `HugePage` requests
HugeTLB backing, and `THP` requests transparent huge pages and touches the
allocation. HugeTLB needs an available page pool; THP promotion depends on
the kernel. The CUDA path can continue after a failed THP `madvise`, so a
successful bind is not evidence that the mapping uses huge pages. See
[page-system prerequisites](benchmarks.md#page-system-prerequisites).

Intel UC allocations use the helper's 2 MiB chunks regardless of the selected
page-size enum. They are not three independently implemented UC page modes.
GPU cache bypass instructions do not establish a `NoCC` binding.

### Optional CUDA binding paths

The [Spark UVM extension](../external/module_nvidia_uvm/README.md) exposes
explicit GPU PTE attributes on integrated GB10 with a matching patched driver.
Its `Core::bind` path accepts the following combination:

- Page size: `Default` only.
- CPU cache: `WriteBack` or `WriteCombined`.
- GPU cache: explicit `Cached` or `Uncached`.
- Coherency: explicit `OneWayCC` or `TwoWayCC`.

The process must be able to access the override interface and allocation lock.
The resulting backing is `CudaExternalHost`. Canonical read/write queries for
this explicit-PTE path are `Experimental`, including at the intra-kernel
boundary. `WriteCombined` is distinct from true CPU `Uncached` memory.

The separate [ARM attribute helper](../external/module_arm64_attr_mmap/README.md)
and [mapping wrapper](../include/umsh/utils/arm64_attr_mmap.hpp) expose explicit
ARM CPU memory attributes. CUDA registration uses the helper's 4 KiB
`MIXEDMAP` path; the 2 MiB `PFNMAP` path is for CPU-only characterization.
Loading this module does not wire it into `Core::bind(Uncached)`: that branch
still uses `UCMemoryManager` and `/dev/uc_mem`. Callers using the separate
helper must manage its allocation, CUDA registration, and release, and query
policies with the actual `ArmAttrMmap` backing.

### Binding verification and release

`binding_info(memory)` records requested/effective options, backing kind,
`same_backing`, and verification level. The ordinary Intel and CUDA bindings,
and the Spark explicit-PTE binding, report `BackendContract` verification.
This is not a per-allocation physical-page inspection. Supplying
`same_backing=true` in a query does not itself verify that property.

`Core::unbind` releases allocations created by that Core, unregistering or
freeing the GPU mapping and then releasing the host backing. Spark's external
bindings retain their owning allocation manager for cleanup. `unbind` has no
independent cache/page configuration matrix: it follows the allocation path.
Finish all CPU and GPU users before calling it. Separately created control
words and ARM helper mappings use their own owners and cleanup APIs.

## Data operations: read and write

The following tables describe individual implementations in the canonical
policy registry. Binding restrictions above still apply, and available
implementations become experimental outside the intra-kernel boundary as
described earlier. CPU-to-GPU uses a CPU writer and GPU reader; GPU-to-CPU
uses a GPU writer and CPU reader.

### CPU endpoints

| Policy | Intel x86 | ARM64 CUDA |
| --- | --- | --- |
| Read `Alone` | Ordinary load | Ordinary load |
| Read `AfterInvalidate` | Fine `clflushopt`; coarse WBINVD requires `wbinvd_mod` | Fine `dc civac`; the protocol must pre-clean before the device writer |
| Read `Bypass` | No registered DMA implementation | No registered DMA implementation |
| Write `Alone` | Ordinary store | Ordinary store |
| Write `ThenFlush` | Fine `clflushopt`; coarse WBINVD requires `wbinvd_mod` | Fine `dc cvac` |
| Write `Bypass` | No registered DMA implementation | No registered DMA implementation |

An ordinary load/store on an uncached mapping is still `Alone`. It does not
become canonical `Bypass` merely because the mapping avoids a cache.

The [file loader](../examples/custom/file_loader/main.cpp) implements buffered,
mmap, and direct I/O into a caller-owned binding. Its direct-I/O path and the
SSD benchmark do not register the generic `CpuDmaWriteBypass` descriptor;
the default I/O transfer plans therefore remain unavailable through strict
selection.

### GPU endpoints

| Policy | Intel Raptor | Intel Arrow / Lunar / Meteor | CUDA Orin / Spark |
| --- | --- | --- | --- |
| Read `Alone` | Implemented | Implemented | Implemented |
| Read `AfterInvalidate` | No registered implementation | Experimental LSC invalidate, thread or block participation | No registered canonical implementation |
| Read `Bypass` | No registered LSC implementation | Registered LSC load with `l1uc_l3uc` | No canonical full-cache-hierarchy bypass |
| Write `Alone` | Implemented | Implemented | Implemented |
| Write `ThenFlush` | No registered implementation | Experimental LSC eviction to memory, thread or block participation | No registered canonical implementation |
| Write `Bypass` | No registered LSC implementation | Registered LSC store with `l1uc_l3uc` | No canonical full-cache-hierarchy bypass |

The Arc-family entries reflect the backend's compile-time branches. They do
not establish a validated default protocol for Meteor or a control protocol
for every runtime. Raptor's ordinary reads/writes likewise do not provide a
default intra-kernel transfer protocol.

Intel GPU driver-command invalidate/flush descriptors are currently
unregistered; the LSC instruction implementations do not fill those entries.
CUDA cache operators such as `.cg`, `.cv`, and `.wt`, and device/system fences,
are available as raw characterization primitives. Their names do not make
them canonical `Bypass`, `AfterInvalidate`, or `ThenFlush` implementations.

## Default transfer plans

[`default_config.hpp`](../include/umsh/default_config.hpp) distinguishes a
specified plan from an available implementation. `platform_plan_t` exposes
the plan and its status; `platform_default_plan_t` and `default_plan_t` reject
missing profiles, bindings, or registered endpoints. Passing those compile-time
checks still requires validation of the effective runtime binding and protocol.

| Platform and transfer | Current status of strict default selection |
| --- | --- |
| Intel Raptor / Arrow / Lunar, CPU-to-GPU I/O | Missing DMA writer and driver-command invalidate reader |
| Intel Raptor / Arrow / Lunar, CPU-to-GPU inter-kernel | Missing driver-command invalidate reader |
| Intel Raptor / Arrow / Lunar, GPU-to-CPU inter-kernel | Missing driver-command flush writer |
| Raptor, either direction intra-kernel | No applicable default profile |
| Arrow / Lunar, CPU-to-GPU intra-kernel | Registered endpoints and binding; requires runtime validation |
| Arrow, GPU-to-CPU intra-kernel | Missing same-backing `NoCC` binding |
| Lunar, GPU-to-CPU intra-kernel | Registered endpoints and binding; requires runtime validation |
| Orin, CPU-to-GPU inter-/intra-kernel | Missing the canonical L1-bypass `Read-Alone` descriptor |
| Orin, CPU-to-GPU I/O | Missing DMA writer and the canonical L1-bypass reader |
| Orin, GPU-to-CPU inter-/intra-kernel | Registered endpoints and binding; requires runtime validation |
| Meteor / Spark | No default transfer-plan specialization |
| GPU-to-CPU I/O on all listed platforms | No specified default profile |

Arrow's inter-kernel CPU-to-GPU plan is `W_F^WB -> R_I^WB`: CPU
Write-then-Flush followed by GPU Read-after-Invalidate. The missing
driver-command reader still prevents strict selection. Raptor and Lunar
retain CPU Write-Alone for that plan.

Orin's missing reader is the particular L1-bypass variant named by its
default plan. Ordinary CUDA `Read-Alone` is implemented, but does not satisfy
that descriptor automatically. Spark's implemented CUDA backend and control
operations do not cause it to inherit Orin's data-plane defaults.

## Control operations

[`control.hpp`](../include/umsh/control.hpp) provides ownership primitives
`acquire/release`. `lock/unlock` build on them; `wait/set` build on the
control backend's ordered reads/writes. Control words use separate allocations
from the data payload.

| Platform | `wait/set` | `acquire/release` | `lock/unlock` |
| --- | --- | --- | --- |
| Raptor | Unavailable | Not implemented | Not implemented |
| Arrow / Lunar | Experimental; explicit selection required | Not implemented | Not implemented |
| Meteor | Unavailable | Not implemented | Not implemented |
| Orin / Spark | Implemented, subject to runtime capabilities | Implemented, subject to runtime capabilities | Implemented, subject to runtime capabilities |

Arrow/Lunar use `intel.intra.default.signal.v1` with shared USM and the
intra-kernel endpoint choices. Construction checks the live device identity
and shared-USM access and requires `ControlOptions::exact`. This signaling
protocol does not instantiate Arrow's unavailable `NoCC` payload binding.

Orin/Spark use `cuda.system.atomic.mapped.v1` with dedicated stock mapped
memory. Construction requires mapped host memory, unified addressing, and
host-native system-scope atomics. GPU references use system-scope atomics;
CPU references use lock-free atomics. A patched Spark driver must have its
attribute overrides disabled while allocating control words.

Both control backends currently accept `MemoryScope::System` and
`CooperationScope::Thread` (`Auto` resolves to Thread). Device scope and
Block/Grid participation are rejected. Block/grid contention benchmarks do
not imply those scopes are implemented by the public control-word API.
See [control-plane operations](control-plane.md) for ownership, ordering,
payload cache maintenance, and lifetime requirements.

## Inspecting and validating a configuration

After binding memory, construct capability queries from its reported
attributes rather than just copying the requested options. For example,
with an initialized `core` and a live `memory` binding:

```cpp
const auto& info = core->binding_info(memory);
umsh::policy::CapabilityQuery query{
    .binding = info.effective,
    .backing = info.backing,
    .same_backing = info.same_backing,
    .direction = umsh::policy::Direction::CpuToGpu,
    .boundary = umsh::policy::Boundary::IntraKernel,
};
const auto reader = core->query_read_policy(
    query, {.policy = umsh::policy::ReadPolicy::Alone});
const auto writer = core->query_write_policy(
    query, {.policy = umsh::policy::WritePolicy::Alone});
// Inspect support, unsupported_cause, implementation_id, and detail.
// Registering both endpoints does not prove this pair's transfer correctness.
```

The [policy probe](../examples/custom/policy_probe/main.cpp) prints the
registry's read/write results for both directions and all three boundaries
using its actual binding:

```bash
build-release/examples/custom/policy_probe/umsh_policy_probe
```

It does not enumerate every possible binding or prove a complete transfer
protocol. For a new configuration, check the binding evidence, then run the
[policy-transfer tests](../examples/correctness_tests/README.md) and the
applicable [control tests](control-plane.md#run-the-control-operation-tests).
Report unsupported configurations and inconclusive timeouts separately from
successful correctness results.

The main implementation references are the
[Intel backend](../include/umsh/core/backends/intel/cpu.hpp),
[CUDA backend](../include/umsh/core/backends/cuda/cpu.cuh),
[policy registry helpers](../include/umsh/policy.hpp), and
[default-selection checks](../tests/default_config.cpp). Update this document
when a binding path, capability registration, default plan, or control backend
changes.
