# CUDA policy-transfer correctness test

`correctness_cuda_policy_transfer` is the NVIDIA CUDA backend of the UMSH
write-policy to read-policy correctness test. It uses the same experiment and
verdict model as the Intel backend, but exposes CUDA/PTX operations instead of
pretending that Intel LSC policies exist on NVIDIA hardware.

The test has no post-kernel baseline. A single-thread persistent CUDA kernel
primes or parks the candidate path, participates in every transfer, and either
checks the data itself (CPU to GPU) or stays active while the CPU checks it (GPU
to CPU). An exact snapshot or an eligible mismatch is fixed before `Stop`, the
round's final acknowledgement, lets the kernel leave the round. Kernel
completion is therefore not part of the data verdict. The machine-readable
`verdict_scope=persistent_kernel_before_ack` field uses `ack` to mean this
`Stop` operation.

## Protocol

The data and control planes are deliberately separate:

- The stock data plane uses a UMSH `CudaCore` allocation/registration path, or
  an ARM64 attribute mapping followed by UMSH CUDA registration. The patched
  route calls UMSH `Core::bind(size, BindOptions)`, which owns a
  `cudaHostAllocMapped` ExternalHost backing and configures GPU PTE
  cacheability plus the system aperture. Only this region receives the
  requested policies.
- The control plane is a separate default `cudaHostAllocMapped` allocation.
  Every flag is naturally aligned and cache-line-separated. CPU accesses use
  `__atomic_load_n`/`__atomic_store_n`; GPU accesses use
  `cuda::atomic_ref<..., cuda::thread_scope_system>` load/store. There are no
  cross-device read-modify-write operations. `hostNativeAtomicSupported` is
  logged as an advisory, not used to reject naturally aligned mapped-memory
  load/store.
- `Ready`, `Start`, and `WriterIssued` are relaxed progress markers.
  `WriterIssued` says only that the producer completed its one source-level
  candidate store pass. It is not a release, an acquire partner, or proof that
  the payload is visible. Result publication and `Stop` may use release/acquire
  only after the consumer has fixed its verdict.
- Control-plane atomics make the handshake well-defined. They deliberately do
  not create a cross-device happens-before edge for candidate data. Candidate
  CPU accesses and PTX `.ca/.cg/.cv/.wt` accesses remain a hardware-observation
  experiment; PTX cache operators are not treated as synchronization semantics.
- Canonical GPU write cases never execute an implicit CUDA fence. Raw cases may
  select `DeviceFence` or `SystemFence` explicitly after the complete candidate
  store pass. Those results are marked `RAW_EXPERIMENTAL`; a fence is not
  relabeled as cache flush.

For CPU to GPU, one round is:

1. The GPU reads and verifies the complete previous epoch through the selected
   GPU read mode. Only an exact prime can relaxed-store `Ready`. There is no
   system fence or cache-control operation from this prime to candidate reads.
2. The CPU relaxed-stores `Start`, performs exactly one requested payload write
   pass (and the requested write flush, if any), then relaxed-stores
   `WriterIssued`.
3. While the kernel is active, the GPU repeatedly takes complete snapshots.
   Any exact snapshot succeeds immediately, including one completed before the
   weak marker becomes observable. A mismatch becomes eligible only after the
   GPU has observed `WriterIssued` and completed the full post-issue snapshot
   budget.
4. The GPU fixes and stores the result, then release-stores `Verdict`. The CPU
   acquire-loads it, reads the result, and release-stores `Stop`.

For GPU to CPU, one round is:

1. The GPU relaxed-stores `Ready` and parks. The CPU applies the selected read
   policy, reads and verifies the complete previous epoch, then relaxed-stores
   `Start`. For ARM `InvalFine`, initialization has already cleaned the WB
   range, and this prime leaves every CPU line clean before the GPU may write.
2. The GPU performs exactly one requested payload store pass, optionally
   executes the explicitly selected raw device/system fence, and relaxed-stores
   `WriterIssued`.
3. While the kernel is active, the CPU repeatedly takes complete snapshots with
   the selected read policy. Exact success and mismatch eligibility use the
   same rules as above.
4. Exact success release-stores `Stop`. A fixed mismatch first release-stores
   `Verdict` and then `Stop`; the GPU acquire-loads `Stop` before inspecting
   `Verdict`, so it cannot accidentally enter another round.

The consumer may retry full snapshots after the single producer pass. Outer
attempts increase post-issue snapshot count, retry pause, host deadline, and
bounded GPU polling. Pre-issue snapshots never consume the failure budget. One
exact full snapshot proves an observed transfer. A reportable `FAIL_STABLE`
requires matching completed-round count, mismatch round, classification, bad
and old counts, and first-bad index in multiple completed handshakes. A timeout,
failed backing import, or CUDA error is never counted as a data mismatch.
Every configured adaptive attempt is run before a stable failure is reported;
an exact observation at a later, wider budget wins over earlier mismatches.
Because every run has a finite budget, `FAIL_STABLE` is a budget-qualified
observation rather than proof that an arbitrarily long wait can never succeed.
Confirm important failure candidates in fresh processes with wider snapshot
and outer-attempt budgets, plus multiple seeds and payload sizes.
`post_issue_attempts` counts complete snapshots that began after
`WriterIssued` had been observed, including the final exact snapshot. Snapshot
attempts that began before the marker appear only in `read_attempts`. A
successful multi-round result reports the maximum attempt counts and the OR of
writer-issued observations across all rounds, matching the Intel result
aggregation.
A successful first outer attempt is `PASS_IMMEDIATE` only when every round
matches with at most one post-issue full snapshot. Any later-attempt success,
or any successful attempt that needs more than one post-issue full snapshot,
is `PASS_CONVERGED`. A previous-epoch prime mismatch is
`INCONCLUSIVE_PRIME` with exit 2; it is never a candidate-policy failure.
For a stable failure, `mismatch_round` is zero-based and `completed_rounds`
counts only successful rounds before the failed round.

For an explicit patched bind, each outer attempt receives a disjoint
4 KiB-aligned payload slot within the one verified ExternalHost mapping. This
prevents stale lines from a failed attempt from poisoning the next attempt's
previous-epoch prime. The whole 2 MiB-rounded mapping, slot stride, and slot
count are reported separately from the logical payload size.

## Canonical and raw interfaces

The default `--matrix_kind=canonical` namespace accepts only the paper's
Write-Alone, Write-then-Flush, Write-Bypass, Read-Alone,
Read-after-Inval, and Read-Bypass decomposition:

| Processor/stage | Canonical type | Registered implementation |
| --- | --- | --- |
| CPU write | `Alone` | `Native` / `cuda.cpu.write.alone` |
| CPU write | `ThenFlush` | `Fine` / `cuda.cpu.dc.cvac.flush.fine` |
| CPU write | `Bypass` | unsupported; no registered DMA implementation |
| CPU read | `Alone` | `Native` / `cuda.cpu.read.alone` |
| CPU read | `AfterInvalidate` | `Fine` / `cuda.cpu.dc.civac.invalidate.fine` |
| CPU read | `Bypass` | unsupported; no registered DMA implementation |
| GPU read | `Alone` | `Native` / `cuda.gpu.read.alone` |
| GPU write | `Alone` | `Native` / `cuda.gpu.write.alone` |

CUDA GPU `Bypass`, `AfterInvalidate`, and `ThenFlush` are explicitly
unsupported. The host rejects them before allocation or kernel launch and
does not fall back to `.cg`, `.cv`, `.wt`, or a fence. CPU Bypass is also
unsupported: Table 1 reserves it for a real DMA path, and UC cache attributes
do not implement that operation. An ordinary CPU store/load on an
`ArmAttrMmap` UC backing remains Write-/Read-Alone and resolves to the same
generic `cuda.cpu.*.alone` ID as WB; the binding and backing fields distinguish
the tuple. `Auto` may choose only among implementations of the requested
canonical policy.

Use `--matrix_kind=raw` for CUDA instruction characterization. Raw mode does
not consume `--write_type`, `--read_type`, or their implementation flags:

| Direction | Raw flag | Values |
| --- | --- | --- |
| CPU to GPU | `--raw_cpu_write` | `NativeStore`, `FineFlush` |
| CPU to GPU | `--raw_cuda_read` | `LdGlobal`, `LdCa`, `LdCg`, `LdCv` |
| GPU to CPU | `--raw_cuda_write` | `StGlobal`, `StCg`, `StWt` |
| GPU to CPU | `--raw_cuda_post_write` | `None`, `DeviceFence`, `SystemFence` |
| GPU to CPU | `--raw_cpu_read` | `NativeLoad`, `FineInvalidate` |

Every raw `RESULT` carries `matrix_kind=raw`,
`result_scope=RAW_EXPERIMENTAL`, the exact composite `implementation_id`,
`boundary=IntraKernel`, and the coherent system-scope-atomic control protocol.
`ld.global.cv` and `st.global.wt` are not NVIDIA Bypass, and neither CUDA fence
is a cache flush. Raw success therefore cannot promote a canonical capability.

For migration, legacy CPU `Normal`, `FlushFine`, and `InvalFine` spellings are
adapted to their canonical policy plus implementation. Legacy CUDA
`L1L2/L2Only/Volatile/WriteThrough/*Fence` requests are rejected with a message
pointing to the raw flags; they are never silently adapted through canonical
`--read_type` or `--write_type`.

ARM64 EL0 cannot use `dc ivac` for a pure discard. UMSH therefore implements
`cpu.fine-invalidate` with `dc civac`. This is valid in this protocol only because WB
initialization is cleaned with `dc cvac`, the complete previous-epoch prime
performs `civac` followed only by loads, and the CPU performs no payload store
after `Start` in GPU-to-CPU rounds. Candidate `civac` operations therefore
cannot write back a dirty old CPU line over the GPU writer. Do not reuse this
read policy in a concurrent CPU-writer protocol without re-establishing that
precondition. The fine invalidate implementation is rejected for an uncached
CPU mapping.

Print the machine-readable implementation set with:

```bash
correctness_cuda_policy_transfer --list_policies
```

## Backing and coherency axes

`--data_backing=Core` uses UMSH CPU allocation plus
`cudaHostRegisterMapped`. It is the default WB path. `--data_backing=AttrMmap`
uses `AttrMmapManager`, then the same UMSH CUDA registration method. On ARM64 it
can request CPU `WriteBack` or Normal-NC `Uncached`, `Inner` or `Outer`
shareability, and 4 KiB or 2 MiB pages.

Use 4 KiB AttrMmap first. That path uses a struct-page `MIXEDMAP`; the 2 MiB
path is a `PFNMAP` and may be rejected by CUDA's long-term registration path.
A successful CPU-only AttrMmap benchmark does not prove GPU import. This test
reports a failed import as `SKIP_BACKING` rather than as a policy failure.

The stock CUDA mapping accepts only:

```text
--gpu_coherency=RuntimeDefault
```

`CudaCore` currently has no stock runtime API that changes NVIDIA GPU PTE
cacheability or coherency. Do not infer a PTE policy from a PTX load/store
modifier.

With the validated patched UVM, `--data_backing=ExternalHost` goes through the
single public `Core::bind(size, BindOptions)` interface. Its independent axes
are:

| UMSH axis/value | Spark driver encoding | Meaning |
| --- | --- | --- |
| CPU `WriteBack` | `cudaHostAllocMapped` | CUDA runtime-default CPU attributes |
| CPU `WriteCombined` | `cudaHostAllocWriteCombined` | CUDA WC request, distinct from true UC |
| GPU `Cached` / `Uncached` | forced PTE PCF cache bit | GPU PTE cacheability |
| `OneWayCC` | `SYS_NONCOH` | GPU-initiated maintenance of CPU caches |
| `TwoWayCC` | `SYS_COH` | two-way CC observed on Spark |
| `NoCC` | none | true no-CC, unimplemented and blank |

For ExternalHost, `WriteBack` means an ordinary `cudaHostAllocMapped`
allocation whose CPU attributes remain the CUDA runtime default; the test does
not independently force or prove a WB CPU PTE. `WriteCombined` adds
`cudaHostAllocWriteCombined`. It is a WC request and must not be reported as
true UC.

The Core bind arms by whole-range size before `cudaHostAlloc`, then narrows to
the returned exact device alias. On the validated Spark driver the external
PTE is established synchronously during allocation; bind resets every global
override before returning. The correctness program allocates its default
coherent control/result mappings only after that reset. A driver that changes
this to lazy mapping will fail the runner's exact kernel-log contract instead
of producing a trusted result.

These patched-UVM sysfs overrides are module-global and the current KO has no
`tgid` or `mm` ownership gate. Run a reportable matrix only with the whole GPU
reserved for this test and no other CUDA workload or context active through
the arm, allocation, evidence collection, and reset window. The lock file used
by UMSH serializes cooperating UMSH correctness and benchmark processes only;
it cannot exclude an unrelated CUDA process and is not proof of machine-wide
isolation.

## Build

For a stock-driver deployment, disable kernel-module integration. Otherwise
the top-level CUDA configuration expects a complete open-gpu-kernel-modules
tree for the optional patched UVM target.

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build-cuda-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_BUILD_KERNEL_MODULE=OFF
cmake --build build-cuda-release --parallel \
  --target correctness_cuda_policy_transfer
```

If the host cannot download Abseil, point
`FETCHCONTENT_SOURCE_DIR_ABSL` at an already fetched copy of the exact release
used by this repository.

For the Spark explicit bind, use the five full-file overlay sources vendored in
`external/module_nvidia_uvm`. The build accepts only a clean checkout of the
official NVIDIA open-gpu-kernel-modules `590.48.01` peeled commit
`2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab`; it does not fetch or alter that
checkout. The installed driver, user-space components, and GSP firmware must
be from the same release, and the running kernel's exact headers must be
present.

```bash
git clone https://github.com/NVIDIA/open-gpu-kernel-modules.git \
  /absolute/path/to/open-gpu-kernel-modules-590.48.01
git -C /absolute/path/to/open-gpu-kernel-modules-590.48.01 \
  checkout --detach 2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab

./external/module_nvidia_uvm/scripts/build_module.sh \
  --ogkm-source /absolute/path/to/open-gpu-kernel-modules-590.48.01 \
  --build-dir /tmp/umsh-nvidia-uvm-build \
  --output-dir /tmp/umsh-nvidia-uvm-out
sha256sum /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko
test "$(modinfo -F version /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko)" = 590.48.01
test "$(modinfo -F vermagic /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko | awk '{print $1}')" = "$(uname -r)"
```

The [vendored overlay guide](../../../../external/module_nvidia_uvm/README.md)
also gives the equivalent top-level CMake build. Do not change drivers for
onboarding. Never use a direct load helper or force-unload `nvidia_uvm`.
Reserve the whole GPU and stop all CUDA clients, then perform the swap and
restoration in one shell scope with the existing guard:

```bash
(
  set -euo pipefail
  source examples/benchmarks/cuda/uvm_reload_guard.sh
  cleanup_uvm() {
    status=$?
    trap - EXIT
    uvm_guard_restore || status=1
    exit "${status}"
  }
  trap cleanup_uvm EXIT

  uvm_guard_prepare_reload \
    /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko \
    /tmp/umsh-nvidia-uvm-state
  ./external/module_nvidia_uvm/scripts/check_module_params.sh

  sudo env PATH="${PATH}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
    python3 examples/correctness_tests/run_policy_matrix.py \
      --backend=cuda \
      --binary=build-cuda-release/examples/correctness_tests/cuda/policy_transfer/correctness_cuda_policy_transfer \
      --matrix-kind=canonical \
      --seeds=1 \
      --bytes=4096 \
      --output=/tmp/spark-patched-uvm.csv \
      --cuda-patched-uvm \
      --execute
)
```

The guard requires the original module to be live with refcount zero and to
match its recoverable on-disk `srcversion`. Its EXIT path reloads that exact
binary with the captured parameters and verifies restoration. Retain
`/tmp/umsh-nvidia-uvm-state`, source and `.ko` hashes, loaded/file
`srcversion`, `vermagic`, and the restoration verdict.

Before accepting a new CUDA architecture, inspect the final binary rather than
only the source PTX. Record `nvcc --version`, the driver, compute capability,
and relevant `cuobjdump --dump-ptx` / `nvdisasm --print-line-info` excerpts for
the system-scope control atomics, data `.ca/.cg/.cv/.wt`, and explicit
system-fence paths. In particular, prove that every dynamic path from the
previous-epoch prime through the candidate snapshot contains no `MEMBAR` or
`CCTL` for an unfenced policy. A compiler may lower the post-verdict acquire of
`Stop` to `CCTL.IVALL`; that is acceptable only because the candidate snapshot
has already been fixed before this instruction executes.

## Run individual cells

WB CPU to GPU through the runtime-default mapping:

```bash
build-cuda-release/examples/correctness_tests/cuda/policy_transfer/\
correctness_cuda_policy_transfer \
  --direction=cpu_to_gpu \
  --matrix_kind=canonical \
  --write_type=Alone \
  --write_implementation=Native \
  --read_type=Alone \
  --read_implementation=Native \
  --cpu_cache=WriteBack \
  --data_backing=Core \
  --page_size=Default \
  --rounds=20
```

GPU to WB CPU, characterizing `.cg` followed by a system fence:

```bash
build-cuda-release/examples/correctness_tests/cuda/policy_transfer/\
correctness_cuda_policy_transfer \
  --direction=gpu_to_cpu \
  --matrix_kind=raw \
  --raw_cuda_write=StCg \
  --raw_cuda_post_write=SystemFence \
  --raw_cpu_read=NativeLoad \
  --cpu_cache=WriteBack \
  --data_backing=Core \
  --page_size=Default \
  --rounds=20
```

Patched Spark CPU to GPU with WB CPU, GPU uncached, and two-way `SYS_COH`:

```bash
sudo build-cuda-release/examples/correctness_tests/cuda/policy_transfer/\
correctness_cuda_policy_transfer \
  --direction=cpu_to_gpu \
  --matrix_kind=canonical \
  --write_type=Alone \
  --write_implementation=Native \
  --read_type=Alone \
  --read_implementation=Native \
  --cpu_cache=WriteBack \
  --gpu_cache=Uncached \
  --gpu_coherency=TwoWayCC \
  --data_backing=ExternalHost \
  --page_size=Default \
  --rounds=20
```

Use the common runner with `--cuda-patched-uvm` for reportable patched results.
It surrounds each process with `/dev/kmsg` markers and rejects missing,
partial, wrong-policy, or non-target override records. A standalone binary
exit code alone is insufficient evidence that the requested PTE was applied.

The program returns 0 for an observed exact transfer, 1 for stable data
mismatch, 2 for unsupported/backing/inconclusive cases, and 3 for an
infrastructure error. Keep all `ATTEMPT` lines and the final `RESULT` line.

## ARM64 attribute module

The AttrMmap path is an experimental backing helper, not an NVIDIA driver
replacement. Its source is vendored under
`external/module_arm64_attr_mmap/`. Build it against the exact running kernel:

```bash
ae_kernel_release=$(uname -r)
ae_kdir=/lib/modules/${ae_kernel_release}/build
test -e "${ae_kdir}"

cmake -S . -B build-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_BUILD_EXAMPLES=ON \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR="${ae_kdir}"
cmake --build build-release --target \
  arm64_attr_mmap arm64_attr_mmap_test

ae_module=build-release/external/module_arm64_attr_mmap/arm64_attr_mmap.ko
modinfo "${ae_module}" | grep -E 'vermagic|srcversion|description'
sudo insmod "${ae_module}"
test -c /dev/arm64_attr_mmap

sudo build-release/external/module_arm64_attr_mmap/arm64_attr_mmap_test \
  --page-size 4k \
  --shareability inner \
  --attr uc \
  --mapping-mode mixedmap \
  --exercise-vma-guards \
  --hold-seconds 0
```

Use the final module's `vermagic` as the load gate. It must match the running
kernel; do not rewrite a source or build-tree release string to force a match.
The 4 KiB `MIXEDMAP` CPU-only regression above must pass before CUDA import is
attempted. A CPU-only success still does not prove that CUDA accepts the
mapping; an import rejection remains `SKIP_BACKING`.

The module device and configuration ioctl require root/CAP_SYS_ADMIN, so run
the AttrMmap correctness cell with preserved CUDA paths under `sudo`. Require
module use count zero and no open device users before ordinary unload; never
force-unload it.

```bash
sudo env PATH="$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
  build-release/examples/correctness_tests/cuda/policy_transfer/correctness_cuda_policy_transfer \
    --direction=cpu_to_gpu \
    --matrix_kind=raw \
    --raw_cpu_write=NativeStore \
    --raw_cuda_read=LdCg \
    --cpu_cache=Uncached \
    --data_backing=AttrMmap \
    --page_size=Default \
    --rounds=20

test "$(cat /sys/module/arm64_attr_mmap/refcnt)" = 0
sudo fuser /dev/arm64_attr_mmap || true
sudo rmmod arm64_attr_mmap
```

## Platform interpretation

For Jetson AGX Orin, the paper reports GPU shared-memory PTEs as UC with GPU
coherency enabled by default, and no documented GPU read-bypass, write-bypass,
or cache-flush instruction. Raw `LdCg` is the explicit counterpart to the
paper's `-Xptxas -dlcm=cg` L1-disable setting. Treat every raw PTX mode as an
observation, not as a canonical policy or a claim that a hidden PTE policy
changed.

For GB10/Spark, the paper reports two-way coherence that reaches GPU L2 but not
L0/L1. Stock-driver onboarding may therefore compare raw `LdGlobal`/`LdCa`
with raw `LdCg` inside the persistent kernel on the one runtime-default
mapping. Stock results establish only that runtime-default phase and do not
identify a forced PTE or aperture policy.

The patched phase gives the two driver aperture names their measured UMSH
semantics rather than translating them literally: `SYS_NONCOH` implements
`OneWayCC`, meaning GPU-initiated
accesses maintain CPU caches but CPU-initiated accesses do not maintain GPU
caches. `SYS_COH` implements `TwoWayCC` and was observed on Spark to provide
two-way CC. True `NoCC` is not implemented; that aperture is
not implemented by the current patch and those matrix cells remain unsupported
and blank. GPU PTE `Cached`/`Uncached` is a separate bind axis from this
coherency choice.

This interpretation is validated only on GB10 `sm_121`. Because the KO's
override state is global and lacks a `tgid`/`mm` gate, reproduce it only on an
exclusive GPU with no other CUDA workload; UMSH's `flock` coordinates UMSH
processes but cannot enforce that system-wide condition.

No platform-specific result is a baseline for untested cells. On a new device,
first establish control progress and backing import, then run several fresh
processes per supported cell with multiple seeds and sizes. Increase snapshot,
outer-attempt, and timeout budgets for a timing-convergence check; do not turn
a timeout into a data failure.
