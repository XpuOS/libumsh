# Intel policy-transfer correctness test

This executable tests whether one processor's write policy transfers an exact
payload to the other processor's read policy while the GPU kernel is still
running. It deliberately has no task-boundary mode: kernel completion may
flush GPU caches and would hide the behavior under test.

This is also why a new device does not need a pre-existing correctness
baseline. The test establishes an observation inside the kernel, classifies
that observation, and reports unsupported or non-progressing infrastructure
separately. It never compares against a post-kernel result.

## Core design

The protocol follows the paper's separation between data-plane transmission
and control-plane coordination:

- The data plane is allocated by `Core::bind()` with the requested CPU cache
  policy and coherent GPU registration. Only this allocation uses the
  candidate write/read policies. The imported userptr backing is at least
  64 KiB because the Intel runtime rejects smaller userptr allocations on some
  devices; the kernel still touches and validates exactly `--bytes` bytes.
- The control plane is a separate, cache-line-padded, default coherent shared
  USM allocation. Every cache-line-isolated flag has exactly one publisher. CPU
  accesses use lock-free 32-bit `atomic_ref` plus cache-line-local visibility
  maintenance. LNL/ARL/MTL GPU accesses use LSC L1UC/L3UC 32-bit load/store;
  strong tokens place `mem_fence(CLK_GLOBAL_MEM_FENCE)` after a load or before
  a store, while weak hints omit it. RPL has no LSC and instead compiles a
  minimal OpenCL C 2.0 source whose strong GPU tokens are acquire/release
  `atomic_uint` operations at `memory_scope_all_svm_devices`; weak hints use
  relaxed ordering at the same scope.
- Every round is `ready -> pre-write start -> weak writer-issued -> verdict ->
  ack`. The consumer starts full snapshots before the candidate write. A
  transition mismatch does not consume failure budget, while any exact full
  snapshot already proves transfer. Only a mismatch from a full snapshot that
  began after `writer-issued` was visible can contribute to failure.
- `writer-issued` means that the producer issued all candidate stores and then
  stopped touching the payload. It is deliberately not a visibility release:
  the CPU uses a relaxed atomic store followed by an unfenced `clflushopt` of
  that control line; the GPU uses either an unfenced LSC UC store or, on RPL, a
  relaxed system-scope atomic store. CPU
  `clflushopt` is not ordered with candidate writes on other cache lines. The
  consumer therefore keeps retrying complete snapshots after observing the
  hint.
- The final `ack` is sent only after the full data verdict is fixed and the host
  confirms that the kernel event is not complete. CPU-to-GPU publishes outcome
  with a weak 32-bit control store, then publishes its 32-bit epoch with a
  strong control store. On LSC architectures this is an unfenced outcome,
  ordering fence, then UC epoch store; on RPL it is relaxed outcome then release
  epoch. The host refreshes and acquire-loads epoch before relaxed-loading
  outcome. The post-kernel result-buffer copy must match that token pair.

The coherent control allocation is not evidence that the candidate data
allocation is coherent under the selected policies. They are different
allocations. No control release follows a candidate producer write before its
relaxed `writer-issued` hint, and every strong post-write handshake occurs only
after the consumer has fixed the in-kernel verdict. Control cache maintenance
therefore cannot silently implement the candidate data policy.

`Normal/WriteBack -> Normal` in both directions is retained as a negative
control: the control implementation must not force that candidate-data cell to
`PASS`. On the LNL validation host it remained a complete, stable stale
observation while the corresponding Bypass reader/writer cells passed exactly.
This is evidence that mailbox maintenance did not globally clean or invalidate
the candidate allocation; it is not a baseline that a newly onboarded device
must reproduce.

The two directions use the same states but put cache priming and validation on
different processors:

| Phase | CPU -> GPU | GPU -> CPU |
| --- | --- | --- |
| Prime/ready | GPU applies the selected read policy and exactly checks every word from the previous epoch; ready depends on that complete verdict | CPU applies the selected read policy and exactly checks the previous epoch while the kernel waits |
| Pre-write start | CPU starts the GPU consumer before writing | CPU starts its own snapshots before allowing the GPU write |
| Produce | CPU writes the new deterministic payload | GPU writes the new deterministic payload |
| Weak issue hint | CPU performs a relaxed atomic store plus unfenced control-line `clflushopt` after all candidate stores | GPU performs the architecture's weak control store after candidate policy completion |
| Consume | GPU continuously applies the selected read policy | CPU continuously applies the selected read policy |
| Hold kernel | GPU publishes its in-kernel verdict, then waits | GPU waits while the CPU fixes its verdict |

For CPU -> GPU, the host reads the GPU result buffer only after kernel
completion, but the result is computed and a matching epoch/outcome token is
observed before the final host `ack`. The data payload is never used for a
post-kernel verdict.

The consumer checks every 64-bit word against a deterministic epoch-specific
pattern. Writer speed is separated from visibility convergence: observations
before `writer-issued` are transitional, and the complete retry budget begins
only after the marker. Outer attempts scale snapshot count, backoff, host
timeout, and bounded GPU polling. Any exact full snapshot proves an observed
transfer, even if the weak marker arrives just after that snapshot began. A
reportable failure requires consecutive completed outer
attempts with the same classification, completed/failing round, bad count, old
count, and first bad index. A changed signature or timeout resets the
stable-failure count. A prime mismatch terminates that kernel before the next
candidate write and is `INCONCLUSIVE_PRIME`, never a candidate-policy failure.
Reaching `--confirm_failures` does not stop adaptive widening: every configured
outer attempt still runs, so a later exact observation takes precedence. Only
the consecutive tail after all attempts can become `FAIL_STABLE`.

A successful attempt runs all requested rounds inside the same persistent
kernel. After one round has exhausted its complete snapshot-retry budget and
still mismatches, that attempt exits early: repeating the remaining rounds
would not add another stable-failure vote. The next outer attempt still grows
the read, backoff, timeout, and polling budgets. CPU-to-GPU publishes and
acknowledges the in-kernel verdict before this early exit; GPU-to-CPU completes
the CPU snapshot and active-kernel check before requesting the exit. Kernel
completion remains only a way to retrieve an already-computed verdict.

GPU-to-CPU snapshot copying and retry backoff share a wall-clock deadline and
continuously check that the kernel is still active. Expiring that deadline
aborts the handshake and yields a timeout; a partially copied or post-kernel
snapshot can never become mismatch evidence.

This distinction is deliberate:

- Post-issue snapshot retries hold the producer stopped and give a slow
  propagation path time to converge.
- Outer attempts scale snapshot count, backoff, host timeout, and bounded GPU
  polling.
- One exact full-buffer snapshot is sufficient for success.
- Only consecutive completed handshakes with the same mismatch signature can
  count toward `FAIL_STABLE`.
- Timeout, kernel error, failed backing import, or failed cache-maintenance
  infrastructure is `unknown`/`skip`, not a data failure.

## Build and run

```bash
cmake --build build-release --target correctness_intel_policy_transfer -j
cd build-release/examples/correctness_tests/intel/policy_transfer

# CPU Normal/WB -> GPU Bypass, with default coherent GPU registration.
./correctness_intel_policy_transfer \
  --direction=cpu_to_gpu \
  --write_type=Normal \
  --read_type=Bypass+CC \
  --cpu_cache=WriteBack \
  --gpu_coherency=OneWayCC

# GPU Bypass -> CPU Normal/WB.
./correctness_intel_policy_transfer \
  --direction=gpu_to_cpu \
  --write_type=Bypass \
  --read_type=Normal \
  --cpu_cache=WriteBack
```

The executable searches for `kernel.cl` and generated `gpu.cl` beside the
executable, under the installed resource directory, and finally in the working
directory, in that order. `--kernel_dir=/absolute/path` provides an explicit
override and must name a directory containing both files. LNL/ARL/MTL receive
one source assembled from both selected files. RPL deliberately compiles only
`kernel.cl`, whose RPL branch contains the minimal control atomics and ordinary
Normal candidate access; its reported `gpu_header_fnv1a64` is zero. The
conditional include remains available for non-RPL offline `ocloc` compilation.
Each `RESULT` records `kernel_source`, `kernel_dir`, source mode, build options,
and FNV-1a fingerprints for the inputs actually compiled.

For a no-sudo deployment smoke test, install to a staging prefix and run from
an unrelated working directory. `LD_LIBRARY_PATH` is needed for a staging
prefix; a system install may instead configure the dynamic linker normally.
If the host cannot fetch Abseil and an existing build already contains its
source, add
`-DFETCHCONTENT_SOURCE_DIR_ABSL="$PWD/build/_deps/absl-src"` to the configure
command after confirming that directory exists.

```bash
cmake -S . -B build-policy-deploy -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DUMSH_BUILD_KERNEL_MODULE=OFF
# The project-wide install manifest contains all examples, so build all targets.
cmake --build build-policy-deploy --parallel
policy_stage=$(mktemp -d /tmp/umsh-policy-install.XXXXXX)
cmake --install build-policy-deploy --prefix "$policy_stage"
policy_run=$(mktemp -d /tmp/umsh-policy-run.XXXXXX)
cd "$policy_run"
LD_LIBRARY_PATH="$policy_stage/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$policy_stage/bin/correctness_intel_policy_transfer" \
  --direction=cpu_to_gpu --write_type=Normal --read_type=Bypass+CC \
  --cpu_cache=WriteBack --bytes=65536 --rounds=20
```

`Bypass+CC` is accepted as a convenience alias for `Bypass` plus
`--gpu_coherency=OneWayCC`. Legacy `Coherent` and `CC` spellings are also
accepted. The result keeps these as separate fields because CC is a
backing/import property, not another load/store instruction.

Print the build-specific, machine-readable implementation set without opening
an OpenCL device:

```bash
./correctness_intel_policy_transfer --list_policies
```

The manifest contains one `POLICY` line per union-matrix name, including CUDA
names and unavailable Intel operations with `supported=0`. The leading
`MANIFEST` line records the build architecture, coherent shared-USM control
backing, architecture-specific control implementation, split verdict
publication, kernel build options, and compile/live capability gates. Runtime
requirements such as the writable WBINVD device remain explicit requirements
rather than silently becoming implemented no-ops.

CPU policies:

- Writer: `Normal`, `FlushFine`, `FlushCoarse`; `Bypass` is listed but
  unsupported until a real DMA implementation is registered.
- Reader: `Normal`, `InvalFine`, `InvalCoarse`; `Bypass` is listed but
  unsupported until a real DMA implementation is registered.
- Mapping: `--cpu_cache=WriteBack|Uncached`

Table 1 classifies an ordinary CPU store/load on a UC mapping as
Write-/Read-Alone. Consequently `Normal` with `--cpu_cache=Uncached` resolves
to the same `intel.cpu.write.alone` or `intel.cpu.read.alone` operation ID used
on WB; the result's binding fields distinguish the UC tuple. `Bypass` is not an
alias for UC and is rejected before allocation because the current Intel CPU
backend has no registered DMA implementation.

GPU policies:

- Writer: `Normal`, `Bypass`, `FlushThread`; `FlushBlock` is listed but not yet
  executable by the correctness harness.
- Reader: `Normal`, `Bypass`, `InvalThread`; `InvalBlock` is listed but not yet
  executable by the correctness harness.

GPU `Flush*` emits a fence after the complete payload. MTL/ARL use explicit
UGM `TILE + EVICT`, then `TILE + FLUSHL3`; this avoids IGC's optional
single-tile GPU-scope override changing the tested policy. LNL uses IGC's
evict-to-memory builtin to obtain its `UGM + SYSREL + EVICT` lowering. GPU
`Inval*` emits `TILE + INVALIDATE` before each complete snapshot. The
executable uses one GPU work-item to isolate data visibility from GPU barrier
correctness. Consequently it cannot validate group participation: Block cells
are fixed `supported=0` with
`block_correctness_requires_multi_work_item_harness` and cannot produce a
Block transfer tuple. Block maintenance remains available only as an
experimental performance implementation until a multi-work-item persistent
correctness protocol is added.

The control protocol always uses a separate default coherent shared-USM
allocation. LNL/ARL/MTL require successful compilation of 32-bit L1UC/L3UC LSC
load/store. RPL requires successful compilation of the minimal CL2.0
system-scope atomic source. Every architecture then runs `control_live_probe`,
a persistent GPU kernel that exercises GPU-to-CPU ready/verdict publication and
CPU-to-GPU start/ack observation before any candidate allocation is tested.
Only shared-USM `ACCESS` gates execution; atomic-access and both concurrent bits
are recorded but never used as support gates.

RPL exposes only ordinary GPU `Normal` candidate access. Its Bypass/Flush/Inval
cells remain precise host-side skips. A compile failure or live control failure
is `SKIP_CONTROL_UNSUPPORTED`, never a data-policy result. In particular, an
RPL atomic probe timeout reports
`reason=control_system_atomic_live_handshake_failed`. Unknown build
architectures still skip before kernel compilation.

| Build architecture | Control / GPU Normal | GPU Bypass | GPU write flush | GPU read invalidate |
| --- | --- | --- | --- | --- |
| Unknown | unsupported | unsupported | unsupported | unsupported |
| RPL (`8086:4680` allowlisted) | shared USM + CL2.0 all-SVM system-scope atomic control / ordinary global access | unsupported | unsupported | unsupported |
| MTL/ARL | shared USM + LSC UC control / ordinary global access | LSC L1UC+L3UC | raw UGM `TILE EVICT`, then `TILE FLUSHL3` | `TILE + INVALIDATE` |
| LNL | shared USM + LSC UC control / ordinary global access | LSC L1UC+L3UC | IGC evict-to-memory (`UGM SYSREL EVICT`) | `TILE + INVALIDATE` |

The final result records `build_gpu_arch`, the selected GPU PCI identity, and
the requested/reference lowering in `control_access_impl`,
`gpu_bypass_impl`, `gpu_write_flush_impl`, and `gpu_read_inval_impl`. It also
records the single-work-item launch and that `Thread`/`Block` are equivalent in
this probe. `RAW_LSC` identifies an explicit source-level builtin request,
while `gpu_impl_reference_igc=2.18.5` identifies the compiler revision against
which the reported final lowering was checked. These fields are not automatic
attestation of the compiler loaded at runtime. The separately recorded OpenCL
driver is the runtime identity; a different or unrecorded IGC requires the
onboarding disassembly check. Until that evidence exists, retain the raw
transfer observation but do not accept it as a verified policy cell.

On x86, CPU `InvalFine` uses `clflushopt`: x86 has no equivalent unprivileged
invalidate-only instruction, so the same writeback-and-invalidate operation is
used before a read. `FlushCoarse`/`InvalCoarse` require a writable
`/dev/wbinvd_dev`. Before launching the persistent kernel, the test opens the
device and performs one real WBINVD trigger write; a failed or short write is
`SKIP_UNSUPPORTED` instead of silently turning that policy into a no-op. Each
candidate coarse operation also propagates its actual write result; a later
I/O failure aborts the kernel and reports an infrastructure error rather than
a policy verdict.

The tool records all four shared-USM capability bits separately. Only `ACCESS`
gates allocation use. Atomic-access and both concurrent bits remain diagnostic,
including for the RPL atomic variant: device reports are not reliable enough to
define this test's support matrix. Primitive compilation plus the independent
live handshake are the effective control probes. Allocation/import failure
after these gates is `SKIP_BACKING`. `--allow_unsupported_concurrent` remains
accepted only for command-line compatibility and has no effect.

The executable refuses every non-empty `IGC_*` environment variable and
`VISA_OPTIONS` before kernel compilation. It also refuses
`NEOReadDebugKeys` unless its value is exactly `0`, plus every non-empty
`NEO_OCL_*` or `NEO_Inject*` variable. These compiler/runtime debug overrides
can change or replace final ISA. For example, vISA `-skipFenceCommit` can leave
a visible candidate-policy fence instruction while removing its completion
dependency. Other overrides could insert ordering before the deliberately weak
writer-issued marker. Compute Runtime can also append internal OpenCL build
options that change default load/store cache policy while the requested test
label remains `Normal`. Direct `IGC_VISAOptions`, indirect
`IGC_ExtraOCLOptions=-Xfinalizer ...`, and NEO internal-option injection are
therefore covered. Such a run is `SKIP_UNSUPPORTED`, never a policy verdict.
The result reports only the variable name, never its value.

## Results

- `PASS_IMMEDIATE`: the first outer attempt completed every round and no round
  needed more than one complete post-issue snapshot. A pre-marker exact
  snapshot is immediate only in that first attempt.
- `PASS_CONVERGED`: a later outer attempt succeeded, or at least one round in
  the successful attempt needed more than one complete post-issue snapshot.
- `FAIL_STABLE`: all adaptive attempts were exhausted and the consecutive tail
  contained at least `--confirm_failures` attempts with the same mismatch
  classification, completed/failing round, bad count, old count, and first bad
  index.
- `INCONCLUSIVE_MISMATCH`: completed attempts mismatched, but did not produce
  enough consecutive identical failure signatures.
- `INCONCLUSIVE_TIMEOUT`: a bounded control or snapshot phase did not complete.
- `INCONCLUSIVE_PRIME`: the selected consumer path could not exactly observe
  the previous epoch before the candidate write began.
- `SKIP_BACKING`: the selected data backing or default coherent control backing
  could not be allocated, configured, imported, or registered for GPU access.
- `ERROR` / `ERROR_HUNG`: configuration, OpenCL, or bounded-kernel failure.

For `ERROR_HUNG`, the process prints its result and immediately exits without
freeing allocations that the kernel may still address. Process teardown owns
cleanup in this exceptional path; the test never unbinds live kernel memory.
After a normal phase timeout, abort cleanup waits for the larger of twice that
phase budget or two seconds. This keeps deliberately tiny timing probes
inconclusive unless the kernel also fails to respond during an independent
cleanup grace period.

Exit codes are `0` for pass, `1` for stable data failure, `2` for unsupported,
backing, or timing-inconclusive observations, and `3` for configuration or
infrastructure errors. The final machine-readable `RESULT` line reports
`transfer=success|failure|unknown`,
`verdict_scope=persistent_kernel_before_ack`, `writer_issued_observed`, and
`post_issue_attempts`, so automation does not need to infer a data verdict from
the process exit code.
`bytes` is the tested payload, while `backing_bytes` records the actual aligned
allocation imported by the GPU (for example, UC backing is rounded to the
module's 2 MiB chunk size).

An unbind failure overrides any prior pass, mismatch, skip, or inconclusive
status with `ERROR_UNBIND` and exit 3. Its reason retains the observed status
and reason, while the mismatch fields remain available as observation evidence.
The data observation is not an accepted policy verdict until cleanup succeeds.

For a stable failure, `mismatch_round` is the zero-based index of the failed
round, while `completed_rounds` is the number of successful rounds before it.
The failed round is not included in that count. This is expected early-stop
behavior, not incomplete mismatch evidence: every counted attempt still used
its full, scaled snapshot-retry budget for that round.

For a timeout or hang, `completed_rounds` is the fully acknowledged prefix;
the interrupted round is not counted. This makes it possible to distinguish a
large transfer that progressed before its phase budget expired from one whose
control handshake never started.

Mismatch details distinguish useful failure shapes:

- `stale`: every word is exactly the previous epoch.
- `torn`: every incorrect word is old, but some words are already current.
- `corrupt`: at least one incorrect word is neither the old nor current value.

## UC userptr backing

The checked-in `uc_mem` module exposes UC-minus CPU mappings backed by ordinary
refcounted `struct page` objects. This is required for Xe HMM and i915 GUP
userptr imports. Each 4 KiB fault maps the corresponding page within its 2 MiB
allocation chunk.

Build the module against the exact running-kernel build tree before running UC
cells. Do not reuse a build directory whose cached `KDIR` points elsewhere:

```bash
kernel_build=/lib/modules/$(uname -r)/build
test "$(make -s -C "$kernel_build" kernelrelease)" = "$(uname -r)"
cmake -S . -B build-policy-modules \
  -DUMSH_BUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR="$kernel_build"
cmake --build build-policy-modules --target uc_mem -j

uc_ko=$PWD/build-policy-modules/external/module_uc_mem/uc_mem.ko
modinfo -F description "$uc_ko"
modinfo -F vermagic "$uc_ko"
modinfo -F srcversion "$uc_ko"
sha256sum "$uc_ko"
test "$(modinfo -F vermagic "$uc_ko" | awk '{print $1}')" = \
  "$(uname -r)"

test ! -e /sys/module/uc_mem
sudo insmod "$uc_ko"
sudo udevadm settle
cat /sys/module/uc_mem/srcversion
cat /sys/module/uc_mem/refcnt
ls -l /dev/uc_mem
```

The description must be `HMM/GUP-compatible UC-minus system-memory mappings`.
When both `srcversion` values exist, the loaded value must match the `.ko`. Some
kernel configurations do not expose srcversion; in that case verify description,
vermagic, hash, and a successful non-forced load instead. The implementation
restores the kernel direct map to WB only after VMA mappings and GPU/GUP pins are
gone. After every test process, wait for `refcnt` to return to zero; do not
unload or continue if it remains pinned.

On a custom kernel, both `make kernelrelease` and the first vermagic field must
equal `uname -r` exactly, including `LOCALVERSION`. If either check fails, stop
and reproduce the original kernel build configuration/output tree. Do not load
a module whose release merely shares the numeric prefix.

A dma-buf/GEM import is intentionally not used here. OpenCL external-memory
ownership requires host access to stop between acquire and release, and Linux
dma-buf CPU-access synchronization may wait for the kernel fence. That makes
dma-buf appropriate for a separate staged acquire/kernel/release test, but not
for this persistent in-kernel handoff.

## New-device onboarding

Do not create a post-kernel baseline on a new device. Bring up the backing and
control path first, then collect the policy matrix as observations.

When sudo and matching kernel headers are not yet available, use a separate
userspace-only build so a stale `KDIR` cannot contaminate deployment:

```bash
cmake -S . -B build-i915-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_BUILD_KERNEL_MODULE=OFF
cmake --build build-i915-release --parallel \
  --target correctness_intel_policy_transfer
```

If a fresh configure cannot download Abseil but another build already fetched
the same source, add
`-DFETCHCONTENT_SOURCE_DIR_ABSL="$PWD/build/_deps/absl-src"`. This build can
validate WB ordinary-page userptr on i915, fine-grained CPU operations, and GPU
policies. It cannot validate UC backing or coarse WBINVD policies. Never build
or load the UC module against a different kernel tree merely because that tree
is accessible; use headers and symbol versions matching `uname -r`.

### 1. Record the platform

```bash
uname -a
lspci -nnk | grep -A4 -Ei 'VGA|Display|3D controller'
clinfo | grep -E 'Device Name|Driver Version|SVM capabilities'
dpkg-query -W intel-opencl-icd intel-igc-opencl-2
env | grep -E '^(IGC_|VISA_OPTIONS=|NEOReadDebugKeys=|NEO_OCL_|NEO_Inject)'
```

The final command should print nothing for an accepted run. The executable
also accepts the explicit no-op `NEOReadDebugKeys=0`, but removing it makes the
environment record unambiguous.

Confirm that UMSH selected the intended architecture macro in the CMake
summary. Because the macro currently comes from the CPU model, the executable
requires both the integrated-GPU PCI BDF `0000:00:02.0` and an Intel OpenCL
device ID in the build architecture's explicit RPL, MTL, ARL, or LNL allowlist.
A discrete/foreign GPU, missing ID query, unknown new ID, or cross-machine
build-directory mismatch is skipped rather than running the wrong lowering.

For a new architecture or new PCI device ID, enable only coherent control and
ordinary GPU `Normal` first. Confirm shared-USM access, choose a legal control
primitive for that ISA, compile it, and require the independent live handshake
in both directions. LSC-capable targets use the UC path. A target without LSC
may use the RPL-style minimal system-scope atomic source, but compile success is
not support: a live timeout remains a precise control skip. Keep
Bypass/Flush/Inval disabled until their independent data-plane ISA evidence
exists. Update the CPU model mapping, device-ID allowlist, host support gates,
OpenCL compiler macro, and `gpu.cl` only for paths that actually consume the
generated header.

At a fixed IGC version, verify independently: the selected 32-bit control
primitive and acquire/release or fence lowering; weak outcome then strong epoch
verdict sequence; 64-bit data bypass; write evict-to-memory; read invalidate;
and ordinary candidate load/store.
Inspect final VISA, GenISA, or device disassembly. Front-end LLVM is not enough:
later IGC passes can still rewrite fence scope. Record the OpenCL driver and
IGC build used for that evidence. Successful kernel build and runtime
completion alone do not prove that IGC retained the requested fence. Only then
enable the corresponding gate and implementation string. Never implement an
unsupported policy as a silent no-op.

After building the test, an offline check for an architecture that is not
installed locally can use the generated `gpu.cl` and the real test kernel:

```bash
policy_probe_dir=$(mktemp -d /tmp/umsh-policy-ocloc.XXXXXX)
cp examples/correctness_tests/intel/policy_transfer/kernel.cl \
  "$policy_probe_dir/kernel.cl"
cp build-release/examples/correctness_tests/intel/policy_transfer/gpu.cl \
  "$policy_probe_dir/gpu.cl"
cd "$policy_probe_dir"

ocloc compile -file kernel.cl -device mtl \
  -options '-D__UMSH_GPU_INTEL -DARCH_INTEL_MTL -I.' \
  -output policy_mtl
ocloc disasm -file policy_mtl_mtl.bin -dump dump_mtl -device mtl
grep -nEi 'fence|load|store' dump_mtl/.text.*.asm
cd - >/dev/null
```

Repeat with the new target acronym and architecture macro. For current
MTL/ARL, require `fence.ugm.evict.tile` followed by
`fence.ugm.flushl3.tile`, and `fence.ugm.invalidate.tile` on the read path.
For LNL, require `fence.ugm.evict.sysrel` and the same tile invalidation.
Verify that both 32-bit control and 64-bit data-bypass operations retain their
uncached L1/L3 descriptors. A control `mem_fence` may order a strong token but
must not acquire an EVICT, INVALIDATE, CLEAN, DISCARD, or FLUSHL3 cache
operation. Require candidate stores to precede the unfenced writer-issued
operation in final ISA, and require the CPU-to-GPU ready token to depend on the
completed prime reduction. Verify candidate fence completion dependencies
rather than checking only for a fence mnemonic. Keep the final assembly and
compiler/package versions as onboarding evidence; the live correctness run is
still required.

For RPL/ADL-S, do not include generated `gpu.cl`; it contains helpers for
features such as FP64 that this device does not advertise. Compile the minimal
source exactly as the runtime does:

```bash
ocloc compile -file kernel.cl -device adl-s \
  -options '-D__UMSH_GPU_INTEL -DARCH_INTEL_RPL -I. -cl-std=CL2.0' \
  -output policy_rpl_atomic
ocloc disasm -file policy_rpl_atomic_adls.bin \
  -dump dump_rpl_atomic -device adl-s
grep -nEi 'atomic|fence' dump_rpl_atomic/.text.control_live_probe.asm
```

The current offline evidence lowers the control operations to 32-bit A64
atomic messages and synchronized global fences. That proves compilation only;
the live probe remains authoritative for CPU/GPU visibility.

### 2. Build and validate backing

From the repository root, build the executable in the userspace-only tree and
verify the exact-KDIR module loaded in the earlier step. Do not rebuild or
replace `uc_mem` from the userspace tree:

```bash
cmake --build build-i915-release \
  --target correctness_intel_policy_transfer -j

uc_ko=$PWD/build-policy-modules/external/module_uc_mem/uc_mem.ko
test -f "$uc_ko"
test -c /dev/uc_mem
test "$(cat /sys/module/uc_mem/refcnt)" = 0
test "$(cat /sys/module/uc_mem/srcversion)" = \
  "$(modinfo -F srcversion "$uc_ko")"

cd build-i915-release/examples/correctness_tests/intel/policy_transfer

./correctness_intel_policy_transfer \
  --direction=cpu_to_gpu \
  --write_type=Normal \
  --read_type=Bypass \
  --cpu_cache=Uncached \
  --rounds=100
```

This is an anchor for backing/control bring-up, not a correctness baseline for
other policies. `SKIP_BACKING` is not uniquely an import failure: its reason
and `dmesg` may identify missing `/dev/uc_mem`, permissions, CPA/PAT failure,
order-9 physical allocation fragmentation, or Xe/i915 userptr import. A timeout
is a control-progress problem. None of these says the selected data policy is
incorrect.

Repeat in the other direction and cross a 2 MiB module chunk boundary:

```bash
./correctness_intel_policy_transfer \
  --direction=gpu_to_cpu \
  --write_type=Bypass \
  --read_type=Normal \
  --cpu_cache=Uncached \
  --bytes=3145728 \
  --rounds=20
```

For i915, the ordinary-page VMA is compatible with its GUP userptr path, but
the kernel needs `CONFIG_MMU_NOTIFIER` and the platform must meet i915's
page-alignment, non-zero/GTT-size, and snoop/LLC requirements. The tool's
allocation shape satisfies its alignment and size constraints. The Linux 6.16
folio path has been exercised on an Arrow Lake i915 device, including a 3 MiB
payload spanning two 2 MiB allocation chunks. The module also contains a
page-API compatibility branch for Linux 5.15-5.17; that branch still needs an
independent runtime validation.

A WB result on i915 is still useful: it proves that the runtime imported the
ordinary anonymous-page userptr backing. It does not prove that the UC-minus
VMA, CPA/PAT changes, module lifetime, or i915's UC snoop behavior work.

### 3. Establish control stability

Run several fresh processes for each anchor cell. Use multiple seeds and
sizes such as 8 B, 4 KiB, 64 KiB, 1 MiB, 3 MiB, and 32 MiB. Require completed
handshakes and inspect `dmesg` for Xe/i915 VM bind, HMM/GUP, CPA, or PAT
errors. After each process, `lsmod` should eventually show `uc_mem` with use
count zero.

Runtime grows approximately with payload bytes times rounds times snapshot
attempts. For initial large-payload bring-up, start with `--rounds=1` and a
larger phase budget such as `--timeout_ms=10000`. If that exact case passes,
increase rounds to exercise repeated transfers in one persistent kernel. If it
completes as mismatch, repeat fresh processes with other seeds; the built-in
outer attempts already provide the default 4/8/16/32 growing retry evidence. An
`ERROR_HUNG` that becomes exact after increasing only the timeout is timing
convergence, not a policy failure.

For the first reportable 64 KiB matrix, use at least three fresh processes per
cell with different seeds. A useful default is `--rounds=20 --attempts=4
--confirm_failures=4 --timeout_ms=10000 --max_read_attempts=4`. This yields
post-issue snapshot budgets of 4/8/16/32 and prevents a transient mismatch in
one process from becoming a policy verdict. For a 3 MiB cross-chunk anchor,
start at one round, then use five rounds with `--timeout_ms=30000` and
`--gpu_spin_iterations=8000000`.

For payloads below 64 KiB, confirm that `bytes` retains the requested size and
`backing_bytes` reports the larger import allocation. A small-payload result is
therefore still a small transfer test; the padding is never part of the
comparison.

All four shared-USM capability bits are printed independently. Only access is a
semantic gate; atomic access and the two concurrent bits are advisory. The
deprecated `--allow_unsupported_concurrent` flag is accepted but does not
change execution.

Each padded control flag has one publisher. CPU operations use lock-free
32-bit `atomic_ref` plus cache-line-local flush/refresh. LNL/ARL/MTL GPU
operations use 32-bit LSC L1UC/L3UC load/store; strong tokens add a
global-memory `mem_fence`, while weak tokens omit it. RPL GPU operations are
CL2.0 all-SVM system-scope atomics, using acquire/release for strong tokens and
relaxed ordering for weak tokens.
The CPU marker's `clflushopt` has no following fence and is ordered only with
the marker's own line, so it cannot publish candidate data on other lines. The
verdict writes outcome weakly, then publishes epoch strongly rather than
requiring a 64-bit cross-device token.

### 4. Run the WB policy matrix

Failures are expected observations, so a matrix runner must continue after a
non-zero data-failure exit code:

```bash
for write in Normal FlushFine; do
  for read in Normal Bypass InvalThread; do
    ./correctness_intel_policy_transfer \
      --direction=cpu_to_gpu \
      --write_type="$write" \
      --read_type="$read" \
      --cpu_cache=WriteBack \
      --rounds=100
  done
done

for write in Normal Bypass FlushThread; do
  for read in Normal InvalFine; do
    ./correctness_intel_policy_transfer \
      --direction=gpu_to_cpu \
      --write_type="$write" \
      --read_type="$read" \
      --cpu_cache=WriteBack \
      --rounds=100
  done
done
```

Add coarse CPU policies only after `/dev/wbinvd_dev` is loaded and writable.
The checked-in `wbinvd_mod` implementation uses the kernel's exported
`wbinvd_on_all_cpus()`, propagates helper errors to the device write, and pins
its module while an fd is open. Because the device is mode `0666` and each
write disrupts all CPU caches, load it only for the coarse-test window. Before
ordinary `rmmod`, require refcount zero and no output from
`sudo fuser /dev/wbinvd_dev`; never force-unload it. Run the matrix over several
sizes and seeds. Keep the complete `ATTEMPT` and `RESULT` records; do not
collapse timeout and mismatch into one boolean.

### 5. Accept a device result

A cell is ready to report when all of the following hold:

- The backing imports without kernel warnings and survives multi-chunk sizes.
- The separate coherent shared-USM control mailbox completes repeatedly in
  both directions without timeouts, using LSC UC on LNL/ARL/MTL or the
  all-SVM-devices system-scope atomic variant on RPL.
- A success is an exact full-buffer snapshot observed before final `ack`.
  `writer_issued_observed` may be `no` when the complete exact snapshot wins the
  race with the deliberately weak marker; `post_issue_attempts=0` records that
  case explicitly.
- A failure reaches `FAIL_STABLE` through the configured number of completed
  consecutive tail attempts with an identical classification, completed/fail
  round, bad/old count, and first-bad signature after every configured retry
  budget has run.
- `stale`, `torn`, and `corrupt` evidence, size, seed, rounds, driver, caps,
  and the exact policy names are retained with the result.
- Every process releases its GPU/GUP pins, both test modules unload without
  force, and the kernel log has no i915 hang/reset/fault, IOMMU/DMAR fault,
  GUP/PAT warning, BUG, warning, or oops attributable to the run.

If a later outer attempt succeeds, that exact observation takes precedence;
do not preserve the earlier mismatch as a failure. Always classify a later
outer-attempt success as `PASS_CONVERGED`; a first-attempt success is also
converged if any round needed more than one post-issue snapshot. If no attempt
completes, report `INCONCLUSIVE_TIMEOUT` and fix control/backing or increase
the bounded budgets before drawing a data-policy conclusion.

## Design and implementation references

- Intel IGC 2.18.5: [LSC fence semantics](https://github.com/intel/intel-graphics-compiler/blob/bd67908e0b06013e83ee02c9f3ff10cf976ed96a/documentation/visa/instructions/LSC_FENCE.md#L57-L86), [acquire/release selection](https://github.com/intel/intel-graphics-compiler/blob/bd67908e0b06013e83ee02c9f3ff10cf976ed96a/IGC/BiFModule/Implementation/barrier.cl#L100-L129), [evict-to-memory lowering](https://github.com/intel/intel-graphics-compiler/blob/bd67908e0b06013e83ee02c9f3ff10cf976ed96a/IGC/Compiler/Optimizer/OpenCLPasses/LSCFuncs/LSCFuncsResolution.cpp#L1329-L1362), and [final single-tile scope rewrite](https://github.com/intel/intel-graphics-compiler/blob/bd67908e0b06013e83ee02c9f3ff10cf976ed96a/IGC/Compiler/CISACodeGen/EmitVISAPass.cpp#L22203-L22212)
- Intel device identity: [OpenCL device-ID query](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_device_attribute_query.html) and [compute-runtime 25.35.35096.9 device table](https://github.com/intel/compute-runtime/blob/06099fa8b4da8281809931ebdc08c634621e3203/shared/source/dll/devices/devices_base.inl)
- Compute Runtime debug-option injection: [OpenCL internal options](https://github.com/intel/compute-runtime/blob/06099fa8b4da8281809931ebdc08c634621e3203/opencl/source/program/build.cpp#L94-L99), [debug-key variables](https://github.com/intel/compute-runtime/blob/06099fa8b4da8281809931ebdc08c634621e3203/shared/source/debug_settings/debug_variables_base.inl#L97-L98), [Linux environment enable](https://github.com/intel/compute-runtime/blob/06099fa8b4da8281809931ebdc08c634621e3203/shared/source/debug_settings/linux/debug_variables_helper.cpp#L14-L17), and [OpenCL environment prefix](https://github.com/intel/compute-runtime/blob/06099fa8b4da8281809931ebdc08c634621e3203/opencl/source/helpers/api_specific_config_ocl.cpp#L73-L75)
- Linux userptr requirements: [GUP VMA rejection](https://github.com/torvalds/linux/blob/73e3f0710014fe6d4ed98cfc02292f6121db7558/mm/gup.c#L1200-L1208), [HMM VMA rejection](https://github.com/torvalds/linux/blob/73e3f0710014fe6d4ed98cfc02292f6121db7558/mm/hmm.c#L591-L619), [Xe userptr](https://github.com/torvalds/linux/blob/73e3f0710014fe6d4ed98cfc02292f6121db7558/drivers/gpu/drm/xe/xe_userptr.c#L60-L82), and [i915 userptr](https://github.com/torvalds/linux/blob/73e3f0710014fe6d4ed98cfc02292f6121db7558/drivers/gpu/drm/i915/gem/i915_gem_userptr.c#L250-L275)
- Why dma-buf is staged-only here: [OpenCL external-memory ownership](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clEnqueueReleaseExternalMemObjectsKHR.html) and [Linux dma-buf CPU synchronization](https://github.com/torvalds/linux/blob/73e3f0710014fe6d4ed98cfc02292f6121db7558/drivers/dma-buf/dma-buf.c#L1437-L1450)
