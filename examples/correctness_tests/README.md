# Policy-transfer correctness matrix

`run_policy_matrix.py` provides separate canonical and raw matrix namespaces
for the Intel and CUDA persistent-kernel correctness tests. The default
`--matrix-kind=canonical` report contains only the paper taxonomy plus the
implementation registered under each policy. Unsupported cells remain in the
CSV, so a new platform does not need a pre-existing pass/fail baseline.

The data-plane taxonomy follows the paper:

| Stage | Canonical type | Taxonomy |
| --- | --- | --- |
| write | `Alone` | Write-Alone |
| write | `ThenFlush` | Write-then-Flush |
| write | `Bypass` | Write-Bypass |
| read | `Alone` | Read-Alone |
| read | `AfterInvalidate` | Read-after-Inval |
| read | `Bypass` | Read-Bypass |

`implementation_id` is independent of the canonical type. Multiple rows may
therefore share `ThenFlush` while selecting fine/coarse or thread/block
implementations. An unimplemented policy has an empty implementation ID and
`supported=0`; it is never replaced by another policy.

CUDA `.ca/.cg/.cv/.wt` and post-write device/system fences are available only
with `--matrix-kind=raw`. Raw rows carry
`result_scope=RAW_EXPERIMENTAL` and cannot enter the paper correctness
crosswalk or an application selector. In particular, `.cv/.wt` are not
canonical Bypass and a CUDA fence is not canonical ThenFlush.

## Generate a plan

Without `--execute`, the script writes the complete matrix but does not invoke
a binary. This is useful for inspecting the backend support map:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend cuda \
  --matrix-kind canonical \
  --output /tmp/cuda-policy-plan.csv
```

From an installed UMSH prefix, invoke the installed program directly instead:

```bash
umsh_run_policy_matrix \
  --backend cuda \
  --matrix-kind canonical \
  --output /tmp/cuda-policy-plan.csv
```

The execute-mode `--binary` can likewise name the installed
`correctness_cuda_policy_transfer` or
`correctness_intel_policy_transfer` when that prefix's `bin` directory is on
`PATH`.

Generate CUDA primitive characterization separately:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend cuda \
  --matrix-kind raw \
  --output /tmp/cuda-raw-plan.csv
```

Every row includes `matrix_kind`, `result_scope`, `implementation_id`, the
per-endpoint implementation IDs, `boundary=IntraKernel`, and the backend's
actual `control_protocol`. CUDA uses
`CoherentMappedSystemScopeAtomics_RelaxedWriterIssued`; Intel retains
`hybrid_host_flush_lsc_uc_atomic` on LNL/ARL/MTL and
`rpl_system_scope_atomic_host_line_flush` on RPL. An Intel plan without a
binary says `BuildDependent`; execute mode validates `build_gpu_arch` and
replaces it with the exact binary-reported protocol. Canonical and raw CSVs
must remain separate artifacts.

`gpu_coherency_requested` retains the CLI coordinate. `gpu_coherency` is the
effective canonical value and is blank in a plan-only RuntimeDefault row. A
data outcome must resolve it to `OneWayCC` or `TwoWayCC`. If initialization
fails before the backend can answer the query, a non-data `RESULT` may report
`Unresolved` and the CSV effective field remains blank.

Rows with `supported=0` retain the matrix coordinates and a `reason`, but
have empty `status` and `result` fields. A `supported=1` row can still produce a
runtime `SKIP_*`, for example when a GPU architecture gate rejects an Intel
instruction or CUDA cannot import an ARM attribute mapping. Static policy
support and device/backing availability are intentionally distinct.

Row counts are backend-specific because implementations are separate
coordinates and only genuinely registered implementations are expanded. The
independent bind axes are CPU mapping
(`WriteBack`, `WriteCombined`, `Uncached`), GPU PTE cacheability
(`RuntimeDefault`, `Cached`, `Uncached`), and GPU system aperture
(`RuntimeDefault`, `OneWayCC`, `TwoWayCC`, `NoCC`). On the validated Spark
extension, `OneWayCC` binds `SYS_NONCOH` and `TwoWayCC` binds `SYS_COH`.
`NoCC` is not implemented and remains blank. For a stock RuntimeDefault
request the binary queries the backend: Orin resolves to `OneWayCC`, while
Spark resolves to `TwoWayCC`.

Unsupported coordinates retain empty runtime result fields rather than being
aliased to another policy. Use the runner's final `supported=` count as the
authoritative count for the exact backend, matrix kind, and bind capability
selection.

Both correctness binaries resolve the requested canonical read and write
policies against the allocation's actual backing before starting the
persistent kernel. Their `RESULT` records contain the exact implementation IDs
returned by the resolver; the runner rejects a data outcome if either ID does
not match the matrix coordinate. Following Table 1, an ordinary CPU load/store
on an `Uncached` mapping remains canonical Read-/Write-Alone; UC is a binding
axis, not a Bypass implementation. The same backend-specific
`intel.cpu.{read,write}.alone` or `cuda.cpu.{read,write}.alone` implementation
ID is therefore resolved on both WB and UC backings. CPU Read-/Write-Bypass
requires a real DMA implementation. None is registered today, so those
taxonomy cells remain present but unsupported with empty implementation IDs.

The current correctness kernels use one work-item. `Block` maintenance rows
remain unsupported with reason
`block_correctness_requires_multi_work_item_harness`; a single-work-item
observation cannot establish block participation semantics. Those cells stay
blank until a dedicated multi-work-item protocol is added.

## Execute a matrix

CUDA uses the normal `CudaCore` registered mapping for WB cells and
`AttrMmap` for UC cells. `RuntimeDefault` remains the request coordinate, while
the backend query records its effective OneWayCC/TwoWayCC value:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend cuda \
  --matrix-kind canonical \
  --binary build-release/examples/correctness_tests/cuda/policy_transfer/correctness_cuda_policy_transfer \
  --output results/cuda-policy.csv \
  --seeds 0x6a09e667f3bcc909,0xbb67ae8584caa73b,0x3c6ef372fe94f82b \
  --bytes 65536 \
  --rounds 20 \
  --case-timeout-seconds 300 \
  --execute
```

On Spark with the separately built and loaded patched UVM module, enable the
explicit UMSH bind extension as root:

```bash
sudo python3 examples/correctness_tests/run_policy_matrix.py \
  --backend cuda \
  --matrix-kind canonical \
  --binary build-release/examples/correctness_tests/cuda/policy_transfer/correctness_cuda_policy_transfer \
  --output results/spark-patched-policy.csv \
  --seeds 0x6a09e667f3bcc909 0xbb67ae8584caa73b 0x3c6ef372fe94f82b \
  --bytes 65536 \
  --rounds 20 \
  --case-timeout-seconds 300 \
  --cuda-patched-uvm \
  --execute
```

This route calls the single UMSH `bind(size, BindOptions)` interface with an
explicit `GpuCachePolicy`. `WriteBack` or CUDA `WriteCombined` is combined with
`Cached`/`Uncached` and one-way/two-way CC. True CPU UC ExternalHost backing
and true no-CC are not implemented and remain blank. Here `WriteBack` means
the CPU mapping returned by ordinary `cudaHostAllocMapped`; it records the
runtime's default CPU mapping rather than independently rewriting CPU page
attributes. `WriteCombined` requests `cudaHostAllocWriteCombined` and is not
aliased to UC.

The explicit PTE-policy path is currently gated to integrated GB10
(`sm_121`). Its UVM sysfs controls are global and the patched module does not
yet filter them by process or `mm`. Run it only with exclusive use of the GPU
and no other CUDA process. The advisory `flock` serializes cooperating UMSH
processes, but it cannot protect an unrelated CUDA allocation made during the
short pre-allocation override window.

Intel keeps the existing coherent userptr interface and explicitly leaves the
reported concurrent-USM capability bits advisory:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend intel \
  --matrix-kind canonical \
  --binary build-release/examples/correctness_tests/intel/policy_transfer/correctness_intel_policy_transfer \
  --output results/intel-policy.csv \
  --bytes 65536 \
  --rounds 20 \
  --execute
```

Use repeated `--extra-arg=...` options to adjust convergence budgets without
changing the common matrix schema, for example:

```bash
--extra-arg=--timeout_ms=2000 \
--extra-arg=--max_read_attempts=128 \
--extra-arg=--attempts=8 \
--extra-arg=--confirm_failures=3
```

This confirmation profile grows the final snapshot budget to 16384. It is
deliberately expensive and should be applied to inconclusive cells and to
failure candidates selected for confirmation, then repeated in fresh
processes. For large regions, scaling snapshots and backoff can grow work
faster than the bounded handshake deadline. Use a fixed large-region profile
instead:

```bash
--extra-arg=--timeout_ms=60000 \
--extra-arg=--timeout_scale=1 \
--extra-arg=--max_read_attempts=128 \
--extra-arg=--attempts=8 \
--extra-arg=--confirm_failures=3
```

A `FAIL_STABLE` is always qualified by the recorded finite budgets; it is not
a claim that no larger wait could ever succeed. Every mismatch attempt must
still satisfy `mismatch_round == completed_rounds`, but the round number is not
part of the stability signature: scheduling may move a repeatable stale read
from one transfer to the next. Classification, bad/old word counts, and the
first bad index must remain stable, and any attempt that completes all rounds
still takes precedence as `PASS_CONVERGED`.

Use the `cell` values from the original CSV to limit a confirmation run while
preserving the complete matrix and its stable coordinate numbering. Pass the
same backend, matrix kind, and seed list as the original run:

```bash
--cell=0014 --cell=0077 --cell=1201 \
--extra-arg=--timeout_ms=2000 \
--extra-arg=--max_read_attempts=128 \
--extra-arg=--attempts=8 \
--extra-arg=--confirm_failures=3
```

Unselected supported rows remain in the CSV with `executed=0` and
`reason=not_selected_by_cell_filter`. An out-of-range or duplicate cell is a
command-line error rather than a silently empty confirmation run.

The runner records exit `0` (observed success), exit `1` (stable data failure),
and exit `2` (skip) and continues with the next cell. Exit `3`, a signal,
missing `RESULT`, or a launch failure is also recorded and the remaining cells
still run, but the runner returns nonzero after the matrix completes. Every
executed cell has a raw combined stdout/stderr log in the directory beside the
CSV. The CSV is flushed after each row so completed observations survive an
interrupted long run.

`--case-timeout-seconds` is an outer process limit in addition to the binary's
bounded protocol timeouts. An outer timeout is `RUNNER_TIMEOUT` and has unknown
transfer status; it is never promoted to a data mismatch.

For exit 0/1 data outcomes, the runner also verifies that the backend binary
reports the requested matrix kind, result scope, canonical/raw types, exact
implementation IDs, boundary, control protocol, applicable mapping attributes,
size, rounds, seed, and
`verdict_scope=persistent_kernel_before_ack`. Success must complete every
round. Stable failure must report a writer-issued observation and at least one
complete post-issue snapshot. A success must report zero bad words and be
ineligible for failure; a failure must report at least one bad word and be
explicitly eligible. Exit 2/3 must report an unknown transfer with a matching
skip/inconclusive or error status. A mismatch is
`ERROR_RESULT_CONTRACT`; it cannot enter the correctness dataset, and the CSV
never trusts a non-data exit's self-reported transfer value.

Every `RESULT`, including an early skip or configuration error, carries the
requested matrix identity fields. `PASS_IMMEDIATE` is reserved for a first
outer-attempt success in which no round needs more than one post-issue full
snapshot; any later-attempt success or snapshot retry is `PASS_CONVERGED`.
`mismatch_round` is zero-based, and `completed_rounds` excludes that failed
round. A previous-epoch prime mismatch is `INCONCLUSIVE_PRIME`, not a transfer
failure.

The strict contract also checks the raw `ATTEMPT` sequence. An immediate pass
must be the first outer attempt. A stable failure must run every configured
attempt and end in the required number of consecutive, identical mismatch
signatures; its final signature must match `RESULT`.

Patched-UVM cells have an additional kernel-log contract. Every override in
the per-cell marker window must belong to the exact `RESULT mapping_device`
alias and whole backing range; an override of any other device VA rejects the
cell. `mapping_host` is the host pointer reported by the program, not a second
driver-correlated address. The
runner verifies complete range coverage, requested and decoded cacheability,
`SYS_COH`/`SYS_NONCOH`, page-size consistency, and absence of NVIDIA Xid,
GMMU/SMMU/IOMMU, warning, BUG, and oops faults. A payload verdict without this
driver evidence is `ERROR_RESULT_CONTRACT`, not a correctness result.

Each adaptive outer attempt uses a different 4 KiB-aligned payload slot in
the same verified ExternalHost mapping. This prevents a failed attempt's stale
GPU or CPU line from making the next attempt fail during previous-epoch prime.
`mapping_slot_stride`, `mapping_slots`, and the 2 MiB-rounded whole mapping are
reported and checked by the runner.

Use `post_issue_attempts`, not `read_attempts`, for cross-backend convergence
comparisons. The former has the same definition on both backends: complete
snapshots that count after the weak writer-issued marker, aggregated as the
maximum across successful rounds. `read_attempts` is a backend-local
scheduling diagnostic: CUDA also includes pre-marker snapshots, while Intel
reports post-marker reads. This difference does not enter success or failure
eligibility.

## Onboard a new device

1. Record the CPU architecture, GPU model and compute architecture, integrated
   versus discrete topology, kernel, driver, runtime/compiler, and exact kernel
   header path. Do not replace a driver merely to obtain a matrix result.
2. Build with optional kernel modules disabled and run a small WB/default-mapping
   cell. This establishes that the UMSH allocation/import path and the separate
   control plane make progress; it is not a correctness baseline for other
   cells.
3. Bring up any optional UC backing independently. Run its CPU mapping test,
   confirm the module vermagic matches the running kernel, then test GPU import.
   A failed import is `SKIP_BACKING`, not a failed transfer.
4. Inspect the final device binary. For CUDA, retain `cuobjdump` evidence for
   the requested `.ca/.cg/.cv/.wt` operations and fences. For Intel, retain the
   IGC/ISA evidence described by the Intel backend README. Source-level policy
   names alone are insufficient.
5. Generate the complete CSV plan, then execute supported cells with several
   seeds, payload sizes, and fresh processes. Keep unsupported rows in the CSV.
   Increase timing and retry budgets when a mismatch has not converged.
6. Save every raw log, the final CSV, device inventory, module hashes, ISA
   excerpts, and kernel-log delta. Only exact observations or stable completed
   mismatches are reportable data outcomes.

For a patched NVIDIA backend, add two gates before step 5: verify the exact
module build/source hashes and check all expected sysfs parameters, then run
one explicit bind smoke cell and require exact device-alias driver evidence. Run
the full matrix only after that smoke passes. The machine must have no other
CUDA workload throughout each explicit allocation window because the current
kernel extension has no process/`mm` selector. Restore the stock `nvidia_uvm`
with an ordinary unload/reload after confirming zero users; never force-unload
it.

Hardware-reported concurrent-access capability bits are inventory, not a gate
for these tests. The Intel runner passes its explicit advisory override. The
protocol also avoids cross-device read-modify-write atomics; each control word
has one writer.

On Jetson AGX Orin, characterize the paper's L1-disabled CUDA setting with raw
`LdCg`; do not relabel that result as canonical Read-Bypass. Neither `.cv` nor
`.wt` is a complete GPU-cache bypass, and no undocumented GPU
flush/invalidate cell is synthesized. On DGX Spark, raw `LdCa`/`LdGlobal`
versus `LdCg` can characterize the reported L2-only coherence boundary. These
raw comparisons stay outside the canonical claim set. The stock
runtime-default mapping is testable.
With the separately validated patched UVM, test `Cached`/`Uncached` crossed
with one-way `SYS_NONCOH` and two-way `SYS_COH`; keep true no-CC blank.

## Interpret results

An exact full-buffer observation in any converging attempt proves that the
tested write-to-read transfer occurred. A stable mismatch requires completed
handshakes across the test's adaptive attempts. All configured budgets are run
before failure is fixed, so a later exact observation takes precedence over
earlier mismatches. A timeout, failed backing import, or unsupported
cache-maintenance path remains inconclusive. Repeat reportable cells in fresh
processes with several seeds and payload sizes. Confirm important failure
candidates with a wider snapshot/attempt profile; increasing a timeout alone
does not create a data failure.

The persistent protocol validates data while the GPU kernel is active and uses
a separate default-coherent control allocation. Do not convert
kernel-completion observations into a baseline: task completion can perform
cache maintenance and hide the policy being tested.
