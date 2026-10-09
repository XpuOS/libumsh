# gpu_access_spark

Spark/GB10 CUDA external host mapping latency sweep.

This benchmark measures GPU read and GPU write latency over a
`cudaHostAllocMapped | cudaHostAllocWriteCombined` buffer while forcing the
target GPU PTEs through the patched `nvidia_uvm` external mapping controls:

- `SYS_COH` / `SYS_NONCOH`
- `cached` / `uncached`

The output has eight series:

- `read, coh, cached`
- `read, coh, uncached`
- `read, noncoh, cached`
- `read, noncoh, uncached`
- `write, coh, cached`
- `write, coh, uncached`
- `write, noncoh, cached`
- `write, noncoh, uncached`

## Size Sweep

The sweep matches the CUDA `gpu_read` / `gpu_write` benchmarks:

```cpp
{
    { 64, 10000 },
    { 256, 10000 },
    { 1 * KB, 10000 },
    { 4 * KB, 10000 },
    { 64 * KB, 10000 },
    { 1 * MB, 1000 },
    { 4 * MB, 1000 },
    { 64 * MB, 100 },
    { 256 * MB, 100 },
    { 1 * GB, 10 },
}
```

For each size and access type, the benchmark warms up first, then records the
CUDA-event duration of the measured launch loop. Use `avg_ms` from
`summary.csv` as the latency axis.

Before timed cases, the binary performs two untimed, exact whole-buffer payload
checks. The CPU writes a deterministic payload that a GPU verifier checks, then
the GPU writes a different payload that the CPU checks. Directional lines report
the mismatch count and first mismatch; the aggregate machine-readable result is
`PAYLOAD_VERIFY=PASS` or `PAYLOAD_VERIFY=FAIL`. Any CUDA or payload-validation
failure exits nonzero.

This payload check is benchmark sanity under CUDA kernel/stream completion. A
completion boundary can add visibility effects, so it does not replace the
persistent-kernel correctness test and is not evidence that a cache policy is
correct inside a running kernel.

## Build

```bash
cmake --build <build_dir> --target benchmark_cuda_gpu_access_spark
```

## UVM Module

The runner requires the patched `nvidia_uvm` module to expose:

- `uvm_debug_external_map`
- `uvm_external_override_length`
- `uvm_external_override_page_size`
- `uvm_external_override_va_start`
- `uvm_external_override_va_size`
- `uvm_external_override_cached`
- `uvm_external_override_aperture`
- `uvm_external_override_host_start`
- `uvm_external_override_host_size`
- `uvm_external_override_host_length`

Check the currently loaded module:

```bash
./check_kernel_module.sh
```

If needed, reload a custom module with:

```bash
./run_gpu_access_spark_matrix.sh \
  --reload-uvm \
  --uvm-module /path/to/patched/nvidia-uvm.ko \
  --binary <build_dir>/examples/benchmarks/cuda/gpu_access_spark/benchmark_cuda_gpu_access_spark
```

`--reload-uvm` is deliberately conservative. Before unloading anything, the
runner records the original `/proc/modules` state, installed module path and
SHA-256, loaded/file `srcversion`, and every exported module parameter. It only
switches an already loaded module when it is `Live`, has reference count zero,
and its loaded identity matches the recoverable on-disk module. Its EXIT trap
unloads the test module, reloads that exact original path with the captured
parameters, and verifies the restored identity and values. If those
preconditions cannot be established, automatic reload is refused; perform the
module setup and restoration externally and run without `--reload-uvm`.

## Run

```bash
./run_gpu_access_spark_matrix.sh \
  --binary <build_dir>/examples/benchmarks/cuda/gpu_access_spark/benchmark_cuda_gpu_access_spark
```

Results are written under:

```text
results/<timestamp>_gpu_access_spark_matrix/
```

Important files:

- `summary.csv`: combined data for all eight series
- `gpu_access_spark_latency.png`: read/write latency plot generated from `summary.csv`
- `*_raw.csv`: raw read/write rows for one mapping config
- `*.verify.txt`: dmesg-based exact PTE override validation (`PTE_VERIFY`)
- `*.dmesg.txt`: marker-bounded UVM logs

The runner sets the UVM override while the benchmark is paused before
`cudaHostAlloc`, because Spark maps this 1 GiB external range during
allocation. It then validates that the applied PTE records match the returned
`host_ptr` allocation VA and cover the whole 1 GiB buffer. A case is accepted
only when this independent `PTE_VERIFY` evidence and the binary's
`PAYLOAD_VERIFY` evidence both pass.

You can regenerate the plot with:

```bash
./plot_gpu_access_spark.py results/<timestamp>_gpu_access_spark_matrix/summary.csv \
  --out results/<timestamp>_gpu_access_spark_matrix/gpu_access_spark_latency.png
```

## Host-memory L2 pointer chase

This directory also contains `benchmark_cuda_gpu_host_l2`, a dependent-load
pointer-chasing test for comparing the GPU L2 behavior of pageable, CUDA-
allocated pinned, and application-allocated then CUDA-registered host memory.

Build and run it with:

```bash
cmake --build <build_dir> --target benchmark_cuda_gpu_host_l2
<build_dir>/examples/benchmarks/cuda/gpu_access_spark/benchmark_cuda_gpu_host_l2 \
  --csv_out=host_l2.csv
./plot_gpu_host_l2.py host_l2.csv --out host_l2.png
```

The three modes deliberately differ only in how the host buffer is declared:

| mode | allocation and declaration |
| --- | --- |
| `pageable` | application `mmap`; no CUDA allocation or registration API is called for the buffer |
| `pinned` | `cudaMallocHost` |
| `registered` | application `mmap`, followed by `cudaHostRegisterMapped` |

Pageable mode is accepted only when both `pageableMemoryAccess` and
`pageableMemoryAccessUsesHostPageTables` are reported. It passes the original
application pointer to the kernel and never silently registers it.

One GPU thread follows a randomized, data-dependent cycle with one node per
32-byte L2 sector. The load is `ld.global.cg.u32`: L1 is bypassed and the load
is eligible for L2 caching. Each sample performs an untimed full traversal,
then times complete traversals with both `clock64()` and `%globaltimer`.
The default working-set sweep is centered on `cudaDeviceProp::l2CacheSize`,
from small cache-resident sets through 4x L2. A latency rise around the reported
capacity is the pointer-chasing evidence that the mapping is using L2.

On platforms where `pageableMemoryAccessUsesHostPageTables` is true, CUDA 13
documents that `cudaMallocHost` may not physically page-lock its allocation and
that `cudaHostRegister` may only populate pages. Therefore the mode labels state
the API used; they must not be interpreted as proof of physical page locking on
Spark.
