# Standalone benchmarks

Build with `UMSH_BUILD_EXAMPLES=ON` using the [Intel](intel.md) or
[NVIDIA](nvidia.md) guide. Benchmarks measure binding, CPU/GPU access,
contention, and SSD loading. Run correctness checks before interpreting
performance for a new binding or policy implementation.

## Page-system prerequisites

Benchmarks that compare page types run a preflight before creating their CSV.
For these tests, both global THP `enabled` and `defrag` must select `madvise`,
and the PMD THP size must be 2 MiB. Explicit HugeTLB tests need a free pool of
2 MiB pages. The configured size matrix determines the required pool:

| Benchmark | Intel HugeTLB peak | CUDA HugeTLB peak | THP setup |
| --- | ---: | ---: | --- |
| Bind | 2048 pages | 1280 pages | Required |
| CPU read/write | 512 pages | 512 pages | Required |
| GPU read/write | None | None | Required |
| GPU contention | None | None | Not required |
| SSD load | None | None | Required |

These are logical peaks; delayed release and other users may require more
headroom. Check the actual `HugePages_Free - HugePages_Rsvd` value rather than
the requested reservation. Do not substitute a different page type when the
preflight fails.

Inspect the settings first:

```bash
grep -E 'HugePages_(Total|Free|Rsvd)|Hugepagesize' /proc/meminfo
cat /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/defrag
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
```

If changes are needed, save the original values, use `sudo sysctl -w
vm.nr_hugepages=N` for the selected pool, and write `madvise` to the THP
`enabled` and `defrag` files. These are host-wide settings. Restore the saved
values after all benchmark mappings and reservations have drained. A successful
THP policy preflight does not prove that every mapping was actually promoted;
inspect its backing separately when comparing page sizes.

## Select a benchmark

The following works for either backend after selecting `intel` or `cuda` and
one benchmark directory from the table:

```bash
bench_backend=intel
bench_name=gpu_read
bench_out="$(mktemp -d "$PWD/build-release/benchmark-results.XXXXXX")"
bench_bin="build-release/examples/benchmarks/${bench_backend}/${bench_name}/benchmark_${bench_backend}_${bench_name}"
"$bench_bin" --output="$bench_out/results.csv" \
  --log_dir="$bench_out/logs" --alsologtostderr=true
```

| Directory / executable suffix | Measures |
| --- | --- |
| `bind` | Memory allocation/import and page-table configuration |
| `cpu_read` | CPU read and cache-maintenance variants |
| `cpu_write` | CPU write and cache-maintenance variants |
| `gpu_read` | GPU read implementations |
| `gpu_write` | GPU write implementations |
| `gpu_contention_read` | Contended GPU reads and supported cooperation scopes |

Most tools pin the CPU to core 1 by default. Pass `--core_id=N` to select an
available core. Keep clock/power modes and other workloads consistent across
comparisons, and inspect failed rows rather than treating them as zero cost.

Intel CPU tools default to WB/fine operations. After loading the corresponding
optional modules, add `--include_uncached=true` for UC-minus backing and
`--include_coarse=true` for all-CPU maintenance. Intel GPU tools accept
`--maintenance_scope=block`; Raptor does not implement the LSC contention path.

CUDA GPU read/write tools expose raw PTX cache/fence variants. A raw mode's
name does not make it a canonical read-bypass or write-then-flush operation.
Grid participation in contention tests also depends on the device's
cooperative-launch support and residency constraints.

## SSD loading

Use a dedicated new data-file path on the intended physical NVMe SSD. With
`--require_ssd=true`, the preflight rejects virtual block stacks, unsupported
mounts, missing device/link information, and failed direct I/O. A short smoke
run is:

```bash
: "${UMSH_NVME_DIR:?set UMSH_NVME_DIR to a dedicated directory on the NVMe filesystem}"
bench_backend=intel  # use cuda on an ARM64 NVIDIA system
bench_out="$(mktemp -d "$PWD/build-release/ssd-results.XXXXXX")"
"build-release/examples/benchmarks/${bench_backend}/ssd_load/benchmark_${bench_backend}_ssd_load" \
  --temp_file="${UMSH_NVME_DIR}/umsh-ssd-smoke.dat" \
  --storage_metadata="$bench_out/storage.json" \
  --require_ssd=true --cache_flush_method=fadvise \
  --max_size=512 --iterations_override=1 \
  --output="$bench_out/results.csv" --log_dir="$bench_out/logs"
```

The directory must exist. The binary creates an absent file exclusively and
does not overwrite an existing file by default. To rerun with a file owned by
the benchmark, use `--reuse_existing=true`; its size must match exactly.
For the full size sweep, omit `--max_size` and `--iterations_override` and use
a separate file sized for that sweep.

The `Direct`, `Mmap`, and `Copy` rows represent direct I/O, mmap-plus-copy,
and buffered-read/copy paths. Inspect the final storage JSON and payload
verification alongside the CSV. In particular, the standalone binary can
accept an exact-size sparse file when reusing it; check
`test_file.fully_allocated` before comparing storage performance.
`fadvise` is advisory and does not prove that every cache was cold. The
alternative `drop_caches` mode is privileged and affects the whole host.

## Optional attribute benchmarks

The CUDA `cpu_read_ext` and `cpu_write_ext` tools use
[arm64_attr_mmap](../external/module_arm64_attr_mmap/README.md) and require
privileged attribute configuration. Their support differs from stock CUDA
allocations.

On Spark, the experimental [GPU access](../examples/benchmarks/cuda/gpu_access_spark/README.md)
and [bandwidth](../examples/benchmarks/cuda/gpu_bandwidth_ext/README.md) tools use
the patched [UVM overlay](../external/module_nvidia_uvm/README.md). Follow their
guarded module workflow. The host-memory L2 pointer-chase tool in the GPU
access directory also supports stock runtime mappings.
