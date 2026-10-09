# Intel backend

The Intel backend uses OpenCL unified shared memory. Native platform detection
recognizes Raptor Lake (`RAPTOR`), Arrow Lake (`ARROW`), Lunar Lake
(`LUNAR`), and Meteor Lake (`METEOR`). Individual policy support differs by
architecture; recognizing a processor does not make every operation available.

## Prerequisites and build

Use Linux, a C++23 compiler, CMake 3.24+, Python 3, OpenCL development headers,
and an Intel OpenCL runtime exposing `cl_intel_unified_shared_memory`.
On Ubuntu/Debian, the development and runtime packages include:

```bash
sudo apt install build-essential cmake ninja-build git python3 \
  ocl-icd-opencl-dev opencl-clhpp-headers intel-opencl-icd clinfo
clinfo -l
clinfo | grep -m1 cl_intel_unified_shared_memory
```

Verify the installed CMake/compiler versions, then build on the target:

```bash
cmake -S . -B build-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_TARGET_PLATFORM=AUTO \
  -DUMSH_BUILD_EXAMPLES=ON \
  -DUMSH_BUILD_KERNEL_MODULE=OFF
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
build-release/examples/custom/policy_probe/umsh_policy_probe
```

Configuration should report the Intel backend and the correct platform.
If an offline Abseil checkout is needed, pass
`-DFETCHCONTENT_SOURCE_DIR_ABSL=/path/to/abseil-cpp`; use release
`20250814.1`, matching [AddUmshTools.cmake](../cmake/AddUmshTools.cmake).

The binding probe's `PASS` reports successful binding and coherency resolution.
Inspect `same_backing` and `verification` separately. The probe does not
establish visibility during a running GPU kernel.

## Correctness checks

For Arrow/Lunar `wait/set`, run:

```bash
timeout 120s build-release/examples/correctness_tests/intel/control/\
correctness_intel_control 10000
```

This checks bounded waiting and bidirectional payload publication. The Intel
protocol is experimental and must be selected explicitly by an application.
Raptor has no supported default `wait/set` profile, and the Intel control
backend does not implement cross-device `acquire/release/lock/unlock`.
See the [control-plane guide](control-plane.md).

To characterize data policies with a persistent kernel:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend intel \
  --matrix-kind canonical \
  --binary "$PWD/build-release/examples/correctness_tests/intel/policy_transfer/correctness_intel_policy_transfer" \
  --output build/policy-results/intel-4k.csv \
  --bytes 4096 --rounds 2 --seeds 0x6a09e667f3bcc909 \
  --case-timeout-seconds 120 --execute
```

The matrix includes deliberately weak policies and unsupported coordinates,
so its rows do not all have to pass. Read the
[matrix contract](../examples/correctness_tests/README.md) and
[Intel protocol reference](../examples/correctness_tests/intel/policy_transfer/README.md)
before interpreting results. The test rejects compiler/debug injection
overrides that could change the requested GPU policy.

## Optional kernel modules

`uc_mem` supplies CPU UC-minus backing compatible with Intel userptr imports.
`wbinvd_mod` provides coarse all-CPU flush/invalidate operations. Build against
the running kernel:

```bash
cmake -S . -B build-intel-modules \
  -DUMSH_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR=/lib/modules/$(uname -r)/build
cmake --build build-intel-modules --parallel --target uc_mem wbinvd_mod
```

Follow the [UC module guide](../external/module_uc_mem/README.md) and
[wbinvd guide](../external/module_wbinvd/README.md) for loading, permissions,
and unloading after all mappings and GPU pins have been released.

## Performance and new platforms

The [benchmark guide](benchmarks.md) covers page-system prerequisites and
individual commands. Raptor does not support the LSC GPU-contention path.
`NoCC` backing cannot be inferred from a bypass instruction or a successful
coherent userptr import.

For a new CPU/GPU or driver combination, follow the
[platform extension guide](platform-extension.md). Rebuild on that machine;
do not reuse binaries compiled for another Intel architecture.
