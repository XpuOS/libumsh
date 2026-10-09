# NVIDIA CUDA backend

The CUDA backend targets native ARM64 UMA systems: Jetson AGX Orin
(`ORIN`, `sm_87`) and DGX Spark/GB10 (`SPARK`, `sm_121`).
It is not a generic discrete-GPU backend. CMake rejects cross-compilation.

Stock runtime coherency resolves to `OneWayCC` on Orin and `TwoWayCC` on
Spark. Spark does not inherit Orin's default transfer plans.

## Prerequisites and build

Use ARM64 Linux with a working NVIDIA driver, a C++23 host compiler,
CMake 3.24+, Python 3, and a CUDA toolkit with native code-generation support
for the target architecture. Configure on the target machine:

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_TARGET_PLATFORM=AUTO \
  -DUMSH_BUILD_EXAMPLES=ON \
  -DUMSH_BUILD_KERNEL_MODULE=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
build-release/examples/custom/policy_probe/umsh_policy_probe
```

Adjust the CUDA path to the installed toolkit. Configuration should select
the CUDA backend and `ORIN` or `SPARK`. An explicit
`-DUMSH_TARGET_PLATFORM=SPARK` or `ORIN` can identify a native machine when
automatic detection is incomplete; it cannot override a known mismatch.

Examples fetch Abseil `20250814.1`. For an offline build, pass
`-DFETCHCONTENT_SOURCE_DIR_ABSL=/path/to/abseil-cpp` for that release.

The probe reports the effective mapping, coherency, and capability registry.
Inspect its `same_backing` and verification fields separately from
`BINDING status=PASS`.

## Correctness checks

Run the public control-operation test on Orin/Spark:

```bash
timeout 120s build-release/examples/correctness_tests/cuda/control/\
correctness_cuda_control 10000
```

The test exercises `acquire/release`, `lock/unlock`, and `wait/set`, including
mutual exclusion and payload publication. It requires system-scope atomics and
supported mapped control memory; see [control-plane contracts](control-plane.md).

For a short persistent-kernel data-policy matrix:

```bash
python3 examples/correctness_tests/run_policy_matrix.py \
  --backend cuda \
  --matrix-kind canonical \
  --binary "$PWD/build-release/examples/correctness_tests/cuda/policy_transfer/correctness_cuda_policy_transfer" \
  --output build/policy-results/cuda-4k.csv \
  --bytes 4096 --rounds 2 --seeds 0x6a09e667f3bcc909 \
  --case-timeout-seconds 120 --execute
```

The [matrix guide](../examples/correctness_tests/README.md) and
[CUDA protocol reference](../examples/correctness_tests/cuda/policy_transfer/README.md)
explain supported cells, raw PTX modes, skips, and bounded failures.
CUDA `.cv/.wt` and fence variants do not implement canonical bypass/flush
policies merely because of their instruction names.

## Optional ARM attribute helper

The stock build does not load helper modules. Explicit CPU page attributes
require [arm64_attr_mmap](../external/module_arm64_attr_mmap/README.md):

```bash
cmake -S . -B build-arm-modules \
  -DUMSH_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR=/lib/modules/$(uname -r)/build
cmake --build build-arm-modules --parallel \
  --target arm64_attr_mmap arm64_attr_mmap_test
```

Configuration ioctls require `CAP_SYS_ADMIN`. The 4 KiB `MIXEDMAP` path is
intended for CUDA registration; a CPU-only mapping test does not establish
GPU importability. See the module guide for the exact loading and test steps.

## Optional Spark UVM extension

The included [UVM overlay](../external/module_nvidia_uvm/README.md) supports
explicit GPU PTE cacheability and coherency on Spark. It requires NVIDIA
open-gpu-kernel-modules `590.48.01` at commit
`2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab`, matching userspace/GSP and
running-kernel headers. It is unsupported on Orin.

Use the module guide's build commands and guarded benchmark runners for
loading/restoring the module. Their global overrides require exclusive GPU
use. `SYS_NONCOH` corresponds to the implemented one-way coherency mode,
not to `NoCC`; `SYS_COH` supplies two-way coherency.

See [benchmarks](benchmarks.md) for ordinary performance tools, and
[platform extension](platform-extension.md) for bringing up another UMA system.
