# Vendored NVIDIA UVM Overlay

This directory contains the Spark/GB10 experimental `nvidia_uvm` overlay used
by UMSH. The five overlay files and the build/check scripts are vendored from
the former `module_nvidia_uvm` repository at commit
`ed925fac86084a43ba9291fe84ef71dc8d078994`. No private overlay checkout is
needed.

The overlay is not a standalone NVIDIA driver. It replaces five files in a
complete, local NVIDIA open-gpu-kernel-modules checkout and builds
`nvidia.ko` plus `nvidia-uvm.ko` in a copied work tree. Only the patched
`nvidia-uvm.ko` is exported.

This extension is validated only for DGX Spark/GB10. It is unsupported on
Jetson AGX Orin and is not needed for the stock userspace library.

## License

The five files under `overlay/kernel-open/nvidia-uvm/`, including the UMSH
modifications and added header, are licensed under [MIT](../../LICENSES/MIT.txt).
The four NVIDIA-derived C files retain their original NVIDIA copyright and
permission notices. The UMSH build/check scripts and documentation use
[Apache-2.0](../../LICENSE). These declarations do not replace the licenses
of the separately obtained NVIDIA driver source, userspace, or firmware.
See [Licensing](../../LICENSES.md) for the file scope and notices.

## Exact NVIDIA base

The build script accepts only the official NVIDIA open-gpu-kernel-modules
release below:

- release: `590.48.01`
- annotated tag: `590.48.01`
- peeled commit: `2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab`

The build host must provide Bash, Git, `rsync`, GNU Make, a matching C
toolchain, `modinfo` from `kmod`, and the exact running-kernel headers.

Prepare that checkout separately. The UMSH scripts do not clone, fetch, or
change it:

```bash
git clone https://github.com/NVIDIA/open-gpu-kernel-modules.git \
  /absolute/path/to/open-gpu-kernel-modules-590.48.01
git -C /absolute/path/to/open-gpu-kernel-modules-590.48.01 \
  checkout --detach 2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab
git -C /absolute/path/to/open-gpu-kernel-modules-590.48.01 status --short
```

The status output must be empty. `build_module.sh` verifies `version.mk`, the
peeled `HEAD` commit, the checkout root, and a clean work tree before copying
or building anything. After the build it also requires module version
`590.48.01`, running-kernel `vermagic`, and every patched override parameter.

The installed NVIDIA user-space driver and GSP firmware must be from the same
`590.48.01` release. The running kernel's exact build headers must be present,
and the resulting module's `vermagic` must match `uname -r`. Do not change the
installed driver merely to make this optional extension build.

## Top-level CMake build

On the Spark host, configure the optional target explicitly:

```bash
ogkm=/absolute/path/to/open-gpu-kernel-modules-590.48.01
cmake -S . -B build-spark-uvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_TARGET_PLATFORM=SPARK \
  -DUMSH_BUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DUMSH_BUILD_NVIDIA_UVM_MODULE=ON \
  -DNVIDIA_OGKM_SOURCE_DIR="${ogkm}"
cmake --build build-spark-uvm --parallel --target nvidia_uvm_ext
```

The output is
`build-spark-uvm/external/module_nvidia_uvm/out/nvidia-uvm.ko`. There is no
CMake load target: module replacement must use the guarded workflow below.

## Direct script build

The same deterministic build can be run without configuring UMSH:

```bash
./external/module_nvidia_uvm/scripts/build_module.sh \
  --ogkm-source /absolute/path/to/open-gpu-kernel-modules-590.48.01 \
  --build-dir /tmp/umsh-nvidia-uvm-build \
  --output-dir /tmp/umsh-nvidia-uvm-out

modinfo /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko |
  grep -E '^(version|srcversion|vermagic|signer):'
sha256sum /tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko
```

## Guarded load, check, and restore

Never force-unload `nvidia_uvm` or use an unguarded load helper. Reserve the
whole GPU and stop all unrelated CUDA clients first. The Spark benchmark
runners source `examples/benchmarks/cuda/uvm_reload_guard.sh`; they record the
stock module identity and parameters, install the requested module only when
the original is recoverable with refcount zero, and restore and verify the
exact original state from an EXIT trap.

For example:

```bash
ko=/tmp/umsh-nvidia-uvm-out/nvidia-uvm.ko
./examples/benchmarks/cuda/gpu_access_spark/run_gpu_access_spark_matrix.sh \
  --reload-uvm \
  --uvm-module "${ko}" \
  --binary build-release/examples/benchmarks/cuda/gpu_access_spark/benchmark_cuda_gpu_access_spark
```

The runner checks the required module parameters after the guarded load. To
check an already loaded patched module manually, run:

```bash
./external/module_nvidia_uvm/scripts/check_module_params.sh
```

Retain the runner's `uvm-module-state` directory, source and module SHA-256,
loaded/file `srcversion`, `vermagic`, and restoration verdict with the result.
If the guard refuses the swap, resolve the machine state explicitly; do not
bypass it.
