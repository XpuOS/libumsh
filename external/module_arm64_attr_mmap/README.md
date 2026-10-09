# ARM64 attribute mapping helper

`module_arm64_attr_mmap` is a small experimental ARM64 kernel module used by
UMSH to allocate System RAM with explicit CPU page attributes. The complete
module source is vendored in this directory; configuring UMSH does not fetch a
second repository.

The vendored source corresponds to commit
`bf523be7dc905fd71416275f0aae7d3f1ac0f839` of the original standalone module.

## License

`arm64_attr_mmap.c` and the shared
[`arm64_attr_mmap_ioctl.h`](../../include/umsh/uapi/arm64_attr_mmap_ioctl.h)
are dual-licensed under `Apache-2.0 OR GPL-2.0-only`. The Linux module uses
the GPL option and retains `MODULE_LICENSE("GPL")`; userspace can use the
header under Apache-2.0. The test program, build scripts, and documentation
use the repository's default Apache-2.0 license. See
[Licensing](../../LICENSES.md) for the full terms and scope.

## Purpose

Each open file descriptor owns one allocation configured through:

1. `open("/dev/arm64_attr_mmap")`;
2. `ioctl(ATTRMAP_IOC_CONFIG, ...)`; and
3. `mmap(..., MAP_SHARED, ...)`.

The supported coordinates are:

- page size: 4 KiB or 2 MiB;
- shareability: Inner or Outer;
- CPU attribute: Normal Write-Back or Normal Non-Cacheable; and
- mapping mode: `MIXEDMAP` or `PFNMAP`.

The 4 KiB `MIXEDMAP` path exposes `struct page` entries and is intended for
CUDA userptr registration. The 2 MiB `PFNMAP` path is not GUP/userptr
compatible and is used only for CPU-side attribute characterization. A
successful CPU-only mapping does not prove that CUDA can register it.

## Source layout

- `arm64_attr_mmap.c`: kernel module implementation;
- `../../include/umsh/uapi/arm64_attr_mmap_ioctl.h`: the single shared
  kernel/userspace ioctl ABI;
- `attr_mmap_test.c`: CPU-only mapping and VMA-guard regression;
- `Makefile`: Kbuild declaration;
- `CMakeLists.txt`: UMSH build, install, and test integration; and
- `load_module.sh`: non-persistent load helper that refuses to replace a loaded
  module or a stale device node.

The CMake target copies the module source, Kbuild file, and shared UAPI header
to `<build>/external/module_arm64_attr_mmap/module-src/` before invoking
Kbuild. Kernel-generated `.ko`, `.o`, and `.cmd` files therefore never
pollute the checked-in source directory.

Use the CMake target rather than invoking the vendored `Makefile` directly:
the target stages the shared UAPI header beside the kernel source before
Kbuild runs.

## Build

Use headers for the exact running kernel:

```bash
test -e /lib/modules/$(uname -r)/build

cmake -S . -B build-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DUMSH_BUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR=/lib/modules/$(uname -r)/build

cmake --build build-release --target \
  arm64_attr_mmap arm64_attr_mmap_test
```

The outputs are:

```text
build-release/external/module_arm64_attr_mmap/arm64_attr_mmap.ko
build-release/external/module_arm64_attr_mmap/arm64_attr_mmap_test
```

Inspect the final module before loading it:

```bash
modinfo build-release/external/module_arm64_attr_mmap/arm64_attr_mmap.ko \
  | grep -E 'vermagic|srcversion|description'
```

The final `vermagic` must match the running kernel. An out-of-tree module may
also require a key accepted by Secure Boot.

## CPU-only preflight

Load the inspected module, confirm its device, then run the 4 KiB
`MIXEDMAP` regression before attempting CUDA registration:

```bash
sudo insmod build-release/external/module_arm64_attr_mmap/arm64_attr_mmap.ko
test -c /dev/arm64_attr_mmap

sudo build-release/external/module_arm64_attr_mmap/arm64_attr_mmap_test \
  --page-size 4k \
  --shareability inner \
  --attr uc \
  --mapping-mode mixedmap \
  --exercise-vma-guards \
  --hold-seconds 0
```

The configuration ioctl requires `CAP_SYS_ADMIN`, and the device is mode
`0600`. Running an ordinary UMSH process without that authority leaves the
optional AttrMmap cells unavailable.

## Safety and lifetime

The module maps allocated System RAM. It rejects Device-memory attributes and
LPA2 translation regimes. Before and after a Normal-NC alias, it cleans and
invalidates the WB direct-map alias to the Point of Coherency.

The module cannot own or observe long-term pins held by an external GPU driver.
Applications must tear down a CUDA-registered mapping in this order:

1. finish and synchronize every GPU operation that can access the mapping;
2. call `cudaHostUnregister` or the corresponding UMSH unbind;
3. unmap the complete VMA; and
4. close the module file descriptor.

Do not split, move, or change protection on these VMAs while they are active.
Do not issue memory-management operations while CUDA owns a pin. Before
unloading, require a zero module reference count and no process holding the
device; never force-unload the module:

```bash
test "$(cat /sys/module/arm64_attr_mmap/refcnt)" = 0
sudo fuser /dev/arm64_attr_mmap || true  # This must print no process IDs.
sudo rmmod arm64_attr_mmap
```

`AttrMmapManager::free()` propagates `munmap(2)` and `close(2)` failures.
The correctness test and ARM attribute benchmarks preserve cleanup failures as
failed results rather than replacing them with a later success.
