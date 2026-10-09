# UC-minus userptr backing module

`uc_mem` is the UMSH-owned x86 helper used for CPU `Uncached` binding rows.
The source is part of this repository; there is no external implementation or
legacy build mode.

## License

`uc_mem.c` is dual-licensed under `Apache-2.0 OR GPL-2.0-only`.
The Linux module uses the GPL option and retains `MODULE_LICENSE("GPL")`.
Build scripts and documentation use the repository's default Apache-2.0
license. See [Licensing](../../LICENSES.md) for the full terms and scope.

## Implementation

The retained implementation is the former `userptr_compatible` source selected
from standalone module commit
`fc2f025c4f9008fb5e4db4d200078e844c16666f`. The fetched legacy implementation,
demo programs, nested selector, and `UMSH_UC_MEM_USERPTR_COMPATIBLE` option have
been removed.

The module creates `/dev/uc_mem`. A shared, readable, writable, non-executable
`mmap` whose size is a non-zero multiple of 2 MiB allocates order-9 chunks,
changes their kernel direct-map attributes with `set_memory_uc()`, and exposes
ordinary refcounted `struct page` objects to the VMA. This shape lets Xe HMM and
i915 GUP pin the mapping for an OpenCL host-pointer import.

Each fault uses `nth_page()` so every 4 KiB offset maps the corresponding page.
The module retains the backing through VMA references and defers release while
PTE mappings or GPU/GUP pins remain. Before returning a chunk to the allocator,
it restores the kernel direct map with `set_memory_wb()`.

On x86, `set_memory_uc()` and `pgprot_noncached()` produce UC-minus. This is not
a claim of strict UC. The intended Intel cell combines a CPU UC-minus mapping,
a coherent userptr import, and the requested GPU instruction policy.

## Build

Build against the exact running-kernel build tree:

```bash
kernel_build=/lib/modules/$(uname -r)/build
test "$(make -s -C "$kernel_build" kernelrelease)" = "$(uname -r)"

cmake -S . -B build-policy-modules -G Ninja \
  -DUMSH_BUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF \
  -DUMSH_BUILD_KERNEL_MODULE=ON \
  -DKDIR="$kernel_build"
cmake --build build-policy-modules --target uc_mem --parallel

uc_ko=$PWD/build-policy-modules/external/module_uc_mem/uc_mem.ko
modinfo -F description "$uc_ko"
modinfo -F vermagic "$uc_ko"
sha256sum "$uc_ko"
```

The description must be
`HMM/GUP-compatible UC-minus system-memory mappings`, and the first vermagic
field must equal `uname -r` exactly.

## Load and unload

Do not replace an already loaded instance. For an isolated experiment window:

```bash
test ! -e /sys/module/uc_mem
sudo insmod "$uc_ko"
sudo udevadm settle
test -c /dev/uc_mem
cat /sys/module/uc_mem/refcnt
```

Unregister GPU memory before `munmap`. After every test process, wait for all
VMA and GPU/GUP references to drain. Never force-unload the module:

```bash
for _ in {1..60}; do
  uc_refcount=$(cat /sys/module/uc_mem/refcnt)
  test "$uc_refcount" = 0 && break
  sleep 1
done
test "$uc_refcount" = 0
if sudo fuser /dev/uc_mem; then
  echo "/dev/uc_mem is still open; refusing to unload" >&2
  exit 1
fi
sudo rmmod uc_mem
```

The device is mode `0666`; load it only for the experiment window. Secure Boot
may reject an unsigned module. Each allocation requires physically contiguous
2 MiB chunks, so memory fragmentation can produce `-ENOMEM`. Inspect `dmesg`
for CPA/PAT, allocation, and Xe/i915 import errors.

The release code has Linux 5.15-5.17 page compatibility and Linux 5.18+ folio
branches. Current runtime validation was performed on Linux 6.15; a different
kernel still requires build, load, multi-chunk import, and teardown validation.
