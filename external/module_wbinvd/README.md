# All-CPU WBINVD helper module

`wbinvd_mod` enables the optional Intel coarse CPU flush/invalidate rows. A
non-empty write to `/dev/wbinvd_dev` calls the x86 kernel's exported
`wbinvd_on_all_cpus()` and returns only after every online CPU has completed the
operation. The module source is part of this repository.

## License

`wbinvd_mod.c` is dual-licensed under `Apache-2.0 OR GPL-2.0-only`.
The Linux module uses the GPL option and retains `MODULE_LICENSE("GPL")`.
Build scripts and documentation use the repository's default Apache-2.0
license. See [Licensing](../../LICENSES.md) for the full terms and scope.

## Implementation

The vendored source corresponds to standalone module commit
`af2377a15f6656184517692350d898d1eb07a199`.

The device is mode `0666`. Any local process can therefore disrupt the entire
machine's CPU caches while the module is loaded. Use it only on an isolated test
system, only for the coarse-policy experiment window, and unload it immediately
afterward. Fine `clflushopt` rows do not require this module.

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
cmake --build build-policy-modules --target wbinvd_mod --parallel

wbinvd_ko=$PWD/build-policy-modules/external/module_wbinvd/wbinvd_mod.ko
modinfo "$wbinvd_ko"
test "$(modinfo -F vermagic "$wbinvd_ko" | awk '{print $1}')" = \
  "$(uname -r)"
sha256sum "$wbinvd_ko"
```

The build copies `wbinvd_mod.c` and its Kbuild Makefile into the CMake binary
tree before invoking Kbuild. Kernel-generated files never modify this source
directory.

## Load, probe, and unload

Do not replace an already loaded instance. Load the verified object for one
isolated experiment window:

```bash
test ! -e /sys/module/wbinvd_mod
sudo insmod "$wbinvd_ko"
sudo udevadm settle
test -c /dev/wbinvd_dev
lsmod | grep '^wbinvd_mod[[:space:]]'
```

The UMSH correctness binary performs a real trigger write before accepting a
coarse cell. For a manual probe, a non-empty write is sufficient:

```bash
printf x > /dev/wbinvd_dev
```

That command invalidates CPU caches on every online core. Do not use it as a
general health check on a shared machine.

After all test processes exit, require both a zero module reference count and
no open device before ordinary unload:

```bash
for _ in {1..60}; do
  wbinvd_refcount=$(cat /sys/module/wbinvd_mod/refcnt)
  test "$wbinvd_refcount" = 0 && break
  sleep 1
done
test "$wbinvd_refcount" = 0
if sudo fuser /dev/wbinvd_dev; then
  echo "/dev/wbinvd_dev is still open; refusing to unload" >&2
  exit 1
fi
sudo rmmod wbinvd_mod
```

Never force-unload this module. Secure Boot may reject an unsigned object. A
build failure involving `wbinvd_on_all_cpus` means the target kernel does not
export the helper required by this implementation.
