# Licensing

Copyright (c) 2026 libumsh contributors.

Except for the files listed below or files carrying their own license
notices, libumsh's original source code, examples, tools, build files, and
documentation are licensed under the Apache License, Version 2.0. The full
text is in [LICENSE](LICENSE).

The image `docs/img/data-copying-vs-direct-access.png` is Figure 3 from
[*Characterizing CPU-GPU Memory Sharing over Unified Memory Architecture*](https://doi.org/10.1145/3842654.3848531),
copyright (c) 2027 Jinrong Yang, Zimeng Wang, Rong Chen, and Haibo Chen,
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
It was cropped from the paper and rendered as a PNG; the diagram is unchanged.

## Dual-licensed kernel helpers and shared interface

The following files are available under either Apache-2.0 or GPL-2.0-only,
at the recipient's option:

| Source path | SPDX license expression |
| --- | --- |
| `external/module_uc_mem/uc_mem.c` | `Apache-2.0 OR GPL-2.0-only` |
| `external/module_wbinvd/wbinvd_mod.c` | `Apache-2.0 OR GPL-2.0-only` |
| `external/module_arm64_attr_mmap/arm64_attr_mmap.c` | `Apache-2.0 OR GPL-2.0-only` |
| `include/umsh/uapi/arm64_attr_mmap_ioctl.h` | `Apache-2.0 OR GPL-2.0-only` |

The license texts are [Apache-2.0](LICENSE) and
[GPL-2.0-only](LICENSES/GPL-2.0-only.txt). `OR` means the recipient may choose
one license; it does not require accepting both simultaneously.

The Linux kernel modules are built and distributed under the GPL-2.0-only
option, and keep `MODULE_LICENSE("GPL")` to identify that option to the
kernel. The shared ioctl header can be used under Apache-2.0 by userspace
code. The helper directories' build scripts, userspace test program, and
documentation use the default Apache-2.0 license.

## NVIDIA UVM overlay

All five files in `external/module_nvidia_uvm/overlay/kernel-open/nvidia-uvm/`
use the [MIT license](LICENSES/MIT.txt), including the libumsh modifications.
The original copyright and permission notices in the NVIDIA-derived files
are retained:

| File | Original copyright notice |
| --- | --- |
| `uvm_map_external.c` | Copyright (c) 2016-2025 NVIDIA Corporation |
| `uvm_migrate_pageable.c` | Copyright (c) 2018-2025 NVIDIA Corporation |
| `uvm_populate_pageable.c` | Copyright (c) 2018-2025 NVIDIA Corporation |
| `uvm_ats_faults.c` | Copyright (c) 2024-2025 NVIDIA Corporation |
| `uvm_debug_correlation.h` | Copyright (c) 2026 libumsh contributors. (libumsh addition) |

The original NVIDIA files and libumsh changes must retain the applicable
copyright and permission notices when redistributed. The overlay's UMSH
build/check scripts and documentation use Apache-2.0.

The complete NVIDIA driver source, userspace components, and firmware are
obtained separately and remain subject to their own licenses. This
repository's license does not relicense those components.

## Dependencies and installation

Dependencies such as Abseil, OpenCL/CUDA SDKs, and Linux kernel headers retain
their own licenses. They are not relicensed by this repository's default
license. Redistributors must preserve any notices required by the dependencies
they include in a distribution.

The top-level CMake install places `LICENSE`, this scope document, and the
additional license texts under `<prefix>/share/licenses/umsh/`. Paths in the
tables above identify files in the source repository.
