// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only
#ifndef ARM64_ATTR_MMAP_IOCTL_H
#define ARM64_ATTR_MMAP_IOCTL_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define ATTRMAP_ABI_VERSION 2U
#define ATTRMAP_DEVICE_NAME "arm64_attr_mmap"
#define ATTRMAP_DEVICE_PATH "/dev/" ATTRMAP_DEVICE_NAME

enum attrmap_page_kind {
	ATTRMAP_PAGE_4K = 0,
	ATTRMAP_PAGE_2M = 1,
};

enum attrmap_shareability {
	ATTRMAP_SH_INNER = 0,
	ATTRMAP_SH_OUTER = 1,
};

enum attrmap_attr_index {
	ATTRMAP_ATTR_WB = 0,
	ATTRMAP_ATTR_UC = 1,
	ATTRMAP_ATTR_NGNRNE = 2,
	ATTRMAP_ATTR_NGNRE = 3,
};

enum attrmap_mapping_mode {
	ATTRMAP_MODE_PFNMAP = 0,
	ATTRMAP_MODE_MIXEDMAP = 1,
};

struct attrmap_config {
	__u32 abi_version;
	__u32 page_kind;
	__u32 shareability;
	__u32 attr_index;
	__u32 mapping_mode;
	__u32 reserved0;
	__u64 mapping_size;
	__u64 reserved[3];
};

#define ATTRMAP_IOC_MAGIC 0xB8
#define ATTRMAP_IOC_CONFIG _IOWR(ATTRMAP_IOC_MAGIC, 0x01, struct attrmap_config)

#endif
