#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#include "arm64_attr_mmap_ioctl.h"

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

static volatile sig_atomic_t keep_running = 1;

static void handle_signal(int signo)
{
	(void)signo;
	keep_running = 0;
}

static void usage(const char *prog)
{
	fprintf(stderr,
		"Usage: %s [options]\n"
		"  --page-size 4k|2m\n"
		"  --shareability inner|outer\n"
		"  --attr wb|uc\n"
		"  --mapping-mode pfnmap|mixedmap\n"
		"  --mapping-size-mb N  default: page size\n"
		"  --hold-seconds N      default: 300\n"
		"  --no-touch            skip touching the mapping\n"
		"  --exercise-vma-guards test mprotect/mremap/madvise handling\n",
		prog);
}

static int parse_page_kind(const char *text, uint32_t *out)
{
	if (strcmp(text, "4k") == 0) {
		*out = ATTRMAP_PAGE_4K;
		return 0;
	}

	if (strcmp(text, "2m") == 0) {
		*out = ATTRMAP_PAGE_2M;
		return 0;
	}

	return -1;
}

static int parse_shareability(const char *text, uint32_t *out)
{
	if (strcmp(text, "inner") == 0) {
		*out = ATTRMAP_SH_INNER;
		return 0;
	}

	if (strcmp(text, "outer") == 0) {
		*out = ATTRMAP_SH_OUTER;
		return 0;
	}

	return -1;
}

static int parse_attr(const char *text, uint32_t *out)
{
	if (strcmp(text, "wb") == 0) {
		*out = ATTRMAP_ATTR_WB;
		return 0;
	}

	if (strcmp(text, "uc") == 0) {
		*out = ATTRMAP_ATTR_UC;
		return 0;
	}

	return -1;
}

static int parse_mapping_mode(const char *text, uint32_t *out)
{
	if (strcmp(text, "pfnmap") == 0) {
		*out = ATTRMAP_MODE_PFNMAP;
		return 0;
	}

	if (strcmp(text, "mixedmap") == 0) {
		*out = ATTRMAP_MODE_MIXEDMAP;
		return 0;
	}

	return -1;
}

static const char *page_kind_name(uint32_t page_kind)
{
	return page_kind == ATTRMAP_PAGE_2M ? "2M" : "4K";
}

static const char *shareability_name(uint32_t shareability)
{
	return shareability == ATTRMAP_SH_OUTER ? "outer" : "inner";
}

static const char *attr_name(uint32_t attr)
{
	switch (attr) {
	case ATTRMAP_ATTR_WB:
		return "WB";
	case ATTRMAP_ATTR_UC:
		return "UC";
	case ATTRMAP_ATTR_NGNRNE:
		return "nGnRnE";
	case ATTRMAP_ATTR_NGNRE:
		return "nGnRE";
	default:
		return "unknown";
	}
}

static const char *mapping_mode_name(uint32_t mode)
{
	return mode == ATTRMAP_MODE_MIXEDMAP ? "mixedmap" : "pfnmap";
}

static void *map_aligned_region(int fd, size_t len)
{
	const size_t alignment = 2U * 1024U * 1024U;
	const size_t reserve_len = len + alignment;
	uintptr_t base_addr;
	uintptr_t aligned_addr;
	void *reserve;
	void *mapping;

	reserve = mmap(NULL, reserve_len, PROT_NONE,
		       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (reserve == MAP_FAILED)
		return MAP_FAILED;

	base_addr = (uintptr_t)reserve;
	aligned_addr = (base_addr + alignment - 1) &
		       ~(uintptr_t)(alignment - 1);

	if (aligned_addr > base_addr) {
		if (munmap((void *)base_addr, aligned_addr - base_addr) != 0)
			goto err_release;
	}

	if (aligned_addr + len < base_addr + reserve_len) {
		if (munmap((void *)(aligned_addr + len),
			   (base_addr + reserve_len) - (aligned_addr + len)) != 0)
			goto err_release;
	}

	if (munmap((void *)aligned_addr, len) != 0)
		goto err_release;

	mapping = mmap((void *)aligned_addr, len, PROT_READ | PROT_WRITE,
		       MAP_SHARED | MAP_FIXED_NOREPLACE, fd, 0);
	if (mapping == MAP_FAILED)
		return MAP_FAILED;

	return mapping;

err_release:
	munmap(reserve, reserve_len);
	errno = EFAULT;
	return MAP_FAILED;
}

static int exercise_vma_guards(void **mapping_ptr, size_t len)
{
	volatile unsigned char *bytes = *mapping_ptr;
	long page_size = sysconf(_SC_PAGESIZE);
	void *target;
	void *moved;
	size_t probe_offset;

	if (page_size <= 0 || len < (size_t)page_size) {
		fprintf(stderr, "invalid page size for VMA guard test\n");
		return -1;
	}

	errno = 0;
	if (mprotect(*mapping_ptr, len, PROT_READ) != -1 || errno != EINVAL) {
		fprintf(stderr, "mprotect guard failed: expected EINVAL, got %s\n",
			strerror(errno));
		return -1;
	}

	target = mmap(NULL, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (target == MAP_FAILED) {
		fprintf(stderr, "mremap target reservation failed: %s\n",
			strerror(errno));
		return -1;
	}
	if (munmap(target, len) != 0) {
		fprintf(stderr, "mremap target release failed: %s\n",
			strerror(errno));
		return -1;
	}

	errno = 0;
	moved = mremap(*mapping_ptr, len, len,
		       MREMAP_MAYMOVE | MREMAP_FIXED, target);
	if (moved != MAP_FAILED || errno != EINVAL) {
		if (moved != MAP_FAILED)
			*mapping_ptr = moved;
		fprintf(stderr, "mremap guard failed: expected EINVAL, got %s\n",
			strerror(errno));
		return -1;
	}

	probe_offset = len >= (size_t)page_size * 2 ? (size_t)page_size : 0;
	bytes[probe_offset] = 0x3c;
	if (madvise((void *)((uintptr_t)*mapping_ptr + probe_offset),
		    (size_t)page_size, MADV_DONTNEED) != 0) {
		fprintf(stderr, "partial MADV_DONTNEED failed: %s\n",
			strerror(errno));
		return -1;
	}
	bytes = *mapping_ptr;
	if (bytes[probe_offset] != 0x3c) {
		fprintf(stderr, "partial MADV_DONTNEED changed backing data\n");
		return -1;
	}

	bytes[0] = 0x5a;
	bytes[len - 1] = 0xa5;
	if (madvise(*mapping_ptr, len, MADV_DONTNEED) != 0) {
		fprintf(stderr, "full MADV_DONTNEED failed: %s\n", strerror(errno));
		return -1;
	}
	bytes = *mapping_ptr;
	if (bytes[0] != 0x5a || bytes[len - 1] != 0xa5 ||
	    bytes[probe_offset] != (probe_offset == 0 ? 0x5a : 0x3c)) {
		fprintf(stderr, "full MADV_DONTNEED changed backing data\n");
		return -1;
	}

	return 0;
}

int main(int argc, char **argv)
{
	static const struct option options[] = {
		{ "page-size", required_argument, NULL, 'p' },
		{ "shareability", required_argument, NULL, 's' },
		{ "attr", required_argument, NULL, 'a' },
		{ "mapping-mode", required_argument, NULL, 'm' },
		{ "mapping-size-mb", required_argument, NULL, 'z' },
		{ "hold-seconds", required_argument, NULL, 't' },
		{ "no-touch", no_argument, NULL, 'n' },
		{ "exercise-vma-guards", no_argument, NULL, 'g' },
		{ 0, 0, 0, 0 },
	};
	struct attrmap_config cfg = {
		.abi_version = ATTRMAP_ABI_VERSION,
		.page_kind = ATTRMAP_PAGE_4K,
		.shareability = ATTRMAP_SH_INNER,
		.attr_index = ATTRMAP_ATTR_WB,
		.mapping_mode = ATTRMAP_MODE_PFNMAP,
	};
	unsigned int hold_seconds = 300;
	bool touch_mapping = true;
	bool exercise_guards = false;
	void *mapping;
	volatile unsigned char *bytes;
	unsigned char first_value = 0;
	unsigned char last_value = 0;
	int fd;
	int opt;

	while ((opt = getopt_long(argc, argv, "p:s:a:m:z:t:ng", options,
				  NULL)) != -1) {
		switch (opt) {
		case 'p':
			if (parse_page_kind(optarg, &cfg.page_kind) != 0) {
				fprintf(stderr, "invalid --page-size: %s\n", optarg);
				return 1;
			}
			break;
		case 's':
			if (parse_shareability(optarg, &cfg.shareability) != 0) {
				fprintf(stderr, "invalid --shareability: %s\n", optarg);
				return 1;
			}
			break;
		case 'a':
			if (parse_attr(optarg, &cfg.attr_index) != 0) {
				fprintf(stderr, "invalid --attr: %s\n", optarg);
				return 1;
			}
			break;
		case 'm':
			if (parse_mapping_mode(optarg, &cfg.mapping_mode) != 0) {
				fprintf(stderr, "invalid --mapping-mode: %s\n", optarg);
				return 1;
			}
			break;
		case 'z':
			cfg.mapping_size = strtoull(optarg, NULL, 0) * 1024ull * 1024ull;
			break;
		case 't': {
			char *end = NULL;
			unsigned long parsed = strtoul(optarg, &end, 10);

			if (!end || *end != '\0') {
				fprintf(stderr, "invalid --hold-seconds: %s\n", optarg);
				return 1;
			}
			hold_seconds = (unsigned int)parsed;
			break;
		}
		case 'n':
			touch_mapping = false;
			break;
		case 'g':
			exercise_guards = true;
			break;
		default:
			usage(argv[0]);
			return 1;
		}
	}

	signal(SIGINT, handle_signal);
	signal(SIGTERM, handle_signal);

	fd = open(ATTRMAP_DEVICE_PATH, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		fprintf(stderr, "open(%s) failed: %s\n",
			ATTRMAP_DEVICE_PATH, strerror(errno));
		return 1;
	}

	if (ioctl(fd, ATTRMAP_IOC_CONFIG, &cfg) != 0) {
		fprintf(stderr, "ioctl(ATTRMAP_IOC_CONFIG) failed: %s\n",
			strerror(errno));
		close(fd);
		return 1;
	}

	if (cfg.mapping_size == 0) {
		fprintf(stderr, "kernel returned mapping_size=0\n");
		close(fd);
		return 1;
	}

	if (cfg.page_kind == ATTRMAP_PAGE_2M)
		mapping = map_aligned_region(fd, (size_t)cfg.mapping_size);
	else
		mapping = mmap(NULL, (size_t)cfg.mapping_size, PROT_READ | PROT_WRITE,
			       MAP_SHARED, fd, 0);

	if (mapping == MAP_FAILED) {
		fprintf(stderr, "mmap failed: %s\n", strerror(errno));
		close(fd);
		return 1;
	}

	bytes = (volatile unsigned char *)mapping;
	if (touch_mapping) {
		bytes[0] = 0x5a;
		bytes[cfg.mapping_size - 1] = 0xa5;
		first_value = bytes[0];
		last_value = bytes[cfg.mapping_size - 1];
	}
	if (exercise_guards) {
		if (!touch_mapping || cfg.mapping_mode != ATTRMAP_MODE_MIXEDMAP) {
			fprintf(stderr,
				"--exercise-vma-guards requires touched mixedmap backing\n");
			munmap(mapping, (size_t)cfg.mapping_size);
			close(fd);
			return 1;
		}
		if (exercise_vma_guards(&mapping, (size_t)cfg.mapping_size) != 0) {
			munmap(mapping, (size_t)cfg.mapping_size);
			close(fd);
			return 1;
		}
		bytes = (volatile unsigned char *)mapping;
		first_value = bytes[0];
		last_value = bytes[cfg.mapping_size - 1];
	}

	printf("PID=%ld ADDR=0x%016" PRIxPTR " SIZE=%" PRIu64
	       " PAGE_KIND=%s SHAREABILITY=%s ATTR=%s MAPPING_MODE=%s"
	       " FIRST=0x%02x LAST=0x%02x GUARDS=%s\n",
	       (long)getpid(), (uintptr_t)mapping, (uint64_t)cfg.mapping_size,
	       page_kind_name(cfg.page_kind),
	       shareability_name(cfg.shareability),
	       attr_name(cfg.attr_index),
	       mapping_mode_name(cfg.mapping_mode),
	       first_value, last_value, exercise_guards ? "pass" : "not-run");
	fflush(stdout);

	while (keep_running && hold_seconds > 0) {
		unsigned int remaining = sleep(hold_seconds);

		if (remaining == 0)
			break;
		hold_seconds = remaining;
	}

	munmap(mapping, (size_t)cfg.mapping_size);
	close(fd);
	return 0;
}
