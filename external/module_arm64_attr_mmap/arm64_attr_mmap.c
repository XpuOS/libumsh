// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only
#include <linux/capability.h>
#include <linux/fs.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/version.h>
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 17, 0)
#include <linux/pfn_t.h>
#endif
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include <linux/huge_mm.h>

#include <asm/barrier.h>
#include <asm/pgtable-hwdef.h>
#include <asm/pgtable-prot.h>
#include <asm/pgtable.h>
#include <asm/sysreg.h>

#include "arm64_attr_mmap_ioctl.h"

MODULE_LICENSE("GPL");
MODULE_AUTHOR("OpenAI Codex");
MODULE_DESCRIPTION("ARM64 configurable AttrIndx/shareability mmap helper");

#define ATTRMAP_PTE_SH_MASK PTE_SHARED
#define ATTRMAP_PTE_SH_OUTER (_AT(pteval_t, 2) << 8)

struct attrmap_request {
	u32 page_kind;
	u32 shareability;
	u32 attr_index;
	u32 mapping_mode;
	u64 mapping_size;
};

struct attrmap_backing {
	struct page *head;
	unsigned int order;
	unsigned long pfn;
	unsigned long nr_pages;
	u64 size;
	struct page **pages;
	struct page **compound_heads;
	unsigned long nr_compounds;
	unsigned int compound_order;
};

struct attrmap_file_ctx {
	struct mutex lock;
	struct attrmap_request req;
	struct attrmap_backing backing;
	unsigned int map_count;
	bool configured;
};

static void attrmap_civac_range(void *base, unsigned long size)
{
	unsigned long addr = (unsigned long)base;
	unsigned long end = addr + size;
	unsigned long line_size;
	u64 ctr;

	if (!base || !size)
		return;

	ctr = read_sysreg(ctr_el0);
	line_size = 4UL << ((ctr >> CTR_EL0_DminLine_SHIFT) & 0xf);
	addr &= ~(line_size - 1);

	for (; addr < end; addr += line_size)
		asm volatile("dc civac, %0" : : "r" (addr) : "memory");
}

static void attrmap_civac_backing(struct attrmap_file_ctx *ctx)
{
	unsigned long i;
	bool maintained = false;

	/* Remove WB direct-map cache state before or after a Normal-NC alias. */
	if (ctx->backing.nr_compounds > 0) {
		for (i = 0; i < ctx->backing.nr_compounds; ++i) {
			struct page *head = ctx->backing.compound_heads[i];
			unsigned long size = PAGE_SIZE <<
					     ctx->backing.compound_order;

			if (!head)
				continue;
			attrmap_civac_range(page_address(head), size);
			maintained = true;
		}
	} else if (ctx->backing.head) {
		attrmap_civac_range(page_address(ctx->backing.head), ctx->backing.size);
		maintained = true;
	}

	if (maintained)
		dsb(sy);
}

static const char *attrmap_attr_name(u32 attr_index)
{
	switch (attr_index) {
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

static const char *attrmap_shareability_name(u32 shareability)
{
	return shareability == ATTRMAP_SH_OUTER ? "outer" : "inner";
}

static const char *attrmap_mapping_mode_name(u32 mapping_mode)
{
	return mapping_mode == ATTRMAP_MODE_MIXEDMAP ? "mixedmap" : "pfnmap";
}

static void attrmap_free_backing(struct attrmap_file_ctx *ctx)
{
	unsigned long i;

	if (ctx->req.attr_index == ATTRMAP_ATTR_UC)
		attrmap_civac_backing(ctx);

	if (ctx->backing.nr_compounds > 0) {
		for (i = 0; i < ctx->backing.nr_compounds; ++i) {
			if (ctx->backing.compound_heads[i])
				__free_pages(ctx->backing.compound_heads[i],
					     ctx->backing.compound_order);
		}
	} else if (ctx->backing.head) {
		__free_pages(ctx->backing.head, ctx->backing.order);
	}

	kfree(ctx->backing.pages);
	kfree(ctx->backing.compound_heads);
	memset(&ctx->backing, 0, sizeof(ctx->backing));
}

static u64 attrmap_page_bytes(const struct attrmap_request *req)
{
	return req->page_kind == ATTRMAP_PAGE_2M ? SZ_2M : SZ_4K;
}

static int attrmap_validate_request(struct attrmap_request *req, u64 requested_size)
{
	u64 page_bytes;
	u64 size;

	switch (req->page_kind) {
	case ATTRMAP_PAGE_4K:
		if (PAGE_SIZE != SZ_4K)
			return -EOPNOTSUPP;
		break;
	case ATTRMAP_PAGE_2M:
		if (PAGE_SIZE != SZ_4K || PMD_SIZE != SZ_2M)
			return -EOPNOTSUPP;
		break;
	default:
		return -EINVAL;
	}

	switch (req->shareability) {
	case ATTRMAP_SH_INNER:
	case ATTRMAP_SH_OUTER:
		break;
	default:
		return -EINVAL;
	}

	switch (req->attr_index) {
	case ATTRMAP_ATTR_WB:
	case ATTRMAP_ATTR_UC:
		break;
	case ATTRMAP_ATTR_NGNRNE:
	case ATTRMAP_ATTR_NGNRE:
		return -EOPNOTSUPP;
	default:
		return -EINVAL;
	}

	if (lpa2_is_enabled())
		return -EOPNOTSUPP;

	switch (req->mapping_mode) {
	case ATTRMAP_MODE_PFNMAP:
	case ATTRMAP_MODE_MIXEDMAP:
		break;
	default:
		return -EINVAL;
	}

	page_bytes = attrmap_page_bytes(req);
	size = requested_size ? requested_size : page_bytes;
	if (size < page_bytes)
		return -EINVAL;
	if (!IS_ALIGNED(size, page_bytes))
		return -EINVAL;
	if (!IS_ALIGNED(size, PAGE_SIZE))
		return -EINVAL;

	if (req->mapping_mode == ATTRMAP_MODE_PFNMAP &&
	    req->page_kind != ATTRMAP_PAGE_2M) {
		if (!is_power_of_2(size >> PAGE_SHIFT))
			return -EINVAL;
		if ((size >> PAGE_SHIFT) > MAX_ORDER_NR_PAGES)
			return -E2BIG;
	}

	req->mapping_size = size;
	return 0;
}

static int attrmap_alloc_backing(struct attrmap_file_ctx *ctx)
{
	unsigned long nr_pages;
	unsigned long i;
	unsigned int order;
	gfp_t gfp = GFP_KERNEL | __GFP_ZERO;
	struct page *page;

	nr_pages = ctx->req.mapping_size >> PAGE_SHIFT;

	if (ctx->req.page_kind == ATTRMAP_PAGE_2M &&
	    (ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP ||
	     ctx->req.mapping_size > ((u64)MAX_ORDER_NR_PAGES * PAGE_SIZE))) {
		unsigned long unit_pages;
		unsigned long unit_count;
		unsigned long page_index = 0;

		ctx->backing.pages = kcalloc(nr_pages, sizeof(*ctx->backing.pages), GFP_KERNEL);
		if (!ctx->backing.pages)
			return -ENOMEM;

		ctx->backing.compound_order = get_order(SZ_2M);
		unit_pages = SZ_2M >> PAGE_SHIFT;

		unit_count = nr_pages / unit_pages;
		ctx->backing.compound_heads = kcalloc(unit_count,
						      sizeof(*ctx->backing.compound_heads),
						      GFP_KERNEL);
		if (!ctx->backing.compound_heads)
			goto err_mixedmap;

		for (i = 0; i < unit_count; ++i) {
			gfp_t unit_gfp = GFP_KERNEL | __GFP_ZERO;
			struct page *head;
			unsigned long j;

			if (ctx->backing.compound_order > 0)
				unit_gfp |= __GFP_COMP;

			head = alloc_pages(unit_gfp, ctx->backing.compound_order);
			if (!head)
				goto err_mixedmap;

			if (ctx->req.page_kind == ATTRMAP_PAGE_2M &&
			    !IS_ALIGNED(page_to_phys(head), SZ_2M)) {
				pr_warn("arm64_attr_mmap: mixedmap got non-2M-aligned backing phys=0x%llx\n",
					(unsigned long long)page_to_phys(head));
				__free_pages(head, ctx->backing.compound_order);
				goto err_mixedmap;
			}

			ctx->backing.compound_heads[i] = head;
			ctx->backing.nr_compounds = i + 1;
			for (j = 0; j < unit_pages; ++j)
				ctx->backing.pages[page_index++] = nth_page(head, j);
		}

		ctx->backing.head = ctx->backing.compound_heads[0];
		ctx->backing.order = ctx->backing.compound_order;
		ctx->backing.pfn = page_to_pfn(ctx->backing.head);
		ctx->backing.nr_pages = nr_pages;
		ctx->backing.nr_compounds = unit_count;
		ctx->backing.size = ctx->req.mapping_size;
		return 0;
	}

	order = get_order(ctx->req.mapping_size);
	if (order > 0)
		gfp |= __GFP_COMP;

	page = alloc_pages(gfp, order);
	if (!page)
		return -ENOMEM;

	ctx->backing.head = page;
	ctx->backing.order = order;
	ctx->backing.pfn = page_to_pfn(page);
	ctx->backing.nr_pages = ctx->req.mapping_size >> PAGE_SHIFT;
	ctx->backing.size = PAGE_SIZE << order;

	if (ctx->backing.size != ctx->req.mapping_size) {
		attrmap_free_backing(ctx);
		return -EINVAL;
	}

	if (ctx->req.page_kind == ATTRMAP_PAGE_2M &&
	    !IS_ALIGNED(page_to_phys(page), SZ_2M)) {
		pr_warn("arm64_attr_mmap: got non-2M-aligned backing phys=0x%llx\n",
			(unsigned long long)page_to_phys(page));
		attrmap_free_backing(ctx);
		return -ENOMEM;
	}

	if (ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP) {
		ctx->backing.pages = kcalloc(nr_pages, sizeof(*ctx->backing.pages), GFP_KERNEL);
		if (!ctx->backing.pages) {
			attrmap_free_backing(ctx);
			return -ENOMEM;
		}
		for (i = 0; i < nr_pages; ++i)
			ctx->backing.pages[i] = nth_page(page, i);
	}

	return 0;

err_mixedmap:
	attrmap_free_backing(ctx);
	return -ENOMEM;
}

static pgprot_t attrmap_apply_attr(pgprot_t prot, u32 attr_index)
{
	pteval_t bits;

	switch (attr_index) {
	case ATTRMAP_ATTR_WB:
		bits = PTE_ATTRINDX(MT_NORMAL) | PTE_PXN | PTE_UXN;
		break;
	case ATTRMAP_ATTR_UC:
		bits = PTE_ATTRINDX(MT_NORMAL_NC) | PTE_PXN | PTE_UXN;
		break;
	case ATTRMAP_ATTR_NGNRNE:
		bits = PTE_ATTRINDX(MT_DEVICE_nGnRnE) | PTE_PXN | PTE_UXN;
		break;
	case ATTRMAP_ATTR_NGNRE:
		bits = PTE_ATTRINDX(MT_DEVICE_nGnRE) | PTE_PXN | PTE_UXN;
		break;
	default:
		bits = PTE_ATTRINDX(MT_NORMAL) | PTE_PXN | PTE_UXN;
		break;
	}

	return __pgprot_modify(prot, PTE_ATTRINDX_MASK | PTE_PXN | PTE_UXN, bits);
}

static pgprot_t attrmap_apply_shareability(pgprot_t prot, u32 shareability)
{
	pteval_t bits = shareability == ATTRMAP_SH_OUTER ?
		ATTRMAP_PTE_SH_OUTER : PTE_SHARED;

	return __pgprot_modify(prot, ATTRMAP_PTE_SH_MASK, bits);
}

static pgprot_t attrmap_build_pgprot(pgprot_t prot, const struct attrmap_request *req)
{
	prot = attrmap_apply_attr(prot, req->attr_index);
	prot = attrmap_apply_shareability(prot, req->shareability);
	return prot;
}

static vm_fault_t attrmap_insert_pfn_pmd(struct vm_fault *vmf,
					 unsigned long pfn)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 17, 0)
	return vmf_insert_pfn_pmd(vmf, pfn, true);
#else
	return vmf_insert_pfn_pmd(vmf, pfn_to_pfn_t(pfn), true);
#endif
}

static vm_fault_t attrmap_fault(struct vm_fault *vmf)
{
	struct vm_area_struct *vma = vmf->vma;
	struct attrmap_file_ctx *ctx = vma->vm_private_data;
	vm_fault_t ret;
	unsigned long addr;
	unsigned long pfn_offset;
	unsigned long target_pfn;

	if (!ctx || !ctx->configured || !ctx->backing.head)
		return VM_FAULT_SIGBUS;

	if (ctx->req.page_kind == ATTRMAP_PAGE_2M) {
		unsigned long compound_index;
		unsigned long compound_pages;

		addr = vmf->address & PMD_MASK;
		if (addr < vma->vm_start || addr >= vma->vm_end)
			return VM_FAULT_SIGBUS;

		pfn_offset = (addr - vma->vm_start) >> PAGE_SHIFT;
		if (pfn_offset >= ctx->backing.nr_pages)
			return VM_FAULT_SIGBUS;

		if (ctx->backing.compound_heads) {
			compound_pages = 1UL << ctx->backing.compound_order;
			compound_index = pfn_offset / compound_pages;
			if (compound_index >= ctx->backing.nr_compounds)
				return VM_FAULT_SIGBUS;
			target_pfn = page_to_pfn(ctx->backing.compound_heads[compound_index]) +
				     (pfn_offset % compound_pages);
		} else {
			target_pfn = ctx->backing.pfn + pfn_offset;
		}
		ret = attrmap_insert_pfn_pmd(vmf, target_pfn);
		return ret;
	}

	addr = vmf->address & PAGE_MASK;
	if (addr < vma->vm_start || addr >= vma->vm_end)
		return VM_FAULT_SIGBUS;
	pfn_offset = (addr - vma->vm_start) >> PAGE_SHIFT;
	if (pfn_offset >= ctx->backing.nr_pages)
		return VM_FAULT_SIGBUS;

	return vmf_insert_pfn_prot(vma, addr,
				   ctx->backing.pfn + pfn_offset,
				   vma->vm_page_prot);
}

static vm_fault_t attrmap_huge_fault(struct vm_fault *vmf, unsigned int order)
{
	struct vm_area_struct *vma = vmf->vma;
	struct attrmap_file_ctx *ctx = vma->vm_private_data;

	if (!ctx || ctx->req.page_kind != ATTRMAP_PAGE_2M)
		return VM_FAULT_FALLBACK;

	if (order != HPAGE_PMD_ORDER)
		return VM_FAULT_FALLBACK;

	return attrmap_fault(vmf);
}

static unsigned long attrmap_pagesize(struct vm_area_struct *vma)
{
	struct attrmap_file_ctx *ctx = vma->vm_private_data;

	if (!ctx || !ctx->configured)
		return PAGE_SIZE;

	if (ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP)
		return PAGE_SIZE;

	return (unsigned long)attrmap_page_bytes(&ctx->req);
}

static const char *attrmap_name(struct vm_area_struct *vma)
{
	(void)vma;
	return "[arm64_attr_mmap]";
}

static void attrmap_vma_close(struct vm_area_struct *vma)
{
	struct attrmap_file_ctx *ctx = vma->vm_private_data;

	if (!ctx)
		return;

	mutex_lock(&ctx->lock);
	if (WARN_ON_ONCE(ctx->map_count == 0))
		goto out_unlock;
	ctx->map_count--;

out_unlock:
	mutex_unlock(&ctx->lock);
}

static void attrmap_vma_open(struct vm_area_struct *vma)
{
	struct attrmap_file_ctx *ctx = vma->vm_private_data;

	if (!ctx)
		return;

	mutex_lock(&ctx->lock);
	ctx->map_count++;
	mutex_unlock(&ctx->lock);
}

static int attrmap_vma_may_split(struct vm_area_struct *vma,
				 unsigned long addr)
{
	(void)vma;
	(void)addr;
	return -EINVAL;
}

static int attrmap_vma_mremap(struct vm_area_struct *vma)
{
	(void)vma;
	return -EINVAL;
}

static int attrmap_vma_mprotect(struct vm_area_struct *vma,
				unsigned long start, unsigned long end,
				unsigned long newflags)
{
	(void)vma;
	(void)start;
	(void)end;
	(void)newflags;
	return -EINVAL;
}

static vm_fault_t attrmap_mixed_fault(struct vm_fault *vmf)
{
	struct vm_area_struct *vma = vmf->vma;
	struct attrmap_file_ctx *ctx = vma->vm_private_data;
	unsigned long page_index;

	if (!ctx || !ctx->configured || !ctx->backing.pages ||
	    vmf->address < vma->vm_start || vmf->address >= vma->vm_end)
		return VM_FAULT_SIGBUS;

	page_index = (vmf->address - vma->vm_start) >> PAGE_SHIFT;
	if (page_index >= ctx->backing.nr_pages ||
	    !ctx->backing.pages[page_index])
		return VM_FAULT_SIGBUS;

	return vmf_insert_page(vma, vmf->address & PAGE_MASK,
			       ctx->backing.pages[page_index]);
}

static const struct vm_operations_struct attrmap_vm_ops = {
	.open = attrmap_vma_open,
	.close = attrmap_vma_close,
	.may_split = attrmap_vma_may_split,
	.mremap = attrmap_vma_mremap,
	.mprotect = attrmap_vma_mprotect,
	.fault = attrmap_fault,
	.huge_fault = attrmap_huge_fault,
	.pagesize = attrmap_pagesize,
	.name = attrmap_name,
};

static const struct vm_operations_struct attrmap_mixed_vm_ops = {
	.open = attrmap_vma_open,
	.close = attrmap_vma_close,
	.may_split = attrmap_vma_may_split,
	.mremap = attrmap_vma_mremap,
	.mprotect = attrmap_vma_mprotect,
	.fault = attrmap_mixed_fault,
	.pagesize = attrmap_pagesize,
	.name = attrmap_name,
};

static int attrmap_insert_pages_4k(struct vm_area_struct *vma,
				   struct attrmap_file_ctx *ctx)
{
	unsigned long i;
	unsigned long num;
	int ret;

	if (!ctx->backing.pages || !ctx->backing.nr_pages ||
	    ctx->backing.nr_pages != vma_pages(vma))
		return -EINVAL;

	for (i = 0; i < ctx->backing.nr_pages; ++i) {
		if (!ctx->backing.pages[i])
			return -EINVAL;
	}

	num = ctx->backing.nr_pages;
	ret = vm_insert_pages(vma, vma->vm_start, ctx->backing.pages, &num);
	if (!ret && num)
		return -EFAULT;
	return ret;
}

static int attrmap_configure(struct attrmap_file_ctx *ctx,
			     struct attrmap_config *cfg)
{
	struct attrmap_request req = {
		.page_kind = cfg->page_kind,
		.shareability = cfg->shareability,
		.attr_index = cfg->attr_index,
		.mapping_mode = cfg->mapping_mode,
	};
	int ret;

	ret = attrmap_validate_request(&req, cfg->mapping_size);
	if (ret)
		return ret;

	mutex_lock(&ctx->lock);
	if (ctx->map_count != 0) {
		ret = -EBUSY;
		goto out_unlock;
	}

	attrmap_free_backing(ctx);
	ctx->configured = false;

	ctx->req = req;
	ret = attrmap_alloc_backing(ctx);
	if (ret)
		goto out_unlock;

	ctx->configured = true;
	cfg->mapping_size = ctx->req.mapping_size;

	pr_info("arm64_attr_mmap: configured mode=%s size=%llu page=%llu attr=%s sh=%s phys=0x%llx\n",
		attrmap_mapping_mode_name(ctx->req.mapping_mode),
		(unsigned long long)ctx->req.mapping_size,
		(unsigned long long)attrmap_page_bytes(&ctx->req),
		attrmap_attr_name(ctx->req.attr_index),
		attrmap_shareability_name(ctx->req.shareability),
		(unsigned long long)(ctx->backing.pfn << PAGE_SHIFT));

out_unlock:
	mutex_unlock(&ctx->lock);
	return ret;
}

static int attrmap_open(struct inode *inode, struct file *file)
{
	struct attrmap_file_ctx *ctx;

	(void)inode;

	ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx)
		return -ENOMEM;

	mutex_init(&ctx->lock);
	file->private_data = ctx;
	return 0;
}

static int attrmap_release(struct inode *inode, struct file *file)
{
	struct attrmap_file_ctx *ctx = file->private_data;

	(void)inode;

	if (!ctx)
		return 0;

	attrmap_free_backing(ctx);
	kfree(ctx);
	file->private_data = NULL;
	return 0;
}

static long attrmap_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct attrmap_file_ctx *ctx = file->private_data;
	struct attrmap_config cfg;
	int ret;

	if (cmd != ATTRMAP_IOC_CONFIG)
		return -ENOTTY;

	if (!capable(CAP_SYS_ADMIN))
		return -EPERM;

	if (copy_from_user(&cfg, (void __user *)arg, sizeof(cfg)))
		return -EFAULT;

	if (cfg.abi_version != ATTRMAP_ABI_VERSION)
		return -EINVAL;

	ret = attrmap_configure(ctx, &cfg);
	if (ret)
		return ret;

	if (copy_to_user((void __user *)arg, &cfg, sizeof(cfg)))
		return -EFAULT;

	return 0;
}

static int attrmap_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct attrmap_file_ctx *ctx = file->private_data;
	unsigned long vma_size = vma->vm_end - vma->vm_start;
	int ret = 0;

	if (!ctx)
		return -EINVAL;

	if ((vma->vm_flags & (VM_SHARED | VM_READ | VM_WRITE)) !=
	    (VM_SHARED | VM_READ | VM_WRITE))
		return -EINVAL;

	if (vma->vm_flags & VM_EXEC)
		return -EINVAL;

	if (vma->vm_pgoff != 0)
		return -EINVAL;

	mutex_lock(&ctx->lock);
	if (!ctx->configured) {
		ret = -EINVAL;
		goto out_unlock;
	}

	if (ctx->map_count != 0) {
		ret = -EBUSY;
		goto out_unlock;
	}

	if (vma_size != ctx->req.mapping_size) {
		ret = -EINVAL;
		goto out_unlock;
	}

	if (ctx->req.page_kind == ATTRMAP_PAGE_2M &&
	    !IS_ALIGNED(vma->vm_start, SZ_2M)) {
		ret = -EINVAL;
		goto out_unlock;
	}

	if (ctx->req.attr_index == ATTRMAP_ATTR_UC)
		attrmap_civac_backing(ctx);

	if (ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP)
		vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY);
	else
		vm_flags_set(vma, VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY);
	vma->vm_page_prot = attrmap_build_pgprot(vma->vm_page_prot, &ctx->req);
	vma->vm_ops = ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP ?
		&attrmap_mixed_vm_ops : &attrmap_vm_ops;
	vma->vm_private_data = ctx;
	ctx->map_count++;

	if (ctx->req.mapping_mode == ATTRMAP_MODE_MIXEDMAP) {
		ret = attrmap_insert_pages_4k(vma, ctx);
		if (ret) {
			ctx->map_count--;
			vma->vm_private_data = NULL;
			vma->vm_ops = NULL;
		}
	} else if (ctx->req.mapping_mode == ATTRMAP_MODE_PFNMAP &&
		   ctx->req.page_kind == ATTRMAP_PAGE_4K) {
		ret = remap_pfn_range(vma, vma->vm_start, ctx->backing.pfn,
				      ctx->req.mapping_size, vma->vm_page_prot);
		if (ret) {
			ctx->map_count--;
			vma->vm_private_data = NULL;
			vma->vm_ops = NULL;
		}
	}

out_unlock:
	mutex_unlock(&ctx->lock);
	return ret;
}

static const struct file_operations attrmap_fops = {
	.owner = THIS_MODULE,
	.open = attrmap_open,
	.release = attrmap_release,
	.unlocked_ioctl = attrmap_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl = attrmap_ioctl,
#endif
	.mmap = attrmap_mmap,
	.llseek = noop_llseek,
};

static struct miscdevice attrmap_miscdev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = ATTRMAP_DEVICE_NAME,
	.fops = &attrmap_fops,
	.mode = 0600,
};

static int __init attrmap_init(void)
{
	int ret;

	ret = misc_register(&attrmap_miscdev);
	if (ret)
		return ret;

	pr_info("arm64_attr_mmap: ready on %s\n", ATTRMAP_DEVICE_PATH);
	return 0;
}

static void __exit attrmap_exit(void)
{
	misc_deregister(&attrmap_miscdev);
	pr_info("arm64_attr_mmap: unloaded\n");
}

module_init(attrmap_init);
module_exit(attrmap_exit);
