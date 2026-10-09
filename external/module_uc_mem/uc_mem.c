// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/fs.h>
#include <linux/gfp.h>
#include <linux/init.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/kref.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/version.h>
#include <linux/workqueue.h>
#include <asm/set_memory.h>

#define DEVICE_NAME "uc_mem"
#define CLASS_NAME "uc_mem_class"
#define CHUNK_SIZE (2UL * 1024 * 1024)
#define CHUNK_ORDER (get_order(CHUNK_SIZE))
#define PAGES_PER_CHUNK (CHUNK_SIZE / PAGE_SIZE)
#define RELEASE_RETRY_DELAY (HZ / 10)

MODULE_LICENSE("GPL");
MODULE_AUTHOR("UMSH");
MODULE_DESCRIPTION("HMM/GUP-compatible UC-minus system-memory mappings");

struct uc_mem_info {
    struct page **chunks;
    bool *is_uc;
    unsigned long num_chunks;
    unsigned long size;
    struct kref vma_refs;
    struct delayed_work release_work;
};

static dev_t uc_mem_dev;
static struct class *uc_mem_class;
static struct cdev uc_mem_cdev;

static void uc_mem_release_work(struct work_struct *work);

static void uc_mem_queue_release(struct uc_mem_info *info)
{
    if (!try_module_get(THIS_MODULE)) {
        pr_err("uc_mem: cannot retain module for deferred release\n");
        return;
    }
    schedule_delayed_work(&info->release_work, 0);
}

static bool uc_mem_chunk_has_external_refs(struct page *head)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 18, 0)
    struct folio *folio = page_folio(head);

    return folio_ref_count(folio) != 1 || folio_mapped(folio) ||
           folio_maybe_dma_pinned(folio);
#else
    struct page *compound = compound_head(head);

    return page_count(compound) != 1 || page_mapped(compound) ||
           page_maybe_dma_pinned(compound);
#endif
}

static void uc_mem_release_work(struct work_struct *work)
{
    struct uc_mem_info *info = container_of(
        to_delayed_work(work), struct uc_mem_info, release_work);
    unsigned long i;

    for (i = 0; i < info->num_chunks; ++i) {
        if (info->chunks[i] &&
            uc_mem_chunk_has_external_refs(info->chunks[i])) {
            schedule_delayed_work(&info->release_work,
                                  RELEASE_RETRY_DELAY);
            return;
        }
    }

    for (i = 0; i < info->num_chunks; ++i) {
        int ret;

        if (!info->chunks[i] || !info->is_uc[i])
            continue;
        ret = set_memory_wb((unsigned long)page_address(info->chunks[i]),
                            PAGES_PER_CHUNK);
        if (ret) {
            pr_err_ratelimited(
                "uc_mem: set_memory_wb failed for chunk %lu: %d\n", i,
                ret);
            schedule_delayed_work(&info->release_work,
                                  RELEASE_RETRY_DELAY);
            return;
        }
        info->is_uc[i] = false;
    }

    for (i = 0; i < info->num_chunks; ++i) {
        if (info->chunks[i])
            __free_pages(info->chunks[i], CHUNK_ORDER);
    }
    kvfree(info->is_uc);
    kvfree(info->chunks);
    kfree(info);
    module_put(THIS_MODULE);
}

static void uc_mem_last_vma(struct kref *ref)
{
    struct uc_mem_info *info = container_of(ref, struct uc_mem_info,
                                            vma_refs);

    uc_mem_queue_release(info);
}

static void uc_mem_vma_open(struct vm_area_struct *vma)
{
    struct uc_mem_info *info = vma->vm_private_data;

    kref_get(&info->vma_refs);
}

static void uc_mem_vma_close(struct vm_area_struct *vma)
{
    struct uc_mem_info *info = vma->vm_private_data;

    kref_put(&info->vma_refs, uc_mem_last_vma);
}

static vm_fault_t uc_mem_vma_fault(struct vm_fault *vmf)
{
    struct uc_mem_info *info = vmf->vma->vm_private_data;
    unsigned long page_index = vmf->pgoff;
    unsigned long chunk_index;
    unsigned long page_in_chunk;
    struct page *page;

    if (!info || page_index >= info->size >> PAGE_SHIFT)
        return VM_FAULT_SIGBUS;

    chunk_index = page_index / PAGES_PER_CHUNK;
    page_in_chunk = page_index % PAGES_PER_CHUNK;
    if (chunk_index >= info->num_chunks || !info->chunks[chunk_index])
        return VM_FAULT_SIGBUS;

    page = nth_page(info->chunks[chunk_index], page_in_chunk);
    get_page(page);
    vmf->page = page;
    return 0;
}

static const struct vm_operations_struct uc_mem_vm_ops = {
    .open = uc_mem_vma_open,
    .close = uc_mem_vma_close,
    .fault = uc_mem_vma_fault,
};

static int uc_mem_allocate_chunks(struct uc_mem_info *info)
{
    unsigned long i;

    for (i = 0; i < info->num_chunks; ++i) {
        struct page *head;
        int ret;

        head = alloc_pages(GFP_KERNEL | __GFP_COMP | __GFP_ZERO,
                           CHUNK_ORDER);
        if (!head)
            return -ENOMEM;

        /*
         * Treat the whole chunk as UC before asking x86 to change it.  The
         * CPA operation may have changed a prefix when it reports an error;
         * deferred cleanup must restore the complete range to WB before any
         * page can return to the allocator.
         */
        info->chunks[i] = head;
        info->is_uc[i] = true;
        ret = set_memory_uc((unsigned long)page_address(head),
                            PAGES_PER_CHUNK);
        if (ret)
            return ret;
    }
    return 0;
}

static int uc_mem_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct uc_mem_info *info;
    unsigned long size = vma->vm_end - vma->vm_start;
    int ret;

    if (!size || size % CHUNK_SIZE || vma->vm_pgoff != 0)
        return -EINVAL;
    if (!(vma->vm_flags & VM_SHARED) || !(vma->vm_flags & VM_READ) ||
        !(vma->vm_flags & VM_WRITE) || (vma->vm_flags & VM_EXEC))
        return -EINVAL;

    info = kzalloc(sizeof(*info), GFP_KERNEL);
    if (!info)
        return -ENOMEM;
    info->size = size;
    info->num_chunks = size / CHUNK_SIZE;
    info->chunks = kvcalloc(info->num_chunks, sizeof(*info->chunks),
                            GFP_KERNEL);
    info->is_uc = kvcalloc(info->num_chunks, sizeof(*info->is_uc),
                           GFP_KERNEL);
    if (!info->chunks || !info->is_uc) {
        kvfree(info->is_uc);
        kvfree(info->chunks);
        kfree(info);
        return -ENOMEM;
    }
    INIT_DELAYED_WORK(&info->release_work, uc_mem_release_work);
    kref_init(&info->vma_refs);

    ret = uc_mem_allocate_chunks(info);
    if (ret) {
        uc_mem_queue_release(info);
        return ret;
    }

    vma->vm_private_data = info;
    vma->vm_ops = &uc_mem_vm_ops;
    vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY);
#else
    vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY;
#endif
    return 0;
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 2, 0)
static char *uc_mem_devnode(const struct device *dev, umode_t *mode)
#else
static char *uc_mem_devnode(struct device *dev, umode_t *mode)
#endif
{
    if (mode)
        *mode = 0666;
    return NULL;
}

static const struct file_operations uc_mem_fops = {
    .owner = THIS_MODULE,
    .mmap = uc_mem_mmap,
};

static int __init uc_mem_init(void)
{
    struct device *device;
    int ret;

    ret = alloc_chrdev_region(&uc_mem_dev, 0, 1, DEVICE_NAME);
    if (ret)
        return ret;

    cdev_init(&uc_mem_cdev, &uc_mem_fops);
    ret = cdev_add(&uc_mem_cdev, uc_mem_dev, 1);
    if (ret)
        goto unregister_region;

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
    uc_mem_class = class_create(CLASS_NAME);
#else
    uc_mem_class = class_create(THIS_MODULE, CLASS_NAME);
#endif
    if (IS_ERR(uc_mem_class)) {
        ret = PTR_ERR(uc_mem_class);
        goto delete_cdev;
    }
    uc_mem_class->devnode = uc_mem_devnode;

    device = device_create(uc_mem_class, NULL, uc_mem_dev, NULL,
                           DEVICE_NAME);
    if (IS_ERR(device)) {
        ret = PTR_ERR(device);
        goto destroy_class;
    }
    pr_info("uc_mem: HMM/GUP-compatible UC-minus allocator loaded\n");
    return 0;

destroy_class:
    class_destroy(uc_mem_class);
delete_cdev:
    cdev_del(&uc_mem_cdev);
unregister_region:
    unregister_chrdev_region(uc_mem_dev, 1);
    return ret;
}

static void __exit uc_mem_exit(void)
{
    device_destroy(uc_mem_class, uc_mem_dev);
    class_destroy(uc_mem_class);
    cdev_del(&uc_mem_cdev);
    unregister_chrdev_region(uc_mem_dev, 1);
    pr_info("uc_mem: allocator unloaded\n");
}

module_init(uc_mem_init);
module_exit(uc_mem_exit);
