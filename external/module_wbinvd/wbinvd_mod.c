// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only
#include <asm/smp.h>
#include <linux/device.h>
#include <linux/fs.h>
#include <linux/kernel.h>
#include <linux/module.h>

#define DEVICE_NAME "wbinvd_dev"
#define CLASS_NAME "wbinvd"

static int major_number;
static struct class *wbinvd_class;
static struct device *wbinvd_device;

static int wbinvd_open(struct inode *inode, struct file *file)
{
	return 0;
}

static int wbinvd_release(struct inode *inode, struct file *file)
{
	return 0;
}

static ssize_t wbinvd_write(struct file *file, const char *buffer, size_t len,
			    loff_t *offset)
{
	int ret;

	if (!len)
		return 0;

	ret = wbinvd_on_all_cpus();
	if (ret)
		return ret;

	pr_info_ratelimited("wbinvd_mod: WBINVD executed on all CPUs\n");
	return len;
}

static const struct file_operations wbinvd_fops = {
	.owner = THIS_MODULE,
	.open = wbinvd_open,
	.release = wbinvd_release,
	.write = wbinvd_write,
};

static char *wbinvd_devnode(const struct device *dev, umode_t *mode)
{
	if (mode)
		*mode = 0666;
	return NULL;
}

static int __init wbinvd_init(void)
{
	major_number = register_chrdev(0, DEVICE_NAME, &wbinvd_fops);
	if (major_number < 0)
		return major_number;

	wbinvd_class = class_create(CLASS_NAME);
	if (IS_ERR(wbinvd_class)) {
		int ret = PTR_ERR(wbinvd_class);

		unregister_chrdev(major_number, DEVICE_NAME);
		return ret;
	}
	wbinvd_class->devnode = wbinvd_devnode;

	wbinvd_device = device_create(wbinvd_class, NULL,
				       MKDEV(major_number, 0), NULL,
				       DEVICE_NAME);
	if (IS_ERR(wbinvd_device)) {
		int ret = PTR_ERR(wbinvd_device);

		class_destroy(wbinvd_class);
		unregister_chrdev(major_number, DEVICE_NAME);
		return ret;
	}

	pr_info("wbinvd_mod: all-CPU WBINVD device loaded\n");
	return 0;
}

static void __exit wbinvd_exit(void)
{
	device_destroy(wbinvd_class, MKDEV(major_number, 0));
	class_destroy(wbinvd_class);
	unregister_chrdev(major_number, DEVICE_NAME);
	pr_info("wbinvd_mod: unloaded\n");
}

module_init(wbinvd_init);
module_exit(wbinvd_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("UMSH");
MODULE_DESCRIPTION("All-CPU WBINVD test device with safe module lifetime");
