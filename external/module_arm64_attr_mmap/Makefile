UMSH_UAPI_DIR ?= ../../include/umsh/uapi

ifneq ($(KERNELRELEASE),)

obj-m += arm64_attr_mmap.o
ccflags-y += -I$(src)/$(UMSH_UAPI_DIR)

else

KDIR ?= /lib/modules/$(shell uname -r)/build
CC ?= gcc
CFLAGS ?= -O2 -g -Wall -Wextra -std=gnu11

USER_TARGETS := attr_mmap_test

all: $(USER_TARGETS) module

module:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

attr_mmap_test: attr_mmap_test.c $(UMSH_UAPI_DIR)/arm64_attr_mmap_ioctl.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I$(UMSH_UAPI_DIR) -o $@ attr_mmap_test.c

clean:
	rm -f $(USER_TARGETS)
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean

.PHONY: all clean module

endif
