# Makefile for the wbinvd kernel module
KDIR := /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)

obj-m += wbinvd_mod.o

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules -j$(nproc)

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
