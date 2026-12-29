# SPDX-License-Identifier: GPL-2.0-only
obj-m := rosemary.o

ifeq ($(KBUILD_EXTMOD),)
KVER ?= $(or $(KERNELRELEASE),$(shell uname -r))
KDIR ?= /lib/modules/$(KVER)/build

# Match clang-built kernels automatically while honoring explicit LLVM/CC overrides.
KCONFIG := $(firstword $(wildcard $(KDIR)/include/config/auto.conf $(KDIR)/.config))
KBUILD_TOOLCHAIN :=
ifeq ($(origin LLVM),undefined)
ifneq ($(origin CC),command line)
ifneq ($(KCONFIG),)
ifeq ($(shell grep -qsx 'CONFIG_CC_IS_CLANG=y' "$(KCONFIG)" && echo y),y)
ifeq ($(shell grep -qsx 'CONFIG_LD_IS_LLD=y' "$(KCONFIG)" && echo y),y)
KBUILD_TOOLCHAIN := LLVM=1
else
KBUILD_TOOLCHAIN := CC=clang
endif
endif
endif
endif
endif

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR)$(if $(KBUILD_TOOLCHAIN), $(KBUILD_TOOLCHAIN)) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR)$(if $(KBUILD_TOOLCHAIN), $(KBUILD_TOOLCHAIN)) clean

.PHONY: all clean
endif
