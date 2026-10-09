#!/bin/bash

set -euo pipefail

MODULE_NAME="wbinvd_mod"
DEVICE_PATH="/dev/wbinvd_dev"

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <path_to_wbinvd_mod.ko>" >&2
    exit 1
fi

MODULE_PATH="$1"
if [ ! -f "$MODULE_PATH" ]; then
    echo "Module file not found: $MODULE_PATH" >&2
    exit 1
fi

if [ -e "/sys/module/$MODULE_NAME" ]; then
    echo "$MODULE_NAME is already loaded; refusing to replace it" >&2
    exit 1
fi
if [ -e "$DEVICE_PATH" ]; then
    echo "$DEVICE_PATH already exists; refusing to load" >&2
    exit 1
fi

sudo insmod "$MODULE_PATH"
if command -v udevadm >/dev/null 2>&1; then
    udevadm settle
fi

test -e "/sys/module/$MODULE_NAME"
test -c "$DEVICE_PATH"
echo "$MODULE_NAME loaded from $MODULE_PATH"
