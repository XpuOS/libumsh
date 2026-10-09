#!/usr/bin/env bash
set -euo pipefail

module_name="arm64_attr_mmap"
module_path="${1:-}"
device_path="/dev/arm64_attr_mmap"

if [[ -z "${module_path}" ]]; then
    echo "usage: $0 <path-to-arm64_attr_mmap.ko>" >&2
    exit 2
fi

if [[ ! -f "${module_path}" ]]; then
    echo "module not found: ${module_path}" >&2
    exit 1
fi

if grep -q "^${module_name} " /proc/modules; then
    echo "${module_name} is already loaded; refusing to replace it" >&2
    exit 1
fi

if [[ -e "${device_path}" ]]; then
    echo "${device_path} already exists while ${module_name} is not loaded" >&2
    echo "resolve the stale device state before loading the module" >&2
    exit 1
fi

sudo insmod "${module_path}"
if command -v udevadm >/dev/null 2>&1; then
    udevadm settle
fi

if ! grep -q "^${module_name} " /proc/modules; then
    echo "${module_name} did not become loaded" >&2
    exit 1
fi

if [[ ! -c "${device_path}" ]]; then
    echo "${module_name} loaded, but ${device_path} is not a character device" >&2
    exit 1
fi

echo "loaded ${module_path}; device: ${device_path}"
