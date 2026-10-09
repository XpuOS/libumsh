#!/usr/bin/env bash
set -euo pipefail

required_params=(
    uvm_debug_external_map
    uvm_external_override_length
    uvm_external_override_page_size
    uvm_external_override_va_start
    uvm_external_override_va_size
    uvm_external_override_cached
    uvm_external_override_aperture
    uvm_external_override_host_start
    uvm_external_override_host_size
    uvm_external_override_host_length
)

if ! grep -q '^nvidia_uvm ' /proc/modules; then
    echo "nvidia_uvm is not loaded" >&2
    exit 1
fi

for param in "${required_params[@]}"; do
    if [[ ! -e "/sys/module/nvidia_uvm/parameters/${param}" ]]; then
        echo "missing kernel parameter: ${param}" >&2
        exit 1
    fi
done

echo "nvidia_uvm custom external override parameters are present"
