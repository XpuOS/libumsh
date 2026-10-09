#!/usr/bin/env bash
set -euo pipefail

ogkm_source=""
build_dir=""
output_dir=""
jobs="${JOBS:-$(nproc)}"
readonly expected_ogkm_version="590.48.01"
readonly expected_ogkm_commit="2ccbad25e1af6a6ee6f38cf569f89f8b65d658ab"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ogkm-source)
            ogkm_source="$2"
            shift 2
            ;;
        --build-dir)
            build_dir="$2"
            shift 2
            ;;
        --output-dir)
            output_dir="$2"
            shift 2
            ;;
        --jobs)
            jobs="$2"
            shift 2
            ;;
        *)
            echo "usage: $0 --ogkm-source <path> [--build-dir <path>] [--output-dir <path>] [--jobs N]" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${ogkm_source}" ]]; then
    echo "--ogkm-source is required" >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ -z "${build_dir}" ]]; then
    build_dir="${repo_root}/build/work"
fi

if [[ -z "${output_dir}" ]]; then
    output_dir="${repo_root}/build/out"
fi

if [[ ! -d "${ogkm_source}" ]]; then
    echo "open-gpu-kernel-modules source not found: ${ogkm_source}" >&2
    exit 1
fi

if [[ ! -f "${ogkm_source}/Makefile" ||
      ! -f "${ogkm_source}/version.mk" ||
      ! -d "${ogkm_source}/kernel-open" ]]; then
    echo "invalid open-gpu-kernel-modules source tree: ${ogkm_source}" >&2
    exit 1
fi

actual_version=$(
    awk '$1 == "NVIDIA_VERSION" && $2 == "=" {print $3; exit}' \
        "${ogkm_source}/version.mk"
)
if [[ "${actual_version}" != "${expected_ogkm_version}" ]]; then
    echo "open-gpu-kernel-modules version mismatch: expected ${expected_ogkm_version}, got ${actual_version:-unknown}" >&2
    exit 1
fi

if ! git -C "${ogkm_source}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "open-gpu-kernel-modules must be a local git checkout at ${expected_ogkm_commit}" >&2
    exit 1
fi

ogkm_top=$(git -C "${ogkm_source}" rev-parse --show-toplevel)
if [[ "$(readlink -f "${ogkm_source}")" != "$(readlink -f "${ogkm_top}")" ]]; then
    echo "--ogkm-source must name the open-gpu-kernel-modules checkout root" >&2
    exit 1
fi

actual_commit=$(git -C "${ogkm_source}" rev-parse --verify 'HEAD^{commit}')
if [[ "${actual_commit}" != "${expected_ogkm_commit}" ]]; then
    echo "open-gpu-kernel-modules commit mismatch: expected ${expected_ogkm_commit}, got ${actual_commit}" >&2
    exit 1
fi

if [[ -n "$(git -C "${ogkm_source}" status --porcelain --untracked-files=all)" ]]; then
    echo "open-gpu-kernel-modules checkout must be clean at ${expected_ogkm_commit}" >&2
    exit 1
fi

mkdir -p "${build_dir}" "${output_dir}"

work_tree="${build_dir}/open-gpu-kernel-modules"
rm -rf "${work_tree}"
mkdir -p "${work_tree}"

rsync -a \
  --delete \
  --exclude='.git' \
  --exclude='.cache' \
  --exclude='.vscode' \
  --exclude='compile_commands.json' \
  "${ogkm_source}/" "${work_tree}/"

rsync -a "${repo_root}/overlay/" "${work_tree}/"

# Source checkouts used for reproducible builds can still contain stale kernel
# objects.  Clean the copied tree after applying the overlay so the patched UVM
# sources, rather than an older nvidia-uvm.o, are guaranteed to enter the KO.
make -C "${work_tree}" clean
make -C "${work_tree}" modules NV_KERNEL_MODULES="nvidia nvidia-uvm" -j"${jobs}"

cp "${work_tree}/kernel-open/nvidia-uvm.ko" "${output_dir}/"

module_path="${output_dir}/nvidia-uvm.ko"
module_version=$(modinfo -F version "${module_path}")
if [[ "${module_version}" != "${expected_ogkm_version}" ]]; then
    echo "built module version mismatch: expected ${expected_ogkm_version}, got ${module_version:-unknown}" >&2
    exit 1
fi

module_kernel_release=$(modinfo -F vermagic "${module_path}" | awk '{print $1}')
running_kernel_release=$(uname -r)
if [[ "${module_kernel_release}" != "${running_kernel_release}" ]]; then
    echo "built module vermagic mismatch: expected ${running_kernel_release}, got ${module_kernel_release:-unknown}" >&2
    exit 1
fi

module_params=$(modinfo -p "${module_path}")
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

for param in "${required_params[@]}"; do
    if [[ "${module_params}" != *"${param}:"* ]]; then
        echo "built module is missing parameter: ${param}" >&2
        exit 1
    fi
done

echo "BUILD_OUTPUT=${module_path}"
