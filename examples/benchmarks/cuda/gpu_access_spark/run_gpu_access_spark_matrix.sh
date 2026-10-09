#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${script_dir}"
# shellcheck disable=SC1091
source "${script_dir}/../uvm_reload_guard.sh"

binary="./benchmark_cuda_gpu_access_spark"
buffer_bytes=$((1024 * 1024 * 1024))
warmup_divisor=10
min_warmup_iterations=2
uvm_module_path="${UVM_MODULE_PATH:-}"
reload_uvm=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary)
            binary="$2"
            shift 2
            ;;
        --buffer-bytes)
            buffer_bytes="$2"
            shift 2
            ;;
        --warmup-divisor)
            warmup_divisor="$2"
            shift 2
            ;;
        --min-warmup-iterations)
            min_warmup_iterations="$2"
            shift 2
            ;;
        --reload-uvm)
            reload_uvm=1
            shift
            ;;
        --uvm-module)
            uvm_module_path="$2"
            shift 2
            ;;
        *)
            echo "usage: $0 [--binary PATH] [--buffer-bytes N] [--warmup-divisor N] [--min-warmup-iterations N] [--reload-uvm --uvm-module PATH]" >&2
            exit 2
            ;;
    esac
done

if [[ ! -x "${binary}" ]]; then
    echo "benchmark binary not found or not executable: ${binary}" >&2
    echo "tip: pass --binary <path/to/benchmark_cuda_gpu_access_spark>" >&2
    exit 2
fi

timestamp=$(date +%F_%H%M%S)
outdir="results/${timestamp}_gpu_access_spark_matrix"
mkdir -p "${outdir}"

sudo -v

override_parameters=(
    uvm_external_override_length
    uvm_external_override_page_size
    uvm_external_override_va_start
    uvm_external_override_va_size
    uvm_external_override_host_start
    uvm_external_override_host_size
    uvm_external_override_host_length
    uvm_external_override_cached
    uvm_external_override_aperture
    uvm_debug_external_map
    uvm_debug_external_correlate
    uvm_debug_populate_pageable
    uvm_register_force_host_mirror
)
declare -A active_parameter_values=()
active_parameter_names=()
active_parameters_captured=0

set_param() {
    local name="$1"
    local value="$2"
    echo "${value}" | sudo tee "/sys/module/nvidia_uvm/parameters/${name}" >/dev/null
}

reset_override_parameters() {
    set_param uvm_external_override_length 0 || true
    set_param uvm_external_override_page_size 0 || true
    set_param uvm_external_override_va_start 0 || true
    set_param uvm_external_override_va_size 0 || true
    set_param uvm_external_override_host_start 0 || true
    set_param uvm_external_override_host_size 0 || true
    set_param uvm_external_override_host_length 0 || true
    set_param uvm_external_override_cached -1 || true
    set_param uvm_external_override_aperture -1 || true
    set_param uvm_debug_external_map 0 || true
    set_param uvm_debug_external_correlate 0 || true
    set_param uvm_debug_populate_pageable 0 || true
    set_param uvm_register_force_host_mirror 0 || true
}

capture_active_parameters() {
    local name
    for name in "${override_parameters[@]}"; do
        [[ -e "/sys/module/nvidia_uvm/parameters/${name}" ]] || continue
        active_parameter_values["${name}"]=$(sudo cat "/sys/module/nvidia_uvm/parameters/${name}")
        active_parameter_names+=("${name}")
    done
    active_parameters_captured=1
}

restore_active_parameters() {
    [[ "${active_parameters_captured}" -eq 1 ]] || return 0
    local name status=0
    for name in "${active_parameter_names[@]}"; do
        set_param "${name}" "${active_parameter_values[${name}]}" || status=1
    done
    return "${status}"
}

on_exit() {
    local status=$?
    local cleanup_status=0
    trap - EXIT
    set +e
    restore_active_parameters || cleanup_status=1
    if [[ "${reload_uvm}" -eq 1 ]]; then
        uvm_guard_restore || cleanup_status=1
    fi
    if [[ "${cleanup_status}" -ne 0 ]]; then
        echo "failed to restore the original nvidia_uvm state; see ${outdir}/uvm-module-state" >&2
        status=1
    fi
    exit "${status}"
}
trap on_exit EXIT

if [[ "${reload_uvm}" -eq 1 ]]; then
    if [[ -z "${uvm_module_path}" ]]; then
        echo "--reload-uvm requires --uvm-module PATH or UVM_MODULE_PATH" >&2
        exit 2
    fi
    uvm_guard_prepare_reload \
        "${uvm_module_path}" "${outdir}/uvm-module-state"
fi

"${script_dir}/check_kernel_module.sh"
capture_active_parameters

capture_marker_dmesg() {
    local begin_mark="$1"
    local end_mark="$2"
    local out_file="$3"

    sudo env BEGIN_MARK="${begin_mark}" END_MARK="${end_mark}" DMESG_FILE="${out_file}" python3 - <<'PY'
from pathlib import Path
import os
import subprocess

text = subprocess.check_output(["dmesg"], text=True)
begin_mark = os.environ["BEGIN_MARK"]
end_mark = os.environ["END_MARK"]
out = Path(os.environ["DMESG_FILE"])
flag = False
lines = []
for line in text.splitlines():
    if begin_mark in line:
        flag = True
    if flag:
        lines.append(line)
    if end_mark in line and flag:
        break
out.write_text("\n".join(lines) + ("\n" if lines else ""))
PY
}

validate_case() {
    local dmesg_file="$1"
    local expected_va_start="$2"
    local expected_va_size="$3"
    local expected_aperture="$4"
    local expected_cached="$5"

    python3 - "$dmesg_file" "$expected_va_start" "$expected_va_size" "$expected_aperture" "$expected_cached" <<'PY'
import re
import sys
from collections import defaultdict

dmesg_path = sys.argv[1]
expected_va_start = int(sys.argv[2], 0)
expected_va_size = int(sys.argv[3], 0)
expected_aperture = sys.argv[4]
expected_cached = int(sys.argv[5])

pattern = re.compile(
    r"external_map_override_applied.*va_start=(0x[0-9a-fA-F]+).*va_size=(0x[0-9a-fA-F]+).*"
    r"map_offset=(0x[0-9a-fA-F]+).*map_size=(0x[0-9a-fA-F]+).*page_size=(0x[0-9a-fA-F]+).*"
    r"decoded_aperture=([A-Z_]+).*cached_guess=([01])"
)

intervals_by_va = defaultdict(list)
with open(dmesg_path, "r", encoding="utf-8") as f:
    for line in f:
        m = pattern.search(line)
        if not m:
            continue
        va_start, va_size, map_offset, map_size, page_size, aperture, cached = m.groups()
        va_base = int(va_start, 16)
        if va_base != expected_va_start:
            continue
        if int(va_size, 16) != expected_va_size:
            continue
        if aperture != expected_aperture:
            continue
        if int(cached) != expected_cached:
            continue
        start = int(map_offset, 16)
        end = start + int(map_size, 16)
        intervals_by_va[va_base].append((start, end, int(page_size, 16)))

if not intervals_by_va:
    print("PTE_VERIFY=FAIL reason=no_matching_override_records")
    print("No matching override_applied records in marker window.")
    sys.exit(1)

best = None
best_cov = -1
for va_base, entries in intervals_by_va.items():
    uniq = sorted(set(entries))
    cov = 0
    cursor = 0
    merged = []
    for start, end, page_size in uniq:
        if not merged:
            merged.append((start, end, page_size))
            cov += end - start
            cursor = end
        elif start > cursor:
            merged.append((start, end, page_size))
            cov += end - start
            cursor = end
        else:
            prev_start, prev_end, prev_ps = merged[-1]
            if end > prev_end:
                cov += end - prev_end
                merged[-1] = (prev_start, end, prev_ps)
                cursor = end
    if cov > best_cov:
        best_cov = cov
        best = (va_base, merged)

va_base, merged = best
print(f"VA_BASE=0x{va_base:x}")
for start, end, page_size in merged:
    print(f"INTERVAL=0x{start:x}-0x{end:x} page_size=0x{page_size:x}")
print(f"TOTAL_INTERVAL_BYTES=0x{best_cov:x}")
print(f"EXPECTED_VA_SIZE=0x{expected_va_size:x}")
if best_cov < expected_va_size:
    print("PTE_VERIFY=FAIL reason=incomplete_coverage")
    sys.exit(2)
print("PTE_VERIFY=PASS")
PY
}

append_summary() {
    local raw_csv="$1"
    local summary_csv="$2"
    local cache_mode="$3"
    local aperture_mode="$4"

    python3 - "$raw_csv" "$summary_csv" "$cache_mode" "$aperture_mode" <<'PY'
import csv
import os
import sys

raw_csv = sys.argv[1]
summary_csv = sys.argv[2]
cache_mode = sys.argv[3]
aperture_mode = sys.argv[4]

rows = []
with open(raw_csv, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append({
            "size": int(row["size_bytes"]),
            "iterations": int(row["iterations"]),
            "warmup_iterations": int(row["warmup_iterations"]),
            "cached_config": cache_mode,
            "coh_config": aperture_mode,
            "type": row["type"],
            "total_ms": row["total_ms"],
            "avg_ms": row["avg_ms"],
            "bandwidth_gb_s": row["bandwidth_gb_s"],
        })

exists = os.path.exists(summary_csv)
with open(summary_csv, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "size",
            "iterations",
            "warmup_iterations",
            "cached_config",
            "coh_config",
            "type",
            "total_ms",
            "avg_ms",
            "bandwidth_gb_s",
        ],
    )
    if not exists:
        writer.writeheader()
    writer.writerows(rows)
PY
}

run_config() {
    local aperture_mode="$1"
    local cache_mode="$2"
    local label="${aperture_mode}_${cache_mode}"

    local aperture_override expected_aperture
    case "${aperture_mode}" in
        coh)
            aperture_override=0
            expected_aperture="SYS_COH"
            ;;
        noncoh)
            aperture_override=1
            expected_aperture="SYS_NONCOH"
            ;;
        *)
            echo "bad aperture mode: ${aperture_mode}" >&2
            exit 2
            ;;
    esac

    local cached_override expected_cached
    case "${cache_mode}" in
        cached)
            cached_override=1
            expected_cached=1
            ;;
        uncached)
            cached_override=0
            expected_cached=0
            ;;
        *)
            echo "bad cache mode: ${cache_mode}" >&2
            exit 2
            ;;
    esac

    local run_file="${outdir}/${label}_run.txt"
    local raw_csv="${outdir}/${label}_raw.csv"
    local dmesg_file="${outdir}/${label}.dmesg.txt"
    local verify_file="${outdir}/${label}.verify.txt"
    local begin_mark="CODEX_GPU_ACCESS_BEGIN_${timestamp}_${label}"
    local end_mark="CODEX_GPU_ACCESS_END_${timestamp}_${label}"
    local host_ptr=""

    reset_override_parameters

    coproc RUNNER {
        exec "${binary}" \
            --pause_before_alloc \
            --buffer_bytes="${buffer_bytes}" \
            --warmup_divisor="${warmup_divisor}" \
            --min_warmup_iterations="${min_warmup_iterations}" \
            --csv_out="${raw_csv}" 2>&1
    }
    # Preserve these before Bash unsets the named coprocess variables at exit.
    # shellcheck disable=SC2153
    local runner_pid="${RUNNER_PID}"
    local runner_write_fd runner_read_fd
    exec {runner_write_fd}>&"${RUNNER[1]}"
    exec {runner_read_fd}<&"${RUNNER[0]}"

    : > "${run_file}"
    while IFS= read -r line <&${runner_read_fd}; do
        echo "${line}" >> "${run_file}"
        if [[ "${line}" == "pause_before_alloc=1" ]]; then
            break
        fi
    done

    set_param uvm_debug_external_map 1
    set_param uvm_external_override_length 0
    set_param uvm_external_override_page_size 2097152
    set_param uvm_external_override_va_start 0
    set_param uvm_external_override_va_size "${buffer_bytes}"
    set_param uvm_external_override_host_start 0
    set_param uvm_external_override_host_size 0
    set_param uvm_external_override_host_length 0
    set_param uvm_external_override_cached "${cached_override}"
    set_param uvm_external_override_aperture "${aperture_override}"

    sudo sh -c "echo ${begin_mark} > /dev/kmsg"
    printf '\n' >&${runner_write_fd} || true
    exec {runner_write_fd}>&-

    while IFS= read -r line <&${runner_read_fd}; do
        echo "${line}" >> "${run_file}"
        if [[ "${line}" =~ ^host_ptr=(0x[0-9a-fA-F]+)$ ]]; then
            host_ptr="${BASH_REMATCH[1]}"
        fi
    done
    exec {runner_read_fd}<&-
    set +e
    wait "${runner_pid}"
    local runner_status=$?
    set -e
    sudo sh -c "echo ${end_mark} > /dev/kmsg"

    capture_marker_dmesg "${begin_mark}" "${end_mark}" "${dmesg_file}"

    local pte_status="FAIL"
    if [[ -n "${host_ptr}" ]] &&
       validate_case "${dmesg_file}" "${host_ptr}" "${buffer_bytes}" \
                     "${expected_aperture}" "${expected_cached}" > "${verify_file}" 2>&1; then
        pte_status="PASS"
    elif [[ -z "${host_ptr}" ]]; then
        echo "PTE_VERIFY=FAIL reason=missing_host_ptr" > "${verify_file}"
    fi

    local payload_status="FAIL"
    if [[ "${runner_status}" -eq 0 ]] && grep -qx 'PAYLOAD_VERIFY=PASS' "${run_file}"; then
        payload_status="PASS"
    fi

    echo "PTE_VERIFY=${pte_status} case=${label} evidence=${verify_file}"
    echo "PAYLOAD_VERIFY=${payload_status} case=${label} evidence=${run_file} binary_exit=${runner_status}"
    if [[ "${pte_status}" != "PASS" || "${payload_status}" != "PASS" ]]; then
        return 1
    fi

    append_summary "${raw_csv}" "${outdir}/summary.csv" "${cache_mode}" "${aperture_mode}"
}

run_config coh cached
run_config coh uncached
run_config noncoh cached
run_config noncoh uncached

plot_file="${outdir}/gpu_access_spark_latency.png"
if python3 "${script_dir}/plot_gpu_access_spark.py" "${outdir}/summary.csv" --out "${plot_file}" > "${outdir}/plot.log" 2>&1; then
    echo "PLOT=${plot_file}"
else
    echo "plot generation failed; see ${outdir}/plot.log" >&2
fi

echo "OUTDIR=${outdir}"
echo "SUMMARY=${outdir}/summary.csv"
