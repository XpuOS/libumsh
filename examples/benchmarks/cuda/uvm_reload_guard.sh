#!/usr/bin/env bash

# Source this file from a Bash runner. It implements a conservative, reversible
# nvidia_uvm swap. Call uvm_guard_prepare_reload before loading a test module and
# uvm_guard_restore from the runner's EXIT trap.

UMSH_UVM_GUARD_RESTORE_REQUIRED=0
UMSH_UVM_GUARD_ORIGINAL_LOADED=0
UMSH_UVM_GUARD_ORIGINAL_PATH=""
UMSH_UVM_GUARD_ORIGINAL_SRCVERSION=""
UMSH_UVM_GUARD_ORIGINAL_SHA256=""
UMSH_UVM_GUARD_STATE_DIR=""

uvm_guard_is_loaded() {
    grep -q '^nvidia_uvm ' /proc/modules
}

uvm_guard_capture_parameters() {
    local destination="$1"
    local parameter_root="/sys/module/nvidia_uvm/parameters"
    mkdir -p "${destination}"
    : > "${destination}/names"

    [[ -d "${parameter_root}" ]] || return 0

    local name
    while IFS= read -r name; do
        if [[ ! "${name}" =~ ^[A-Za-z0-9_]+$ ]]; then
            echo "unsafe nvidia_uvm parameter name: ${name}" >&2
            return 1
        fi
        # The destination is user-owned; sudo is required only to read sysfs.
        # shellcheck disable=SC2024
        if ! sudo cat "${parameter_root}/${name}" > "${destination}/${name}"; then
            echo "cannot capture nvidia_uvm parameter: ${name}" >&2
            return 1
        fi
        printf '%s\n' "${name}" >> "${destination}/names"
    done < <(find "${parameter_root}" -maxdepth 1 -type f -printf '%f\n' | sort)
}

uvm_guard_record_loaded_identity() {
    local destination="$1"
    local module_path="$2"
    {
        printf 'proc_modules='
        awk '$1 == "nvidia_uvm" {print; found=1} END {if (!found) print "UNLOADED"}' /proc/modules
        printf 'module_path=%s\n' "${module_path}"
        printf 'module_sha256='
        sha256sum "${module_path}" | awk '{print $1}'
        printf 'loaded_srcversion='
        sudo cat /sys/module/nvidia_uvm/srcversion 2>/dev/null || true
        printf 'loaded_version='
        sudo cat /sys/module/nvidia_uvm/version 2>/dev/null || true
        printf 'loaded_taint='
        sudo cat /sys/module/nvidia_uvm/taint 2>/dev/null || true
        printf 'file_srcversion=%s\n' "$(modinfo -F srcversion "${module_path}" | head -n 1)"
        printf 'file_version=%s\n' "$(modinfo -F version "${module_path}" | head -n 1)"
        printf 'file_vermagic=%s\n' "$(modinfo -F vermagic "${module_path}" | head -n 1)"
        printf 'file_signer=%s\n' "$(modinfo -F signer "${module_path}" | head -n 1)"
    } > "${destination}"
}

uvm_guard_prepare_reload() {
    local requested_module="$1"
    local state_dir="$2"

    if [[ ! -f "${requested_module}" ]]; then
        echo "module not found: ${requested_module}" >&2
        return 1
    fi
    requested_module=$(readlink -f "${requested_module}")
    mkdir -p "${state_dir}"
    UMSH_UVM_GUARD_STATE_DIR="${state_dir}"

    if uvm_guard_is_loaded; then
        UMSH_UVM_GUARD_ORIGINAL_LOADED=1
        local module_line refcount module_state
        module_line=$(awk '$1 == "nvidia_uvm" {print; exit}' /proc/modules)
        refcount=$(awk '$1 == "nvidia_uvm" {print $3; exit}' /proc/modules)
        module_state=$(awk '$1 == "nvidia_uvm" {print $5; exit}' /proc/modules)
        if [[ "${refcount}" != "0" || "${module_state}" != "Live" ]]; then
            echo "automatic nvidia_uvm reload refused: original module must be Live with refcount 0 (state=${module_state}, refcount=${refcount})" >&2
            echo "perform module setup externally and run without --reload-uvm" >&2
            return 1
        fi

        local original_path
        original_path=$(modinfo -n nvidia_uvm 2>/dev/null || true)
        if [[ -z "${original_path}" || "${original_path}" == "(builtin)" ||
              ! -f "${original_path}" ]]; then
            echo "automatic nvidia_uvm reload refused: installed original module path is not recoverable" >&2
            echo "perform module setup externally and run without --reload-uvm" >&2
            return 1
        fi
        original_path=$(readlink -f "${original_path}")

        local loaded_srcversion file_srcversion
        loaded_srcversion=$(sudo cat /sys/module/nvidia_uvm/srcversion 2>/dev/null || true)
        file_srcversion=$(modinfo -F srcversion "${original_path}" 2>/dev/null | head -n 1)
        if [[ -z "${loaded_srcversion}" || -z "${file_srcversion}" ||
              "${loaded_srcversion}" != "${file_srcversion}" ]]; then
            echo "automatic nvidia_uvm reload refused: loaded module identity does not match ${original_path}" >&2
            echo "loaded srcversion=${loaded_srcversion:-unknown}, file srcversion=${file_srcversion:-unknown}" >&2
            echo "perform module setup externally and run without --reload-uvm" >&2
            return 1
        fi

        UMSH_UVM_GUARD_ORIGINAL_PATH="${original_path}"
        UMSH_UVM_GUARD_ORIGINAL_SRCVERSION="${loaded_srcversion}"
        UMSH_UVM_GUARD_ORIGINAL_SHA256=$(sha256sum "${original_path}" | awk '{print $1}')
        uvm_guard_record_loaded_identity \
            "${state_dir}/original-module.txt" "${original_path}"
        uvm_guard_capture_parameters "${state_dir}/original-parameters"
        local parameter_name
        while IFS= read -r parameter_name; do
            [[ -n "${parameter_name}" ]] || continue
            if ! modinfo -F parm "${original_path}" | cut -d: -f1 |
                 awk -v expected="${parameter_name}" \
                     '$0 == expected {found=1} END {exit !found}'; then
                echo "automatic nvidia_uvm reload refused: ${parameter_name} cannot be supplied when restoring the original module" >&2
                echo "perform module setup externally and run without --reload-uvm" >&2
                return 1
            fi
        done < "${state_dir}/original-parameters/names"
        printf '%s\n' "${module_line}" > "${state_dir}/original-proc-modules.txt"
    else
        printf 'proc_modules=UNLOADED\nmodule_path=NONE\n' \
            > "${state_dir}/original-module.txt"
    fi

    {
        printf 'module_path=%s\n' "${requested_module}"
        printf 'module_sha256='
        sha256sum "${requested_module}" | awk '{print $1}'
        printf 'file_srcversion=%s\n' "$(modinfo -F srcversion "${requested_module}" | head -n 1)"
        printf 'file_version=%s\n' "$(modinfo -F version "${requested_module}" | head -n 1)"
        printf 'file_vermagic=%s\n' "$(modinfo -F vermagic "${requested_module}" | head -n 1)"
    } > "${state_dir}/requested-module.txt"

    # From here onward every caller exit must attempt restoration, including an
    # insmod failure after the original module has already been removed.
    UMSH_UVM_GUARD_RESTORE_REQUIRED=1
    if [[ "${UMSH_UVM_GUARD_ORIGINAL_LOADED}" -eq 1 ]]; then
        sudo rmmod nvidia_uvm
    fi
    sudo insmod "${requested_module}"

    if ! uvm_guard_is_loaded; then
        echo "patched nvidia_uvm did not become loaded" >&2
        return 1
    fi
    uvm_guard_record_loaded_identity \
        "${state_dir}/active-test-module.txt" "${requested_module}"
}

uvm_guard_restore_original_parameters() {
    local parameter_dir="${UMSH_UVM_GUARD_STATE_DIR}/original-parameters"
    local -a module_arguments=()
    local name value

    while IFS= read -r name; do
        [[ -n "${name}" ]] || continue
        value=$(<"${parameter_dir}/${name}")
        module_arguments+=("${name}=${value}")
    done < "${parameter_dir}/names"

    sudo insmod "${UMSH_UVM_GUARD_ORIGINAL_PATH}" "${module_arguments[@]}"
}

uvm_guard_verify_restoration() {
    if [[ "${UMSH_UVM_GUARD_ORIGINAL_LOADED}" -eq 0 ]]; then
        ! uvm_guard_is_loaded
        return
    fi

    uvm_guard_is_loaded || return 1
    local restored_srcversion restored_sha256
    restored_srcversion=$(sudo cat /sys/module/nvidia_uvm/srcversion 2>/dev/null || true)
    restored_sha256=$(sha256sum "${UMSH_UVM_GUARD_ORIGINAL_PATH}" | awk '{print $1}')
    [[ "${restored_srcversion}" == "${UMSH_UVM_GUARD_ORIGINAL_SRCVERSION}" ]] || return 1
    [[ "${restored_sha256}" == "${UMSH_UVM_GUARD_ORIGINAL_SHA256}" ]] || return 1

    local parameter_dir="${UMSH_UVM_GUARD_STATE_DIR}/original-parameters"
    local name expected actual
    while IFS= read -r name; do
        [[ -n "${name}" ]] || continue
        [[ -f "/sys/module/nvidia_uvm/parameters/${name}" ]] || return 1
        expected=$(<"${parameter_dir}/${name}")
        actual=$(sudo cat "/sys/module/nvidia_uvm/parameters/${name}")
        [[ "${actual}" == "${expected}" ]] || return 1
    done < "${parameter_dir}/names"
}

uvm_guard_restore() {
    [[ "${UMSH_UVM_GUARD_RESTORE_REQUIRED}" -eq 1 ]] || return 0

    local restore_log="${UMSH_UVM_GUARD_STATE_DIR}/restore.txt"
    local restore_status=0
    {
        printf 'restore_started=%s\n' "$(date --iso-8601=seconds)"
        if uvm_guard_is_loaded; then
            local refcount
            refcount=$(awk '$1 == "nvidia_uvm" {print $3; exit}' /proc/modules)
            if [[ "${refcount}" != "0" ]]; then
                echo "cannot unload test nvidia_uvm: refcount=${refcount}"
                restore_status=1
            elif ! sudo rmmod nvidia_uvm; then
                echo "failed to unload test nvidia_uvm"
                restore_status=1
            fi
        fi

        if [[ "${restore_status}" -eq 0 &&
              "${UMSH_UVM_GUARD_ORIGINAL_LOADED}" -eq 1 ]]; then
            local current_sha256
            current_sha256=$(sha256sum "${UMSH_UVM_GUARD_ORIGINAL_PATH}" | awk '{print $1}')
            if [[ "${current_sha256}" != "${UMSH_UVM_GUARD_ORIGINAL_SHA256}" ]]; then
                echo "original module file changed during the run; refusing a different binary"
                restore_status=1
            elif ! uvm_guard_restore_original_parameters; then
                echo "failed to reload original nvidia_uvm with its captured parameters"
                echo "attempting to restore the original binary with module defaults"
                if sudo insmod "${UMSH_UVM_GUARD_ORIGINAL_PATH}"; then
                    echo "original binary restored with defaults, but exact parameter restoration failed"
                else
                    echo "failed to restore even the original binary with defaults"
                fi
                restore_status=1
            fi
        fi

        if [[ "${restore_status}" -eq 0 ]] && ! uvm_guard_verify_restoration; then
            echo "restored nvidia_uvm identity or parameters do not match the captured state"
            restore_status=1
        fi

        if [[ "${restore_status}" -eq 0 ]]; then
            UMSH_UVM_GUARD_RESTORE_REQUIRED=0
            echo "restore_status=PASS"
        else
            echo "restore_status=FAIL"
        fi
        printf 'restore_finished=%s\n' "$(date --iso-8601=seconds)"
    } > "${restore_log}" 2>&1

    if [[ "${restore_status}" -ne 0 ]]; then
        cat "${restore_log}" >&2
        return 1
    fi
}
