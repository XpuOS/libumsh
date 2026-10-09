#!/usr/bin/env python3
"""Generate or execute canonical or raw policy-transfer correctness matrices."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import fcntl
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_SEEDS = (
    "0x6a09e667f3bcc909",
    "0xbb67ae8584caa73b",
    "0x3c6ef372fe94f82b",
)

GPU_CACHE_POLICIES = ("RuntimeDefault", "Cached", "Uncached")
GPU_COHERENCY_POLICIES = (
    "RuntimeDefault",
    "OneWayCC",
    "TwoWayCC",
    "NoCC",
)
CPU_CACHE_POLICIES = ("WriteBack", "WriteCombined", "Uncached")
BOUNDARY = "IntraKernel"
CUDA_CONTROL_PROTOCOL = (
    "CoherentMappedSystemScopeAtomics_RelaxedWriterIssued"
)
INTEL_CONTROL_PROTOCOL = "BuildDependent"
INTEL_CONTROL_PROTOCOL_BY_ARCH = {
    "LNL": "hybrid_host_flush_lsc_uc_atomic",
    "ARL": "hybrid_host_flush_lsc_uc_atomic",
    "MTL": "hybrid_host_flush_lsc_uc_atomic",
    "RPL": "rpl_system_scope_atomic_host_line_flush",
    "UNSUPPORTED": "none",
}


def control_protocol_for(backend: str) -> str:
    return (
        INTEL_CONTROL_PROTOCOL
        if backend.lower() == "intel"
        else CUDA_CONTROL_PROTOCOL
    )


@dataclasses.dataclass(frozen=True)
class Policy:
    name: str
    taxonomy: str
    implementation_id: str
    binary_name: str
    implementation_arg: str = "Auto"


def canonical_policy_sets(
    backend: str,
) -> tuple[
    tuple[Policy, ...],
    tuple[Policy, ...],
    tuple[Policy, ...],
    tuple[Policy, ...],
]:
    if backend == "intel":
        return (
            (
                Policy(
                    "Alone", "Write-Alone", "intel.cpu.write.alone",
                    "Normal", "Native"
                ),
                Policy(
                    "ThenFlush", "Write-then-Flush",
                    "intel.cpu.clflushopt.flush.fine", "FlushFine", "Fine"
                ),
                Policy(
                    "ThenFlush", "Write-then-Flush",
                    "intel.cpu.wbinvd.flush.coarse", "FlushCoarse", "Coarse"
                ),
                Policy(
                    "Bypass", "Write-Bypass", "", "Bypass"
                ),
            ),
            (
                Policy(
                    "Alone", "Read-Alone", "intel.gpu.read.alone",
                    "Normal", "Native"
                ),
                Policy(
                    "AfterInvalidate", "Read-after-Inval",
                    "intel.gpu.lsc.invalidate.thread", "InvalThread", "Thread"
                ),
                Policy(
                    "AfterInvalidate", "Read-after-Inval",
                    "intel.gpu.lsc.invalidate.block", "InvalBlock", "Block"
                ),
                Policy(
                    "Bypass", "Read-Bypass",
                    "intel.gpu.lsc.load.l1uc_l3uc", "Bypass", "Instruction"
                ),
            ),
            (
                Policy(
                    "Alone", "Write-Alone", "intel.gpu.write.alone",
                    "Normal", "Native"
                ),
                Policy(
                    "ThenFlush", "Write-then-Flush",
                    "intel.gpu.lsc.evict_to_memory.thread", "FlushThread", "Thread"
                ),
                Policy(
                    "ThenFlush", "Write-then-Flush",
                    "intel.gpu.lsc.evict_to_memory.block", "FlushBlock", "Block"
                ),
                Policy(
                    "Bypass", "Write-Bypass",
                    "intel.gpu.lsc.store.l1uc_l3uc", "Bypass", "Instruction"
                ),
            ),
            (
                Policy(
                    "Alone", "Read-Alone", "intel.cpu.read.alone",
                    "Normal", "Native"
                ),
                Policy(
                    "AfterInvalidate", "Read-after-Inval",
                    "intel.cpu.clflushopt.invalidate.fine", "InvalFine", "Fine"
                ),
                Policy(
                    "AfterInvalidate", "Read-after-Inval",
                    "intel.cpu.wbinvd.invalidate.coarse", "InvalCoarse", "Coarse"
                ),
                Policy(
                    "Bypass", "Read-Bypass", "", "Bypass"
                ),
            ),
        )
    return (
        (
            Policy(
                "Alone", "Write-Alone", "cuda.cpu.write.alone", "Normal", "Native"
            ),
            Policy(
                "ThenFlush", "Write-then-Flush", "cuda.cpu.dc.cvac.flush.fine",
                "FlushFine", "Fine"
            ),
            Policy(
                "Bypass", "Write-Bypass", "", "Bypass"
            ),
        ),
        (
            Policy(
                "Alone", "Read-Alone", "cuda.gpu.read.alone", "Normal", "Native"
            ),
            Policy("AfterInvalidate", "Read-after-Inval", "", "InvalThread"),
            Policy("Bypass", "Read-Bypass", "", "Bypass"),
        ),
        (
            Policy(
                "Alone", "Write-Alone", "cuda.gpu.write.alone", "Normal", "Native"
            ),
            Policy("ThenFlush", "Write-then-Flush", "", "FlushThread"),
            Policy("Bypass", "Write-Bypass", "", "Bypass"),
        ),
        (
            Policy(
                "Alone", "Read-Alone", "cuda.cpu.read.alone", "Normal", "Native"
            ),
            Policy(
                "AfterInvalidate", "Read-after-Inval", "cuda.cpu.dc.civac.invalidate.fine",
                "InvalFine", "Fine"
            ),
            Policy(
                "Bypass", "Read-Bypass", "", "Bypass"
            ),
        ),
    )


RAW_CPU_WRITE_POLICIES = (
    Policy(
        "CpuNativeStore", "RAW_EXPERIMENTAL", "cpu.native-store", "NativeStore"
    ),
    Policy(
        "CpuFineFlush", "RAW_EXPERIMENTAL", "cpu.fine-flush", "FineFlush"
    ),
)
RAW_CUDA_READ_POLICIES = (
    Policy("CudaLdGlobal", "RAW_EXPERIMENTAL", "cuda.ld-global", "LdGlobal"),
    Policy("CudaLdCa", "RAW_EXPERIMENTAL", "cuda.ld-global-ca", "LdCa"),
    Policy("CudaLdCg", "RAW_EXPERIMENTAL", "cuda.ld-global-cg", "LdCg"),
    Policy("CudaLdCv", "RAW_EXPERIMENTAL", "cuda.ld-global-cv", "LdCv"),
)
RAW_CUDA_WRITE_POLICIES = tuple(
    Policy(
        f"{display}{fence_display}",
        "RAW_EXPERIMENTAL",
        f"{implementation}{fence_suffix}",
        f"{binary}:{fence_binary}",
    )
    for display, implementation, binary in (
        ("CudaStGlobal", "cuda.st-global", "StGlobal"),
        ("CudaStCg", "cuda.st-global-cg", "StCg"),
        ("CudaStWt", "cuda.st-global-wt", "StWt"),
    )
    for fence_display, fence_suffix, fence_binary in (
        ("", "", "None"),
        ("DeviceFence", "-device-fence", "DeviceFence"),
        ("SystemFence", "-system-fence", "SystemFence"),
    )
)
RAW_CPU_READ_POLICIES = (
    Policy(
        "CpuNativeLoad", "RAW_EXPERIMENTAL", "cpu.native-load", "NativeLoad"
    ),
    Policy(
        "CpuFineInvalidate", "RAW_EXPERIMENTAL", "cpu.fine-invalidate",
        "FineInvalidate"
    ),
)


CSV_FIELDS = (
    "cell",
    "backend",
    "matrix_kind",
    "result_scope",
    "implementation_id",
    "write_implementation_id",
    "read_implementation_id",
    "boundary",
    "control_protocol",
    "direction",
    "producer",
    "consumer",
    "write_taxonomy",
    "write_type",
    "read_taxonomy",
    "read_type",
    "cpu_cache",
    "gpu_cache",
    "gpu_coherency_requested",
    "gpu_coherency",
    "data_backing",
    "page_size",
    "shareability",
    "seed",
    "bytes",
    "rounds",
    "supported",
    "executed",
    "exit_code",
    "status",
    "result",
    "reason",
    "duration_seconds",
    "log_path",
    "command",
    "result_line",
    "mapping_evidence",
)

RESERVED_EXTRA_FLAGS = frozenset(
    {
        "--direction",
        "--matrix_kind",
        "--write_type",
        "--read_type",
        "--write_implementation",
        "--read_implementation",
        "--raw_cpu_write",
        "--raw_cpu_read",
        "--raw_cuda_read",
        "--raw_cuda_write",
        "--raw_cuda_post_write",
        "--cpu_cache",
        "--gpu_cache",
        "--gpu_coherency",
        "--data_backing",
        "--page_size",
        "--shareability",
        "--bytes",
        "--rounds",
        "--seed",
        "--device",
        "--log_dir",
        "--alsologtostderr",
        "--allow_unsupported_concurrent",
        "--list_policies",
    }
)


@dataclasses.dataclass(frozen=True)
class MatrixCase:
    matrix_kind: str
    direction: str
    producer: str
    consumer: str
    write: Policy
    read: Policy
    cpu_cache: str
    gpu_cache: str
    gpu_coherency: str
    seed: int


def parse_unsigned(value: str, *, bits: int, name: str) -> int:
    try:
        parsed = int(value, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"{name} must be an integer (decimal or 0x-prefixed)"
        ) from error
    if parsed < 0 or parsed >= (1 << bits):
        raise argparse.ArgumentTypeError(
            f"{name} must be in the range 0..{(1 << bits) - 1}"
        )
    return parsed


def parse_bytes(value: str) -> int:
    parsed = parse_unsigned(value, bits=64, name="bytes")
    if parsed == 0 or parsed % 8 != 0:
        raise argparse.ArgumentTypeError("bytes must be a positive multiple of 8")
    return parsed


def parse_rounds(value: str) -> int:
    parsed = parse_unsigned(value, bits=32, name="rounds")
    if parsed == 0:
        raise argparse.ArgumentTypeError("rounds must be positive")
    return parsed


def parse_cell(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cell must be a positive decimal matrix ordinal"
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "cell must be a positive decimal matrix ordinal"
        )
    return parsed


def parse_positive_seconds(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "case timeout must be a number of seconds"
        ) from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(
            "case timeout must be a finite positive number"
        )
    return parsed


def parse_seeds(values: Sequence[str]) -> list[int]:
    seeds: list[int] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                seeds.append(parse_unsigned(item, bits=64, name="seed"))
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def validate_extra_args(values: Sequence[str]) -> None:
    for value in values:
        if not value.startswith("--"):
            raise argparse.ArgumentTypeError(
                f"extra binary argument must begin with '--': {value}"
            )
        flag = value.split("=", 1)[0]
        if flag in RESERVED_EXTRA_FLAGS:
            raise argparse.ArgumentTypeError(
                f"--extra-arg cannot override matrix coordinate {flag}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write a CSV containing a canonical policy or raw primitive matrix. "
            "With --execute, run every statically supported cell and retain "
            "exit 0/1/2 results plus a raw per-cell log."
        )
    )
    parser.add_argument("--backend", choices=("intel", "cuda"), required=True)
    parser.add_argument(
        "--matrix-kind",
        choices=("canonical", "raw"),
        default="canonical",
        help=(
            "canonical emits only the paper policy taxonomy; raw emits "
            "CUDA instruction/fence characterization rows"
        ),
    )
    parser.add_argument(
        "--binary",
        help=(
            "policy-transfer executable; required with --execute. In plan "
            "mode the backend's conventional binary name is used if omitted"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output CSV (default: "
            "policy_matrix_<backend>_<matrix-kind>.csv)"
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=list(DEFAULT_SEEDS),
        metavar="SEED",
        help="decimal/hex seeds, separated by spaces or commas",
    )
    parser.add_argument("--rounds", type=parse_rounds, default=20)
    parser.add_argument("--bytes", dest="byte_count", type=parse_bytes, default=65536)
    parser.add_argument("--device", type=int, default=0, help="backend device index")
    parser.add_argument(
        "--case-timeout-seconds",
        type=parse_positive_seconds,
        default=300.0,
        help="outer wall-clock limit for one binary invocation (default: 300)",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "extra binary argument, repeatable; for an argument beginning "
            "with '-', use --extra-arg=--timeout_ms=10000"
        ),
    )
    parser.add_argument(
        "--cell",
        action="append",
        type=parse_cell,
        default=[],
        metavar="ORDINAL",
        help=(
            "execute only this matrix cell ordinal; repeat to select multiple "
            "cells. The CSV still contains the complete matrix."
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute supported cells; otherwise only write the matrix plan",
    )
    parser.add_argument(
        "--cuda-patched-uvm",
        action="store_true",
        help=(
            "enable CUDA ExternalHost cells that require the patched UVM "
            "gpu-cache/coherency bind extension and kernel-log evidence"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing CSV and reuse its log directory",
    )
    return parser


def matrix_cases(
    backend: str, matrix_kind: str, seeds: Sequence[int]
) -> Iterable[MatrixCase]:
    if matrix_kind == "canonical":
        cpu_write_policies, gpu_read_policies, gpu_write_policies, cpu_read_policies = (
            canonical_policy_sets(backend)
        )
    else:
        cpu_write_policies = RAW_CPU_WRITE_POLICIES
        gpu_read_policies = RAW_CUDA_READ_POLICIES
        gpu_write_policies = RAW_CUDA_WRITE_POLICIES
        cpu_read_policies = RAW_CPU_READ_POLICIES

    for cpu_cache in CPU_CACHE_POLICIES:
        for gpu_cache in GPU_CACHE_POLICIES:
            for gpu_coherency in GPU_COHERENCY_POLICIES:
                for write in cpu_write_policies:
                    for read in gpu_read_policies:
                        for seed in seeds:
                            yield MatrixCase(
                                matrix_kind=matrix_kind,
                                direction="cpu_to_gpu",
                                producer="CPU",
                                consumer="GPU",
                                write=write,
                                read=read,
                                cpu_cache=cpu_cache,
                                gpu_cache=gpu_cache,
                                gpu_coherency=gpu_coherency,
                                seed=seed,
                            )

    for cpu_cache in CPU_CACHE_POLICIES:
        for gpu_cache in GPU_CACHE_POLICIES:
            for gpu_coherency in GPU_COHERENCY_POLICIES:
                for write in gpu_write_policies:
                    for read in cpu_read_policies:
                        for seed in seeds:
                            yield MatrixCase(
                                matrix_kind=matrix_kind,
                                direction="gpu_to_cpu",
                                producer="GPU",
                                consumer="CPU",
                                write=write,
                                read=read,
                                cpu_cache=cpu_cache,
                                gpu_cache=gpu_cache,
                                gpu_coherency=gpu_coherency,
                                seed=seed,
                            )


def support_for(
    backend: str, case: MatrixCase, cuda_patched_uvm: bool = False
) -> tuple[bool, str]:
    cpu_bypass = (
        case.direction == "cpu_to_gpu" and case.write.name == "Bypass"
    ) or (
        case.direction == "gpu_to_cpu" and case.read.name == "Bypass"
    )
    if case.matrix_kind == "canonical" and cpu_bypass:
        return False, "CPU_bypass_requires_registered_DMA"

    if backend == "intel":
        if case.matrix_kind != "canonical":
            return False, "raw_cuda_matrix_is_not_an_intel_interface"
        if case.cpu_cache == "WriteCombined":
            return False, "intel_writecombined_userptr_not_implemented"
        if case.gpu_cache != "RuntimeDefault":
            return False, "intel_gpu_cache_selection_not_implemented"
        if case.gpu_coherency not in ("RuntimeDefault", "OneWayCC"):
            return False, "intel_same_backing_implements_OneWayCC_only"
        if case.read.binary_name == "InvalBlock" or \
                case.write.binary_name == "FlushBlock":
            return False, "block_correctness_requires_multi_work_item_harness"
        if case.direction == "cpu_to_gpu":
            if case.write.binary_name not in {
                "Normal",
                "FlushFine",
                "FlushCoarse",
            }:
                return False, "intel_CPU_write_policy_not_registered"
            if case.read.binary_name not in {
                "Normal",
                "Bypass",
                "InvalThread",
            }:
                return False, "intel_GPU_read_policy_not_registered"
        else:
            if case.write.binary_name not in {
                "Normal",
                "Bypass",
                "FlushThread",
            }:
                return False, "intel_GPU_write_policy_not_registered"
            if case.read.binary_name not in {
                "Normal",
                "InvalFine",
                "InvalCoarse",
            }:
                return False, "intel_CPU_read_policy_not_registered"
    else:
        stock_coordinate = (
            case.gpu_cache == "RuntimeDefault"
            and case.gpu_coherency == "RuntimeDefault"
        )
        patched_coordinate = (
            case.gpu_cache in ("Cached", "Uncached")
            and case.gpu_coherency in ("OneWayCC", "TwoWayCC")
        )
        if case.gpu_coherency == "NoCC":
            return False, "cuda_NoCC_bind_not_implemented"
        if patched_coordinate and not cuda_patched_uvm:
            return False, "cuda_patched_uvm_not_enabled"
        if not stock_coordinate and not patched_coordinate:
            return False, "cuda_gpu_cache_coherency_pair_not_implemented"
        if stock_coordinate and case.cpu_cache == "WriteCombined":
            return False, "stock_cuda_has_no_verified_writecombined_backing"
        if patched_coordinate and case.cpu_cache == "Uncached":
            return False, "patched_cuda_has_no_verified_external_uncached_backing"
        if case.matrix_kind == "canonical":
            if case.direction == "cpu_to_gpu":
                if case.write.binary_name == "FlushCoarse":
                    return False, "no_arm_userspace_coarse_clean"
                if case.read.name == "Bypass":
                    return False, "ptx_cv_is_not_proven_full_cache_bypass"
                if case.read.name == "AfterInvalidate":
                    return False, "no_documented_cuda_gpu_invalidate"
            else:
                if case.write.name == "Bypass":
                    return False, "ptx_wt_is_not_proven_full_cache_bypass"
                if case.write.name == "ThenFlush":
                    return False, "threadfence_is_not_documented_cache_flush"
                if case.read.binary_name == "InvalCoarse":
                    return False, "no_arm_userspace_coarse_invalidate"
        elif case.direction == "cpu_to_gpu":
            if case.write.binary_name not in ("NativeStore", "FineFlush"):
                return False, "raw_CPU_write_primitive_not_implemented"
        else:
            if case.read.binary_name not in ("NativeLoad", "FineInvalidate"):
                return False, "raw_CPU_read_primitive_not_implemented"

    if case.cpu_cache != "WriteBack":
        if (
            case.direction == "cpu_to_gpu"
            and (
                case.write.name == "ThenFlush"
                or "flush" in case.write.implementation_id.lower()
            )
        ):
            return False, "cpu_write_flush_requires_writeback"
        if (
            case.direction == "gpu_to_cpu"
            and (
                case.read.name == "AfterInvalidate"
                or "inval" in case.read.implementation_id.lower()
            )
        ):
            return False, "cpu_read_invalidate_requires_writeback"

    return True, ""


def backing_for(
    backend: str,
    cpu_cache: str,
    gpu_cache: str = "RuntimeDefault",
    gpu_coherency: str = "RuntimeDefault",
) -> tuple[str, str, str]:
    if backend == "intel":
        return "UserptrUSM", "Default", ""
    if gpu_cache != "RuntimeDefault" or gpu_coherency != "RuntimeDefault":
        return (
            "ExternalHost",
            "Default",
            "Inner" if cpu_cache == "Uncached" else "",
        )
    if cpu_cache == "WriteBack":
        return "Core", "Default", ""
    if cpu_cache == "WriteCombined":
        return "Core", "Default", ""
    return "AttrMmap", "Default", "Inner"


def resolve_binary(value: str | None, backend: str, execute: bool) -> str:
    conventional = (
        "correctness_intel_policy_transfer"
        if backend == "intel"
        else "correctness_cuda_policy_transfer"
    )
    requested = value or conventional
    if not execute:
        return requested
    if value is None:
        raise argparse.ArgumentTypeError("--binary is required with --execute")

    has_separator = "/" in value or "\\" in value
    resolved = (
        str(Path(value).expanduser().resolve())
        if has_separator
        else shutil.which(value)
    )
    if resolved is None:
        raise argparse.ArgumentTypeError(f"binary not found: {value}")
    path = Path(resolved)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"binary is not a regular file: {path}")
    if not path.stat().st_mode & 0o111:
        raise argparse.ArgumentTypeError(f"binary is not executable: {path}")
    return str(path)


def command_for(
    backend: str,
    binary: str,
    case: MatrixCase,
    byte_count: int,
    rounds: int,
    device: int,
    log_dir: Path,
    extra_args: Sequence[str],
) -> list[str]:
    data_backing, page_size, shareability = backing_for(
        backend, case.cpu_cache, case.gpu_cache, case.gpu_coherency
    )
    command = [
        binary,
        f"--direction={case.direction}",
        f"--cpu_cache={case.cpu_cache}",
        f"--gpu_cache={case.gpu_cache}",
        f"--gpu_coherency={case.gpu_coherency}",
        f"--bytes={byte_count}",
        f"--rounds={rounds}",
        # Abseil accepts decimal reliably; the CSV retains the hexadecimal form.
        f"--seed={case.seed}",
        f"--device={device}",
        f"--log_dir={log_dir}",
        "--alsologtostderr=true",
    ]
    if backend == "intel":
        command.extend(
            [
                f"--write_type={case.write.binary_name}",
                f"--read_type={case.read.binary_name}",
            ]
        )
        command.append("--allow_unsupported_concurrent=true")
    else:
        command.append(f"--matrix_kind={case.matrix_kind}")
        if case.matrix_kind == "canonical":
            command.extend(
                [
                    f"--write_type={case.write.name}",
                    f"--read_type={case.read.name}",
                    f"--write_implementation={case.write.implementation_arg}",
                    f"--read_implementation={case.read.implementation_arg}",
                ]
            )
        elif case.direction == "cpu_to_gpu":
            command.extend(
                [
                    f"--raw_cpu_write={case.write.binary_name}",
                    f"--raw_cuda_read={case.read.binary_name}",
                ]
            )
        else:
            raw_write, post_write = case.write.binary_name.split(":", 1)
            command.extend(
                [
                    f"--raw_cuda_write={raw_write}",
                    f"--raw_cuda_post_write={post_write}",
                    f"--raw_cpu_read={case.read.binary_name}",
                ]
            )
        command.extend(
            [
                f"--data_backing={data_backing}",
                f"--page_size={page_size}",
            ]
        )
        if shareability:
            command.append(f"--shareability={shareability}")
    command.extend(extra_args)
    return command


def safe_component(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")


def parse_fields(line: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()
    for token in tokens[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def parse_result(
    log_path: Path,
) -> tuple[str, dict[str, str], list[dict[str, str]]]:
    result_line = ""
    attempts: list[dict[str, str]] = []
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if line.startswith("ATTEMPT "):
                attempts.append(parse_fields(line))
            if line.startswith("RESULT "):
                result_line = line
    if not result_line:
        return "", {}, attempts

    return result_line, parse_fields(result_line), attempts


def is_patched_uvm_row(row: dict[str, object]) -> bool:
    return (
        str(row["backend"]).lower() == "cuda"
        and str(row["data_backing"]).lower() == "externalhost"
        and str(row["gpu_cache"]) in ("Cached", "Uncached")
        and str(row["gpu_coherency_requested"]) in ("OneWayCC", "TwoWayCC")
    )


def write_kernel_marker(marker: str) -> None:
    with Path("/dev/kmsg").open("w", encoding="ascii") as stream:
        stream.write(f"{marker}\n")
        stream.flush()


def kernel_marker_window(begin_marker: str, end_marker: str) -> list[str]:
    completed = subprocess.run(
        ["dmesg", "--color=never"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().replace("\n", "_")
        raise OSError(f"dmesg_exit_{completed.returncode}:{detail or 'no_output'}")

    lines = completed.stdout.splitlines()
    begin_index = next(
        (index for index, line in enumerate(lines) if begin_marker in line), None
    )
    if begin_index is None:
        raise ValueError("begin_marker_missing_from_dmesg")
    end_index = next(
        (
            index
            for index in range(begin_index, len(lines))
            if end_marker in lines[index]
        ),
        None,
    )
    if end_index is None:
        raise ValueError("end_marker_missing_from_dmesg")
    return lines[begin_index : end_index + 1]


KERNEL_FIELD_PATTERN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
EXTERNAL_MAP_REQUEST_PATTERN = re.compile(
    r"\bexternal_map_request\b.*?\bbase=\[(0x[0-9a-fA-F]+)-"
    r"(0x[0-9a-fA-F]+)\]\s+length=(0x[0-9a-fA-F]+)\s+"
    r"page_size=(0x[0-9a-fA-F]+)"
)
DRIVER_FAULT_PATTERNS = (
    ("Xid", re.compile(r"\bXid\b", re.IGNORECASE)),
    (
        "GMMU_fault",
        re.compile(r"(?:\bGMMU\b.*\bfault\b|\bfault\b.*\bGMMU\b)", re.IGNORECASE),
    ),
    (
        "SMMU_fault",
        re.compile(r"(?:\bSMMU\b.*\bfault\b|\bfault\b.*\bSMMU\b)", re.IGNORECASE),
    ),
    (
        "IOMMU_fault",
        re.compile(r"(?:\bIOMMU\b.*\bfault\b|\bfault\b.*\bIOMMU\b)", re.IGNORECASE),
    ),
    ("Oops", re.compile(r"\bOops\b", re.IGNORECASE)),
    ("BUG", re.compile(r"\bBUG\b")),
    ("WARNING", re.compile(r"\bWARNING\b")),
)
UVM_PARAMETER_ROOT = Path("/sys/module/nvidia_uvm/parameters")
UVM_OVERRIDE_LOCK = Path("/run/lock/umsh_cuda_external_override.lock")
UVM_OVERRIDE_RESET_VALUES = (
    ("uvm_external_override_cached", "-1"),
    ("uvm_external_override_aperture", "-1"),
    ("uvm_external_override_length", "0"),
    ("uvm_external_override_page_size", "0"),
    ("uvm_external_override_va_start", "0"),
    ("uvm_external_override_va_size", "0"),
    ("uvm_external_override_host_start", "0"),
    ("uvm_external_override_host_size", "0"),
    ("uvm_external_override_host_length", "0"),
    ("uvm_debug_external_map", "0"),
)


def parse_kernel_fields(line: str) -> dict[str, str]:
    return dict(KERNEL_FIELD_PATTERN.findall(line))


def reset_patched_uvm_override() -> str:
    errors: list[str] = []
    try:
        with UVM_OVERRIDE_LOCK.open("a+", encoding="ascii") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            for name, value in UVM_OVERRIDE_RESET_VALUES:
                path = UVM_PARAMETER_ROOT / name
                try:
                    with path.open("w", encoding="ascii") as stream:
                        stream.write(value)
                except OSError as error:
                    errors.append(
                        f"{name}:{error.__class__.__name__}:{error}"
                    )
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    except OSError as error:
        errors.append(
            f"override_lock:{error.__class__.__name__}:{error}"
        )
    return ";".join(errors)


def driver_fault_in_window(marker_lines: Sequence[str]) -> str:
    for line in marker_lines:
        for name, pattern in DRIVER_FAULT_PATTERNS:
            if pattern.search(line):
                return name
    return ""


def parse_mapping_integer(fields: dict[str, str], key: str) -> int | None:
    try:
        return int(fields[key], 0)
    except (KeyError, ValueError):
        return None


def patched_mapping_contract(
    row: dict[str, object],
    fields: dict[str, str],
    marker_lines: Sequence[str],
    collection_error: str,
) -> tuple[str, str]:
    """Validate that patched-UVM evidence covers the exact data mapping."""
    if not is_patched_uvm_row(row):
        return "", ""
    if collection_error:
        error = f"kernel_log_collection:{collection_error}"
        return error, f"unverified:{error}"
    driver_fault = driver_fault_in_window(marker_lines)
    if driver_fault:
        error = f"driver_fault_in_marker_window:{driver_fault}"
        return error, f"unverified:{error}"

    required_result = (
        "mapping_host",
        "mapping_device",
        "mapping_backing",
        "mapping_bytes",
        "mapping_slot_stride",
        "mapping_slots",
    )
    for key in required_result:
        if key not in fields:
            error = f"missing_{key}"
            return error, f"unverified:{error}"

    mapping_host = parse_mapping_integer(fields, "mapping_host")
    mapping_device = parse_mapping_integer(fields, "mapping_device")
    mapping_bytes = parse_mapping_integer(fields, "mapping_bytes")
    mapping_slot_stride = parse_mapping_integer(fields, "mapping_slot_stride")
    mapping_slots = parse_mapping_integer(fields, "mapping_slots")
    if mapping_host is None or mapping_host <= 0:
        error = "invalid_mapping_host"
        return error, f"unverified:{error}"
    if mapping_device is None or mapping_device <= 0:
        error = "invalid_mapping_device"
        return error, f"unverified:{error}"
    if mapping_bytes is None or mapping_bytes <= 0:
        error = "invalid_mapping_bytes"
        return error, f"unverified:{error}"
    if mapping_slot_stride is None or mapping_slot_stride <= 0:
        error = "invalid_mapping_slot_stride"
        return error, f"unverified:{error}"
    if mapping_slots is None or mapping_slots <= 0:
        error = "invalid_mapping_slots"
        return error, f"unverified:{error}"
    if fields["mapping_backing"].lower() != "externalhost":
        error = (
            "mapping_backing_expected_ExternalHost_observed_"
            f"{fields['mapping_backing']}"
        )
        return error, f"unverified:{error}"

    expected_bytes = int(str(row["bytes"]), 0)
    expected_slots = command_uint_flag(row, "attempts", 4)
    if expected_slots is None or expected_slots <= 0:
        error = "invalid_expected_mapping_slots"
        return error, f"unverified:{error}"
    if mapping_slots != expected_slots:
        error = (
            f"mapping_slots_expected_{expected_slots}_observed_{mapping_slots}"
        )
        return error, f"unverified:{error}"
    slot_alignment = 4096
    expected_slot_stride = (
        (expected_bytes + slot_alignment - 1) // slot_alignment
    ) * slot_alignment
    if mapping_slot_stride != expected_slot_stride:
        error = (
            f"mapping_slot_stride_expected_{expected_slot_stride}_"
            f"observed_{mapping_slot_stride}"
        )
        return error, f"unverified:{error}"
    external_alignment = 2 * 1024 * 1024
    requested_mapping_bytes = expected_slot_stride * expected_slots
    expected_mapping_bytes = (
        (requested_mapping_bytes + external_alignment - 1) // external_alignment
    ) * external_alignment
    if mapping_bytes != expected_mapping_bytes:
        error = (
            f"mapping_bytes_expected_{expected_mapping_bytes}_"
            f"observed_{mapping_bytes}"
        )
        return error, f"unverified:{error}"

    expected_cached = 1 if row["gpu_cache"] == "Cached" else 0
    expected_aperture = (
        "SYS_NONCOH"
        if row["gpu_coherency_requested"] == "OneWayCC"
        else "SYS_COH"
    )
    expected_force_aperture = (
        1 if row["gpu_coherency_requested"] == "OneWayCC" else 0
    )

    request_page_sizes: set[int] = set()
    for line in marker_lines:
        request = EXTERNAL_MAP_REQUEST_PATTERN.search(line)
        if not request:
            continue
        base_start, base_end, request_bytes, page_size = (
            int(value, 0) for value in request.groups()
        )
        if (
            base_start == mapping_device
            and base_end + 1 == mapping_device + mapping_bytes
            and request_bytes == mapping_bytes
        ):
            if page_size <= 0:
                error = "external_map_request_invalid_page_size"
                return error, f"unverified:{error}"
            request_page_sizes.add(page_size)
    if not request_page_sizes:
        error = "no_exact_external_map_request_for_RESULT_mapping"
        return error, f"unverified:{error}"
    if len(request_page_sizes) != 1:
        error = "external_map_request_page_sizes_differ"
        return error, f"unverified:{error}"
    request_page_size = next(iter(request_page_sizes))

    matching_va_records: list[dict[str, str]] = []
    for line in marker_lines:
        if "external_map_override_applied" not in line:
            continue
        kernel_fields = parse_kernel_fields(line)
        record_va = parse_mapping_integer(kernel_fields, "va_start")
        record_bytes = parse_mapping_integer(kernel_fields, "va_size")
        if record_va is None or record_bytes is None:
            error = "malformed_external_map_override_record"
            return error, f"unverified:{error}"
        if record_va != mapping_device or record_bytes != mapping_bytes:
            error = (
                "external_map_override_touched_non_RESULT_mapping_"
                f"va_0x{record_va:x}_bytes_{record_bytes}"
            )
            return error, f"unverified:{error}"
        matching_va_records.append(kernel_fields)

    if not matching_va_records:
        error = "no_external_map_override_for_RESULT_mapping"
        return error, f"unverified:{error}"

    intervals: list[tuple[int, int]] = []
    override_page_sizes: set[int] = set()
    for record in matching_va_records:
        force_cached = parse_mapping_integer(record, "force_cached")
        if force_cached is None:
            error = "external_map_override_missing_force_cached"
            return error, f"unverified:{error}"
        if force_cached != expected_cached:
            error = (
                f"force_cached_expected_{expected_cached}_observed_"
                f"{force_cached}"
            )
            return error, f"unverified:{error}"
        cached_guess = parse_mapping_integer(record, "cached_guess")
        if cached_guess is None:
            error = "external_map_override_missing_cached_guess"
            return error, f"unverified:{error}"
        if cached_guess != expected_cached:
            error = (
                f"cached_guess_expected_{expected_cached}_observed_"
                f"{cached_guess}"
            )
            return error, f"unverified:{error}"
        force_aperture = parse_mapping_integer(record, "force_aperture")
        if force_aperture is None:
            error = "external_map_override_missing_force_aperture"
            return error, f"unverified:{error}"
        if force_aperture != expected_force_aperture:
            error = (
                f"force_aperture_expected_{expected_force_aperture}_observed_"
                f"{force_aperture}"
            )
            return error, f"unverified:{error}"
        observed_aperture = record.get("decoded_aperture", "")
        if observed_aperture != expected_aperture:
            error = (
                f"decoded_aperture_expected_{expected_aperture}_observed_"
                f"{observed_aperture or 'missing'}"
            )
            return error, f"unverified:{error}"

        map_offset = parse_mapping_integer(record, "map_offset")
        map_size = parse_mapping_integer(record, "map_size")
        page_size = parse_mapping_integer(record, "page_size")
        if map_offset is None or map_offset < 0:
            error = "invalid_map_offset"
            return error, f"unverified:{error}"
        if map_size is None or map_size <= 0:
            error = "invalid_map_size"
            return error, f"unverified:{error}"
        if page_size is None or page_size <= 0:
            error = "external_map_override_invalid_page_size"
            return error, f"unverified:{error}"
        override_page_sizes.add(page_size)
        map_end = map_offset + map_size
        if map_offset >= mapping_bytes or map_end > mapping_bytes:
            error = "external_map_interval_outside_RESULT_mapping"
            return error, f"unverified:{error}"
        intervals.append((map_offset, map_end))

    if len(override_page_sizes) != 1:
        error = "external_map_override_page_sizes_differ"
        return error, f"unverified:{error}"
    override_page_size = next(iter(override_page_sizes))
    if override_page_size != request_page_size:
        error = (
            f"external_map_page_size_request_{request_page_size}_"
            f"override_{override_page_size}"
        )
        return error, f"unverified:{error}"

    cursor = 0
    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(intervals)):
        if start > cursor:
            error = f"external_map_coverage_gap_at_0x{cursor:x}"
            return error, f"unverified:{error}"
        if not merged:
            merged.append((start, end))
        elif start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
        cursor = max(cursor, end)
    if cursor != mapping_bytes:
        error = (
            f"external_map_coverage_expected_{mapping_bytes}_observed_{cursor}"
        )
        return error, f"unverified:{error}"

    evidence = (
        f"verified:host=0x{mapping_host:x};device=0x{mapping_device:x};"
        f"backing=ExternalHost;payload_bytes={expected_bytes};"
        f"slot_stride={mapping_slot_stride};slots={mapping_slots};"
        f"mapping_bytes={mapping_bytes};"
        f"force_cached={expected_cached};aperture={expected_aperture};"
        f"force_aperture={expected_force_aperture};"
        f"page_size={override_page_size};intervals={len(merged)}"
    )
    return "", evidence


def command_uint_flag(
    row: dict[str, object], name: str, default: int
) -> int | None:
    prefix = f"--{name}="
    try:
        tokens = shlex.split(str(row["command"]))
    except ValueError:
        return None
    values = [
        token.removeprefix(prefix)
        for token in tokens
        if token.startswith(prefix)
    ]
    if not values:
        return default
    try:
        return int(values[-1], 0)
    except ValueError:
        return None


def command_string_flag(row: dict[str, object], name: str) -> str | None:
    prefix = f"--{name}="
    try:
        tokens = shlex.split(str(row["command"]))
    except ValueError:
        return None
    values = [
        token.removeprefix(prefix)
        for token in tokens
        if token.startswith(prefix)
    ]
    return values[-1] if values else None


def result_contract_error(
    row: dict[str, object],
    fields: dict[str, str],
    attempts: Sequence[dict[str, str]],
    return_code: int | None,
) -> str:
    expected_transfer = {0: "success", 1: "failure", 2: "unknown", 3: "unknown"}.get(
        return_code
    )
    if expected_transfer is None:
        return f"unexpected_exit_code_{return_code}"

    required = {
        "backend": str(row["backend"]),
        "direction": str(row["direction"]),
        "cpu_cache": str(row["cpu_cache"]),
        "gpu_cache": str(row["gpu_cache"]),
        "data_backing": str(row["data_backing"]),
        "page_size": str(row["page_size"]),
        "bytes": str(row["bytes"]),
        "rounds": str(row["rounds"]),
        "verdict_scope": "persistent_kernel_before_ack",
        "transfer": expected_transfer,
    }
    if (
        str(row["backend"]).lower() == "cuda"
        or str(row["matrix_kind"]).lower() == "canonical"
    ):
        required.update(
            {
                "matrix_kind": str(row["matrix_kind"]),
                "result_scope": str(row["result_scope"]),
                "implementation_id": str(row["implementation_id"]),
                "write_implementation_id": str(
                    row["write_implementation_id"]
                ),
                "read_implementation_id": str(row["read_implementation_id"]),
                "boundary": str(row["boundary"]),
                "gpu_coherency_requested": str(
                    row["gpu_coherency_requested"]
                ),
            }
        )
        if str(row["backend"]).lower() == "cuda":
            required["control_protocol"] = str(row["control_protocol"])
    if row["shareability"]:
        required["shareability"] = str(row["shareability"])
    for key, expected in required.items():
        observed = fields.get(key)
        if observed is None:
            return f"missing_{key}"
        if observed.lower() != expected.lower():
            return f"{key}_expected_{expected}_observed_{observed}"

    observed_coherency = fields.get("gpu_coherency")
    if observed_coherency is None:
        return "missing_gpu_coherency"
    requested_coherency = str(row["gpu_coherency_requested"])
    if requested_coherency == "RuntimeDefault":
        accepted_coherency = {"onewaycc", "twowaycc"}
        if return_code in (2, 3):
            accepted_coherency.add("unresolved")
    else:
        accepted_coherency = {requested_coherency.lower()}
    if observed_coherency.lower() not in accepted_coherency:
        expected = "_or_".join(sorted(accepted_coherency))
        return (
            f"gpu_coherency_expected_{expected}_observed_"
            f"{observed_coherency}"
        )

    for key in ("write_type", "read_type"):
        observed = fields.get(key)
        if observed is None:
            return f"missing_{key}"
        accepted = {str(row[key]).lower()}
        if str(row["backend"]).lower() == "intel":
            legacy = command_string_flag(row, key)
            if legacy:
                accepted.add(legacy.lower())
        if observed.lower() not in accepted:
            expected = "_or_".join(sorted(accepted))
            return f"{key}_expected_{expected}_observed_{observed}"

    if str(row["backend"]).lower() == "intel":
        # Intel keeps its legacy CLI during the migration. If the binary has
        # already adopted the common identity fields, validate them strictly.
        for key in (
            "matrix_kind",
            "result_scope",
            "boundary",
        ):
            observed = fields.get(key)
            if observed is not None and observed.lower() != str(row[key]).lower():
                return f"{key}_expected_{row[key]}_observed_{observed}"
        build_arch = fields.get("build_gpu_arch")
        observed_protocol = fields.get("control_protocol")
        if build_arch is None:
            return "missing_build_gpu_arch"
        if observed_protocol is None:
            return "missing_control_protocol"
        expected_protocol = INTEL_CONTROL_PROTOCOL_BY_ARCH.get(build_arch.upper())
        if expected_protocol is None:
            return f"unknown_Intel_build_gpu_arch_{build_arch}"
        if observed_protocol.lower() != expected_protocol.lower():
            return (
                f"control_protocol_expected_{expected_protocol}_observed_"
                f"{observed_protocol}"
            )

    try:
        observed_seed = int(fields.get("seed", ""), 0)
        expected_seed = int(str(row["seed"]), 0)
    except ValueError:
        return "invalid_or_missing_seed"
    if observed_seed != expected_seed:
        return (
            f"seed_expected_0x{expected_seed:016x}_"
            f"observed_0x{observed_seed:016x}"
        )

    status = fields.get("status", "")
    if return_code in (0, 1):
        if not attempts:
            return "data_exit_without_ATTEMPT_records"
        for expected_index, attempt in enumerate(attempts, start=1):
            try:
                observed_index = int(attempt.get("index", ""), 0)
            except ValueError:
                return "invalid_ATTEMPT_index"
            if observed_index != expected_index:
                return (
                    f"ATTEMPT_index_expected_{expected_index}_"
                    f"observed_{observed_index}"
                )
    if return_code == 0:
        if not status.startswith("PASS_"):
            return f"exit_0_requires_PASS_status_observed_{status or 'missing'}"
        if fields.get("completed_rounds") != str(row["rounds"]):
            return "exit_0_requires_all_rounds_completed"
        if fields.get("failure_eligible", "").lower() not in (
            "0",
            "no",
            "false",
        ):
            return "exit_0_marked_failure_eligible"
        try:
            bad_count = int(fields.get("bad_count", ""), 0)
        except ValueError:
            return "exit_0_invalid_bad_count"
        if bad_count != 0:
            return "exit_0_with_bad_data"
        final_attempt_status = attempts[-1].get("status", "")
        if final_attempt_status != status:
            return (
                f"pass_RESULT_status_{status}_"
                f"does_not_match_final_ATTEMPT_{final_attempt_status}"
            )
        if status == "PASS_IMMEDIATE":
            if len(attempts) != 1:
                return "PASS_IMMEDIATE_requires_first_outer_attempt"
            try:
                post_issue_attempts = int(
                    fields.get("post_issue_attempts", ""), 0
                )
            except ValueError:
                return "PASS_IMMEDIATE_invalid_post_issue_attempts"
            if post_issue_attempts > 1:
                return "PASS_IMMEDIATE_used_snapshot_retry"
    elif return_code == 1:
        if status != "FAIL_STABLE":
            return f"exit_1_requires_FAIL_STABLE_observed_{status or 'missing'}"
        if fields.get("writer_issued_observed", "").lower() not in (
            "1",
            "yes",
            "true",
        ):
            return "exit_1_without_writer_issued_observation"
        try:
            post_issue_attempts = int(fields.get("post_issue_attempts", ""), 0)
        except ValueError:
            return "exit_1_invalid_post_issue_attempts"
        if post_issue_attempts <= 0:
            return "exit_1_without_post_issue_snapshot"
        if fields.get("failure_eligible", "").lower() not in (
            "1",
            "yes",
            "true",
        ):
            return "exit_1_not_failure_eligible"
        try:
            bad_count = int(fields.get("bad_count", ""), 0)
        except ValueError:
            return "exit_1_invalid_bad_count"
        if bad_count <= 0:
            return "exit_1_without_bad_data"
        try:
            completed_rounds = int(fields.get("completed_rounds", ""), 0)
            mismatch_round = int(fields.get("mismatch_round", ""), 0)
        except ValueError:
            return "exit_1_invalid_round_fields"
        if mismatch_round != completed_rounds:
            return "exit_1_mismatch_round_must_equal_successful_prefix"
        if mismatch_round < 0 or mismatch_round >= int(str(row["rounds"])):
            return "exit_1_mismatch_round_out_of_range"

        configured_attempts = command_uint_flag(row, "attempts", 4)
        confirm_failures = command_uint_flag(row, "confirm_failures", 3)
        if configured_attempts is None or confirm_failures is None:
            return "invalid_attempt_configuration_in_command"
        if len(attempts) != configured_attempts:
            return (
                f"FAIL_STABLE_requires_all_{configured_attempts}_attempts_"
                f"observed_{len(attempts)}"
            )
        if confirm_failures <= 0 or confirm_failures > len(attempts):
            return "invalid_confirm_failures_in_command"
        signature_keys = (
            "classification",
            "bad_count",
            "old_count",
            "first_bad",
        )
        stable_tail = attempts[-confirm_failures:]
        if any(item.get("status") != "DATA_MISMATCH" for item in stable_tail):
            return "FAIL_STABLE_tail_contains_non_mismatch_attempt"
        for item in stable_tail:
            missing = [key for key in signature_keys if key not in item]
            if missing:
                return f"FAIL_STABLE_tail_missing_{missing[0]}"
            if item.get("writer_issued_observed", "").lower() not in (
                "1",
                "yes",
                "true",
            ):
                return "FAIL_STABLE_tail_without_writer_issued"
            if item.get("failure_eligible", "").lower() not in (
                "1",
                "yes",
                "true",
            ):
                return "FAIL_STABLE_tail_not_failure_eligible"
            try:
                item_post_issue = int(item["post_issue_attempts"], 0)
                item_completed = int(item["completed_rounds"], 0)
                item_round = int(item["mismatch_round"], 0)
                item_bad = int(item["bad_count"], 0)
            except (KeyError, ValueError):
                return "FAIL_STABLE_tail_invalid_numeric_evidence"
            if item_post_issue <= 0 or item_bad <= 0:
                return "FAIL_STABLE_tail_without_complete_mismatch"
            if item_round != item_completed:
                return "FAIL_STABLE_tail_round_not_successful_prefix"
            if item_round < 0 or item_round >= int(str(row["rounds"])):
                return "FAIL_STABLE_tail_round_out_of_range"
            if item["classification"] not in ("stale", "torn", "corrupt"):
                return "FAIL_STABLE_tail_invalid_classification"
        tail_signatures = [
            tuple(item.get(key, "") for key in signature_keys)
            for item in stable_tail
        ]
        if any(signature != tail_signatures[0] for signature in tail_signatures[1:]):
            return "FAIL_STABLE_tail_signatures_differ"
        result_signature = tuple(fields.get(key, "") for key in signature_keys)
        if result_signature != tail_signatures[-1]:
            return "FAIL_STABLE_RESULT_does_not_match_final_ATTEMPT"
    elif return_code == 2:
        if not (status.startswith("SKIP_") or status.startswith("INCONCLUSIVE")):
            return f"exit_2_requires_skip_status_observed_{status or 'missing'}"
    elif return_code == 3 and not status.startswith("ERROR"):
        return f"exit_3_requires_ERROR_status_observed_{status or 'missing'}"
    return ""


def base_row(
    ordinal: int,
    backend: str,
    case: MatrixCase,
    byte_count: int,
    rounds: int,
    supported: bool,
    support_reason: str,
    command: Sequence[str],
) -> dict[str, object]:
    data_backing, page_size, shareability = backing_for(
        backend, case.cpu_cache, case.gpu_cache, case.gpu_coherency
    )
    return {
        "cell": f"{ordinal:04d}",
        "backend": backend,
        "matrix_kind": case.matrix_kind,
        "result_scope": (
            "CANONICAL"
            if case.matrix_kind == "canonical"
            else "RAW_EXPERIMENTAL"
        ),
        "implementation_id": (
            f"{case.write.implementation_id}__to__{case.read.implementation_id}"
            if case.write.implementation_id and case.read.implementation_id
            else ""
        ),
        "write_implementation_id": case.write.implementation_id,
        "read_implementation_id": case.read.implementation_id,
        "boundary": BOUNDARY,
        "control_protocol": control_protocol_for(backend),
        "direction": case.direction,
        "producer": case.producer,
        "consumer": case.consumer,
        "write_taxonomy": case.write.taxonomy,
        "write_type": case.write.name,
        "read_taxonomy": case.read.taxonomy,
        "read_type": case.read.name,
        "cpu_cache": case.cpu_cache,
        "gpu_cache": case.gpu_cache,
        "gpu_coherency_requested": case.gpu_coherency,
        "gpu_coherency": (
            "" if case.gpu_coherency == "RuntimeDefault" else case.gpu_coherency
        ),
        "data_backing": data_backing,
        "page_size": page_size,
        "shareability": shareability,
        "seed": f"0x{case.seed:016x}",
        "bytes": byte_count,
        "rounds": rounds,
        "supported": 1 if supported else 0,
        "executed": 0,
        "exit_code": "",
        "status": "",
        "result": "",
        "reason": support_reason,
        "duration_seconds": "",
        "log_path": "",
        "command": shlex.join(command),
        "result_line": "",
        "mapping_evidence": "",
    }


def execute_case(
    row: dict[str, object],
    command: Sequence[str],
    log_path: Path,
    timeout_seconds: float,
) -> bool:
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    start = time.monotonic()
    launch_error = ""
    return_code: int | None = None
    patched_uvm = is_patched_uvm_row(row)
    marker_lines: list[str] = []
    collection_error = ""
    cleanup_error = ""
    marker_token = f"UMSH_POLICY_TRANSFER_{row['cell']}_{uuid.uuid4().hex}"
    begin_marker = f"{marker_token}_BEGIN"
    end_marker = f"{marker_token}_END"

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# command: {shlex.join(command)}\n")
        log.write(f"# started_utc: {started}\n")
        if patched_uvm:
            log.write(f"# kmsg_begin_marker: {begin_marker}\n")
            log.write(f"# kmsg_end_marker: {end_marker}\n")
        log.flush()
        begin_written = False
        try:
            if patched_uvm:
                try:
                    write_kernel_marker(begin_marker)
                    begin_written = True
                except OSError as error:
                    launch_error = (
                        "runner_kmsg_begin_error:"
                        f"{error.__class__.__name__}:{error}"
                    )
                    collection_error = launch_error
                    log.write(f"# {launch_error}\n")
                    log.flush()
            if not launch_error:
                try:
                    completed = subprocess.run(
                        list(command),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                        text=True,
                        timeout=timeout_seconds,
                    )
                    return_code = completed.returncode
                except subprocess.TimeoutExpired:
                    launch_error = (
                        f"runner_case_timeout_after_{timeout_seconds:g}s"
                    )
                    log.write(f"# {launch_error}\n")
                except OSError as error:
                    launch_error = (
                        "runner_launch_error:"
                        f"{error.__class__.__name__}:{error}"
                    )
                    log.write(f"# {launch_error}\n")
        finally:
            if patched_uvm and begin_written:
                cleanup_error = reset_patched_uvm_override()
                end_written = False
                try:
                    write_kernel_marker(end_marker)
                    end_written = True
                except OSError as error:
                    collection_error = (
                        "kmsg_end_error:"
                        f"{error.__class__.__name__}:{error}"
                    )
                if end_written:
                    try:
                        marker_lines = kernel_marker_window(
                            begin_marker, end_marker
                        )
                    except (OSError, ValueError) as error:
                        collection_error = (
                            f"{error.__class__.__name__}:{error}"
                        )
                if cleanup_error:
                    cleanup_detail = f"uvm_override_cleanup:{cleanup_error}"
                    collection_error = (
                        f"{collection_error};{cleanup_detail}"
                        if collection_error
                        else cleanup_detail
                    )
                log.write("# dmesg_marker_window_begin\n")
                for line in marker_lines:
                    log.write(f"{line}\n")
                if collection_error:
                    log.write(f"# dmesg_evidence_error: {collection_error}\n")
                log.write("# dmesg_marker_window_end\n")
        duration = time.monotonic() - start
        log.write(f"# duration_seconds: {duration:.6f}\n")
        if return_code is not None:
            log.write(f"# exit_code: {return_code}\n")

    row["executed"] = 1
    row["exit_code"] = "" if return_code is None else return_code
    row["duration_seconds"] = f"{duration:.6f}"
    row["log_path"] = str(log_path)

    result_line, fields, attempts = parse_result(log_path)
    row["result_line"] = result_line
    if launch_error:
        row["status"] = (
            "RUNNER_TIMEOUT"
            if launch_error.startswith("runner_case_timeout")
            else "RUNNER_ERROR"
        )
        row["result"] = "unknown"
        row["reason"] = launch_error.replace(" ", "_")
        if patched_uvm:
            row["mapping_evidence"] = (
                f"unverified:{collection_error or launch_error}"
            )
        return False
    if not result_line:
        row["status"] = "ERROR_NO_RESULT"
        row["result"] = "unknown"
        row["reason"] = f"binary_exit_{return_code}_without_RESULT"
        if patched_uvm:
            row["mapping_evidence"] = "unverified:no_RESULT"
        return False

    if is_patched_uvm_row(row) and return_code not in (0, 1):
        mapping_error = ""
        if collection_error:
            mapping_error = f"kernel_log_collection:{collection_error}"
        else:
            driver_fault = driver_fault_in_window(marker_lines)
            if driver_fault:
                mapping_error = (
                    f"driver_fault_in_marker_window:{driver_fault}"
                )
        mapping_evidence = (
            f"unverified:{mapping_error}"
            if mapping_error
            else "not_applicable:no_data_outcome"
        )
    else:
        mapping_error, mapping_evidence = patched_mapping_contract(
            row, fields, marker_lines, collection_error
        )
    row["mapping_evidence"] = mapping_evidence
    if mapping_error:
        row["status"] = "ERROR_RESULT_CONTRACT"
        row["result"] = "unknown"
        row["reason"] = f"result_contract:mapping:{mapping_error}"
        return False

    contract_error = result_contract_error(row, fields, attempts, return_code)
    if contract_error:
        row["status"] = "ERROR_RESULT_CONTRACT"
        row["result"] = "unknown"
        row["reason"] = f"result_contract:{contract_error}"
        return False

    observed_coherency = fields["gpu_coherency"]
    if observed_coherency.lower() != "unresolved":
        row["gpu_coherency"] = observed_coherency
    if str(row["backend"]).lower() == "intel":
        row["control_protocol"] = fields["control_protocol"]
    row["status"] = fields.get("status", "ERROR_MALFORMED_RESULT")
    row["result"] = {0: "success", 1: "failure"}.get(return_code, "unknown")
    row["reason"] = fields.get("reason", "")

    # Data failure (1) and skip (2) are matrix observations, not runner errors.
    return return_code in (0, 1, 2)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
        validate_extra_args(args.extra_arg)
        binary = resolve_binary(args.binary, args.backend, args.execute)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    if args.cuda_patched_uvm and args.backend != "cuda":
        parser.error("--cuda-patched-uvm is valid only with --backend=cuda")
    if args.matrix_kind == "raw" and args.backend != "cuda":
        parser.error("--matrix-kind=raw is currently defined only for CUDA")
    if args.execute and args.cuda_patched_uvm and os.geteuid() != 0:
        parser.error(
            "--cuda-patched-uvm --execute requires root for /dev/kmsg and "
            "the per-cell dmesg evidence window"
        )

    output = args.output or Path(
        f"policy_matrix_{args.backend}_{args.matrix_kind}.csv"
    )
    output = output.expanduser()
    log_dir = output.parent / f"{output.stem}.logs"
    absl_log_dir = log_dir / "absl"

    if output.exists() and not args.force:
        parser.error(f"output already exists: {output}; pass --force to replace it")
    if args.execute and log_dir.exists() and not args.force:
        parser.error(
            f"log directory already exists: {log_dir}; pass --force to reuse it"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        absl_log_dir.mkdir(parents=True, exist_ok=True)

    cases = list(matrix_cases(args.backend, args.matrix_kind, seeds))
    selected_cells = set(args.cell)
    if len(selected_cells) != len(args.cell):
        parser.error("--cell contains a duplicate matrix ordinal")
    out_of_range_cells = sorted(
        cell for cell in selected_cells if cell > len(cases)
    )
    if out_of_range_cells:
        parser.error(
            "--cell is outside this matrix: "
            + ", ".join(f"{cell:04d}" for cell in out_of_range_cells)
        )

    supported_count = 0
    executed_count = 0
    static_unsupported_count = 0
    execution_ok = True
    status_counts: dict[str, int] = {}

    open_mode = "w" if args.force else "x"
    with output.open(open_mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        stream.flush()

        for ordinal, case in enumerate(cases, start=1):
            supported, support_reason = support_for(
                args.backend, case, args.cuda_patched_uvm
            )
            command = command_for(
                args.backend,
                binary,
                case,
                args.byte_count,
                args.rounds,
                args.device,
                absl_log_dir,
                args.extra_arg,
            )
            row = base_row(
                ordinal,
                args.backend,
                case,
                args.byte_count,
                args.rounds,
                supported,
                support_reason,
                command,
            )

            if supported:
                supported_count += 1
                selected = not selected_cells or ordinal in selected_cells
                if args.execute and selected:
                    filename = "_".join(
                        (
                            f"{ordinal:04d}",
                            args.backend,
                            safe_component(case.direction),
                            safe_component(case.cpu_cache),
                            safe_component(case.gpu_cache),
                            safe_component(case.gpu_coherency),
                            safe_component(case.write.name),
                            safe_component(case.read.name),
                            safe_component(case.write.implementation_id),
                            safe_component(case.read.implementation_id),
                            f"seed_{case.seed:016x}.log",
                        )
                    )
                    log_path = log_dir / filename
                    print(
                        f"[{ordinal}/{len(cases)}] {case.direction} "
                        f"{case.write.name}->{case.read.name} "
                        f"{case.cpu_cache}/{case.gpu_cache}/"
                        f"{case.gpu_coherency} "
                        f"seed=0x{case.seed:016x}",
                        flush=True,
                    )
                    case_ok = execute_case(
                        row, command, log_path, args.case_timeout_seconds
                    )
                    execution_ok = execution_ok and case_ok
                    executed_count += 1
                    status = str(row["status"])
                    status_counts[status] = status_counts.get(status, 0) + 1
                elif args.execute:
                    row["reason"] = "not_selected_by_cell_filter"
            else:
                static_unsupported_count += 1

            writer.writerow(row)
            stream.flush()

    mode = "executed" if args.execute else "planned"
    print(
        f"matrix_{mode} backend={args.backend} "
        f"matrix_kind={args.matrix_kind} rows={len(cases)} "
        f"supported={supported_count} unsupported={static_unsupported_count} "
        f"selected={len(selected_cells) if selected_cells else 'all'} "
        f"executed={executed_count} output={output}"
    )
    if status_counts:
        counts = " ".join(
            f"{status}={count}" for status, count in sorted(status_counts.items())
        )
        print(f"runtime_statuses {counts}")
    if args.execute:
        print(f"logs={log_dir}")
    return 0 if execution_ok else 1


if __name__ == "__main__":
    sys.exit(main())
