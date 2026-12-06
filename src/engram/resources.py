"""Hardware resource inspection and preflight memory guardrails for Apple Silicon."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class ResourceGuardError(RuntimeError):
    """Raised when system memory or active model processes make an operation unsafe."""


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time snapshot of system memory, disk, and active model processes."""

    total_gb: float
    free_pct: float
    available_gb: float
    swap_used_mb: float
    disk_free_gb: float
    active_model_pids: list[int]


def _run_cmd_text(args: list[str]) -> str:
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=3)
        return out
    except Exception:  # noqa: BLE001
        return ""


_HEAVY_PROCESS_RE = re.compile(
    r"(?:\bengram\s+(?:ingest|train|ask|serve|sync|eval)\b|\bmlx_lm\b|engram\.server\.mcp_server)"
)


def _find_active_model_pids(ps_out: str, my_pid: int, my_ppid: int) -> list[int]:
    """Return PIDs of independent Engram/MLX processes, excluding current process ancestry."""
    ppid_by_pid: dict[int, int] = {}
    candidates: list[tuple[int, str]] = []
    for line in ps_out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid = int(parts[0])
        ppid = int(parts[1])
        cmd = parts[2]
        ppid_by_pid[pid] = ppid
        if _HEAVY_PROCESS_RE.search(cmd):
            candidates.append((pid, cmd))

    ancestry: set[int] = {my_pid, my_ppid}
    cur = my_ppid
    for _ in range(16):
        parent = ppid_by_pid.get(cur)
        if parent is None or parent <= 1 or parent in ancestry:
            break
        ancestry.add(parent)
        cur = parent

    return [pid for pid, _ in candidates if pid not in ancestry]


def inspect_system_resources(work_dir: Path = Path(".")) -> MemorySnapshot:
    """Inspect macOS unified memory, swap, disk space, and active model processes."""
    disk = shutil.disk_usage(work_dir if work_dir.exists() else Path("."))
    disk_free_gb = round(disk.free / (1024**3), 2)

    if platform.system() != "Darwin":
        return MemorySnapshot(
            total_gb=16.0,
            free_pct=50.0,
            available_gb=8.0,
            swap_used_mb=0.0,
            disk_free_gb=disk_free_gb,
            active_model_pids=[],
        )

    mem_bytes_raw = _run_cmd_text(["sysctl", "-n", "hw.memsize"]).strip()
    total_bytes = int(mem_bytes_raw) if mem_bytes_raw.isdigit() else 24 * (1024**3)
    total_gb = round(total_bytes / (1024**3), 2)

    mp_out = _run_cmd_text(["memory_pressure", "-Q"])
    free_match = re.search(r"System-wide memory free percentage:\s*(\d+)%", mp_out)
    free_pct = float(free_match.group(1)) if free_match else 50.0

    vm_out = _run_cmd_text(["vm_stat"])
    page_size_match = re.search(r"page size of (\d+) bytes", vm_out)
    page_size = int(page_size_match.group(1)) if page_size_match else 16384

    def _vm_pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s*(\d+)\.", vm_out)
        return int(m.group(1)) if m else 0

    free_pages = _vm_pages("Pages free") + _vm_pages("Pages inactive") + _vm_pages("Pages purgeable")
    available_gb = round((free_pages * page_size) / (1024**3), 2)

    swap_out = _run_cmd_text(["sysctl", "-n", "vm.swapusage"])
    swap_match = re.search(r"used\s*=\s*([\d.]+)M", swap_out)
    swap_used_mb = float(swap_match.group(1)) if swap_match else 0.0

    ps_out = _run_cmd_text(["ps", "-axo", "pid,ppid,command"])
    active_pids = _find_active_model_pids(ps_out, os.getpid(), os.getppid())

    return MemorySnapshot(
        total_gb=total_gb,
        free_pct=free_pct,
        available_gb=available_gb,
        swap_used_mb=swap_used_mb,
        disk_free_gb=disk_free_gb,
        active_model_pids=active_pids,
    )


def preflight_check(
    operation: str,
    estimated_gb: float,
    min_free_pct: float = 20.0,
    min_disk_gb: float = 2.0,
    max_swap_mb: float = 4096.0,
    allow_concurrent: bool = False,
    snapshot: MemorySnapshot | None = None,
) -> MemorySnapshot:
    """Validate system memory, swap, disk, and active model processes before heavy operations."""
    snap = snapshot or inspect_system_resources()

    if not allow_concurrent and snap.active_model_pids:
        raise ResourceGuardError(
            f"Refusing to start '{operation}': another Engram/MLX process is already running "
            f"(PIDs: {snap.active_model_pids}). Wait for it to finish to avoid unified-memory exhaustion."
        )

    if snap.free_pct < min_free_pct:
        raise ResourceGuardError(
            f"Refusing to start '{operation}': system memory free percentage is {snap.free_pct:.0f}% "
            f"(minimum required: {min_free_pct:.0f}%)."
        )

    if snap.swap_used_mb > max_swap_mb and snap.free_pct < 35.0:
        raise ResourceGuardError(
            f"Refusing to start '{operation}': swap usage is {snap.swap_used_mb:.0f} MB "
            f"with only {snap.free_pct:.0f}% memory free (maximum swap allowed under pressure: {max_swap_mb:.0f} MB)."
        )

    if snap.available_gb < estimated_gb:
        raise ResourceGuardError(
            f"Refusing to start '{operation}': estimated {estimated_gb:.1f} GB required, "
            f"but only {snap.available_gb:.1f} GB is currently available."
        )

    if snap.disk_free_gb < min_disk_gb:
        raise ResourceGuardError(
            f"Refusing to start '{operation}': only {snap.disk_free_gb:.1f} GB disk free "
            f"(minimum required: {min_disk_gb:.1f} GB)."
        )

    return snap
