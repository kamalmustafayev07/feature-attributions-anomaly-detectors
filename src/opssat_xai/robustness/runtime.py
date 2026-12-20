"""Measures the time and memory of each step.

The Python peak does not include memory used by PyTorch.
"""

from __future__ import annotations

import os
import platform
import socket
import time
import tracemalloc
from pathlib import Path
from typing import Any

import psutil

from opssat_xai.io import package_versions, write_json


def peak_rss_bytes() -> int:
    """Peak memory of the process on Windows. Other systems return the current memory instead."""
    info = psutil.Process(os.getpid()).memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def current_rss_bytes() -> int:
    """Memory the process uses right now."""
    return int(psutil.Process(os.getpid()).memory_info().rss)


def environment_info() -> dict[str, Any]:
    """Describe the computer and the package versions."""
    return {
        "hostname": socket.gethostname(),
        "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": package_versions(),
    }


class Timer:
    """Measures the time and the peak Python memory of a block of code."""

    def __init__(self) -> None:
        self.start = 0.0
        self.seconds = 0.0
        self.peak_bytes = 0
        self._started_tracing = False

    def __enter__(self) -> "Timer":
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracing = True
        tracemalloc.reset_peak()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self.start
        self.peak_bytes = int(tracemalloc.get_traced_memory()[1])
        if self._started_tracing:
            tracemalloc.stop()
            self._started_tracing = False


def runtime_record(
    label: str, seconds: float, n_items: int | None = None, extra: dict[str, Any] | None = None, python_peak_bytes: int | None = None
) -> dict[str, Any]:
    """One row of the runtime table."""
    rec: dict[str, Any] = {"label": label, "seconds": float(seconds), "peak_rss_bytes": peak_rss_bytes()}
    if python_peak_bytes is not None:
        rec["python_peak_bytes"] = int(python_peak_bytes)
    if n_items:
        rec["n_items"] = int(n_items)
        rec["seconds_per_item"] = float(seconds) / int(n_items)
    if extra:
        rec.update(extra)
    return rec


def write_runtime_json(path: str | Path, records: list[dict[str, Any]], context: dict[str, Any] | None = None) -> Path:
    """Save the measurements together with the computer details."""
    return write_json(path, {"environment": environment_info(), "context": context or {}, "records": records})
