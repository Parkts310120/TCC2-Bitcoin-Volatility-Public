from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
import platform as platform_module
import sys

import psutil
import torch


@dataclass(frozen=True)
class CostRecord:
    wall_seconds: float
    rss_peak_observed_bytes: int
    hardware: str
    platform: str
    python_version: str
    package_versions: dict[str, str]


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def _package_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "scipy", "arch", "psutil"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def measure_process_cost(callable_obj: Callable[..., Any], *args, **kwargs) -> tuple[Any, CostRecord]:
    process = psutil.Process()
    rss_before = int(process.memory_info().rss)
    started = perf_counter()
    result = callable_obj(*args, **kwargs)
    elapsed = perf_counter() - started
    rss_after = int(process.memory_info().rss)
    hardware = platform_module.processor() or platform_module.machine() or "unknown"
    record = CostRecord(
        wall_seconds=float(elapsed),
        rss_peak_observed_bytes=max(rss_before, rss_after),
        hardware=hardware,
        platform=platform_module.platform(),
        python_version=sys.version.split()[0],
        package_versions=_package_versions(),
    )
    return result, record
