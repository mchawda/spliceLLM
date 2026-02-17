# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""Layered profiler — per-category timing and GPU memory tracking.

Records timing for each phase of out-of-core inference (disk I/O,
weight loading, forward pass, memory cleanup) and optionally monitors
peak GPU memory usage.

Usage::

    profiler = LayeredProfiler(print_memory=True)

    with profiler.measure("load_layer"):
        weights = loader.load_layer("layers.0")

    with profiler.measure("forward"):
        output = layer_module(hidden_states)

    profiler.report()
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Generator

import torch

logger = logging.getLogger("splicellm.profiler")


class LayeredProfiler:
    """Per-category timing accumulator with optional GPU memory monitoring.

    Args:
        print_memory: If True, tracks GPU memory at each profiling point.
        enabled:      If False, all profiling is a no-op (zero overhead).
    """

    def __init__(self, print_memory: bool = False, enabled: bool = True) -> None:
        self.enabled = enabled
        self.print_memory = print_memory
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._min_free_gpu: int | None = None
        self._peak_gpu_used: int | None = None

    def add(self, category: str, elapsed_ms: float) -> None:
        """Record a timing sample for a category."""
        if not self.enabled:
            return
        self._timings[category].append(elapsed_ms)
        if self.print_memory:
            self._record_gpu_memory()

    @contextmanager
    def measure(self, category: str) -> Generator[None, None, None]:
        """Context manager that times the enclosed block.

        Usage::

            with profiler.measure("load_layer"):
                weights = loader.load_layer(name)
        """
        if not self.enabled:
            yield
            return

        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.add(category, elapsed_ms)

    def _record_gpu_memory(self) -> None:
        """Record current GPU memory state."""
        if not torch.cuda.is_available():
            return
        try:
            free, total = torch.cuda.mem_get_info()
            used = total - free
            if self._min_free_gpu is None or free < self._min_free_gpu:
                self._min_free_gpu = free
            if self._peak_gpu_used is None or used > self._peak_gpu_used:
                self._peak_gpu_used = used
        except RuntimeError:
            pass

    def report(self) -> dict[str, dict]:
        """Return a summary of all collected timings.

        Returns:
            Dict of category -> {total_ms, count, avg_ms, min_ms, max_ms}.
        """
        result: dict[str, dict] = {}
        for category, samples in self._timings.items():
            total = sum(samples)
            result[category] = {
                "total_ms": round(total, 1),
                "count": len(samples),
                "avg_ms": round(total / len(samples), 1) if samples else 0,
                "min_ms": round(min(samples), 1) if samples else 0,
                "max_ms": round(max(samples), 1) if samples else 0,
            }

        if self._peak_gpu_used is not None:
            result["_gpu_memory"] = {
                "peak_used_mb": round(self._peak_gpu_used / (1024 ** 2), 1),
                "min_free_mb": round(self._min_free_gpu / (1024 ** 2), 1) if self._min_free_gpu else None,
            }

        return result

    def print_report(self) -> None:
        """Log a formatted report of all timings."""
        report = self.report()
        lines = ["SpliceLLM Profiling Report"]
        lines.append("-" * 50)

        for category, stats in report.items():
            if category == "_gpu_memory":
                lines.append(
                    f"  GPU Memory: peak={stats['peak_used_mb']}MB, "
                    f"min_free={stats['min_free_mb']}MB"
                )
                continue
            lines.append(
                f"  {category}: {stats['total_ms']:.0f}ms total "
                f"({stats['count']}x, avg={stats['avg_ms']:.0f}ms, "
                f"min={stats['min_ms']:.0f}ms, max={stats['max_ms']:.0f}ms)"
            )

        logger.info("\n".join(lines))

    def reset(self) -> None:
        """Clear all accumulated data."""
        self._timings.clear()
        self._min_free_gpu = None
        self._peak_gpu_used = None
