# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""SpliceLLM — out-of-core inference engine for large language models.

Run models of any size by streaming layers from disk through memory,
one layer at a time.

Modules:
    engine         — Main OutOfCoreEngine (layer-by-layer forward passes)
    loader         — LayerLoader (per-layer safetensors loading + prefetch)
    splitter       — Split HuggingFace models into per-layer files
    memory         — Aggressive memory cleanup utilities
    memory_guard   — OOM prevention and background memory monitoring
    speculative    — Speculative (draft-then-verify) decoding
    adapter_loader — PEFT LoRA adapter hot-swapping
    profiler       — Per-layer timing and GPU memory tracking
    compression    — NF4 / 8-bit layer compression for faster I/O
"""

from splicellm.engine import OutOfCoreEngine
from splicellm.loader import LayerLoader, SwitchResult, safe_switch, validate_model_path
from splicellm.splitter import (
    split_model,
    is_model_split,
    get_layer_names,
    check_disk_space,
    InsufficientDiskSpaceError,
)
from splicellm.memory import clean_memory
from splicellm.memory_guard import MemoryGuard, MemorySnapshot, PreflightResult
from splicellm.speculative import SpeculativeDecoder, SpeculativeStats
from splicellm.adapter_loader import AdapterLoader
from splicellm.profiler import LayeredProfiler
from splicellm.compression import (
    compress_state_dict,
    decompress_state_dict,
    is_compressed,
    CompressionMode,
)

__version__ = "0.2.0"

__all__ = [
    # Core
    "OutOfCoreEngine",
    "LayerLoader",
    "split_model",
    "clean_memory",
    # Safety
    "MemoryGuard",
    "MemorySnapshot",
    "PreflightResult",
    "safe_switch",
    "SwitchResult",
    "validate_model_path",
    "check_disk_space",
    "InsufficientDiskSpaceError",
    # Advanced
    "SpeculativeDecoder",
    "SpeculativeStats",
    "AdapterLoader",
    # Profiling
    "LayeredProfiler",
    # Compression
    "compress_state_dict",
    "decompress_state_dict",
    "is_compressed",
    "CompressionMode",
    # Utilities
    "is_model_split",
    "get_layer_names",
]
