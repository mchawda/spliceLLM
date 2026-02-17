# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""Layer compression — NF4 and 8-bit blockwise quantization of split layers.

Compresses per-layer safetensors files to reduce disk size and I/O time.
Since out-of-core inference is I/O-bound, smaller files = faster inference.

Supports:
    - **4-bit NF4** (bitsandbytes): ~4x size reduction, minimal accuracy loss.
    - **8-bit blockwise** (bitsandbytes): ~2x size reduction, near-lossless.
    - **None**: No compression (original float16/bfloat16 weights).

Compressed layers are decompressed on-the-fly during inference by the
``decompress_state_dict()`` function.

Requires: ``pip install bitsandbytes`` (optional dependency).
"""

from __future__ import annotations

import logging
from typing import Literal

import torch

logger = logging.getLogger("splicellm.compression")

CompressionMode = Literal["4bit", "8bit", None]

_HAS_BNB = False
try:
    import bitsandbytes as bnb
    import bitsandbytes.functional as bnb_f
    _HAS_BNB = True
except ImportError:
    pass


def _check_bnb() -> None:
    if not _HAS_BNB:
        raise ImportError(
            "bitsandbytes is required for compression. "
            "Install with: pip install bitsandbytes"
        )


def compress_state_dict(
    state_dict: dict[str, torch.Tensor],
    mode: CompressionMode = "4bit",
) -> dict[str, torch.Tensor]:
    """Compress a layer state dict for smaller on-disk storage.

    Only compresses floating-point tensors with >= 2 dimensions.
    Scalars, 1-D tensors (biases, norms), and integer tensors are
    kept as-is.

    Args:
        state_dict: Layer weights (name -> tensor).
        mode:       ``'4bit'``, ``'8bit'``, or ``None``.

    Returns:
        New state dict with compressed weights and quantization metadata.
    """
    if mode is None:
        return state_dict

    _check_bnb()

    compressed: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        # Only compress large floating-point weight matrices
        if not tensor.is_floating_point() or tensor.ndim < 2:
            compressed[name] = tensor
            continue

        flat = tensor.flatten().cuda().float()

        if mode == "4bit":
            quantized, quant_state = bnb_f.quantize_nf4(flat, blocksize=64)
            compressed[f"{name}.4bit"] = quantized.cpu()
            # Save quant state components
            compressed[f"{name}.absmax"] = quant_state.absmax.cpu()
            compressed[f"{name}.shape"] = torch.tensor(list(tensor.shape))
            compressed[f"{name}.dtype"] = torch.tensor(
                _dtype_to_int(tensor.dtype)
            )
            if quant_state.nested:
                compressed[f"{name}.nested_absmax"] = quant_state.state2.absmax.cpu()

        elif mode == "8bit":
            quantized, quant_state = bnb_f.quantize_blockwise(
                flat, blocksize=2048
            )
            compressed[f"{name}.8bit"] = quantized.cpu()
            compressed[f"{name}.absmax"] = quant_state.absmax.cpu()
            compressed[f"{name}.code"] = quant_state.code.cpu()
            compressed[f"{name}.shape"] = torch.tensor(list(tensor.shape))
            compressed[f"{name}.dtype"] = torch.tensor(
                _dtype_to_int(tensor.dtype)
            )

        del flat

    return compressed


def decompress_state_dict(
    state_dict: dict[str, torch.Tensor],
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Decompress a state dict that was compressed with compress_state_dict().

    Automatically detects whether the state dict contains 4-bit, 8-bit,
    or uncompressed weights based on key suffixes.

    Args:
        state_dict: Possibly-compressed layer weights.
        device:     Target device for decompressed tensors.

    Returns:
        State dict with all weights decompressed to their original dtype.
    """
    # Quick check: any compressed keys?
    has_4bit = any(k.endswith(".4bit") for k in state_dict)
    has_8bit = any(k.endswith(".8bit") for k in state_dict)

    if not has_4bit and not has_8bit:
        return state_dict

    _check_bnb()

    decompressed: dict[str, torch.Tensor] = {}
    processed: set[str] = set()

    for key in state_dict:
        if key.endswith(".4bit"):
            base = key[:-5]  # strip ".4bit"
            if base in processed:
                continue
            processed.add(base)

            quantized = state_dict[key].cuda()
            absmax = state_dict[f"{base}.absmax"].cuda()
            shape = tuple(state_dict[f"{base}.shape"].tolist())
            orig_dtype = _int_to_dtype(
                state_dict[f"{base}.dtype"].item()
            )

            # Reconstruct QuantState
            quant_state = bnb_f.QuantState(
                absmax=absmax,
                blocksize=64,
                quant_type="nf4",
                dtype=torch.float32,
                shape=torch.Size([absmax.numel() * 64]),
            )

            # Check for nested quantization
            nested_key = f"{base}.nested_absmax"
            if nested_key in state_dict:
                quant_state.nested = True
                quant_state.state2 = bnb_f.QuantState(
                    absmax=state_dict[nested_key].cuda(),
                    blocksize=256,
                    quant_type="linear",
                    dtype=torch.float32,
                )

            dequantized = bnb_f.dequantize_nf4(quantized, quant_state)
            tensor = dequantized.reshape(shape).to(orig_dtype).to(device)
            decompressed[base] = tensor

        elif key.endswith(".8bit"):
            base = key[:-5]  # strip ".8bit"
            if base in processed:
                continue
            processed.add(base)

            quantized = state_dict[key].cuda()
            absmax = state_dict[f"{base}.absmax"].cuda()
            code = state_dict[f"{base}.code"].cuda()
            shape = tuple(state_dict[f"{base}.shape"].tolist())
            orig_dtype = _int_to_dtype(
                state_dict[f"{base}.dtype"].item()
            )

            quant_state = bnb_f.QuantState(
                absmax=absmax,
                code=code,
                blocksize=2048,
                quant_type="linear",
                dtype=torch.float32,
            )

            dequantized = bnb_f.dequantize_blockwise(quantized, quant_state)
            tensor = dequantized.reshape(shape).to(orig_dtype).to(device)
            decompressed[base] = tensor

        elif not any(
            key.endswith(suffix)
            for suffix in (".absmax", ".shape", ".dtype", ".code", ".nested_absmax")
        ):
            # Uncompressed tensor (bias, norm, etc.)
            decompressed[key] = state_dict[key]

    return decompressed


def is_compressed(state_dict: dict[str, torch.Tensor]) -> CompressionMode:
    """Detect the compression mode of a state dict.

    Returns:
        ``'4bit'``, ``'8bit'``, or ``None``.
    """
    for key in state_dict:
        if key.endswith(".4bit"):
            return "4bit"
        if key.endswith(".8bit"):
            return "8bit"
    return None


# ── Dtype encoding helpers ────────────────────────────────────────────

_DTYPE_MAP = {
    0: torch.float32,
    1: torch.float16,
    2: torch.bfloat16,
    3: torch.float64,
}
_DTYPE_REVERSE = {v: k for k, v in _DTYPE_MAP.items()}


def _dtype_to_int(dtype: torch.dtype) -> int:
    return _DTYPE_REVERSE.get(dtype, 0)


def _int_to_dtype(i: int) -> torch.dtype:
    return _DTYPE_MAP.get(i, torch.float32)
