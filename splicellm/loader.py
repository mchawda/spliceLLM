# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""Layer loader — loads individual layers from split safetensors files.

Provides efficient loading of per-layer weight files with optional
background prefetching for pipelining disk I/O with computation.

Also includes:
    - ``safe_switch()`` — crash-proof model switching that keeps the
      previous model active if loading the new one fails.
    - Validation helpers.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from splicellm.compression import decompress_state_dict, is_compressed

logger = logging.getLogger("splicellm.loader")


# ── Switch result ─────────────────────────────────────────────────────


@dataclass
class SwitchResult:
    """Outcome of a safe_switch operation."""

    success: bool
    active_model_path: str | None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "active_model_path": self.active_model_path,
            "error": self.error,
        }


# ── LayerLoader ──────────────────────────────────────────────────────


class LayerLoader:
    """Loads model layers from split safetensors files.

    Each layer is stored as a separate .safetensors file. The loader
    provides synchronous loading, CPU-pinned loading for faster GPU
    transfer, and background prefetching.

    Args:
        model_path: Directory containing per-layer .safetensors files.
        device:     Target device for loaded tensors ('cpu', 'cuda', 'mps').
        prefetch:   Whether to enable background prefetching.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        prefetch: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.prefetch = prefetch
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._prefetch_future: Future[dict[str, torch.Tensor]] | None = None
        self._prefetch_layer_name: str | None = None

    def _layer_file(self, layer_name: str) -> Path:
        """Get the path to a layer's safetensors file."""
        path = self.model_path / f"{layer_name}.safetensors"
        if not path.exists():
            raise FileNotFoundError(
                f"Layer file not found: {path}. "
                f"Has the model been split? Run split_model() first."
            )
        return path

    def load_layer(self, layer_name: str) -> dict[str, torch.Tensor]:
        """Load a single layer's weights from disk.

        If a prefetch for this layer is already in progress, returns the
        prefetched result instead of loading again.

        Args:
            layer_name: Name of the layer (e.g. 'layers.5', 'embed_tokens').

        Returns:
            Dict mapping weight names to tensors on the target device.
        """
        # Check if this layer was prefetched
        if (
            self._prefetch_future is not None
            and self._prefetch_layer_name == layer_name
            and self._prefetch_future.done()
        ):
            try:
                result = self._prefetch_future.result()
                self._prefetch_future = None
                self._prefetch_layer_name = None
                logger.debug("Using prefetched layer: %s", layer_name)
                return result
            except Exception:
                logger.debug("Prefetch failed for %s, loading fresh", layer_name)
                self._prefetch_future = None
                self._prefetch_layer_name = None

        # Also wait on in-progress prefetch for this layer
        if (
            self._prefetch_future is not None
            and self._prefetch_layer_name == layer_name
            and not self._prefetch_future.done()
        ):
            try:
                result = self._prefetch_future.result(timeout=120)
                self._prefetch_future = None
                self._prefetch_layer_name = None
                logger.debug("Waited for prefetch of layer: %s", layer_name)
                return result
            except Exception:
                logger.debug("Prefetch wait failed for %s, loading fresh", layer_name)
                self._prefetch_future = None
                self._prefetch_layer_name = None

        path = self._layer_file(layer_name)
        logger.debug("Loading layer from disk: %s", layer_name)
        tensors = load_file(str(path), device=self.device)

        # Auto-decompress if the layer was compressed during splitting
        if is_compressed(tensors):
            logger.debug("Decompressing layer: %s", layer_name)
            tensors = decompress_state_dict(tensors, device=self.device)

        return tensors

    def load_layer_to_cpu(self, layer_name: str) -> dict[str, torch.Tensor]:
        """Load a layer to CPU with pinned memory for faster GPU transfer."""
        path = self._layer_file(layer_name)
        tensors = load_file(str(path), device="cpu")

        if torch.cuda.is_available():
            pinned = {}
            for name, tensor in tensors.items():
                pinned[name] = tensor.pin_memory()
            return pinned

        return tensors

    def _prefetch_worker(self, layer_name: str) -> dict[str, torch.Tensor]:
        """Worker function for background prefetching."""
        path = self._layer_file(layer_name)

        if self.device != "cpu" and torch.cuda.is_available():
            tensors = load_file(str(path), device="cpu")
            pinned = {}
            for name, tensor in tensors.items():
                pinned[name] = tensor.pin_memory()
            return pinned

        return load_file(str(path), device=self.device)

    def prefetch_layer(self, layer_name: str) -> Future[dict[str, torch.Tensor]]:
        """Start loading a layer in a background thread.

        The prefetched result will be automatically used by the next
        call to load_layer() if the layer names match.
        """
        if self._prefetch_future is not None and not self._prefetch_future.done():
            self._prefetch_future.cancel()

        logger.debug("Prefetching layer: %s", layer_name)
        self._prefetch_layer_name = layer_name
        self._prefetch_future = self._executor.submit(
            self._prefetch_worker, layer_name
        )
        return self._prefetch_future

    def close(self) -> None:
        """Shut down the prefetch executor."""
        self._executor.shutdown(wait=False)
        self._prefetch_future = None
        self._prefetch_layer_name = None


# ── Validation helpers ────────────────────────────────────────────────


def validate_model_path(model_path: str) -> tuple[bool, str]:
    """Validate that a model path exists and has the expected structure.

    Returns:
        (is_valid, message) tuple.
    """
    p = Path(model_path)

    if not p.exists():
        return False, f"Path does not exist: {model_path}"

    if not p.is_dir():
        return False, f"Not a directory: {model_path}"

    if not (p / "config.json").exists():
        return False, f"Missing config.json in {model_path}"

    has_safetensors = (
        (p / "model.safetensors").exists()
        or (p / "model.safetensors.index.json").exists()
        or any(p.glob("*.safetensors"))
    )
    has_bin = any(p.glob("*.bin"))

    if not has_safetensors and not has_bin:
        return False, f"No weight files (safetensors/bin) found in {model_path}"

    return True, "Model path is valid"


# ── Crash-proof model switching ───────────────────────────────────────


async def safe_switch(
    engine: object,
    to_model_path: str,
) -> SwitchResult:
    """Crash-proof model switching for OutOfCoreEngine.

    Safely transitions from one model to another. If loading the new
    model fails, the previous model remains active.

    Args:
        engine:         An OutOfCoreEngine instance.
        to_model_path:  Filesystem path for the new model.

    Returns:
        SwitchResult with success/failure status.
    """
    from splicellm.engine import OutOfCoreEngine

    if not isinstance(engine, OutOfCoreEngine):
        return SwitchResult(
            success=False,
            active_model_path=None,
            error="Expected OutOfCoreEngine instance",
        )

    is_valid, msg = validate_model_path(to_model_path)
    if not is_valid:
        return SwitchResult(
            success=False,
            active_model_path=engine._model_path,
            error=f"Validation failed: {msg}",
        )

    if engine._model_path == to_model_path and engine.is_loaded:
        return SwitchResult(
            success=True,
            active_model_path=to_model_path,
        )

    prev_path = engine._model_path
    was_loaded = engine.is_loaded

    logger.info("safe_switch: %s -> %s", prev_path or "(none)", to_model_path)

    try:
        if was_loaded:
            await engine.unload_model()

        await engine.load_model(to_model_path)

        logger.info("safe_switch: successfully switched to %s", to_model_path)
        return SwitchResult(success=True, active_model_path=to_model_path)

    except Exception as e:
        error_msg = str(e)
        logger.error("safe_switch: failed to load %s: %s", to_model_path, error_msg)

        if was_loaded and prev_path:
            try:
                logger.info("safe_switch: rolling back to %s", prev_path)
                await engine.load_model(prev_path)
                return SwitchResult(
                    success=False,
                    active_model_path=prev_path,
                    error=f"Failed to load {to_model_path}: {error_msg}. Previous model restored.",
                )
            except Exception as rollback_err:
                logger.error("safe_switch: rollback failed: %s", rollback_err)
                return SwitchResult(
                    success=False,
                    active_model_path=None,
                    error=f"Load failed: {error_msg}. Rollback failed: {rollback_err}.",
                )

        return SwitchResult(
            success=False,
            active_model_path=None,
            error=f"Failed to load {to_model_path}: {error_msg}",
        )
