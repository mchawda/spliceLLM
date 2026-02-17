# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""PEFT LoRA adapter loader — hot-swap adapters on a base model.

Loads and unloads PEFT LoRA adapters on top of a loaded base model
without needing to reload the base weights.

Capabilities:
    - ``load_adapter(engine, adapter_path)`` — apply a LoRA adapter
    - ``unload_adapter(engine)`` — remove adapter, revert to base model
    - Validates adapter compatibility with the loaded base model
    - Supports hot-swapping: switch adapters without reloading the base
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

logger = logging.getLogger("splicellm.adapter_loader")

# ── Optional dependency detection ─────────────────────────────────────

_HAS_PEFT = False
try:
    from peft import PeftModel, PeftConfig  # type: ignore[import-untyped]
    _HAS_PEFT = True
except ImportError:
    logger.info("peft not installed — adapter loading will be unavailable")

_HAS_TORCH = False
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    pass


class AdapterLoader:
    """Manages PEFT LoRA adapter loading / unloading on a base model.

    Works directly with ``OutOfCoreEngine``.

    Usage::

        loader = AdapterLoader()

        # After the engine has a model loaded:
        info = await loader.load_adapter(engine, "/path/to/adapter")
        print(info)

        # Hot-swap to a different adapter (no base reload):
        await loader.load_adapter(engine, "/path/to/other-adapter")

        # Revert to base model:
        await loader.unload_adapter(engine)
    """

    def __init__(self) -> None:
        self._active_adapter_path: str | None = None
        self._active_adapter_config: dict | None = None
        self._is_adapted = False

    @property
    def is_adapted(self) -> bool:
        return self._is_adapted

    @property
    def active_adapter_path(self) -> str | None:
        return self._active_adapter_path

    # ── Validation ────────────────────────────────────────────────────

    @staticmethod
    def validate_adapter(adapter_path: str) -> tuple[bool, str, dict]:
        """Validate that an adapter directory is well-formed.

        Returns:
            (is_valid, message, config_dict)
        """
        p = Path(adapter_path)

        if not p.exists():
            return False, f"Adapter path does not exist: {adapter_path}", {}

        if not p.is_dir():
            return False, f"Not a directory: {adapter_path}", {}

        config_path = p / "adapter_config.json"
        if not config_path.exists():
            return False, f"Missing adapter_config.json in {adapter_path}", {}

        try:
            with open(config_path) as f:
                config = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            return False, f"Cannot read adapter_config.json: {e}", {}

        adapter_format = config.get("peft_type", "unknown")

        has_safetensors = (p / "adapter_model.safetensors").exists()
        has_bin = (p / "adapter_model.bin").exists()

        if not has_safetensors and not has_bin:
            return (
                False,
                f"No adapter weight files found in {adapter_path}",
                config,
            )

        return True, "Valid PEFT LoRA adapter", config

    @staticmethod
    def check_compatibility(
        adapter_config: dict,
        base_model_path: str | None,
    ) -> tuple[bool, str]:
        """Check if an adapter is compatible with the loaded base model."""
        if not base_model_path:
            return True, "No base model path to validate against"

        adapter_base = adapter_config.get("base_model_name_or_path", "")
        if adapter_base:
            base_name = Path(base_model_path).name
            adapter_base_name = Path(adapter_base).name

            if base_name and base_name == adapter_base_name:
                return True, "Base model name matches adapter config"

            logger.warning(
                "Adapter base model '%s' may not match loaded model '%s'",
                adapter_base,
                base_model_path,
            )

        return True, "Compatibility check passed"

    # ── Loading ───────────────────────────────────────────────────────

    async def load_adapter(
        self,
        engine: object,
        adapter_path: str,
    ) -> dict:
        """Load a PEFT LoRA adapter onto the engine's base model.

        Args:
            engine:       An OutOfCoreEngine instance with a loaded model.
            adapter_path: Path to the PEFT adapter directory.

        Returns:
            Dict with adapter info.
        """
        from splicellm.engine import OutOfCoreEngine

        if not isinstance(engine, OutOfCoreEngine):
            raise TypeError("Expected OutOfCoreEngine instance")

        if not engine.is_loaded:
            raise RuntimeError("No base model loaded — load a model first")

        is_valid, msg, config = self.validate_adapter(adapter_path)
        if not is_valid:
            raise ValueError(f"Invalid adapter: {msg}")

        is_compat, compat_msg = self.check_compatibility(config, engine.model_path)
        if not is_compat:
            raise ValueError(f"Adapter incompatible: {compat_msg}")

        if self._is_adapted:
            await self.unload_adapter(engine)

        if not _HAS_PEFT:
            raise RuntimeError(
                "peft library not installed. Install with: pip install peft"
            )

        return await self._load_peft_adapter(engine, adapter_path, config)

    async def _load_peft_adapter(
        self,
        engine: object,
        adapter_path: str,
        config: dict,
    ) -> dict:
        from splicellm.engine import OutOfCoreEngine

        if not isinstance(engine, OutOfCoreEngine):
            raise TypeError("Expected OutOfCoreEngine instance")

        if engine.model is None:
            raise RuntimeError("Engine has no model loaded")

        loop = asyncio.get_event_loop()

        def _apply_adapter() -> dict:
            logger.info("Applying PEFT adapter from %s", adapter_path)
            try:
                adapted_model = PeftModel.from_pretrained(
                    engine.model,
                    adapter_path,
                    is_trainable=False,
                )
                adapted_model.eval()
                engine.model = adapted_model

                logger.info(
                    "PEFT adapter applied: %s (rank=%s)",
                    adapter_path,
                    config.get("r", config.get("lora_rank", "?")),
                )

                return {
                    "adapter_path": adapter_path,
                    "format": "lora_peft",
                    "lora_rank": config.get("r", config.get("lora_rank")),
                    "target_modules": config.get("target_modules"),
                }
            except Exception as e:
                logger.error("Failed to apply PEFT adapter: %s", e)
                raise

        info = await loop.run_in_executor(None, _apply_adapter)

        self._active_adapter_path = adapter_path
        self._active_adapter_config = config
        self._is_adapted = True

        return info

    # ── Unloading ─────────────────────────────────────────────────────

    async def unload_adapter(self, engine: object) -> None:
        """Remove the active adapter, reverting to the base model."""
        if not self._is_adapted:
            return

        from splicellm.engine import OutOfCoreEngine

        if _HAS_PEFT and isinstance(engine, OutOfCoreEngine):
            if engine.model is not None and isinstance(engine.model, PeftModel):
                loop = asyncio.get_event_loop()

                def _remove_adapter() -> None:
                    logger.info("Unloading PEFT adapter")
                    try:
                        base_model = engine.model.get_base_model()
                        engine.model = base_model
                        engine.model.eval()
                        logger.info("PEFT adapter removed, base model restored")
                    except Exception as e:
                        logger.error("Error removing PEFT adapter: %s", e)
                        raise

                await loop.run_in_executor(None, _remove_adapter)

        prev_path = self._active_adapter_path
        self._active_adapter_path = None
        self._active_adapter_config = None
        self._is_adapted = False

        logger.info("Adapter unloaded: %s", prev_path)

    # ── Status ────────────────────────────────────────────────────────

    def status(self) -> dict:
        result: dict = {
            "is_adapted": self._is_adapted,
            "adapter_path": self._active_adapter_path,
            "peft_available": _HAS_PEFT,
        }
        if self._active_adapter_config:
            result["adapter_format"] = self._active_adapter_config.get("peft_type", "unknown")
            result["lora_rank"] = self._active_adapter_config.get(
                "r", self._active_adapter_config.get("lora_rank")
            )
        return result
