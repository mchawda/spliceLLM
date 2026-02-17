# Copyright 2024-2026 NIA Pte Ltd
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""SpliceLLM — out-of-core inference engine.

Runs models of any size by streaming layers from disk through memory,
one layer at a time. Only a single transformer layer is resident in memory.

Workflow:
    1. Model config and tokenizer are loaded normally (small footprint).
    2. Model skeleton is created with empty weights (no memory).
    3. During forward pass, each layer's weights are loaded from disk,
       used for computation, then discarded before the next layer.
    4. Prefetching overlaps disk I/O with GPU/CPU computation.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import AsyncIterator

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from splicellm.loader import LayerLoader
from splicellm.memory import clean_memory
from splicellm.profiler import LayeredProfiler
from splicellm.splitter import get_layer_names, is_model_split, split_model

logger = logging.getLogger("splicellm.engine")


def _download_model(repo_id: str, hf_token: str | None = None) -> str:
    """Download a HuggingFace model and return the local cache path.

    Uses huggingface_hub.snapshot_download() for incremental downloading.
    First downloads metadata only, then shard files are available locally.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required for downloading models. "
            "Install with: pip install huggingface-hub"
        )

    logger.info("Downloading model from HuggingFace: %s", repo_id)
    local_dir = snapshot_download(
        repo_id,
        token=hf_token,
    )
    logger.info("Model downloaded to %s", local_dir)
    return local_dir


def _detect_device() -> str:
    """Detect the best available compute device.

    Priority: CUDA > MPS (Apple Silicon GPU) > CPU.
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        _patch_mps_unsupported_ops()
        return "mps"
    return "cpu"


_mps_patched = False


def _patch_mps_unsupported_ops() -> None:
    """Monkey-patch torch.histc to avoid MPS 'histogram_mps' error on Int.

    MPS doesn't implement histc for integer tensors. We round-trip
    through CPU for this tiny operation.
    """
    global _mps_patched
    if _mps_patched:
        return
    _mps_patched = True

    _original_histc = torch.Tensor.histc

    def _safe_histc(self: torch.Tensor, bins: int = 100, min: int = 0, max: int = 0) -> torch.Tensor:
        orig_device = self.device
        needs_cast = not self.is_floating_point()
        work = self.cpu().float() if needs_cast or orig_device.type == "mps" else self
        return _original_histc(work, bins, min, max).to(orig_device)

    torch.Tensor.histc = _safe_histc

    _original_torch_histc = torch.histc

    def _safe_torch_histc(input: torch.Tensor, bins: int = 100, min: int = 0, max: int = 0, *, out: torch.Tensor | None = None) -> torch.Tensor:
        orig_device = input.device
        needs_cast = not input.is_floating_point()
        work = input.cpu().float() if needs_cast or orig_device.type == "mps" else input
        result = _original_torch_histc(work, bins, min, max)
        return result.to(orig_device)

    torch.histc = _safe_torch_histc

    logger.info("Patched torch.histc for MPS compatibility (Int fallback to CPU)")


class OutOfCoreEngine:
    """SpliceLLM — out-of-core inference engine.

    Runs models of any size by streaming layers from disk through memory,
    one layer at a time.

    Usage::

        engine = OutOfCoreEngine()
        await engine.load_model("/path/to/model")
        async for token in engine.generate_stream("Hello, world!"):
            print(token, end="", flush=True)
        await engine.unload_model()

    Args:
        model_search_paths: Optional list of directories to search when
            resolving model names (e.g. ``[Path.home() / ".models"]``).
        tag_to_repo: Optional mapping of short tags to HuggingFace repo IDs
            (e.g. ``{"llama3.2": "meta-llama/Llama-3.2-3B-Instruct"}``).
        hf_token: HuggingFace API token for gated/private models.
        profiling: Enable per-layer timing and GPU memory tracking.
    """

    def __init__(
        self,
        model_search_paths: list[Path] | None = None,
        tag_to_repo: dict[str, str] | None = None,
        hf_token: str | None = None,
        profiling: bool = False,
    ) -> None:
        self.config: AutoConfig | None = None
        self.model: AutoModelForCausalLM | None = None
        self.tokenizer: AutoTokenizer | None = None
        self.layer_names: list[str] = []
        self.loader: LayerLoader | None = None
        self._device = _detect_device()
        self._dtype = torch.bfloat16
        self._model_path: str | None = None
        self._model_search_paths = model_search_paths or []
        self._tag_to_repo = tag_to_repo or {}
        self._hf_token = hf_token
        self.profiler = LayeredProfiler(
            print_memory=True, enabled=profiling
        )
        self._past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._cache_seq_len: int = 0

    @property
    def device(self) -> str:
        """The compute device being used."""
        return self._device

    @property
    def is_loaded(self) -> bool:
        """True if a model skeleton is loaded and ready for inference."""
        return self.model is not None and len(self.layer_names) > 0

    @property
    def model_path(self) -> str | None:
        """Path of the currently loaded model, or None."""
        return self._model_path

    async def _resolve_model_path(self, tag: str) -> str | None:
        """Resolve a tag or model name to a local directory path.

        Resolution order:
            1. tag_to_repo mapping -> look in model_search_paths
            2. Direct search in model_search_paths
            3. Treat as HuggingFace repo ID and download
        """
        hf_repo = self._tag_to_repo.get(tag)
        if hf_repo:
            dir_name = hf_repo.split("/")[-1]
        else:
            dir_name = tag.replace(":", "-").replace("/", "-")

        # Check local search paths first
        for base in self._model_search_paths:
            candidate = base / dir_name
            if candidate.is_dir():
                has_safetensors = (
                    (candidate / "model.safetensors").exists()
                    or (candidate / "model.safetensors.index.json").exists()
                    or any(candidate.glob("*.safetensors"))
                )
                if has_safetensors:
                    logger.info("Resolved '%s' -> %s", tag, candidate)
                    return str(candidate)

        # Try downloading from HuggingFace
        repo_id = hf_repo or tag
        if "/" in repo_id:
            try:
                loop = asyncio.get_event_loop()
                local_path = await loop.run_in_executor(
                    None, _download_model, repo_id, self._hf_token
                )
                return local_path
            except Exception as e:
                logger.debug("HuggingFace download failed for '%s': %s", repo_id, e)

        logger.debug("Could not resolve model tag: %s", tag)
        return None

    async def load_model(self, model_path: str) -> None:
        """Load model config and prepare for out-of-core inference.

        Uses init_empty_weights() for zero-memory skeleton, then
        manually initializes rotary embedding buffers (inv_freq) so
        position embeddings compute correctly.

        If the model hasn't been split into per-layer files yet, this
        will run the splitter first.

        Args:
            model_path: Path to the HuggingFace model directory, or a tag
                        resolvable via tag_to_repo + model_search_paths.
        """
        from accelerate import init_empty_weights

        path = Path(model_path)
        if not path.is_dir():
            resolved = await self._resolve_model_path(model_path)
            if resolved is not None:
                path = Path(resolved)
                model_path = resolved
            else:
                raise FileNotFoundError(
                    f"Model directory not found: {model_path}. "
                    f"Not a known tag either."
                )

        logger.info("Loading model config from %s", model_path)

        loop = asyncio.get_event_loop()

        # Step 1: Load config
        self.config = await loop.run_in_executor(
            None, lambda: AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        )

        config_dtype = getattr(self.config, "torch_dtype", None)
        if config_dtype and isinstance(config_dtype, torch.dtype):
            self._dtype = config_dtype
        elif config_dtype and isinstance(config_dtype, str) and config_dtype != "None":
            self._dtype = getattr(torch, config_dtype, torch.bfloat16)
        else:
            self._dtype = torch.bfloat16
        logger.info("Model dtype: %s (device: %s)", self._dtype, self._device)

        # Step 2: Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = await loop.run_in_executor(
            None, lambda: AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        )

        # Step 3: Split model if needed
        if not is_model_split(model_path):
            logger.info("Model not yet split — splitting into per-layer files...")
            self.layer_names = await split_model(model_path)
        else:
            self.layer_names = get_layer_names(model_path)
            logger.info("Found %d pre-split layers", len(self.layer_names))

        # Step 4: Create empty model skeleton (zero memory via meta device)
        logger.info("Creating empty model skeleton...")
        with init_empty_weights():
            self.model = await loop.run_in_executor(
                None,
                lambda: AutoModelForCausalLM.from_config(
                    self.config, trust_remote_code=True
                ),
            )
        self.model.eval()
        self.model.tie_weights()

        # Step 4b: Initialize rotary embedding buffers
        self._init_rotary_buffers()

        # Step 4c: Ensure all non-meta buffers are in model dtype
        for name, buf in self.model.named_buffers():
            if buf.device != torch.device("meta") and buf.dtype != self._dtype:
                parts = name.split(".")
                parent = self.model
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                parent.register_buffer(
                    parts[-1], buf.to(self._dtype), persistent=False
                )

        # Step 5: Initialize the layer loader
        self.loader = LayerLoader(
            model_path=model_path,
            device="cpu",
            prefetch=True,
        )

        self._model_path = model_path
        logger.info(
            "Model ready for out-of-core inference on %s (%d layers)",
            self._device,
            len(self.layer_names),
        )

    async def unload_model(self) -> None:
        """Free all model resources."""
        if self.loader is not None:
            self.loader.close()
            self.loader = None

        if self.model is not None:
            del self.model
            self.model = None

        self.config = None
        self.tokenizer = None
        self.layer_names = []
        self._model_path = None
        self.clear_kv_cache()

        clean_memory()
        logger.info("Model unloaded")

    def _apply_layer_weights(
        self, layer_module: torch.nn.Module, weights: dict[str, torch.Tensor]
    ) -> None:
        """Load weight tensors into a module, moving them to the target device."""
        state_dict = layer_module.state_dict()
        for param_name in state_dict:
            for weight_name, tensor in weights.items():
                if weight_name.endswith(param_name) or param_name in weight_name:
                    device_tensor = tensor.to(self._device)
                    parts = param_name.split(".")
                    module = layer_module
                    for part in parts[:-1]:
                        module = getattr(module, part)
                    setattr(module, parts[-1], torch.nn.Parameter(device_tensor, requires_grad=False))
                    break

    def _init_rotary_buffers(self) -> None:
        """Initialize rotary embedding buffers (inv_freq) on CPU.

        After init_empty_weights(), all buffers live on 'meta' device.
        Rotary embeddings need real inv_freq values to compute cos/sin.
        """
        if self.model is None or self.config is None:
            return

        rotary_emb = getattr(self.model.model, "rotary_emb", None)
        if rotary_emb is None:
            return

        head_dim = getattr(self.config, "head_dim", None)
        if head_dim is None:
            hidden_size = getattr(self.config, "hidden_size", 4096)
            num_heads = getattr(self.config, "num_attention_heads", 32)
            head_dim = hidden_size // num_heads

        rope_theta = getattr(self.config, "rope_theta", 10000.0)

        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

        if hasattr(rotary_emb, "inv_freq"):
            rotary_emb.inv_freq = inv_freq
        else:
            rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)

        logger.info(
            "Initialized rotary buffers: head_dim=%d, rope_theta=%.0f",
            head_dim, rope_theta,
        )

    @staticmethod
    def _dequantize_mxfp4(
        blocks: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        """Dequantize MXFP4 blocks + scales into a dense bfloat16 tensor.

        MXFP4 packs two E2M1 FP4 values per uint8 byte (nibble-packed):
            High nibble (bits 7-4): first value  [sign, exp(2), man(1)]
            Low nibble  (bits 3-0): second value [sign, exp(2), man(1)]

        Each block of 16 bytes = 32 FP4 values, sharing one E8M0 scale.
        """
        def _decode_nibble(nibble: torch.Tensor) -> torch.Tensor:
            sign = ((nibble >> 3) & 1).to(torch.float32)
            exp = ((nibble >> 1) & 0x3).to(torch.float32)
            man = (nibble & 0x1).to(torch.float32)

            is_zero = (exp == 0) & (man == 0)
            is_subnorm = (exp == 0) & (man == 1)

            value = torch.where(
                is_zero,
                torch.zeros_like(exp),
                torch.where(
                    is_subnorm,
                    torch.full_like(exp, 0.5),
                    (2.0 ** (exp - 1)) * (1.0 + man * 0.5),
                ),
            )
            return value * (1 - 2 * sign)

        hi = (blocks >> 4) & 0xF
        lo = blocks & 0xF

        val_hi = _decode_nibble(hi)
        val_lo = _decode_nibble(lo)

        shape = list(val_hi.shape)
        interleaved = torch.stack([val_hi, val_lo], dim=-1)
        interleaved = interleaved.reshape(
            shape[:-1] + [shape[-1] * 2]
        )

        scale_float = (2.0 ** (scales.to(torch.float32) - 127.0)).unsqueeze(-1)
        result = interleaved * scale_float

        orig_shape = list(result.shape)
        new_shape = orig_shape[:-2] + [orig_shape[-2] * orig_shape[-1]]
        return result.reshape(new_shape).to(torch.bfloat16)

    def _load_weights_into_module(
        self, module: torch.nn.Module, weights: dict[str, torch.Tensor],
        module_prefix: str = "",
    ) -> None:
        """Load weights into a module, dequantizing MXFP4 blocks on the fly."""
        local_state: dict[str, torch.Tensor] = {}

        stripped: dict[str, torch.Tensor] = {}
        for full_name, tensor in weights.items():
            if module_prefix and full_name.startswith(module_prefix):
                local_name = full_name[len(module_prefix):]
            else:
                local_name = full_name
            stripped[local_name] = tensor

        processed_mxfp4: set[str] = set()
        for local_name, tensor in stripped.items():
            if local_name.endswith("_blocks"):
                base_name = local_name[: -len("_blocks")]
                scales_name = base_name + "_scales"
                if scales_name in stripped and base_name not in processed_mxfp4:
                    blocks = stripped[local_name]
                    scales = stripped[scales_name]
                    dense = self._dequantize_mxfp4(blocks, scales)
                    if dense.ndim >= 2:
                        dense = dense.transpose(-2, -1).contiguous()
                    local_state[base_name] = dense.to(device=self._device)
                    processed_mxfp4.add(base_name)
                    logger.debug(
                        "Dequantized MXFP4: %s -> %s", local_name, list(dense.shape)
                    )
                continue
            elif local_name.endswith("_scales"):
                continue

            if tensor.is_floating_point():
                tensor = tensor.to(device=self._device, dtype=self._dtype)
            else:
                tensor = tensor.to(device=self._device)
            local_state[local_name] = tensor

        missing, unexpected = module.load_state_dict(
            local_state, strict=False, assign=True
        )
        if missing:
            logger.debug("Missing keys in %s: %s", module_prefix, missing)
        if unexpected:
            logger.debug("Unexpected keys in %s: %s", module_prefix, unexpected)

    def _move_module_to_meta(self, module: torch.nn.Module) -> None:
        """Move all parameters of a module to the 'meta' device (frees memory)."""
        for param_name, _param in list(module.named_parameters(recurse=True)):
            parts = param_name.split(".")
            target = module
            for part in parts[:-1]:
                target = getattr(target, part)
            setattr(
                target,
                parts[-1],
                torch.nn.Parameter(
                    torch.empty(0, device="meta"), requires_grad=False
                ),
            )

    def clear_kv_cache(self) -> None:
        """Clear the KV cache (call when starting a new conversation)."""
        self._past_key_values = None
        self._cache_seq_len = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Run a single forward pass using layer-by-layer disk streaming.

        For each layer in sequence:
            1. Prefetch the next layer in a background thread
            2. Load current layer weights to the compute device
            3. Run forward pass through the layer
            4. Move layer weights to 'meta' device (frees memory)
            5. Clean memory

        When ``use_cache=True``, KV tensors from each attention layer are
        cached between calls. Subsequent calls only need to process new
        tokens (incremental decoding), avoiding O(n²) recomputation.

        Args:
            input_ids: Tokenized input tensor of shape (batch, seq_len).
            use_cache: If True, cache and reuse KV tensors across calls.

        Returns:
            Logits tensor of shape (batch, seq_len, vocab_size).
        """
        if self.model is None or self.loader is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        profiler = self.profiler
        model = self.model
        device = self._device

        input_ids = input_ids.to(device)

        # When using cache, trim input_ids to only new tokens
        if use_cache and self._past_key_values is not None:
            input_ids = input_ids[:, self._cache_seq_len:]

        # ── Embedding layer ──────────────────────────────────────────
        with profiler.measure("load_embed"):
            embed_weights = self.loader.load_layer("embed_tokens")
            self._load_weights_into_module(
                model.model.embed_tokens, embed_weights, "model.embed_tokens."
            )
        with profiler.measure("forward_embed"):
            hidden_states = model.model.embed_tokens(input_ids).to(self._dtype)
        self._move_module_to_meta(model.model.embed_tokens)
        del embed_weights
        clean_memory()

        # ── Transformer layers ───────────────────────────────────────
        full_seq_len = (
            self._cache_seq_len + hidden_states.shape[1]
            if use_cache and self._past_key_values is not None
            else hidden_states.shape[1]
        )
        new_seq_len = hidden_states.shape[1]

        # Position IDs for the new tokens (offset by cache length)
        cache_offset = self._cache_seq_len if use_cache and self._past_key_values else 0
        position_ids = torch.arange(
            cache_offset, cache_offset + new_seq_len,
            dtype=torch.long, device=device,
        ).unsqueeze(0)

        position_embeddings = None
        rotary_emb = getattr(model.model, "rotary_emb", None)
        if rotary_emb is not None:
            with torch.no_grad():
                try:
                    pe = rotary_emb(hidden_states, position_ids)
                    if isinstance(pe, tuple):
                        position_embeddings = tuple(
                            t.to(self._dtype) for t in pe
                        )
                    else:
                        position_embeddings = pe.to(self._dtype)
                except Exception:
                    logger.debug("rotary_emb call failed, trying with seq_len")
                    try:
                        pe = rotary_emb(hidden_states, seq_len=full_seq_len)
                        if isinstance(pe, tuple):
                            position_embeddings = tuple(
                                t.to(self._dtype) for t in pe
                            )
                        else:
                            position_embeddings = pe.to(self._dtype)
                    except Exception:
                        logger.debug("rotary_emb fallback also failed")

        new_past_key_values: list[tuple[torch.Tensor, torch.Tensor]] = []
        layer_counter = 0

        for i, layer_name in enumerate(self.layer_names):
            if not layer_name.startswith("layers."):
                continue

            layer_idx = int(layer_name.split(".")[1])
            layer_module = model.model.layers[layer_idx]

            next_layer_idx = i + 1
            if next_layer_idx < len(self.layer_names):
                next_name = self.layer_names[next_layer_idx]
                if self.loader.prefetch:
                    self.loader.prefetch_layer(next_name)

            with profiler.measure("load_layer"):
                layer_weights = self.loader.load_layer(layer_name)
                self._load_weights_into_module(
                    layer_module, layer_weights,
                    f"model.layers.{layer_idx}.",
                )

            with profiler.measure("forward_layer"):
                with torch.no_grad():
                    kwargs: dict = {"position_ids": position_ids}
                    if position_embeddings is not None:
                        kwargs["position_embeddings"] = position_embeddings

                    # Pass cached KV if available
                    if use_cache and self._past_key_values is not None:
                        kwargs["past_key_value"] = self._past_key_values[layer_counter]

                    kwargs["use_cache"] = use_cache

                    layer_output = layer_module(
                        hidden_states.to(self._dtype), **kwargs
                    )

                    if isinstance(layer_output, tuple):
                        hidden_states = layer_output[0]
                        # Capture new KV cache if returned
                        if use_cache and len(layer_output) > 1 and layer_output[1] is not None:
                            kv = layer_output[1]
                            # Move KV cache to CPU to save GPU memory
                            if isinstance(kv, tuple) and len(kv) == 2:
                                new_past_key_values.append(
                                    (kv[0].cpu(), kv[1].cpu())
                                )
                            else:
                                new_past_key_values.append(kv)
                    else:
                        hidden_states = layer_output

            layer_counter += 1
            self._move_module_to_meta(layer_module)
            del layer_weights
            clean_memory()

        # Update cached KV state
        if use_cache and new_past_key_values:
            self._past_key_values = new_past_key_values
            self._cache_seq_len = full_seq_len

        # ── Final norm ───────────────────────────────────────────────
        if "norm" in self.layer_names:
            with profiler.measure("load_norm"):
                norm_weights = self.loader.load_layer("norm")
                self._load_weights_into_module(
                    model.model.norm, norm_weights, "model.norm."
                )
            with profiler.measure("forward_norm"):
                hidden_states = model.model.norm(hidden_states)
            self._move_module_to_meta(model.model.norm)
            del norm_weights
            clean_memory()

        # ── LM head ─────────────────────────────────────────────────
        if "lm_head" in self.layer_names:
            with profiler.measure("load_lm_head"):
                lm_weights = self.loader.load_layer("lm_head")
                self._load_weights_into_module(
                    model.lm_head, lm_weights, "lm_head."
                )
            with profiler.measure("forward_lm_head"):
                logits = model.lm_head(hidden_states)
            self._move_module_to_meta(model.lm_head)
            del lm_weights
        else:
            with profiler.measure("load_lm_head"):
                embed_weights = self.loader.load_layer("embed_tokens")
                self._load_weights_into_module(
                    model.model.embed_tokens, embed_weights, "model.embed_tokens."
                )
            with profiler.measure("forward_lm_head"):
                logits = F.linear(hidden_states, model.model.embed_tokens.weight)
            self._move_module_to_meta(model.model.embed_tokens)
            del embed_weights

        clean_memory()
        return logits

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        generated_ids: list[int] | None = None,
    ) -> int:
        """Sample the next token from logits using temperature and top-p."""
        if generated_ids and repetition_penalty != 1.0:
            for token_id in set(generated_ids):
                if logits[token_id] > 0:
                    logits[token_id] /= repetition_penalty
                else:
                    logits[token_id] *= repetition_penalty

        if temperature <= 0:
            return logits.argmax(dim=-1).item()

        logits = logits / temperature

        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        return next_token.item()

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        use_cache: bool = True,
    ) -> AsyncIterator[str]:
        """Generate tokens one at a time, yielding each as a string.

        When ``use_cache=True`` (default), uses KV-cache for incremental
        decoding — only the new token is processed on each step instead
        of the entire sequence. This is significantly faster for long
        sequences.

        Args:
            prompt:             The input text prompt.
            max_new_tokens:     Maximum number of tokens to generate.
            temperature:        Sampling temperature.
            top_p:              Nucleus sampling threshold.
            repetition_penalty: Penalty for repeated tokens.
            use_cache:          Use KV-cache for incremental decoding.

        Yields:
            Individual token strings as they are generated.
        """
        if not self.is_loaded:
            raise RuntimeError("No model loaded. Call load_model() first.")

        tokenizer = self.tokenizer
        loop = asyncio.get_event_loop()

        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        generated_ids = input_ids[0].tolist()

        eos_token_id = getattr(tokenizer, "eos_token_id", None)

        # Reset profiler and KV cache for this generation
        self.profiler.reset()
        self.clear_kv_cache()

        for _ in range(max_new_tokens):
            input_tensor = torch.tensor([generated_ids])

            logits = await loop.run_in_executor(
                None, self.forward, input_tensor, use_cache
            )

            next_logits = logits[0, -1, :].float()

            next_token_id = self._sample_next_token(
                next_logits,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_ids=generated_ids,
            )

            if eos_token_id is not None and next_token_id == eos_token_id:
                break

            generated_ids.append(next_token_id)

            token_text = tokenizer.decode(
                [next_token_id], skip_special_tokens=True
            )
            if token_text:
                yield token_text

        # Print profiling report if enabled
        if self.profiler.enabled:
            self.profiler.print_report()

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        use_cache: bool = True,
    ) -> str:
        """Generate a full response (non-streaming).

        Returns:
            The complete generated text.
        """
        tokens: list[str] = []
        async for token in self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
        ):
            tokens.append(token)
        return "".join(tokens)
