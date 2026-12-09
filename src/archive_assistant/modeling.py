"""One way to load Qwen3.5 (and its LoRA adapter) for BOTH training and inference.

Where it sits: `train_lora.py` (Phase 5 training) and `answer.py` (Phase 4/5 inference) both call
`load_causal_lm`, and inference attaches the trained adapter with `attach_adapter`.

Why this module exists (a real bug, found on the first Colab smoke run): Qwen3.5-0.8B's checkpoint says
`architectures: ["Qwen3_5ForConditionalGeneration"]` (text + vision tower). TRL builds a model from a
model-name STRING using that architecture, so the weights were named `model.language_model.layers...`;
inference used `AutoModelForCausalLM` (text only: `model.layers...`). The adapter was saved with the first
naming and PEFT only WARNED about "missing adapter keys" at inference: the LoRA weights were never loaded and
config D would have silently been the base model. Now both sides load through the same function (text-only
`AutoModelForCausalLM`; we never use images) and `attach_adapter` raises when the key sets differ.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from typing import Any

import torch

# Env var that lets INFERENCE opt in to the flash-linear-attention (FLA) kernels. Default is off because the
# Phase 4 baselines (A-C) were generated with the reference PyTorch kernels and config D must match them.
USE_FLA_ENV = "ARCHIVE_USE_FLA"
_QWEN35_MODELING = "transformers.models.qwen3_5.modeling_qwen3_5"


def block_fla_unless_requested() -> None:
    """Make transformers use its reference PyTorch linear-attention kernels even if `fla` is installed.

    transformers decides ONCE, when `modeling_qwen3_5` is imported, whether to use the `fla` package (it tries
    `import fla` and falls back to torch code if that raises). So the switch is: put `None` into
    `sys.modules["fla"]`, which makes `import fla` raise ImportError, BEFORE the modeling module is imported.
    Training does not call this (it wants FLA: 2.7x faster); inference calls it via `load_causal_lm`.
    """
    if os.environ.get(USE_FLA_ENV) == "1":
        return
    if _QWEN35_MODELING in sys.modules and importlib.util.find_spec("fla") is not None:
        warnings.warn("modeling_qwen3_5 was already imported with fla available: FLA stays ON in this process "
                      f"(set {USE_FLA_ENV}=1 to make that explicit, or run inference in a fresh process)",
                      stacklevel=2)
        return
    sys.modules["fla"] = None  # type: ignore[assignment]


def load_causal_lm(name: str, dtype: torch.dtype, quantization_config: Any = None, use_fla: bool = False) -> Any:
    """Load the text-only causal LM, on the GPU if there is one. Same call for training and inference.

    `use_fla=False` (inference) blocks the FLA kernels; training passes True. On CPU the weights stay on CPU.
    """
    if not use_fla:
        block_fla_unless_requested()
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"dtype": dtype}
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}  # one T4 = one device; also what bitsandbytes needs
    return AutoModelForCausalLM.from_pretrained(name, **kwargs)


def saved_adapter_keys(adapter_path: str) -> set[str]:
    """Tensor names stored in the adapter file (reads the safetensors header only, no weights)."""
    from pathlib import Path

    from safetensors import safe_open

    with safe_open(str(Path(adapter_path) / "adapter_model.safetensors"), framework="pt") as f:
        return set(f.keys())


def check_adapter_keys(saved: set[str], peft_model: Any) -> None:
    """Raise if the adapter file and the model we attached it to do not describe the same LoRA tensors.

    PEFT itself only warns ("Found missing adapter keys") and leaves the LoRA B matrices at their zero
    initialisation, i.e. the base model, which is exactly the silent failure we must never ship.
    `get_peft_model_state_dict` yields the names PEFT would SAVE for this model, so a correctly matching
    adapter has an identical set.
    """
    from peft.utils import get_peft_model_state_dict

    expected = set(get_peft_model_state_dict(peft_model).keys())
    missing, unexpected = sorted(expected - saved), sorted(saved - expected)
    if missing or unexpected:
        raise ValueError(
            f"adapter does not match the model: {len(missing)} keys missing from the file "
            f"(e.g. {missing[:2]}), {len(unexpected)} unexpected in the file (e.g. {unexpected[:2]}). "
            "Was it trained on a different module tree (e.g. the vision+text model)?")


def attach_adapter(model: Any, adapter_path: str, merge: bool = True) -> Any:
    """Attach a LoRA adapter (Phase 5) saved by train_lora.py to the base model; raises on any key mismatch.

    merge=True folds the low-rank update into the base weights (W + BA), so inference runs at base-model
    speed with no extra matmuls. The result is numerically ~equal to the unmerged model (fp16 rounding aside).
    """
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(model, adapter_path)
    check_adapter_keys(saved_adapter_keys(adapter_path), peft_model)
    return peft_model.merge_and_unload() if merge else peft_model
