"""Model-free tests for modeling.py: adapter key names vs the inference module tree (meta device, no weights)."""

import sys
from typing import Any

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict

from archive_assistant import modeling
from archive_assistant.train_lora import LORA_TARGET_MODULES, count_skipped_steps

# A tiny Qwen3.5 (4 layers: 3 linear-attention + 1 full attention) so the test needs no download.
TEXT = {"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
VISION = {"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32}


def peft_meta_model(vision_and_text: bool) -> Any:
    """A LoRA-wrapped Qwen3.5 on the meta device (names and shapes only, no memory, no compute)."""
    cfg = transformers.Qwen3_5Config(text_config=TEXT, vision_config=VISION)
    with torch.device("meta"):
        if vision_and_text:  # what TRL built from the model-name string (the checkpoint's architecture)
            m = transformers.Qwen3_5ForConditionalGeneration._from_config(cfg)
        else:  # what inference (AutoModelForCausalLM) builds
            m = transformers.AutoModelForCausalLM.from_config(cfg.text_config)
    lc = LoraConfig(r=4, target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM")
    return get_peft_model(m, lc)


def saved_names(peft_model: Any) -> set[str]:
    return set(get_peft_model_state_dict(peft_model).keys())


def test_same_loader_tree_passes() -> None:
    trained = peft_meta_model(vision_and_text=False)
    infer = peft_meta_model(vision_and_text=False)
    modeling.check_adapter_keys(saved_names(trained), infer)  # no raise
    assert all(".layers." in k and "language_model" not in k for k in saved_names(trained))


def test_vision_text_adapter_on_text_model_raises() -> None:
    """The original bug: adapter trained on the vision+text tree, loaded on the text-only tree."""
    old_training = peft_meta_model(vision_and_text=True)
    infer = peft_meta_model(vision_and_text=False)
    assert any("language_model" in k for k in saved_names(old_training))
    with pytest.raises(ValueError, match="does not match"):
        modeling.check_adapter_keys(saved_names(old_training), infer)


def test_missing_key_raises() -> None:
    infer = peft_meta_model(vision_and_text=False)
    keys = saved_names(infer)
    keys.pop()
    with pytest.raises(ValueError, match="missing"):
        modeling.check_adapter_keys(keys, infer)


def test_count_skipped_steps() -> None:
    assert count_skipped_steps([65536.0, 32768.0, 16384.0, 16384.0, 8192.0]) == 3
    assert count_skipped_steps([65536.0, 65536.0]) == 0  # no change = no skip
    assert count_skipped_steps([1024.0, 2048.0]) == 0  # growth after 2000 good steps is not a skip
    assert count_skipped_steps([]) == 0


def test_block_fla_unless_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(modeling.USE_FLA_ENV, raising=False)
    monkeypatch.delitem(sys.modules, modeling._QWEN35_MODELING, raising=False)  # not yet imported
    monkeypatch.setitem(sys.modules, "fla", sys.modules.get("fla"))  # restores whatever was there
    modeling.block_fla_unless_requested()
    assert sys.modules["fla"] is None  # `import fla` now raises -> transformers uses its torch kernels
    monkeypatch.delitem(sys.modules, "fla")
    monkeypatch.setenv(modeling.USE_FLA_ENV, "1")
    modeling.block_fla_unless_requested()
    assert "fla" not in sys.modules
