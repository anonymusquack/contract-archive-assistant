"""Tests for train_lora: config loading, LoRA target modules, assistant-only label masking."""

from pathlib import Path

import pytest

from archive_assistant import train_lora as tl

CONFIGS = Path(__file__).parent.parent / "configs"


@pytest.mark.parametrize("name", ["lora_0.8b_colab.yaml", "lora_2b_colab.yaml"])
def test_configs_load(name: str) -> None:
    cfg = tl.load_config(CONFIGS / name)
    assert cfg.lora_r == 16 and cfg.lora_alpha == 32 and cfg.seed == 42
    # effective batch 16 and the planned hyperparameters
    assert cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps == 16
    assert cfg.learning_rate == 2e-4 and cfg.num_train_epochs == 2 and cfg.max_seq_len == 4096
    assert cfg.eval_steps == 100 and cfg.dev_eval_limit == 120  # dev eval is a seeded subsample, every 100 steps
    assert cfg.save_total_limit >= 1 and cfg.report_to in ("none", "trackio")


def test_qlora_only_in_2b_config() -> None:
    assert not tl.load_config(CONFIGS / "lora_0.8b_colab.yaml").qlora
    c2 = tl.load_config(CONFIGS / "lora_2b_colab.yaml")
    assert c2.qlora and c2.model_name == "Qwen/Qwen3.5-2B"


def test_unknown_config_key_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("model_name: x\ntrain_file: a\ndev_file: b\noutput_dir: c\nlearnin_rate: 1\n")
    with pytest.raises(TypeError):
        tl.load_config(p)


def test_target_modules_cover_all_layer_kinds() -> None:
    t = set(tl.LORA_TARGET_MODULES)
    assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= t  # full attention
    assert {"in_proj_qkv", "in_proj_z", "out_proj"} <= t  # linear attention (Qwen3.5)
    assert {"gate_proj", "up_proj", "down_proj"} <= t  # MLP
    assert "lm_head" not in t and len(t) == len(tl.LORA_TARGET_MODULES)


class FakeTok:
    """Minimal tokenizer: one token per character, so offsets are trivial to reason about."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, tokenize):
        assert add_generation_prompt and enable_thinking is False and not tokenize
        return "".join(f"[{m['role']}]{m['content']}\n" for m in messages) + "[assistant]<think></think>"

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_labels_cover_only_the_assistant_reply() -> None:
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "REPLY"}]
    enc = tl.encode_example(FakeTok(), msgs, max_len=1000)
    assert enc is not None
    kept = "".join(chr(t) for t in enc["labels"] if t != tl.IGNORE_INDEX)
    assert kept == "REPLY<|im_end|>"  # the reply and the stop token, nothing from the prompt
    assert len(enc["labels"]) == len(enc["input_ids"]) == len(enc["attention_mask"])


def test_too_long_example_is_dropped_and_bad_target_rejected() -> None:
    msgs = [{"role": "user", "content": "x" * 50}, {"role": "assistant", "content": "y"}]
    assert tl.encode_example(FakeTok(), msgs, max_len=10) is None
    with pytest.raises(ValueError):
        tl.encode_example(FakeTok(), msgs[:1], max_len=1000)


@pytest.mark.model
def test_qwen_masking_matches_inference_prompt() -> None:
    from transformers import AutoTokenizer

    from archive_assistant import answer as ans

    tok = AutoTokenizer.from_pretrained(ans.MODEL_NAME)
    user = "Passages:\n\n[P1] doc_id=D section=S\nText.\n\nQuestion: what?"
    reply = ans.NOT_FOUND_JSON
    msgs = [{"role": "system", "content": ans.SYSTEM_PROMPT}, {"role": "user", "content": user},
            {"role": "assistant", "content": reply}]
    enc = tl.encode_example(tok, msgs, max_len=4096)
    assert enc is not None
    kept = [t for t in enc["labels"] if t != tl.IGNORE_INDEX]
    assert tok.decode(kept) == reply + "<|im_end|>"
    # training tokens must begin with the exact tokens inference feeds (prompt + forced `{"answer": "`)
    prompt_ids = tok(ans.chat_text(tok, ans.SYSTEM_PROMPT, user) + ans.ANSWER_PREFIX)["input_ids"]
    assert enc["input_ids"][: len(prompt_ids)] == prompt_ids
