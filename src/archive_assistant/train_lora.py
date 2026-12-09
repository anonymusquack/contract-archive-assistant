"""Phase 5: LoRA / QLoRA supervised fine-tuning of Qwen3.5 on the archive's own prompt formats.

Where it sits: `build_sft.py` writes `data/sft/{train,dev}.jsonl` (chat messages built with the SAME
prompt functions as `answer.py`); THIS module trains an adapter on it; `answer.load_model(adapter_path=...)`
loads the adapter for the Phase 4 eval (config D). It runs on a Colab T4 but is device-agnostic, so the
same code is dry-run on the laptop CPU with a handful of examples.

    python -m archive_assistant.train_lora --config configs/lora_0.8b_colab.yaml \\
        [--max-steps N] [--train-file F] [--output-dir D]

Design choices (each explained where it happens):
- the loss covers ONLY the assistant reply (+ its end-of-turn token); we mask the labels ourselves so the
  text the model sees is byte-identical to inference (`enable_thinking=False`, the empty think block);
- LoRA on every linear layer type of Qwen3.5, including the linear-attention projections;
- resumable: Colab sessions die, so checkpoints go to the output dir and training resumes from the last one.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import importlib.util
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import TrainerCallback

from archive_assistant.modeling import load_causal_lm

# Qwen3.5 mixes two attention kinds (Phase 0): 6 full-attention layers (q/k/v/o_proj) and 18
# linear-attention (Gated DeltaNet) layers whose linear maps are in_proj_qkv, in_proj_z and out_proj.
# Adapting only q/k/v/o would leave 3/4 of the token-mixing layers untouched, so we add the linear-attention
# projections. The MLP (gate/up/down_proj) holds most of the parameters and the "knowledge/format" capacity.
# Left out on purpose: in_proj_a / in_proj_b (tiny: hidden -> 16 heads, nothing for a rank-16 update to
# learn), the embeddings and lm_head (huge vocab: 248k rows, big optimizer state, no benefit here).
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",          # full attention
    "in_proj_qkv", "in_proj_z", "out_proj",          # linear attention
    "gate_proj", "up_proj", "down_proj",             # MLP
]
IGNORE_INDEX = -100  # label value that PyTorch's cross-entropy skips


@dataclass
class TrainConfig:
    """One field per YAML key (an unknown key raises, so typos in the config cannot pass silently)."""

    model_name: str
    train_file: str
    dev_file: str
    output_dir: str
    qlora: bool = False
    lora_r: int = 16  # rank: format + refusal behaviour needs little capacity; the adapter stays ~tens of MB
    lora_alpha: int = 32  # alpha / r = 2 is the common default scale of the update
    lora_dropout: float = 0.05  # light regularisation for a few thousand examples
    learning_rate: float = 2e-4  # typical LoRA lr (10x a full fine-tune), the adapter starts from zero
    num_train_epochs: float = 2
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_seq_len: int = 4096
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 42
    fp16: str = "auto"  # "auto" = fp16 on cuda (the T4 has no fast bf16), fp32 on CPU
    gradient_checkpointing: bool = True
    eval_steps: int = 100  # a dev pass of dev_eval_limit sequences costs ~1 min on a T4; every 100 steps is enough to see overfitting
    dev_eval_limit: int = 120  # seeded subsample of dev used DURING training (the full 370 would cost 3x per eval); 0 = all
    save_steps: int = 50
    save_total_limit: int = 2
    logging_steps: int = 10
    report_to: str = "none"  # "trackio" or "none"
    max_steps: int = -1  # -1 = run the epochs; the CLI --max-steps overrides (smoke test / dry run)


def load_config(path: str | Path) -> TrainConfig:
    return TrainConfig(**yaml.safe_load(Path(path).read_text()))


# ---------------------------------------------------------------- data: chat messages -> masked tokens


def encode_example(tok: Any, messages: list[dict], max_len: int) -> dict[str, list[int]] | None:
    """Tokenize one chat example; labels are -100 everywhere except the assistant reply and its <|im_end|>.

    Why not TRL's `assistant_only_loss`: it swaps in its own "training" chat template, and we want the
    training text to be exactly what `answer.py` feeds the model: the prompt is rendered with
    `add_generation_prompt=True, enable_thinking=False` (which ends in the empty `<think>\\n\\n</think>\\n\\n`
    block), then the reply follows. We tokenize the full string ONCE (so token merges at the boundary are the
    same as at inference) and use character offsets to find where the reply starts.
    <|im_end|> is inside the loss (the model must learn to STOP); the "\\n" the template adds after it is not.
    Returns None if the example is longer than max_len (we drop rather than truncate: a truncated reply
    would teach the model to stop mid-JSON, and a truncated prompt would hide the evidence).
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("the last message of an SFT example must be the assistant target")
    prompt_text = tok.apply_chat_template(
        messages[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    full_text = prompt_text + messages[-1]["content"] + tok.eos_token  # eos_token of Qwen = <|im_end|>
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    if len(ids) > max_len:
        return None
    n_prompt_chars = len(prompt_text)
    labels = [t if start >= n_prompt_chars else IGNORE_INDEX
              for t, (start, _end) in zip(ids, enc["offset_mapping"], strict=True)]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load_sft_dataset(path: str | Path, tok: Any, max_len: int, limit: int = 0):
    """Read an SFT jsonl and return (datasets.Dataset of input_ids/labels, n_dropped_too_long)."""
    from datasets import Dataset

    rows: list[dict[str, list[int]]] = []
    dropped = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            enc = encode_example(tok, json.loads(line)["messages"], max_len)
            if enc is None:
                dropped += 1
            else:
                rows.append(enc)
            if limit and len(rows) >= limit:
                break
    return Dataset.from_list(rows), dropped


# ---------------------------------------------------------------- model + trainer


def lora_config(cfg: TrainConfig):
    from peft import LoraConfig

    return LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=LORA_TARGET_MODULES, bias="none", task_type="CAUSAL_LM")


def last_checkpoint(output_dir: str | Path) -> str | None:
    """Newest `checkpoint-N` dir with a trainer_state.json (written last, so the checkpoint is complete)."""
    from transformers.trainer_utils import get_last_checkpoint

    if not Path(output_dir).is_dir():
        return None
    ckpt = get_last_checkpoint(str(output_dir))
    return ckpt if ckpt and (Path(ckpt) / "trainer_state.json").exists() else None


def versions() -> dict[str, str]:
    names = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "bitsandbytes")
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def count_skipped_steps(scales: list[float]) -> int:
    """Optimizer steps the fp16 GradScaler skipped, from the loss scale recorded before/after each step.

    The scaler multiplies the loss by `scale` (starts at 2**16) so tiny fp16 gradients do not underflow. If any
    gradient overflows to inf/nan it SKIPS the optimizer step and halves the scale; after 2000 clean steps it
    doubles it. So in a short run every drop in the scale is one skipped step (weights unchanged).
    """
    return sum(1 for before, after in itertools.pairwise(scales) if after < before)


class LossScaleRecorder(TrainerCallback):
    """Records the GradScaler's loss scale at the start and after every optimizer step (fp16 runs only)."""

    def __init__(self) -> None:
        self.trainer: Any = None  # set right after the Trainer is built: callbacks are not given the accelerator
        self.scales: list[float] = []

    def _record(self) -> None:
        scaler = getattr(self.trainer.accelerator, "scaler", None)
        if scaler is not None:
            self.scales.append(float(scaler.get_scale()))

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._record()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._record()


def count_params(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def train(cfg: TrainConfig, limit: int = 0) -> dict[str, Any]:
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    cuda = torch.cuda.is_available()
    use_fp16 = cuda if cfg.fp16 == "auto" else cfg.fp16 == "true"  # fp16 = AUTOCAST compute, see below
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds, n_dropped = load_sft_dataset(cfg.train_file, tok, cfg.max_seq_len, limit)
    dev_ds = None
    if cfg.dev_file and Path(cfg.dev_file).exists():
        dev_ds, _ = load_sft_dataset(cfg.dev_file, tok, cfg.max_seq_len, limit)
        if cfg.dev_eval_limit and len(dev_ds) > cfg.dev_eval_limit:
            # Seeded, so every run (and every resume) evaluates on the same sequences and the dev losses compare.
            dev_ds = dev_ds.shuffle(seed=cfg.seed).select(range(cfg.dev_eval_limit))
    n_loss_tokens = sum(sum(t != IGNORE_INDEX for t in r["labels"]) for r in train_ds)  # type: ignore[index]
    print(f"train examples {len(train_ds)} (dropped {n_dropped} longer than {cfg.max_seq_len} tokens), "
          f"dev {len(dev_ds) if dev_ds is not None else 0}, loss tokens {n_loss_tokens}", flush=True)

    # Base weights: ALWAYS fp32, even on the GPU (the standard mixed-precision recipe). fp16=True then makes
    # the Trainer wrap forward/backward in torch.autocast(fp16): matmuls run in fp16 on the tensor cores, while
    # norms, softmax, the linear-attention decay (A_log, dt_bias), the master weights and the LoRA params stay
    # fp32. Loading the frozen base itself in fp16 (what we did first) left those sensitive pieces in fp16 and
    # gave `grad_norm: nan` on every step of the first T4 smoke run. Cost: text-only 0.75B x 4 bytes = 3.0 GB.
    # One shared loader (modeling.py) with inference: same module tree, so adapter keys match at inference.
    # Training WANTS the flash-linear-attention kernels if installed (2.7x faster per step on the T4).
    model: Any
    if cfg.qlora:
        from peft import prepare_model_for_kbit_training

        # nf4 matches the normal distribution of trained weights; double quant saves ~0.4 bit/param more;
        # fp16 compute because a T4 has no fast bf16.
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = load_causal_lm(cfg.model_name, torch.float32, quantization_config=bnb, use_fla=True)
        # TRL 1.19's SFTTrainer does NOT call this (only some experimental trainers do), so we do: it
        # upcasts the non-quantized params (norms, embeddings) to fp32 for stable training and sets up
        # gradient checkpointing for a frozen quantized base. Costs ~2-4 GB extra for the 2B embeddings.
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = load_causal_lm(cfg.model_name, torch.float32, use_fla=True)
    eff_batch = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    expected_steps = cfg.max_steps if cfg.max_steps > 0 else math.ceil(len(train_ds) * cfg.num_train_epochs / eff_batch)
    print(f"expected optimizer steps: {expected_steps} (= ceil({len(train_ds)} examples x {cfg.num_train_epochs} "
          f"epochs / effective batch {eff_batch}))", flush=True)

    out = Path(cfg.output_dir)
    args = SFTConfig(
        output_dir=str(out),
        max_length=cfg.max_seq_len,
        num_train_epochs=cfg.num_train_epochs, max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=cfg.warmup_ratio,  # transformers 5: a float in [0,1) = share of total steps
        weight_decay=cfg.weight_decay, max_grad_norm=cfg.max_grad_norm,
        fp16=use_fp16, bf16=False,  # explicit: TRL would otherwise default to bf16, slow on a T4
        gradient_checkpointing=cfg.gradient_checkpointing,
        eval_strategy="steps" if dev_ds is not None else "no", eval_steps=cfg.eval_steps,
        save_strategy="steps", save_steps=cfg.save_steps, save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps, report_to=cfg.report_to, seed=cfg.seed,
        # Data is already tokenized with our own labels; TRL leaves such a dataset as it is.
        remove_unused_columns=False, disable_tqdm=True,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                         processing_class=tok, peft_config=lora_config(cfg))
    scale_log = LossScaleRecorder()
    scale_log.trainer = trainer
    trainer.add_callback(scale_log)
    # fp16 mixed precision needs fp32 trainable weights (the GradScaler refuses fp16 gradients). PEFT already
    # upcasts adapters on a fp16 base, but TRL turns QLoRA adapters into bf16: cast them back to fp32.
    peft_model = trainer.model
    assert peft_model is not None
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_train, n_total = count_params(peft_model)
    print(f"trainable parameters {n_train:,} of {n_total:,} ({100 * n_train / n_total:.2f}%)", flush=True)

    resume = last_checkpoint(out)
    print("resuming from", resume if resume else "scratch (no checkpoint found)", flush=True)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    seconds = time.time() - t0

    eval_loss = trainer.evaluate()["eval_loss"] if dev_ds is not None else None
    trainer.save_model(str(out / "adapter"))  # the adapter only (a few tens of MB), not the base model
    tok.save_pretrained(str(out / "adapter"))
    history = trainer.state.log_history
    (out / "log_history.json").write_text(json.dumps(history, indent=1))
    train_losses = [h["loss"] for h in history if "loss" in h]
    summary = {
        "config": dataclasses.asdict(cfg), "resumed_from": resume,
        "global_step": trainer.state.global_step, "epochs_done": trainer.state.epoch,
        "train_examples": len(train_ds), "dropped_too_long": n_dropped,
        "first_logged_train_loss": train_losses[0] if train_losses else None,
        "final_logged_train_loss": train_losses[-1] if train_losses else None,
        "mean_train_loss_this_run": result.metrics.get("train_loss"),
        "final_dev_loss": eval_loss, "trainable_params": n_train, "total_params": n_total,
        "train_seconds_this_run": round(seconds, 1),  # a resumed run only counts its own session
        "loss_scales": scale_log.scales, "skipped_optimizer_steps": count_skipped_steps(scale_log.scales),
        "last_grad_norms": [h["grad_norm"] for h in history if "grad_norm" in h][-5:],
        "peak_cuda_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "expected_steps": expected_steps, "dev_examples_used": len(dev_ds) if dev_ds is not None else 0,
        # flash-linear-attention speeds up Qwen3.5's linear-attention layers but changes kernels/numerics a bit
        "flash_linear_attention_installed": importlib.util.find_spec("fla") is not None,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu", "fp16": use_fp16,
        "versions": versions(),
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in (
        "global_step", "first_logged_train_loss", "final_logged_train_loss", "final_dev_loss",
        "trainable_params", "skipped_optimizer_steps", "last_grad_norms", "train_seconds_this_run",
        "peak_cuda_mem_gb")}, indent=1), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--train-file", default=None)
    ap.add_argument("--dev-file", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--logging-steps", type=int, default=None)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=None)
    ap.add_argument("--eval-steps", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N examples of each file")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for field in ("max_steps", "train_file", "dev_file", "output_dir", "max_seq_len", "logging_steps",
                  "eval_steps", "save_steps", "gradient_accumulation_steps"):
        if (v := getattr(a, field)) is not None:
            setattr(cfg, field, v)
    train(cfg, a.limit)


if __name__ == "__main__":
    main()
