"""Phase 0 smoke test: load a Qwen model on CPU, generate, attach LoRA, fwd+bwd."""

import json
import resource
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "In one sentence, what is a termination clause in a contract?"
OUT = Path("results/phase0_smoke.json")
# Core Ultra 7 155H: 6 P-cores + 10 E-cores = 16 cores, 22 logical threads.
THREAD_SWEEP = (8, 12, 16)  # fp32 candidates; the best by decode tok/s becomes the default
BF16_THREADS = 16
REPEATS = 3  # timed repeats after warmup; we report the median
LONG_PROMPT_TOKENS = 2000  # typical size of a RAG prompt with several retrieved chunks


def rss_mb() -> float:
    # ru_maxrss is the PEAK resident set (KB on Linux), so every snapshot is "peak so far".
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def bench(model: Any, enc: Any, max_new: int = 64) -> dict[str, Any]:
    """Time prefill and decode separately for the current torch thread count.

    Prefill (reading the prompt) is compute-bound; decode (one token at a time) is
    memory-bandwidth-bound. They scale differently, so one blended tok/s hides both.
    """
    n_prompt = int(enc["input_ids"].shape[1])

    def timed(fn: Any) -> float:
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0

    with torch.inference_mode():
        # Prefill = one forward pass over the whole prompt, no sampling.
        prefill_s = timed(lambda: model(**enc))
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        total_s = time.perf_counter() - t0
    n_new = int(out.shape[1] - n_prompt)
    # Decode time = total minus prefill; the first token comes out of the prefill pass,
    # so only (n_new - 1) tokens were produced by decode steps.
    decode_tps = (n_new - 1) / (total_s - prefill_s)
    return {
        "new_tokens": n_new,
        "prefill_s": round(prefill_s, 4),
        "prefill_tokens_per_s": round(n_prompt / prefill_s, 1),
        "generate_total_s": round(total_s, 3),
        "decode_tokens_per_s": round(decode_tps, 2),
        "e2e_tokens_per_s": round(n_new / total_s, 2),
    }


def bench_repeated(model: Any, enc: Any, repeats: int) -> dict[str, Any]:
    """Repeat bench() and keep the median (robust to one noisy run) plus all values."""
    runs = [bench(model, enc) for _ in range(repeats)]
    out: dict[str, Any] = {"repeats": repeats}
    for key in ("prefill_tokens_per_s", "decode_tokens_per_s", "e2e_tokens_per_s"):
        vals = [r[key] for r in runs]
        out[key + "_median"] = round(statistics.median(vals), 2)
        out[key + "_all"] = vals
    out["new_tokens"] = runs[0]["new_tokens"]
    return out


def long_prompt_ids(tok: Any) -> torch.Tensor:
    """~2,000-token contract-like prompt: RAG prompts (retrieved chunks) are this long."""
    para = (
        "12.1 Termination for Convenience. Either party may terminate this Agreement for any "
        "reason upon ninety (90) days prior written notice to the other party. Upon termination, "
        "the Licensee shall cease all use of the Licensed Materials and pay all fees accrued "
        "through the effective date of termination. "
    )
    ids = tok(para * 100, return_tensors="pt")["input_ids"][:, :LONG_PROMPT_TOKENS]
    return ids


def run(model_id: str, dtype: torch.dtype) -> dict[str, Any]:
    res: dict[str, Any] = {"model": model_id, "dtype": str(dtype)}
    tok = AutoTokenizer.from_pretrained(model_id)
    t0 = time.perf_counter()
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model.eval()
    res["auto_class"] = "AutoModelForCausalLM -> " + type(model).__name__
    res["load_time_s"] = round(time.perf_counter() - t0, 2)
    res["n_params"] = sum(p.numel() for p in model.parameters())
    msgs = [{"role": "user", "content": PROMPT}]
    try:
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        res["enable_thinking_false"] = True
    except Exception:  # noqa: BLE001
        # Broad on purpose: a smoke test must record that this template kwarg is unsupported
        # (and fall back) rather than crash the whole run.
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        res["enable_thinking_false"] = False
    res["rendered_prompt_tail"] = text[-80:]
    enc = tok(text, return_tensors="pt")
    res["prompt_tokens"] = int(enc["input_ids"].shape[1])

    with torch.inference_mode():
        model.generate(**enc, max_new_tokens=4, do_sample=False)  # warmup (allocs, kernels)

    if dtype == torch.float32:
        # Hybrid CPU (6 P + 10 E cores, 22 threads): more threads is not automatically
        # faster because E-cores are slower and decode is memory-bound, so measure.
        sweep: dict[str, Any] = {}
        for n in THREAD_SWEEP:
            torch.set_num_threads(n)
            sweep[str(n)] = bench_repeated(model, enc, REPEATS)
        best = max(THREAD_SWEEP, key=lambda n: sweep[str(n)]["decode_tokens_per_s_median"])
        res["thread_sweep"] = sweep
        res["recommended_threads"] = best
    else:
        best = BF16_THREADS
        torch.set_num_threads(best)
        res["bf16_run"] = bench_repeated(model, enc, 1)
        res["note"] = "bf16 has no fast path on this CPU (~9x slower), so local runs use fp32"
    torch.set_num_threads(best)
    # Sample text from the best/only configuration, for eyeballing output quality.
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False)
    res["generated_text"] = tok.decode(
        out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
    )

    # Snapshot BEFORE the LoRA step so we can see what LoRA/backward adds on top.
    res["rss_after_generate_mb"] = round(rss_mb(), 1)

    if dtype == torch.float32:
        # Long-prompt prefill at the best thread count; time to first token = generate(1 new).
        long_enc = {"input_ids": long_prompt_ids(tok)}
        long_enc["attention_mask"] = torch.ones_like(long_enc["input_ids"])
        n_long = int(long_enc["input_ids"].shape[1])
        pre, ttft = [], []
        with torch.inference_mode():
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                model(**long_enc)
                pre.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                model.generate(**long_enc, max_new_tokens=1, do_sample=False)
                ttft.append(time.perf_counter() - t0)
        res["long_prompt"] = {
            "threads": best,
            "prompt_tokens": n_long,
            "prefill_s_median": round(statistics.median(pre), 3),
            "prefill_tokens_per_s_median": round(n_long / statistics.median(pre), 1),
            "time_to_first_token_s_median": round(statistics.median(ttft), 3),
            "time_to_first_token_s_all": [round(x, 3) for x in ttft],
        }
        res["rss_after_long_prefill_mb"] = round(rss_mb(), 1)

    # LoRA: attach, then fwd+bwd steps
    lora: dict[str, Any] = {}
    try:
        names = {
            n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
        }
        lora["linear_module_names"] = sorted(names)
        wanted = [
            n
            for n in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            if n in names
        ]
        lora["target_modules"] = wanted
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, target_modules=wanted, task_type="CAUSAL_LM"
        )
        # LoRA weights train in fp32, so bf16 models are cast up first.
        pm = get_peft_model(model.float() if dtype != torch.float32 else model, cfg)
        trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
        total = sum(p.numel() for p in pm.parameters())
        lora["trainable_params"] = trainable
        lora["total_params"] = total
        lora["trainable_pct"] = round(100 * trainable / total, 4)
        pm.train()
        # TOY BATCH, DO NOT COPY INTO SFT CODE: two identical sequences, and labels = all
        # input_ids (no masking of prompt/padding). Real SFT must mask the prompt with -100
        # so loss is only on the answer, and use real, varied examples. Here we only need
        # something that exercises forward+backward and measures its cost.
        batch = tok(
            [PROMPT + " A termination clause lets a party end the contract."] * 2,
            return_tensors="pt",
            padding=True,
        )
        lora["seq_len"] = int(batch["input_ids"].shape[1])
        lora["batch_size"] = int(batch["input_ids"].shape[0])

        def step() -> tuple[float, torch.Tensor]:
            pm.zero_grad()
            t0 = time.perf_counter()
            loss = pm(**batch, labels=batch["input_ids"]).loss
            loss.backward()
            return time.perf_counter() - t0, loss

        t_first, loss = step()
        # First call pays one-off costs (allocator, kernel setup), so report it separately.
        lora["lora_fwd_bwd_first_call_s"] = round(t_first, 3)
        times = [step()[0] for _ in range(3)]
        lora["lora_fwd_bwd_s"] = round(statistics.median(times), 3)
        lora["lora_fwd_bwd_all_s"] = [round(t, 3) for t in times]
        lora["loss"] = float(loss)
        lora["lora_grad_nonzero"] = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for n, p in pm.named_parameters()
            if "lora_" in n
        )
        lora["ok"] = True
        print(f"[lora] trainable {trainable:,}/{total:,}, loss={loss.item():.3f}")
    except Exception as e:  # noqa: BLE001
        # Broad on purpose: record a LoRA/backward failure in the JSON instead of crashing,
        # so the generation results above are still saved.
        lora.update(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc())
    res["lora"] = lora
    res["rss_after_lora_mb"] = round(rss_mb(), 1)
    return res


def child(model_id: str, dtype_name: str, out_path: str) -> None:
    """Run one (model, dtype) in this process so peak RSS is not mixed across runs."""
    torch.set_num_threads(BF16_THREADS)
    torch.manual_seed(42)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    r: dict[str, Any]
    try:
        r = run(model_id, dtype)
    except Exception as e:  # noqa: BLE001
        # Broad on purpose: a smoke test must record any failure (OOM, unsupported dtype...)
        # in the output JSON so we learn what does not work, not die with a traceback.
        r = {
            "model": model_id,
            "dtype": str(dtype),
            "error": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc(),
        }
    r["peak_rss_mb"] = round(rss_mb(), 1)
    Path(out_path).write_text(json.dumps(r))


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3].split(":")[0], sys.argv[3].split(":")[1])
        return
    models = sys.argv[1:] or ["Qwen/Qwen3.5-0.8B"]
    out: dict[str, Any] = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "thread_sweep_candidates": list(THREAD_SWEEP),
        "thread_note": "6 P + 10 E cores, 22 logical; fp32 swept, bf16 run at 16",
        "prompt": PROMPT,
        "note": "each (model, dtype) runs in its own process; LoRA step casts the model to fp32",
        "runs": [],
    }
    for mid in models:
        failed = False
        for dt in ("bf16", "fp32"):
            tmp = Path(f"results/.tmp_{dt}.json")
            subprocess.run([sys.executable, __file__, "--child", mid, f"{dt}:{tmp}"], check=False)
            r = (
                json.loads(tmp.read_text())
                if tmp.exists()
                else {"model": mid, "dtype": dt, "error": "child crashed"}
            )
            tmp.unlink(missing_ok=True)
            failed = failed or "error" in r
            out["runs"].append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "tb"}, indent=1))
        if not failed:
            break
    OUT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
