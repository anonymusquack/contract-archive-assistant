# Contract Archive Assistant: project conventions

PLAN.md is the source of truth. Read it first. Learning project, not legal advice.

## Stack
Python 3.12 (uv), PyTorch CPU wheels, transformers, peft, trl, sentence-transformers,
rank-bm25, FastAPI, SQLite. Front end later: React + TS + Vite + Tailwind (web/).
Models: Qwen/Qwen3.5-0.8B (main), Qwen3.5-2B (Kaggle QLoRA), Qwen3-0.6B (fallback).

## Commands (uv only, never system python or pip)
- `uv sync`
- `uv run pytest -q`
- `uv run ruff check`
- `uv run pyright`
- `uv run python scripts/<name>.py`
- Add deps with `uv add`. bitsandbytes is GPU-only and lives only in the Kaggle notebook.

## Layout
- `src/archive_assistant/`: reusable code (ingest, index, extract, answer, evidence, ...)
- `scripts/`: runnable one-off scripts; `configs/`: YAML; `notebooks/`: Kaggle notebook
- `data/raw` (gitignored), `data/processed`, `data/eval`; `tests/`; `results/`

## Data rules
- Split by CONTRACT, never by clause or chunk. The split file from Phase 1 is fixed.
- No leakage: test contracts never appear in training data, prompts tuned, or hyperparameter choices.
- Never tune on the test set. Use a validation slice of train contracts.

## Product rules
- Evidence or silence: every claim cites doc + section + exact quote, checked by code
  against the source text. No evidence means "not found in the archive".
- TOP PRIORITY: abstain rather than hallucinate. Hallucination rate and abstention accuracy are the
  headline metrics; when in doubt, the system says "not found in the archive".

## Reporting
- Report numbers honestly, including bad ones. Include errors and failures verbatim.
- Results go to `results/` as JSON/CSV with versions, seeds, and dataset revisions.

## Compute
- Local: CPU only (Core Ultra 7 155H: 16 cores = 6 P + 10 E, 22 threads; 30 GB RAM). Size jobs for it; run a tiny run first; print progress.
- Kaggle free GPU for the 2B QLoRA run. Same code, different config in `configs/`.

## Reproducibility
- Seed everything (default seed 42): random, numpy, torch, split, simulated metadata.

## Process
- No outward-facing actions without asking: no git push, HF uploads, Spaces, logins.
- The lead commits at the end of each phase. Implementers do not commit.
- Keep code small and typed; add pytest tests for logic.

## Code style (this project is also a learning project for the owner)
- Simplest code that works: plain functions, few abstractions, no clever frameworks.
- Every module starts with a docstring: what it does and where it sits in the pipeline.
- Comment the WHY at key steps (why split by contract, why RRF, why this LoRA rank / threshold).
- Magic numbers become named constants with a one-line comment on where the value comes from.

## Known facts (Phase 0)
- Qwen3.5-0.8B on this CPU: use fp32 (bf16 is ~18x slower) and `torch.set_num_threads(8)` (8 threads ~14 tok/s decode;
  16 threads is slower, E-core contention). A 2,000-token RAG prompt takes ~15 s to prefill and ~7 GB RAM.
- `AutoModelForCausalLM` loads the text-only `Qwen3_5ForCausalLM`; chat template supports `enable_thinking=False`.
- Qwen3.5 mixes full-attention (`q/k/v/o_proj`) and linear-attention (`in_proj_*`, `out_proj`) layers.
- CUAD text = the `context` field of `CUAD_v1.json` (HF `theatticusproject/cuad`, rev a3c393f5).
