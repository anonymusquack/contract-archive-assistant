# Contract Archive Assistant: project conventions

PLAN.md is the source of truth. Read it first. Learning project, not legal advice.

## Stack
Python 3.12 (uv), PyTorch CPU wheels, transformers, peft, trl, sentence-transformers,
rank-bm25, FastAPI, SQLite. Front end later: React + TS + Vite + Tailwind (web/).
Models: Qwen/Qwen3.5-0.8B (main), Qwen3.5-2B (Colab QLoRA), Qwen3-0.6B (fallback).

## Commands (uv only, never system python or pip)
- `uv sync`
- `uv run pytest -q` (model-free; `uv run pytest -m model` also loads Qwen, slow)
- `uv run ruff check`
- `uv run pyright`
- `uv run python scripts/<name>.py`
- Add deps with `uv add`. bitsandbytes is GPU-only and lives only in the Colab notebooks.

## Layout
- `src/archive_assistant/`: reusable code (ingest, index, extract, answer, evidence, ...)
- `scripts/`: runnable one-off scripts; `configs/`: YAML; `notebooks/`: Colab notebooks (`colab_*.ipynb`)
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
- Owner rule (2026-12-09): never run model work (training, generation, model dry runs) on the CPU when the
  Colab GPU is a viable option; it's wasted time. Prove model code paths in the notebook's smoke cell on the T4.
  Local CPU is for model-free work: unit tests, tokenizer-only checks, data building, lint/types.
- The owner allows using as much CPU as needed. Scale by running SEVERAL PROCESSES in parallel
  (e.g. 2-3 workers x 6-8 threads, each on a slice of the questions/configs), not more threads per
  process (one Qwen process is slower above 8 threads). Keep total RAM under ~26 GB (~7 GB per Qwen worker).
- From Phase 4 on, model runs (Qwen eval, training) execute on Google Colab, free T4 (16 GB): fp16, not bf16
  (T4 has no fast bf16); sessions can drop after 1-3 h, so notebooks checkpoint to Drive and resume.
  Notebooks clone the private GitHub repo, `uv sync`, rebuild data with `python -m archive_assistant.ingest`,
  and write results files to download into `results/`. Library code stays device-agnostic (cuda if available).
  The lead/owner runs the notebooks; agents write them and test the code path locally on a tiny CPU subset.

## Reproducibility
- Seed everything (default seed 42): random, numpy, torch, split, simulated metadata.

## Process
- Outward-facing actions need the owner's OK. Approved (2026-12-08): pushing commits to the PRIVATE repo
  github.com/anonymusquack/contract-archive-assistant (lead pushes after each phase commit). Still ask before:
  making it public, HF Hub uploads, Spaces, logins. Agents never push.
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
