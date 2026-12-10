# Contract Archive Assistant

Ask questions about an archive of 509 real commercial contracts and get answers that quote the contract
word for word. When the archive does not contain the answer, the assistant says **"not found in the archive"**
instead of guessing.

The project combines a small language model (Qwen3.5-0.8B), retrieval (BM25 + embeddings + reranker), a LoRA
fine-tune, and a stack of abstention checks. It is a **learning project**: the model is deliberately small,
so everything runs on a laptop CPU and every step can be inspected. The answers are often imperfect, and the
docs show where and why.

**How it all works, and why the repo is laid out this way: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).**

## Try it

You need [uv](https://docs.astral.sh/uv/) and about 8 GB of free RAM. No GPU is needed.

```bash
git clone https://github.com/anonymusquack/contract-archive-assistant.git
cd contract-archive-assistant
uv sync                                         # Python 3.12 + CPU PyTorch, a few minutes
uv run python -m archive_assistant.ingest       # downloads CUAD (~40 MB) and builds the archive, ~30 s
uv run python scripts/ask.py                    # pick a showcase question or type your own
```

The first `ask.py` run downloads Qwen3.5-0.8B, an embedding model and a reranker from Hugging Face
(~3 GB in total). After that, each question takes about 20-60 s on a CPU.

```
Q: How much notice is needed to stop HAL-2017-0017 (our joint venture agreement) from renewing?

route: obligations (doc id HAL-2017-0017)

ANSWER: Such notice must be given ninety (90) days prior to expiration of the original term.
  - HAL-2017-0017 [verified in the contract text]
    "Such notice must be given ninety (90) days prior to expiration of the original term."
```

Options:

| flag | what it shows |
|---|---|
| `--details` | every score behind the decision: passages read, the raw model output, the L2/L3/L4 checks |
| `--layers-off` | the model's raw answer without the abstention checks (to see what they catch) |
| `--base` | the base model without the fine-tuned adapter |
| `"a question"` | ask one question and exit |

Contracts are named by id (`HAL-2011-0007`) or by counterparty ("our agreement with CURO RECEIVABLES FINANCE II, LLC").
The ids and company details are in `data/company_meta.json`.

## Results (held-out test split)

The headline set is 100 questions: 40 have no answer in the archive and 55 do. "Layers" are the abstention checks.

| model | layers | hallucination ↓ | correct ↑ |
|---|---|---|---|
| base Qwen3.5-0.8B, hybrid retrieval | off | 42.5% | 52.7% |
| base Qwen3.5-0.8B, hybrid retrieval | on | 10.0% | 43.6% |
| **+ LoRA fine-tune** | off | **0.0%** | 54.5% |
| **+ LoRA fine-tune** | on | **0.0%** | 45.5% |

Small numbers: 0 of 40 still allows a true rate of up to ~7.5%. On all 127 test questions the fine-tuned
model hallucinated once. Full tables, the other configurations and what got worse:
[docs/HOW_IT_WORKS.md#9-results](docs/HOW_IT_WORKS.md#9-results).

## Repo map

| path | what |
|---|---|
| `docs/HOW_IT_WORKS.md` | the central explanation: pipeline, training, evaluation, design reasons |
| `src/archive_assistant/` | the library, one module per pipeline step |
| `scripts/ask.py` | the demo |
| `scripts/eval_*.py`, `notebooks/` | evaluation and GPU training runs |
| `results/` | every measured number, per phase |
| `PLAN.md` | the working plan and log of decisions |

`uv run pytest -q` runs the model-free test suite (~1 min).

## Data and license notes

The contracts and clause labels are from **CUAD** (The Atticus Project, CC BY 4.0;
Hendrycks et al., 2021, [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)). They are real public SEC filings,
*framed* as the archive of the fictional Halcyon Industries: departments, owners, dates and doc ids are simulated.
Qwen3.5 is Apache 2.0. Nothing here is legal advice.
