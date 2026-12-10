# Contract Archive Assistant

Ask questions about an archive of 509 real commercial contracts and get answers that quote the contract
word for word. When the archive does not contain the answer, the assistant says **"not found in the archive"**
instead of guessing.

The project combines a small language model (Qwen3.5-0.8B), retrieval (BM25 + embeddings + reranker), a LoRA
fine-tune, and a stack of abstention checks. It is a **learning project**: the model is deliberately small,
so everything runs on a laptop CPU and every step can be inspected. The answers are often imperfect, and the
docs show where and why.

**How it all works, and why the repo is laid out this way: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).**

![The assistant answering a question with a verified quote, and showing every check it ran](docs/img/answer.png)

## Try it

You need [uv](https://docs.astral.sh/uv/) and about 8 GB of free RAM. No GPU is needed.

```bash
git clone https://github.com/anonymusquack/contract-archive-assistant.git
cd contract-archive-assistant
uv sync                                         # Python 3.12 + CPU PyTorch, a few minutes
uv run python -m archive_assistant.ingest       # downloads CUAD (~40 MB) and builds the archive, ~30 s
uv run python -m archive_assistant.web          # then open http://127.0.0.1:8000
```

The first start downloads Qwen3.5-0.8B, an embedding model and a reranker from Hugging Face (~3 GB in total).
The page opens at once and the model loads in the background (~30 s). Each question then takes about 20-60 s on a CPU.

In the page you can:
- **Ask**: type a question or pick one of the showcase questions, some it should answer and some it should refuse.
  Next to the answer you see every check the question went through, with the scores and limits.
- **Browse the archive**: all 509 contracts, filterable by department, type and clause. Each contract shows its full
  text with the clauses lawyers labelled, plus ready-made questions: ones it should answer (the clause is there) and
  ones it should refuse (it is not).
- **Read the evidence**: every quote opens the contract with the quoted text highlighted.
- **How it works**: the pipeline in four steps and the results on held-out test questions.

| When the answer is not in the archive | Browsing the archive |
|---|---|
| ![A "not found in the archive" stamp: the doubt check stopped the answer](docs/img/not-found.png) | ![The archive: contract list, labelled clauses and questions to try](docs/img/archive.png) |

**Prefer the terminal?** `uv run python scripts/ask.py` asks the same questions from the command line
(`--details` shows every score, `--layers-off` the raw model answer, `--base` the model without the fine-tune).
Both the page and the terminal demo accept `--base`.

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
| `web/`, `src/archive_assistant/web.py` | the web page (plain HTML/CSS/JS, no build step) and its small API |
| `scripts/ask.py` | the terminal demo |
| `scripts/eval_*.py`, `notebooks/` | evaluation and GPU training runs |
| `results/` | every measured number, per phase |
| `PLAN.md` | the working plan and log of decisions |

`uv run pytest -q` runs the model-free test suite (~1 min).

## Data and license notes

The contracts and clause labels are from **CUAD** (The Atticus Project, CC BY 4.0;
Hendrycks et al., 2021, [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)). They are real public SEC filings,
*framed* as the archive of the fictional Halcyon Industries: departments, owners, dates and doc ids are simulated.
Qwen3.5 is Apache 2.0. Nothing here is legal advice.
