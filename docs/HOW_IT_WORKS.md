# How the Contract Archive Assistant works

This is the one document that explains the whole project: what it does, how a question becomes an answer,
how the parts were built and measured, and why the repo is laid out the way it is. It is written for
someone who wants to learn how a small retrieval-augmented (RAG) system with a fine-tuned model works, end to end.

The project is a **learning project**. It uses a deliberately small model (Qwen3.5-0.8B, 0.8 billion
parameters) so that every step can run, or at least be inspected, on an ordinary laptop. The answers are
often imperfect. Showing *where and why* they fail is part of the point. Nothing here is legal advice.

Contents:
1. [The scenario](#1-the-scenario)
2. [The data](#2-the-data)
3. [The life of one question](#3-the-life-of-one-question)
4. [The five abstention layers](#4-the-five-abstention-layers-l0-l4)
5. [Retrieval in detail](#5-retrieval-in-detail)
6. [The model and the prompt](#6-the-model-and-the-prompt)
7. [Fine-tuning with LoRA](#7-fine-tuning-with-lora-phase-5)
8. [How it was evaluated](#8-how-it-was-evaluated)
9. [Results](#9-results)
10. [Repo layout and why it is structured this way](#10-repo-layout-and-why-it-is-structured-this-way)
11. [Rebuilding everything yourself](#11-rebuilding-everything-yourself)
12. [Known limitations](#12-known-limitations)
13. [Glossary](#13-glossary)

---

## 1. The scenario

**Halcyon Industries** is a fictional company with an archive of 509 contracts (distribution deals,
licenses, supply, services, joint ventures, ...). Nobody remembers what is in them. Employees ask an assistant:

| kind of question | example | what the assistant must do |
|---|---|---|
| **Q&A** | "What is the governing law of HAL-2011-0007?" | find the clause, answer, quote it |
| **obligations** | "How much notice is needed to stop HAL-2017-0017 from renewing?" | same, for dates / deadlines / renewals |
| **brief** | "Summarize HAL-2018-0013: parties, purpose, term, key risks." | summary with quotes |
| **filter** | "Which of our supply agreements include uncapped liability?" | list the matching contracts |
| **unanswerable** | "Does HAL-1998-0021 allow termination for convenience?" (it does not) | say **"not found in the archive"** |

**Rule #1: evidence or silence.** Every answer must cite a document, a section and an *exact quote*, and
plain code (not the model) checks that the quote really is in the contract. If there is no verifiable
evidence, the answer is "not found in the archive".

**Top priority: abstain rather than hallucinate.** A confident wrong answer with a convincing citation is
the worst possible failure, because the user will believe it. Saying "not found" is always acceptable.
Every design decision below follows from this.

## 2. The data

- **The contracts come from CUAD** (the Contract Understanding Atticus Dataset, `theatticusproject/cuad`,
  CC BY 4.0, [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)): 510 real commercial contracts filed with
  the US SEC, in which lawyers labelled 41 kinds of clause (governing law, non-compete, cap on liability,
  renewal term, ...). These labels are the **ground truth**: they tell us where the right answer is, so
  answers can be scored without asking anyone's opinion. One exact duplicate is dropped, leaving 509.
- **The "Halcyon" layer is simulated** by `ingest.py` (seeded, so always the same). Each contract gets a
  doc id like `HAL-2019-0142` (year + number), a department (Sales, Procurement, Legal, R&D), an owner, a
  date and a counterparty name. This makes questions like "Procurement contracts signed after 2016" possible.
- **Split by contract, never by chunk**: train 356 / validation 43 / test 110 contracts
  (`data/processed/split.json`, fixed once). *Why:* if chunks of one contract were in both training and
  test data, the model could memorize the contract and the test would measure memory, not skill. Near-duplicate
  contracts (same template, different company) are grouped so they also land in the same split, and the
  fine-tuning data additionally excludes 13 train contracts that are template siblings of val/test ones.
- **Validation (val) vs test**: every choice (thresholds, prompt wording, hyperparameters) is made on
  *val*. The *test* split is only used to report final numbers, once. Otherwise the test numbers would be
  optimistic: you would have tuned the system to that exact set of questions.
- **Eval questions** (`data/eval/`, built by `eval_questions.py`): 127 test and 77 val questions, generated
  from CUAD labels by templates. About 37% are unanswerable, of six kinds: absent clause, near miss (a
  *related* clause exists, but not the one asked), unknown contract, empty filter, off-topic, and outside
  taxonomy. Details: `data/eval/README.md`.

## 3. The life of one question

Take the showcase question *"How much notice is needed to stop HAL-2017-0017 (our joint venture agreement)
from renewing?"*. Here is everything that happens (`assistant.ask`, which calls the modules named below):

```
question
  │
  ▼  router.py (L0) ─ rules, no model: which kind of question? which contracts? give up right away?
  │     "HAL-2017-0017" is a doc id we hold → kind = obligations, search only that contract
  ▼  index.py ─ retrieval inside that contract
  │     BM25 (keywords) + dense embeddings (meaning) → fused with RRF → top 50 reranked by a
  │     cross-encoder → best 8 chunks ("passages")
  ▼  answer.py ─ the model (Qwen3.5-0.8B + LoRA adapter) reads system prompt + 8 passages + question
  │     L1: the prompt demands strict JSON with exact quotes, or {"answer": "not_found"}
  │     L2: while generating, we read P(first answer token = "not_found") = 0.005
  │     output: {"answer": "Such notice must be given ninety (90) days prior to expiration ...",
  │              "citations": [{"doc_id": "HAL-2017-0017", "section": "(none)", "quote": "Such notice ..."}]}
  ▼  evidence.py (L3) ─ code: is the quote really in HAL-2017-0017's text?  yes → keep it, with offsets
  ▼  answer.py (L4) ─ a second, tiny model call: "does this quote state what was asked? yes/no"
  │     P(yes) = 0.9999
  ▼  answer.decide ─ apply the thresholds tuned on val: L2 0.005 < 0.05 ✓, L3 ✓, L4 0.9999 ≥ 0.1 ✓
  ▼
ANSWER + the verified quote (the contract's own text, never the model's wording)
```

On a laptop CPU this takes about 25-45 s: most of it is the model reading ~2,500 tokens of passages and
the cross-encoder scoring 50 chunks. The web page shows exactly this trace next to every answer
(`uv run python -m archive_assistant.web`), and `uv run python scripts/ask.py --details` prints it in the terminal.

## 4. The five abstention layers (L0-L4)

A 0.8B model cannot be trusted to refuse on its own, so the system stacks five independent checks. Each
catches a different way of going wrong, and the cheapest run first:

| layer | where | what it does | catches |
|---|---|---|---|
| **L0 router** | `router.py` | rules on the question text + archive metadata: unknown doc id or company → not found; no contract vocabulary at all → off-topic | questions about contracts we don't have; "Who is the CEO?" |
| **L1 prompt** | `answer.SYSTEM_PROMPT` | instructions: use only the passages, quote exactly, a *related* clause does not count, otherwise answer `not_found` | some of everything (a small model follows instructions loosely) |
| **L2 p_not_found** | `answer.p_not_found` | the probability that the model's first answer token begins "not_found". If it is ≥ `t_nf`, abstain even when the model went on to answer | answers the model was unsure about |
| **L3 quote check** | `evidence.py` | code: each quote must appear in the cited contract: an exact match, or the same text after normalizing whitespace / line breaks / quote marks, or the same word sequence. No fuzzy matching: one changed word ("Licensee" → "Licensor", "ninety" → "seventy") would otherwise pass. No verified quote left → not found | invented or "improved" quotes |
| **L4 p_supports** | `answer.p_supports` | a second model call with a yes/no prompt: "does this quote state what was asked?". Keep a quote only if P(yes) ≥ `t_sup` | real quotes from the wrong clause |

**Why store scores and decide later?** `answer_question` records every score and does not threshold
anything. `decide` applies the thresholds afterwards. So the expensive GPU run happens once, and
thresholds can be tuned offline in seconds (`scripts/eval_answers.py score`), which is also how the
"layers on" vs "layers off" comparison is made from the same run.

**How thresholds are chosen**: a grid search on **val only**, maximizing
`correct-answer rate − 2 × hallucination rate`. The ×2 weight is the top priority written as a number: one
hallucination costs as much as two correct answers. The result is in `configs/answer.yaml`.

## 5. Retrieval in detail

The contracts are cut into **chunks** of about 1,100 characters on average (`chunking.py`, 25,913 chunks). The chunker follows
section headings where it can (86% of chunks carry a section label) and keeps exact character offsets:
`contract_text[start:end] == chunk_text`. Whitespace is never normalized, because the evidence checker and
the UI highlight need exact offsets.

`index.py` then finds the best chunks for a question:

1. **BM25** (keyword scoring) finds exact words: "HAL-..." numbers, "Section 14.2", "indemnif".
2. **Dense embeddings** (`BAAI/bge-small-en-v1.5`) find paraphrases: "stop us selling in Europe" vs
   "territorial restriction". The 25,913 chunk vectors are computed once (~1 h on a CPU, ~1 min on a GPU)
   and committed in `data/processed/embeddings_bge-small.npy`.
3. **RRF (reciprocal rank fusion)** merges the two lists by *rank* (score = Σ 1/(60 + rank)). The raw scores
   are on unrelated scales and cannot be added.
4. **Cross-encoder reranker** (`BAAI/bge-reranker-base`) reads question and chunk *together*, so it is much
   more accurate. It is also slow (one model pass per pair), so it only reorders the top 50 fused chunks.

If the router identified the contract, the search is restricted to it. Otherwise a similar clause from
another contract could outrank the right one. Phase 3 measured this pipeline: the right chunk is in the top 5
for 72% (val) / 62% (test) of answerable questions, and in the top 20 for 94% / 88%. That is why the model
reads 8 passages, not 3. One lesson from that phase: the reranker's score is *not* a good "is the answer
here at all?" signal (AUROC 0.6), which is why abstention is handled by L2-L4 instead.

## 6. The model and the prompt

- **Qwen3.5-0.8B** (Apache 2.0). Its layers mix normal attention (`q/k/v/o_proj`) with linear attention
  (`in_proj_*`, `out_proj`). We load the text-only part with `AutoModelForCausalLM`, through one shared
  function, `modeling.load_causal_lm`, used for both training and inference (section 7 explains why that matters).
- **Precision**: fp32 on CPU (bf16 is ~18× slower there), fp16 on a T4 GPU (the T4 has no fast bf16).
- **Output format**: strict JSON `{"answer": ..., "citations": [{"doc_id", "section", "quote"}]}`. Generation
  starts from a forced prefix `{"answer": "`. The parser has a lenient fallback for slightly broken JSON,
  but the L3 check still applies to anything it recovers.
- **"Thinking" is off** (`enable_thinking=False` in the chat template). Reasoning text would cost time and
  break the JSON.

## 7. Fine-tuning with LoRA (Phase 5)

**What LoRA is**: instead of changing all 0.8B weights, LoRA freezes them and learns small low-rank
"correction" matrices (rank r=16) next to each linear layer. Only 10.2M parameters are trained (1.3%). The
result is a 41 MB **adapter** (`results/phase5/0.8b/adapter/`) that is merged into the base model at load time.

**The training data** (`build_sft.py` → `data/sft/*.jsonl.gz`, from train contracts only): 3,483 examples
of two tasks, both in *exactly* the prompt format used at inference (the same `build_*_messages`
functions build both, so training and inference cannot drift apart):
- *answer* (1,879): passages + question → JSON answer with quote, or the not_found JSON. About half are
  refusals (absent clause 300, near miss 300, retrieval miss 349, off-topic 100) against 830 answerable,
  because refusing is the behaviour we most want to teach.
- *verify* (2,000): the L4 yes/no task (gold quote → yes, near-miss or random quote → no).
- Questions come from templates that are deliberately different from the eval templates, and two
  near-miss pairs (Most Favored Nation, Liquidated Damages) are held out entirely. This way the eval can see
  whether the refusal behaviour generalizes to confusions the model never saw.

**The training run** (`train_lora.py`, `configs/lora_0.8b_colab.yaml`): 2 epochs = 436 steps, learning
rate 2e-4 with cosine decay, effective batch 16 (2 × 8 gradient accumulation), sequences up to 4,096 tokens,
the loss only on the assistant's reply. It ran on a free Kaggle T4 GPU in 4.1 h of training (`notebooks/kaggle_phase5_train.ipynb`).
Dev loss fell from 0.085 to 0.044. Details: `results/phase5/0.8b/training_summary.json`.

**Bugs worth learning from** (all caught by guards in the notebook before the long run):
- The model checkpoint declares a text+vision architecture. TRL built it with weight names like
  `model.language_model.layers...`, while inference used `model.layers...`. PEFT only *warned* about the
  missing keys, so the "fine-tuned" model would silently have been the base model. The fix is one shared
  loader, plus `attach_adapter` raising an error when the adapter's keys do not match.
- Without gradient checkpointing, the longest examples ran out of the T4's 15 GB of memory.
- fp16 training skips steps when gradients overflow (dynamic loss scaling). That is normal, so the guard
  checks that *most* recent steps were applied, not all of them.

## 8. How it was evaluated

Four configurations on the same questions:

| config | retrieval | model |
|---|---|---|
| A | none: the first ~6k tokens of the named contract | base Qwen |
| B | BM25 only | base Qwen |
| C | hybrid + rerank (section 5) | base Qwen |
| D | hybrid + rerank | Qwen + LoRA adapter |

Each is scored with the abstention layers **off** (the model's raw answer, router still on) and **on**.

Metrics, error rates first because of the top priority (`answer_metrics.py`):
- **Hallucination rate**: share of *unanswerable* questions that got an answer.
- **Unsupported rate**: share of *answerable* questions answered without a verified quote inside the gold
  clause (a wrong-clause answer; also a kind of hallucination).
- **Correct-answer rate**: answered, with ≥ 1 verified quote of which ≥ 50% lies inside a CUAD gold span.
  It does not check that the answer *text* agrees with the quote; token-F1 partly covers that.
- **Answer rate**: how often it answered answerable questions at all. Always saying "not found" scores a
  perfect 0% hallucination and 0% correct, which is why that baseline is printed in every table.

The headline table uses the **common subset**: the questions every config could run (config A needs a named
contract). That keeps the comparison like for like.

## 9. Results

Test split, common subset (100 questions: 40 unanswerable, 55 answerable). Thresholds were tuned on val.
Full tables: `results/phase4_answers.md`. C vs D write-up: `results/phase5/comparison_C_vs_D.md`.

| config | layers | hallucination | unsupported | correct | answer rate |
|---|---|---|---|---|---|
| A whole doc | off / on | 25.0% / 2.5% | 47.3% / 10.9% | 29.1% / 23.6% | 76.4% / 34.5% |
| B BM25 | off / on | 35.0% / 2.5% | 41.8% / 3.6% | 40.0% / 16.4% | 81.8% / 20.0% |
| C hybrid+rerank | off / on | 42.5% / 10.0% | 36.4% / 10.9% | 52.7% / 43.6% | 89.1% / 54.5% |
| **D + LoRA** | off / on | **0.0% / 0.0%** | 5.5% / 0.0% | 54.5% / 45.5% | 60.0% / 45.5% |

What these numbers say:
- **Better retrieval means more correct answers, and also more confident wrong ones** (A → C, layers off).
  The base model answers almost everything it is given.
- **The layers cut hallucination a lot** for the base model (C: 42.5% → 10%), at the cost of some correct answers.
- **Fine-tuning taught the model itself to abstain**: D with layers *off* already hallucinates on 0 of 40,
  with as many correct answers as C. 0/40 is not "never": with 40 questions, the true rate could still be up to ~7.5%.
- On the full test set (127 questions), D hallucinated once (2.4%): a general legal question about
  commercial leases in California, answered with a verified but unrelated quote. The router does not
  recognise general-legal questions as off-topic.
- **What got worse with fine-tuning**: brief summaries (the training data had no summary task, so D almost
  always says not found) and the yes/no filter vote.
- **Filter questions are effectively switched off.** For both C and D, val tuning found no filter threshold
  that beat answering "no contracts match" (`t_filter = 1.01`). The demo says so instead of running them.

## 10. Repo layout and why it is structured this way

```
contract-archive-assistant/
├── README.md                 quickstart: clone → setup → ask
├── docs/HOW_IT_WORKS.md      this file
├── PLAN.md                   the working plan + log of every phase (decisions, dates, results)
├── CLAUDE.md                 conventions for the AI agents that helped build it
├── pyproject.toml, uv.lock   exact dependency versions (uv), CPU-only PyTorch
├── configs/                  YAML: LoRA training settings, retrieval settings, tuned thresholds
├── data/
│   ├── raw/                  CUAD download (gitignored, fetched by ingest)
│   ├── processed/            split.json (committed), embeddings (committed), contracts/chunks (rebuilt)
│   ├── company_meta.json     simulated Halcyon metadata
│   ├── eval/                 the val and test questions + README
│   └── sft/                  fine-tuning data (gzipped, committed)
├── src/archive_assistant/    the library: one module per pipeline step
│   ├── ingest.py             CUAD → contracts, spans, metadata, split, chunks      (Phase 1)
│   ├── chunking.py           section-aware chunker with exact offsets              (Phase 1)
│   ├── eval_questions.py     val/test questions from CUAD labels                   (Phase 2)
│   ├── index.py              BM25 + embeddings + RRF + reranker                    (Phase 3)
│   ├── router.py             L0: rule-based question router                        (Phase 3)
│   ├── evidence.py           L3: quote verification                                (Phase 4)
│   ├── answer.py             prompt (L1), model, L2, L4, decide()                  (Phase 4)
│   ├── answer_metrics.py     scoring and threshold grid search                     (Phase 4)
│   ├── modeling.py           one loader for model + adapter                        (Phase 5)
│   ├── build_sft.py          fine-tuning data                                      (Phase 5)
│   ├── train_lora.py         LoRA training                                         (Phase 5)
│   ├── assistant.py          the whole pipeline behind one ask() call              (demo)
│   └── web.py                the web page's API (FastAPI) and its job queue        (demo)
├── web/                      the web page: index.html, style.css, app.js (no build step)
├── scripts/                  runnable entry points: ask.py (terminal demo), eval_answers.py, eval_retrieval.py, ...
├── notebooks/                GPU runs (Colab / Kaggle): phase 4 eval, phase 5 training
├── tests/                    pytest, model-free by default
└── results/                  every measured number, as JSON/Markdown, per phase
```

**Why it looks like this:**
- **The pipeline is a chain of small modules, one per step.** Each module's docstring says where it sits in
  the chain, so you can read the code in pipeline order: ingest → chunking → index → router → answer → evidence.
  Plain functions and dataclasses, no framework (no LangChain). This is a learning project: every step should
  be visible.
- **`src/` (library) vs `scripts/` (entry points)**: the library holds the logic and is unit-tested. Scripts
  are thin command-line wrappers that call it. Notebooks only clone the repo and call the same code on a GPU,
  so nothing is implemented twice.
- **Data is rebuilt, not stored**, where that is cheap and deterministic (contracts and chunks: ~20 s from
  the pinned CUAD revision, byte-identical every time). What is expensive or hand-fixed is committed: the
  split, the eval questions, the fine-tuning data, the embeddings (1 h of CPU), and the adapter (4 h of GPU).
- **Results are files.** Every phase writes its numbers to `results/` with seeds, versions and data
  hashes, and the raw model outputs are kept (`results/phase4/raw_*.jsonl`). Any table can be re-scored
  without re-running a model.
- **Model runs live on a free GPU, everything else on the laptop.** The laptop has no usable GPU, so the
  evaluation and training ran on Google Colab / Kaggle T4s through the notebooks. The code is device-agnostic,
  so the same `answer.py` serves the CPU demo.
- **Tests are model-free by default** (`uv run pytest`, ~1 min): chunker offsets, evidence checker,
  router rules, metrics, the SFT builder, the eval-question file hash. Tests that need the model are opt-in
  (`-m model`).

**The web page** (`web/` + `web.py`) is kept deliberately simple:
- **No build step.** Plain HTML, CSS and JavaScript, no React or npm. A fresh clone needs nothing beyond `uv sync`, and
  the code reads top to bottom. All text from the server is inserted with `textContent`, never as HTML, so contract
  text or model output can never inject markup into the page.
- **Questions are jobs.** An answer takes 20-60 s on a CPU, too long for one silent HTTP request. `POST /api/ask` returns
  a job id. One worker thread answers jobs in order (there is one model and one CPU), and the page polls
  `GET /api/jobs/{id}`, which reports the step in progress (retrieve, generate, verify, supports). `answer_question`
  has an optional `progress` callback for exactly this; the evaluation does not use it.
- **The model loads in the background**, so the archive can be browsed straight away. Answers are cached per
  question for the session: decoding is greedy, so the same question always gets the same answer.
- **Both decisions from one run.** `ask()` returns the decision with the checks on *and* off from the same stored
  record (that is the point of scoring offline, section 4). That is how the page can show
  "without the checks, the model would have answered ...".
- **The archive view** shows CUAD's labelled clauses and turns them into questions: clauses the contract has
  (it should answer) and askable clauses it lacks (it should refuse). They use the same question templates as the
  eval set (`eval_questions.py`), so they are exactly the kind of question the system was measured on.

## 11. Rebuilding everything yourself

| step | command | time / where |
|---|---|---|
| install | `uv sync` | minutes |
| data (Phase 1) | `uv run python -m archive_assistant.ingest` | ~30 s, downloads CUAD (~40 MB) |
| eval questions (Phase 2) | `uv run python -m archive_assistant.eval_questions` | seconds (committed already) |
| retrieval eval (Phase 3) | `uv run python scripts/eval_retrieval.py --split val` (then `--split test`) | embeddings: ~1 h CPU if not cached |
| answer eval (Phase 4) | `notebooks/colab_phase4_eval.ipynb` (`scripts/eval_answers.py generate`) | ~1-2 h on a T4 |
| scoring | `uv run python scripts/eval_answers.py score` | seconds, CPU |
| SFT data (Phase 5) | `uv run python -m archive_assistant.build_sft` | minutes, CPU (committed already) |
| training (Phase 5) | `notebooks/kaggle_phase5_train.ipynb` | ~5 h on a free Kaggle T4 |
| web demo | `uv run python -m archive_assistant.web` → http://127.0.0.1:8000 | ~30 s per question, CPU |
| terminal demo | `uv run python scripts/ask.py` | ~30 s per question, CPU |
| tests | `uv run pytest -q` | ~1 min |

Everything is seeded (seed 42), so the same inputs give the same files.

## 12. Known limitations

- **The model is small.** Answers are short and literal, and "summarize" questions almost always come back
  "not found" with the adapter.
- **The router is plain rules.** General legal questions ("standard notice period for a lease in California")
  are treated as contract questions and searched across the whole archive. A related-looking clause can
  then come back as an answer. In the demo (whole archive) L2 happens to catch this one, barely; in the
  test-split eval it got through.
- **Filter questions are off** (section 9).
- **The eval is small and templated**: 40 unanswerable test questions on the headline subset, so one error
  moves a rate by 2.5 points. "Absent clause" labels come from CUAD annotations plus a keyword guard, not
  hand checks.
- **"Correct" means the right clause was quoted.** It does not check that the one-sentence answer is right.
- **Synthetic company layer**: the departments, owners and dates are invented. The contract texts and their
  clause labels are real.
- Not built (see PLAN.md, now optional): the clause table and deadlines view (Phase 6), the 2B QLoRA model (config E).

## 13. Glossary

- **RAG**: retrieval-augmented generation. Find relevant text first, then let the model answer from it.
- **Chunk / passage**: a ~1,100-character piece of a contract; the model reads 8 of them.
- **BM25**: classic keyword relevance score (term frequency, adjusted for document length and word rarity).
- **Embedding**: a vector representing a text's meaning; similar meanings have nearby vectors.
- **Cross-encoder / reranker**: a model that scores a (question, chunk) pair jointly.
- **RRF**: reciprocal rank fusion, which merges ranked lists using ranks only.
- **LoRA / adapter**: small trainable low-rank matrices added to a frozen model; the saved file is the adapter.
- **SFT**: supervised fine-tuning, training on (prompt → desired reply) examples.
- **fp16 / fp32**: 16- or 32-bit floating point numbers. fp16 is faster on GPUs but can overflow.
- **Abstain**: answer "not found in the archive" instead of answering.
- **Hallucination**: an answer to a question whose answer is not in the archive, or a claim the source does not support.
- **val / test split**: tuning happens on val; test is used once, for the final numbers.
