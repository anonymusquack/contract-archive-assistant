"""The assistant end to end: one question in, one checked answer (or "not found") out.

Where it sits: this is the TOP of the pipeline, the piece a user (or the demo script
`scripts/ask.py`, or a future API) talks to. It wires together everything the earlier phases built:

    question -> router.route (L0) -> answer.answer_question (retrieval, model, L2-L4 scores)
             -> answer.decide (thresholds from configs/answer.yaml) -> final answer + verified quotes

Unlike the eval (which searches one split's contracts), the assistant searches the WHOLE archive
(all 509 contracts): that is what a real user of Halcyon's archive would have.

Model choice: by default the base Qwen3.5-0.8B plus the Phase 5 LoRA adapter (config D). With
`use_adapter=False` it is the plain base model (config C). Each config has its own thresholds,
tuned on the validation split only (scripts/eval_answers.py score).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from archive_assistant import answer as ans
from archive_assistant import index as ix
from archive_assistant.router import route

ADAPTER_PATH = Path("results/phase5/0.8b/adapter")  # trained on Kaggle (Phase 5), committed to git
THRESHOLDS_PATH = Path("configs/answer.yaml")  # val-tuned thresholds per config (A-D)
META_PATH = Path("data/company_meta.json")
CONTRACTS_PATH = Path("data/processed/contracts.jsonl")
FILTER_NOTE = (
    "Archive-wide 'which contracts ...' questions are switched off in this demo: validation tuning "
    "found no safe threshold for the 0.8B model's yes/no filter vote (t_filter = 1.01, see "
    "docs/HOW_IT_WORKS.md), and on a CPU it would need hundreds of model calls per question.")


# Showcase questions, all from the TEST split (never used for training or tuning). What the
# fine-tuned model (config D, layers on) did on each in the Phase 5 eval is in the note.
# Contract ids are HAL-YEAR-NUMBER; counterparty names come from the real CUAD contracts.
PRESETS: list[tuple[str, str, str]] = [  # (question, "answer" | "refuse", what to expect, in plain words)
    ("How much notice is needed to stop HAL-2017-0017 (our joint venture agreement) from renewing?", "answer",
     "Answered correctly in the test run: 90 days, with the quote."),
    ("What is the governing law of HAL-2011-0007 (our distribution agreement)?", "answer",
     "Answered correctly in the test run: New York."),
    ("What insurance must a party maintain under HAL-1998-0001 (our marketing agreement)?", "answer",
     "Answered correctly in the test run."),
    ("Is there a minimum purchase or volume commitment in HAL-2018-0008 (our supply agreement)?", "answer",
     "Answered correctly in the test run."),
    ("Does HAL-1998-0021 (our services agreement) allow termination for convenience?", "refuse",
     "The contract has no such clause, so it should say not found."),
    ("Does HAL-2017-0013 (our supply agreement) give any party most-favored-nation pricing?", "refuse",
     "A related clause exists, but not this one. It should still say not found."),
    ("Does our agreement with Sandoval Wire & Cable Co. assign ownership of IP to a party?", "refuse",
     "There is no contract with this company. The router stops it before the model runs."),
    ("Who is the CEO of Halcyon?", "refuse",
     "Not about contracts. The router stops it before the model runs."),
    ("What is the standard notice period for terminating a commercial lease in California?", "refuse",
     ("A general legal question. In the test run the model answered it from an unrelated contract; "
     "here the doubt check (L2) catches it, barely.")),
]


@dataclass
class Assistant:
    """Everything loaded once: the model, the archive index, contract texts, metadata, thresholds."""

    lm: ans.LM
    archive: ix.Archive
    contracts: dict[str, str]
    meta: dict[str, dict[str, Any]]
    config: str  # "D" (with the adapter) or "C" (base model)
    thresholds: dict[str, float]


def load_assistant(use_adapter: bool = True) -> Assistant:
    """Load data, index and model. First run downloads the models from Hugging Face (~3 GB)."""
    config = "D" if use_adapter else "C"
    if use_adapter and not (ADAPTER_PATH / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"no adapter at {ADAPTER_PATH}; run with --base or train one (Phase 5)")
    print("loading archive (chunks + embeddings) ...", flush=True)
    chunks = ix.load_chunks()
    emb = ix.load_or_build_embeddings(chunks)  # committed cache; rebuilt (~1 h CPU) only if chunks differ
    meta = json.loads(META_PATH.read_text())["docs"]
    archive = ix.Archive.build(chunks, emb, set(meta))  # the WHOLE archive, not one eval split
    contracts = {}
    with CONTRACTS_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            contracts[r["doc_id"]] = r["text"]
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text())["thresholds"][config]
    print(f"loading model {ans.MODEL_NAME} ({'with' if use_adapter else 'without'} LoRA adapter) ...",
          flush=True)
    lm = ans.load_model(adapter_path=str(ADAPTER_PATH) if use_adapter else None)
    ans.sanity_check(lm.model, lm.tok)
    ix.search(archive, "warm up", None, k=5)  # load the embedder + reranker now, not on question 1
    return Assistant(lm, archive, contracts, meta, config, thresholds)


def ask(a: Assistant, question: str, layers_on: bool = True,
        progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Answer one question. Returns the decision plus the raw record (every score), for display.

    Keys: answer, citations (verified quotes with doc/section/offsets), abstained_by (None = answered,
    else the layer that said "not found": L0 router, L2 p_not_found, model, parse, L3 quote check,
    L4 support check), route (kind + reason), record (everything answer_question measured).
    """
    r = route(question, a.meta)
    route_info = {"kind": r.kind, "reason": r.reason, "doc_ids": sorted(r.doc_ids or [])}
    if r.kind == "filter":
        return {"answer": FILTER_NOTE, "citations": [], "abstained_by": "filter-off",
                "route": route_info, "record": {}}
    # config "C" picks the retrieval recipe (hybrid + rerank); the adapter, if loaded, is inside a.lm
    record = ans.answer_question(question, r, a.archive, a.contracts, a.lm, "C", a.meta, progress)
    decision = ans.decide(record, a.thresholds, layers_on)
    # The same record decided the other way: what the raw model said / what the layers would do.
    other = ans.decide(record, a.thresholds, not layers_on)
    return {**decision, "route": route_info, "record": record,
            "layers_off" if layers_on else "layers_on": other}
