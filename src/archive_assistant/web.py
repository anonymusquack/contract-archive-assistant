"""The web UI's backend: a small FastAPI app that serves `web/` and a JSON API over the assistant.

Run: `uv run python -m archive_assistant.web` and open http://127.0.0.1:8000.

Where it sits: on top of `assistant.py` (the whole question pipeline behind one `ask()` call).
The page itself is plain HTML/CSS/JavaScript in `web/` with no build step, so a fresh clone needs
nothing beyond `uv sync`.

Two design choices worth knowing:
- The model loads in a background thread at startup (~30 s). The archive browser works at once;
  only asking waits for the model.
- Answering takes 20-60 s on a CPU, too long for one HTTP request with no feedback. So a question
  becomes a JOB: POST /api/ask returns a job id, a single worker thread answers jobs one at a time
  (one model, one CPU), and the page polls GET /api/jobs/{id}, which reports the pipeline step
  in progress (retrieve / generate / verify / supports) until the result is there.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from archive_assistant import assistant as asst
from archive_assistant.eval_questions import ASKABLE, EXTRA_ASKABLE, OBLIGATIONS, TYPE_PHRASE

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
SPANS_PATH = Path("data/processed/spans.jsonl")
RESULTS_PATH = Path("results/phase4_answers_test.json")  # the A-D scores on the test split
MAX_QUESTION_CHARS = 500  # a question, not a document
MAX_JOBS_KEPT = 200  # finished jobs are kept for the page to fetch, oldest dropped first
# CUAD categories that are facts about the document, not clauses a user would ask about.
NOT_A_CLAUSE = {"Parties", "Document Name", "Agreement Date", "Effective Date"}


# ---------------------------------------------------------------- the archive (no model needed)

def load_archive_data() -> tuple[dict[str, dict], dict[str, str], dict[str, list[dict]]]:
    """Metadata, contract texts and CUAD clause spans for all 509 contracts."""
    meta = json.loads(asst.META_PATH.read_text())["docs"]
    texts: dict[str, str] = {}
    with asst.CONTRACTS_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            texts[r["doc_id"]] = r["text"]
    spans: dict[str, list[dict]] = defaultdict(list)
    with SPANS_PATH.open() as f:
        for line in f:
            s = json.loads(line)
            spans[s["doc_id"]].append({"category": s["category"], "start": s["start"], "end": s["end"]})
    return meta, texts, spans


def contract_title(doc_id: str, texts: dict[str, str], spans: dict[str, list[dict]]) -> str:
    """The contract's own name (CUAD 'Document Name' label), else its first line."""
    for s in spans.get(doc_id, []):
        if s["category"] == "Document Name":
            return " ".join(texts[doc_id][s["start"]:s["end"]].split())[:120]
    return texts[doc_id].strip().split("\n", 1)[0][:120]


def question_templates() -> dict[str, str]:
    """One question per CUAD category we have wording for, with a {ref} slot for the contract."""
    out = {cat: v["qa"][-1] for cat, v in ASKABLE.items()}
    out.update({cat: qs[0] for cat, qs in EXTRA_ASKABLE.items()})
    out.update({cat: qs[0] for cat, qs in OBLIGATIONS.items()})
    return out


def suggestions(doc_id: str, m: dict, present: set[str]) -> dict[str, list[dict]]:
    """Questions to try on one contract: clauses it HAS (answerable) and clauses it LACKS.

    The second group is the interesting test: CUAD's lawyers found no such clause in this contract,
    so the right answer is "not found in the archive". (CUAD labels can miss things; see the docs.)
    """
    ref = f"{doc_id} (our {TYPE_PHRASE.get(m['contract_type'], 'agreement')})"
    tmpl = question_templates()
    has = [{"category": c, "question": q.format(ref=ref)} for c, q in tmpl.items() if c in present]
    lacks = [{"category": c, "question": q.format(ref=ref)} for c, q in tmpl.items() if c not in present]
    return {"has": has, "lacks": lacks}


# ---------------------------------------------------------------- the model and the job queue

class State:
    """Process-wide state: the loaded assistant (or why not), and the jobs."""

    def __init__(self) -> None:
        self.assistant: asst.Assistant | None = None
        self.model_state = "loading"  # loading | ready | error
        self.model_error = ""
        self.jobs: dict[str, dict[str, Any]] = {}
        self.todo: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.answers: dict[str, dict[str, Any]] = {}  # question -> result: asking again is instant


STATE = State()


def load_model_in_background(use_adapter: bool) -> None:
    try:
        STATE.assistant = asst.load_assistant(use_adapter=use_adapter)
        STATE.model_state = "ready"
    except Exception as e:  # noqa: BLE001 - any failure is shown in the page instead of a dead spinner
        STATE.model_state, STATE.model_error = "error", f"{type(e).__name__}: {e}"


def worker() -> None:
    """Answer queued questions one at a time (there is one model and one CPU)."""
    while True:
        job_id = STATE.todo.get()
        job = STATE.jobs[job_id]
        while STATE.model_state == "loading":
            time.sleep(0.5)
        if STATE.assistant is None:
            job.update(status="error", error=f"the model did not load: {STATE.model_error}")
            continue
        job.update(status="running", step="route", started=time.time())
        try:
            out = asst.ask(STATE.assistant, job["question"], layers_on=True,
                           progress=lambda step, job=job: job.update(step=step))
            result = public_result(out)
            STATE.answers[job["question"]] = result  # same question, same model: same answer (greedy decoding)
            job.update(status="done", result=result, seconds=time.time() - job["started"])
        except Exception as e:  # noqa: BLE001 - a background thread must report every failure to the page
            job.update(status="error", error=f"{type(e).__name__}: {e}")


def public_result(out: dict[str, Any]) -> dict[str, Any]:
    """What the page needs from ask(): the decision, the raw answer, and every layer's score."""
    rec = out["record"]
    a = STATE.assistant
    assert a is not None
    return {
        "answer": out["answer"], "abstained_by": out["abstained_by"], "route": out["route"],
        "citations": out["citations"], "layers_off": out.get("layers_off"),
        "thresholds": a.thresholds, "config": a.config,
        "passages": rec.get("passages", []), "raw_text": rec.get("raw_text"),
        "p_not_found": rec.get("p_not_found"), "model_citations": rec.get("citations", []),
        "parse_error": rec.get("parse_error"), "seconds": rec.get("seconds", {}),
    }


# ---------------------------------------------------------------- the app

class AskBody(BaseModel):
    question: str


def create_app(use_adapter: bool = True, load_model: bool = True) -> FastAPI:
    app = FastAPI(title="Contract Archive Assistant")

    @app.middleware("http")
    async def no_stale_pages(request: Any, call_next: Any) -> Any:
        # The page is a few small files: always revalidate, so a `git pull` shows up on reload.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response
    meta, texts, spans = load_archive_data()
    listing = []
    for doc_id, m in sorted(meta.items()):
        cats = sorted({s["category"] for s in spans.get(doc_id, [])} - NOT_A_CLAUSE)
        listing.append({"doc_id": doc_id, "title": contract_title(doc_id, texts, spans),
                        "counterparty": m["counterparty"], "contract_type": m["contract_type"],
                        "department": m["department"], "date": m["date"], "owner": m["owner"],
                        "n_chars": len(texts[doc_id]), "clauses": cats})

    if load_model:
        threading.Thread(target=load_model_in_background, args=(use_adapter,), daemon=True).start()
        threading.Thread(target=worker, daemon=True).start()

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        queued = sum(j["status"] in ("queued", "running") for j in STATE.jobs.values())
        return {"model": STATE.model_state, "error": STATE.model_error, "busy": queued,
                "config": "D" if use_adapter else "C"}

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None
        table = []
        if results:
            for cfg, cell in results["common_subset"]["configs"].items():
                for layers in ("layers_off", "layers_on"):
                    c = cell[layers]
                    table.append({"config": cfg, "layers": layers,
                                  **{k: c[k] for k in ("hallucination_rate", "unsupported_answer_rate",
                                                       "correct_answer_rate", "answer_rate_answerable")}})
        return {"n_contracts": len(meta), "presets": [{"question": q, "expect": e, "note": n} for q, e, n in asst.PRESETS],
                "results": table,
                "results_n": results["common_subset"]["n_questions"] if results else None,
                "departments": sorted({m["department"] for m in meta.values()}),
                "contract_types": sorted({m["contract_type"] for m in meta.values()}),
                "clauses": sorted({c for row in listing for c in row["clauses"]})}

    @app.get("/api/contracts")
    def contracts() -> list[dict[str, Any]]:
        return listing

    @app.get("/api/contracts/{doc_id}")
    def contract(doc_id: str) -> dict[str, Any]:
        if doc_id not in meta:
            raise HTTPException(404, f"no contract {doc_id} in the archive")
        row = next(r for r in listing if r["doc_id"] == doc_id)
        labelled = [s for s in spans.get(doc_id, []) if s["category"] not in NOT_A_CLAUSE]
        return {**row, "text": texts[doc_id], "spans": labelled, "parties": meta[doc_id]["parties"],
                "suggestions": suggestions(doc_id, meta[doc_id], set(row["clauses"]))}

    @app.post("/api/ask")
    def ask(body: AskBody) -> dict[str, Any]:
        q = body.question.strip()
        if not q:
            raise HTTPException(400, "type a question first")
        if len(q) > MAX_QUESTION_CHARS:
            raise HTTPException(400, f"questions are limited to {MAX_QUESTION_CHARS} characters")
        with STATE.lock:
            if len(STATE.jobs) >= MAX_JOBS_KEPT:  # forget the oldest finished jobs
                for old in [k for k, j in STATE.jobs.items() if j["status"] in ("done", "error")][:50]:
                    del STATE.jobs[old]
            job_id = uuid.uuid4().hex[:12]
            STATE.jobs[job_id] = {"id": job_id, "question": q, "status": "queued", "step": None,
                                  "created": time.time()}
            if q in STATE.answers:  # asked before in this session: no need to run the model again
                STATE.jobs[job_id].update(status="done", result=STATE.answers[q], seconds=0.0, cached=True)
                return {"job_id": job_id}
        STATE.todo.put(job_id)
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        j = STATE.jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job (the server may have restarted)")
        ahead = sum(1 for k in list(STATE.jobs) if STATE.jobs[k]["status"] == "queued"
                    and STATE.jobs[k]["created"] < j["created"])
        elapsed = time.time() - j.get("started", j["created"])
        return {**j, "ahead": ahead, "elapsed": elapsed, "model": STATE.model_state}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Serve the web UI on http://HOST:PORT")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--base", action="store_true", help="base model without the LoRA adapter (config C)")
    args = ap.parse_args()
    print(f"open http://{args.host}:{args.port}  (the model loads in the background, ~30 s)", flush=True)
    uvicorn.run(create_app(use_adapter=not args.base), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
