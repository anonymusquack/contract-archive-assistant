"""Phase 3 retrieval eval: router accuracy, BM25 / dense / hybrid / hybrid+rerank, abstention signal.

    uv run python scripts/eval_retrieval.py --split val    # tunes RRF_K on val, writes configs/retrieval.yaml
    uv run python scripts/eval_retrieval.py --split test   # runs ONCE with the val-chosen config

The archive searched = the contracts of that split. Doc-scoped questions search only the
contract the ROUTER chose (so router errors count against retrieval). Filter questions apply the
routed metadata filter and search archive-wide, scored at doc level.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from archive_assistant import index as ix
from archive_assistant.retrieval_metrics import (
    auroc,
    hit_at_k,
    reciprocal_rank,
    span_recall_at_k,
    threshold_for_recall,
)
from archive_assistant.router import Route, matches_filters, route

CONFIG_PATH = Path("configs/retrieval.yaml")
RESULTS = Path("results")
RRF_K_GRID = (10, 30, 60)  # small grid, picked on val hit@5 of hybrid+rerank only
METHODS = ("bm25", "dense", "hybrid", "hybrid+rerank")
KS = (1, 5, 20)
DEPTH = 100  # ranked list length kept per method (MRR looks this deep; rerank list is <= 50)
KEEP_LEVELS = (0.90, 0.95)  # share of answerable questions the abstention threshold must let through
DOC_UNANSWERABLE = ("absent_clause", "near_miss", "outside_taxonomy")  # answerable by routing, not by evidence
ANSWER_TYPES = ("qa", "obligations", "brief")


def floor4(x: float) -> float:
    """Floor to 4 decimals. Rounding could push the threshold ABOVE the score that was meant to
    pass, silently dropping the answerable-recall below its target; flooring never does."""
    return math.floor(x * 10_000) / 10_000


def run_metadata(chunks_path: Path, split_path: Path) -> dict[str, Any]:
    """What produced these numbers: library versions and the exact input files (sha256)."""
    libs = ("torch", "sentence-transformers", "transformers", "rank-bm25", "numpy")
    return {"python": sys.version.split()[0],
            "libraries": {n: importlib.metadata.version(n) for n in libs},
            "chunks_sha256": ix.file_sha256(chunks_path), "split_sha256": ix.file_sha256(split_path)}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def ranked_lists(res: ix.SearchResult) -> dict[str, list[ix.Hit]]:
    return {"bm25": res.bm25, "dense": res.dense, "hybrid": res.hybrid, "hybrid+rerank": res.reranked}


# ------------------------------------------------------------------ router evaluation

def expected_kind(q: dict) -> str:
    """Gold label for the router, derived from the question record (used only for scoring)."""
    if q["type"] != "unanswerable":
        return q["type"]
    kind = q["unanswerable_kind"]
    if kind == "empty_filter":
        return "filter"
    if kind in ("unknown_contract", "off_topic"):
        return kind
    return "qa/obligations"  # doc-scoped unanswerable: the gold does not say which of the two


def eval_router(questions: list[dict], meta: dict) -> tuple[dict, dict[str, Route]]:
    routes = {q["qid"]: route(q["question"], meta) for q in questions}
    confusion: dict[str, Counter] = defaultdict(Counter)
    kind_ok = doc_ok = filt_ok = 0
    n_doc = n_filt = 0
    failures = []
    for q in questions:
        r, exp = routes[q["qid"]], expected_kind(q)
        ok = r.kind in ("qa", "obligations") if exp == "qa/obligations" else r.kind == exp
        kind_ok += ok
        confusion[exp][r.kind] += 1
        good = ok
        if q["doc_id"]:
            n_doc += 1
            d_ok = r.doc_ids == {q["doc_id"]}
            doc_ok += d_ok
            good = good and d_ok
        if exp == "filter":
            n_filt += 1
            f_ok = r.filters == (q["filters"] or {})
            filt_ok += f_ok
            good = good and f_ok
        if not good:
            failures.append({"qid": q["qid"], "question": q["question"], "expected": exp,
                             "got": r.kind, "doc_ids": sorted(r.doc_ids or []), "filters": r.filters,
                             "reason": r.reason})
    n = len(questions)
    return {
        "n": n, "kind_accuracy": kind_ok / n, "doc_id_accuracy": doc_ok / max(n_doc, 1), "n_doc": n_doc,
        "filter_accuracy": filt_ok / max(n_filt, 1), "n_filter": n_filt,
        "confusion": {k: dict(v) for k, v in confusion.items()}, "failures": failures,
    }, routes


# ------------------------------------------------------------------ retrieval evaluation

def search_for(archive: ix.Archive, q: dict, r: Route, meta: dict, rrf_k: int, cache) -> ix.SearchResult | None:
    """Run the search the router asked for; None if the router abstained (nothing is retrieved)."""
    if r.abstain:
        return None
    doc_ids = r.doc_ids
    if r.kind == "filter":  # the ROUTER's decision, never gold fields (that would leak labels)
        # routed metadata filter -> the set of contracts that pass it
        doc_ids = {d for d, m in meta.items() if matches_filters(m, r.filters)}
        if not doc_ids:
            return None
    return ix.search(archive, q["question"], doc_ids, k=DEPTH, rrf_k=rrf_k, rerank_cache=cache)


def span_metrics(res: ix.SearchResult | None, spans: list[dict]) -> dict[str, dict[str, float]]:
    out = {}
    for name in METHODS:
        ranked = ranked_lists(res)[name] if res else []
        m = {f"hit@{k}": hit_at_k(ranked, spans, k) for k in KS}
        m.update({f"span_recall@{k}": span_recall_at_k(ranked, spans, k) for k in (5, 20)})
        m["mrr"] = reciprocal_rank(ranked, spans)
        out[name] = m
    return out


def doc_metrics(res: ix.SearchResult | None, gold_docs: set[str]) -> dict[str, dict[str, float]]:
    out = {}
    for name in METHODS:
        docs = {h.doc_id for h in ranked_lists(res)[name][:20]} if res else set()
        found = len(docs & gold_docs)
        out[name] = {"doc_recall@20": found / len(gold_docs) if gold_docs else 0.0,
                     "doc_precision": found / len(docs) if docs else 0.0}
    return out


def mean_of(rows: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name in METHODS:
        keys = rows[0][name].keys()
        out[name] = {k: round(float(np.mean([r[name][k] for r in rows])), 4) for k in keys}
    return out


def evaluate(split: str, rrf_k: int, archive: ix.Archive, meta: dict, questions: list[dict],
             routes: dict[str, Route], cache=None, quiet: bool = False) -> dict[str, Any]:
    """Run every question once; returns per-question records plus the aggregates."""
    span_rows: dict[str, list] = defaultdict(list)  # question type -> per-question span metrics
    filter_rows: list = []
    seconds: dict[str, list[float]] = {m: [] for m in METHODS}
    top1: dict[str, list[float]] = defaultdict(list)  # group -> top-1 rerank prob
    routed_abstain_on_answerable = 0  # router abstained on gold qa / obligations / brief only
    top1_unabstained: dict[str, list[float]] = defaultdict(list)  # gold off_topic/unknown the router let through
    t0 = time.time()
    for i, q in enumerate(questions):
        r = routes[q["qid"]]
        kind = q["unanswerable_kind"]
        scoped_answerable = q["type"] in ANSWER_TYPES
        if kind in ("unknown_contract", "off_topic") and r.abstain:
            continue  # correctly abstained: nothing to retrieve
        res = search_for(archive, q, r, meta, rrf_k, cache)
        if res:
            for name, sec in res.seconds.items():
                seconds[name].append(sec)
        if kind in ("unknown_contract", "off_topic"):
            # The router missed these. Retrieval still ran, so record what the reranker would have
            # answered with: this is what the evidence threshold has to catch.
            top1_unabstained[kind].append((res.reranked[0].rerank_prob or 0.0) if res and res.reranked else 0.0)
        elif scoped_answerable:
            span_rows[q["type"]].append(span_metrics(res, q["gold_spans"]))
            routed_abstain_on_answerable += r.abstain
            top1["answerable"].append((res.reranked[0].rerank_prob or 0.0) if res and res.reranked else 0.0)
        elif q["type"] == "filter":
            filter_rows.append(doc_metrics(res, set(q["gold_doc_ids"])))
        else:  # unanswerable doc-scoped or empty_filter: only the evidence signal matters
            top1[kind].append((res.reranked[0].rerank_prob or 0.0) if res and res.reranked else 0.0)
        if not quiet and (i + 1) % 20 == 0:
            print(f"  [{split} rrf_k={rrf_k}] {i + 1}/{len(questions)}  {time.time() - t0:.0f}s", flush=True)

    all_rows = [r for rows in span_rows.values() for r in rows]
    return {
        "rrf_k": rrf_k,
        "span_overall": mean_of(all_rows),
        "span_by_type": {t: {"n": len(rows), **mean_of(rows)} for t, rows in span_rows.items()},
        "filter": {"n": len(filter_rows), **mean_of(filter_rows)} if filter_rows else {},
        "latency_seconds": {m: {"median": round(statistics.median(v), 4),
                                "p95": round(float(np.percentile(v, 95)), 4), "n": len(v)}
                            for m, v in seconds.items() if v},
        "top1_rerank_prob": {g: v for g, v in top1.items()},
        "top1_rerank_prob_unabstained": dict(top1_unabstained),
        "router_abstained_on_qa_obligations_brief": routed_abstain_on_answerable,
    }


# ------------------------------------------------------------------ abstention signal

def abstention_report(result: dict, routes: dict[str, Route], questions: list[dict],
                      threshold: float | None) -> dict[str, Any]:
    """Evidence signal: top-1 reranker probability, answerable vs each unanswerable kind."""
    top1 = result["top1_rerank_prob"]
    ans = top1["answerable"]
    unans = {k: v for k, v in top1.items() if k in DOC_UNANSWERABLE}
    all_unans = [p for v in unans.values() for p in v]
    out: dict[str, Any] = {
        "mean_top1_prob": {g: round(float(np.mean(v)), 4) for g, v in top1.items() if v},
        "n": {g: len(v) for g, v in top1.items()},
        "auroc_answerable_vs_unanswerable": round(auroc(ans, all_unans), 4) if all_unans else None,
        "auroc_per_kind": {k: round(auroc(ans, v), 4) for k, v in unans.items() if v},
    }
    levels = {}
    for keep in KEEP_LEVELS:
        t = threshold_for_recall(ans, keep)
        levels[str(keep)] = {"threshold": floor4(t), **catch_rates(top1, t)}
    out["at_answerable_recall"] = levels
    if threshold is not None:
        out["at_chosen_threshold"] = {"threshold": threshold, **catch_rates(top1, threshold)}
    # Questions the router abstains on before any retrieval.
    caught = Counter()
    total = Counter()
    for q in questions:
        k = q["unanswerable_kind"]
        if k in ("unknown_contract", "off_topic"):
            total[k] += 1
            caught[k] += routes[q["qid"]].abstain
    out["router_abstention"] = {k: f"{caught[k]}/{total[k]}" for k in total}
    out["router_false_abstentions_on_qa_obligations_brief"] = result["router_abstained_on_qa_obligations_brief"]
    if result.get("top1_rerank_prob_unabstained"):
        out["unabstained_top1_mean"] = {k: round(float(np.mean(v)), 4)
                                        for k, v in result["top1_rerank_prob_unabstained"].items()}
    return out


def catch_rates(top1: dict[str, list[float]], t: float) -> dict[str, Any]:
    """Abstain when top-1 prob < t. Reports the share of answerable that pass and unanswerable caught."""
    out: dict[str, Any] = {"answerable_pass": round(float(np.mean([p >= t for p in top1["answerable"]])), 4)}
    caught = {k: round(float(np.mean([p < t for p in v])), 4)
              for k, v in top1.items() if k != "answerable" and v}
    out["caught"] = caught
    doc_unans = [p for k in DOC_UNANSWERABLE for p in top1.get(k, [])]
    out["caught_doc_unanswerable_all"] = round(float(np.mean([p < t for p in doc_unans])), 4) if doc_unans else None
    return out


# ------------------------------------------------------------------ report

def fmt_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def metric_table(block: dict, keys: list[str]) -> str:
    return fmt_table(["method", *keys], [[m, *[f"{block[m][k]:.3f}" for k in keys]] for m in METHODS])


def write_markdown(val: dict | None, test: dict | None, cfg: dict) -> None:
    keys = ["hit@1", "hit@5", "hit@20", "span_recall@5", "span_recall@20", "mrr"]
    out = ["# Phase 3: retrieval results", "",
           (f"Config (chosen on val only): RRF_K={cfg['RRF_K']}, CANDIDATES={cfg['CANDIDATES']}, "
           f"NO_EVIDENCE_THRESHOLD={cfg['NO_EVIDENCE_THRESHOLD']:.4f} "
           f"(top-1 reranker probability; abstain below it). Embedder {cfg['EMBED_MODEL']}, "
           f"reranker {cfg['RERANK_MODEL']}."), ""]
    for name, res in (("val", val), ("test", test)):
        if not res:
            continue
        r, a = res["retrieval"], res["abstention"]
        out += [f"## {name}", "", "### Method x metric (doc-scoped answerable: qa + obligations + brief; routed doc)", "",
                metric_table(r["span_overall"], keys), ""]
        out += ["### Per question type, hybrid+rerank vs bm25", ""]
        rows = []
        for t, b in r["span_by_type"].items():
            for m in ("bm25", "hybrid+rerank"):
                rows.append([t, b["n"], m, *[f"{b[m][k]:.3f}" for k in keys]])
        out += [fmt_table(["type", "n", "method", *keys], rows), ""]
        if r["filter"]:
            f = r["filter"]
            out += [f"### Filter questions (n={f['n']}): doc-level, archive-wide", "",
                    ("Weak by design: archive-wide 'which contracts have X' belongs to the Phase 6 clause table, "
                    "not to chunk retrieval."), "",
                    fmt_table(["method", "doc_recall@20", "doc_precision"],
                              [[m, f"{f[m]['doc_recall@20']:.3f}", f"{f[m]['doc_precision']:.3f}"] for m in METHODS]), ""]
        out += ["### Abstention signal (top-1 reranker probability)", "",
                fmt_table(["group", "n", "mean top-1 prob"],
                          [[g, a["n"][g], f"{v:.3f}"] for g, v in a["mean_top1_prob"].items()]), "",
                (f"AUROC answerable vs doc-scoped unanswerable: {a['auroc_answerable_vs_unanswerable']}; "
                f"per kind: {a['auroc_per_kind']}"), ""]
        rows = []
        for lvl, d in a["at_answerable_recall"].items():
            rows.append([f"val-style {lvl}", d["threshold"], d["answerable_pass"],
                         *[d["caught"].get(k, "-") for k in (*DOC_UNANSWERABLE, "empty_filter")]])
        if "at_chosen_threshold" in a:
            d = a["at_chosen_threshold"]
            rows.append(["chosen (val 95%)", d["threshold"], d["answerable_pass"],
                         *[d["caught"].get(k, "-") for k in (*DOC_UNANSWERABLE, "empty_filter")]])
        out += [fmt_table(["threshold", "t", "answerable pass", *DOC_UNANSWERABLE, "empty_filter"], rows), "",
                (f"Router abstention (before retrieval): {a['router_abstention']}; "
                f"false abstentions on qa/obligations/brief: "
                f"{a.get('router_false_abstentions_on_qa_obligations_brief', a.get('router_false_abstentions_on_answerable'))}"), ""]
        rt = res["router"]
        out += [(f"### Router ({name}): kind {rt['kind_accuracy']:.3f}, doc id {rt['doc_id_accuracy']:.3f} "
                f"(n={rt['n_doc']}), filters {rt['filter_accuracy']:.3f} (n={rt['n_filter']})"), "",
                "Confusion (rows = gold, columns = routed):", "", "```", json.dumps(rt["confusion"], indent=1), "```", ""]
        out += [f"### Latency ({name}, seconds per query, cumulative per method, models loaded)", "",
                fmt_table(["method", "median", "p95", "n"],
                          [[m, v["median"], v["p95"], v["n"]] for m, v in r["latency_seconds"].items()]), ""]
    out += ["## Observations", "", cfg.get("observations", "(filled in after the runs)"), ""]
    (RESULTS / "phase3_retrieval.md").write_text("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--force", action="store_true", help="allow --split val to overwrite the config after a test run")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    # Guards against tuning on test: the val run rewrites the config, so once a test result exists
    # it would silently invalidate it; the test run needs the val-chosen config to exist.
    if args.split == "val" and (RESULTS / "phase3_retrieval_test.json").exists() and not args.force:
        sys.exit("refusing: results/phase3_retrieval_test.json exists, re-running val would overwrite "
                 "configs/retrieval.yaml after the test was run. Use --force if intended.")
    if args.split == "test" and not (RESULTS / "phase3_retrieval_val.json").exists():
        sys.exit("refusing: run --split val first (the test run must use the val-chosen config).")
    ix.configure_threads()

    chunks = ix.load_chunks()
    emb = ix.load_or_build_embeddings(chunks)
    meta_all = json.loads(Path("data/company_meta.json").read_text())["docs"]
    split = json.loads(Path("data/processed/split.json").read_text())
    archive = ix.Archive.build(chunks, emb, set(split[args.split]))
    meta = {d: meta_all[d] for d in archive.doc_ids}
    questions = read_jsonl(Path(f"data/eval/questions_{args.split}.jsonl"))
    print(f"{args.split}: {len(archive.doc_ids)} contracts, {len(archive.chunks)} chunks, {len(questions)} questions")

    router_res, routes = eval_router(questions, meta)
    print(f"router: kind {router_res['kind_accuracy']:.3f}  doc {router_res['doc_id_accuracy']:.3f}  "
          f"filters {router_res['filter_accuracy']:.3f}")
    for f in router_res["failures"]:
        print("  router miss:", f)

    # Warm up both models so latency excludes loading.
    ix.search(archive, "warm up", None, k=5)

    if args.split == "val":
        cache: dict = {}
        scores = {}
        for rrf_k in RRF_K_GRID:  # tuning on val only; the rerank cache avoids re-scoring identical pairs
            r = evaluate("val", rrf_k, archive, meta, questions, routes, cache, quiet=True)
            scores[rrf_k] = r["span_overall"]["hybrid+rerank"]["hit@5"]
            print(f"tuning RRF_K={rrf_k}: val hybrid+rerank hit@5 = {scores[rrf_k]:.4f}")
        best = max(RRF_K_GRID, key=lambda k: (scores[k], k))  # ties -> larger k (the standard default)
        final = evaluate("val", best, archive, meta, questions, routes)  # fresh, uncached: honest latency
        ans = final["top1_rerank_prob"]["answerable"]
        threshold = floor4(threshold_for_recall(ans, 0.95))
        cfg = {"RRF_K": best, "CANDIDATES": ix.CANDIDATES, "NO_EVIDENCE_THRESHOLD": threshold,
               "EMBED_MODEL": ix.EMBED_MODEL, "RERANK_MODEL": ix.RERANK_MODEL,
               "tuning_val_hit@5_hybrid_rerank": {str(k): round(v, 4) for k, v in scores.items()}}
        CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))
    else:
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        final = evaluate("test", cfg["RRF_K"], archive, meta, questions, routes)

    abstention = abstention_report(final, routes, questions, cfg["NO_EVIDENCE_THRESHOLD"])
    payload = {"split": args.split, "config": cfg, "router": router_res, "retrieval": final, "abstention": abstention,
               "run_metadata": run_metadata(ix.CHUNKS_PATH, Path("data/processed/split.json"))}
    (RESULTS / f"phase3_retrieval_{args.split}.json").write_text(json.dumps(payload, indent=1))

    loaded = {}
    for s in ("val", "test"):
        p = RESULTS / f"phase3_retrieval_{s}.json"
        loaded[s] = json.loads(p.read_text()) if p.exists() else None
    obs = Path("results/phase3_observations.md")
    cfg_md = dict(yaml.safe_load(CONFIG_PATH.read_text()))
    if obs.exists():
        cfg_md["observations"] = obs.read_text()
    write_markdown(loaded["val"], loaded["test"], cfg_md)
    print(json.dumps({"abstention": abstention, "span_overall": final["span_overall"],
                      "filter": final["filter"], "latency": final["latency_seconds"]}, indent=1))


if __name__ == "__main__":
    main()
