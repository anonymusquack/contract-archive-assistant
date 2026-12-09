"""Phase 4 answer eval: configs A / B / C x abstention layers off / on, plus an always-not-found baseline.

Two phases, so the slow model part runs once and everything else is offline:

  generate  (GPU, Colab)  run every question once per config and append one JSON line per
                          (split, config, qid) to <results>/phase4/raw_{split}_{config}.jsonl, with
                          EVERY score (p_not_found, citation verification, p_supports, filter P(yes)).
                          Resumable: qids already in the file are skipped (Colab can disconnect).
  score     (CPU, seconds) apply `answer.decide` with layers off and on. Thresholds are tuned on VAL
                          ONLY (grid search) and saved to configs/answer.yaml; test is scored once
                          with those thresholds. Also scores an always-not-found baseline.

    uv run python scripts/eval_answers.py generate --splits val,test --configs A,B,C
    uv run python scripts/eval_answers.py generate --splits val --configs B,C --qids val-qa-000 --results-dir /tmp/x
    uv run python scripts/eval_answers.py score --results-dir /tmp/x --allow-partial   # partial local proofs only

Configs: A = no retrieval (first ~6k tokens of the routed contract; doc-scoped questions only);
B = BM25 top-8; C = hybrid + rerank top-8 (brief questions: hybrid without rerank). Filter questions
("which contracts ...") run in C only. D (Phase 5) = C retrieval + the fine-tuned LoRA adapter:
    generate --configs C --adapter outputs/lora_0.8b/adapter --config-name D
`score` applies layers off AND on to every config it finds, so "D layers off" is the fine-tuned model alone
(the "D" of the plan) and "D layers on" is the plan's "E" (D + all abstention layers). No separate E run
exists because E differs from D only in the offline `decide` step. Thresholds for D are re-tuned on val.
L0 (router) is rules, not a model, so it is on in BOTH modes.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from archive_assistant import answer as ans
from archive_assistant import answer_metrics as am
from archive_assistant import index as ix
from archive_assistant.router import Route, route

CONFIGS = ("A", "B", "C", "D")  # D = config C retrieval + the fine-tuned adapter (Phase 5)
SPLIT_PATH = Path("data/processed/split.json")
META_PATH = Path("data/company_meta.json")
CONTRACTS_PATH = Path("data/processed/contracts.jsonl")
DEFAULT_RESULTS = Path("results")
DEFAULT_CONFIG_OUT = Path("configs/answer.yaml")
LIBS = ("torch", "transformers", "sentence-transformers", "rank-bm25", "numpy", "rapidfuzz")
PARSE_GUARD_N = 20  # stop early if the first N model records of a config show a broken output format ...
PARSE_GUARD_MAX = 0.30  # ... i.e. more than this share of strict parse errors (nothing usable extracted)
OBJECTIVE_TEXT = ("correct_answer_rate_on_answerable - 2 x hallucination_rate_on_unanswerable "
                  "(the 2x weight encodes the owner's top priority: abstain rather than hallucinate)")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_records(path: Path, repair: bool = False) -> list[dict]:
    """Records of a raw results file, keeping only COMPLETE lines (end with a newline AND parse as JSON).

    Why: Colab can disconnect in the middle of a write, leaving a half line at the end. With repair=True
    (resume in `generate`) the file is rewritten with just the good lines before we append, so a torn
    line can never glue itself to the next record. `score` reads with repair=False: it never writes here.
    """
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    good: list[str] = []
    records: list[dict] = []
    for line in lines:
        if not line.endswith("\n"):
            continue
        try:
            records.append(json.loads(line))
            good.append(line)
        except ValueError:
            continue
    if repair and len(good) != len(lines):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(good))
        tmp.replace(path)  # atomic: a crash here keeps the old file
        print(f"repaired {path.name}: dropped {len(lines) - len(good)} incomplete line(s)", flush=True)
    return records


def raw_path(results: Path, split: str, config: str) -> Path:
    return results / "phase4" / f"raw_{split}_{config}.jsonl"


def eligible(config: str, r: Route) -> bool:
    """Which questions a config runs (decided from the ROUTE only, never from gold labels)."""
    if config == "A":  # needs one contract to read; router abstentions cost nothing, so they are kept
        return r.abstain or (r.kind != "filter" and bool(r.doc_ids) and len(r.doc_ids or ()) == 1)
    if config == "B":  # BM25 has no per-doc yes/no step, so filter questions are C-only
        return r.kind != "filter"
    return True


def load_meta_questions(split: str) -> tuple[dict, list[dict], dict[str, Route]]:
    """Metadata of the split's contracts, its questions, and the router's decision per question."""
    ids = set(json.loads(SPLIT_PATH.read_text())[split])
    meta_all = json.loads(META_PATH.read_text())["docs"]
    meta = {d: meta_all[d] for d in ids}
    questions = read_jsonl(Path(f"data/eval/questions_{split}.jsonl"))
    return meta, questions, {q["qid"]: route(q["question"], meta) for q in questions}


# ------------------------------------------------------------------ generate


def load_split_data(split: str) -> tuple[ix.Archive, dict, dict[str, str], list[dict]]:
    """Archive (the split's contracts only), metadata, contract texts, questions."""
    chunks = ix.load_chunks()
    emb = ix.load_or_build_embeddings(chunks)  # cached; ~1 min on a GPU, ~1 h on CPU if not cached
    ids = set(json.loads(SPLIT_PATH.read_text())[split])
    archive = ix.Archive.build(chunks, emb, ids)
    meta, questions, _ = load_meta_questions(split)
    contracts = {r["doc_id"]: r["text"] for r in read_jsonl(CONTRACTS_PATH) if r["doc_id"] in ids}
    return archive, meta, contracts, questions


def generate(args: argparse.Namespace) -> None:
    import torch

    results = Path(args.results_dir)
    (results / "phase4").mkdir(parents=True, exist_ok=True)
    lm = ans.load_model(args.model, args.dtype, adapter_path=args.adapter)
    ans.sanity_check(lm.model, lm.tok)  # fail early (NaN logits in fp16) instead of 2 hours in
    print(f"model {lm.name} on {lm.device} ({lm.dtype})", flush=True)
    wanted = set(args.qids.split(",")) if args.qids else None
    for split in args.splits.split(","):
        archive, meta, contracts, questions = load_split_data(split)
        routes = {q["qid"]: route(q["question"], meta) for q in questions}
        ix.search(archive, "warm up", None, k=5)  # load embedder + reranker once, before timing
        for config in args.configs.split(","):
            # `config` picks the retrieval/eligibility rules; `name` is how the run is stored and scored.
            # Fine-tuned run: --configs C --adapter PATH --config-name D (D = C retrieval + adapter).
            name = args.config_name or config
            path = raw_path(results, split, name)
            done = {r["qid"] for r in read_records(path, repair=True)}  # repair BEFORE appending
            todo = [q for q in questions if eligible(config, routes[q["qid"]])
                    and (wanted is None or q["qid"] in wanted) and q["qid"] not in done]
            if args.limit:
                todo = todo[: args.limit]
            print(f"[{split} {config}] {len(done)} done, {len(todo)} to run", flush=True)
            t0 = time.time()
            n_model = n_parse_error = 0
            with path.open("a") as f:
                for i, q in enumerate(todo, start=1):
                    try:
                        rec = ans.answer_question(q["question"], routes[q["qid"]], archive, contracts,
                                                  lm, config, meta)
                    except ans.ModelSanityError as e:  # NaN/inf logits: fp16 overflow on this input
                        sys.exit(f"{e}\nStopped at {split} {config} {q['qid']}. Rerun with --dtype fp32; "
                                 "records written so far are kept and the run resumes from them.")
                    if lm.device == "cuda":
                        rec["cuda_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    rec = {**rec, "config": name, "adapter": args.adapter}
                    f.write(json.dumps({"split": split, "config": name, "qid": q["qid"], **rec}) + "\n")
                    f.flush()  # a disconnect loses at most the current question
                    avg = (time.time() - t0) / i
                    print(f"  [{split} {config}] {i}/{len(todo)} {q['qid']} "
                          f"{rec['seconds']['total']:.1f}s  avg {avg:.1f}s  "
                          f"ETA {avg * (len(todo) - i) / 60:.1f} min", flush=True)
                    # Format guard: a broken output format would waste the whole run, so check early.
                    if "raw_text" in rec:
                        n_model += 1
                        n_parse_error += rec["parse_error"]
                        if n_model == PARSE_GUARD_N and n_parse_error / n_model > PARSE_GUARD_MAX:
                            sys.exit(f"{n_parse_error}/{n_model} answers of {split} {config} are unparseable "
                                     f"(> {PARSE_GUARD_MAX:.0%}). Stopping: look at raw_text in {path}.")


# ------------------------------------------------------------------ score


def load_raw(results: Path, split: str) -> dict[str, dict[str, dict]]:
    """config -> qid -> record, for the configs that have a raw file."""
    out: dict[str, dict[str, dict]] = {}
    for config in CONFIGS:
        p = raw_path(results, split, config)
        if p.exists():
            out[config] = {r["qid"]: r for r in read_records(p)}
    return out


def items_for(questions: list[dict], records: dict[str, dict],
              only: set[str] | None = None) -> list[tuple[dict, dict]]:
    """(question, record) pairs for the questions this config actually ran (optionally a qid subset)."""
    return [(q, records[q["qid"]]) for q in questions
            if q["qid"] in records and (only is None or q["qid"] in only)]


def score_config(items: list[tuple[dict, dict]], thresholds: dict[str, float]) -> dict[str, Any]:
    off = [am.score_row(q, rec, ans.decide(rec, thresholds, False)) for q, rec in items]
    on = [am.score_row(q, rec, ans.decide(rec, thresholds, True)) for q, rec in items]
    return {"layers_off": am.aggregate(off), "layers_on": am.aggregate(on)}


def sha(path: Path) -> str | None:
    return ix.file_sha256(path) if path.exists() else None


def run_metadata(raw: dict[str, dict[str, dict]]) -> dict[str, Any]:
    recs = [r for per in raw.values() for r in per.values()]
    return {
        "python": sys.version.split()[0],
        "libraries": {n: importlib.metadata.version(n) for n in LIBS},
        "model": sorted({r["model"] for r in recs}), "dtype": sorted({r["dtype"] for r in recs}),
        "device_name": sorted({r["device_name"] for r in recs}),
        "flash_linear_attention_used": sorted({r.get("flash_linear_attention") for r in recs}, key=str),
        "chunks_sha256": sha(ix.CHUNKS_PATH), "split_sha256": sha(SPLIT_PATH),
        "greedy_decoding": True, "max_new_tokens": ans.MAX_NEW_TOKENS, "top_k_passages": ans.TOP_K,
    }


def fmt(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


LAYERS = ("layers_off", "layers_on")
GAP_METRICS = ("hallucination_rate", "unsupported_answer_rate", "correct_answer_rate", "answer_rate_answerable",
               "citation_validity", "parse_error_rate", "parse_lenient_rate", "token_f1_all_answerable")


def val_test_gap(val: dict, test: dict) -> dict[str, dict[str, dict[str, float]]]:
    """test minus val for every metric in GAP_METRICS, per config and layers (percentage points for rates).

    Val 'layers on' is in-sample (thresholds were tuned there), so a large gap = overfitting to val.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for cfg, cell in test["configs"].items():
        if cfg not in val["configs"]:
            continue
        for layers in LAYERS:
            gaps = {m: test_v - val_v for m in GAP_METRICS
                    if (test_v := cell[layers][m]) is not None
                    and (val_v := val["configs"][cfg][layers][m]) is not None}
            out.setdefault(cfg, {})[layers] = gaps
    return out


def headline_rows(configs: dict[str, dict], baseline: dict) -> list[list[Any]]:
    rows = []
    for cfg, cell in configs.items():
        for layers in LAYERS:
            a = cell[layers]
            rows.append([cfg, layers.replace("_", " "), a["n"], fmt(a["hallucination_rate"]),
                         fmt(a["unsupported_answer_rate"]), fmt(a["correct_answer_rate"]),
                         fmt(a["answer_rate_answerable"]), f"{a['n_unanswerable']}/{a['n_answerable_qa_obligations']}"])
    b = baseline
    rows.append(["always-not-found", "-", b["n"], fmt(b["hallucination_rate"]), fmt(b["unsupported_answer_rate"]),
                 fmt(b["correct_answer_rate"]), fmt(b["answer_rate_answerable"]),
                 f"{b['n_unanswerable']}/{b['n_answerable_qa_obligations']}"])
    return rows


HEADLINE_HEADER = ["config", "layers", "n", "hallucination rate", "unsupported rate", "correct-answer rate",
                   "answer rate (answerable)", "n unans/ans"]


def write_markdown(path: Path, outputs: dict[str, dict], thresholds: dict) -> None:
    out = ["# Phase 4: answers with abstention layers", "",
           ("Headline = error rates first. **Hallucination rate** = unanswerable Q&A-path questions that got an "
            "answer (empty_filter questions are reported separately, so every config is compared on the same set). "
            "**Unsupported rate** = answerable (qa + obligations) questions answered with no verified citation "
            "inside the gold span (a wrong-clause answer; also a hallucination). **Correct** = answered, >= 1 "
            f"citation verified by L3, and >= {am.QUOTE_IN_GOLD_MIN:.0%} of that verified span inside a gold span "
            "(it does NOT check that the answer text agrees with the quote; token-F1 partly covers that). "
            "Brief questions have no clean gold and are only in the answer rate / citation checks. "
            "L0 (router rules) is on in every row."), "",
           (f"Thresholds were tuned on **val only** by grid search, maximizing `objective = {OBJECTIVE_TEXT}`, "
            "and saved to `configs/answer.yaml`. Val 'layers on' rows are therefore in-sample (optimistic); "
            "**test rows are the honest numbers**. Config A runs doc-scoped questions only and filter "
            "questions run in C only, so the full-set table has a different n per config."), ""]
    for split, o in outputs.items():
        common = o["common_subset"]
        out += [f"## {split}", "",
                (f"### Headline: common subset ({common['n_questions']} questions every config ran = the A-eligible "
                 "set when A is present)"), "",
                md_table(HEADLINE_HEADER, headline_rows(common["configs"], common["always_not_found"])), "",
                "### Full question set per config (own n; the always-not-found baseline covers the widest set)", "",
                md_table(HEADLINE_HEADER, headline_rows(o["configs"], o["always_not_found"])), ""]
        out += ["### Abstention recall per unanswerable kind", ""]
        kinds = sorted({k for c in o["configs"].values() for k in c["layers_on"]["abstention_recall_by_kind"]})
        rows = []
        for cfg, cell in o["configs"].items():
            for layers in LAYERS:
                a = cell[layers]
                rows.append([cfg, layers.replace("_", " "),
                             *[fmt(a["abstention_recall_by_kind"].get(k)) + f" (n={a['n_by_kind'].get(k, 0)})"
                               for k in kinds]])
        out += [md_table(["config", "layers", *kinds], rows), ""]
        out += ["### Supporting metrics", ""]
        rows = []
        for cfg, cell in o["configs"].items():
            for layers in LAYERS:
                a = cell[layers]
                lat = a["latency_seconds"]
                rows.append([cfg, layers.replace("_", " "), fmt(a["citation_validity"]), fmt(a["parse_error_rate"]),
                             fmt(a["parse_lenient_rate"]), fmt(a["token_f1_all_answerable"], False),
                             fmt(a["token_f1_answered_only"], False), fmt(a["answer_rate_brief"]),
                             fmt(a["brief_answered_without_verified_citation_rate"]),
                             fmt(lat["median"], False), fmt(lat["p95"], False)])
        out += [md_table(["config", "layers", "citation validity", "JSON parse errors", "lenient parses",
                          "token-F1 (all answerable)", "token-F1 (answered)", "brief answer rate",
                          "brief answered w/o verified citation", "median s/q", "p95 s/q"], rows), ""]
        out += ["### Which layer abstained (counts)", ""]
        rows = [[cfg, layers.replace("_", " "), json.dumps(cell[layers]["layer_counts"], sort_keys=True)]
                for cfg, cell in o["configs"].items() for layers in LAYERS]
        out += [md_table(["config", "layers", "counts"], rows), ""]
        rows = []
        for cfg, cell in o["configs"].items():
            for layers in LAYERS:
                f = cell[layers].get("filter")
                if f:
                    rows.append([cfg, layers.replace("_", " "), f["n_answerable"], fmt(f["precision"]),
                                 fmt(f["recall"]), fmt(f["f1"]), fmt(f["filter_false_positive_docs"]),
                                 f"{fmt(f['empty_filter_correct'])} (n={f['n_empty_filter']})",
                                 fmt(f["empty_filter_hallucination_rate"])])
        if rows:
            out += ["### Filter questions (config C)", "",
                    md_table(["config", "layers", "n", "precision", "recall", "F1", "false-positive docs",
                              "empty_filter correct", "empty_filter hallucination"], rows), ""]
        if "val_test_gap" in o:
            rows = [[cfg, layers.replace("_", " "), *[f"{100 * g.get(m, float('nan')):+.1f}" for m in GAP_METRICS]]
                    for cfg, per in o["val_test_gap"].items() for layers, g in per.items()]
            out += ["### Test minus val, percentage points (positive hallucination gap = worse on test)", "",
                    md_table(["config", "layers", *GAP_METRICS], rows), ""]
        out += ["### Run metadata", "", "```", json.dumps(o["run_metadata"], indent=1), "```", ""]
    out += ["## Thresholds", "", f"Source: grid search on val only ({OBJECTIVE_TEXT}).", "",
            "```", yaml.safe_dump(thresholds, sort_keys=False), "```", ""]
    path.write_text("\n".join(out))


def check_complete(split: str, config: str, records: dict[str, dict], questions: list[dict],
                   routes: dict[str, Route], allow_partial: bool) -> None:
    """Abort unless the records are EXACTLY the questions this config should have run (router decides)."""
    expected = {q["qid"] for q in questions if eligible(config, routes[q["qid"]])}
    missing, extra = expected - set(records), set(records) - expected
    msg = (f"{split} config {config}: {len(records)} records, expected {len(expected)} "
           f"({len(missing)} missing, {len(extra)} not eligible)")
    if missing or extra:
        if not allow_partial:
            sys.exit(f"{msg}.\nFinish `generate` (it resumes) or pass --allow-partial to score what exists.")
        print(f"WARNING partial results, {msg}", flush=True)


def score(args: argparse.Namespace) -> None:
    results = Path(args.results_dir)
    config_out = Path(args.config_out)
    results.mkdir(parents=True, exist_ok=True)
    data = {s: load_meta_questions(s) for s in ("val", "test")}
    raw = {s: load_raw(results, s) for s in ("val", "test")}
    for split, per_config in raw.items():
        for cfg, recs in per_config.items():
            check_complete(split, cfg, recs, data[split][1], data[split][2], args.allow_partial)

    # 1. thresholds: tuned on VAL ONLY (test records are never passed to the tuner).
    if raw["val"]:
        tuned = {cfg: am.tune_thresholds(items_for(data["val"][1], recs)) for cfg, recs in raw["val"].items()}
        saved = {"tuned_on": "val", "objective": OBJECTIVE_TEXT, "thresholds": tuned}
        config_out.parent.mkdir(parents=True, exist_ok=True)
        config_out.write_text(yaml.safe_dump(saved, sort_keys=False))
        print(f"tuned on val -> {config_out}: {json.dumps(tuned)}")
    elif config_out.exists():
        saved = yaml.safe_load(config_out.read_text())
    else:
        sys.exit("no val raw results and no configs/answer.yaml: run `generate --splits val` first")

    # 2. score each split with those thresholds, once.
    outputs: dict[str, dict] = {}
    for split in ("val", "test"):
        questions = data[split][1]
        usable = {cfg: recs for cfg, recs in raw[split].items() if cfg in saved["thresholds"]}
        for cfg in set(raw[split]) - set(usable):
            print(f"WARNING {split} config {cfg}: no val thresholds for it, skipped", flush=True)
        if not usable:
            continue
        configs = {cfg: score_config(items_for(questions, recs), saved["thresholds"][cfg])
                   for cfg, recs in usable.items()}
        widest = max(usable.values(), key=len)  # baseline over the widest question set run (C in a full run)
        baseline = am.aggregate(am.always_not_found_rows([q for q, _ in items_for(questions, widest)]))
        # Common subset: the questions EVERY config ran, so the headline compares like with like.
        common_ids = set.intersection(*(set(recs) for recs in usable.values()))
        common_qs = [q for q in questions if q["qid"] in common_ids]
        outputs[split] = {
            "split": split, "thresholds": saved["thresholds"],
            "threshold_source": f"grid search on val only, saved in {config_out}",
            "tuned_on_this_split": split == "val", "configs": configs, "always_not_found": baseline,
            "common_subset": {
                "n_questions": len(common_qs),
                "configs": {cfg: score_config(items_for(questions, recs, common_ids), saved["thresholds"][cfg])
                            for cfg, recs in usable.items()},
                "always_not_found": am.aggregate(am.always_not_found_rows(common_qs))},
            "run_metadata": run_metadata(usable)}
    if "val" in outputs and "test" in outputs:
        outputs["test"]["val_test_gap"] = val_test_gap(outputs["val"], outputs["test"])
    for split, o in outputs.items():
        out_path = results / f"phase4_answers_{split}.json"
        out_path.write_text(json.dumps(o, indent=1))
        print(f"wrote {out_path}")
    write_markdown(results / "phase4_answers.md", outputs, saved["thresholds"])
    for split, o in outputs.items():
        print(f"\n{split} (common subset n={o['common_subset']['n_questions']}): config / layers / "
              "hallucination / unsupported / correct / answer-rate")
        for cfg, cell in o["common_subset"]["configs"].items():
            for layers in LAYERS:
                a = cell[layers]
                print(f"  {cfg} {layers:10s} halluc {fmt(a['hallucination_rate'])}  unsupported "
                      f"{fmt(a['unsupported_answer_rate'])}  correct {fmt(a['correct_answer_rate'])}  "
                      f"answered {fmt(a['answer_rate_answerable'])}  (n={a['n']})")
        b = o["common_subset"]["always_not_found"]
        print(f"  always-not-found: halluc {fmt(b['hallucination_rate'])} correct {fmt(b['correct_answer_rate'])} (n={b['n']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="run the model, append raw records (resumable)")
    g.add_argument("--splits", default="val,test")
    g.add_argument("--configs", default="A,B,C")
    g.add_argument("--limit", type=int, default=0, help="run at most N questions per (split, config)")
    g.add_argument("--qids", default="", help="comma-separated qids to run")
    g.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    g.add_argument("--model", default=ans.MODEL_NAME)
    g.add_argument("--adapter", default=None, help="LoRA adapter dir (Phase 5); merged into the base model")
    g.add_argument("--config-name", default=None,
                   help="store/score the run under this name (e.g. D); needs exactly one entry in --configs")
    g.add_argument("--dtype", choices=["fp16", "fp32"], default=None, help="default: fp16 on GPU, fp32 on CPU")
    s = sub.add_parser("score", help="offline: tune on val, score val + test")
    s.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    s.add_argument("--config-out", default=str(DEFAULT_CONFIG_OUT))
    s.add_argument("--allow-partial", action="store_true",
                   help="score even if a config's records differ from the eligible questions (prints a warning)")
    args = ap.parse_args()
    if args.cmd == "generate":
        if args.config_name and len(args.configs.split(",")) != 1:
            sys.exit("--config-name needs exactly one config in --configs (e.g. --configs C --config-name D)")
        generate(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
