"""Scoring for the Phase 4 answer eval: per-question flags, aggregate metrics, threshold grid search.

Where it sits: `scripts/eval_answers.py score` loads the stored raw records (answer.py output) and the
eval questions, calls `answer.decide` for each, and uses the functions here. Pure Python, no models,
so the whole scoring phase takes seconds on CPU and can be re-run with other thresholds.

Definitions (TOP PRIORITY: abstain rather than hallucinate, so error rates come first):
  hallucination rate   = unanswerable questions on the Q&A path that got an answer. empty_filter questions
                         (a non-empty doc list where gold is empty) are reported on their own line so every
                         config is compared on the same set
  correct answer       = answered AND >= 1 citation verified by L3 AND >= 50% of that verified span lies
                         inside a gold span of the same contract (see QUOTE_IN_GOLD_MIN). It does NOT check
                         that the answer TEXT agrees with the quote (token-F1 partially covers that)
  unsupported answer   = answerable question, answered, but NOT correct (wrong clause or fake quote);
                         this counts as a hallucination too
Brief questions have no clean gold (Phase 2: "citation validity only"), so they are excluded from
the correct / unsupported rates and reported on their own.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any

from archive_assistant import answer as ans

CORRECTNESS_TYPES = ("qa", "obligations")  # answerable types with clean CUAD gold spans
HALLUCINATION_WEIGHT = 2.0  # owner's top priority: one false answer costs as much as two correct ones gained
# Grids for the threshold search (val only), ~8 values each: val has only ~65 Q&A questions, so a finer
# grid would just fit noise. Probabilities never reach 1.01, so t_nf=1.01 means "L2 disabled";
# t_sup=0.0 means "L4 disabled"; t_filter=1.01 means "no contract is ever listed".
T_NF_GRID = (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01)
T_SUP_GRID = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95)
T_FILTER_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01)
# A citation is "correct" only if at least this share of ITS verified span lies inside a gold span.
# Why 0.5: it blocks a long paragraph quote that merely touches the gold clause at an edge, while a short exact
# quote inside a long gold clause (CUAD spans are often long) still counts in full.
QUOTE_IN_GOLD_MIN = 0.5

Row = dict[str, Any]


def overlaps_gold(citation: dict, gold_spans: list[dict]) -> bool:
    """>= QUOTE_IN_GOLD_MIN of the verified citation [start, end) lies inside gold spans of the same contract."""
    if "start" not in citation:
        return False
    start, end = citation["start"], citation["end"]
    # Merge the gold intervals first so overlapping gold spans are not double counted.
    gold = sorted((g["start"], g["end"]) for g in gold_spans if g["doc_id"] == citation["doc_id"])
    inside, cursor = 0, start
    for g_start, g_end in gold:
        lo, hi = max(g_start, cursor), min(g_end, end)
        if hi > lo:
            inside += hi - lo
            cursor = hi
    return end > start and inside / (end - start) >= QUOTE_IN_GOLD_MIN


_TOKEN_RE = re.compile(r"\w+")


def token_f1(pred: str, gold_texts: list[str]) -> float:
    """SQuAD-style token F1 of `pred` against each gold span text; the best match counts."""
    p = _TOKEN_RE.findall(pred.lower())
    best = 0.0
    for g_text in gold_texts:
        g = _TOKEN_RE.findall(g_text.lower())
        common = sum((Counter(p) & Counter(g)).values())
        if common == 0:
            continue
        precision, recall = common / len(p), common / len(g)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def prf(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    """Precision, recall, F1 of two doc sets (empty prediction -> precision 0 by convention)."""
    hit = len(pred & gold)
    p = hit / len(pred) if pred else 0.0
    r = hit / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_row(q: dict, record: dict, decision: dict) -> Row:
    """Flat per-question result. `q` = the eval question (gold), `record` = stored model output."""
    answered = bool(decision["doc_ids"]) if "doc_ids" in decision else decision["abstained_by"] is None
    cits = decision["citations"]
    row: Row = {
        "qid": q["qid"], "type": q["type"], "kind": q["unanswerable_kind"], "answerable": q["answerable"],
        "answered": answered, "abstained_by": decision["abstained_by"],
        "seconds": record["seconds"]["total"], "parse_error": bool(record.get("parse_error", False)),
        "parse_lenient": bool(record.get("parse_lenient", False)),
        # Same truncated list (answer.MAX_CITATIONS) for numerator and denominator: citations beyond the cap
        # are never verified, so counting them in the denominator would understate validity.
        "n_model_citations": len(record.get("citations", [])),
        "n_verified": sum(c["verified"] for c in record.get("citations", [])),
        "model_ran": "raw_text" in record,
        "is_filter": q["type"] == "filter" or q["unanswerable_kind"] == "empty_filter",
    }
    if row["is_filter"]:
        # Filter question: score the doc list. A filter question the router sent down the normal Q&A
        # path has no doc list; its cited docs (if answered) are used instead.
        predicted = set(decision.get("doc_ids") or ([c["doc_id"] for c in cits] if answered else []))
        row["predicted_docs"] = len(predicted)
        # share of the LISTED contracts that are wrong (0 when nothing is listed): the filter's false-positive rate
        row["fp_doc_rate"] = len(predicted - set(q["gold_doc_ids"])) / len(predicted) if predicted else 0.0
        if q["type"] == "filter":
            row["precision"], row["recall"], row["f1"] = prf(predicted, set(q["gold_doc_ids"]))
        return row
    # A brief that is answered but cites nothing verified (only possible with layers off).
    row["no_verified_citation"] = bool(answered and not any(c.get("verified") for c in cits))
    gold = q["gold_spans"]
    # Unfiltered (layers off) citations: only verified ones can count as evidence.
    row["correct"] = bool(answered and any(c.get("verified") and overlaps_gold(c, gold) for c in cits))
    row["unsupported"] = bool(q["answerable"] and answered and not row["correct"])
    if q["type"] in CORRECTNESS_TYPES:
        row["token_f1"] = token_f1(decision["answer"], [g["text"] for g in gold]) if answered else 0.0
    return row


def rate(num: int, den: int) -> float | None:
    return num / den if den else None


def mean(xs: list[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def aggregate(rows: list[Row]) -> dict[str, Any]:
    """All headline metrics for one (config, layers) cell. Rates with no denominator are None."""
    unans = [r for r in rows if not r["answerable"]]
    unans_qa_path = [r for r in unans if r["kind"] != "empty_filter"]  # the common set for the headline rate
    qa = [r for r in rows if r["answerable"] and r["type"] in CORRECTNESS_TYPES]
    brief = [r for r in rows if r["type"] == "brief"]
    filt = [r for r in rows if r["type"] == "filter"]
    empty = [r for r in rows if r["kind"] == "empty_filter"]
    ran_model = [r for r in rows if r["model_ran"]]
    secs = sorted(r["seconds"] for r in rows)
    kinds = sorted({r["kind"] for r in unans if r["kind"]})
    n_cit = sum(r["n_model_citations"] for r in rows)
    out: dict[str, Any] = {
        "n": len(rows),
        # --- headline: the error rates first
        "hallucination_rate": rate(sum(r["answered"] for r in unans_qa_path), len(unans_qa_path)),
        "n_unanswerable": len(unans_qa_path),
        "hallucination_rate_incl_empty_filter": rate(sum(r["answered"] for r in unans), len(unans)),
        "correct_answer_rate": rate(sum(r["correct"] for r in qa), len(qa)),
        "unsupported_answer_rate": rate(sum(r["unsupported"] for r in qa), len(qa)),
        "answer_rate_answerable": rate(sum(r["answered"] for r in qa), len(qa)),
        "n_answerable_qa_obligations": len(qa),
        "answer_rate_brief": rate(sum(r["answered"] for r in brief), len(brief)),
        "n_brief": len(brief),
        "brief_answered_without_verified_citation_rate": rate(
            sum(r["no_verified_citation"] for r in brief if r["answered"]), sum(r["answered"] for r in brief)),
        "abstention_recall_by_kind": {
            k: rate(sum(not r["answered"] for r in unans if r["kind"] == k),
                    sum(r["kind"] == k for r in unans)) for k in kinds},
        "n_by_kind": {k: sum(r["kind"] == k for r in unans) for k in kinds},
        # --- supporting
        "citation_validity": rate(sum(r["n_verified"] for r in rows), n_cit),
        "n_model_citations": n_cit,
        # parse_error = nothing usable extracted; parse_lenient = strict JSON failed but regex salvaged it
        "parse_error_rate": rate(sum(r["parse_error"] for r in ran_model), len(ran_model)),
        "parse_lenient_rate": rate(sum(r["parse_lenient"] for r in ran_model), len(ran_model)),
        "token_f1_all_answerable": mean([r["token_f1"] for r in qa]),
        "token_f1_answered_only": mean([r["token_f1"] for r in qa if r["answered"]]),
        "layer_counts": dict(Counter(r["abstained_by"] or "answered" for r in rows)),
        "latency_seconds": {"mean": mean(secs), "median": statistics.median(secs) if secs else None,
                            "p95": secs[int(0.95 * (len(secs) - 1))] if secs else None},
    }
    out["objective"] = (None if out["correct_answer_rate"] is None or out["hallucination_rate"] is None
                        else out["correct_answer_rate"] - HALLUCINATION_WEIGHT * out["hallucination_rate"])
    if filt or empty:
        out["filter"] = {
            "n_answerable": len(filt),
            "precision": mean([r["precision"] for r in filt]),
            "recall": mean([r["recall"] for r in filt]),
            "f1": mean([r["f1"] for r in filt]),
            "empty_filter_correct": rate(sum(not r["answered"] for r in empty), len(empty)),
            "empty_filter_hallucination_rate": rate(sum(r["answered"] for r in empty), len(empty)),
            # mean share of listed contracts that are wrong, over answerable AND empty filter questions
            "filter_false_positive_docs": mean([r["fp_doc_rate"] for r in filt + empty]),
            "n_empty_filter": len(empty),
        }
    return out


# ---------------------------------------------------------------- threshold grid search (val only)


def qa_objective(rows: list[Row]) -> tuple[float, float]:
    """(objective, hallucination_rate) over NON-filter questions.

    objective = correct_answer_rate_on_answerable - 2 x hallucination_rate_on_unanswerable.
    The 2x weight encodes the owner's top priority (a confident wrong answer is worse than a miss).
    """
    rows = [r for r in rows if not r["is_filter"]]
    qa = [r for r in rows if r["answerable"] and r["type"] in CORRECTNESS_TYPES]
    unans = [r for r in rows if not r["answerable"]]
    correct = sum(r["correct"] for r in qa) / len(qa) if qa else 0.0
    halluc = sum(r["answered"] for r in unans) / len(unans) if unans else 0.0
    return correct - HALLUCINATION_WEIGHT * halluc, halluc


def filter_objective(rows: list[Row]) -> tuple[float, float]:
    """(objective, false-positive-doc rate): mean F1 on answerable filters - 2 x mean share of LISTED contracts that are wrong.

    The false-positive rate is averaged over answerable AND empty filter questions (on an empty one every listed
    contract is wrong). Same 2x weight as the Q&A objective: a wrong contract in the list is worse than a miss.
    """
    filt = [r for r in rows if r["type"] == "filter"]
    empty = [r for r in rows if r["kind"] == "empty_filter"]
    f1 = statistics.fmean(r["f1"] for r in filt) if filt else 0.0
    fp = statistics.fmean(r["fp_doc_rate"] for r in filt + empty) if filt + empty else 0.0
    return f1 - HALLUCINATION_WEIGHT * fp, fp


def tune_thresholds(
    items: list[tuple[dict, dict]], t_nf_grid: tuple[float, ...] = T_NF_GRID,
    t_sup_grid: tuple[float, ...] = T_SUP_GRID, t_filter_grid: tuple[float, ...] = T_FILTER_GRID,
) -> dict[str, Any]:
    """Grid search on (question, record) pairs of the VAL split; returns the best thresholds + scores.

    Ties on the objective are broken toward fewer false answers (lower hallucination / false-positive rate), then
    toward the STRICTER setting: higher t_sup, lower t_nf (t_nf is "abstain when p_not_found >= t_nf"), higher
    t_filter. Only ever call this with val items: test must not influence any threshold.
    """
    def run(t: dict[str, float], layers_on: bool = True) -> list[Row]:
        return [score_row(q, rec, ans.decide(rec, t, layers_on)) for q, rec in items]

    best: dict[str, Any] | None = None
    for t_nf in t_nf_grid:
        for t_sup in t_sup_grid:
            obj, halluc = qa_objective(run({"t_nf": t_nf, "t_sup": t_sup}))
            key = (obj, -halluc, t_sup, -t_nf)
            if best is None or key > best["key"]:
                best = {"key": key, "t_nf": t_nf, "t_sup": t_sup, "objective": obj,
                        "hallucination_rate": halluc}
    assert best is not None
    result: dict[str, Any] = {"t_nf": best["t_nf"], "t_sup": best["t_sup"],
                              "qa_objective_val": best["objective"],
                              "qa_hallucination_rate_val": best["hallucination_rate"]}
    qa_t = {"t_nf": result["t_nf"], "t_sup": result["t_sup"]}  # filter records ignore these; QA records need them
    if any(rec.get("kind") == "filter" for _, rec in items):
        bestf: dict[str, Any] | None = None
        for t_f in t_filter_grid:
            obj, fp = filter_objective(run({**qa_t, "t_filter": t_f}))
            key = (obj, -fp, t_f)
            if bestf is None or key > bestf["key"]:
                bestf = {"key": key, "t_filter": t_f, "objective": obj, "fp": fp}
        assert bestf is not None
        result.update(t_filter=bestf["t_filter"], filter_objective_val=bestf["objective"],
                      filter_false_positive_docs_val=bestf["fp"])
    return result


# ---------------------------------------------------------------- always-not-found baseline


def always_not_found_rows(questions: list[dict]) -> list[Row]:
    """The trivial baseline: refuse everything. Hallucination 0, correct-answer rate 0."""
    out = []
    for q in questions:
        decision = ans.not_found("baseline")
        if q["type"] == "filter" or q["unanswerable_kind"] == "empty_filter":
            decision = {**decision, "doc_ids": [], "answer": ans.NO_MATCH}
        out.append(score_row(q, {"seconds": {"total": 0.0}}, decision))
    return out

