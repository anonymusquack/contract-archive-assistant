"""Tests for answer_metrics.py on a hand-built mini set."""

from archive_assistant import answer as ans
from archive_assistant import answer_metrics as am


def q(qid, type_, answerable, kind=None, spans=(), gold_docs=()):
    return {"qid": qid, "type": type_, "answerable": answerable, "unanswerable_kind": kind,
            "gold_spans": [{"doc_id": "D", "start": s, "end": e, "text": t} for s, e, t in spans],
            "gold_doc_ids": list(gold_docs)}


def rec(answer="30 days notice", cits=(), pnf=0.1, abstain_l0=False, model_nf=False, parse_error=False):
    return {"abstain_l0": abstain_l0, "p_not_found": pnf, "model_not_found": model_nf, "raw_text": "x",
            "parse_error": parse_error, "answer": answer, "n_model_citations": len(cits),
            "citations": list(cits), "seconds": {"total": 1.0}}


def vc(start, end, p=0.9, doc="D"):
    return {"doc_id": doc, "verified": True, "start": start, "end": end, "p_supports": p}


T = {"t_nf": 0.5, "t_sup": 0.5}


def test_overlap_logic():
    gold = [{"doc_id": "D", "start": 100, "end": 200}]
    assert am.overlaps_gold(vc(150, 250), gold)  # exactly 50% of the quote is inside the gold
    assert not am.overlaps_gold(vc(160, 260), gold)  # only 40%
    assert not am.overlaps_gold(vc(200, 300), gold)  # touching is not overlapping
    assert not am.overlaps_gold(vc(100, 200, doc="OTHER"), gold)
    assert not am.overlaps_gold({"doc_id": "D", "verified": False}, gold)
    # a long paragraph quote that touches the gold clause at an edge is NOT correct ...
    assert not am.overlaps_gold(vc(150, 1150), gold)
    # ... while a short exact quote inside a long gold clause is
    assert am.overlaps_gold(vc(1010, 1060), [{"doc_id": "D", "start": 1000, "end": 2000}])
    # overlapping gold spans are not double counted: 100 of 400 chars inside the union (100..200 twice)
    twice = [{"doc_id": "D", "start": 100, "end": 200}, {"doc_id": "D", "start": 120, "end": 200}]
    assert not am.overlaps_gold(vc(100, 500), twice)


def test_token_f1_and_prf():
    assert am.token_f1("thirty days", ["thirty days notice", "other words entirely"]) > 0.7
    assert am.token_f1("zzz", ["abc"]) == 0.0
    assert am.prf({"A", "B"}, {"A", "C"}) == (0.5, 0.5, 0.5)
    assert am.prf(set(), {"A"}) == (0.0, 0.0, 0.0)


def mini():
    """Five questions, one per behaviour."""
    items = [
        (q("correct", "qa", True, spans=[(100, 200, "thirty days notice")]), rec(cits=[vc(120, 180)])),
        (q("wrongclause", "qa", True, spans=[(100, 200, "thirty days notice")]), rec(cits=[vc(500, 600)])),
        (q("missed", "qa", True, spans=[(100, 200, "x")]), rec(model_nf=True)),
        (q("halluc", "unanswerable", False, kind="near_miss"), rec(cits=[vc(5, 50)])),
        (q("refused", "unanswerable", False, kind="absent_clause"), rec(model_nf=True)),
    ]
    return items


def rows(items, layers_on, t=T):
    return [am.score_row(qq, r, ans.decide(r, t, layers_on)) for qq, r in items]


def test_metrics_layers_off():
    a = am.aggregate(rows(mini(), False))
    assert a["hallucination_rate"] == 0.5 and a["n_unanswerable"] == 2
    assert abs(a["correct_answer_rate"] - 1 / 3) < 1e-9
    assert abs(a["unsupported_answer_rate"] - 1 / 3) < 1e-9  # answered, but cites the wrong clause
    assert abs(a["answer_rate_answerable"] - 2 / 3) < 1e-9
    assert a["abstention_recall_by_kind"] == {"absent_clause": 1.0, "near_miss": 0.0}
    assert a["layer_counts"] == {"answered": 3, "model": 2}


def test_layer4_catches_the_wrong_clause_when_p_supports_is_low():
    items = [(qq, r) for qq, r in mini()]
    items[1][1]["citations"][0]["p_supports"] = 0.1  # wrong clause: the verifier says no
    items[3][1]["citations"][0]["p_supports"] = 0.1  # near miss: the verifier says no
    a = am.aggregate(rows(items, True))
    assert a["hallucination_rate"] == 0.0 and a["unsupported_answer_rate"] == 0.0
    assert abs(a["correct_answer_rate"] - 1 / 3) < 1e-9
    assert a["layer_counts"]["L4"] == 2


def test_always_not_found_baseline():
    qs = [x for x, _ in mini()] + [q("f", "filter", True, gold_docs=["A"]),
                                   q("e", "unanswerable", False, kind="empty_filter")]
    a = am.aggregate(am.always_not_found_rows(qs))
    assert a["hallucination_rate"] == 0.0 and a["correct_answer_rate"] == 0.0
    assert a["answer_rate_answerable"] == 0.0 and a["filter"]["empty_filter_correct"] == 1.0
    assert a["layer_counts"] == {"baseline": 7}


def test_filter_metrics():
    cands = [{"doc_id": d, "p_yes_max": p, "chunk": {"chunk_id": d, "section": "", "start": 0, "end": 1}}
             for d, p in (("A", 0.9), ("B", 0.9), ("X", 0.9))]
    r = {"kind": "filter", "abstain_l0": False, "candidates": cands, "seconds": {"total": 2.0}}
    f = am.aggregate([am.score_row(q("f", "filter", True, gold_docs=["A", "B"]), r,
                                   ans.decide(r, {"t_filter": 0.5}, True))])["filter"]
    assert abs(f["precision"] - 2 / 3) < 1e-9 and f["recall"] == 1.0
    assert abs(f["filter_false_positive_docs"] - 1 / 3) < 1e-9
    e = am.aggregate([am.score_row(q("e", "unanswerable", False, kind="empty_filter"), r,
                                   ans.decide(r, {"t_filter": 0.5}, True))])
    # empty_filter has its own line: it is NOT part of the Q&A-path hallucination rate
    assert e["hallucination_rate"] is None and e["hallucination_rate_incl_empty_filter"] == 1.0
    assert e["filter"]["empty_filter_correct"] == 0.0 and e["filter"]["empty_filter_hallucination_rate"] == 1.0
    assert e["filter"]["filter_false_positive_docs"] == 1.0  # every listed contract is wrong


def test_grid_search_picks_what_the_objective_says():
    # Two answerable questions the model gets right (p_supports 0.9 / 0.7) and two unanswerable ones
    # it answers wrongly (p_supports 0.6 / 0.3), with p_not_found uninformative.
    items = [
        (q("a1", "qa", True, spans=[(0, 100, "t")]), rec(cits=[vc(10, 20, 0.9)])),
        (q("a2", "qa", True, spans=[(0, 100, "t")]), rec(cits=[vc(10, 20, 0.7)])),
        (q("u1", "unanswerable", False, kind="near_miss"), rec(cits=[vc(10, 20, 0.6)])),
        (q("u2", "unanswerable", False, kind="near_miss"), rec(cits=[vc(10, 20, 0.3)])),
    ]
    best = am.tune_thresholds(items, t_nf_grid=(1.01,), t_sup_grid=(0.0, 0.5, 0.65, 0.8, 0.95))
    # t_sup=0.65 keeps a1 and a2 (1.0 correct) and blocks both false answers: objective 1.0.
    assert best["t_sup"] == 0.65 and best["qa_objective_val"] == 1.0
    assert best["qa_hallucination_rate_val"] == 0.0
    # 0.8 would lose a2 (objective 0.5); 0.5 would let u1 through (1.0 - 2*0.5 = 0.0).
    only = am.tune_thresholds(items, t_nf_grid=(1.01,), t_sup_grid=(0.0, 0.5, 0.8))
    assert only["t_sup"] == 0.8 and only["qa_objective_val"] == 0.5


def test_grid_search_ties_prefer_lower_hallucination_and_filter_threshold():
    cands = [{"doc_id": d, "p_yes_max": p, "chunk": {"chunk_id": d, "section": "", "start": 0, "end": 1}}
             for d, p in (("A", 0.9), ("X", 0.4))]
    r = {"kind": "filter", "abstain_l0": False, "candidates": cands, "seconds": {"total": 1.0}}
    items = [(q("f", "filter", True, gold_docs=["A"]), r),
             (q("e", "unanswerable", False, kind="empty_filter"), r)]
    best = am.tune_thresholds(items, t_nf_grid=(1.01,), t_sup_grid=(0.0,), t_filter_grid=(0.3, 0.5, 0.95))
    # 0.3 and 0.5 list A (and X) for the empty filter too -> -2; 0.95 lists nothing: F1 0 - 0 = 0 > -1.
    assert best["t_filter"] == 0.95


def test_filter_tuning_works_when_qa_and_filter_records_are_mixed():
    cands = [{"doc_id": "A", "p_yes_max": 0.9, "chunk": {"chunk_id": "A", "section": "", "start": 0, "end": 1}}]
    f = {"kind": "filter", "abstain_l0": False, "candidates": cands, "seconds": {"total": 1.0}}
    items = [(q("a1", "qa", True, spans=[(0, 100, "t")]), rec(cits=[vc(10, 20, 0.9)])),
             (q("f", "filter", True, gold_docs=["A"]), f)]
    best = am.tune_thresholds(items, t_nf_grid=(1.01,), t_sup_grid=(0.5,), t_filter_grid=(0.5, 0.95))
    assert best["t_filter"] == 0.5 and best["t_nf"] == 1.01


def test_grid_ties_prefer_stricter_thresholds():
    # Both questions answered right with p_supports 0.9 and p_not_found 0.1: every t_sup <= 0.8 and every
    # t_nf > 0.1 ties on the objective, and the tie-break picks the strictest of them.
    items = [(q("a1", "qa", True, spans=[(0, 100, "t")]), rec(cits=[vc(10, 20, 0.9)], pnf=0.1)),
             (q("a2", "qa", True, spans=[(0, 100, "t")]), rec(cits=[vc(10, 20, 0.9)], pnf=0.1))]
    best = am.tune_thresholds(items, t_nf_grid=(0.05, 0.2, 0.5), t_sup_grid=(0.0, 0.4, 0.8, 0.95))
    assert best["t_sup"] == 0.8 and best["t_nf"] == 0.2  # highest t_sup that keeps both, lowest t_nf that keeps both


def test_brief_and_filter_routed_rows():
    brief = q("b", "brief", True, spans=[(0, 50, "x")])
    off = ans.decide(rec(cits=[{"doc_id": "D", "verified": False, "p_supports": None}]), T, False)
    r = am.score_row(brief, rec(cits=[{"doc_id": "D", "verified": False, "p_supports": None}]), off)
    assert r["answered"] and r["no_verified_citation"]
    a = am.aggregate([r])
    assert a["answer_rate_brief"] == 1.0 and a["brief_answered_without_verified_citation_rate"] == 1.0
    assert a["correct_answer_rate"] is None  # briefs are not part of the correct / unsupported rates
    # a filter-gold question the router sent down the Q&A path is scored on the docs it cited
    fq = q("f", "filter", True, gold_docs=["D"])
    qa_record = rec(cits=[vc(5, 50, 0.9)])
    row = am.score_row(fq, qa_record, ans.decide(qa_record, T, True))
    assert row["precision"] == 1.0 and row["recall"] == 1.0


def test_empty_candidates_are_labelled_l0_meta_and_citation_validity_uses_the_truncated_list():
    d = ans.decide({"kind": "filter", "abstain_l0": False, "candidates": []}, {"t_filter": 0.5}, True)
    assert d["abstained_by"] == "L0-meta"
    # 7 citations in the model output but only 5 were verified/stored: validity is 2/5, not 2/7
    r = rec(cits=[vc(0, 5)] * 2 + [{"doc_id": "D", "verified": False, "p_supports": None}] * 3)
    r["n_model_citations"] = 7
    row = am.score_row(q("x", "qa", True, spans=[(0, 5, "t")]), r, ans.decide(r, T, False))
    assert (row["n_verified"], row["n_model_citations"]) == (2, 5)
