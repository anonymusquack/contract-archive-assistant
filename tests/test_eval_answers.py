"""Tests for scripts/eval_answers.py: resume repair, eligibility, filter questions, and `score` end to end.

Everything runs without a model: records are synthetic and the model/search calls are stubbed.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from archive_assistant import answer as ans
from archive_assistant import index as ix
from archive_assistant.router import Route

_spec = importlib.util.spec_from_file_location("eval_answers", Path("scripts/eval_answers.py"))
assert _spec and _spec.loader
ea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)


# ---------------------------------------------------------------- resume robustness

def test_read_records_drops_a_truncated_last_line_and_repairs_the_file(tmp_path):
    p = tmp_path / "raw.jsonl"
    full = json.dumps({"qid": "a"}) + "\n" + json.dumps({"qid": "b"}) + "\n"
    p.write_text(full + json.dumps({"qid": "c", "x": "long long"})[:12])  # disconnect mid-write
    assert [r["qid"] for r in ea.read_records(p)] == ["a", "b"]  # read-only: file untouched
    assert p.read_text().endswith(json.dumps({"qid": "c", "x": "long long"})[:12])
    assert [r["qid"] for r in ea.read_records(p, repair=True)] == ["a", "b"]
    assert p.read_text() == full  # repaired: appending now starts on a clean line


def test_complete_line_without_json_or_without_newline_is_dropped(tmp_path):
    p = tmp_path / "raw.jsonl"
    p.write_text('{"qid": "a"}\nnot json\n{"qid": "b"}')  # last line parses but has no newline: torn write
    assert [r["qid"] for r in ea.read_records(p, repair=True)] == ["a"]
    assert ea.read_records(tmp_path / "missing.jsonl") == []


# ---------------------------------------------------------------- eligibility

def test_eligible_configs():
    one = Route("qa", {"D"})
    many = Route("qa", {"D", "E"})
    whole = Route("qa", None)
    filt = Route("filter", None)
    off = Route("off_topic", None)
    assert [ea.eligible("A", r) for r in (one, many, whole, filt, off)] == [True, False, False, False, True]
    assert [ea.eligible("B", r) for r in (one, many, whole, filt, off)] == [True, True, True, False, True]
    assert all(ea.eligible("C", r) for r in (one, many, whole, filt, off))


# ---------------------------------------------------------------- filter questions with a stub model

def test_filter_question_with_tiny_archive_and_stub_model(monkeypatch):
    def hit(doc, i):
        return ix.Hit(f"{doc}#{i}", doc, str(i), i * 10, i * 10 + 10, f"text-{doc}-{i}")

    monkeypatch.setattr(ans.ix, "search", lambda archive, q, doc_ids, k, candidates: SimpleNamespace(
        hybrid=[hit(next(iter(doc_ids)), i) for i in range(5)]))  # more than FILTER_TOP_CHUNKS
    yes = {"text-A-0": 0.2, "text-A-1": 0.9, "text-A-2": 0.1, "text-B-0": 0.1, "text-B-1": 0.05, "text-B-2": 0.3}
    monkeypatch.setattr(ans, "yes_probability",
                        lambda lm, prompt: next(p for t, p in yes.items() if t in prompt))
    meta = {d: {"department": dep, "contract_type": "License", "date": "2010-01-01"}
            for d, dep in (("A", "Sales"), ("B", "Sales"), ("C", "Legal"))}
    archive = SimpleNamespace(doc_ids={"A", "B", "C"})
    rec = ans.filter_question("Which contracts have X?", Route("filter", None, {"department": "Sales"}),
                              archive, None, meta)  # type: ignore[arg-type]
    assert rec["n_candidates"] == 2 and [c["doc_id"] for c in rec["candidates"]] == ["A", "B"]
    a = rec["candidates"][0]
    assert len(a["p_yes"]) == ans.FILTER_TOP_CHUNKS and a["p_yes_max"] == 0.9
    assert a["chunk"] == {"chunk_id": "A#1", "section": "1", "start": 10, "end": 20}  # best chunk = the citation
    assert ans.decide({**rec, "abstain_l0": False}, {"t_filter": 0.5}, True)["doc_ids"] == ["A"]
    none = ans.filter_question("q", Route("filter", None, {"department": "R&D"}), archive, None, meta)  # type: ignore[arg-type]
    assert none["candidates"] == [] and ans.decide({**none, "abstain_l0": False}, {}, True)["abstained_by"] == "L0-meta"


# ---------------------------------------------------------------- score end to end on a val-only directory

def synthetic_records(split: str) -> list[dict]:
    """One record per eligible question for config C: the model abstains on everything."""
    _, questions, routes = ea.load_meta_questions(split)
    out = []
    for q in questions:
        r = routes[q["qid"]]
        base = {"split": split, "config": "C", "qid": q["qid"], "question": q["question"], "route_kind": r.kind,
                "model": "stub", "dtype": "fp32", "device": "cpu", "device_name": "cpu",
                "abstain_l0": r.abstain, "seconds": {"total": 0.1}}
        if r.abstain:
            out.append(base)
        elif r.kind == "filter":
            out.append({**base, "kind": "filter", "n_candidates": 0, "candidates": []})
        else:
            out.append({**base, "raw_text": "{}", "answer": "not_found", "model_not_found": True,
                        "parse_error": False, "parse_lenient": False, "p_not_found": 0.9, "citations": [],
                        "n_model_citations": 0})
    return out


def test_score_on_a_val_only_dir(tmp_path):
    raw = tmp_path / "phase4"
    raw.mkdir()
    records = synthetic_records("val")
    (raw / "raw_val_C.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    args = argparse.Namespace(results_dir=str(tmp_path), config_out=str(tmp_path / "answer.yaml"),
                              allow_partial=False)
    ea.score(args)
    out = json.loads((tmp_path / "phase4_answers_val.json").read_text())
    assert not (tmp_path / "phase4_answers_test.json").exists()  # no test records: nothing scored for test
    cell = out["configs"]["C"]["layers_on"]
    assert cell["hallucination_rate"] == 0.0 and cell["correct_answer_rate"] == 0.0
    assert "L0-meta" in cell["layer_counts"] or "L0" in cell["layer_counts"]
    assert out["common_subset"]["n_questions"] == cell["n"]
    assert "Headline: common subset" in (tmp_path / "phase4_answers.md").read_text()
    assert "t_nf" in (tmp_path / "answer.yaml").read_text()


def test_score_aborts_on_missing_records_unless_allowed(tmp_path):
    raw = tmp_path / "phase4"
    raw.mkdir()
    records = synthetic_records("val")[:-1]  # one question missing
    (raw / "raw_val_C.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    args = argparse.Namespace(results_dir=str(tmp_path), config_out=str(tmp_path / "answer.yaml"),
                              allow_partial=False)
    with pytest.raises(SystemExit, match="1 missing"):
        ea.score(args)
    args.allow_partial = True
    ea.score(args)
    assert (tmp_path / "phase4_answers_val.json").exists()


def test_test_config_without_val_thresholds_is_skipped_not_a_keyerror(tmp_path):
    (tmp_path / "phase4").mkdir()
    for split in ("val", "test"):
        cfg = "C" if split == "val" else "B"  # test has a config val never ran
        recs = [r for r in synthetic_records(split) if cfg != "B" or r["route_kind"] != "filter"]
        for r in recs:
            r["config"] = cfg
        (tmp_path / "phase4" / f"raw_{split}_{cfg}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    args = argparse.Namespace(results_dir=str(tmp_path), config_out=str(tmp_path / "answer.yaml"),
                              allow_partial=True)
    ea.score(args)
    assert not (tmp_path / "phase4_answers_test.json").exists()
