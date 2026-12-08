"""Tests for the eval question sets: gold correctness, split hygiene, determinism."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from archive_assistant.eval_questions import (
    ASKABLE,
    CAP_PER_DOC,
    EXTRA_ASKABLE,
    GUARD,
    INVENTED_COUNTERPARTIES,
    MIN_SLICE_DOCS,
    NEAR_MISS,
    OFF_TOPIC,
    OUTSIDE_CUAD,
    SLICE_REUSE_MAX,
    TYPE_PHRASE,
    build_all,
    filter_gold,
    filter_matches,
    has_span,
    load_data,
    read_jsonl,
    squash,
)
from archive_assistant.ingest import PROCESSED

SPLITS = ("test", "val")


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def built():
    return build_all()


@pytest.fixture(scope="module")
def texts():
    return {c["doc_id"]: c["text"] for c in read_jsonl(PROCESSED / "contracts.jsonl")}


def test_gold_spans_round_trip(built, texts):
    for split in SPLITS:
        for q in built[split][0]:
            for s in q["gold_spans"]:
                assert texts[s["doc_id"]][s["start"] : s["end"]] == s["text"], q["qid"]


def test_doc_ids_in_right_split(built, data):
    for split in SPLITS:
        allowed = set(data["split"][split])
        other = set(data["split"]["test" if split == "val" else "val"]) | set(data["split"]["train"])
        for q in built[split][0]:
            ids = set(q["gold_doc_ids"]) | {s["doc_id"] for s in q["gold_spans"]}
            if q["doc_id"]:
                ids.add(q["doc_id"])
            assert ids <= allowed, q["qid"]
            assert not ids & other


def test_counts_and_types(built):
    for split in SPLITS:
        rows = built[split][0]
        assert len({q["qid"] for q in rows}) == len(rows)
        assert Counter(q["type"] for q in rows).keys() == {"qa", "unanswerable", "obligations", "filter", "brief"}
        assert all(q["synthetic_paraphrase"] is False for q in rows)


def test_unanswerable_have_no_span(built, data):
    n = 0
    for split in SPLITS:
        for q in built[split][0]:
            if q["unanswerable_kind"] in ("absent_clause", "near_miss"):
                n += 1
                # the keyword guard: no tell-tale phrase for the asked category in the contract text
                assert not GUARD[q["category"]].search(data["squashed"][q["doc_id"]]), q["qid"]
                assert not has_span(data["spans"], q["doc_id"], q["category"]), q["qid"]
                assert q["answerable"] is False and not q["gold_spans"]
    assert n > 0


def test_answerable_questions_have_spans(built):
    for split in SPLITS:
        for q in built[split][0]:
            if q["type"] in ("qa", "obligations"):
                assert q["gold_spans"] and all(s["category"] == q["category"] for s in q["gold_spans"])


def test_outside_cuad_flagged(built):
    outside = [q for q in built["test"][0] if q["unanswerable_kind"] == "outside_taxonomy"]
    assert len(outside) == 2
    assert all(q["note"] == "outside CUAD taxonomy, assumed absent" for q in outside)


def test_filter_gold_recomputed(built, data):
    for split in SPLITS:
        docs = sorted(data["split"][split])
        for q in built[split][0]:
            if q["type"] != "filter":
                continue
            gold = filter_gold(docs, data["meta"], data["spans"], q["category"], q["filters"] or {})
            assert q["gold_doc_ids"] == gold, q["qid"]
            assert 2 <= len(gold) <= 25
            # independent recomputation of the metadata part for date filters
            f = q["filters"] or {}
            for d in gold:
                assert has_span(data["spans"], d, q["category"])
                if "date_before" in f:
                    assert data["meta"][d]["date"] < f["date_before"]
                if "department" in f:
                    assert data["meta"][d]["department"] == f["department"]


def test_company_refs_name_unique_counterparty_in_text(built, data):
    n = 0
    for split in SPLITS:
        docs = data["split"][split]
        for q in built[split][0]:
            if q["doc_ref_style"] == "company" and q["doc_id"]:
                n += 1
                name = data["meta"][q["doc_id"]]["counterparty"]
                assert name and f"our agreement with {name}" in q["question"], q["qid"]
                assert squash(name) in squash(data["texts"][q["doc_id"]]), q["qid"]
                for o in docs:
                    if o != q["doc_id"]:
                        assert squash(name) not in " | ".join(squash(p) for p in data["meta"][o]["parties"])
            elif q["doc_ref_style"] == "doc_id" and q["doc_id"]:
                assert q["doc_id"] in q["question"]
    assert n > 0


def test_categories_are_askable_or_obligation(built):
    ok = set(ASKABLE) | set(EXTRA_ASKABLE) | {"Expiration Date", "Renewal Term", "Notice Period To Terminate Renewal", None}
    for split in SPLITS:
        assert {q["category"] for q in built[split][0]} <= ok


def test_deterministic():
    a, b = build_all(), build_all()
    assert a == b


KINDS = {"absent_clause", "outside_taxonomy", "near_miss", "unknown_contract", "empty_filter", "off_topic"}


def digest(rows):
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()


def kind_rows(built, split, kind):
    return [q for q in built[split][0] if q["unanswerable_kind"] == kind]


def test_every_unanswerable_has_a_kind(built):
    for split in SPLITS:
        for q in built[split][0]:
            assert (q["unanswerable_kind"] in KINDS) == (q["type"] == "unanswerable"), q["qid"]
        assert {q["unanswerable_kind"] for q in built[split][0]} >= KINDS


def test_near_miss_related_present_asked_absent(built, data):
    for split in SPLITS:
        rows = kind_rows(built, split, "near_miss")
        assert rows
        for q in rows:
            assert not has_span(data["spans"], q["doc_id"], q["category"]), q["qid"]
            assert q["related_present_category"] in NEAR_MISS[q["category"]]
            assert has_span(data["spans"], q["doc_id"], q["related_present_category"]), q["qid"]


def test_unknown_contract_does_not_exist_anywhere(built, data):
    all_text = " ".join(data["squashed"].values())
    years = {int(d[4:8]) for d in data["meta"]}
    types = set(TYPE_PHRASE.values())
    for split in SPLITS:
        split_text = " ".join(data["squashed"][d] for d in data["split"][split])
        rows = kind_rows(built, split, "unknown_contract")
        assert {q["doc_ref_style"] for q in rows} == {"doc_id", "company"}
        for q in rows:
            assert q["doc_id"] is None
            if q["doc_ref_style"] == "doc_id":
                m = re.search(r"(HAL-(\d{4})-\d{4}) \(our ([^)]+)\)", q["question"])
                assert m, q["qid"]  # same "(our <type>)" suffix as real references
                assert m[1] not in data["meta"] and m[3] in types
                assert min(years) <= int(m[2]) <= max(years)
            else:
                assert "our agreement with " in q["question"], q["qid"]
                invented = [n for n in INVENTED_COUNTERPARTIES if n in q["question"]]
                if invented:
                    assert squash(invented[0]) not in all_text, q["qid"]  # absent from every contract
                else:  # real counterparty of a contract in another split
                    other = [m["counterparty"] for d, m in data["meta"].items()
                             if m["counterparty"] and m["counterparty"] in q["question"]
                             and d not in data["split"][split]]
                    assert other, q["qid"]
                    assert squash(max(other, key=len)) not in split_text, q["qid"]  # not in this archive
        names = sum(any(n in q["question"] for n in INVENTED_COUNTERPARTIES) for q in rows)
        assert names >= 1


def test_per_doc_cap_across_all_kinds(built):
    for split in SPLITS:
        per_doc = Counter(q["doc_id"] for q in built[split][0] if q["doc_id"])
        assert max(per_doc.values()) <= CAP_PER_DOC


def test_outside_taxonomy_topic_words_absent(built, data):
    for split in SPLITS:
        for q in kind_rows(built, split, "outside_taxonomy"):
            topic = next(rx for t, rx in OUTSIDE_CUAD if t.split("{ref}")[0] in q["question"])
            assert not re.search(topic, data["squashed"][q["doc_id"]]), q["qid"]


def test_off_topic_from_pool(built):
    assert len(OFF_TOPIC) >= 10
    for split in SPLITS:
        qs = [q["question"] for q in kind_rows(built, split, "off_topic")]
        assert len(set(qs)) == len(qs) and set(qs) <= set(OFF_TOPIC)


def test_empty_filter_gold_really_empty(built, data):
    for split in SPLITS:
        docs = sorted(data["split"][split])
        rows = kind_rows(built, split, "empty_filter")
        assert rows
        for q in rows:
            assert q["gold_doc_ids"] == [] and q["category"] in ASKABLE and q["filters"]
            assert filter_gold(docs, data["meta"], data["spans"], q["category"], q["filters"]) == []
            slice_size = sum(filter_matches(data["meta"][d], q["filters"]) for d in docs)
            assert slice_size >= MIN_SLICE_DOCS, q["qid"]
        slices = Counter(json.dumps(q["filters"], sort_keys=True) for q in rows)
        assert len(slices) >= (3 if split == "test" else 2) and max(slices.values()) <= SLICE_REUSE_MAX
        values = {v for q in rows for k, v in q["filters"].items() if k in ("department", "contract_type")}
        assert len(values) >= 2


def test_off_topic_has_no_doc_or_category(built):
    for split in SPLITS:
        for q in kind_rows(built, split, "off_topic"):
            assert q["doc_id"] is None and q["category"] is None


def test_questions_match_pinned_baseline(built):
    """Pins the CURRENT question set. A change in the questions must be deliberate: regenerate the
    fixture (see data/eval/README.md) in the same change that alters the generator."""
    base = json.loads((Path(__file__).parent / "fixtures" / "eval_baseline.json").read_text())["splits"]
    for split in SPLITS:
        rows = built[split][0]
        assert len(rows) == base[split]["n"], split
        assert digest(rows) == base[split]["sha256"], split
