"""Tests for ingest: spans, metadata, dates, split (synthetic data + real processed files)."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

import pytest

from archive_assistant.ingest import (
    assign_split,
    build_groups,
    build_metadata,
    classify_type,
    drop_exact_duplicates,
    find_near_duplicates,
    load_raw,
    parse_date,
    parse_title,
)


def test_parse_title_and_type() -> None:
    assert parse_title("ACME,INC_03_04_2001-EX-10.1-DISTRIBUTOR AGREEMENT")[0] == "ACMEINC"
    assert parse_title("AcmeInc_20190205_8-K_EX-10.3_1_EX-10.3_Development Agreement")[2] == 2019
    assert parse_title("VAPOTHERM, INC. - Manufacturing and Supply Agreement") == (
        "VAPOTHERMINC", "Manufacturing and Supply Agreement", None)
    assert classify_type("ACME_03_04_2001-EX-10.1-DISTRIBUTOR AGREEMENT") == "Distribution"
    assert classify_type("ADMA BioManufacturing, LLC - Amendment to Supply Agreement") == (
        "Supply/Manufacturing")
    assert classify_type("X_01_01_2000-EX-1-SOMETHING ODD") == "Other"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("March 1, 2010", date(2010, 3, 1)),
        ("1/1/2005", date(2005, 1, 1)),
        ("the 15th day of June, 2012", date(2012, 6, 15)),
        ("17t h day of February 2016", date(2016, 2, 17)),
        ("April. 1st 2019", date(2019, 4, 1)),
        ("this  _____ day of _________, 20___", None),
        ("April __, 2005", None),
        ("February 30, 2010", None),
    ],
)
def test_parse_date(text: str, expected: date | None) -> None:
    assert parse_date(text) == expected


def _fake_records(n: int = 30) -> list[dict]:
    recs = []
    for i in range(n):
        words = [f"w{i}x{j}" for j in range(200)]  # unique text per contract
        recs.append({
            "cuad_title": f"CO{i // 2}_01_0{i % 9 + 1}_20{10 + i % 5}-EX-10-{'LICENSE' if i % 3 else 'SUPPLY'} AGREEMENT",
            "text": " ".join(words),
            "spans": [{"category": "Agreement Date", "start": 0, "end": 3, "text": "w0x"}],
        })
    return recs


def test_metadata_deterministic_and_well_formed() -> None:
    a = build_metadata(_fake_records(), seed=42)
    b = build_metadata(list(reversed(_fake_records())), seed=42)  # file order must not matter
    assert [(r["doc_id"], r["date"], r["owner"], r["department"]) for r in a] == [
        (r["doc_id"], r["date"], r["owner"], r["department"]) for r in b]
    assert len({r["doc_id"] for r in a}) == len(a)
    assert all(re.fullmatch(r"HAL-\d{4}-\d{4}", r["doc_id"]) for r in a)
    assert all(r["doc_id"][4:8] == r["date"][:4] for r in a)


def test_split_deterministic_disjoint_and_group_safe() -> None:
    recs = build_metadata(_fake_records(), seed=42)
    groups = build_groups(recs, find_near_duplicates(recs))
    s1 = assign_split(recs, groups, seed=42, n_test=8, n_val=4)
    s2 = assign_split(recs, groups, seed=42, n_test=8, n_val=4)
    assert s1 == s2
    parts = [set(s1[k]) for k in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set().union(*parts) == {r["doc_id"] for r in recs}
    where = {d: k for k, v in s1.items() for d in v}
    for members in groups.values():
        assert len({where[d] for d in members}) == 1  # same company pairs stay together


def test_near_duplicates_grouped() -> None:
    recs = build_metadata(_fake_records(6), seed=42)
    recs[0]["text"] = " ".join(f"common{j}" for j in range(300))
    recs[5]["text"] = recs[0]["text"] + " small difference"
    pairs = find_near_duplicates(recs)
    assert [(a, b) for a, b, _ in pairs] == [(recs[0]["doc_id"], recs[5]["doc_id"])]


def test_drop_exact_duplicates_keeps_shorter_title() -> None:
    recs = [{"cuad_title": "A(1)", "text": "same"}, {"cuad_title": "A", "text": "same"},
            {"cuad_title": "B", "text": "other"}]
    kept, dropped = drop_exact_duplicates(recs)
    assert [r["cuad_title"] for r in kept] == ["A", "B"]
    assert dropped[0]["dropped"] == "A(1)"


def test_load_raw_spans_round_trip(tmp_path: Path) -> None:
    text = "Agreement dated March 1, 2010 between A and B."
    qa = [{"id": "T__Agreement Date", "answers": [
        {"text": "March 1, 2010", "answer_start": 16}, {"text": "March 1, 2010", "answer_start": 16},
        {"text": "", "answer_start": 0}]}]
    raw = {"data": [{"title": "T", "paragraphs": [{"context": text, "qas": qa}]}]}
    p = tmp_path / "raw.json"
    p.write_text(json.dumps(raw))
    rec = load_raw(p)[0]
    assert len(rec["spans"]) == 1  # duplicate and empty answers removed
    s = rec["spans"][0]
    assert text[s["start"] : s["end"]] == s["text"] and s["category"] == "Agreement Date"


PROCESSED = Path("data/processed")
needs_data = pytest.mark.skipif(
    not (PROCESSED / "split.json").exists(), reason="processed data missing")


def _normalized_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


@needs_data
def test_real_split_is_clean() -> None:
    split = json.loads((PROCESSED / "split.json").read_text())
    contracts = [json.loads(line) for line in (PROCESSED / "contracts.jsonl").open()]
    all_ids = {c["doc_id"] for c in contracts}
    parts = {k: set(split[k]) for k in ("train", "val", "test")}
    assert len(all_ids) == 509
    assert set().union(*parts.values()) == all_ids
    assert sum(len(p) for p in parts.values()) == len(all_ids)  # disjoint
    where = {d: k for k, v in parts.items() for d in v}
    for members in split["groups"].values():
        assert len({where[d] for d in members}) == 1
    hash_split: dict[str, set[str]] = {}
    for c in contracts:
        hash_split.setdefault(_normalized_hash(c["text"]), set()).add(where[c["doc_id"]])
    assert all(len(v) == 1 for v in hash_split.values())
    # companies must not straddle splits either
    comp_split: dict[str, set[str]] = {}
    for c in contracts:
        comp_split.setdefault(c["company"], set()).add(where[c["doc_id"]])
    assert all(len(v) == 1 for v in comp_split.values())


@needs_data
def test_known_template_siblings_share_a_split() -> None:
    """The EMERALD pair (manual group) and template siblings found by the 8-gram method."""
    contracts = [json.loads(line) for line in (PROCESSED / "contracts.jsonl").open()]
    split = json.loads((PROCESSED / "split.json").read_text())
    where = {d: k for k in ("train", "val", "test") for d in split[k]}
    split_of = {c["cuad_title"]: where[c["doc_id"]] for c in contracts}
    pairs = [
        ("NmfSlfIInc_", "PalmerSquareCapitalBdcInc_"),
        ("CerenceInc_", "GarrettMotionInc_"),
        ("EMERALDHEALTHTHERAPEUTICSINC_", "EmeraldHealthBioceuticalsInc_"),
    ]
    for p1, p2 in pairs:
        a = {v for t, v in split_of.items() if t.startswith(p1)}
        b = {v for t, v in split_of.items() if t.startswith(p2)}
        assert len(a | b) == 1, (p1, p2, a, b)


@needs_data
def test_real_spans_round_trip() -> None:
    texts = {}
    for line in (PROCESSED / "contracts.jsonl").open():
        r = json.loads(line)
        texts[r["doc_id"]] = r["text"]
    seen = set()
    for line in (PROCESSED / "spans.jsonl").open():
        s = json.loads(line)
        assert texts[s["doc_id"]][s["start"] : s["end"]] == s["text"]
        key = (s["doc_id"], s["category"], s["start"], s["end"])
        assert key not in seen
        seen.add(key)
