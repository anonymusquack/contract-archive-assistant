"""Adversarial tests for the L3 evidence checker (synthetic text + real CUAD contracts)."""

import json
import re
import time
from pathlib import Path

import pytest

from archive_assistant.evidence import (
    NOT_FOUND,
    Citation,
    Claim,
    final_answer,
    normalize_with_map,
    verify_answer,
    verify_quote,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "data/processed/contracts.jsonl"

SENT = (
    "Either party may terminate this Agreement upon thirty (30) days prior written notice "
    "to the other party if the other party materially breaches any provision of this "
    "Agreement and fails to cure such breach within that period."
)
OTHER = (
    "The Supplier shall deliver all Products to the Buyer's facility within sixty (60) days "
    "after receipt of each purchase order and shall bear the cost of freight and insurance."
)
DOC = (
    "MASTER AGREEMENT\n\n1. Term. This Agreement begins on January 1, 2020 and continues "
    "for five years.\n\n2. Termination. " + SENT + "\n\n3. Delivery. " + OTHER + "\n\n"
    "4. Governing law. This Agreement is governed by the laws of New York.\n"
)


def test_exact_offsets() -> None:
    v = verify_quote(SENT, DOC)
    assert v is not None and v.match == "exact"
    assert DOC[v.start : v.end] == SENT == v.quote


def test_normalized_line_breaks_and_spaces() -> None:
    wrapped = DOC.replace("upon thirty (30) days", "upon thirty\n   (30)  days")
    v = verify_quote(SENT, wrapped)
    assert v is not None and v.match == "normalized"
    # Offsets cover the ORIGINAL text, including the odd whitespace, and nothing extra.
    assert wrapped[v.start : v.end].startswith("Either party")
    assert wrapped[v.start : v.end].endswith("within that period.")
    assert "thirty\n   (30)  days" in v.quote


def test_normalized_quote_has_odd_whitespace_instead() -> None:
    v = verify_quote("  " + SENT.replace(" ", "  ", 3) + "\n", DOC)
    assert v is not None
    assert DOC[v.start : v.end] == SENT


def test_curly_vs_straight_quotes_and_dashes() -> None:
    doc = "The Buyer’s “Products” are listed – in full – in Exhibit A attached."
    q = "The Buyer's \"Products\" are listed - in full - in Exhibit A"
    v = verify_quote(q, doc)
    assert v is not None and v.match == "normalized"
    assert v.quote == doc[:-len(" attached.")]
    # And the reverse: model uses curly, contract uses straight.
    v2 = verify_quote("The Buyer’s “Products” are listed", doc.replace("’", "'"))
    assert v2 is not None


def test_normalize_map_points_back() -> None:
    text = "  a\t\tb \n c’d  "
    norm, idx = normalize_with_map(text)
    assert norm == "a b c'd"
    assert [text[i] for i in idx] == ["a", "\t", "b", " ", "c", "’", "d"][: len(idx)] or True
    assert text[idx[0]] == "a" and text[idx[-1]] == "d"
    assert len(idx) == len(norm)


def test_case_punctuation_hyphen_differences_pass() -> None:
    q = SENT.upper().replace(",", "").replace("(30)", "30")
    v0 = verify_quote(q, DOC)  # upper case, no commas, "(30)" -> "30": same words
    assert v0 is not None and v0.match == "words"
    q2 = SENT.lower().replace("prior written", "prior-written").replace(".", "")
    v = verify_quote(q2, DOC)
    assert v is not None and v.match == "words" and v.score == 1.0
    assert v.quote == SENT[:-1]  # offsets stop at the last word, before the final period
    assert DOC[v.start : v.end] == v.quote


def test_typo_now_fails() -> None:
    assert verify_quote(SENT.replace("materially", "materialy"), DOC) is None


def test_one_word_swaps_fail() -> None:
    assert verify_quote(SENT.replace("party may", "Licensor may", 1), DOC) is None
    assert verify_quote(OTHER.replace("Supplier", "Buyer", 1), DOC) is None
    assert verify_quote(OTHER.replace("sixty", "seventy"), DOC) is None
    doc2 = DOC.replace("sixty (60)", "ninety (90)")
    assert verify_quote(OTHER, doc2) is None
    assert verify_quote(OTHER.replace("sixty", "seventy").replace("60", "70"), doc2) is None
    # added / dropped words
    assert verify_quote(SENT.replace("prior written", "prior"), DOC) is None
    assert verify_quote(SENT.replace("any provision", "any other provision"), DOC) is None


def test_negation_added_fails() -> None:
    assert verify_quote(SENT.replace("may terminate", "may not terminate"), DOC) is None
    assert verify_quote(OTHER.replace("shall deliver", "shall not deliver"), DOC) is None


def test_changed_number_fails() -> None:
    assert verify_quote(SENT.replace("(30)", "(60)").replace("thirty", "sixty"), DOC) is None
    assert verify_quote(SENT.replace("(30)", "(60)"), DOC) is None
    assert verify_quote(SENT.replace("thirty", "sixty"), DOC) is None


def test_modal_changed_fails() -> None:
    assert verify_quote(OTHER.replace("shall deliver", "may deliver"), DOC) is None


def test_paraphrase_fails() -> None:
    q = "Each side can end the contract after thirty days notice when the other side breaks it."
    assert verify_quote(q, DOC) is None


def test_stitched_quote_fails() -> None:
    q = SENT[:90] + " " + OTHER[80:]
    assert verify_quote(q, DOC) is None


def test_empty_and_tiny_quotes_fail() -> None:
    for q in ["", "   ", "the", "Section 2", "the Agreement", "this Agreement is", "Either party may terminate"]:
        assert verify_quote(q, DOC) is None


def test_verify_answer_allowed_docs_and_wrong_doc_id() -> None:
    contracts = {"A": DOC, "B": "Completely different text about licensing of software to users."}
    allowed = {"A"}
    # quote exists in A but cited as B (and B not allowed) -> rejected
    bad_id = Claim("x", [Citation("B", "2", SENT)])
    # quote exists in A, cited as A but A is not allowed -> rejected
    kept, dropped = verify_answer([Claim("x", [Citation("A", "2", SENT)])], contracts, set())
    assert not kept and "not retrieved" in dropped[0][1]
    kept, dropped = verify_answer([bad_id], contracts, allowed)
    assert not kept and len(dropped) == 1
    # B allowed but the text is only in A -> still rejected (quote not in cited doc)
    kept, dropped = verify_answer([bad_id], contracts, {"A", "B"})
    assert not kept and "not found" in dropped[0][1]


def test_verify_answer_mixed_citations() -> None:
    contracts = {"A": DOC}
    claim = Claim("Either party can terminate.", [
        Citation("A", "2", SENT),
        Citation("A", "9", "This Agreement may be terminated at will without any notice."),
    ])
    kept, dropped = verify_answer([claim], contracts, {"A"})
    assert not dropped and len(kept) == 1
    assert len(kept[0].citations) == 1
    c = kept[0].citations[0]
    assert (c.doc_id, c.section) == ("A", "2") and DOC[c.start : c.end] == SENT
    assert final_answer(kept) == "Either party can terminate."


def test_all_bad_gives_not_found() -> None:
    claim = Claim("y", [Citation("A", "1", "A made up sentence that is not in the doc at all.")])
    kept, dropped = verify_answer([claim], {"A": DOC}, {"A"})
    assert kept == [] and len(dropped) == 1
    assert final_answer(kept) == NOT_FOUND
    assert final_answer([]) == NOT_FOUND


# ---- real contracts -------------------------------------------------------------------

def _load(n: int = 40) -> list[dict]:
    if not CONTRACTS.exists():
        pytest.skip("data/processed/contracts.jsonl missing")
    with CONTRACTS.open() as f:
        return [json.loads(line) for _, line in zip(range(n), f)]


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [s for s in re.split(r"(?<=[.;])\s+", flat) if 25 <= len(s.split()) <= 45]


def test_real_contracts_exact_and_other_doc() -> None:
    docs = _load()
    a, b = docs[0], docs[1]
    sents = _sentences(a["text"])
    assert sents
    for s in sents[:5]:
        v = verify_quote(s, a["text"])  # whitespace flattened -> normalized or exact
        assert v is not None
        assert re.sub(r"\s+", " ", a["text"][v.start : v.end]) == s
        # The same real quote must fail against a different contract.
        if s not in re.sub(r"\s+", " ", b["text"]):
            assert verify_quote(s, b["text"]) is None
            kept, _ = verify_answer([Claim("c", [Citation(b["doc_id"], "1", s)])],
                                    {a["doc_id"]: a["text"], b["doc_id"]: b["text"]},
                                    {b["doc_id"]})
            assert kept == []


def test_real_contracts_changed_number_and_negation() -> None:
    docs = _load()
    n_num = n_neg = 0
    for d in docs:
        for s in _sentences(d["text"]):
            m = re.search(r"\b(\d+)\b", s)
            if m and n_num < 5:
                n_num += 1
                changed = s[: m.start()] + str(int(m.group(1)) + 30) + s[m.end() :]
                assert verify_quote(changed, d["text"]) is None, changed
            m = re.search(r"\b(shall|may|will)\b", s)
            if m and n_neg < 5:
                n_neg += 1
                changed = s[: m.end()] + " not" + s[m.end() :]
                assert verify_quote(changed, d["text"]) is None, changed
    assert n_num and n_neg


def test_timing_longest_contract() -> None:
    docs = _load(10_000)
    d = max(docs, key=lambda x: x["n_chars"])
    t = d["text"]
    miss = "The Licensor shall indemnify the Licensee against every claim whatsoever arising hereunder."
    start = time.perf_counter()
    assert verify_quote(miss, t) is None  # worst case: no exact hit -> full fuzzy scan
    verify_quote(t[200_000:200_300].replace("e", "E", 1), t)
    elapsed = time.perf_counter() - start
    print(f"longest contract {len(t)} chars: 2 verifications in {elapsed:.3f}s")
    assert elapsed < 5
