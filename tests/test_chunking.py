"""Tests for the section-aware chunker (synthetic contracts + the real chunks file if present)."""

import itertools
import json
from pathlib import Path

import pytest

from archive_assistant.chunking import MAX_CHARS, chunk_contract, find_headings


def _labels(text: str) -> list[str]:
    return [label for _, label, _ in find_headings(text)]


def test_heading_positive_examples() -> None:
    assert _labels("1. Definitions\nfoo") == ["1"]
    assert _labels("3.4 Notices. All notices") == ["3.4"]  # first number may start at 1-3
    assert _labels("SECTION 4.2 Term") == ["SECTION 4.2"]
    assert _labels("Section 4 Payment") == ["Section 4"]
    assert _labels("ARTICLE IV\nGeneral") == ["ARTICLE IV"]
    assert _labels("Article 4 Fees") == ["Article 4"]
    assert _labels("   2.1 Grant of License") == ["2.1"]


def test_heading_negative_examples() -> None:
    assert _labels("The price was dated 1.5 million dollars") == []  # not at line start
    assert _labels("1.5 million dollars were paid") == []  # lowercase after number
    assert _labels("(a) the Licensee shall pay") == []  # sub-clause, never a section
    assert _labels("5. up to 150 MB of storage") == []  # list item, lowercase
    assert _labels("Section 4.2 of this Agreement applies") == []  # cross-reference
    assert _labels("2020 was a year") == []


def test_toc_lines_ignored() -> None:
    toc = (
        "Section 2.01 Definitions .... 5\nSection 2.02 Term .... 6\n"
        "ARTICLE II  LICENSE  12\nSection 3.01 Fees .... 14\n"
    )
    assert _labels(toc) == []
    # the real heading after the TOC is still found
    assert _labels(toc + "\n" * 3 + "x" * 600 + "\nSection 2.01 Definitions\nbody") == ["Section 2.01"]


def test_table_row_is_not_a_heading() -> None:
    assert _labels("1. Definitions\nbody\n280 Mb 280 Miscanthus\n") == ["1"]
    # sequential rows count up one by one, so the monotonic rule alone would accept them
    rows = "".join(f"{n}   Mb {n}   Miscanthus\n" for n in range(278, 284))
    assert _labels("1. Definitions\nbody\n" + rows) == ["1"]


def test_numbering_must_be_roughly_monotonic() -> None:
    assert _labels("1. A\nx\n2. B\nx\n3. C\nx\n3.1 D\n") == ["1", "2", "3", "3.1"]
    text = "1. A\nx\n2. B\nx\n3. C\nx\nSection 4 Pay\nx\n16.6.1 Item\n"
    assert _labels(text) == ["1", "2", "3", "Section 4"]  # 16.6.1 is a list item, rejected


def _synthetic() -> str:
    para = "The Licensee shall pay the fees described herein. " * 12  # about 600 chars
    long_section = "Payment. " + " ".join(f"Sentence number {i} is here." for i in range(150))
    return (
        "THIS AGREEMENT is made between A and B. " + "Recital text. " * 30 + "\n\n"
        f"1. Definitions\n{para}\n\n"
        f"2. Term\n{para}\n\n"
        "3. Tiny\nshort.\n\n"
        f"4. Payment\n{long_section}\n\n"
        f"ARTICLE V Misc\n{para}\n"
    )


def test_offsets_round_trip_and_cover_everything() -> None:
    text = _synthetic()
    chunks = chunk_contract("HAL-2000-0001", text)
    assert len(chunks) > 3
    for c in chunks:
        assert text[c["start"] : c["end"]] == c["text"]
        assert 0 < len(c["text"]) <= MAX_CHARS
    # no gaps: first chunk starts at 0, each starts at or before the previous end (overlap ok)
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)
    for prev, cur in itertools.pairwise(chunks):
        assert cur["start"] <= prev["end"]
        assert cur["start"] > prev["start"]


def test_sections_and_ids() -> None:
    chunks = chunk_contract("HAL-2000-0001", _synthetic())
    assert chunks[0]["section"] == "preamble"
    assert chunks[0]["chunk_id"] == "HAL-2000-0001#0000"
    sections = [c["section"] for c in chunks]
    assert "1" in sections and "ARTICLE V" in sections
    # the tiny section 3 is merged into the next one: that chunk starts at "3" but is long,
    # and the long text (sections 3+4) is split into several chunks
    assert sections.count("3") >= 2 and "4" not in sections
    assert len(next(c for c in chunks if c["section"] == "3")["text"]) > 300


def test_text_without_headings_and_empty_text() -> None:
    text = "word " * 1000
    chunks = chunk_contract("X", text)
    assert all(c["section"] == "" for c in chunks)  # no headings: unknown, not "preamble"
    assert all(text[c["start"] : c["end"]] == c["text"] for c in chunks)
    assert chunk_contract("X", "") == []


def test_deterministic() -> None:
    assert chunk_contract("X", _synthetic()) == chunk_contract("X", _synthetic())


CONTRACTS = Path("data/processed/contracts.jsonl")
CHUNKS = Path("data/processed/chunks.jsonl")


@pytest.mark.skipif(not (CONTRACTS.exists() and CHUNKS.exists()), reason="processed data missing")
def test_real_chunks_round_trip() -> None:
    texts = {}
    for line in CONTRACTS.open():
        r = json.loads(line)
        texts[r["doc_id"]] = r["text"]
    last_end: dict[str, int] = {}
    for line in CHUNKS.open():
        c = json.loads(line)
        assert texts[c["doc_id"]][c["start"] : c["end"]] == c["text"]
        assert 0 < len(c["text"]) <= MAX_CHARS
        assert c["start"] <= last_end.get(c["doc_id"], 0)  # no gap since previous chunk
        last_end[c["doc_id"]] = c["end"]
    assert all(last_end[d] == len(t) for d, t in texts.items())
