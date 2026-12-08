"""Section-aware chunker: cuts one contract into ~1,500-character chunks with exact offsets.

Pipeline position: ingest.py loads contracts, then calls `chunk_contract` for each one and
writes data/processed/chunks.jsonl. The retriever (BM25 + embeddings + reranker) indexes these
chunks, and the evidence checker later verifies quotes against `contract_text[start:end]`.

Key invariant: `contract_text[chunk["start"]:chunk["end"]] == chunk["text"]`. We never
normalize whitespace, because the evidence checker needs exact character offsets.
"""

import re
from typing import Any

# Why 1,500 / 2,000: bge-small and bge-reranker accept 512 tokens (about 2,000 chars of
# English), and the reranker input also contains the question, so we aim below the limit.
TARGET_CHARS = 1500
MAX_CHARS = 2000
# Sections shorter than this (often a bare heading or a TOC line) are merged into the next one;
# a chunk with so little text is a poor retrieval unit.
MIN_SECTION_CHARS = 300
# Overlap only when a section is split in the middle, so a sentence on the cut is seen twice.
OVERLAP_CHARS = 200

# Headings must start a line (after at most a few spaces). CUAD text comes from PDFs, so
# many headings sit inside long lines and are missed; that is a known limitation.
_LEAD = r"^[ \t]{0,8}"
# "ARTICLE IV", "Article 4".
ARTICLE_RE = re.compile(_LEAD + r"(?P<label>(?:ARTICLE|Article)[ \t]+(?:[IVXLC]{1,6}|\d{1,2}))\b(?P<rest>[^\n]*)", re.MULTILINE)
# "SECTION 4.2", "Section 4". The lookahead drops cross-references that happen to start a
# line, e.g. "Section 4.2 of this Agreement shall apply".
SECTION_RE = re.compile(
    _LEAD
    + r"(?P<label>(?:SECTION|Section)[ \t]+\d{1,3}(?:\.\d{1,3}){0,3}+)\b\.?"
    + r"(?![ \t]+(?:of|above|below|hereof|hereto|and|or|shall|is|to|are|will|may)\b)(?P<rest>[^\n]*)",
    re.MULTILINE,
)
# "1. Definitions", "1.1 Term", "12.3.4 Notices". The capital letter after the number
# rejects "1.5 million" and list items like "5. up to 150 MB". "(a)" never matches (sub-clause).
NUMBER_RE = re.compile(_LEAD + r"(?P<label>\d{1,3}(?:\.\d{1,3}){0,4})\.?[ \t]+(?=[A-Z])(?P<rest>[^\n]*)", re.MULTILINE)
HEADING_RES = (ARTICLE_RE, SECTION_RE, NUMBER_RE)

# A table-of-contents line: heading-ish start, then whitespace and a 1-3 digit page number at the
# end of the line ("Section 2.01 Definitions .... 5", "ARTICLE II  LICENSE  12").
TOC_LINE_RE = re.compile(
    _LEAD + r"(?:ARTICLE|Article|SECTION|Section|\d{1,3}(?:\.\d{1,3}){0,4}\.?)[ \t]+[^\n]*?(?:[ \t]|\.{2,})\d{1,3}[ \t]*$",
    re.MULTILINE,
)
# Three such lines within this many characters means we are inside a TOC, not real sections.
TOC_WINDOW = 400
TOC_MIN_LINES = 3
# A plain numbered heading may jump ahead by at most this much over the previous one (1, 2, 4 ok).
MAX_NUMBER_JUMP = 3
# Top-level numbers above this are table row / line / page numbers ("279 Mb 279 Miscanthus"),
# which count up one by one and so would pass the monotonic check. Real contracts rarely exceed it.
MAX_TOP_LEVEL = 99
# The FIRST plain numbered heading may be any number up to this. Why: PDF text often loses the
# early headings (cover page, "1." merged into a line), so detected numbering can start at 6 or 8;
# demanding it start at 1-3 threw away every heading in ~50 contracts.
MAX_FIRST_NUMBER = 20

TITLE_MAX = 80


def _clean_title(rest: str) -> str:
    title = rest.strip().lstrip(".-:) \t").strip()
    if len(title) > TITLE_MAX:
        title = title[:TITLE_MAX].rsplit(" ", 1)[0]
    return title


def _toc_regions(text: str) -> list[tuple[int, int]]:
    """Character ranges that look like a table of contents (many headings ending in page numbers).

    Why: a TOC lists every heading once, so without this each TOC line would become a fake
    section (and its page numbers would confuse the numbering check below).
    """
    lines = list(TOC_LINE_RE.finditer(text))
    regions: list[tuple[int, int]] = []
    for i in range(len(lines) - TOC_MIN_LINES + 1):
        first, last = lines[i], lines[i + TOC_MIN_LINES - 1]
        if last.start() - first.start() < TOC_WINDOW:
            # Merge with the previous region when close: ARTICLE lines in a TOC often have no page
            # number, so they sit in the gaps between page-numbered lines and must be covered too.
            if regions and first.start() - regions[-1][1] < TOC_WINDOW:
                regions[-1] = (regions[-1][0], last.end())
            else:
                regions.append((first.start(), last.end()))
    return regions


def find_headings(text: str) -> list[tuple[int, str, str]]:
    """Return (offset, label, title) for every heading, sorted by offset."""
    found: dict[int, tuple[str, str]] = {}
    plain: set[int] = set()  # offsets of plain "12." / "12.3" headings (the false-positive prone kind)
    for regex in HEADING_RES:
        for m in regex.finditer(text):
            # setdefault: if two regexes hit the same spot, the first one (ARTICLE) wins.
            if m.start("label") not in found:
                found[m.start("label")] = (m.group("label"), _clean_title(m.group("rest")))
                if regex is NUMBER_RE:
                    plain.add(m.start("label"))

    toc = _toc_regions(text)
    result: list[tuple[int, str, str]] = []
    prev_top = 0
    for off, (label, title) in sorted(found.items()):
        if any(a <= off < b for a, b in toc):
            continue
        if off in plain:
            # Real contracts number sections 1, 2, 3...; table rows ("280 Mb"), list restarts
            # ("1." after section 12) and stray numbers break that order, so we reject them.
            top = int(label.split(".")[0])
            max_allowed = MAX_FIRST_NUMBER if prev_top == 0 else prev_top + MAX_NUMBER_JUMP
            if top > MAX_TOP_LEVEL or not prev_top <= top <= max_allowed:
                continue
            prev_top = top
        result.append((off, label, title))
    return result


def _split_long(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split text[start:end] into pieces of at most MAX_CHARS, cutting at the best boundary."""
    pieces: list[tuple[int, int]] = []
    para = re.compile(r"\n[ \t]*\n\s*")
    sentence = re.compile(r"(?<=[.!?;])\s+")
    space = re.compile(r"\s+")
    while end - start > MAX_CHARS:
        lo, hi = start + TARGET_CHARS // 2, start + TARGET_CHARS
        cut = None
        # Prefer a paragraph break, then a sentence end, then any whitespace, then a hard cut.
        # Cutting at natural boundaries keeps a clause intact inside one chunk.
        for regex, low in ((para, lo), (sentence, lo), (space, start + MIN_SECTION_CHARS)):
            ms = [m for m in regex.finditer(text, low, hi)]
            if ms:
                cut = ms[-1].end()
                break
        if cut is None:
            cut = hi
        pieces.append((start, cut))
        # Step back OVERLAP_CHARS, then forward to a word start so we do not begin mid-word.
        m = space.search(text, cut - OVERLAP_CHARS, cut)
        start = m.end() if m else cut
    pieces.append((start, end))
    return pieces


def chunk_contract(doc_id: str, text: str) -> list[dict[str, Any]]:
    """Cut one contract into chunks. Every chunk satisfies text[start:end] == chunk text."""
    if not text:
        return []
    heads = find_headings(text)
    # Section = (start, end, label, title); sections tile the text with no gaps.
    bounds = [h[0] for h in heads] + [len(text)]
    sections: list[tuple[int, int, str, str]] = []
    # "preamble" means only: text before the first detected heading. Text whose section cannot be
    # determined (a contract with no headings at all) gets "". Citation display falls back to
    # "chars start-end" when the section is empty.
    if not heads:
        sections.append((0, len(text), "", ""))
    elif heads[0][0] > 0:
        sections.append((0, bounds[0], "preamble", ""))
    for i, (off, label, title) in enumerate(heads):
        sections.append((off, bounds[i + 1], label, title))

    # Merge tiny sections into the NEXT one (the chunk then starts at the tiny heading).
    merged: list[tuple[int, int, str, str]] = []
    carry: tuple[int, int, str, str] | None = None
    for i, (s, e, label, title) in enumerate(sections):
        if carry:
            s, label, title = carry[0], carry[2], carry[3]
            carry = None
        if e - s < MIN_SECTION_CHARS and i < len(sections) - 1:
            carry = (s, e, label, title)
            continue
        merged.append((s, e, label, title))
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < MIN_SECTION_CHARS:
        # A tiny last section has no "next": glue it to the previous one.
        s, e, label, title = merged[-2]
        merged[-2:] = [(s, merged[-1][1], label, title)]

    chunks: list[dict[str, Any]] = []
    for s, e, label, title in merged:
        for cs, ce in _split_long(text, s, e):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}#{len(chunks):04d}",
                    "doc_id": doc_id,
                    "section": label,
                    "section_title": title,
                    "start": cs,
                    "end": ce,
                    "text": text[cs:ce],
                }
            )
    return chunks
