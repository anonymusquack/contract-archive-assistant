"""Layer L3 of the abstention stack: the code evidence checker ("evidence or silence").

The model answers with claims, and each claim cites (doc_id, section, quote). A small
model happily invents or "improves" quotes, so we never trust them. This module checks,
with plain code and no models, that every quote really appears in the contract text the
system retrieved for the question. Claims with no verifiable quote are dropped; if nothing
is left the caller says "not found in the archive".

It also returns the character offsets of the match, so the UI can highlight
`contract_text[start:end]`. The returned quote is ALWAYS the contract's own text at those
offsets, never the model's wording: we never "fix" a quote by handing back text the model
did not actually find in the document.

Pipeline position: answer.py (model output) -> evidence.verify_answer -> final answer / UI.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

NOT_FOUND = "not found in the archive"

# A quote shorter than this proves nothing: "the Agreement" or "Section 2" occurs in nearly
# every contract. 20 chars is a short clause fragment.
MIN_QUOTE_CHARS = 25
# Same idea measured in words; guards against one long token (a URL, a party name).
MIN_QUOTE_WORDS = 5

# Last-resort "words" match: the quote's lowercase alphanumeric words must appear as one
# contiguous run of words in the contract. This forgives case, punctuation, hyphens, quote
# styles and spacing, and NOTHING else: a changed, added or dropped word fails.
# Trade-off: we used to allow a fuzzy match (rapidfuzz, score >= 95), but a 95 score lets one
# changed word through on a long quote ("Licensee" -> "Licensor", "ninety" -> "seventy"), and
# no word list of "dangerous words" can ever be complete. Now a model typo simply means
# "not found". We accept that: a wrong citation is worse than a missed one.
_WORD_RE = re.compile(r"[A-Za-z0-9]+")

# Curly quotes and the many dash characters come from copy-paste or the model's tokenizer;
# map them to ASCII so "don't" and "don’t" compare equal.
_CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    " ": " ",
}  # fmt: skip


@dataclass
class Citation:
    doc_id: str
    section: str
    quote: str


@dataclass
class Claim:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class VerifiedCitation:
    doc_id: str
    section: str
    quote: str  # the contract's own text, contract_text[start:end]
    start: int
    end: int
    match: Literal["exact", "normalized", "words"]
    score: float  # 1.0: every match level is all-or-nothing


@dataclass
class VerifiedClaim:
    text: str
    citations: list[VerifiedCitation]


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize `text` and return (normalized, index_map).

    index_map[i] is the offset in the ORIGINAL text of normalized[i]. This map is what lets
    us find a match in the clean string and still report offsets in the real contract.
    Why normalize: PDFs/OCR text has hard line breaks and double spaces mid-sentence, while
    the model quotes with single spaces and straight quotes. Those are formatting, not content.
    A run of whitespace becomes ONE space mapped to the run's first character. Case is kept:
    "Shall" vs "shall" is not worth the risk of a looser match.
    """
    out: list[str] = []
    idx: list[int] = []
    prev_space = True  # True at the start drops leading whitespace
    for i, ch in enumerate(text):
        ch = _CHAR_MAP.get(ch, ch)
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
            prev_space = True
        else:
            out.append(ch)
            idx.append(i)
            prev_space = False
    if out and out[-1] == " ":  # drop trailing space
        out.pop()
        idx.pop()
    return "".join(out), idx


def _words(text: str) -> list[tuple[str, int, int]]:
    """Lowercase alphanumeric words with their (start, end) offsets in the ORIGINAL text."""
    return [(m.group().lower(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def _find_words(qwords: list[str], dwords: list[tuple[str, int, int]]) -> tuple[int, int] | None:
    """Offsets of the first place where `qwords` occurs contiguously in `dwords`, else None.

    Simple scan: anchor on the quote's RAREST word in the document (few candidate positions),
    then compare the whole word sequence around each candidate. Avoids comparing at every
    position of a 300k-char contract.
    """
    positions: dict[str, list[int]] = {}
    for i, (w, _, _) in enumerate(dwords):
        positions.setdefault(w, []).append(i)
    anchor = min(range(len(qwords)), key=lambda k: len(positions.get(qwords[k], ())))
    for p in positions.get(qwords[anchor], ()):
        first = p - anchor
        last = first + len(qwords)
        if first >= 0 and last <= len(dwords) and [w for w, _, _ in dwords[first:last]] == qwords:
            return dwords[first][1], dwords[last - 1][2]
    return None


def verify_quote(quote: str, doc_text: str) -> VerifiedCitation | None:
    """Find `quote` in `doc_text`; return its location or None. doc_id/section are left empty.

    Order matters: exact first (cheapest, strongest proof), then normalized (formatting only),
    then word-sequence (last resort). We stop at the first level that works and report which one,
    so downstream code can see how much to trust it.
    """
    # 1. Minimum length. Done on the normalized quote so padding with spaces doesn't help.
    nq, _ = normalize_with_map(quote)
    if len(nq) < MIN_QUOTE_CHARS or len(nq.split()) < MIN_QUOTE_WORDS:
        return None

    # 2. Exact substring: the model copied verbatim.
    pos = doc_text.find(quote)
    if pos >= 0 and quote.strip():
        return _found(doc_text, pos, pos + len(quote), "exact", 1.0)

    # 3. Normalized match, mapped back to original offsets.
    nd, idx = normalize_with_map(doc_text)
    npos = nd.find(nq)
    if npos >= 0:
        # End offset = original index of the last matched char + 1, so the span never
        # swallows trailing whitespace that belongs to the next line.
        return _found(doc_text, idx[npos], idx[npos + len(nq) - 1] + 1, "normalized", 1.0)

    # 4. Word-sequence match, in the one cited document only: searching the whole archive
    # would let a fabricated quote "find" similar boilerplate in some other contract.
    # Words are compared exactly (see _WORD_RE note), so no word can be silently swapped.
    qwords = [w for w, _, _ in _words(quote)]
    if len(qwords) < MIN_QUOTE_WORDS:
        return None
    hit = _find_words(qwords, _words(doc_text))
    if hit is None:
        return None
    return _found(doc_text, hit[0], hit[1], "words", 1.0)


def _found(
    doc_text: str, start: int, end: int, match: Literal["exact", "normalized", "words"], score: float
) -> VerifiedCitation:
    # quote is taken from the contract, never from the model.
    return VerifiedCitation("", "", doc_text[start:end], start, end, match, score)


def verify_answer(
    claims: list[Claim],
    contracts: dict[str, str],
    allowed_doc_ids: set[str],
) -> tuple[list[VerifiedClaim], list[tuple[Claim, str]]]:
    """Keep only claims with at least one verified citation.

    `allowed_doc_ids` are the documents the system retrieved/routed for THIS question. A
    citation to any other doc is rejected even if the text exists there: the model must not
    be able to answer from memory of some other contract. Failed citations are removed from
    a kept claim, so the UI never shows an unverified quote. Returns (kept, dropped), where
    dropped holds (original claim, reason).
    """
    kept: list[VerifiedClaim] = []
    dropped: list[tuple[Claim, str]] = []
    for claim in claims:
        good: list[VerifiedCitation] = []
        reasons: list[str] = []
        for c in claim.citations:
            if c.doc_id not in allowed_doc_ids:
                reasons.append(f"{c.doc_id}: doc not retrieved for this question")
                continue
            text = contracts.get(c.doc_id)
            if text is None:
                reasons.append(f"{c.doc_id}: unknown doc")
                continue
            v = verify_quote(c.quote, text)
            if v is None:
                reasons.append(f"{c.doc_id}: quote not found in document")
                continue
            v.doc_id, v.section = c.doc_id, c.section
            good.append(v)
        if good:
            kept.append(VerifiedClaim(claim.text, good))
        else:
            dropped.append((claim, "; ".join(reasons) or "no citations"))
    return kept, dropped


def final_answer(kept_claims: list[VerifiedClaim]) -> str:
    """Claim texts joined, or NOT_FOUND when nothing survived verification."""
    if not kept_claims:
        return NOT_FOUND
    return "\n".join(c.text for c in kept_claims)
