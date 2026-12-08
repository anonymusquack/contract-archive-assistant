"""Small metric functions for the retrieval eval (Phase 3): hit@k, span recall@k, MRR, AUROC, thresholds.

Kept separate from index.py so the eval script and the tests share one tested implementation.
"""

from __future__ import annotations

from collections.abc import Sequence

from archive_assistant.index import Hit, covers


def span_covered_by(hit: Hit, span: dict) -> bool:
    return hit.doc_id == span["doc_id"] and covers(hit.start, hit.end, span["start"], span["end"])


def hit_at_k(ranked: Sequence[Hit], spans: list[dict], k: int) -> float:
    """1.0 if any of the top-k chunks covers any gold span, else 0.0."""
    return float(any(span_covered_by(h, s) for h in ranked[:k] for s in spans))


def span_recall_at_k(ranked: Sequence[Hit], spans: list[dict], k: int) -> float:
    """Share of gold spans covered by at least one of the top-k chunks."""
    if not spans:
        return 0.0
    return sum(any(span_covered_by(h, s) for h in ranked[:k]) for s in spans) / len(spans)


def reciprocal_rank(ranked: Sequence[Hit], spans: list[dict]) -> float:
    """1 / rank of the first relevant chunk (0 if none in the list)."""
    for rank, h in enumerate(ranked, start=1):
        if any(span_covered_by(h, s) for s in spans):
            return 1.0 / rank
    return 0.0


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(random positive scores higher than random negative), via the rank-sum formula.

    AUROC = (sum of the positives' ranks - n_pos(n_pos+1)/2) / (n_pos * n_neg), with tied scores
    sharing their average rank. 0.5 = no signal, 1.0 = perfect separation.
    """
    scored = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    ranks = [0.0] * len(scored)
    i = 0
    while i < len(scored):
        j = i
        while j + 1 < len(scored) and scored[j + 1][0] == scored[i][0]:
            j += 1
        for t in range(i, j + 1):
            ranks[t] = (i + j) / 2 + 1  # average of 1-based ranks i+1..j+1
        i = j + 1
    rank_sum = sum(r for r, (_, label) in zip(ranks, scored, strict=True) if label == 1)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def threshold_for_recall(answerable_scores: Sequence[float], keep: float) -> float:
    """Largest threshold t such that at least `keep` of the answerable scores satisfy score >= t.

    Questions with top-1 probability below t are abstained on; this t lets `keep` of the
    answerable questions through.
    """
    ordered = sorted(answerable_scores)
    allowed_fail = int(len(ordered) * (1 - keep) + 1e-9)  # how many answerable we may block
    return ordered[allowed_fail]
