"""Pure-function tests for index.py / retrieval_metrics.py (no models are loaded)."""

import json

import numpy as np
import pytest

from archive_assistant import index as ix
from archive_assistant.index import Hit, covers, rrf_fuse, tokenize, top_rows
from archive_assistant.retrieval_metrics import (
    auroc,
    hit_at_k,
    reciprocal_rank,
    span_recall_at_k,
    threshold_for_recall,
)


def mk(doc: str, start: int, end: int) -> Hit:
    return Hit(f"{doc}#{start}", doc, "s", start, end, "")


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("The Licensee SHALL pay, within 30 days: Section 4.2") == [
        "licensee", "pay", "within", "30", "days", "section", "4", "2"]
    assert tokenize("") == []


def test_rrf_toy_ranking() -> None:
    # a ranks 1st and 2nd, b 2nd and 1st, c only 3rd in the first list. k=60.
    scores = rrf_fuse([[1, 2, 3], [2, 1]], k=60)  # items: a=1, b=2, c=3
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[3] == pytest.approx(1 / 63)
    # an item in only one list loses to items in both, regardless of raw scores
    assert scores[3] < scores[1]
    assert rrf_fuse([[7], [7]], k=10)[7] == pytest.approx(2 / 11)


def test_covers_edge_cases() -> None:
    assert covers(0, 100, 10, 20)  # chunk contains the span
    assert covers(0, 15, 10, 20)  # exactly 5/10 of the span = 50%: counts
    assert not covers(0, 14, 10, 20)  # 4/10
    assert covers(10, 20, 10, 20)  # identical
    assert not covers(20, 30, 10, 20)  # touching, no overlap
    assert not covers(0, 5, 10, 20)  # disjoint
    assert not covers(0, 100, 10, 10)  # empty span
    assert covers(0, 5, 0, 10, fraction=0.5)
    assert covers(0, 100, 10, 200, fraction=0.4)  # 90/190 of a long span


def test_ranking_metrics() -> None:
    spans = [{"doc_id": "D", "start": 100, "end": 200}, {"doc_id": "D", "start": 500, "end": 600}]
    ranked = [mk("D", 0, 50), mk("X", 100, 200), mk("D", 90, 210), mk("D", 480, 620)]
    assert hit_at_k(ranked, spans, 1) == 0.0  # wrong chunk; a different doc never counts
    assert hit_at_k(ranked, spans, 3) == 1.0
    assert span_recall_at_k(ranked, spans, 3) == 0.5
    assert span_recall_at_k(ranked, spans, 4) == 1.0
    assert reciprocal_rank(ranked, spans) == pytest.approx(1 / 3)
    assert reciprocal_rank([mk("D", 0, 10)], spans) == 0.0
    assert span_recall_at_k(ranked, [], 5) == 0.0


def test_auroc() -> None:
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1], [0.9]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5  # all ties
    # pairs: 0.6>0.4 yes, 0.6>0.7 no, 0.8>0.4 yes, 0.8>0.7 yes -> 3/4
    assert auroc([0.6, 0.8], [0.4, 0.7]) == 0.75


def test_threshold_for_recall() -> None:
    scores = [i / 20 for i in range(1, 21)]  # 0.05 .. 1.00
    t = threshold_for_recall(scores, 0.95)  # may block 1 of 20
    assert t == 0.10
    assert sum(s >= t for s in scores) / 20 >= 0.95
    assert threshold_for_recall(scores, 0.90) == 0.15


def test_top_rows_never_returns_masked_rows() -> None:
    scores = np.array([0.9, 0.5, 0.7, 0.1])
    allowed = np.array([False, True, False, True])  # the two best rows are masked out
    assert top_rows(scores, allowed, depth=10) == [1, 3]
    assert top_rows(scores, allowed, depth=1) == [1]
    assert top_rows(scores, np.zeros(4, dtype=bool), depth=3) == []


def test_top_rows_ties_keep_row_order() -> None:
    assert top_rows(np.array([1.0, 1.0, 1.0]), np.ones(3, dtype=bool), depth=3) == [0, 1, 2]


def test_embedding_cache_rebuilds_when_chunks_change(tmp_path, monkeypatch) -> None:
    calls: list[int] = []

    def fake_embed(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        return np.ones((len(texts), 5), dtype=np.float32)  # dim 5: nothing hard-codes 384

    monkeypatch.setattr(ix, "embed_texts", fake_embed)
    chunks_path = tmp_path / "chunks.jsonl"
    cache, meta = tmp_path / "e.npy", tmp_path / "e.json"

    def run(rows: list[dict]) -> np.ndarray:
        chunks_path.write_text("\n".join(json.dumps(r) for r in rows))
        return ix.load_or_build_embeddings(rows, chunks_path, cache, meta)

    rows = [{"chunk_id": "a", "text": "x"}, {"chunk_id": "b", "text": "y"}]
    assert run(rows).shape == (2, 5) and len(calls) == 1  # built
    run(rows)
    assert len(calls) == 1  # same hash: reused, model not called
    rows2 = rows + [{"chunk_id": "c", "text": "z"}]
    assert run(rows2).shape == (3, 5) and len(calls) == 2  # hash changed: rebuilt
