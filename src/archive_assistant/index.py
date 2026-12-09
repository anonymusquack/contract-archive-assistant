"""Retrieval index: BM25 + dense embeddings, RRF fusion, cross-encoder rerank (Phase 3).

Where it sits in the pipeline: `chunks.jsonl` (Phase 1) goes in; `search()` returns ranked chunks
with every score attached. The router (router.py) decides WHICH contracts to search; this module
only ranks chunks inside that set. Later phases (answering, evidence checking) consume the hits.

The retrieval recipe, and why each part exists:
  1. BM25 (lexical)  finds exact words: "HAL-..." numbers, "Section 14.2", "indemnif".
  2. Dense (bge)     finds paraphrases: "stop us selling in Europe" vs "territorial restriction".
     Neither alone is enough, so we run both.
  3. RRF fusion      merges the two ranked lists using RANKS, not scores (BM25 scores and cosine
     similarities live on unrelated scales and cannot be added meaningfully).
  4. Cross-encoder   reads (query, chunk) together, so it is far more accurate than the two
     bi-encoder-style retrievers, but costs one model pass per pair. We therefore only rerank
     the top CANDIDATES=50 of the fused list, not every chunk.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rank_bm25 import BM25Okapi

CPU_THREADS = 8  # measured fastest on this CPU (16 threads loses to E-core contention)

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
EMBED_PATH = Path("data/processed/embeddings_bge-small.npy")
EMBED_META_PATH = Path("data/processed/embeddings_bge-small.json")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
# bge-small is trained with this instruction on the QUERY side only: short questions and long
# passages are different "kinds" of text, and the prefix tells the model to embed the query as a
# search request. Passages are embedded without it. Skipping it costs a few points of recall.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_BATCH = 64

RRF_K = 60  # from the original RRF paper (Cormack et al. 2009); tuned on val in the eval script
CANDIDATES = 50  # chunks passed to the cross-encoder (PLAN: "rerank top-50")
RETRIEVER_DEPTH = 100  # each retriever contributes its top 100 to the fusion
RERANK_BATCH = 16

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with", "shall", "such", "any", "which", "who", "whom", "may", "not", "no", "do", "does", "we", "our"]
)

Row = dict[str, Any]


# ---------------------------------------------------------------- tokenizing and chunk loading

def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords.

    Stopwords are dropped because in legal text "the/of/shall" appear in every chunk and add
    noise to BM25. We keep it this simple on purpose: no stemming, so "terminate" and
    "termination" stay different words (the dense retriever covers that gap).
    """
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def load_chunks(path: Path = CHUNKS_PATH) -> list[Row]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- models (loaded once, lazily)

_models: dict[str, Any] = {}


def configure_threads(n: int = CPU_THREADS) -> None:
    """Pin torch's CPU thread count. Scripts call this; importing the library must not."""
    torch.set_num_threads(n)


def device() -> str:
    """GPU when there is one (Colab T4: embedding all 26k chunks takes ~1 min instead of ~1 h), else CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_embedder() -> Any:
    if "embed" not in _models:
        from sentence_transformers import SentenceTransformer

        _models["embed"] = SentenceTransformer(EMBED_MODEL, device=device())
    return _models["embed"]


def get_reranker() -> Any:
    if "rerank" not in _models:
        from sentence_transformers import CrossEncoder

        _models["rerank"] = CrossEncoder(RERANK_MODEL, device=device(), max_length=512)
    return _models["rerank"]


def embed_texts(texts: list[str]) -> np.ndarray:
    # normalize_embeddings=True makes every vector unit length, so a plain dot product IS the
    # cosine similarity and the whole search is one matrix-vector product.
    return get_embedder().encode(
        texts, batch_size=EMBED_BATCH, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)


def load_or_build_embeddings(
    chunks: list[Row], chunks_path: Path = CHUNKS_PATH, cache: Path = EMBED_PATH,
    meta_path: Path = EMBED_META_PATH,
) -> np.ndarray:
    """Embeddings of ALL chunks (every contract: the app will need them), cached on disk.

    The cache is keyed by the sha256 of chunks.jsonl: if the chunker changes, the hash changes
    and the old vectors (which would silently point at the wrong text) are not reused.
    """
    digest = file_sha256(chunks_path)
    ids = [c["chunk_id"] for c in chunks]
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["chunks_sha256"] == digest and meta["chunk_ids"] == ids:
            print(f"embeddings: reusing cache {cache}")
            return np.load(cache)
    print(f"embeddings: embedding {len(chunks)} chunks with {EMBED_MODEL} (first run only)")
    t0 = time.time()
    out: np.ndarray | None = None  # allocated after the first batch, once the dimension is known
    step = 1024  # chunked loop only so we can print progress
    for i in range(0, len(chunks), step):
        batch = embed_texts([c["text"] for c in chunks[i : i + step]])
        if out is None:
            out = np.zeros((len(chunks), batch.shape[1]), dtype=np.float32)
        out[i : i + step] = batch
        done = min(i + step, len(chunks))
        print(f"  {done}/{len(chunks)}  {time.time() - t0:.0f}s", flush=True)
    if out is None:  # no chunks at all
        out = np.zeros((0, 0), dtype=np.float32)
    seconds = time.time() - t0
    print(f"embeddings: done in {seconds:.0f}s")
    np.save(cache, out)
    meta_path.write_text(json.dumps(
        {"model": EMBED_MODEL, "chunks_sha256": digest, "chunk_ids": ids,
         "embed_seconds": round(seconds, 1)}))
    return out


# ---------------------------------------------------------------- the archive

@dataclass
class Archive:
    """The chunks of a set of contracts, with a BM25 index and a dense matrix over them."""

    chunks: list[Row]
    embeddings: np.ndarray  # (n_chunks, embedding dim), row i belongs to chunks[i]
    bm25: BM25Okapi
    doc_ids: set[str]
    rows_of_doc: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, all_chunks: list[Row], all_embeddings: np.ndarray, doc_ids: set[str]) -> Archive:
        # Archive subsets just select rows: embeddings are computed once for everything.
        rows = [i for i, c in enumerate(all_chunks) if c["doc_id"] in doc_ids]
        chunks = [all_chunks[i] for i in rows]
        # BM25's IDF (how rare a word is) is computed over the whole archive, which is what the
        # app will have; doc-scoped questions then just look at a slice of the scores.
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            by_doc.setdefault(c["doc_id"], []).append(i)
        return cls(chunks, all_embeddings[rows], bm25, set(doc_ids), by_doc)


# ---------------------------------------------------------------- fusion and relevance

def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(item) = sum over rankings of 1 / (k + rank), rank from 1.

    Uses ranks, not scores, because BM25 scores (unbounded, query-dependent) and cosine
    similarities (0..1) are not comparable; a chunk ranked high by BOTH lists wins. k damps the
    gap between rank 1 and rank 2: small k trusts the very top of each list, large k flattens.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def covers(chunk_start: int, chunk_end: int, span_start: int, span_end: int,
           fraction: float = 0.5) -> bool:
    """A chunk is relevant if it contains at least `fraction` of the gold span's characters.

    Measured against the SPAN (not the chunk) because gold spans are what the answer needs; a
    big chunk that holds the whole span is a hit, a chunk that clips a sliver of it is not.
    """
    span_len = span_end - span_start
    if span_len <= 0:
        return False
    overlap = min(chunk_end, span_end) - max(chunk_start, span_start)
    return overlap >= fraction * span_len


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------- search

@dataclass
class Hit:
    """One ranked chunk with every score we know for it (None = not computed for this method)."""

    chunk_id: str
    doc_id: str
    section: str
    start: int
    end: int
    text: str
    bm25: float | None = None
    dense: float | None = None
    rrf: float | None = None
    rerank_raw: float | None = None  # cross-encoder logit
    rerank_prob: float | None = None  # sigmoid(logit): comparable across questions, used for abstaining


@dataclass
class SearchResult:
    """All four rankings, so the ablation (BM25 / dense / hybrid / hybrid+rerank) is one call."""

    bm25: list[Hit]
    dense: list[Hit]
    hybrid: list[Hit]
    reranked: list[Hit]  # the top CANDIDATES of `hybrid`, reordered by the cross-encoder
    seconds: dict[str, float]  # cumulative latency of each method, model load excluded


def top_rows(scores: np.ndarray, allowed: np.ndarray, depth: int) -> list[int]:
    """Row indices sorted by score, best first, restricted to `allowed` rows."""
    masked = np.where(allowed, scores, -np.inf)
    # stable sort: tied scores keep row order, so results are identical run to run
    order = np.argsort(-masked, kind="stable")[:depth]
    return [int(i) for i in order if masked[i] > -np.inf]


def search(
    archive: Archive, query: str, doc_ids: set[str] | None = None, k: int = 20,
    rrf_k: int = RRF_K, candidates: int = CANDIDATES,
    rerank_cache: dict[tuple[str, str], float] | None = None,
) -> SearchResult:
    """Rank chunks for `query`. `doc_ids` restricts the search to those contracts.

    Why a doc filter: a question like "notice period for HAL-2014-0002" is about ONE contract.
    Searching the whole archive would let a similar clause from another contract outrank the
    right one and the model would answer from the wrong document. The router resolves the doc;
    here we simply mask all other chunks out before ranking.
    `rerank_cache` (query, chunk_id) -> logit lets the tuning loop avoid re-scoring the same pair.
    """
    allowed = np.ones(len(archive.chunks), dtype=bool)
    if doc_ids is not None:
        allowed = np.zeros(len(archive.chunks), dtype=bool)
        for d in doc_ids:
            allowed[archive.rows_of_doc.get(d, [])] = True
    depth = max(k, RETRIEVER_DEPTH)

    t0 = time.perf_counter()
    bm25_scores = np.asarray(archive.bm25.get_scores(tokenize(query)), dtype=np.float64)
    bm25_rows = top_rows(bm25_scores, allowed, depth)
    t_bm25 = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_vec = embed_texts([QUERY_PREFIX + query])[0]
    dense_scores = archive.embeddings @ q_vec
    dense_rows = top_rows(dense_scores, allowed, depth)
    t_dense = time.perf_counter() - t1

    t2 = time.perf_counter()
    fused = rrf_fuse([bm25_rows, dense_rows], k=rrf_k)
    fused_rows = sorted(fused, key=lambda r: -fused[r])
    t_fuse = time.perf_counter() - t2

    def hit(row: int) -> Hit:
        c = archive.chunks[row]
        return Hit(c["chunk_id"], c["doc_id"], c["section"], c["start"], c["end"], c["text"],
                   bm25=float(bm25_scores[row]), dense=float(dense_scores[row]),
                   rrf=fused.get(row))

    # Rerank only the top `candidates`: the cross-encoder costs one forward pass per
    # (query, chunk) pair (~50-100 ms each on this CPU), so scoring all chunks is infeasible,
    # and anything the two retrievers both rank below 50 is very unlikely to be the answer.
    t3 = time.perf_counter()
    cand = [hit(r) for r in fused_rows[:candidates]]
    cache = rerank_cache if rerank_cache is not None else {}
    todo = [h for h in cand if (query, h.chunk_id) not in cache]
    if todo:
        logits = get_reranker().predict(
            [(query, h.text) for h in todo], batch_size=RERANK_BATCH,
            activation_fn=torch.nn.Identity(), show_progress_bar=False)
        for h, s in zip(todo, logits, strict=True):
            cache[(query, h.chunk_id)] = float(s)
    for h in cand:
        h.rerank_raw = cache[(query, h.chunk_id)]
        h.rerank_prob = sigmoid(h.rerank_raw)
    reranked = sorted(cand, key=lambda h: -(h.rerank_raw or 0.0))
    t_rerank = time.perf_counter() - t3

    return SearchResult(
        bm25=[hit(r) for r in bm25_rows[:k]],
        dense=[hit(r) for r in dense_rows[:k]],
        hybrid=[hit(r) for r in fused_rows[:max(k, candidates)]],
        reranked=reranked,
        seconds={"bm25": t_bm25, "dense": t_dense, "hybrid": t_bm25 + t_dense + t_fuse,
                 "hybrid+rerank": t_bm25 + t_dense + t_fuse + t_rerank},
    )
