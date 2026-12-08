# Phase 3: retrieval results

Config (chosen on val only): RRF_K=60, CANDIDATES=50, NO_EVIDENCE_THRESHOLD=0.0011 (top-1 reranker probability; abstain below it). Embedder BAAI/bge-small-en-v1.5, reranker BAAI/bge-reranker-base.

## val

### Method x metric (doc-scoped answerable: qa + obligations + brief; routed doc)

| method | hit@1 | hit@5 | hit@20 | span_recall@5 | span_recall@20 | mrr |
|---|---|---|---|---|---|---|
| bm25 | 0.250 | 0.639 | 0.944 | 0.552 | 0.900 | 0.406 |
| dense | 0.250 | 0.639 | 0.972 | 0.546 | 0.952 | 0.451 |
| hybrid | 0.278 | 0.722 | 0.944 | 0.648 | 0.915 | 0.469 |
| hybrid+rerank | 0.389 | 0.722 | 0.944 | 0.622 | 0.889 | 0.545 |

### Per question type, hybrid+rerank vs bm25

| type | n | method | hit@1 | hit@5 | hit@20 | span_recall@5 | span_recall@20 | mrr |
|---|---|---|---|---|---|---|---|---|
| qa | 21 | bm25 | 0.238 | 0.524 | 0.905 | 0.431 | 0.845 | 0.355 |
| qa | 21 | hybrid+rerank | 0.429 | 0.667 | 0.905 | 0.574 | 0.848 | 0.556 |
| obligations | 12 | bm25 | 0.250 | 0.750 | 1.000 | 0.750 | 1.000 | 0.465 |
| obligations | 12 | hybrid+rerank | 0.417 | 0.833 | 1.000 | 0.833 | 1.000 | 0.593 |
| brief | 3 | bm25 | 0.333 | 1.000 | 1.000 | 0.606 | 0.880 | 0.528 |
| brief | 3 | hybrid+rerank | 0.000 | 0.667 | 1.000 | 0.114 | 0.732 | 0.281 |

### Filter questions (n=12): doc-level, archive-wide

Weak by design: archive-wide 'which contracts have X' belongs to the Phase 6 clause table, not to chunk retrieval.

| method | doc_recall@20 | doc_precision |
|---|---|---|
| bm25 | 0.665 | 0.581 |
| dense | 0.579 | 0.525 |
| hybrid | 0.593 | 0.568 |
| hybrid+rerank | 0.627 | 0.558 |

### Abstention signal (top-1 reranker probability)

| group | n | mean top-1 prob |
|---|---|---|
| answerable | 36 | 0.265 |
| absent_clause | 11 | 0.362 |
| outside_taxonomy | 1 | 0.004 |
| near_miss | 6 | 0.322 |
| empty_filter | 3 | 0.035 |

AUROC answerable vs doc-scoped unanswerable: 0.6265; per kind: {'absent_clause': 0.5758, 'outside_taxonomy': 0.8889, 'near_miss': 0.6759}

| threshold | t | answerable pass | absent_clause | near_miss | outside_taxonomy | empty_filter |
|---|---|---|---|---|---|---|
| val-style 0.9 | 0.0044 | 0.9167 | 0.3636 | 0.6667 | 0.0 | 0.6667 |
| val-style 0.95 | 0.0011 | 0.9722 | 0.1818 | 0.1667 | 0.0 | 0.0 |
| chosen (val 95%) | 0.0011 | 0.9722 | 0.1818 | 0.1667 | 0.0 | 0.0 |

Router abstention (before retrieval): {'unknown_contract': '4/4', 'off_topic': '3/4'}; false abstentions on answerable: 0

### Router (val): kind 0.974, doc id 1.000 (n=54), filters 1.000 (n=15)

Confusion (rows = gold, columns = routed):

```
{
 "qa": {
  "qa": 20,
  "obligations": 1
 },
 "qa/obligations": {
  "qa": 18
 },
 "obligations": {
  "obligations": 12
 },
 "filter": {
  "filter": 15
 },
 "brief": {
  "brief": 3
 },
 "unknown_contract": {
  "unknown_contract": 4
 },
 "off_topic": {
  "obligations": 1,
  "off_topic": 3
 }
}
```

### Latency (val, seconds per query, cumulative per method, models loaded)

| method | median | p95 | n |
|---|---|---|---|
| bm25 | 0.0058 | 0.0109 | 69 |
| dense | 0.02 | 0.0369 | 69 |
| hybrid | 0.027 | 0.044 | 69 |
| hybrid+rerank | 15.0759 | 19.4658 | 69 |

## test

### Method x metric (doc-scoped answerable: qa + obligations + brief; routed doc)

| method | hit@1 | hit@5 | hit@20 | span_recall@5 | span_recall@20 | mrr |
|---|---|---|---|---|---|---|
| bm25 | 0.250 | 0.600 | 0.833 | 0.482 | 0.764 | 0.387 |
| dense | 0.267 | 0.550 | 0.883 | 0.436 | 0.842 | 0.413 |
| hybrid | 0.250 | 0.600 | 0.850 | 0.506 | 0.791 | 0.419 |
| hybrid+rerank | 0.300 | 0.617 | 0.883 | 0.535 | 0.776 | 0.441 |

### Per question type, hybrid+rerank vs bm25

| type | n | method | hit@1 | hit@5 | hit@20 | span_recall@5 | span_recall@20 | mrr |
|---|---|---|---|---|---|---|---|---|
| qa | 35 | bm25 | 0.286 | 0.571 | 0.800 | 0.453 | 0.709 | 0.410 |
| qa | 35 | hybrid+rerank | 0.371 | 0.514 | 0.829 | 0.400 | 0.713 | 0.452 |
| obligations | 20 | bm25 | 0.200 | 0.550 | 0.850 | 0.550 | 0.850 | 0.346 |
| obligations | 20 | hybrid+rerank | 0.200 | 0.850 | 0.950 | 0.850 | 0.950 | 0.452 |
| brief | 5 | bm25 | 0.200 | 1.000 | 1.000 | 0.409 | 0.804 | 0.397 |
| brief | 5 | hybrid+rerank | 0.200 | 0.400 | 1.000 | 0.216 | 0.520 | 0.319 |

### Filter questions (n=20): doc-level, archive-wide

Weak by design: archive-wide 'which contracts have X' belongs to the Phase 6 clause table, not to chunk retrieval.

| method | doc_recall@20 | doc_precision |
|---|---|---|
| bm25 | 0.498 | 0.528 |
| dense | 0.511 | 0.496 |
| hybrid | 0.546 | 0.527 |
| hybrid+rerank | 0.521 | 0.542 |

### Abstention signal (top-1 reranker probability)

| group | n | mean top-1 prob |
|---|---|---|
| answerable | 60 | 0.230 |
| absent_clause | 18 | 0.168 |
| outside_taxonomy | 2 | 0.004 |
| near_miss | 10 | 0.108 |
| empty_filter | 5 | 0.155 |

AUROC answerable vs doc-scoped unanswerable: 0.5822; per kind: {'absent_clause': 0.5398, 'outside_taxonomy': 0.8, 'near_miss': 0.615}

| threshold | t | answerable pass | absent_clause | near_miss | outside_taxonomy | empty_filter |
|---|---|---|---|---|---|---|
| val-style 0.9 | 0.0017 | 0.9 | 0.1111 | 0.0 | 0.0 | 0.0 |
| val-style 0.95 | 0.0011 | 0.95 | 0.1111 | 0.0 | 0.0 | 0.0 |
| chosen (val 95%) | 0.0011 | 0.95 | 0.1111 | 0.0 | 0.0 | 0.0 |

Router abstention (before retrieval): {'unknown_contract': '6/6', 'off_topic': '4/6'}; false abstentions on answerable: 0

### Router (test): kind 0.976, doc id 1.000 (n=90), filters 1.000 (n=25)

Confusion (rows = gold, columns = routed):

```
{
 "qa": {
  "obligations": 1,
  "qa": 34
 },
 "qa/obligations": {
  "qa": 30
 },
 "obligations": {
  "obligations": 20
 },
 "filter": {
  "filter": 25
 },
 "brief": {
  "brief": 5
 },
 "unknown_contract": {
  "unknown_contract": 6
 },
 "off_topic": {
  "qa": 1,
  "off_topic": 4,
  "obligations": 1
 }
}
```

### Latency (test, seconds per query, cumulative per method, models loaded)

| method | median | p95 | n |
|---|---|---|---|
| bm25 | 0.0189 | 0.0309 | 115 |
| dense | 0.0203 | 0.0292 | 115 |
| hybrid | 0.0404 | 0.0579 | 115 |
| hybrid+rerank | 17.1661 | 25.877 | 115 |

## Observations

1. **The reranker's top-1 probability is a weak abstention signal.** AUROC answerable vs doc-scoped unanswerable is 0.63 on val and 0.58 on test (near chance for absent_clause: 0.58 / 0.54). At the val 95%-answerable threshold (0.0011) only 18% of val absent_clause, 17% of near_miss and 0% of outside_taxonomy questions are caught; on test it catches 11% of absent_clause and 0% of near_miss. A threshold that keeps answerable questions answerable stops almost no wrong answers, so Phase 4/5 must not rely on retrieval score alone (the evidence checker and the fine-tuned model's refusals have to carry abstention).
2. **Why the signal is weak.** Many answerable questions get a tiny top-1 probability (median 0.04 on val, about 0.02 on test): the gold CUAD spans are often long clause blocks and the cross-encoder was not trained on legal clause questions, while near_miss and some absent_clause questions get 0.9+ because the contract really contains similar-sounding text. 0.0011 is the 5th-percentile of answerable scores, which is why the threshold sits so low.
3. **Doc-scoped retrieval finds the clause within 20 chunks most of the time, but the top 5 is shaky.** hybrid+rerank hit@20 is 0.94 (val) / 0.88 (test), hit@5 0.72 / 0.62, hit@1 0.39 / 0.30. Fusion helps over BM25 and dense alone on val (hit@5 0.72 vs 0.64), less so on test (0.62 vs 0.60 / 0.55). Differences between methods are mostly within noise at n=36 val / n=60 test questions.
4. **The reranker helps obligations, not briefs.** Test obligations hit@5 goes 0.55 (BM25) to 0.85, but brief hit@5 falls from 1.0 to 0.40 (n=5): a brief needs several scattered spans and the question text ("summarize ...") carries no clause words for the cross-encoder to match. Rerank on test qa hit@5 is 0.51 vs 0.57 for BM25, so the reranker mainly improves rank 1 (MRR) rather than the top-5 set. RRF_K made no difference (hit@5 identical for 10/30/60 on val), so the default 60 was kept.
5. **The router is nearly perfect on the question-type tasks and abstains on unknown contracts 10/10 (val 4/4, test 6/6)**, with doc id 1.000 and filters 1.000. The weak spot is off_topic: 3/4 val and 4/6 test, because generic legal questions ("Is a verbal agreement legally binding in Germany?", "notice period for terminating a commercial lease") contain contract vocabulary and are routed to qa/obligations over the whole archive; a keyword list cannot tell general-knowledge legal questions from archive questions, so the answering stage must still abstain on them. One qa question ("What must a party do after X is terminated or expires?") is typed obligations by the keyword "expires" (harmless for retrieval).
6. **Filter questions are weak as expected** (doc recall@20 0.63 val / 0.52 test, precision about 0.55): chunk retrieval cannot answer "which contracts have X" archive-wide, which is the Phase 6 clause table's job.
7. **Latency:** BM25 and dense take under 50 ms per query; the cross-encoder over 50 candidates dominates at about 15-17 s median (p95 19-26 s) on this CPU, i.e. rerank costs 400x the rest of the pipeline. Embedding all 25,913 chunks took 3,466 s (58 min) on this CPU. Consider fewer candidates (say 20) or a smaller reranker if the app needs interactive speed; hit@20 of the fused list (0.85 test) shows the reranker adds little recall beyond candidate selection.

