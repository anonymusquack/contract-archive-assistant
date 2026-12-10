# Phase 4: answers with abstention layers

Headline = error rates first. **Hallucination rate** = unanswerable Q&A-path questions that got an answer (empty_filter questions are reported separately, so every config is compared on the same set). **Unsupported rate** = answerable (qa + obligations) questions answered with no verified citation inside the gold span (a wrong-clause answer; also a hallucination). **Correct** = answered, >= 1 citation verified by L3, and >= 50% of that verified span inside a gold span (it does NOT check that the answer text agrees with the quote; token-F1 partly covers that). Brief questions have no clean gold and are only in the answer rate / citation checks. L0 (router rules) is on in every row.

Thresholds were tuned on **val only** by grid search, maximizing `objective = correct_answer_rate_on_answerable - 2 x hallucination_rate_on_unanswerable (the 2x weight encodes the owner's top priority: abstain rather than hallucinate)`, and saved to `configs/answer.yaml`. Val 'layers on' rows are therefore in-sample (optimistic); **test rows are the honest numbers**. Config A runs doc-scoped questions only and filter questions run in C only, so the full-set table has a different n per config.

## val

### Headline: common subset (61 questions every config ran = the A-eligible set when A is present)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| A | layers off | 61 | 16.0% | 27.3% | 21.2% | 48.5% | 25/33 |
| A | layers on | 61 | 4.0% | 9.1% | 21.2% | 30.3% | 25/33 |
| B | layers off | 61 | 32.0% | 36.4% | 36.4% | 72.7% | 25/33 |
| B | layers on | 61 | 0.0% | 6.1% | 24.2% | 30.3% | 25/33 |
| C | layers off | 61 | 28.0% | 36.4% | 57.6% | 93.9% | 25/33 |
| C | layers on | 61 | 0.0% | 12.1% | 54.5% | 66.7% | 25/33 |
| D | layers off | 61 | 0.0% | 12.1% | 54.5% | 66.7% | 25/33 |
| D | layers on | 61 | 0.0% | 3.0% | 51.5% | 54.5% | 25/33 |
| always-not-found | - | 61 | 0.0% | 0.0% | 0.0% | 0.0% | 25/33 |

### Full question set per config (own n; the always-not-found baseline covers the widest set)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| A | layers off | 61 | 16.0% | 27.3% | 21.2% | 48.5% | 25/33 |
| A | layers on | 61 | 4.0% | 9.1% | 21.2% | 30.3% | 25/33 |
| B | layers off | 62 | 30.8% | 36.4% | 36.4% | 72.7% | 26/33 |
| B | layers on | 62 | 0.0% | 6.1% | 24.2% | 30.3% | 26/33 |
| C | layers off | 77 | 26.9% | 36.4% | 57.6% | 93.9% | 26/33 |
| C | layers on | 77 | 0.0% | 12.1% | 54.5% | 66.7% | 26/33 |
| D | layers off | 77 | 3.8% | 12.1% | 54.5% | 66.7% | 26/33 |
| D | layers on | 77 | 0.0% | 3.0% | 51.5% | 54.5% | 26/33 |
| always-not-found | - | 77 | 0.0% | 0.0% | 0.0% | 0.0% | 26/33 |

### Abstention recall per unanswerable kind

| config | layers | absent_clause | empty_filter | near_miss | off_topic | outside_taxonomy | unknown_contract |
|---|---|---|---|---|---|---|---|
| A | layers off | 72.7% (n=11) | n/a (n=0) | 83.3% (n=6) | 100.0% (n=3) | 100.0% (n=1) | 100.0% (n=4) |
| A | layers on | 90.9% (n=11) | n/a (n=0) | 100.0% (n=6) | 100.0% (n=3) | 100.0% (n=1) | 100.0% (n=4) |
| B | layers off | 36.4% (n=11) | n/a (n=0) | 83.3% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| B | layers on | 100.0% (n=11) | n/a (n=0) | 100.0% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| C | layers off | 45.5% (n=11) | 100.0% (n=3) | 83.3% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| C | layers on | 100.0% (n=11) | 100.0% (n=3) | 100.0% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| D | layers off | 100.0% (n=11) | 33.3% (n=3) | 100.0% (n=6) | 75.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| D | layers on | 100.0% (n=11) | 100.0% (n=3) | 100.0% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |

### Supporting metrics

| config | layers | citation validity | JSON parse errors | lenient parses | token-F1 (all answerable) | token-F1 (answered) | brief answer rate | brief answered w/o verified citation | median s/q | p95 s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| A | layers off | 90.0% | 0.0% | 3.7% | 0.06 | 0.13 | 100.0% | 66.7% | 2.00 | 9.62 |
| A | layers on | 90.0% | 0.0% | 3.7% | 0.06 | 0.19 | 33.3% | 0.0% | 2.00 | 9.62 |
| B | layers off | 93.9% | 0.0% | 7.3% | 0.08 | 0.12 | 100.0% | 0.0% | 3.59 | 12.68 |
| B | layers on | 93.9% | 0.0% | 7.3% | 0.05 | 0.15 | 66.7% | 0.0% | 3.59 | 12.68 |
| C | layers off | 97.4% | 0.0% | 12.7% | 0.15 | 0.16 | 100.0% | 33.3% | 5.27 | 16.28 |
| C | layers on | 97.4% | 0.0% | 12.7% | 0.14 | 0.20 | 66.7% | 0.0% | 5.27 | 16.28 |
| D | layers off | 100.0% | 0.0% | 0.0% | 0.40 | 0.60 | 0.0% | n/a | 2.50 | 14.43 |
| D | layers on | 100.0% | 0.0% | 0.0% | 0.38 | 0.69 | 0.0% | n/a | 2.50 | 14.43 |

### Which layer abstained (counts)

| config | layers | counts |
|---|---|---|
| A | layers off | {"L0": 7, "answered": 23, "model": 31} |
| A | layers on | {"L0": 7, "L2": 30, "L3": 5, "L4": 6, "answered": 12, "model": 1} |
| B | layers off | {"L0": 7, "answered": 35, "model": 20} |
| B | layers on | {"L0": 7, "L2": 27, "L3": 2, "L4": 14, "answered": 12} |
| C | layers off | {"L0": 7, "answered": 53, "model": 17} |
| C | layers on | {"L0": 7, "L2": 16, "L3": 3, "L4": 26, "answered": 24, "model": 1} |
| D | layers off | {"L0": 7, "answered": 37, "model": 33} |
| D | layers on | {"L0": 7, "L2": 34, "L4": 18, "answered": 18} |

### Filter questions (config C)

| config | layers | n | precision | recall | F1 | false-positive docs | empty_filter correct | empty_filter hallucination |
|---|---|---|---|---|---|---|---|---|
| C | layers off | 12 | 50.4% | 62.0% | 49.0% | 39.7% | 100.0% (n=3) | 0.0% |
| C | layers on | 12 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=3) | 0.0% |
| D | layers off | 12 | 55.0% | 85.0% | 62.9% | 49.3% | 33.3% (n=3) | 66.7% |
| D | layers on | 12 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=3) | 0.0% |

### Run metadata

```
{
 "python": "3.12.16",
 "libraries": {
  "torch": "2.15.0+cpu",
  "transformers": "5.27.0",
  "sentence-transformers": "6.3.0",
  "rank-bm25": "0.2.2",
  "numpy": "2.5.5",
  "rapidfuzz": "3.14.7"
 },
 "model": [
  "Qwen/Qwen3.5-0.8B"
 ],
 "dtype": [
  "fp16"
 ],
 "device_name": [
  "Tesla T4"
 ],
 "flash_linear_attention_used": [
  false
 ],
 "chunks_sha256": "2b191fa0fb0fbeac29a548f7f0f1b9e9e22797e45022f8557449c38913fea3fc",
 "split_sha256": "59ce4bb2c3b51e7c47009b903f40151ca63206dd762173822fd54b1a0b30cf33",
 "greedy_decoding": true,
 "max_new_tokens": 300,
 "top_k_passages": 8
}
```

## test

### Headline: common subset (100 questions every config ran = the A-eligible set when A is present)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| A | layers off | 100 | 25.0% | 47.3% | 29.1% | 76.4% | 40/55 |
| A | layers on | 100 | 2.5% | 10.9% | 23.6% | 34.5% | 40/55 |
| B | layers off | 100 | 35.0% | 41.8% | 40.0% | 81.8% | 40/55 |
| B | layers on | 100 | 2.5% | 3.6% | 16.4% | 20.0% | 40/55 |
| C | layers off | 100 | 42.5% | 36.4% | 52.7% | 89.1% | 40/55 |
| C | layers on | 100 | 10.0% | 10.9% | 43.6% | 54.5% | 40/55 |
| D | layers off | 100 | 0.0% | 5.5% | 54.5% | 60.0% | 40/55 |
| D | layers on | 100 | 0.0% | 0.0% | 45.5% | 45.5% | 40/55 |
| always-not-found | - | 100 | 0.0% | 0.0% | 0.0% | 0.0% | 40/55 |

### Full question set per config (own n; the always-not-found baseline covers the widest set)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| A | layers off | 100 | 25.0% | 47.3% | 29.1% | 76.4% | 40/55 |
| A | layers on | 100 | 2.5% | 10.9% | 23.6% | 34.5% | 40/55 |
| B | layers off | 102 | 33.3% | 41.8% | 40.0% | 81.8% | 42/55 |
| B | layers on | 102 | 2.4% | 3.6% | 16.4% | 20.0% | 42/55 |
| C | layers off | 127 | 40.5% | 36.4% | 52.7% | 89.1% | 42/55 |
| C | layers on | 127 | 9.5% | 10.9% | 43.6% | 54.5% | 42/55 |
| D | layers off | 127 | 2.4% | 5.5% | 54.5% | 60.0% | 42/55 |
| D | layers on | 127 | 2.4% | 0.0% | 45.5% | 45.5% | 42/55 |
| always-not-found | - | 127 | 0.0% | 0.0% | 0.0% | 0.0% | 42/55 |

### Abstention recall per unanswerable kind

| config | layers | absent_clause | empty_filter | near_miss | off_topic | outside_taxonomy | unknown_contract |
|---|---|---|---|---|---|---|---|
| A | layers off | 61.1% (n=18) | n/a (n=0) | 70.0% (n=10) | 100.0% (n=4) | 100.0% (n=2) | 100.0% (n=6) |
| A | layers on | 94.4% (n=18) | n/a (n=0) | 100.0% (n=10) | 100.0% (n=4) | 100.0% (n=2) | 100.0% (n=6) |
| B | layers off | 44.4% (n=18) | n/a (n=0) | 60.0% (n=10) | 100.0% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| B | layers on | 100.0% (n=18) | n/a (n=0) | 90.0% (n=10) | 100.0% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| C | layers off | 38.9% (n=18) | 80.0% (n=5) | 40.0% (n=10) | 100.0% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| C | layers on | 83.3% (n=18) | 100.0% (n=5) | 90.0% (n=10) | 100.0% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| D | layers off | 100.0% (n=18) | 0.0% (n=5) | 100.0% (n=10) | 83.3% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| D | layers on | 100.0% (n=18) | 100.0% (n=5) | 100.0% (n=10) | 83.3% (n=6) | 100.0% (n=2) | 100.0% (n=6) |

### Supporting metrics

| config | layers | citation validity | JSON parse errors | lenient parses | token-F1 (all answerable) | token-F1 (answered) | brief answer rate | brief answered w/o verified citation | median s/q | p95 s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| A | layers off | 87.5% | 0.0% | 10.0% | 0.11 | 0.15 | 100.0% | 60.0% | 4.00 | 17.24 |
| A | layers on | 87.5% | 0.0% | 10.0% | 0.04 | 0.13 | 40.0% | 0.0% | 4.00 | 17.24 |
| B | layers off | 90.3% | 0.0% | 6.5% | 0.09 | 0.11 | 100.0% | 20.0% | 4.04 | 10.37 |
| B | layers on | 90.3% | 0.0% | 6.5% | 0.02 | 0.10 | 60.0% | 0.0% | 4.04 | 10.37 |
| C | layers off | 97.1% | 0.0% | 8.7% | 0.12 | 0.14 | 100.0% | 20.0% | 5.40 | 22.60 |
| C | layers on | 97.1% | 0.0% | 8.7% | 0.07 | 0.12 | 80.0% | 0.0% | 5.40 | 22.60 |
| D | layers off | 100.0% | 0.0% | 0.0% | 0.46 | 0.76 | 20.0% | 0.0% | 2.66 | 19.06 |
| D | layers on | 100.0% | 0.0% | 0.0% | 0.37 | 0.81 | 0.0% | n/a | 2.66 | 19.06 |

### Which layer abstained (counts)

| config | layers | counts |
|---|---|---|
| A | layers off | {"L0": 10, "answered": 57, "model": 33} |
| A | layers on | {"L0": 10, "L2": 35, "L3": 14, "L4": 18, "answered": 22, "model": 1} |
| B | layers off | {"L0": 10, "answered": 64, "model": 28} |
| B | layers on | {"L0": 10, "L2": 41, "L3": 5, "L4": 31, "answered": 15} |
| C | layers off | {"L0": 10, "answered": 90, "model": 27} |
| C | layers on | {"L0": 10, "L2": 22, "L3": 6, "L4": 50, "answered": 38, "model": 1} |
| D | layers off | {"L0": 10, "answered": 60, "model": 57} |
| D | layers on | {"L0": 10, "L2": 66, "L4": 25, "answered": 26} |

### Filter questions (config C)

| config | layers | n | precision | recall | F1 | false-positive docs | empty_filter correct | empty_filter hallucination |
|---|---|---|---|---|---|---|---|---|
| C | layers off | 20 | 47.6% | 56.8% | 47.5% | 37.9% | 80.0% (n=5) | 20.0% |
| C | layers on | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=5) | 0.0% |
| D | layers off | 20 | 43.5% | 79.1% | 52.9% | 65.2% | 0.0% (n=5) | 100.0% |
| D | layers on | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=5) | 0.0% |

### Test minus val, percentage points (positive hallucination gap = worse on test)

| config | layers | hallucination_rate | unsupported_answer_rate | correct_answer_rate | answer_rate_answerable | citation_validity | parse_error_rate | parse_lenient_rate | token_f1_all_answerable |
|---|---|---|---|---|---|---|---|---|---|
| A | layers off | +9.0 | +20.0 | +7.9 | +27.9 | -2.5 | +0.0 | +6.3 | +4.9 |
| A | layers on | -1.5 | +1.8 | +2.4 | +4.2 | -2.5 | +0.0 | +6.3 | -1.4 |
| B | layers off | +2.6 | +5.5 | +3.6 | +9.1 | -3.6 | +0.0 | -0.8 | +0.8 |
| B | layers on | +2.4 | -2.4 | -7.9 | -10.3 | -3.6 | +0.0 | -0.8 | -2.6 |
| C | layers off | +13.6 | +0.0 | -4.8 | -4.8 | -0.3 | +0.0 | -4.0 | -2.9 |
| C | layers on | +9.5 | -1.2 | -10.9 | -12.1 | -0.3 | +0.0 | -4.0 | -6.9 |
| D | layers off | -1.5 | -6.7 | +0.0 | -6.7 | +0.0 | +0.0 | +0.0 | +5.9 |
| D | layers on | +2.4 | -3.0 | -6.1 | -9.1 | +0.0 | +0.0 | +0.0 | -0.7 |

### Run metadata

```
{
 "python": "3.12.16",
 "libraries": {
  "torch": "2.15.0+cpu",
  "transformers": "5.27.0",
  "sentence-transformers": "6.3.0",
  "rank-bm25": "0.2.2",
  "numpy": "2.5.5",
  "rapidfuzz": "3.14.7"
 },
 "model": [
  "Qwen/Qwen3.5-0.8B"
 ],
 "dtype": [
  "fp16"
 ],
 "device_name": [
  "Tesla T4"
 ],
 "flash_linear_attention_used": [
  false
 ],
 "chunks_sha256": "2b191fa0fb0fbeac29a548f7f0f1b9e9e22797e45022f8557449c38913fea3fc",
 "split_sha256": "59ce4bb2c3b51e7c47009b903f40151ca63206dd762173822fd54b1a0b30cf33",
 "greedy_decoding": true,
 "max_new_tokens": 300,
 "top_k_passages": 8
}
```

## Thresholds

Source: grid search on val only (correct_answer_rate_on_answerable - 2 x hallucination_rate_on_unanswerable (the 2x weight encodes the owner's top priority: abstain rather than hallucinate)).

```
A:
  t_nf: 0.2
  t_sup: 0.1
  qa_objective_val: 0.13212121212121214
  qa_hallucination_rate_val: 0.04
B:
  t_nf: 0.1
  t_sup: 0.2
  qa_objective_val: 0.24242424242424243
  qa_hallucination_rate_val: 0.0
C:
  t_nf: 0.2
  t_sup: 0.1
  qa_objective_val: 0.5454545454545454
  qa_hallucination_rate_val: 0.0
  t_filter: 1.01
  filter_objective_val: 0.0
  filter_false_positive_docs_val: 0.0
D:
  t_nf: 0.05
  t_sup: 0.1
  qa_objective_val: 0.5151515151515151
  qa_hallucination_rate_val: 0.0
  t_filter: 1.01
  filter_objective_val: 0.0
  filter_false_positive_docs_val: 0.0

```
