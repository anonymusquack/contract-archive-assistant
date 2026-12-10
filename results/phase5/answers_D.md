> **Phase 5 note:** these are config D (LoRA) scores, produced by `eval_answers.py score` with only D's raw files present, so the report template still says "Phase 4". The "common subset" here is D's full question set (val 77, test 127), not the Phase 4 A-eligible subset. Thresholds are in `configs/answer_phase5_D.yaml`, not `configs/answer.yaml`. For the like-for-like comparison with C, see `comparison_C_vs_D.md`.

# Phase 4: answers with abstention layers

Headline = error rates first. **Hallucination rate** = unanswerable Q&A-path questions that got an answer (empty_filter questions are reported separately, so every config is compared on the same set). **Unsupported rate** = answerable (qa + obligations) questions answered with no verified citation inside the gold span (a wrong-clause answer; also a hallucination). **Correct** = answered, >= 1 citation verified by L3, and >= 50% of that verified span inside a gold span (it does NOT check that the answer text agrees with the quote; token-F1 partly covers that). Brief questions have no clean gold and are only in the answer rate / citation checks. L0 (router rules) is on in every row.

Thresholds were tuned on **val only** by grid search, maximizing `objective = correct_answer_rate_on_answerable - 2 x hallucination_rate_on_unanswerable (the 2x weight encodes the owner's top priority: abstain rather than hallucinate)`, and saved to `configs/answer.yaml`. Val 'layers on' rows are therefore in-sample (optimistic); **test rows are the honest numbers**. Config A runs doc-scoped questions only and filter questions run in C only, so the full-set table has a different n per config.

## val

### Headline: common subset (77 questions every config ran = the A-eligible set when A is present)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| D | layers off | 77 | 3.8% | 12.1% | 54.5% | 66.7% | 26/33 |
| D | layers on | 77 | 0.0% | 3.0% | 51.5% | 54.5% | 26/33 |
| always-not-found | - | 77 | 0.0% | 0.0% | 0.0% | 0.0% | 26/33 |

### Full question set per config (own n; the always-not-found baseline covers the widest set)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| D | layers off | 77 | 3.8% | 12.1% | 54.5% | 66.7% | 26/33 |
| D | layers on | 77 | 0.0% | 3.0% | 51.5% | 54.5% | 26/33 |
| always-not-found | - | 77 | 0.0% | 0.0% | 0.0% | 0.0% | 26/33 |

### Abstention recall per unanswerable kind

| config | layers | absent_clause | empty_filter | near_miss | off_topic | outside_taxonomy | unknown_contract |
|---|---|---|---|---|---|---|---|
| D | layers off | 100.0% (n=11) | 33.3% (n=3) | 100.0% (n=6) | 75.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |
| D | layers on | 100.0% (n=11) | 100.0% (n=3) | 100.0% (n=6) | 100.0% (n=4) | 100.0% (n=1) | 100.0% (n=4) |

### Supporting metrics

| config | layers | citation validity | JSON parse errors | lenient parses | token-F1 (all answerable) | token-F1 (answered) | brief answer rate | brief answered w/o verified citation | median s/q | p95 s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| D | layers off | 100.0% | 0.0% | 0.0% | 0.40 | 0.60 | 0.0% | n/a | 2.50 | 14.43 |
| D | layers on | 100.0% | 0.0% | 0.0% | 0.38 | 0.69 | 0.0% | n/a | 2.50 | 14.43 |

### Which layer abstained (counts)

| config | layers | counts |
|---|---|---|
| D | layers off | {"L0": 7, "answered": 37, "model": 33} |
| D | layers on | {"L0": 7, "L2": 34, "L4": 18, "answered": 18} |

### Filter questions (config C)

| config | layers | n | precision | recall | F1 | false-positive docs | empty_filter correct | empty_filter hallucination |
|---|---|---|---|---|---|---|---|---|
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

### Headline: common subset (127 questions every config ran = the A-eligible set when A is present)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| D | layers off | 127 | 2.4% | 5.5% | 54.5% | 60.0% | 42/55 |
| D | layers on | 127 | 2.4% | 0.0% | 45.5% | 45.5% | 42/55 |
| always-not-found | - | 127 | 0.0% | 0.0% | 0.0% | 0.0% | 42/55 |

### Full question set per config (own n; the always-not-found baseline covers the widest set)

| config | layers | n | hallucination rate | unsupported rate | correct-answer rate | answer rate (answerable) | n unans/ans |
|---|---|---|---|---|---|---|---|
| D | layers off | 127 | 2.4% | 5.5% | 54.5% | 60.0% | 42/55 |
| D | layers on | 127 | 2.4% | 0.0% | 45.5% | 45.5% | 42/55 |
| always-not-found | - | 127 | 0.0% | 0.0% | 0.0% | 0.0% | 42/55 |

### Abstention recall per unanswerable kind

| config | layers | absent_clause | empty_filter | near_miss | off_topic | outside_taxonomy | unknown_contract |
|---|---|---|---|---|---|---|---|
| D | layers off | 100.0% (n=18) | 0.0% (n=5) | 100.0% (n=10) | 83.3% (n=6) | 100.0% (n=2) | 100.0% (n=6) |
| D | layers on | 100.0% (n=18) | 100.0% (n=5) | 100.0% (n=10) | 83.3% (n=6) | 100.0% (n=2) | 100.0% (n=6) |

### Supporting metrics

| config | layers | citation validity | JSON parse errors | lenient parses | token-F1 (all answerable) | token-F1 (answered) | brief answer rate | brief answered w/o verified citation | median s/q | p95 s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| D | layers off | 100.0% | 0.0% | 0.0% | 0.46 | 0.76 | 20.0% | 0.0% | 2.66 | 19.06 |
| D | layers on | 100.0% | 0.0% | 0.0% | 0.37 | 0.81 | 0.0% | n/a | 2.66 | 19.06 |

### Which layer abstained (counts)

| config | layers | counts |
|---|---|---|
| D | layers off | {"L0": 10, "answered": 60, "model": 57} |
| D | layers on | {"L0": 10, "L2": 66, "L4": 25, "answered": 26} |

### Filter questions (config C)

| config | layers | n | precision | recall | F1 | false-positive docs | empty_filter correct | empty_filter hallucination |
|---|---|---|---|---|---|---|---|---|
| D | layers off | 20 | 43.5% | 79.1% | 52.9% | 65.2% | 0.0% (n=5) | 100.0% |
| D | layers on | 20 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=5) | 0.0% |

### Test minus val, percentage points (positive hallucination gap = worse on test)

| config | layers | hallucination_rate | unsupported_answer_rate | correct_answer_rate | answer_rate_answerable | citation_validity | parse_error_rate | parse_lenient_rate | token_f1_all_answerable |
|---|---|---|---|---|---|---|---|---|---|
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
D:
  t_nf: 0.05
  t_sup: 0.1
  qa_objective_val: 0.5151515151515151
  qa_hallucination_rate_val: 0.0
  t_filter: 1.01
  filter_objective_val: 0.0
  filter_false_positive_docs_val: 0.0

```
