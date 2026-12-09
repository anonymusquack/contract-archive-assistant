# Phase 4 Colab score printout (copied from the notebook output, 2026-12-09 ~21:00)

Full files (phase4_answers_{val,test}.json, phase4_answers.md, raw_*.jsonl, answer.yaml) are on Google Drive: MyDrive/contract-archive-assistant/results/. The printed md below is cut at 6,000 chars by the notebook.

```
tuned on val -> configs/answer.yaml: {"A": {"t_nf": 0.2, "t_sup": 0.1, "qa_objective_val": 0.13212121212121214, "qa_hallucination_rate_val": 0.04}, "B": {"t_nf": 0.1, "t_sup": 0.2, "qa_objective_val": 0.24242424242424243, "qa_hallucination_rate_val": 0.0}, "C": {"t_nf": 0.2, "t_sup": 0.1, "qa_objective_val": 0.5454545454545454, "qa_hallucination_rate_val": 0.0, "t_filter": 1.01, "filter_objective_val": 0.0, "filter_false_positive_docs_val": 0.0}}
wrote /content/drive/MyDrive/contract-archive-assistant/results/phase4_answers_val.json
wrote /content/drive/MyDrive/contract-archive-assistant/results/phase4_answers_test.json

val (common subset n=61): config / layers / hallucination / unsupported / correct / answer-rate
A layers_off halluc 16.0% unsupported 27.3% correct 21.2% answered 48.5% (n=61)
A layers_on halluc 4.0% unsupported 9.1% correct 21.2% answered 30.3% (n=61)
B layers_off halluc 32.0% unsupported 36.4% correct 36.4% answered 72.7% (n=61)
B layers_on halluc 0.0% unsupported 6.1% correct 24.2% answered 30.3% (n=61)
C layers_off halluc 28.0% unsupported 36.4% correct 57.6% answered 93.9% (n=61)
C layers_on halluc 0.0% unsupported 12.1% correct 54.5% answered 66.7% (n=61)
always-not-found: halluc 0.0% correct 0.0% (n=61)

test (common subset n=100): config / layers / hallucination / unsupported / correct / answer-rate
A layers_off halluc 25.0% unsupported 47.3% correct 29.1% answered 76.4% (n=100)
A layers_on halluc 2.5% unsupported 10.9% correct 23.6% answered 34.5% (n=100)
B layers_off halluc 35.0% unsupported 41.8% correct 40.0% answered 81.8% (n=100)
B layers_on halluc 2.5% unsupported 3.6% correct 16.4% answered 20.0% (n=100)
C layers_off halluc 42.5% unsupported 36.4% correct 52.7% answered 89.1% (n=100)
C layers_on halluc 10.0% unsupported 10.9% correct 43.6% answered 54.5% (n=100)
always-not-found: halluc 0.0% correct 0.0% (n=100)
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

### Supporting metrics

| config | layers | citation validity | JSON parse errors | lenient parses | token-F1 (all answerable) | token-F1 (answered) | brief answer rate | brief answered w/o verified citation | median s/q | p95 s/q |
|---|---|---|---|---|---|---|---|---|---|---|
| A | layers off | 90.0% | 0.0% | 3.7% | 0.06 | 0.13 | 100.0% | 66.7% | 2.00 | 9.62 |
| A | layers on | 90.0% | 0.0% | 3.7% | 0.06 | 0.19 | 33.3% | 0.0% | 2.00 | 9.62 |
| B | layers off | 93.9% | 0.0% | 7.3% | 0.08 | 0.12 | 100.0% | 0.0% | 3.59 | 12.68 |
| B | layers on | 93.9% | 0.0% | 7.3% | 0.05 | 0.15 | 66.7% | 0.0% | 3.59 | 12.68 |
| C | layers off | 97.4% | 0.0% | 12.7% | 0.15 | 0.16 | 100.0% | 33.3% | 5.27 | 16.28 |
| C | layers on | 97.4% | 0.0% | 12.7% | 0.14 | 0.20 | 66.7% | 0.0% | 5.27 | 16.28 |

### Which layer abstained (counts)

| config | layers | counts |
|---|---|---|
| A | layers off | {"L0": 7, "answered": 23, "model": 31} |
| A | layers on | {"L0": 7, "L2": 30, "L3": 5, "L4": 6, "answered": 12, "model": 1} |
| B | layers off | {"L0": 7, "answered": 35, "model": 20} |
| B | layers on | {"L0": 7, "L2": 27, "L3": 2, "L4": 14, "answered": 12} |
| C | layers off | {"L0": 7, "answered": 53, "model": 17} |
| C | layers on | {"L0": 7, "L2": 16, "L3": 3, "L4": 26, "answered": 24, "model": 1} |

### Filter questions (config C)

| config | layers | n | precision | recall | F1 | false-positive docs | empty_filter correct | empty_filter hallucination |
|---|---|---|---|---|---|---|---|---|
| C | layers off | 12 | 50.4% | 62.0% | 49.0% | 39.7% | 100.0% (n=3) | 0.0% |
| C | layers on | 12 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% (n=3) | 0.0% |

### Run metadata

```
{
"python": "3.13.18",
"libraries": {
"torch": "2.14.1+cu130",
"transformers": "5.27.0",
"sentence-transformers": "6.3.0",
"rank-bm25": "0.2.2",
"numpy": "2.4.6",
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
|---|---|---|---|---|--


```
