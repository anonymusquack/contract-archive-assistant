# Phase 5: base model (C) vs LoRA fine-tuned model (D)

Both configs use the same retrieval (config C: hybrid BM25 + embeddings, RRF) and the same router (L0).
D = C + a LoRA adapter on Qwen3.5-0.8B: r=16, 2 epochs, 436 steps, 3,483 SFT examples from train contracts only.
It was trained on a Kaggle T4 in 14,753 s of training, seed 42, with no hyperparameter search, and the last step is used.
The adapter weights (`results/phase5/0.8b/adapter/adapter_model.safetensors`, 41 MB, sha256 82103137...) are committed
(force-added past the `*.safetensors` ignore rule); the base-model tokenizer.json is not, because it is identical to the HF one.
Abstention thresholds were tuned on **val only**, separately per config. C's are in Phase 4 `configs/answer.yaml` on Drive;
D's are in `configs/answer_phase5_D.yaml` (t_nf 0.05, t_sup 0.1, t_filter 1.01). Test rows are the honest numbers.

## Like-for-like comparison: the Phase 4 headline subset

The rows below use the A-eligible questions: val n=61, test n=100. These are router-abstained or single-contract questions,
and they **exclude whole-archive questions**. C numbers are copied from `results/phase4_answers_colab_printout.md`;
C's raw files are on Drive, so they cannot be re-checked here. D numbers come from `uv run python scripts/score_d_subset.py`,
whose output is saved in `d_subset_scores.txt`.

### test (n=100: 40 unanswerable / 55 answerable)

| config | layers | hallucination | unsupported | correct | answer rate |
|---|---|---|---|---|---|
| C base | off | 42.5% (17/40) | 36.4% | 52.7% (29/55) | 89.1% |
| C base | on | 10.0% (4/40) | 10.9% | 43.6% (24/55) | 54.5% |
| D LoRA | off | 0.0% (0/40) | 5.5% | 54.5% (30/55) | 60.0% |
| D LoRA | on | 0.0% (0/40) | 0.0% | 45.5% (25/55) | 45.5% |

0/40 is a 95% upper bound of about 7.5%, not proof that the model never hallucinates.

### val (n=61; the layers-on rows are in-sample because thresholds were tuned on val)

| config | layers | hallucination | unsupported | correct | answer rate |
|---|---|---|---|---|---|
| C base | off | 28.0% | 36.4% | 57.6% | 93.9% |
| C base | on | 0.0% | 12.1% | 54.5% | 66.7% |
| D LoRA | off | 0.0% | 12.1% | 54.5% | 66.7% |
| D LoRA | on | 0.0% | 3.0% | 51.5% | 54.5% |

## D on its full question set (no C number available locally)

From `answers_D_test.json`, test n=127, 42 unanswerable:
- **Hallucination is 2.4% (1/42), with layers on or off.** The one case is test-unanswerable-045, a general legal question
  about California lease notice periods. The model answered it with a verified quote from an unrelated contract
  (p_supports 0.9999, p_not_found 0.039), so neither L2 nor L4 stopped it. This is the known router gap for
  general legal off-topic questions. C's full-set hallucination rate is in the Drive files and not compared here.
- **Filter questions:** with layers off, D's raw yes/no filter vote gets 0/5 empty-filter questions right on test
  (val: 1/3), worse than C. With layers on, val tuning switches the filter path off for both configs (t_filter 1.01):
  filter F1 is 0, and the empty-filter questions are abstained correctly.
  The hallucination rate including empty-filter questions is 12.8% with layers off and 2.1% with layers on.
- **Brief answers are lost:** the SFT data has no brief task, and D answers 0/3 val and 1/5 test brief questions
  with layers off (0 with layers on). C answered all val briefs with layers off.
- **Token-F1 over all answerable questions:** 0.46 with layers off and 0.37 with layers on (test). The Phase 4 printout has
  0.14-0.15 for C, but that figure is over the common subset, so it is not strictly comparable.
- Parse errors: 0.0%; citation validity: 100% (every cited quote is verified against the source text).

## Reading

- Fine-tuning taught the model to abstain by itself. On the like-for-like test subset with layers off, hallucination drops
  from 17/40 to 0/40 and unsupported answers from 36.4% to 5.5%. Correct answers do not drop (29 to 30 of 55, within noise).
- With layers on, D makes no hallucinated or unsupported answers on that subset, but the layers abstain on 5 of 55
  questions it had answered correctly (54.5% to 45.5%). Most of that comes from L2 at t_nf 0.05. For the fine-tuned model the
  layers are probably too strict; re-tuning them is a val-only decision for a later phase.
- Not yet fixed: router gaps for general legal questions, the filter path, and briefs. Fine-tuning did not help with these
  and made briefs and raw filter votes worse.
- Training: dev loss 0.0854 (step 100), 0.0588, 0.0479, 0.0444, 0.0441 (step 436). It flattened over the last 36 steps.
  Train loss fell to 0.017, 2.5x below dev. The dev set is 120 examples drawn from the same templates as train, so it is a weak
  overfitting check; the val/test numbers above are the real test.
