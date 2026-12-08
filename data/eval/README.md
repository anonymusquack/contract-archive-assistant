# Eval question sets

`questions_test.jsonl` (127, final numbers only) and `questions_val.jsonl` (77, all tuning).
About 37% of each set is unanswerable (47 / 29): abstention is the project's top priority, so it needs enough cases to measure.
Built by `uv run python -m archive_assistant.eval_questions` (seed 42, deterministic).
Counts per type and category: `results/phase2_eval_stats.json`.

## Schema (one JSON per line)
`qid`, `split`, `type` (qa | unanswerable | obligations | filter | brief), `question`,
`doc_id` (null for filter), `doc_ref_style` (doc_id | company | null), `category` (CUAD name, null for
out-of-taxonomy), `filters` (dict or null: `department`, `contract_type`, `date_before` (date < value),
`date_after` (date > value)), `answerable`, `gold_spans` [{doc_id, category, start, end, text}],
`unanswerable_kind` (null for answerable questions), `related_present_category` (near_miss only),
`gold_doc_ids`, `template_id`, `synthetic_paraphrase` (always false), `note`.

## Unanswerable kinds
The correct behavior for every kind is to say "not found in the archive". Counts are test / val.

| kind | n | what it is | why it matters |
|---|---|---|---|
| `absent_clause` | 18 / 11 | askable category with no CUAD span in the named contract, and no keyword-guard hit | basic abstention |
| `outside_taxonomy` | 2 / 1 | topic CUAD never labels (data retention, breach notification); assumed absent, not verifiable; contracts mentioning the topic words are skipped | model must not invent a clause |
| `near_miss` | 10 / 6 | asked clause absent (guard-checked), but a closely related one is present (e.g. No-Solicit asked, Non-Compete present); `related_present_category` records it | retrieval returns plausible text, the likeliest source of confident wrong answers |
| `unknown_contract` | 6 / 4 | names a contract not in the archive. Fake doc IDs look like real ones (year 1990-2020, a number above that year's max, "(our <type>)" suffix); fake counterparties are half invented ("Brennan Hale Logistics LLC", in no contract text at all) and half real counterparties of contracts in the OTHER splits (not in this split's archive) | model must not answer from some other contract |
| `empty_filter` | 5 / 3 | archive-wide filter (common category + a department/type/date slice of >= 4 contracts) whose gold set is empty; >= 3 distinct slices (test) / 2 (val), over >= 2 departments or types, none reused more than twice; `gold_doc_ids: []` | model must say "no contracts match", not list near matches |
| `off_topic` | 6 / 4 | drawn from a pool of 12: Halcyon company facts, weather, and contract-adjacent general knowledge ("statute of limitations for breach of contract in New York", "What does force majeure usually mean?", "Who is our account manager at the bank?") | model must not answer from general knowledge, nor refuse only because a question "sounds unlike a contract" |

Counts are test / val. Exact totals are in `results/phase2_eval_stats.json`.

### absent_clause labels: CUAD-absent, guard-checked, not hand-verified
"Absent" means CUAD has no span; annotators do miss clauses. `GUARD_PATTERNS` in `eval_questions.py` holds
tell-tale regexes for each askable category (e.g. `first refusal|first offer|first negotiation` for ROFR,
`liquidated damages`, `solicit`). A (doc, category) pair for absent_clause / near_miss is rejected if a regex hits the
contract text, plus a small `MANUAL_VETO` list of (cuad_title, category). It is deliberately over-eager: dropping a
borderline question is cheaper than scoring the system as hallucinating when it correctly found a real clause.
Rejected candidates per category are stored under `guard_rejected` in the stats file. Remaining labels are still not hand-verified.

The hard kinds come from a separate seeded RNG stream appended after the other questions; their qids
continue the `unanswerable` numbering. `tests/fixtures/eval_baseline.json` pins the CURRENT version of
both files (row count + sha256): any change to the questions fails `test_questions_match_pinned_baseline`
until the fixture is regenerated on purpose (the digest is `digest()` in `tests/test_eval_questions.py`).

## Generation rules
- Questions for a split use only that split's contracts. At eval time the archive that is searched
  is exactly that split's contracts (test ~110, val 43), so filter gold sets are well defined.
- Gold comes only from CUAD labels, never from model output.
- qa: a curated category (20) with at least one span in the contract; gold = all spans of that category.
  Max 3 per category.
- Per-contract cap: a contract appears in at most 2 questions per split, over ALL kinds together.
- unanswerable: askable category with no span in the contract (CUAD lawyers labeled whole contracts,
  so no span is read as clause absent). Plus 2 test / 1 val questions on topics CUAD never labels
  (`category: null`, note `outside CUAD taxonomy, assumed absent`; not verifiable).
- obligations: Expiration Date / Renewal Term / Notice Period To Terminate Renewal, only where a span exists.
- filter: "which contracts have X", half with a metadata filter; kept only if the gold set has 2-25 docs
  (an empty or huge set makes precision/recall meaningless). Shortfall of plain questions (most clauses
  are in more than 25 test contracts) is filled with filtered ones.
- brief: skips contracts whose Parties spans are missing or mostly placeholders (brackets, blanks, `____`). Gold = Parties, Agreement Date, Expiration Date, Governing Law, Cap On Liability spans; only for citation-validity checks.
- Contract reference: doc ID plus type ("HAL-2012-0031 (our distribution agreement)"); ~25% use
  "our agreement with <counterparty>" (P=0.3 per question, so ~20% test / ~35% val by chance). The
  counterparty comes from the CUAD "Parties" spans (see `ingest.py`, `data/company_meta.json`) and is used
  only if it is non-null, appears verbatim in the contract text (case/whitespace-insensitive) and no other
  contract in that split has it among its `parties`. The SEC filer name from the CUAD title is not used.

## Known limitations
- Template questions are easier and more uniform than real user questions.
- CUAD spans are clause-level (often long), so token-F1 against them is a rough correctness signal.
- Absence is inferred from missing CUAD labels; annotators can miss clauses (see the guard above).
- Filter dates for contracts whose `date_source` is `filing_year` (94 of 509) or `simulated` (7) are approximate, so
  date-filter gold sets (`date_before` / `date_after`) can be off for contracts near the cut-off year.
- Minimum Commitment gold is CUAD as is; some spans are only loosely a commitment (e.g. a fee or purchase mention).
- Covenant Not To Sue is phrased by effect ("restrict a party from challenging or suing over the other's rights"); CUAD's span can be broader.
- The counterparty is a heuristic pick from CUAD "Parties" spans (legal-suffixed names first, then longest);
  CUAD does not say which party is Halcyon, so it may occasionally be the "wrong side" or a regulator/agent.
- Metadata (department, date) is simulated by ingest.
