"""Phase 0: CUAD v1 statistics (SQuAD-format CUAD_v1.json from the HF dataset repo)."""

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO = "theatticusproject/cuad"
REVISION = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"
SRC = Path("data/raw/cuad/CUAD_v1/CUAD_v1.json")
OUT = Path("results/phase0_cuad_stats.json")
TOKENIZER = "Qwen/Qwen3.5-0.8B"


def summary(xs: list[int]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(xs), 1),
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
    }


def main() -> None:
    data = json.loads(SRC.read_text())
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    titles: list[str] = []
    texts: list[str] = []
    cats: list[str] = []
    n_spans = 0
    with_span: Counter[str] = Counter()
    pairs = 0
    no_answer = 0
    spans_per_cat: Counter[str] = Counter()
    qa_per_contract: Counter[int] = Counter()
    for doc in data["data"]:
        assert len(doc["paragraphs"]) == 1
        para = doc["paragraphs"][0]
        titles.append(doc["title"])
        texts.append(para["context"])
        qa_per_contract[len(para["qas"])] += 1
        for qa in para["qas"]:
            cat = qa["id"].split("__")[-1]
            if cat not in cats:
                cats.append(cat)
            pairs += 1
            n = len(qa["answers"])
            n_spans += n
            spans_per_cat[cat] += n
            if n:
                with_span[cat] += 1
            else:
                no_answer += 1
            assert qa["is_impossible"] == (n == 0)
            for a in qa["answers"]:  # offsets must index the context
                assert para["context"][a["answer_start"] :].startswith(a["text"])

    chars = [len(t) for t in texts]
    toks = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    ranked = sorted(cats, key=lambda c: (-with_span[c], c))
    by_title = defaultdict(list)
    by_hash = defaultdict(list)
    for i, (ti, te) in enumerate(zip(titles, texts, strict=True)):
        by_title[ti].append(i)
        # Exact-text hash: the same contract can appear under two titles, and if one copy
        # lands in train and the other in test the test score leaks. Exact match only
        # catches byte-identical copies, not near-duplicates (different whitespace, etc.).
        by_hash[hashlib.sha256(te.encode()).hexdigest()].append(titles[i])
    dup_titles = {k: v for k, v in by_title.items() if len(v) > 1}
    dup_texts = [v for v in by_hash.values() if len(v) > 1]
    # Heuristic "filing stem": CUAD titles look like COMPANY_DATE_FORM-EXHIBIT-TYPE, so the text
    # before the first "-" is the SEC filing; several contracts from one filing are related
    # and should be kept in the same split. Known weaknesses: it is just string splitting,
    # so odd titles give odd stems (e.g. "OLDAPIWIND"), and it misses the same company
    # filing on different dates (different stem) even though those contracts are similar.
    stem = Counter(t.split("-")[0] if "-" in t else t for t in titles)
    out: dict[str, Any] = {
        "source": {
            "sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),  # pins the exact data file
            "repo": REPO,
            "revision": REVISION,
            "file": "CUAD_v1/CUAD_v1.json",
            "json_version": data["version"],
        },
        "tokenizer": TOKENIZER,
        "n_contracts": len(titles),
        "n_categories": len(cats),
        "categories": cats,
        "qas_per_contract_histogram": dict(qa_per_contract),
        "chars": summary(chars),
        "qwen_tokens": summary(toks),
        "total_tokens": sum(toks),
        "contracts_over_32k_tokens": sum(t > 32768 for t in toks),
        "contracts_over_8k_tokens": sum(t > 8192 for t in toks),
        "total_labeled_spans": n_spans,
        "total_contract_category_pairs": pairs,
        "pairs_with_no_answer": no_answer,
        "share_pairs_no_answer": round(no_answer / pairs, 4),
        "contracts_with_span_per_category": {c: with_span[c] for c in ranked},
        "top10_categories": [(c, with_span[c]) for c in ranked[:10]],
        "bottom10_categories": [(c, with_span[c]) for c in ranked[-10:]],
        "spans_per_category": dict(spans_per_cat),
        "duplicate_titles": dup_titles,
        "duplicate_texts_groups": dup_texts,
        "n_duplicate_text_groups": len(dup_texts),
        "titles_sharing_filing_stem": {k: v for k, v in stem.items() if v > 1},
        "plan_comparison": {
            "plan_contracts": 510,
            "plan_categories": 41,
            "contracts_match": len(titles) == 510,
            "categories_match": len(cats) == 41,
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    show = {
        k: v
        for k, v in out.items()
        if k not in ("contracts_with_span_per_category", "spans_per_category")
    }
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
