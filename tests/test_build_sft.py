"""Tests for the Phase 5 SFT data (build_sft.py): no leakage, targets are valid, templates are new.

Most tests read data/sft/*.jsonl, so run `uv run python -m archive_assistant.build_sft` first.
The determinism test rebuilds a tiny slice and needs the bge embedder + Qwen tokenizer (marked `model`).
"""

import json
import re
from pathlib import Path

import pytest

from archive_assistant import answer as ans
from archive_assistant import build_sft as bs
from archive_assistant.eval_questions import (
    ASKABLE,
    EXTRA_ASKABLE,
    OBLIGATIONS,
    OFF_TOPIC,
    OUTSIDE_CUAD,
    read_jsonl,
)
from archive_assistant.evidence import verify_quote
from archive_assistant.ingest import PROCESSED

SFT = Path("data/sft")


def load(name: str) -> list[dict]:
    path = SFT / name
    if not path.exists():
        pytest.skip(f"{path} missing: run `uv run python -m archive_assistant.build_sft`")
    return read_jsonl(path)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return load("train.jsonl") + load("dev.jsonl")


@pytest.fixture(scope="module")
def split() -> dict:
    return json.loads((PROCESSED / "split.json").read_text())


@pytest.fixture(scope="module")
def spans() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for s in read_jsonl(PROCESSED / "spans.jsonl"):
        out.setdefault((s["doc_id"], s["category"]), []).append(s)
    return out


def question_of(r: dict) -> str:
    user = r["messages"][-2]["content"]
    if r["task"] == "answer":
        return user.rsplit("\n\nQuestion: ", 1)[1]
    return user.split("\n\n", 1)[0].removeprefix("Question: ")


def test_only_train_contracts_and_dev_is_disjoint(rows, split) -> None:
    train_ids = {r["doc_id"] for r in load("train.jsonl")}
    dev_ids = {r["doc_id"] for r in load("dev.jsonl")}
    assert dev_ids and train_ids
    assert (train_ids | dev_ids) <= set(split["train"])
    assert not (train_ids | dev_ids) & (set(split["val"]) | set(split["test"]))
    assert not train_ids & dev_ids  # held out by contract


def test_refusal_targets_are_exactly_not_found_json(rows) -> None:
    answers = [r for r in rows if r["task"] == "answer"]
    for r in answers:
        target = r["messages"][-1]["content"]
        if r["kind"] != "answerable":
            assert target == '{"answer": "not_found", "citations": []}', r["kind"]
        else:
            assert json.loads(target)["answer"] != "not_found"
    refusals = sum(r["kind"] != "answerable" for r in answers)
    assert 0.4 <= refusals / len(answers) <= 0.6


def test_answerable_quotes_verify_against_passage_and_gold_span(rows, spans) -> None:
    checked = 0
    for r in rows:
        if r["task"] != "answer" or r["kind"] != "answerable":
            continue
        target = json.loads(r["messages"][-1]["content"])
        (cit,) = target["citations"]
        user = r["messages"][-2]["content"]
        assert cit["doc_id"] == r["doc_id"]
        assert verify_quote(cit["quote"], user) is not None  # inside the passages the model sees
        assert len(cit["quote"]) <= bs.QUOTE_MAX_CHARS
        gold = spans[(r["doc_id"], r["category"])]
        assert any(verify_quote(cit["quote"], s["text"]) for s in gold)  # a piece of CUAD's gold span
        checked += 1
    assert checked > 0


def test_refusal_prompts_do_not_hide_the_answer(rows, spans) -> None:
    """retrieval_miss: no gold span's quote is visible; absent_clause: the category has no span at all."""
    for r in rows:
        if r["task"] != "answer":
            continue
        user = r["messages"][-2]["content"]
        gold = spans.get((r["doc_id"], r["category"]), [])
        if r["kind"] == "absent_clause":
            assert not gold
        if r["kind"] == "retrieval_miss":
            assert gold
            for s in gold:
                piece = " ".join(s["text"].split())[:80]
                assert piece not in " ".join(user.split())


def test_verify_targets_and_prompt_format(rows) -> None:
    verifies = [r for r in rows if r["task"] == "verify"]
    assert verifies
    for r in verifies:
        assert r["messages"][-1]["content"] in {"yes", "no"}
        assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
        assert r["messages"][0]["content"].endswith("Answer yes or no.") or r["messages"][0]["content"].endswith(
            'is "no". Answer yes or no.')
    labels = [r["messages"][-1]["content"] for r in verifies]
    assert 0.4 <= labels.count("no") / len(labels) <= 0.6


def test_prompts_use_the_runtime_builders(rows) -> None:
    for r in rows:
        if r["task"] == "answer":
            assert r["messages"][0] == {"role": "system", "content": ans.SYSTEM_PROMPT}
            assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]


def eval_template_regexes() -> list[re.Pattern]:
    templates = [t for d in ASKABLE.values() for t in d["qa"]]
    templates += [t for ts in EXTRA_ASKABLE.values() for t in ts]
    templates += [t for ts in OBLIGATIONS.values() for t in ts]
    templates += [t for t, _ in OUTSIDE_CUAD]
    return [re.compile(re.escape(t).replace(re.escape("{ref}"), ".+")) for t in templates]


def test_templates_are_disjoint_from_eval_templates() -> None:
    eval_regexes = eval_template_regexes()
    eval_off_topic = set(OFF_TOPIC)
    for cat, templates in bs.TEMPLATES.items():
        assert 3 <= len(templates) <= 4, cat
        for t in templates:
            q = t.format(ref="HAL-2001-0001 (our supply agreement)")
            assert not any(rx.search(q) for rx in eval_regexes), q
            assert not any(rx.search(t.replace("{ref}", "X")) for rx in eval_regexes), t
    assert not set(bs.OFF_TOPIC_SFT) & eval_off_topic


def test_no_sft_question_equals_or_contains_eval_text(rows) -> None:
    eval_questions: set[str] = set()
    for name in ("questions_test.jsonl", "questions_val.jsonl"):
        eval_questions |= {q["question"] for q in read_jsonl(Path("data/eval") / name)}
    eval_regexes = eval_template_regexes()
    for r in rows:
        q = question_of(r)
        assert q not in eval_questions
        assert not any(e in q for e in eval_questions)
        assert not any(rx.search(q) for rx in eval_regexes), q


def test_short_answer_and_quote_helpers() -> None:
    quote = bs.choose_quote("This Agreement shall be governed by the laws of the State of New York, "
                            "without regard to conflicts. Another sentence follows here.", "Governing Law")
    assert quote is not None and quote.startswith("This Agreement shall be governed")
    assert bs.short_answer("Governing Law", quote) == "Governed by the laws of New York."
    assert bs.short_answer("Insurance", "Each party shall carry insurance.") == "Each party shall carry insurance."


def test_answers_have_no_yes_prefix_and_no_odd_first_char(rows) -> None:
    for r in rows:
        if r["task"] == "answer" and r["kind"] == "answerable":
            answer = json.loads(r["messages"][-1]["content"])["answer"]
            assert not answer.startswith(("Yes. ", "No. ")) and answer[0] not in "(\""


def test_held_out_near_miss_categories_absent_from_near_miss_examples(rows) -> None:
    for r in rows:
        if r["kind"].startswith("near_miss"):
            assert r["category"] not in bs.HELD_OUT_NEAR_MISS
    assert any(r["category"] in bs.HELD_OUT_NEAR_MISS and r["kind"] == "answerable" for r in rows)


def test_term_retrieval_misses_and_off_topic_variety(rows) -> None:
    term = {r["category"] for r in rows if r["kind"] == "retrieval_miss"} & set(bs.TERM_CATEGORIES)
    assert term == set(bs.TERM_CATEGORIES)
    off = {question_of(r) for r in rows if r["kind"] == "off_topic"}
    assert len(off) >= 50


def ngrams(text: str) -> set[int]:  # independent re-implementation of the full-text hashing
    import zlib
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return {zlib.crc32(norm[i:i + 8].encode()) for i in range(max(1, len(norm) - 7))}


def test_no_sft_contract_is_a_full_text_sibling_of_val_or_test(rows, split) -> None:
    texts = {c["doc_id"]: c["text"] for c in read_jsonl(PROCESSED / "contracts.jsonl")}
    held = {d: ngrams(texts[d]) for d in split["val"] + split["test"]}
    for doc in sorted({r["doc_id"] for r in rows}):
        a = ngrams(texts[doc])
        for o, b in held.items():
            if min(len(a), len(b)) / max(len(a), len(b)) < bs.SIBLING_JACCARD:
                continue  # Jaccard <= small/big
            jac = len(a & b) / len(a | b)
            assert jac < bs.SIBLING_JACCARD, (doc, o, jac)


@pytest.mark.model
def test_build_is_deterministic() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ans.MODEL_NAME)
    data = bs.load_data(lambda t: len(tok(t)["input_ids"]), tok)
    a = bs.build_all(data, scale=0.01)
    b = bs.build_all(data, scale=0.01)
    assert a == b
    assert a[0] or a[1]
