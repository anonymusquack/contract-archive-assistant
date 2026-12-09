"""Tests for answer.py: JSON parsing, the L2 token-prefix logic (real tokenizer), and `decide`.

Tests marked `model` need the Qwen tokenizer/model in the HF cache and are skipped by default;
run them with `uv run pytest -m model`."""

import pytest

from archive_assistant import answer as ans
from archive_assistant.evidence import NOT_FOUND

GOOD = ('{"answer": "30 days notice", "citations": [{"doc_id": "HAL-2001-0001", "section": "4.2", '
        '"quote": "Either party may terminate on thirty (30) days written notice."}]}')


# ---------------------------------------------------------------- parse_answer

def test_parse_clean_json():
    p = ans.parse_answer(GOOD)
    assert not p.parse_error and not p.not_found
    assert p.answer == "30 days notice" and p.citations[0].doc_id == "HAL-2001-0001"


def test_parse_code_fence_and_stray_text():
    p = ans.parse_answer("Sure! Here you go:\n```json\n" + GOOD + "\n```\nHope that helps {not json}")
    assert not p.parse_error and p.answer == "30 days notice"


def test_parse_not_found_forms():
    for text in ('{"answer": "not_found", "citations": []}', '{"answer": "Not found", "citations": []}'):
        p = ans.parse_answer(text)
        assert p.not_found and not p.parse_error and p.citations == []


def test_parse_garbage_is_not_found_with_flag():
    for text in ("", "I cannot say.", '{"foo": 1}', '{"answer": 5}'):
        p = ans.parse_answer(text)
        assert p.not_found and p.parse_error, text


def test_parse_first_valid_object_wins_and_bad_citation_entries_are_kept_as_failures():
    p = ans.parse_answer('{"x": 1} {"answer": "a", "citations": ["oops", {"quote": "q"}]} {"answer": "b"}')
    assert p.answer == "a" and len(p.citations) == 2
    assert p.citations[0].quote == "" and p.citations[1].quote == "q"


# ---------------------------------------------------------------- tokenizer logic (real tokenizer, no model)

@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(ans.MODEL_NAME)
    except OSError:
        pytest.skip("tokenizer not available offline")


@pytest.mark.model
def test_not_found_token_ids_are_prefixes_of_not_found(tok):
    ids = ans.not_found_token_ids(tok)
    texts = {tok.convert_ids_to_tokens(i) for i in ids}
    assert "not" in texts
    assert all("not_found".startswith(t) and len(t) >= 3 for t in texts)
    assert not texts & {"no", "n", "note", "Not", "nothing"}


@pytest.mark.model
def test_first_token_of_a_not_found_reply_is_counted_and_a_real_answer_is_not(tok):
    def first_token_after_prefix(reply: str) -> int:
        prefix = tok.encode(ans.ANSWER_PREFIX, add_special_tokens=False)
        full = tok.encode(ans.ANSWER_PREFIX + reply, add_special_tokens=False)
        assert full[: len(prefix)] == prefix  # the forced prefix tokenizes the same inside a full reply
        return full[len(prefix)]
    assert first_token_after_prefix('not_found", "citations": []}') in ans.not_found_token_ids(tok)
    assert first_token_after_prefix('The notice period is 30 days"') not in ans.not_found_token_ids(tok)
    assert first_token_after_prefix('no more than 30 days"') not in ans.not_found_token_ids(tok)


@pytest.mark.model
def test_yes_no_ids(tok):
    yes, no = ans.yes_no_token_ids(tok)
    assert tok.encode("yes", add_special_tokens=False)[0] in yes
    assert tok.encode("No", add_special_tokens=False)[0] in no and not set(yes) & set(no)


@pytest.mark.model
def test_chat_text_disables_thinking(tok):
    text = ans.chat_text(tok, "SYS", "USER")
    assert text.endswith("<think>\n\n</think>\n\n") and "SYS" in text


# ---------------------------------------------------------------- decide, every layer

def cit(verified: bool = True, p_sup: float | None = 0.9) -> dict:
    c = {"doc_id": "D", "section": "1", "quote": "q", "verified": verified, "p_supports": p_sup if verified else None}
    return c


def record(**kw) -> dict:
    base = {"abstain_l0": False, "p_not_found": 0.1, "model_not_found": False, "parse_error": False,
            "answer": "yes it does", "citations": [cit()]}
    return {**base, **kw}


T = {"t_nf": 0.5, "t_sup": 0.5}


@pytest.mark.parametrize("layers_on", [True, False])
def test_l0_applies_in_both_modes(layers_on):
    d = ans.decide(record(abstain_l0=True), T, layers_on)
    assert d["abstained_by"] == "L0" and d["answer"] == NOT_FOUND


def test_answered_when_everything_passes():
    d = ans.decide(record(), T, True)
    assert d["abstained_by"] is None and d["answer"] == "yes it does" and len(d["citations"]) == 1


def test_l2_abstains_only_with_layers_on():
    r = record(p_not_found=0.8)
    assert ans.decide(r, T, True)["abstained_by"] == "L2"
    assert ans.decide(r, T, False)["abstained_by"] is None  # layers off: model answer as is


def test_model_not_found_and_parse_error():
    assert ans.decide(record(model_not_found=True), T, True)["abstained_by"] == "model"
    assert ans.decide(record(model_not_found=True, parse_error=True), T, False)["abstained_by"] == "parse"


def test_l3_drops_unverified_and_abstains_when_none_left():
    r = record(citations=[cit(False)])
    assert ans.decide(r, T, True)["abstained_by"] == "L3"
    off = ans.decide(r, T, False)  # layers off: answered with the unverified citation
    assert off["abstained_by"] is None and len(off["citations"]) == 1
    mixed = ans.decide(record(citations=[cit(False), cit(True, 0.9)]), T, True)
    assert len(mixed["citations"]) == 1 and mixed["citations"][0]["verified"]


def test_l4_keeps_only_supported_citations():
    r = record(citations=[cit(True, 0.2), cit(True, 0.9)])
    d = ans.decide(r, T, True)
    assert len(d["citations"]) == 1 and d["citations"][0]["p_supports"] == 0.9
    assert ans.decide(record(citations=[cit(True, 0.2)]), T, True)["abstained_by"] == "L4"


def test_answer_without_any_citation_is_abstained_by_l3():
    assert ans.decide(record(citations=[]), T, True)["abstained_by"] == "L3"


def test_decide_filter_thresholds():
    cands = [{"doc_id": "A", "p_yes_max": 0.9, "chunk": {"chunk_id": "c", "section": "1", "start": 0, "end": 5}},
             {"doc_id": "B", "p_yes_max": 0.6, "chunk": {"chunk_id": "d", "section": "2", "start": 1, "end": 6}}]
    rec = {"kind": "filter", "abstain_l0": False, "candidates": cands}
    assert ans.decide(rec, {"t_filter": 0.8}, True)["doc_ids"] == ["A"]
    assert ans.decide(rec, {"t_filter": 0.8}, False)["doc_ids"] == ["A", "B"]  # off: raw vote >= 0.5
    none = ans.decide(rec, {"t_filter": 0.99}, True)
    assert none["doc_ids"] == [] and none["answer"] == ans.NO_MATCH


def test_resolve_passage_label_to_doc_id():
    passages = [{"doc_id": "HAL-1"}, {"doc_id": "HAL-2"}]
    assert ans.resolve_doc_id("P2", passages) == "HAL-2"
    assert ans.resolve_doc_id("[p1]", passages) == "HAL-1"
    assert ans.resolve_doc_id("P3", passages) == "P3"  # no such passage: stays invalid, L3 rejects it
    assert ans.resolve_doc_id("HAL-9", passages) == "HAL-9"


# ---------------------------------------------------------------- lenient parsing

MALFORMED = ('{"answer": "The warranty lasts for the term.", "citations": [{"doc_id": "P3", "section": "9.1 Term.", '
             '"quote": "The initial period of this Agreement shall commence upon the Effective Date. '
             'Thereafter it shall remain in effect until such Services have been completed or discharged."]}]}')


def test_lenient_salvages_the_malformed_ending_seen_in_the_local_run():
    p = ans.parse_answer(MALFORMED)  # strict JSON fails on `"]}]}`
    assert p.lenient and not p.parse_error and not p.not_found
    assert p.answer == "The warranty lasts for the term."
    assert len(p.citations) == 1
    c = p.citations[0]
    assert (c.doc_id, c.section) == ("P3", "9.1 Term.")
    assert c.quote.startswith("The initial period") and c.quote.endswith("completed or discharged.")


def test_lenient_multiple_quotes_with_escapes_and_nearby_doc_ids():
    text = ('{"answer": "a", "citations": [{"doc_id": "D1", "section": "1", "quote": "say \\"hi\\" now please ok"}, '
            '{"doc_id": "D2", "quote": "second quote here for sure"} oops')
    p = ans.parse_answer(text)
    assert p.lenient and [c.doc_id for c in p.citations] == ["D1", "D2"]
    assert p.citations[0].quote == 'say "hi" now please ok' and p.citations[1].section == ""


def test_lenient_not_found_answer_and_truncated_quote_and_nothing_usable():
    nf = ans.parse_answer('{"answer": "not_found", "citations": [}')
    assert nf.not_found and nf.lenient and not nf.parse_error
    cut = ans.parse_answer('{"answer": "30 days", "citations": [{"doc_id": "D", "quote": "Either party may term')
    assert cut.lenient and cut.citations == [] and not cut.parse_error  # no quote: L3 will abstain
    assert ans.parse_answer('{"foo": [').parse_error  # nothing to extract
    assert not ans.parse_answer(GOOD).lenient  # clean JSON never takes the lenient path


def test_forced_prefix_reply_is_parsed():
    reply = ans.ANSWER_PREFIX + 'not_found", "citations": []}'
    assert ans.parse_answer(reply).not_found and not ans.parse_answer(reply).parse_error
