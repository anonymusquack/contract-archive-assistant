"""Model-free tests for the demo layer: router-level abstentions and the showcase questions."""

import importlib.util
import json
from pathlib import Path

import pytest

from archive_assistant import answer as ans
from archive_assistant.assistant import META_PATH, Assistant, ask
from archive_assistant.router import route

_spec = importlib.util.spec_from_file_location("ask", Path("scripts/ask.py"))
assert _spec and _spec.loader
_ask_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ask_script)
PRESETS = _ask_script.PRESETS

pytestmark = pytest.mark.skipif(not META_PATH.exists(), reason="needs data/company_meta.json")


def fake_assistant() -> Assistant:
    """No model and no index: enough for questions that never reach retrieval."""
    meta = json.loads(META_PATH.read_text())["docs"]
    lm = ans.LM(model=None, tok=None, name="fake", device="cpu", dtype="fp32")
    return Assistant(lm, archive=None, contracts={}, meta=meta, config="D",  # type: ignore[arg-type]
                     thresholds={"t_nf": 0.05, "t_sup": 0.1, "t_filter": 1.01})


def test_off_topic_is_stopped_by_the_router() -> None:
    out = ask(fake_assistant(), "Who is the CEO of Halcyon?")
    assert out["answer"] == "not found in the archive"
    assert out["abstained_by"] == "L0"


def test_unknown_company_is_stopped_by_the_router() -> None:
    out = ask(fake_assistant(), "Does our agreement with Sandoval Wire & Cable Co. assign ownership of IP?")
    assert out["abstained_by"] == "L0"


def test_filter_questions_are_switched_off() -> None:
    out = ask(fake_assistant(), "Which of our supply agreements include uncapped liability?")
    assert out["abstained_by"] == "filter-off"


def test_presets_route_as_their_notes_say() -> None:
    """The preset notes promise router behaviour; keep them true if the router or metadata change."""
    meta = json.loads(META_PATH.read_text())["docs"]
    for question, note in PRESETS:
        r = route(question, meta)
        if "router (L0)" in note:
            assert r.abstain, question
        else:
            assert not r.abstain and r.kind != "filter", question
