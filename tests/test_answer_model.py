"""CPU check that L2 read from the first generation step equals the separate forward pass.

Loads the 0.8B model (cached from the HF hub), so it is opt-in: `uv run pytest -m model`.
"""

import pytest

from archive_assistant import answer as ans

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def lm():
    pytest.importorskip("transformers")
    try:
        return ans.load_model(dtype="fp32")
    except OSError:
        pytest.skip("model not available offline")


def test_p_not_found_in_generation_matches_separate_pass(lm):
    passages = [{"doc_id": "HAL-0001", "section": "1", "text": "The Agreement is governed by the laws of Delaware."}]
    prompt = ans.answer_prompt(lm.tok, "Is there a non-solicitation clause?", passages)
    _, _, in_generation = ans.generate_text(lm, prompt, max_new_tokens=2)
    separate = ans.p_not_found(lm, prompt)
    assert 0.0 <= separate <= 1.0
    assert abs(in_generation - separate) < 1e-3, (in_generation, separate)
