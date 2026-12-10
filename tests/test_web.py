"""Model-free tests for the web API: archive endpoints, question validation, the page itself."""

import pytest

from archive_assistant import web

pytestmark = pytest.mark.skipif(not web.SPANS_PATH.exists(), reason="needs the processed data (run ingest)")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    return TestClient(web.create_app(load_model=False))  # no model: archive + validation only


def test_page_and_static_files_are_served(client) -> None:
    assert "Contract Archive Assistant" in client.get("/").text
    for f in ("app.js", "style.css"):
        r = client.get(f"/static/{f}")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"


def test_contract_list_and_detail(client) -> None:
    rows = client.get("/api/contracts").json()
    assert len(rows) == 509
    doc = client.get(f"/api/contracts/{rows[0]['doc_id']}").json()
    text = doc["text"]
    for s in doc["spans"]:  # labelled spans point inside the text
        assert 0 <= s["start"] < s["end"] <= len(text)
    # suggested questions: clauses it has vs. lacks never overlap, and all name this contract
    has = {s["category"] for s in doc["suggestions"]["has"]}
    lacks = {s["category"] for s in doc["suggestions"]["lacks"]}
    assert not has & lacks
    assert all(rows[0]["doc_id"] in s["question"] for s in doc["suggestions"]["has"])


def test_unknown_contract_is_404(client) -> None:
    assert client.get("/api/contracts/HAL-1900-0001").status_code == 404


def test_question_validation(client) -> None:
    assert client.post("/api/ask", json={"question": "   "}).status_code == 400
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 400


def test_overview_has_presets_and_results(client) -> None:
    o = client.get("/api/overview").json()
    assert o["n_contracts"] == 509
    assert {p["expect"] for p in o["presets"]} == {"answer", "refuse"}
