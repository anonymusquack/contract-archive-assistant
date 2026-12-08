"""Router tests: rules only, no models."""

from archive_assistant.router import (
    match_counterparty,
    matches_filters,
    normalize,
    parse_filters,
    route,
)

META = {
    "HAL-2010-0001": {"department": "Legal", "contract_type": "License", "date": "2010-05-01",
                      "counterparty": "ACME WIDGETS, INC.", "parties": ["ACME WIDGETS, INC.", "Zed Corp"]},
    "HAL-2014-0002": {"department": "Sales", "contract_type": "Distribution", "date": "2014-01-01",
                      "counterparty": "Globex Ltd.", "parties": ["Globex Ltd."]},
    "HAL-2015-0003": {"department": "Sales", "contract_type": "Distribution", "date": "2015-01-01",
                      "counterparty": "Globex Ltd.", "parties": ["Globex Ltd."]},
}


def test_doc_id_present() -> None:
    r = route("When does HAL-2010-0001 (our license agreement) expire?", META)
    assert (r.kind, r.doc_ids) == ("obligations", {"HAL-2010-0001"})


def test_doc_id_absent_abstains() -> None:
    r = route("What is the governing law of HAL-1999-0042?", META)
    assert r.kind == "unknown_contract" and r.doc_ids is None and r.abstain


def test_counterparty_match_is_normalized() -> None:
    r = route("Does our agreement with Acme Widgets Inc allow termination for convenience?", META)
    assert (r.kind, r.doc_ids) == ("qa", {"HAL-2010-0001"})
    assert match_counterparty("see zed corp", META) == ["HAL-2010-0001"]  # party name also matches
    assert normalize("ACME WIDGETS, INC.") == "acme widgets inc"


def test_unknown_counterparty_abstains() -> None:
    r = route("What insurance is required under our agreement with Vandelay Industries Inc.?", META)
    assert r.kind == "unknown_contract"


def test_ambiguous_counterparty_abstains() -> None:
    # Globex is a party of two contracts: guessing one could cite the wrong contract.
    assert route("Summarize our agreement with Globex Ltd.", META).kind == "unknown_contract"


def test_summarize_and_obligations() -> None:
    assert route("Summarize HAL-2014-0002: parties, term, risks.", META).kind == "brief"
    assert route("What notice is needed to stop HAL-2014-0002 from renewing?", META).kind == "obligations"


def test_filter_parsing_exclusive_dates() -> None:
    assert parse_filters("Which contracts signed before 2013 include X?") == {"date_before": "2013-01-01"}
    assert parse_filters("Which contracts signed after 2016 include X?") == {"date_after": "2016-12-31"}
    assert parse_filters("Which contracts from 2012 include X?") == {"date_after": "2011-12-31"}
    assert parse_filters("Which Legal contracts signed after 2010 include a license grant?") == {
        "department": "Legal", "date_after": "2010-12-31"}
    assert parse_filters("Which of our marketing agreements include audit rights?") == {
        "contract_type": "Marketing/Reseller/Sponsorship"}
    assert parse_filters("Which R&D contracts include X?") == {"department": "R&D"}


def test_filter_route_and_semantics() -> None:
    r = route("Which Sales contracts signed before 2015 include an exclusivity clause?", META)
    assert r.kind == "filter" and r.doc_ids is None
    assert r.filters == {"department": "Sales", "date_before": "2015-01-01"}
    hits = {d for d, m in META.items() if matches_filters(m, r.filters)}
    assert hits == {"HAL-2014-0002"}  # 2015-01-01 is NOT before 2015-01-01 (exclusive)


def test_off_topic() -> None:
    for q in ("Who won the football match yesterday?", "What is a good pasta recipe for four people?"):
        assert route(q, META).kind == "off_topic"


def test_contract_question_without_doc_searches_archive() -> None:
    r = route("What are the typical indemnification limits?", META)
    assert r.kind == "qa" and r.doc_ids is None


def test_unknown_company_name_abstains() -> None:
    for q in (
        "What insurance does Harlow Fenwick Energy Ltd. require?",
        "What is the governing law for Acme Corp?",
        # a named unknown counterparty beats archive-wide wording
        "Which of our agreements with Unknown Co. Ltd. have audit rights?",
    ):
        r = route(q, META)
        assert r.kind == "unknown_contract" and r.abstain, q


def test_known_company_name_restricts_to_doc() -> None:
    r = route("What insurance does Acme Widgets, Inc. require?", META)
    assert r.doc_ids == {"HAL-2010-0001"} and r.kind == "qa"


def test_generic_role_words_do_not_select_a_contract() -> None:
    meta = {**META, "HAL-2016-0004": {
        "department": "Legal", "contract_type": "License", "date": "2016-01-01",
        "counterparty": "Developer", "parties": ["Developer", "Operator", "Premier", "Initech Services Inc"]}}
    for q in ("What are the Developer's obligations after termination?",
              "Does the Operator have audit rights?"):
        r = route(q, meta)
        assert r.doc_ids is None and not r.abstain, q
    # a real multi-word party of the same contract still works
    assert route("Does Initech Services Inc have audit rights?", meta).doc_ids == {"HAL-2016-0004"}
