"""Rule-based question router (Phase 3). No LLM, no gold labels: question text + archive metadata only.

Where it sits: first step of every query. It decides (a) what KIND of question this is,
(b) which contracts to search (a doc filter, or the whole archive), and (c) whether to give up
right away. Abstaining here is the cheapest, safest "not found in the archive": if the question
names a contract we do not hold, or is not about contracts at all, no retrieval score can make
an answer trustworthy.

Order of the rules matters, and mirrors "most specific signal first":
  1. a named contract (doc ID or "our agreement with X")  -> that doc, or unknown_contract
  2. archive-wide wording ("which of our contracts ...")  -> filter (+ metadata filters)
  3. no contract vocabulary at all                         -> off_topic
  4. obligations keywords / "summarize"                    -> obligations / brief
  5. everything else                                       -> qa
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

Meta = dict[str, dict[str, Any]]  # doc_id -> {department, contract_type, date, counterparty, parties, ...}

DOC_ID_RE = re.compile(r"\bHAL-\d{4}-\d{4}\b")
# "our agreement with X": used to know the user is naming a counterparty even if X is not ours.
COUNTERPARTY_CUE_RE = re.compile(r"\b(?:agreement|contract)s? with\b", re.IGNORECASE)
ARCHIVE_WIDE_RE = re.compile(
    r"\bwhich\b[^?]*\b(?:contracts?|agreements?)\b"
    r"|\b(?:do we have|are there)\b[^?]*\b(?:any|an)\b[^?]*\b(?:contracts?|agreements?)\b"
    r"|\b(?:list|show)\s+(?:all|every)\b",
    re.IGNORECASE)
OBLIGATIONS_RE = re.compile(
    r"\bexpir\w*|\brenew\w*|\bnotice\b|\bterm of\b|\binitial term\b|\bthe term\b", re.IGNORECASE)
BRIEF_RE = re.compile(r"\bsummari[sz]e\b|\bbrief\b|\boverview\b", re.IGNORECASE)

# Any of these means "this is plausibly a contract question". Deliberately small and lexical.
CONTRACT_VOCAB_RE = re.compile(
    r"agreement|contract|clause|licen[sc]|terminat|renew|expir|part(?:y|ies)|liabilit|indemn|"
    r"warrant|assign|governing law|confidential|exclusiv|non-?compete|solicit|obligation|"
    r"notice|audit|insurance|intellectual property|covenant|royalt|supplier|distributor|"
    r"provision|amend|breach", re.IGNORECASE)

DEPARTMENTS = ("Sales", "Procurement", "Legal", "R&D")
# Only "<type word> agreement(s)" counts as a contract type: bare "license" is also a clause
# topic ("include a license grant") and must not become a type filter.
TYPE_WORDS = {
    "distribution": "Distribution",
    "marketing": "Marketing/Reseller/Sponsorship",
    "reseller": "Marketing/Reseller/Sponsorship",
    "sponsorship": "Marketing/Reseller/Sponsorship",
    "services": "Services/Consulting",
    "service": "Services/Consulting",
    "consulting": "Services/Consulting",
    "joint venture": "Joint Venture/Collaboration",
    "collaboration": "Joint Venture/Collaboration",
    "license": "License",
    "licence": "License",
    "supply": "Supply/Manufacturing",
    "manufacturing": "Supply/Manufacturing",
    "development": "Development",
    "outsourcing": "Outsourcing",
    "franchise": "Franchise",
}
TYPE_RE = re.compile(
    r"\b(" + "|".join(sorted(TYPE_WORDS, key=len, reverse=True)) + r")\s+(?:agreement|contract)s?\b",
    re.IGNORECASE)
DEPT_RE = re.compile(r"\b(Sales|Procurement|Legal|R&D)\s+(?:contracts?|agreements?)\b")
BEFORE_RE = re.compile(r"\b(?:before|prior to|earlier than)\s+((?:19|20)\d\d)\b", re.IGNORECASE)
AFTER_RE = re.compile(r"\b(?:after|later than)\s+((?:19|20)\d\d)\b", re.IGNORECASE)
FROM_RE = re.compile(r"\b(?:from|since|starting)\s+((?:19|20)\d\d)\b", re.IGNORECASE)
IN_RE = re.compile(r"\b(?:in|during)\s+((?:19|20)\d\d)\b", re.IGNORECASE)

def word_set(text: str) -> frozenset[str]:
    """Readable way to write a long word list."""
    return frozenset(text.split())


MIN_NAME_CHARS = 4  # ignore tiny party names ("Inc", "LLC") that would match by accident

# CUAD "parties" often include defined roles ("Developer", "Recipient"). They are not company
# names and appear in ordinary questions ("the Developer's obligations"), so they must never
# select a contract.
ROLE_WORDS = word_set(
    "the a an developer operator adviser advisor recipient principal executive agency lessor lessee "
    "promoter premier company licensee licensor distributor supplier customer consultant contractor "
    "manufacturer franchisee franchisor sponsor reseller buyer seller purchaser vendor client party "
    "parties owner provider employer employee partner member manager affiliate bank agent "
    "service services group")
# Legal-form suffixes (normalized tokens): carry no identity, so a name made only of
# suffixes and role words ("Licensee Co.") is not a company name.
SUFFIX_TOKENS = word_set("inc ltd limited corp corporation llc l plc gmbh s a n v ag co company llp lp")
_SUFFIX_RE = (r"(?:Inc|Ltd|Limited|Corp|Corporation|LLC|L\.L\.C|plc|PLC|GmbH|S\.A|N\.V|AG|Co|"
              r"Company|LLP|LP)\b\.?")
# A company name in the question: 1-5 Capitalised (or ALL-CAPS) words, then a legal suffix,
# e.g. "Harlow Fenwick Energy Ltd." or "Acme Corp". Case-sensitive on purpose: capitals are
# what distinguishes a name from ordinary prose ("the company").
COMPANY_NAME_RE = re.compile(r"\b(?:[A-Z][\w&'\-]*,?\s+){1,5}" + _SUFFIX_RE + r"(?:,?\s+" + _SUFFIX_RE + r")*")
# Capitalised words that start sentences and are not part of a name ("Does Acme Corp ...").
NON_NAME_LEAD = word_set(
    "what which who whom does do is are can will would should when where how under if our this "
    "that these those and or in on for with between")


@dataclass
class Route:
    kind: str  # qa | obligations | filter | brief | unknown_contract | off_topic
    doc_ids: set[str] | None  # contracts to search; None = whole archive
    filters: dict[str, str] = field(default_factory=dict)  # department / contract_type / date_before / date_after
    reason: str = ""

    @property
    def abstain(self) -> bool:
        return self.kind in ("unknown_contract", "off_topic")


def normalize(text: str) -> str:
    """Lowercase words joined by single spaces: 'Hpil Energytech, Inc.' == 'HPIL ENERGYTECH INC'."""
    return " ".join(re.findall(r"\w+", text.lower()))


def usable_name(name: str) -> bool:
    """A party name may select a contract only if it is a real name, not a role or one bare word.

    Multi-word (a legal suffix such as "Inc" counts as a word) and not made only of role words
    ("Developer", "the Company"). Single words like "Operator" or "Premier" are too ambiguous.
    """
    tokens = normalize(name).split()
    return (len(normalize(name)) >= MIN_NAME_CHARS and len(tokens) >= 2
            and not all(t in ROLE_WORDS or t in SUFFIX_TOKENS for t in tokens))


def find_company_names(question: str) -> list[str]:
    """Spans of the question that look like a company name (capitalised words + legal suffix)."""
    names = []
    for m in COMPANY_NAME_RE.finditer(question):
        words = m.group(0).split()
        while words and normalize(words[0]) in NON_NAME_LEAD:
            words.pop(0)  # sentence-initial "Does"/"What" is not part of the name
        span = " ".join(words)
        if usable_name(span):  # drops "The Company", "Licensee Co." and bare suffixes
            names.append(span)
    return names


def match_counterparty(question: str, meta: Meta) -> list[str]:
    """doc_ids whose counterparty (preferred) or any party name appears in the question."""
    q = f" {normalize(question)} "
    by_counterparty: list[str] = []
    by_party: list[str] = []
    for doc_id, m in meta.items():
        cp = normalize(m.get("counterparty") or "")
        if usable_name(cp) and f" {cp} " in q:
            by_counterparty.append(doc_id)
            continue
        for party in m.get("parties") or []:
            p = normalize(party)
            if usable_name(p) and f" {p} " in q:
                by_party.append(doc_id)
                break
    return by_counterparty or by_party


def parse_filters(question: str) -> dict[str, str]:
    """Metadata filters with the SAME semantics as data/eval/README.md: bounds are exclusive.

    date_before=Y-01-01 means date < Y-01-01 ("before 2013" = up to Dec 2012);
    date_after=Y-12-31 means date > Y-12-31 ("after 2013" = from Jan 2014).
    "from 2012" is inclusive of 2012, so it becomes date_after=2011-12-31.
    """
    f: dict[str, str] = {}
    if m := DEPT_RE.search(question):
        f["department"] = m.group(1)
    if m := TYPE_RE.search(question):
        f["contract_type"] = TYPE_WORDS[m.group(1).lower()]
    if m := BEFORE_RE.search(question):
        f["date_before"] = f"{m.group(1)}-01-01"
    if m := AFTER_RE.search(question):
        f["date_after"] = f"{m.group(1)}-12-31"
    elif m := FROM_RE.search(question):
        f["date_after"] = f"{int(m.group(1)) - 1}-12-31"
    elif m := IN_RE.search(question):
        y = int(m.group(1))
        f["date_after"] = f"{y - 1}-12-31"
        f["date_before"] = f"{y + 1}-01-01"
    return f


def matches_filters(m: dict[str, Any], filters: dict[str, str]) -> bool:
    """Same rule the eval gold uses; ISO dates compare correctly as strings."""
    return (
        ("department" not in filters or m["department"] == filters["department"])
        and ("contract_type" not in filters or m["contract_type"] == filters["contract_type"])
        and ("date_before" not in filters or m["date"] < filters["date_before"])
        and ("date_after" not in filters or m["date"] > filters["date_after"])
    )


def doc_kind(question: str) -> str:
    """Question kind once we know it is about one contract."""
    if BRIEF_RE.search(question):
        return "brief"
    if OBLIGATIONS_RE.search(question):
        return "obligations"
    return "qa"


def route(question: str, meta: Meta) -> Route:
    """Route a question given the metadata of the archive being searched (doc_id -> meta)."""
    # 1. A doc ID is the strongest signal. A well-formed ID we do not hold must NOT fall back to
    #    "search everything": that is how a confident answer from the wrong contract happens.
    ids = DOC_ID_RE.findall(question)
    if ids:
        missing = [d for d in ids if d not in meta]
        if missing:
            return Route("unknown_contract", None, {}, f"doc id not in archive: {missing[0]}")
        return Route(doc_kind(question), set(ids), {}, f"doc id {ids[0]}")

    # 2. "our agreement with X": match X against counterparty / party names.
    hits = match_counterparty(question, meta)
    if len(hits) == 1:
        return Route(doc_kind(question), set(hits), {}, f"counterparty match {hits[0]}")
    if len(hits) > 1:
        # Ambiguous: guessing one risks answering from the wrong contract, so abstain.
        return Route("unknown_contract", None, {}, f"ambiguous counterparty ({len(hits)} contracts)")
    # A named company that matches nothing we hold beats archive-wide wording: "which of our
    # agreements with Unknown Co. Ltd. ..." is about a contract we do not have, and answering it
    # from other contracts is the confident-wrong failure the project must avoid.
    if names := find_company_names(question):
        return Route("unknown_contract", None, {}, f"company not in archive: {names[0]}")
    if COUNTERPARTY_CUE_RE.search(question) and not ARCHIVE_WIDE_RE.search(question):
        return Route("unknown_contract", None, {}, "counterparty not in archive")

    # 3. Archive-wide wording.
    if ARCHIVE_WIDE_RE.search(question):
        filters = parse_filters(question)
        return Route("filter", None, filters, "archive-wide wording")

    # 4. Nothing contract-like at all: not our job.
    if not CONTRACT_VOCAB_RE.search(question):
        return Route("off_topic", None, {}, "no contract reference or vocabulary")

    # 5. Contract-flavoured question with no named contract: search the whole archive.
    return Route(doc_kind(question), None, {}, "no contract named; searching whole archive")
