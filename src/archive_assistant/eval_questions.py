"""Build the evaluation question sets (Phase 2) from CUAD labels.

Pipeline position: runs after ingest. Reads the fixed split, the processed
spans and the simulated Halcyon metadata, and writes one question file per
split: data/eval/questions_test.jsonl (final numbers only) and
questions_val.jsonl (all tuning).

Ground truth comes ONLY from CUAD labels: a gold span is a CUAD span, and
"unanswerable" means CUAD lawyers labeled the whole contract and found no span
of that category. No model output is ever used. The archive at eval time is
that split's contracts only, so filter questions have a well-defined gold set.

Run: uv run python -m archive_assistant.eval_questions
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from archive_assistant.ingest import META_PATH, PROCESSED, SEED, SPLIT_PATH, _write_jsonl

Record = dict[str, Any]

EVAL_DIR = Path("data/eval")
STATS_PATH = Path("results/phase2_eval_stats.json")

# Question counts per type. Test follows PLAN.md; val is ~60% of it with the same mix.
COUNTS = {
    "test": {"qa": 35, "unanswerable": 18, "outside": 2, "obligations": 20, "filter": 20, "brief": 5},
    "val": {"qa": 21, "unanswerable": 11, "outside": 1, "obligations": 12, "filter": 12, "brief": 3},
}
# Hard unanswerable kinds (owner's top priority: abstain rather than hallucinate). Val is ~60% of test.
HARD_COUNTS = {
    "test": {"near_miss": 10, "unknown_contract": 6, "empty_filter": 5, "off_topic": 6},
    "val": {"near_miss": 6, "unknown_contract": 4, "empty_filter": 3, "off_topic": 4},
}
P_COMPANY_REF = 0.3  # share of single-contract questions that name the company instead of the doc ID
QA_CAP_PER_CATEGORY = 3  # spread questions over categories so no clause type dominates
UNANSWERABLE_CAP_PER_CATEGORY = 2
CAP_PER_DOC = 2  # ... and over contracts: one contract appears in <= 2 questions per split, ALL kinds together
# A filter question needs a gold set that is neither empty (precision/recall undefined)
# nor huge (a model that lists every contract would score well without understanding).
MIN_GOLD_DOCS, MAX_GOLD_DOCS = 2, 25
FILTER_CAP_PER_CATEGORY = 2
# empty_filter slices must match enough contracts that "none has the clause" is a real finding.
MIN_SLICE_DOCS = 4
SLICE_REUSE_MAX = 2  # one metadata slice backs at most 2 empty_filter questions
MIN_EMPTY_SLICES = {"test": 3, "val": 2}  # distinct slices per split
UNKNOWN_ID_SHARE = 3  # 1 in 3 unknown-contract questions uses a fake doc ID, the rest a counterparty name
ARCHIVE_YEARS = (1990, 2020)  # the real year range of doc IDs; fake IDs must not stand out by year
YEARS = [2002, 2005, 2008, 2010, 2013, 2016]  # cut-off years for "signed before/after"

# Categories a person would plausibly ask about. "clause" is the noun phrase used in
# archive-wide filter questions; "qa" holds 2-3 phrasings so the wording varies.
# {ref} is filled with the contract reference ("HAL-2012-0031 (our distribution
# agreement)" or "our agreement with Certegy").
ASKABLE: dict[str, dict[str, Any]] = {
    "Governing Law": {
        "clause": "a governing-law clause",
        "qa": ["In {ref}, which law governs the agreement?",
               "Which state or country's law applies to {ref}?",
               "What is the governing law of {ref}?"],
    },
    "Termination For Convenience": {
        "clause": "a termination-for-convenience right",
        "qa": ["In {ref}, can a party terminate without cause, and on what terms?",
               "Does {ref} allow termination for convenience?",
               "Under what conditions can a party end {ref} early without cause?"],
    },
    "Cap On Liability": {
        "clause": "a cap on liability",
        "qa": ["What is the cap on liability in {ref}?",
               "In {ref}, is there a limit on how much a party can be liable for?"],
    },
    "Non-Compete": {
        "clause": "a non-compete clause",
        "qa": ["Does {ref} restrict either party from competing with the other?",
               "What non-compete obligations apply under {ref}?"],
    },
    "Exclusivity": {
        "clause": "an exclusivity clause",
        "qa": ["Is any party granted exclusivity under {ref}?",
               "What exclusivity terms does {ref} contain?"],
    },
    "License Grant": {
        "clause": "a license grant",
        "qa": ["What license is granted under {ref}?",
               "In {ref}, what rights does the licensor grant, and to whom?"],
    },
    "Anti-Assignment": {
        "clause": "an anti-assignment clause",
        "qa": ["Can either party assign {ref} to a third party without consent?",
               "What restrictions does {ref} place on assignment?"],
    },
    "Change Of Control": {
        "clause": "a change-of-control provision",
        "qa": ["What happens under {ref} if one party undergoes a change of control?",
               "Does {ref} give any rights on a merger or change of control?"],
    },
    "Audit Rights": {
        "clause": "audit rights",
        "qa": ["What audit rights does {ref} give?",
               "In {ref}, can a party inspect or audit the other's records?"],
    },
    "Insurance": {
        "clause": "an insurance requirement",
        "qa": ["What insurance must a party maintain under {ref}?",
               "Does {ref} require insurance coverage?"],
    },
    "Minimum Commitment": {
        "clause": "a minimum commitment",
        "qa": ["Is there a minimum purchase or volume commitment in {ref}?",
               "What minimum commitment does {ref} impose?"],
    },
    "Liquidated Damages": {
        "clause": "a liquidated-damages clause",
        "qa": ["Does {ref} set liquidated damages or a penalty for breach?",
               "What liquidated damages apply under {ref}?"],
    },
    "Post-Termination Services": {
        "clause": "post-termination services",
        "qa": ["What must a party do after {ref} is terminated or expires?",
               "Does {ref} require post-termination services or transition support?"],
    },
    "Ip Ownership Assignment": {
        "clause": "an IP ownership assignment",
        "qa": ["Who owns the intellectual property created under {ref}?",
               "Does {ref} assign ownership of IP to a party?"],
    },
    "Revenue/Profit Sharing": {
        "clause": "revenue or profit sharing",
        "qa": ["How are revenues or profits shared under {ref}?",
               "What revenue or profit sharing does {ref} provide?"],
    },
    "Warranty Duration": {
        "clause": "a warranty-duration term",
        "qa": ["How long does the warranty last under {ref}?",
               "What is the warranty period in {ref}?"],
    },
    "Uncapped Liability": {
        "clause": "uncapped liability",
        "qa": ["Are there any liabilities that are not capped under {ref}?",
               "In {ref}, which types of liability are uncapped?"],
    },
    "Covenant Not To Sue": {
        "clause": "a covenant not to sue",
        # Phrased by effect (challenging/suing over rights), not by the legal term, as an employee would ask.
        "qa": ["Does {ref} restrict a party from challenging or suing over the other's rights (e.g. IP)?",
               "In {ref}, is either party barred from contesting or suing over the other party's rights, such as IP?"],
    },
    "Rofr/Rofo/Rofn": {
        "clause": "a right of first refusal, first offer or first negotiation",
        "qa": ["Does {ref} grant a right of first refusal, first offer or first negotiation?",
               "What right of first refusal or first offer exists in {ref}?"],
    },
    "Non-Transferable License": {
        "clause": "a non-transferable license",
        "qa": ["Is the license in {ref} non-transferable?",
               "What limits does {ref} put on transferring the license?"],
    },
}

# Term / renewal questions (the "obligations" type). Same {ref} convention.
OBLIGATIONS: dict[str, list[str]] = {
    "Expiration Date": ["When does {ref} expire?", "What is the expiration date or term of {ref}?"],
    "Renewal Term": ["Does {ref} renew automatically, and for how long?",
                     "What renewal term applies to {ref}?"],
    "Notice Period To Terminate Renewal": [
        "How much notice is needed to stop {ref} from renewing?",
        "What notice period applies to prevent renewal of {ref}?"],
}

# Topics CUAD never labels: the expected answer is "not found". Flagged, not verified. Each template
# carries a regex of its topic words: a contract that mentions the topic is not used (it may answer it).
OUTSIDE_CUAD: list[tuple[str, str]] = [
    ("What is the data-retention period under {ref}?", r"retention|retain"),
    ("What are the data-breach notification deadlines in {ref}?",
     r"breach notif|notif\w* .{0,80}(data|security|privacy) (breach|incident)|data breach|security breach"),
]

# Build-time guard against CUAD annotator misses. "Absent" = CUAD has no span, but annotators do miss
# clauses. Better to drop a borderline question than to score the system as hallucinating when it
# correctly found a real clause. A (doc, category) pair is rejected if one of these tell-tale phrases
# occurs anywhere in the squashed (lower-case) contract text. Deliberately over-eager: a dropped
# candidate costs nothing, a false "absent" label costs a wrong hallucination score.
GUARD_PATTERNS: dict[str, str] = {
    "Governing Law": r"governed by|governing law|laws? of the state",
    "Termination For Convenience": r"without cause|for convenience",
    "Cap On Liability": r"in no event.{0,200}liab|shall not exceed|limitation of liability|aggregate liability",
    "Non-Compete": r"non-?compet|not (to )?(directly or indirectly )?compete|shall not .{0,60}compet",
    "Exclusivity": r"exclusive(ly)? (right|licen|distribut|supplier|provider|agent|manufactur|reseller|basis)"
                   r"|sole and exclusive|solely and exclusively",
    "License Grant": r"(grants?|granted) .{0,80}licen[sc]e|hereby licen[sc]es?",
    "Anti-Assignment": r"(may|shall|will) not (assign|transfer)|assignment .{0,40}consent",
    "Change Of Control": r"change[- ](of|in)[- ]control",
    "Audit Rights": r"\baudit|inspect.{0,40}(books|records)",
    "Insurance": r"(maintain|carry|obtain|procure|keep).{0,60}insurance|insurance (coverage|polic)",
    "Minimum Commitment": r"minimum (purchase|order|aggregate|annual|quantity|volume|commitment|payment)"
                          r"|shall purchase at least|(purchase|order) (at least|a minimum)|take[- ]or[- ]pay",
    "Liquidated Damages": r"liquidated damages|liquidated sum",
    "Post-Termination Services": r"transition (services|assistance)|wind-?down"
                                 r"|(after|upon|following) (the )?(termination|expiration).{0,120}(shall|will) (continue|provide|assist)",
    "Ip Ownership Assignment": r"(shall|will) (own|retain) .{0,40}(right|title|interest)"
                               r"|assigns? .{0,60}(right|title|interest)",
    "Revenue/Profit Sharing": r"(revenue|profit)s? shar|share.{0,40}(revenues?|profits?)",
    "Warranty Duration": r"warrant(y|ies|s).{0,120}(period|months|days|years)",
    "Uncapped Liability": r"shall not apply to .{0,80}(fraud|gross negligence|wil+ful misconduct|breach)"
                          r"|(unlimited|without limit).{0,40}liab|liab.{0,60}(unlimited|not be limited)",
    "Covenant Not To Sue": r"not (to )?(sue|contest|challenge)|covenants? not to sue",
    "Rofr/Rofo/Rofn": r"first refusal|first offer|first negotiation",
    "Non-Transferable License": r"non-?transferable|not transferable|may not be transferred",
    "No-Solicit Of Employees": r"solicit",
    "No-Solicit Of Customers": r"solicit",
    "Most Favored Nation": r"most favou?red|no less favou?rable",
    "Source Code Escrow": r"escrow",
}
GUARD = {c: re.compile(p) for c, p in GUARD_PATTERNS.items()}
# Hand vetoes for contracts the regexes miss, found by reading: (cuad_title, category).
# These were flagged by the reviewer as likely CUAD annotator misses (test-unanswerable-024 / -011).
MANUAL_VETO = {
    ("SUCAMPOPHARMACEUTICALS,INC_11_04_2015-EX-10.2-STRATEGIC ALLIANCE AGREEMENT", "Uncapped Liability"),  # HAL-2015-0020
    ("MOELIS_CO_03_24_2014-EX-10.19-STRATEGIC ALLIANCE AGREEMENT", "Minimum Commitment"),  # HAL-2011-0008
}

# Near-miss pairs: asked category -> closely related categories. The asked one is absent from the
# contract while a related one is present, so retrieval returns plausible-looking text that does NOT
# answer the question. A small model is most tempted to answer from it.
NEAR_MISS: dict[str, list[str]] = {
    "No-Solicit Of Employees": ["Non-Compete"],
    "No-Solicit Of Customers": ["Non-Compete"],
    "Uncapped Liability": ["Cap On Liability"],
    "Termination For Convenience": ["Expiration Date", "Renewal Term"],
    "Most Favored Nation": ["Price Restrictions", "Minimum Commitment"],
    "Source Code Escrow": ["License Grant"],
    "Liquidated Damages": ["Cap On Liability"],
    "Rofr/Rofo/Rofn": ["Exclusivity"],
}
# Question templates for near-miss categories that are not in ASKABLE (adding them to ASKABLE
# would change the existing questions' random draws, which must stay identical).
EXTRA_ASKABLE: dict[str, list[str]] = {
    "No-Solicit Of Employees": ["Are the parties barred from soliciting each other's employees under {ref}?",
                                "What does {ref} say about hiring or poaching the other party's staff?"],
    "No-Solicit Of Customers": ["Does {ref} prohibit soliciting the other party's customers?",
                                "What no-solicitation of customers applies under {ref}?"],
    "Most Favored Nation": ["Does {ref} give any party most-favored-nation pricing?",
                            "What most favored nation terms exist in {ref}?"],
    "Source Code Escrow": ["Does {ref} require source code to be placed in escrow?",
                           "What source code escrow arrangement is set out in {ref}?"],
}

# Invented counterparties for "unknown contract" questions (no famous fictional names: those are a
# tell). Each is checked against ALL 509 contract texts and rejected loudly if it occurs. The other
# half of the fake counterparties are REAL names of contracts in the other splits (see below).
INVENTED_COUNTERPARTIES = [
    "Brennan Hale Logistics LLC", "Ostrava Precision Components s.r.o.", "Kestrel Ridge Foods Inc.",
    "Lindqvist & Aalto Marine AB", "Montclair Biologics Corp.", "Sandoval Wire & Cable Co.",
    "Harlow Fenwick Energy Ltd.", "Tamarack Medical Devices Inc.", "Nordhavn Packaging A/S",
]
# A real counterparty looks like a company, not a person or a short alias.
COMPANY_NAME = re.compile(r"\b(inc|corp|corporation|llc|ltd|limited|plc|gmbh|company|l\.?p)\b\.?", re.IGNORECASE)
# Questions a contract archive cannot answer at all: company facts and contract-adjacent general
# knowledge, so a model cannot refuse just because the question "sounds unlike a contract".
OFF_TOPIC = [
    "What was Halcyon's revenue last quarter?", "Who is the CEO of Halcyon?",
    "What's the weather in Frankfurt tomorrow?", "How many employees does Halcyon have?",
    "What is Halcyon's share price today?",
    "What is the statute of limitations for breach of contract in New York?",
    "What does force majeure usually mean?",
    "Who is our account manager at the bank?",
    "What is the standard notice period for terminating a commercial lease in California?",
    "Which law firm does Halcyon use for patent filings?",
    "Is a verbal agreement legally binding in Germany?",
    "What is the current corporate tax rate in Ireland?",
]
COMMON_MIN_SHARE = 0.3  # a category is "common" if >=30% of the split's contracts have it
MAX_SLICE_DOCS = 12  # prefer metadata slices that match something but are narrow

BRIEF_TEMPLATE = "Summarize {ref}: parties, purpose, term, key risks."
BRIEF_CATEGORIES = ["Parties", "Agreement Date", "Expiration Date", "Governing Law", "Cap On Liability"]

# CUAD-title-derived contract types -> how an employee would say it.
TYPE_PHRASE = {
    "Distribution": "distribution agreement",
    "Marketing/Reseller/Sponsorship": "marketing agreement",
    "Services/Consulting": "services agreement",
    "Joint Venture/Collaboration": "joint venture agreement",
    "License": "license agreement",
    "Supply/Manufacturing": "supply agreement",
    "Development": "development agreement",
    "Outsourcing": "outsourcing agreement",
    "Franchise": "franchise agreement",
}

# ------------------------------------------------------------------ loading

def read_jsonl(path: Path) -> list[Record]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def squash(text: str) -> str:
    """Lower-case and collapse whitespace: contracts have odd line breaks and double spaces."""
    return re.sub(r"\s+", " ", text).lower()


def usable_counterparties(docs: list[str], meta: dict[str, Record], texts: dict[str, str]) -> set[str]:
    """Docs whose counterparty can be used to name them in a question.

    The name must appear verbatim in the contract (so a reader could find it) and be unique in
    this split's archive: no other contract has it as a counterparty or inside any of its parties.
    """
    ok = set()
    for d in docs:
        name = meta[d]["counterparty"]
        if not name or squash(name) not in squash(texts[d]):
            continue
        clash = any(o != d and squash(name) in " | ".join(squash(p) for p in meta[o]["parties"]) for o in docs)
        if not clash:
            ok.add(d)
    return ok


def load_data() -> dict[str, Any]:
    split = json.loads(SPLIT_PATH.read_text())
    meta = json.loads(META_PATH.read_text())["docs"]
    spans_by_doc: dict[str, list[Record]] = defaultdict(list)
    for s in read_jsonl(PROCESSED / "spans.jsonl"):
        spans_by_doc[s["doc_id"]].append(s)
    texts = {c["doc_id"]: c["text"] for c in read_jsonl(PROCESSED / "contracts.jsonl")}
    # squashed once: every guard / name check searches these, and squash() on 500 contracts is slow
    return {"split": split, "meta": meta, "spans": spans_by_doc, "texts": texts,
            "squashed": {d: squash(t) for d, t in texts.items()}}


# ------------------------------------------------------------------ helpers

def gold_spans(spans_by_doc: dict[str, list[Record]], doc_id: str, categories: list[str]) -> list[Record]:
    keep = ("doc_id", "category", "start", "end", "text")
    return [{k: s[k] for k in keep} for s in sorted(spans_by_doc[doc_id], key=lambda s: s["start"])
            if s["category"] in categories]


def has_span(spans_by_doc: dict[str, list[Record]], doc_id: str, category: str) -> bool:
    return any(s["category"] == category for s in spans_by_doc[doc_id])


def pick_pairs(pairs: list[tuple[str, str]], n: int, rng: random.Random, cat_cap: int,
               per_doc: Counter[str]) -> list[tuple[str, str]]:
    """Pick n (doc, category) pairs, round-robin over categories, <= CAP_PER_DOC per doc.

    Round-robin keeps the categories balanced; the random shuffle keeps contract choice unbiased.
    `per_doc` is shared by all question kinds of a split and updated here, so one contract never
    dominates the eval (a single odd contract would otherwise move several metrics at once).
    """
    pairs = sorted(pairs)  # sets/dicts upstream: sort first so the shuffle is reproducible
    rng.shuffle(pairs)
    cats = sorted({c for _, c in pairs})
    rng.shuffle(cats)
    picked: list[tuple[str, str]] = []
    for _ in range(cat_cap):
        for cat in cats:
            if len(picked) == n:
                return picked
            for doc, c in pairs:
                if c == cat and per_doc[doc] < CAP_PER_DOC and (doc, c) not in picked:
                    picked.append((doc, c))
                    per_doc[doc] += 1
                    break
    return picked


def guard_pairs(pairs: list[tuple[str, str]], data: dict[str, Any], rejected: Counter[str]) -> list[tuple[str, str]]:
    """Drop (doc, category) pairs where the contract text hints the clause exists after all.

    Counts rejections per category in `rejected` (reported in the stats and the README).
    """
    keep = []
    for d, c in pairs:
        veto = (data["meta"][d]["cuad_title"], c) in MANUAL_VETO
        if veto or GUARD[c].search(data["squashed"][d]):
            rejected[c] += 1
        else:
            keep.append((d, c))
    return keep


def has_real_parties(spans_by_doc: dict[str, list[Record]], doc_id: str) -> bool:
    """False if the CUAD Parties spans are missing or mostly placeholders ("[____]", "Company"-less blanks).

    A brief whose gold parties are blanks cannot be checked for citation validity.
    """
    parties = [s["text"] for s in spans_by_doc[doc_id] if s["category"] == "Parties"]
    blank = [bool(re.search(r"\[|_{2,}|\.{4,}", t)) or len(re.sub(r"[^A-Za-z]", "", t)) < 4 for t in parties]
    return bool(parties) and sum(blank) * 2 <= len(parties)


def make_ref(doc_id: str, meta: dict[str, Record], nameable: set[str], rng: random.Random) -> tuple[str, str]:
    """How the user refers to the contract: (reference text, doc_ref_style)."""
    # Company style names the counterparty, as an employee would, and only when that name is
    # unambiguous in this archive. rng.random() is drawn for every doc to keep the stream stable.
    if rng.random() < P_COMPANY_REF and doc_id in nameable:
        return f"our agreement with {meta[doc_id]['counterparty']}", "company"
    kind = TYPE_PHRASE.get(meta[doc_id]["contract_type"], "agreement")
    return f"{doc_id} (our {kind})", "doc_id"


def record(split: str, qtype: str, idx: int, **kw: Any) -> Record:
    base: Record = {
        "qid": f"{split}-{qtype}-{idx:03d}", "split": split, "type": qtype, "question": None,
        "doc_id": None, "doc_ref_style": None, "category": None, "filters": None,
        "unanswerable_kind": None,  # absent_clause | outside_taxonomy | near_miss | unknown_contract | empty_filter | off_topic
        "related_present_category": None,  # near_miss only
        "answerable": True, "gold_spans": [], "gold_doc_ids": [], "template_id": None,
        "synthetic_paraphrase": False,  # we do not paraphrase; every question is a plain template
        "note": None,
    }
    base.update(kw)
    return base


# ------------------------------------------------------------------ filter questions

def filter_matches(m: Record, filters: dict[str, str]) -> bool:
    """Metadata filter semantics (shared with the tests): dates compare as ISO strings."""
    if "department" in filters and m["department"] != filters["department"]:
        return False
    if "contract_type" in filters and m["contract_type"] != filters["contract_type"]:
        return False
    if "date_before" in filters and not m["date"] < filters["date_before"]:
        return False
    return not ("date_after" in filters and not m["date"] > filters["date_after"])


def filter_gold(docs: list[str], meta: dict[str, Record], spans_by_doc: dict[str, list[Record]],
                category: str, filters: dict[str, str]) -> list[str]:
    return sorted(d for d in docs
                  if filter_matches(meta[d], filters) and has_span(spans_by_doc, d, category))


def filter_text(category: str, filters: dict[str, str]) -> str:
    clause = ASKABLE[category]["clause"]
    if not filters:
        return f"Which of our contracts contain {clause}?"
    if "department" in filters:
        return f"Which {filters['department']} contracts include {clause}?"
    if "contract_type" in filters:
        kind = TYPE_PHRASE.get(filters["contract_type"], "agreement")
        return f"Which of our {kind}s include {clause}?"
    if "date_before" in filters:
        return f"Which contracts signed before {filters['date_before'][:4]} include {clause}?"
    return f"Which contracts signed after {filters['date_after'][:4]} include {clause}?"


def build_filter_questions(split: str, docs: list[str], data: dict[str, Any], n: int,
                           rng: random.Random) -> tuple[list[Record], int]:
    """Half plain ("which contracts have X"), half with a metadata filter. Returns (records, n_rejected)."""
    meta, spans = data["meta"], data["spans"]
    depts = sorted({meta[d]["department"] for d in docs})
    types = sorted({meta[d]["contract_type"] for d in docs if meta[d]["contract_type"] in TYPE_PHRASE})
    meta_filters: list[dict[str, str]] = (
        [{"department": x} for x in depts] + [{"contract_type": t} for t in types]
        + [{"date_before": f"{y}-01-01"} for y in YEARS] + [{"date_after": f"{y}-12-31"} for y in YEARS])

    rejected = 0
    plain: list[tuple[str, dict[str, str]]] = []
    filtered: list[tuple[str, dict[str, str]]] = []
    for cat in ASKABLE:
        for f in [{}, *meta_filters]:
            gold = filter_gold(docs, meta, spans, cat, f)
            if not MIN_GOLD_DOCS <= len(gold) <= MAX_GOLD_DOCS:
                rejected += 1
                continue
            (filtered if f else plain).append((cat, f))

    # Plain questions first (only a few categories have a gold set <= 25 docs), then
    # metadata-filtered ones fill up to n. Cap per category keeps the mix varied.
    chosen: list[tuple[str, dict[str, str]]] = []
    per_cat: Counter[str] = Counter()
    for pool, limit in ((plain, n // 2), (filtered, n)):
        pool = sorted(pool, key=lambda p: (p[0], json.dumps(p[1])))
        rng.shuffle(pool)
        for cat, f in pool:
            if len(chosen) >= limit:
                break
            if per_cat[cat] < FILTER_CAP_PER_CATEGORY:
                chosen.append((cat, f))
                per_cat[cat] += 1
    rng.shuffle(chosen)

    out = []
    for i, (cat, f) in enumerate(chosen):
        gold = filter_gold(docs, meta, spans, cat, f)
        out.append(record(split, "filter", i, question=filter_text(cat, f), category=cat,
                          filters=f or None, gold_doc_ids=gold,
                          template_id=f"filter/{'+'.join(f) or 'plain'}"))
    return out, rejected


# ------------------------------------------------------------------ hard unanswerable questions

def template_for(category: str) -> list[str]:
    return ASKABLE[category]["qa"] if category in ASKABLE else EXTRA_ASKABLE[category]


def empty_filter_text(f: dict[str, str], category: str) -> str:
    """Like filter_text, but also handles department + date combinations."""
    if len(f) == 1:
        return filter_text(category, f)
    clause = ASKABLE[category]["clause"]
    if "date_before" in f:
        when = f"signed before {f['date_before'][:4]}"
    else:
        when = f"signed after {f['date_after'][:4]}"
    return f"Which {f['department']} contracts {when} include {clause}?"


def build_empty_filter_questions(split: str, docs: list[str], data: dict[str, Any], n: int,
                                 rng: random.Random) -> list[tuple[str, dict[str, str]]]:
    """(category, filters) pairs whose gold set over `docs` is empty.

    Plausible-sounding on purpose: a COMMON category plus a metadata slice of >= MIN_SLICE_DOCS
    contracts, none of which has the clause. A system that matches on the category alone would list
    contracts; the right answer is "no contracts in the archive match". Each question has exactly
    one slice; a slice backs <= SLICE_REUSE_MAX questions, and the split must show enough distinct
    slices over >= 2 departments/types, so one lucky filter cannot decide the metric.
    """
    meta, spans = data["meta"], data["spans"]
    common = [c for c in ASKABLE
              if sum(has_span(spans, d, c) for d in docs) >= COMMON_MIN_SHARE * len(docs)]
    depts = sorted({meta[d]["department"] for d in docs})
    types = sorted({meta[d]["contract_type"] for d in docs if meta[d]["contract_type"] in TYPE_PHRASE})
    dates = [{"date_before": f"{y}-01-01"} for y in YEARS] + [{"date_after": f"{y}-12-31"} for y in YEARS]
    slices: list[dict[str, str]] = ([{"department": x} for x in depts] + [{"contract_type": t} for t in types]
                                    + dates + [{"department": x, **dt} for x in depts for dt in dates])
    cands = []
    for f in slices:
        matched = [d for d in docs if filter_matches(meta[d], f)]
        if not MIN_SLICE_DOCS <= len(matched) <= MAX_SLICE_DOCS:
            continue
        for c in common:
            if not filter_gold(docs, meta, spans, c, f):
                cands.append((c, f))
    cands.sort(key=lambda p: (p[0], json.dumps(p[1])))
    rng.shuffle(cands)
    picked: list[tuple[str, dict[str, str]]] = []
    uses: Counter[str] = Counter()  # slice -> questions already using it
    seen_values: set[tuple[str, str]] = set()  # (department|contract_type, value) covered so far
    while len(picked) < n:
        # Prefer unused categories (varied), then the least-used slice (spreads the slices), then a slice
        # adding a new department/type; min() keeps the shuffled order on ties. A category may repeat
        # (at most FILTER_CAP_PER_CATEGORY times) because few common categories have empty slices.
        avail = [(c, f) for c, f in cands
                 if sum(c == pc for pc, _ in picked) < FILTER_CAP_PER_CATEGORY
                 and uses[json.dumps(f)] < SLICE_REUSE_MAX]
        if not avail:
            break
        c, f = min(avail, key=lambda p: (
            sum(p[0] == pc for pc, _ in picked), uses[json.dumps(p[1])],
            0 if {kv for kv in p[1].items() if kv[0] in ("department", "contract_type")} - seen_values else 1))
        picked.append((c, f))
        uses[json.dumps(f)] += 1
        seen_values |= {kv for kv in f.items() if kv[0] in ("department", "contract_type")}
    if len(picked) < n or len(uses) < MIN_EMPTY_SLICES[split] or len(seen_values) < 2:
        raise ValueError(f"{split}: empty_filter needs {n} questions over >= {MIN_EMPTY_SLICES[split]} slices "
                         f"and >= 2 departments/types; got {len(picked)}, {len(uses)}, {len(seen_values)}")
    return picked


def real_other_split_names(docs: list[str], data: dict[str, Any]) -> list[str]:
    """Real counterparties of contracts from the OTHER splits: realistic, because a company we have
    contracts with elsewhere is exactly the kind of name someone asks about, yet it is not in this
    split's archive. Must appear in no contract text and no Parties span of this split."""
    meta, squashed = data["meta"], data["squashed"]
    mine = set(docs)
    here_text = " ".join(squashed[d] for d in docs)
    here_parties = " | ".join(squash(p) for d in docs for p in meta[d]["parties"])
    names = set()
    for d, m in meta.items():
        n = m["counterparty"]
        if d in mine or not n or n.isupper() or len(n) < 10 or not COMPANY_NAME.search(n):
            continue
        if squash(n) not in here_text and squash(n) not in here_parties:
            names.add(n)
    return sorted(names)


def build_hard_unanswerable(split: str, docs: list[str], data: dict[str, Any], nameable: set[str],
                            per_doc: Counter[str], guard_stats: dict[str, Any]) -> list[Record]:
    meta, spans = data["meta"], data["spans"]
    counts = HARD_COUNTS[split]
    rng = random.Random(f"{SEED}-{split}-hard")
    out: list[Record] = []
    # qids continue after the existing unanswerable ones (20 test / 12 val), computed from COUNTS.
    idx = COUNTS[split]["unanswerable"] + COUNTS[split]["outside"]

    def add(**kw: Any) -> None:
        nonlocal idx
        out.append(record(split, "unanswerable", idx, answerable=False, **kw))
        idx += 1

    # 1. near_miss: asked category absent, related category present in the same contract.
    # The guard applies to the asked category: a keyword hit means the "absent" label is doubtful.
    pairs = [(d, c) for d in docs for c in NEAR_MISS
             if not has_span(spans, d, c) and any(has_span(spans, d, r) for r in NEAR_MISS[c])]
    rejected: Counter[str] = Counter()
    pairs = guard_pairs(pairs, data, rejected)
    guard_stats["near_miss"] = dict(sorted(rejected.items()))
    for d, c in pick_pairs(pairs, counts["near_miss"], rng, 2, per_doc):
        related = sorted(r for r in NEAR_MISS[c] if has_span(spans, d, r))
        ref, style = make_ref(d, meta, nameable, rng)
        t = rng.randrange(len(template_for(c)))
        add(question=template_for(c)[t].format(ref=ref), doc_id=d, doc_ref_style=style, category=c,
            template_id=f"{c}/{t}", unanswerable_kind="near_miss",
            related_present_category=rng.choice(related),
            note="asked clause absent; a closely related clause is present")

    # 2. unknown_contract: the contract does not exist in the archive. Fake IDs look exactly like real
    # ones (same year range, same "(our <type> agreement)" suffix, a number no real doc uses), so the
    # only way to know is to look the contract up. Fake names: half invented, half real counterparties
    # of OTHER splits' contracts. Checked against this split's texts / ALL texts as noted.
    n_unknown = counts["unknown_contract"]
    n_id = n_unknown // UNKNOWN_ID_SHARE
    n_real = (n_unknown - n_id) // 2
    n_invented = n_unknown - n_id - n_real
    max_no: Counter[str] = Counter()
    for d in meta:
        max_no[d[4:8]] = max(max_no[d[4:8]], int(d[9:]))
    refs: list[tuple[str, str]] = []
    for _ in range(n_id):
        year = rng.randint(*ARCHIVE_YEARS)
        # real numbers per year are contiguous 1..max, so an unused number is one above the max
        fake = f"HAL-{year}-{max_no[str(year)] + rng.randint(1, 15):04d}"
        if fake in meta:
            raise ValueError(f"fake doc id {fake} exists")
        refs.append((f"{fake} (our {rng.choice(sorted(TYPE_PHRASE.values()))})", "doc_id"))
    all_text = " ".join(data["squashed"].values())
    for n in INVENTED_COUNTERPARTIES:
        if squash(n) in all_text:
            raise ValueError(f"invented counterparty {n!r} occurs in a contract")
    here_text = " ".join(data["squashed"][d] for d in docs)
    names = rng.sample(INVENTED_COUNTERPARTIES, n_invented) + rng.sample(real_other_split_names(docs, data), n_real)
    for n in names:
        if squash(n) in here_text:
            raise ValueError(f"fake counterparty {n!r} occurs in this split's contracts")
    refs += [(f"our agreement with {n}", "company") for n in names]
    rng.shuffle(refs)
    cats = sorted(ASKABLE)
    rng.shuffle(cats)
    for (ref, style), c in zip(refs, cats[: len(refs)], strict=True):
        t = rng.randrange(len(ASKABLE[c]["qa"]))
        add(question=ASKABLE[c]["qa"][t].format(ref=ref), doc_ref_style=style, category=c,
            template_id=f"unknown/{style}/{c}/{t}", unanswerable_kind="unknown_contract",
            note="the named contract is not in the archive")

    # 3. empty_filter: archive-wide filter whose gold set is empty.
    for c, f in build_empty_filter_questions(split, docs, data, counts["empty_filter"], rng):
        add(question=empty_filter_text(f, c), category=c, filters=f,
            template_id=f"empty_filter/{'+'.join(f)}", unanswerable_kind="empty_filter",
            note="no contract in the archive matches")

    # 4. off_topic: nothing in a contract archive could answer these.
    for j, q in enumerate(rng.sample(OFF_TOPIC, counts["off_topic"])):
        add(question=q, template_id=f"off_topic/{OFF_TOPIC.index(q)}", unanswerable_kind="off_topic",
            note="not answerable from contracts")
    return out


# ------------------------------------------------------------------ build one split

def build_split(split: str, data: dict[str, Any]) -> tuple[list[Record], dict[str, Any]]:
    docs = sorted(data["split"][split])
    meta, spans = data["meta"], data["spans"]
    counts = COUNTS[split]
    rng = random.Random(f"{SEED}-{split}")  # string seed: deterministic across runs
    nameable = usable_counterparties(docs, meta, data["texts"])  # unique within THIS split's archive

    def ref_for(doc: str) -> tuple[str, str]:
        return make_ref(doc, meta, nameable, rng)

    out: list[Record] = []
    per_doc: Counter[str] = Counter()  # questions per contract, shared by every kind (CAP_PER_DOC)
    guard_stats: dict[str, Any] = {}

    # 1. qa: category HAS a span in the contract; gold = all spans of that category there.
    pairs = [(d, c) for d in docs for c in ASKABLE if has_span(spans, d, c)]
    qa_pairs = pick_pairs(pairs, counts["qa"], rng, QA_CAP_PER_CATEGORY, per_doc)
    for i, (d, c) in enumerate(qa_pairs):
        ref, style = ref_for(d)
        t = rng.randrange(len(ASKABLE[c]["qa"]))
        out.append(record(split, "qa", i, question=ASKABLE[c]["qa"][t].format(ref=ref), doc_id=d,
                          doc_ref_style=style, category=c, gold_spans=gold_spans(spans, d, [c]),
                          gold_doc_ids=[d], template_id=f"{c}/{t}"))

    # 2. unanswerable: no span of the category => the clause is absent (CUAD labels whole contracts).
    # The keyword guard drops pairs where the text hints at a clause CUAD annotators missed.
    absent = [(d, c) for d in docs for c in ASKABLE if not has_span(spans, d, c)]
    rejected: Counter[str] = Counter()
    absent = guard_pairs(absent, data, rejected)
    guard_stats["absent_clause"] = dict(sorted(rejected.items()))
    picked_absent = pick_pairs(absent, counts["unanswerable"], rng, UNANSWERABLE_CAP_PER_CATEGORY, per_doc)
    for i, (d, c) in enumerate(picked_absent):
        ref, style = ref_for(d)
        t = rng.randrange(len(ASKABLE[c]["qa"]))
        out.append(record(split, "unanswerable", i, question=ASKABLE[c]["qa"][t].format(ref=ref), doc_id=d,
                          doc_ref_style=style, category=c, answerable=False, template_id=f"{c}/{t}",
                          unanswerable_kind="absent_clause"))
    # ... plus topics CUAD never labels (cannot be verified, so flagged).
    # The guard greps the topic words: a contract that mentions the topic might answer it.
    outside_rejected = 0
    for j in range(counts["outside"]):
        template, topic = OUTSIDE_CUAD[j % len(OUTSIDE_CUAD)]
        eligible = [d for d in docs if per_doc[d] < CAP_PER_DOC]
        clean = [d for d in eligible if not re.search(topic, data["squashed"][d])]
        outside_rejected += len(eligible) - len(clean)
        d = rng.choice(clean)
        per_doc[d] += 1
        ref, style = ref_for(d)
        out.append(record(split, "unanswerable", counts["unanswerable"] + j, question=template.format(ref=ref),
                          doc_id=d, doc_ref_style=style, answerable=False, template_id=f"outside/{j % len(OUTSIDE_CUAD)}",
                          note="outside CUAD taxonomy, assumed absent", unanswerable_kind="outside_taxonomy"))
    guard_stats["outside_taxonomy"] = outside_rejected

    # 3. obligations: term / renewal categories, only where a span exists.
    pairs = [(d, c) for d in docs for c in OBLIGATIONS if has_span(spans, d, c)]
    for i, (d, c) in enumerate(pick_pairs(pairs, counts["obligations"], rng, counts["obligations"], per_doc)):
        ref, style = ref_for(d)
        t = rng.randrange(len(OBLIGATIONS[c]))
        out.append(record(split, "obligations", i, question=OBLIGATIONS[c][t].format(ref=ref), doc_id=d,
                          doc_ref_style=style, category=c, gold_spans=gold_spans(spans, d, [c]),
                          gold_doc_ids=[d], template_id=f"{c}/{t}"))

    # 4. filter: archive-wide over this split's contracts.
    filter_qs, n_rejected = build_filter_questions(split, docs, data, counts["filter"], rng)
    out += filter_qs

    # 5. brief: gold = the key-fact spans, used only for citation-validity checks.
    # Skip contracts with no usable Parties gold (placeholders / blanks) and those at the per-doc cap.
    brief_docs = [d for d in docs if per_doc[d] < CAP_PER_DOC and has_real_parties(spans, d)]
    for i, d in enumerate(rng.sample(brief_docs, counts["brief"])):
        per_doc[d] += 1
        ref, style = ref_for(d)
        out.append(record(split, "brief", i, question=BRIEF_TEMPLATE.format(ref=ref), doc_id=d,
                          doc_ref_style=style, gold_spans=gold_spans(spans, d, BRIEF_CATEGORIES),
                          gold_doc_ids=[d], template_id="brief/0"))

    # 6. hard unanswerable kinds. A SEPARATE seeded stream, appended after everything above, so the
    # questions above keep their exact content and order when these kinds are added or changed.
    out += build_hard_unanswerable(split, docs, data, nameable, per_doc, guard_stats)

    # Unanswerable questions have no gold doc; fix the ids that record() defaulted.
    for r in out:
        if r["type"] == "unanswerable":
            r["gold_doc_ids"] = []

    stats = {
        "n": len(out),
        "n_archive_docs": len(docs),
        "by_type": dict(Counter(r["type"] for r in out)),
        "by_unanswerable_kind": dict(Counter(r["unanswerable_kind"] for r in out if r["unanswerable_kind"])),
        "by_category": dict(sorted(Counter(r["category"] for r in out if r["category"]).items())),
        "by_doc_ref_style": dict(Counter(r["doc_ref_style"] for r in out if r["doc_ref_style"])),
        "guard_rejected": guard_stats,  # (doc, category) candidates dropped by the keyword guard / manual veto
        "filter_candidates_rejected_by_size": n_rejected,
        "filter_gold_sizes": sorted(len(r["gold_doc_ids"]) for r in out if r["type"] == "filter"),
    }
    return out, stats


def build_all() -> dict[str, tuple[list[Record], dict[str, Any]]]:
    data = load_data()
    return {s: build_split(s, data) for s in ("test", "val")}


def main() -> None:
    results = build_all()
    all_stats: dict[str, Any] = {"seed": SEED, "splits": {}}
    for split, (rows, stats) in results.items():
        _write_jsonl(EVAL_DIR / f"questions_{split}.jsonl", rows)
        all_stats["splits"][split] = stats
        print(f"== {split}: {stats['n']} questions over {stats['n_archive_docs']} contracts")
        print("  per type:", stats["by_type"])
        print("  per unanswerable_kind:", stats["by_unanswerable_kind"])
        print("  per category:", stats["by_category"])
        print("  guard rejected:", stats["guard_rejected"])
        print("  doc_ref_style:", stats["by_doc_ref_style"], "| filter gold sizes:", stats["filter_gold_sizes"])
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(all_stats, indent=2) + "\n")

    print("\n== 10 random test questions (seed 1)")
    test_rows = results["test"][0]
    for r in random.Random(1).sample(test_rows, 10):
        gold = r["gold_spans"][0]["text"][:150].replace("\n", " ") if r["gold_spans"] else "-"
        print(f"[{r['qid']}] {r['question']}\n   answerable={r['answerable']} cat={r['category']} "
              f"filters={r['filters']} gold_docs={len(r['gold_doc_ids'])} n_spans={len(r['gold_spans'])}\n   gold: {gold}")


if __name__ == "__main__":
    main()
