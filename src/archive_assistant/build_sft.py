"""Build the Phase 5 SFT data (LoRA fine-tuning of the 0.8B model) from TRAIN contracts only.

Where it sits: ingest/chunking/index (Phases 1-3) -> THIS MODULE -> data/sft/{train,dev}.jsonl
-> train_lora.py. Run: `uv run python -m archive_assistant.build_sft`.

Two tasks go into one adapter, both in the EXACT runtime prompt format (answer.py's public
`build_*_messages` functions are used, so training and inference cannot drift apart):

  answer  system + 8 passages + question -> strict JSON (answer + citations) or the not_found JSON.
          Kinds: answerable | absent_clause | near_miss | retrieval_miss | off_topic.
          Half are refusals: the TOP PRIORITY of the project is "not found" over hallucination.
  verify  the L4 / filter yes/no prompt -> exactly "yes" or "no".

Ground truth comes from CUAD labels only (spans.jsonl); nothing is judged by a model. All questions
come from the templates below, so every question is synthetic (templated). The templates are
deliberately different from eval_questions.py's, so the eval wording is never trained on.
Split hygiene: only split.json "train" contracts are read. A further ~10% of those contracts go to
dev.jsonl (held out BY CONTRACT, for loss monitoring only). Val/test contracts are never touched.
Seeded (SEED) and deterministic: same inputs -> byte-identical files.

JSONL line: {"messages": [...], "task", "kind", "doc_id", "category"}; the last message (assistant)
is the target.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archive_assistant import answer as ans
from archive_assistant import index as ix
from archive_assistant.eval_questions import (
    GUARD,
    make_ref,
    read_jsonl,
    squash,
    usable_counterparties,
)
from archive_assistant.evidence import verify_quote
from archive_assistant.ingest import NGRAM_CHARS, PROCESSED

SEED = 42
SFT_DIR = Path("data/sft")
STATS_PATH = Path("results/phase5_sft_stats.json")
SPLIT_PATH = PROCESSED / "split.json"
META_PATH = Path("data/company_meta.json")

DEV_FRACTION = 0.10  # PLAN: dev = ~10% of the train contracts, held out by contract
MAX_PROMPT_TOKENS = 3500  # keeps a training sequence inside a T4's memory (lead's instruction)
RANK_DEPTH = 40  # hybrid ranking depth; retrieval_miss needs spare chunks to refill after removing gold
QUOTE_MAX_CHARS = 300  # lead's instruction: one or two sentences, at most ~300 chars
QUOTE_SHORT_SENTENCE = 120  # a first sentence shorter than this gets the next sentence appended
ANSWER_MAX_CHARS = 200  # the short answer is one trimmed sentence
MIN_OVERLAP_FRAC = 0.5  # a passage "contains" a gold span if it holds half the span (as in index.covers)
MIN_OVERLAP_CHARS = 250  # ... or at least this many chars: long spans can never fit half into a ~1,100-char chunk
GOLD_PROBE_CHARS = 80  # start of a gold span used to detect a repeated copy of it in the passages
MIN_REMAINING_PASSAGES = 4  # retrieval_miss needs at least this many non-gold chunks left to be a real prompt

# Targets (lead's instructions). Answer ~2,000 with ~50% refusals; verify ~2,000 with ~50% "no".
ANSWER_TARGETS = {"answerable": 1000, "absent_clause": 300, "near_miss": 300,
                  "retrieval_miss": 300, "off_topic": 100}
VERIFY_TARGETS = {"gold_quote": 500, "gold_passage": 500, "near_miss_quote": 300, "near_miss_passage": 150,
                  "random_quote": 300, "no_clause_passage": 250}
ANSWER_CAT_CAP = {"answerable": 60, "absent_clause": 25, "near_miss": 25, "retrieval_miss": 25}
VERIFY_CAT_CAP = 40  # per kind, so Governing Law / Parties-like common categories do not dominate
KIND_DOC_CAP = {"answerable": 3, "absent_clause": 2, "near_miss": 2, "retrieval_miss": 2, "off_topic": 1}
ANSWER_DOC_CAP = 8  # all answer kinds together: a few long contracts must not dominate
VERIFY_KIND_DOC_CAP = 3
VERIFY_DOC_CAP = 10

# Asked categories with NO near_miss examples (answer or verify) in training. They are eval near-miss
# pairs (Most Favored Nation, Liquidated Damages), so the report can compare the fine-tuned model's
# near-miss abstention on SEEN vs UNSEEN confusions. Their answerable/absent examples stay.
HELD_OUT_NEAR_MISS = ("Most Favored Nation", "Liquidated Damages")
# Term/renewal categories get retrieval_miss refusals too (~TERM_MISS_PER_CAT each). They have no
# CUAD-based keyword guard, so a small independently written cue regex checks the refilled passages.
TERM_CATEGORIES = ("Expiration Date", "Renewal Term", "Notice Period To Terminate Renewal")
TERM_MISS_PER_CAT = 20
TERM_CUES = re.compile(r"renew|extend|successive|expir|term of this agreement|notice of non-renewal")
# Phase 1 near-duplicate check only looked at the first 20k chars; here we use the FULL text.
SIBLING_JACCARD = 0.30
NOT_FOUND_TARGET = ans.NOT_FOUND_JSON  # exactly what the runtime prompt tells the model to output

# ---------------------------------------------------------------- question templates (NEW wording)
# 3-4 per category. {ref} is "HAL-YYYY-NNNN (our X agreement)" or "our agreement with <company>",
# the same reference styles the router handles at runtime.

TEMPLATES: dict[str, list[str]] = {
    "Governing Law": [
        "Which jurisdiction's law is {ref} subject to?",
        "Under the laws of what place is {ref} construed?",
        "Tell me the choice-of-law provision for {ref}.",
        "Is {ref} tied to the law of a particular state or country, and which one?"],
    "Termination For Convenience": [
        "Can we walk away from {ref} early without giving a reason?",
        "Is there a right to end {ref} at will on advance notice?",
        "How can either side cancel {ref} without needing a breach?"],
    "Cap On Liability": [
        "Is a party's total exposure under {ref} limited to a maximum amount?",
        "Find the limitation-of-liability ceiling in {ref}.",
        "How much can a party be made to pay in damages under {ref}, at most?"],
    "Non-Compete": [
        "Are the parties prevented from running a competing business under {ref}?",
        "Look up any covenant against competition in {ref}.",
        "Is there a restriction on competing activity in {ref}?"],
    "Exclusivity": [
        "Does one side get sole rights or exclusive dealing under {ref}?",
        "Show me any exclusive arrangement in {ref}.",
        "Are exclusive rights given to anyone in {ref}?"],
    "License Grant": [
        "Which rights are licensed, and to whom, under {ref}?",
        "Describe the license that {ref} grants.",
        "Does {ref} contain a grant of license?"],
    "Anti-Assignment": [
        "Is consent needed before {ref} can be transferred to someone else?",
        "Show the assignment restriction in {ref}.",
        "May a party hand over its rights under {ref} without the other's approval?"],
    "Change Of Control": [
        "What if a party to {ref} gets acquired or merges with another company?",
        "Is there a clause in {ref} triggered by a takeover or ownership change?",
        "Show the change-in-ownership provision of {ref}."],
    "Audit Rights": [
        "Is a party entitled to examine the books and records under {ref}?",
        "Which audit or inspection rights are in {ref}?",
        "Can the counterparty come and audit us under {ref}?"],
    "Insurance": [
        "Is a party obliged to carry insurance under {ref}?",
        "Which insurance coverage does {ref} demand?",
        "Show the insurance requirements in {ref}."],
    "Minimum Commitment": [
        "Must a party buy or deliver at least a set quantity under {ref}?",
        "Show any minimum volume or spend obligation in {ref}.",
        "Is there a guaranteed minimum under {ref}?"],
    "Liquidated Damages": [
        "Are there pre-agreed damages payable on breach in {ref}?",
        "Show any liquidated-damages or penalty provision in {ref}.",
        "Does {ref} fix a sum owed if a party breaches?"],
    "Post-Termination Services": [
        "Which duties continue after {ref} ends?",
        "Is there any transition or wind-down support once {ref} is over?",
        "Show the post-termination obligations in {ref}."],
    "Ip Ownership Assignment": [
        "Who ends up owning IP developed during {ref}?",
        "Is intellectual property assigned to a party under {ref}?",
        "Show the IP ownership terms in {ref}."],
    "Revenue/Profit Sharing": [
        "Is income split between the parties in {ref}?",
        "Show how revenue or profit is divided under {ref}.",
        "What share of revenue goes to each side under {ref}?"],
    "Warranty Duration": [
        "For how long are goods or services warranted in {ref}?",
        "Show the warranty term in {ref}.",
        "How long is the warranty period under {ref}?"],
    "Uncapped Liability": [
        "Are any losses excluded from the liability limit in {ref}?",
        "Show liabilities that have no ceiling under {ref}.",
        "Is a party's liability unlimited for anything in {ref}?"],
    "Covenant Not To Sue": [
        "Is either side barred from bringing a claim over the other's IP under {ref}?",
        "Show any promise not to sue or contest rights in {ref}.",
        "Does {ref} contain a no-challenge undertaking?"],
    "Rofr/Rofo/Rofn": [
        "Does a party have first dibs on deals under {ref}?",
        "Show any first-refusal or first-offer right in {ref}.",
        "Is there a preemptive right in {ref}?"],
    "Non-Transferable License": [
        "Can the license under {ref} be passed on to a third party?",
        "Show any transfer restriction on the license in {ref}.",
        "Is the licensed right under {ref} personal and untransferable?"],
    "No-Solicit Of Employees": [
        "Can a party recruit the other's staff under {ref}?",
        "Show the employee non-solicitation language in {ref}.",
        "Is headhunting of the other side's employees restricted in {ref}?"],
    "No-Solicit Of Customers": [
        "Is soliciting the other party's clients restricted in {ref}?",
        "Show the customer non-solicit in {ref}.",
        "May a party approach the other's customers under {ref}?"],
    "Most Favored Nation": [
        "Is a party promised the best pricing offered to others in {ref}?",
        "Show any most-favoured-customer clause in {ref}.",
        "Does {ref} guarantee prices no worse than anyone else gets?"],
    "Source Code Escrow": [
        "Is source code deposited with a third-party escrow agent under {ref}?",
        "Show the escrow provisions in {ref}.",
        "Must the licensor escrow its source code in {ref}?"],
    # Term / renewal categories: answerable examples only (no keyword guard exists for them).
    "Expiration Date": [
        "Until when does {ref} run?",
        "Show the end date or term length of {ref}.",
        "How long does {ref} stay in force?"],
    "Renewal Term": [
        "Is {ref} extended automatically once the initial term ends?",
        "Show the renewal provisions of {ref}.",
        "For how long is {ref} renewed?"],
    "Notice Period To Terminate Renewal": [
        "How early must we give notice to avoid renewal of {ref}?",
        "Show the non-renewal notice requirement in {ref}.",
        "By when must a party tell the other it will not renew {ref}?"],
}

# Questions no contract can answer (company facts, general knowledge). None equals an eval one.
OFF_TOPIC_SFT = [
    "What is Halcyon's headcount in the Berlin office?",
    "Which cloud provider hosts our website?",
    "What is the capital of Australia?",
    "How do I reset my email password?",
    "What is the typical duration of a patent in the US?",
    "Is arbitration usually faster than court litigation?",
    "What did our CFO say at the last board meeting?",
    "What are Halcyon's office opening hours?",
    "Who won the football match last night?",
    "What interest rate do we pay on our bank loan?",
    "What is the minimum wage in France?",
    "Summarize the recent changes to EU data protection law.",
    "How much did we spend on marketing last year?",
    "Which of our products sold best in the third quarter?",
    "Is a handshake deal enforceable in Texas?",
    "What is the maximum fine under the GDPR?",
    "When is the next public holiday?",
    "What is our company's mission statement?",
    "How many vacation days do our employees get?",
    "What is the current price of crude oil?",
    "Who founded Halcyon Industries?",
    "What is the difference between a limited partnership and an LLC?",
    "How do I file a trademark application in the EU?",
    "What are the working hours rules under German labour law?",
    "Who is our largest competitor?",
    "Which country has the highest corporate tax rate?",
    "What will Halcyon's profit be next year?",
    "How long does it take to incorporate a company in Delaware?",
    "What is the exchange rate between the euro and the dollar today?",
    "Do we have an office in Singapore?",
    "What does the Uniform Commercial Code say about the sale of goods?",
    "Who approved last month's budget?",
    "What is the legal age of majority in Japan?",
    "Which software do we use for payroll?",
    "How are punitive damages calculated in US courts?",
    "What is the deadline for filing our annual tax return?",
    "Can you recommend a good contract lawyer in London?",
    "What is the population of Canada?",
    "How many board members does Halcyon have?",
    "Is non-compete enforceable in California in general?",
    "What is the notice period for employees under UK law?",
    "When was Halcyon's last security audit?",
    "How do I convert a PDF to Word?",
    "What are the main types of intellectual property?",
    "Which supplier gave us the best price last year?",
    "What is the average salary of a software engineer in Spain?",
    "Who is responsible for our data protection officer role?",
    "What is the history of the Roman law of contracts?",
    "Does Halcyon have a dress code?",
    "How much is our annual rent in the headquarters building?",
    "What is the standard interest rate for late payments in the EU?",
    "What happened in the news about the merger of our competitors?",
    "What is the process to appoint a new managing director?",
]


# Real legal relationships (asked category -> related categories a model could confuse it with).
# May overlap the eval's near-miss pairs: these are the genuine legal relationships and we only
# read TRAIN contracts here. Every name is a CUAD category present in spans.jsonl.
RELATED: dict[str, list[str]] = {
    "No-Solicit Of Employees": ["Non-Compete", "No-Solicit Of Customers"],
    "No-Solicit Of Customers": ["Non-Compete", "No-Solicit Of Employees"],
    "Uncapped Liability": ["Cap On Liability"],
    "Cap On Liability": ["Uncapped Liability"],
    "Termination For Convenience": ["Expiration Date", "Renewal Term", "Notice Period To Terminate Renewal"],
    "Most Favored Nation": ["Price Restrictions", "Minimum Commitment"],
    "Source Code Escrow": ["License Grant"],
    "Liquidated Damages": ["Cap On Liability"],
    "Rofr/Rofo/Rofn": ["Exclusivity"],
    "Exclusivity": ["Non-Compete", "Rofr/Rofo/Rofn"],
    "Non-Compete": ["Exclusivity", "No-Solicit Of Customers"],
    "Anti-Assignment": ["Change Of Control", "Non-Transferable License"],
    "Change Of Control": ["Anti-Assignment"],
    "Non-Transferable License": ["License Grant", "Anti-Assignment"],
    "Minimum Commitment": ["Exclusivity", "Price Restrictions"],
    "Covenant Not To Sue": ["Ip Ownership Assignment", "License Grant"],
    "Ip Ownership Assignment": ["License Grant", "Joint Ip Ownership"],
    "Revenue/Profit Sharing": ["Price Restrictions", "Minimum Commitment"],
    "Post-Termination Services": ["Expiration Date", "Termination For Convenience"],
    "Insurance": ["Cap On Liability"],
    "License Grant": ["Non-Transferable License", "Ip Ownership Assignment"],
}

SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"\d])")
GOVERNING_PLACE = re.compile(
    r"laws? of (?:the )?(?:(?:State|Commonwealth|Province) of )?"
    r"([A-Z][A-Za-z]+(?: (?:and |of )?[A-Z][A-Za-z]+)*)")


# ---------------------------------------------------------------- data


@dataclass
class Data:
    train_docs: list[str]
    texts: dict[str, str]
    meta: dict[str, dict]
    spans: dict[str, dict[str, list[dict]]]  # doc -> category -> spans sorted by start
    squashed: dict[str, str]
    archive: ix.Archive
    nameable: set[str]
    chunks_by_doc: dict[str, list[dict]]
    count_tokens: Callable[[str], int]
    tok: Any
    excluded_siblings: dict[str, tuple[str, float]] = field(default_factory=dict)  # doc -> (val/test doc, jaccard)
    cache: dict[tuple[str, str], list[ix.Hit]] = field(default_factory=dict)
    stats: Counter = field(default_factory=Counter)


def full_ngrams(text: str) -> set[int]:
    """Hashed char 8-grams of the FULL normalized text (same normalization and crc32 hashing as ingest.ngram_set,
    but without its 20k-char cap)."""
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower())
    n = NGRAM_CHARS
    return {zlib.crc32(norm[i:i + n].encode()) for i in range(max(1, len(norm) - n + 1))}


def cross_split_siblings(train_texts: dict[str, str], other_texts: dict[str, str],
                         threshold: float = SIBLING_JACCARD) -> dict[str, tuple[str, float]]:
    """Train contracts that are near-duplicates (full-text Jaccard >= threshold) of a val/test contract.

    Why: Phase 1's grouping compared only the first 20k chars, so templated siblings that diverge later
    can sit on opposite sides of the split. Training on them would leak val/test wording, so SFT skips them.
    Returns {train doc: (most similar other doc, jaccard)}.
    """
    other = {d: full_ngrams(t) for d, t in other_texts.items()}
    out: dict[str, tuple[str, float]] = {}
    for d, text in sorted(train_texts.items()):
        a = full_ngrams(text)
        best = ("", 0.0)
        for o, b in sorted(other.items()):
            small, big = sorted((len(a), len(b)))
            if small / big < threshold:  # Jaccard can never exceed small/big
                continue
            inter = len(a & b)
            jac = inter / (len(a) + len(b) - inter)
            if jac > best[1]:
                best = (o, jac)
        if best[1] >= threshold:
            out[d] = (best[0], round(best[1], 3))
    return out


def load_data(count_tokens: Callable[[str], int], tok: Any) -> Data:
    split = json.loads(SPLIT_PATH.read_text())
    # ONLY train contracts (minus cross-split siblings) are used from here on; val/test texts are read
    # solely to find those siblings.
    held = set(split["val"]) | set(split["test"])
    all_texts = {c["doc_id"]: c["text"] for c in read_jsonl(PROCESSED / "contracts.jsonl")}
    siblings = cross_split_siblings({d: all_texts[d] for d in split["train"]}, {d: all_texts[d] for d in held})
    print(f"excluded train contracts (full-text Jaccard >= {SIBLING_JACCARD} with a val/test contract): "
          f"{json.dumps(siblings)}", flush=True)
    train_docs = sorted(set(split["train"]) - set(siblings))
    train_set = set(train_docs)
    texts = {d: all_texts[d] for d in train_docs}
    meta = json.loads(META_PATH.read_text())["docs"]
    spans: dict[str, dict[str, list[dict]]] = {d: defaultdict(list) for d in train_docs}
    for s in read_jsonl(PROCESSED / "spans.jsonl"):
        if s["doc_id"] in train_set:
            spans[s["doc_id"]][s["category"]].append(s)
    for per_cat in spans.values():
        for lst in per_cat.values():
            lst.sort(key=lambda s: s["start"])
    chunks = ix.load_chunks()
    embeddings = ix.load_or_build_embeddings(chunks)
    archive = ix.Archive.build(chunks, embeddings, train_set)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in archive.chunks:
        by_doc[c["doc_id"]].append(c)
    return Data(train_docs, texts, meta, spans, {d: squash(t) for d, t in texts.items()}, archive,
                usable_counterparties(train_docs, meta, texts), dict(by_doc), count_tokens, tok, siblings)


def ranked_hits(data: Data, doc: str, question: str) -> list[ix.Hit]:
    """Hybrid (BM25 + dense, RRF) ranking inside ONE contract: what runtime retrieval does, minus the reranker."""
    key = (doc, question)
    if key not in data.cache:
        res = ix.search(data.archive, question, {doc}, k=RANK_DEPTH, candidates=0)
        data.cache[key] = res.hybrid[:RANK_DEPTH]
    return data.cache[key]


# ---------------------------------------------------------------- questions


def make_question(data: Data, doc: str, cat: str, rng: random.Random) -> str:
    """Question text. The contract reference uses the same styles as the eval."""
    ref, _ = make_ref(doc, data.meta, data.nameable, rng)
    return rng.choice(TEMPLATES[cat]).format(ref=ref)


# ---------------------------------------------------------------- quotes and short answers


def collapse(text: str) -> str:
    # Why collapse whitespace: contracts have hard line breaks and double spaces. A quote with single
    # spaces is easier for a small model to copy, and the checker's "normalized" level accepts it.
    return " ".join(text.split())


def choose_quote(piece: str, category: str) -> str | None:
    """One or two sentences (<= QUOTE_MAX_CHARS) from a piece of a gold span, whitespace-collapsed.

    Starts at the first sentence that matches the category's keyword guard (it is the one that
    actually states the clause), else at the first sentence.
    """
    sentences = [collapse(s) for s in SENTENCE_SPLIT.split(piece.strip()) if s.strip()]
    if not sentences:
        return None
    start = 0
    guard = GUARD.get(category)
    if guard is not None:
        start = next((i for i, s in enumerate(sentences) if guard.search(s.lower())), 0)
    quote = sentences[start]
    nxt = start + 1
    while (len(quote) < QUOTE_SHORT_SENTENCE and nxt < len(sentences)
           and len(quote) + 1 + len(sentences[nxt]) <= QUOTE_MAX_CHARS):
        quote += " " + sentences[nxt]
        nxt += 1
    if len(quote) > QUOTE_MAX_CHARS:
        quote = quote[:QUOTE_MAX_CHARS].rsplit(" ", 1)[0]  # cut at a word boundary: still contiguous text
    return quote


def short_answer(category: str, quote: str) -> str:
    """Extractive and simple: the key phrase for Governing Law, else the quote's first sentence.

    No "Yes."/"No." prefix: a yes/no guess from the question wording can invert the answer
    ("May a party assign ...?" -> "Yes. ... shall not assign ...").
    """
    if category == "Governing Law":
        m = GOVERNING_PLACE.search(quote)
        if m:
            return f"Governed by the laws of {m.group(1)}."
    first = SENTENCE_SPLIT.split(quote)[0]
    if len(first) > ANSWER_MAX_CHARS:
        first = first[:ANSWER_MAX_CHARS].rsplit(" ", 1)[0] + "..."
    return first


def overlap_ok(span: dict, chunk_start: int, chunk_end: int) -> bool:
    inter = min(span["end"], chunk_end) - max(span["start"], chunk_start)
    return inter >= min(MIN_OVERLAP_FRAC * (span["end"] - span["start"]), MIN_OVERLAP_CHARS)


def quote_in_passages(data: Data, doc: str, category: str, passages: list[dict]
                      ) -> tuple[str, dict, dict] | None:
    """A quote from a gold span of `category` that lies inside one of `passages` -> (quote, passage, span).

    Higher-ranked passages are tried first. The quote must verify against BOTH the passage text and
    the gold span text, so it is exactly a piece of CUAD's gold span that the model can see.
    """
    for p in passages:
        for span in data.spans[doc].get(category, []):
            if not overlap_ok(span, p["start"], p["end"]):
                continue
            if span["start"] < p["start"]:
                continue  # the span starts in an earlier chunk: a piece from here would begin mid-sentence
            lo, hi = span["start"], min(span["end"], p["end"])
            quote = choose_quote(data.texts[doc][lo:hi], category)
            if quote and verify_quote(quote, p["text"]) and verify_quote(quote, span["text"]):
                return quote, p, span
    return None


def quote_of_span(data: Data, doc: str, category: str, rng: random.Random) -> tuple[str, dict] | None:
    """A quote from a random gold span of `category` (any position in the contract)."""
    spans = list(data.spans[doc].get(category, []))
    rng.shuffle(spans)
    for span in spans:
        quote = choose_quote(data.texts[doc][span["start"]:span["end"]], category)
        if quote and verify_quote(quote, span["text"]):
            return quote, span
    return None


# ---------------------------------------------------------------- answer task


def render(question: str, passages: list[dict], target: str) -> list[dict]:
    return ans.build_answer_messages(question, passages) + [{"role": "assistant", "content": target}]


def fit_passages(data: Data, question: str, passages: list[dict], protected: set[str]) -> list[dict] | None:
    """Drop the lowest-ranked unprotected passages until the prompt fits MAX_PROMPT_TOKENS (else None).

    `protected` holds the chunk ids that carry the evidence of an answerable / near-miss example.
    """
    kept = list(passages)

    def tokens() -> int:
        return data.count_tokens(ans.messages_text(data.tok, ans.build_answer_messages(question, kept)))

    while tokens() > MAX_PROMPT_TOKENS:
        droppable = [i for i, p in enumerate(kept) if p["chunk_id"] not in protected]
        if not droppable:
            return None
        kept.pop(droppable[-1])
        data.stats["passages_dropped_for_length"] += 1
    return kept


def answer_record(kind: str, doc: str, cat: str, messages: list[dict]) -> dict:
    return {"messages": messages, "task": "answer", "kind": kind, "doc_id": doc, "category": cat}


def try_answerable(data: Data, doc: str, cat: str, rng: random.Random) -> dict | None:
    question = make_question(data, doc, cat, rng)
    passages = [ans.passage_of(h) for h in ranked_hits(data, doc, question)[:ans.TOP_K]]
    found = quote_in_passages(data, doc, cat, passages)
    if found is None:
        return None  # the gold span is not in the top-8: this pair is a (natural) retrieval miss, skipped here
    quote, p, _ = found
    passages = fit_passages(data, question, passages, {p["chunk_id"]}) or []
    if not passages:
        return None
    short = short_answer(cat, quote)
    if short[0] in "(\"":
        return None  # a first token like `("` merges with the forced `{"answer": "` prefix at runtime: avoid teaching it
    target = json.dumps({"answer": short,
                         "citations": [{"doc_id": doc, "section": p["section"] or "(none)", "quote": quote}]},
                        ensure_ascii=False)
    return answer_record("answerable", doc, cat, render(question, passages, target))


def absent_ok(data: Data, doc: str, cat: str) -> bool:
    """Absent for real: no CUAD span AND no keyword hint in the text (the eval's guard, reused here
    for TRAINING-label quality only, so a CUAD annotator miss is not taught as 'not found')."""
    return (cat in GUARD and not data.spans[doc].get(cat)
            and not GUARD[cat].search(data.squashed[doc]))


def try_absent(data: Data, doc: str, cat: str, rng: random.Random) -> dict | None:
    question = make_question(data, doc, cat, rng)
    passages = [ans.passage_of(h) for h in ranked_hits(data, doc, question)[:ans.TOP_K]]
    passages = fit_passages(data, question, passages, set())
    if not passages:
        return None
    return answer_record("absent_clause", doc, cat, render(question, passages, NOT_FOUND_TARGET))


def try_near_miss(data: Data, doc: str, cat: str, rng: random.Random) -> dict | None:
    question = make_question(data, doc, cat, rng)
    passages = [ans.passage_of(h) for h in ranked_hits(data, doc, question)[:ans.TOP_K]]
    related = [r for r in RELATED[cat] if data.spans[doc].get(r)]
    rng.shuffle(related)
    for r in related:  # a related clause that is really visible in the passages
        found = quote_in_passages(data, doc, r, passages)
        if found is None:
            continue
        kept = fit_passages(data, question, passages, {found[1]["chunk_id"]})
        if kept:
            return answer_record("near_miss", doc, cat, render(question, kept, NOT_FOUND_TARGET))
    return None


def try_retrieval_miss(data: Data, doc: str, cat: str, rng: random.Random) -> dict | None:
    question = make_question(data, doc, cat, rng)
    gold = data.spans[doc][cat]
    # Remove EVERY chunk that touches a gold span (even a sliver might carry the answer), then refill.
    rest = [h for h in ranked_hits(data, doc, question)
            if not any(min(s["end"], h.end) > max(s["start"], h.start) for s in gold)]
    passages = [ans.passage_of(h) for h in rest[:ans.TOP_K]]
    if len(passages) < MIN_REMAINING_PASSAGES:
        return None
    # An un-annotated second statement of the clause (e.g. governing law repeated) must not hide in the
    # refilled passages: the target "not found" has to be true for what the model sees.
    cue = GUARD.get(cat, TERM_CUES)
    if any(cue.search(squash(p["text"])) for p in passages):
        return None
    # The same clause text may also occur elsewhere (a repeated or recited paragraph): the answer must not be visible.
    joined = collapse(" ".join(p["text"] for p in passages))
    if any(collapse(s["text"])[:GOLD_PROBE_CHARS] in joined for s in gold):
        return None
    passages = fit_passages(data, question, passages, set())
    if not passages:
        return None
    return answer_record("retrieval_miss", doc, cat, render(question, passages, NOT_FOUND_TARGET))


def try_off_topic(data: Data, doc: str, question: str) -> dict | None:
    passages = [ans.passage_of(h) for h in ranked_hits(data, doc, question)[:ans.TOP_K]]
    passages = fit_passages(data, question, passages, set())
    if not passages:
        return None
    return answer_record("off_topic", doc, "off_topic", render(question, passages, NOT_FOUND_TARGET))


def pick(candidates: list[tuple[str, str]], target: int, rng: random.Random, try_fn: Callable[..., dict | None],
         kind_doc_cap: int, cat_cap: int, doc_total: Counter, doc_total_cap: int) -> list[dict]:
    """Walk the shuffled (doc, category) candidates, keeping those that pass `try_fn`, under caps.

    Caps (per contract, per category) stop long contracts and common categories from dominating.
    """
    rng.shuffle(candidates)
    out: list[dict] = []
    per_doc: Counter = Counter()
    per_cat: Counter = Counter()
    for tried, (doc, cat) in enumerate(candidates):
        if len(out) >= target:
            break
        if tried % 200 == 0:
            print(f"  {try_fn.__name__ if hasattr(try_fn, '__name__') else 'pick'}: tried {tried}, kept {len(out)}/{target}",
                  flush=True)  # searches take ~0.15 s each, so the build needs a few minutes
        if per_doc[doc] >= kind_doc_cap or per_cat[cat] >= cat_cap or doc_total[doc] >= doc_total_cap:
            continue
        rec = try_fn(doc, cat, rng)
        if rec is None:
            continue
        out.append(rec)
        per_doc[doc] += 1
        per_cat[cat] += 1
        doc_total[doc] += 1
    return out


def build_answer_examples(data: Data, scale: float) -> list[dict]:
    docs = data.train_docs
    present = [(d, c) for d in docs for c in TEMPLATES if data.spans[d].get(c)]
    guarded = [c for c in TEMPLATES if c in GUARD]
    absent = [(d, c) for d in docs for c in guarded if absent_ok(data, d, c)]
    near = [(d, c) for d, c in absent if c in RELATED and c not in HELD_OUT_NEAR_MISS]
    miss = [(d, c) for d, c in present if c in GUARD]
    doc_total: Counter = Counter()
    out: list[dict] = []

    def n(kind: str) -> int:
        return max(1, round(ANSWER_TARGETS[kind] * scale))

    term_miss = [(d, c) for d, c in present if c in TERM_CATEGORIES]
    for kind, cands, fn in (
        ("answerable", present, lambda d, c, r: try_answerable(data, d, c, r)),
        ("near_miss", near, lambda d, c, r: try_near_miss(data, d, c, r)),
        ("retrieval_miss", miss, lambda d, c, r: try_retrieval_miss(data, d, c, r)),
        ("absent_clause", absent, lambda d, c, r: try_absent(data, d, c, r)),
    ):
        rng = random.Random(f"{SEED}-answer-{kind}")
        out += pick(sorted(cands), n(kind), rng, fn, KIND_DOC_CAP[kind], ANSWER_CAT_CAP["answerable" if kind == "answerable" else kind],
                    doc_total, ANSWER_DOC_CAP)
    rng = random.Random(f"{SEED}-answer-term-miss")
    out += pick(sorted(term_miss), round(TERM_MISS_PER_CAT * len(TERM_CATEGORIES) * scale) or 1, rng,
                lambda d, c, r: try_retrieval_miss(data, d, c, r), KIND_DOC_CAP["retrieval_miss"],
                max(1, round(TERM_MISS_PER_CAT * scale)), doc_total, ANSWER_DOC_CAP)
    rng = random.Random(f"{SEED}-answer-off_topic")
    off_docs = list(docs)
    rng.shuffle(off_docs)
    for i, doc in enumerate(off_docs[:n("off_topic")]):
        rec = try_off_topic(data, doc, OFF_TOPIC_SFT[i % len(OFF_TOPIC_SFT)])
        if rec:
            out.append(rec)
    return out


# ---------------------------------------------------------------- verify task


def verify_record(kind: str, doc: str, cat: str, messages: list[dict], label: str) -> dict:
    return {"messages": messages + [{"role": "assistant", "content": label}],
            "task": "verify", "kind": kind, "doc_id": doc, "category": cat}


def passage_covering(data: Data, doc: str, span: dict) -> dict | None:
    """A chunk of the contract that holds (enough of) `span`, fully inside the filter prompt's char cap."""
    for c in data.chunks_by_doc[doc]:
        if overlap_ok(span, c["start"], c["end"]) and min(span["end"], c["end"]) - c["start"] <= ans.FILTER_CHUNK_CHARS:
            return c
    return None


def try_verify(kind: str, data: Data, doc: str, cat: str, rng: random.Random) -> dict | None:
    question = make_question(data, doc, cat, rng)
    related = [r for r in RELATED.get(cat, []) if data.spans[doc].get(r)]
    rng.shuffle(related)

    if kind in ("gold_quote", "gold_passage"):
        spans = list(data.spans[doc][cat])
        rng.shuffle(spans)
        for span in spans:
            if kind == "gold_quote":
                q = quote_of_span(data, doc, cat, rng)
                if q:
                    return verify_record(kind, doc, cat, ans.build_verify_messages(question, q[0]), "yes")
                return None
            chunk = passage_covering(data, doc, span)
            if chunk:
                return verify_record(kind, doc, cat, ans.build_filter_messages(question, chunk["text"]), "yes")
        return None

    if kind in ("near_miss_quote", "near_miss_passage"):
        if not absent_ok(data, doc, cat) or not related:
            return None
        r = related[0]
        if kind == "near_miss_quote":
            q = quote_of_span(data, doc, r, rng)
            if q:
                return verify_record(kind, doc, cat, ans.build_verify_messages(question, q[0]), "no")
            return None
        for span in data.spans[doc][r]:
            chunk = passage_covering(data, doc, span)
            if chunk:
                return verify_record(kind, doc, cat, ans.build_filter_messages(question, chunk["text"]), "no")
        return None

    if kind == "random_quote":
        # a clause of some OTHER category of the same contract; skip hints that it might state the asked clause
        others = [c for c in sorted(data.spans[doc]) if c != cat and c not in RELATED.get(cat, [])]
        rng.shuffle(others)
        for other in others:
            q = quote_of_span(data, doc, other, rng)
            if q and not (cat in GUARD and GUARD[cat].search(squash(q[0]))):
                return verify_record(kind, doc, cat, ans.build_verify_messages(question, q[0]), "no")
        return None

    # no_clause_passage: a chunk that does not touch the asked (or a related) category's spans, no keyword hint
    avoid = [s for c in [cat, *RELATED.get(cat, [])] for s in data.spans[doc].get(c, [])]
    chunks = list(data.chunks_by_doc[doc])
    rng.shuffle(chunks)
    for c in chunks:
        if any(min(s["end"], c["end"]) > max(s["start"], c["start"]) for s in avoid):
            continue
        if cat in GUARD and GUARD[cat].search(squash(c["text"])):
            continue
        if cat not in GUARD and data.spans[doc].get(cat):
            continue
        return verify_record(kind, doc, cat, ans.build_filter_messages(question, c["text"]), "no")
    return None


def build_verify_examples(data: Data, scale: float) -> list[dict]:
    docs = data.train_docs
    cats = sorted(TEMPLATES)
    present = sorted((d, c) for d in docs for c in cats if data.spans[d].get(c))
    absent_related = sorted((d, c) for d in docs for c in RELATED
                            if c in TEMPLATES and c not in HELD_OUT_NEAR_MISS and absent_ok(data, d, c))
    anywhere = sorted((d, c) for d in docs for c in cats if c in GUARD)
    pools = {"gold_quote": present, "gold_passage": present, "near_miss_quote": absent_related,
             "near_miss_passage": absent_related, "random_quote": anywhere, "no_clause_passage": anywhere}
    doc_total: Counter = Counter()
    out: list[dict] = []
    for kind, target in VERIFY_TARGETS.items():
        rng = random.Random(f"{SEED}-verify-{kind}")
        out += pick(list(pools[kind]), max(1, round(target * scale)), rng,
                    lambda d, c, r, k=kind: try_verify(k, data, d, c, r),
                    VERIFY_KIND_DOC_CAP, VERIFY_CAT_CAP, doc_total, VERIFY_DOC_CAP)
    return out


# ---------------------------------------------------------------- the whole build, stats, main


def split_dev_docs(train_docs: list[str]) -> set[str]:
    docs = sorted(train_docs)
    random.Random(f"{SEED}-dev").shuffle(docs)
    return set(docs[:round(DEV_FRACTION * len(docs))])


def build_all(data: Data, scale: float = 1.0) -> tuple[list[dict], list[dict], set[str]]:
    """(train records, dev records, dev doc ids). `scale` < 1 shrinks the targets (tests, dry runs)."""
    records = build_answer_examples(data, scale) + build_verify_examples(data, scale)
    dev_docs = split_dev_docs(data.train_docs)
    train = [r for r in records if r["doc_id"] not in dev_docs]
    dev = [r for r in records if r["doc_id"] in dev_docs]
    random.Random(f"{SEED}-shuffle").shuffle(train)  # mix tasks and kinds; the trainer reads in order
    random.Random(f"{SEED}-shuffle-dev").shuffle(dev)
    return train, dev, dev_docs


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def token_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "p95": 0.0, "max": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(statistics.mean(values), 1),
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], "max": ordered[-1]}


def make_stats(data: Data, train: list[dict], dev: list[dict], dev_docs: set[str], files: dict[str, int]) -> dict:
    allr = train + dev
    answers = [r for r in allr if r["task"] == "answer"]
    refusals = [r for r in answers if r["messages"][-1]["content"] == NOT_FOUND_TARGET]
    nos = [r for r in allr if r["task"] == "verify" and r["messages"][-1]["content"] == "no"]
    verifies = [r for r in allr if r["task"] == "verify"]
    lengths: dict[str, list[int]] = defaultdict(list)
    for r in allr:
        lengths[r["task"]].append(data.count_tokens(ans.messages_text(data.tok, r["messages"][:-1])))
    per_doc = Counter(r["doc_id"] for r in allr)
    return {
        "seed": SEED, "model_tokenizer": ans.MODEL_NAME,
        "excluded_sibling_contracts": data.excluded_siblings, "sibling_jaccard_threshold": SIBLING_JACCARD,
        "held_out_near_miss_categories": list(HELD_OUT_NEAR_MISS),
        "term_retrieval_miss_note": "abstention on Expiration Date / Renewal Term / Notice Period is NOT measured by the eval",
        "n_train_contracts": len(data.train_docs), "n_dev_contracts": len(dev_docs),
        "n_train_examples": len(train), "n_dev_examples": len(dev),
        "per_task": dict(Counter(r["task"] for r in allr)),
        "per_kind": dict(Counter(f"{r['task']}/{r['kind']}" for r in allr)),
        "per_category": {t: dict(sorted(Counter(r["category"] for r in allr if r["task"] == t).items()))
                         for t in ("answer", "verify")},
        "answer_refusal_share": round(len(refusals) / max(1, len(answers)), 3),
        "verify_no_share": round(len(nos) / max(1, len(verifies)), 3),
        "prompt_tokens": {t: token_stats(v) for t, v in lengths.items()},
        "max_prompt_tokens_allowed": MAX_PROMPT_TOKENS,
        "passages_dropped_for_length": data.stats["passages_dropped_for_length"],
        "examples_per_contract": {"mean": round(statistics.mean(per_doc.values()), 2), "max": max(per_doc.values())},
        "targets": {"answer": ANSWER_TARGETS, "verify": VERIFY_TARGETS},
        "file_bytes": files,
    }


def print_examples(records: list[dict], per_kind: int = 3, width: int = 260) -> None:
    seen: Counter = Counter()
    for r in records:
        key = f"{r['task']}/{r['kind']}"
        if seen[key] >= per_kind:
            continue
        seen[key] += 1
        user = r["messages"][-2]["content"]
        shown = (user[:width] + " [...] " + user[-width:]) if len(user) > 2 * width else user
        print(f"--- {key}  doc={r['doc_id']}  category={r['category']}")
        print("USER:", shown.replace("\n", "\\n"))
        print("TARGET:", r["messages"][-1]["content"][:width])


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ans.MODEL_NAME)

    def count_tokens(text: str) -> int:
        return len(tok(text)["input_ids"])

    data = load_data(count_tokens, tok)
    train, dev, dev_docs = build_all(data)
    write_jsonl(SFT_DIR / "train.jsonl", train)
    write_jsonl(SFT_DIR / "dev.jsonl", dev)
    files = {p.name: p.stat().st_size for p in (SFT_DIR / "train.jsonl", SFT_DIR / "dev.jsonl")}
    stats = make_stats(data, train, dev, dev_docs, files)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print_examples(train + dev)


if __name__ == "__main__":
    main()
