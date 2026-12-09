"""Grounded answering with a stack of abstention layers (Phase 4: L1, L2, L4 live here; L0 and L3 are reused).

Where it sits: router (L0) -> retrieval (index.py) -> THIS MODULE -> evidence checker (L3).

TOP PRIORITY of the project: say "not found in the archive" rather than hallucinate. A 0.8B model
cannot be trusted to refuse by itself, so we stack five independent layers, each catching a
different failure, and store EVERY score they produce so thresholds can be chosen offline
(scripts/eval_answers.py `score`) without re-running the model:

  L0 router       rules: unknown contract / off-topic -> not found, before any model call (router.py)
  L1 prompt       the system prompt below: strict JSON, exact quotes, "related clause does not count"
  L2 p_not_found  probability that the model's very first answer token starts "not_found"
  L3 quote check  code: every citation quote must really occur in the contract (evidence.py)
  L4 p_supports   a second short yes/no model call: "does this quote state what was asked?"

`answer_question` runs the model and records all scores; `decide` applies thresholds to a stored
record. Filter questions ("which contracts have X?") use `filter_question` / `decide_filter`.
The code is device-agnostic: fp16 on a CUDA GPU (Colab T4), fp32 on CPU.
"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

import torch

from archive_assistant import index as ix
from archive_assistant.evidence import NOT_FOUND, Citation, Claim, verify_answer
from archive_assistant.router import Route

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
TOP_K = 8  # passages given to the model: val hit@20 is 0.94 vs hit@5 0.72, so give it more context
MAX_NEW_TOKENS = 300  # a one-sentence answer + 1-2 quotes of a few sentences each fits comfortably
MAX_CITATIONS = 5  # verify at most this many citations per answer (bounds the L4 cost)
MAX_QUOTE_CHARS_FOR_VERIFIER = 3000  # ~700 tokens; a longer quote is cut for the yes/no prompt
DOC_TOKEN_BUDGET = 6000  # config A: how much of the contract the model reads (PLAN: first ~6k tokens)
FILTER_TOP_CHUNKS = 3  # filter questions: chunks per candidate contract that get a yes/no call
FILTER_CHUNK_CHARS = 2500  # a chunk is ~1,100 chars; this is only a safety cap
UNDECIDED_FILTER_THRESHOLD = 0.5  # filter "layers off" = the plain yes/no vote (P(yes) >= 0.5)
NOT_FOUND_WORD = "not_found"
MIN_NOT_FOUND_PREFIX = 3  # tokens "not", "not_", ... count; "n" / "no" are too ambiguous
NOT_FOUND_JSON = '{"answer": "not_found", "citations": []}'

# ---------------------------------------------------------------- the prompts (L1 and L4)

# Prompt hygiene: the "related but different" example must NOT be a pair the eval uses as a near-miss
# (an earlier draft used non-solicitation/non-compete and uncapped liability/cap, which are eval pairs, so
# the prompt would not have been written blind to the eval). Non-disparagement and confidentiality appear
# in no eval question text, category or related_present_category (checked on val and test).
SYSTEM_PROMPT = """You are the contract archive assistant of Halcyon Industries. You answer questions using ONLY the numbered passages provided.

Rules:
1. Answer only if a passage explicitly states the answer. Never use outside knowledge.
2. Every claim needs a citation with doc_id, section, and a quote copied EXACTLY, character for character, from one passage. The quote must be one contiguous piece of text of at least one full sentence. Do not paraphrase it, shorten it with "...", or join pieces from different places.
3. A related but different clause does NOT count. Example: if asked about a non-disparagement obligation and the passages only contain a confidentiality clause, the answer is not found.
4. If the passages do not explicitly answer the question, output exactly: {"answer": "not_found", "citations": []}

Output ONLY one JSON object and no other text, in this format:
{"answer": "<short answer in your own words>", "citations": [{"doc_id": "<doc_id>", "section": "<section>", "quote": "<exact quote>"}]}"""

# L2: the reply is FORCED to start with this text, then we read the next-token distribution.
ANSWER_PREFIX = '{"answer": "'

# L4: same base model, one short yes/no question about a VERIFIED quote.
VERIFIER_PROMPT = """Question: {question}

Quote from a contract:
{quote}

Does this quote directly state what the question asks about? A related but different clause is "no". Answer yes or no."""

# Filter questions: the same idea, but on a retrieved passage instead of a model-chosen quote.
FILTER_PROMPT = """Question: {question}

Passage from a contract:
{passage}

Does this passage contain the clause or fact the question asks about? A related but different clause is "no". Answer yes or no."""


# ---------------------------------------------------------------- model loading


class LM(NamedTuple):
    model: Any
    tok: Any
    name: str
    device: str
    dtype: str


class ModelSanityError(RuntimeError):
    """The model produced NaN/inf logits (typical for fp16 overflow); reload in fp32."""


def attach_adapter(model: Any, adapter_path: str, merge: bool = True) -> Any:
    """Attach a LoRA adapter (Phase 5) saved by train_lora.py to the base model.

    merge=True folds the low-rank update into the base weights (W + BA), so inference runs at base-model
    speed with no extra matmuls. The result is numerically ~equal to the unmerged model (fp16 rounding aside).
    """
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(model, adapter_path)
    return peft_model.merge_and_unload() if merge else peft_model


def load_model(name: str = MODEL_NAME, dtype: str | None = None, adapter_path: str | None = None,
               merge_adapter: bool = True) -> LM:
    """Load the causal LM on the best device. dtype: "fp16" | "fp32" | None (= fp16 on GPU, fp32 on CPU).

    Why fp32 on CPU: bf16/fp16 are ~18x slower there (Phase 0). Why fp16 (not bf16) on a T4: it has
    no fast bf16. If fp16 overflows (NaN logits), `sanity_check` raises and the caller reloads with
    dtype="fp32": the 0.8B model needs only ~3.5 GB in fp32, so it fits the T4 anyway.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        ix.configure_threads()
    dtype = dtype or ("fp16" if dev == "cuda" else "fp32")
    torch_dtype = {"fp16": torch.float16, "fp32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype).to(dev)  # type: ignore[arg-type]
    if adapter_path:
        model = attach_adapter(model, adapter_path, merge_adapter)
    model.eval()
    return LM(model, tok, name, dev, dtype)


def sanity_check(model: Any, tok: Any) -> str:
    """One short generation; raise ModelSanityError if any logit is NaN/inf. Returns the text."""
    messages = [{"role": "user", "content": "Reply with the single word: ready"}]
    text = tok.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**enc).logits
        if not torch.isfinite(logits).all():
            raise ModelSanityError("non-finite logits in the forward pass; reload with dtype='fp32'")
        out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------- prompt building + generation


def format_passages(passages: list[dict]) -> str:
    """`[P1] doc_id=... section=...` then the text, one block per passage."""
    blocks = []
    for i, p in enumerate(passages, start=1):
        section = p.get("section") or "(none)"
        blocks.append(f"[P{i}] doc_id={p['doc_id']} section={section}\n{p['text']}")
    return "\n\n".join(blocks)


def build_answer_messages(question: str, passages: list[dict]) -> list[dict]:
    """System + user chat messages of the ANSWER task. Public so the SFT builder (build_sft.py) uses
    the exact same function as inference: any format drift between training and runtime would hurt."""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"}]


def build_verify_messages(question: str, quote: str) -> list[dict]:
    """User-only chat messages of the L4 yes/no check (the quote is cut like at runtime)."""
    return [{"role": "user", "content": VERIFIER_PROMPT.format(
        question=question, quote=quote[:MAX_QUOTE_CHARS_FOR_VERIFIER])}]


def build_filter_messages(question: str, passage: str) -> list[dict]:
    """User-only chat messages of the filter-question yes/no check (the passage is capped like at runtime)."""
    return [{"role": "user", "content": FILTER_PROMPT.format(
        question=question, passage=passage[:FILTER_CHUNK_CHARS])}]


def messages_text(tok: Any, messages: list[dict]) -> str:
    """Chat template as text. enable_thinking=False: Qwen3.5 would otherwise open a <think> block."""
    return tok.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)


def chat_text(tok: Any, system: str | None, user: str) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}]
    return messages_text(tok, messages)


def answer_prompt(tok: Any, question: str, passages: list[dict]) -> str:
    return messages_text(tok, build_answer_messages(question, passages))


def generate_text(lm: LM, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, int, float]:
    """Greedy decode FROM the forced prefix `{"answer": "`. Returns (full reply, prompt tokens, p_not_found).

    Why start from the prefix: a 0.8B model often wraps the JSON in prose or fences; once the first
    tokens are fixed it nearly always continues with valid JSON. The reply we return includes the
    prefix, so the parser sees a complete object.
    Why L2 comes for free here: the logits of the FIRST generated step are exactly the next-token
    distribution after the prefix, i.e. what a separate forward pass would compute (one prefill saved).
    `output_logits` are the raw model logits (before any logits processor), so greedy settings cannot
    alter them. A test checks this equals the separate-pass `p_not_found`.
    """
    enc = lm.tok(prompt + ANSWER_PREFIX, return_tensors="pt").to(lm.model.device)
    with torch.inference_mode():
        out = lm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                output_logits=True, return_dict_in_generate=True)
    first = out.logits[0][0].float()
    if not torch.isfinite(first).all():
        raise ModelSanityError("non-finite logits; reload the model with dtype='fp32'")
    pnf = float(torch.softmax(first, dim=-1).cpu()[list(not_found_token_ids(lm.tok))].sum())
    n_prompt = int(enc["input_ids"].shape[1])
    continuation = lm.tok.decode(out.sequences[0, n_prompt:], skip_special_tokens=True)
    return ANSWER_PREFIX + continuation, n_prompt, pnf


def next_token_probs(lm: LM, text: str) -> torch.Tensor:
    """Softmax over the vocabulary for the token right after `text` (one forward pass).

    logits_to_keep=1: only the last position's logits are computed. Without it a 6k-token prompt
    would materialize 6,000 x 248k logits (3 GB in fp16).
    """
    enc = lm.tok(text, return_tensors="pt").to(lm.model.device)
    with torch.inference_mode():
        logits = lm.model(**enc, logits_to_keep=1).logits[0, -1].float()
    if not torch.isfinite(logits).all():
        raise ModelSanityError("non-finite logits; reload the model with dtype='fp32'")
    return torch.softmax(logits, dim=-1).cpu()


# ---------------------------------------------------------------- parsing the model output


@dataclass
class Parsed:
    answer: str
    citations: list[Citation]
    not_found: bool
    parse_error: bool  # nothing usable could be extracted
    lenient: bool = False  # strict JSON failed, but an answer (and maybe quotes) were salvaged by regex


def _parse_failure() -> Parsed:
    return Parsed(NOT_FOUND_WORD, [], True, True)


_STR = r'"((?:[^"\\]|\\.)*)"'  # a JSON string body: any chars, with backslash escapes
_ANSWER_RE = re.compile(r'"answer"\s*:\s*' + _STR)
_QUOTE_RE = re.compile(r'"quote"\s*:\s*' + _STR)
_DOC_RE = re.compile(r'"doc_id"\s*:\s*' + _STR)
_SECTION_RE = re.compile(r'"section"\s*:\s*' + _STR)


def _unescape(body: str) -> str:
    try:
        return json.loads(f'"{body}"')
    except ValueError:
        return body


def _is_not_found(answer: str) -> bool:
    a = answer.strip().lower()
    return a.startswith(NOT_FOUND_WORD) or a == "not found"


def _parse_lenient(text: str) -> Parsed:
    """Regex salvage when the JSON is malformed (e.g. a stray `"]}]}` after a long quote).

    Safe because L3 still checks every extracted quote word for word against the contract: a
    quote the model garbled or invented simply fails verification. doc_id / section are taken from
    the text just before each quote. Nothing extractable (no "answer" string) stays a parse error.
    """
    m = _ANSWER_RE.search(text)
    if m is None:
        return _parse_failure()
    answer = _unescape(m.group(1)).strip()
    if _is_not_found(answer):
        return Parsed(NOT_FOUND_WORD, [], True, False, True)
    citations: list[Citation] = []
    prev_end = m.end()
    for q in _QUOTE_RE.finditer(text, m.end()):
        before = text[prev_end:q.start()]
        docs, sections = _DOC_RE.findall(before), _SECTION_RE.findall(before)
        citations.append(Citation(_unescape(docs[-1]) if docs else "",
                                  _unescape(sections[-1]) if sections else "", _unescape(q.group(1))))
        prev_end = q.end()
    return Parsed(answer, citations, False, False, True)


def parse_answer(text: str) -> Parsed:
    """First JSON object with an "answer" key; tolerates stray text and ```json fences.

    Order: (1) strict JSON from any '{'; (2) regex salvage (`parse_lenient=True`); (3) garbage becomes
    not_found with parse_error=True: when nothing usable is there the safe reading is "no answer".
    """
    decoder = json.JSONDecoder()
    obj: Any = None
    for m in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(candidate, dict) and "answer" in candidate:
            obj = candidate
            break
    if obj is None:
        return _parse_lenient(text)
    if not isinstance(obj["answer"], str):
        return _parse_failure()
    answer = obj["answer"].strip()
    if _is_not_found(answer):
        return Parsed(NOT_FOUND_WORD, [], True, False)
    raw = obj.get("citations")
    citations: list[Citation] = []
    for c in raw if isinstance(raw, list) else []:
        if isinstance(c, dict):
            citations.append(Citation(str(c.get("doc_id", "")), str(c.get("section", "")),
                                      str(c.get("quote", ""))))
        else:
            citations.append(Citation("", "", ""))  # malformed entry: counted, and fails L3
    return Parsed(answer, citations, False, False)


# ---------------------------------------------------------------- L2: p_not_found


@cache
def not_found_token_ids(tok: Any) -> tuple[int, ...]:
    """Vocabulary ids whose text is a prefix of "not_found" (at least "not").

    Why a SET of tokens: the tokenizer may emit "not" + "_found", or "not_" + "found", or the whole
    word, depending on context, so the first token of a not_found answer is any of these prefixes.
    We skip "n" and "no": they could just as well start "no more than 30 days". Byte-level BPE
    keeps ASCII letters and "_" unchanged, so the vocab string can be compared directly.
    """
    return tuple(sorted(
        i for token, i in tok.get_vocab().items()
        if len(token) >= MIN_NOT_FOUND_PREFIX and NOT_FOUND_WORD.startswith(token)))


def p_not_found(lm: LM, prompt: str) -> float:
    """P(the model begins its answer with "not_found"), read from ONE forward pass.

    Reference implementation: the eval gets the same number for free from the first generation step
    (`generate_text`); a test checks the two agree. Not used on the hot path.

    We append `{"answer": "` to the assistant turn (as if the model had already written it) and look at
    the distribution of the next token. The probability mass on the "not"/"not_found" tokens is how
    sure the model is that nothing in the passages answers the question. Unlike the generated text
    this is a graded score, so a threshold can trade missed answers against hallucinations.
    """
    probs = next_token_probs(lm, prompt + ANSWER_PREFIX)
    return float(probs[list(not_found_token_ids(lm.tok))].sum())


# ---------------------------------------------------------------- L4: p_supports (yes/no)


@cache
def yes_no_token_ids(tok: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Single-token ids for yes / no spelling variants (the reply starts the assistant turn)."""
    def ids(words: list[str]) -> tuple[int, ...]:
        found = (tok.encode(w, add_special_tokens=False) for w in words)
        return tuple(sorted({e[0] for e in found if len(e) == 1}))
    return ids(["yes", "Yes", "YES"]), ids(["no", "No", "NO"])


def yes_probability(lm: LM, user_prompt: str) -> float:
    """P(yes) / (P(yes) + P(no)) from the next-token logits: one forward pass, no generation.

    Normalizing over yes+no only removes the mass the model puts on other first tokens ("The",
    "Based"), so the score is a clean 0..1 "how yes-like".
    """
    probs = next_token_probs(lm, chat_text(lm.tok, None, user_prompt))
    yes_ids, no_ids = yes_no_token_ids(lm.tok)
    p_yes, p_no = float(probs[list(yes_ids)].sum()), float(probs[list(no_ids)].sum())
    return p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.0


def p_supports(lm: LM, question: str, quote: str) -> float:
    """L4: does this quote directly state what the question asks about?"""
    return yes_probability(lm, build_verify_messages(question, quote)[0]["content"])


# ---------------------------------------------------------------- retrieval for configs A / B / C


def passage_of(h: ix.Hit) -> dict:
    return {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "section": h.section, "start": h.start,
            "end": h.end, "text": h.text}


def first_tokens_passage(tok: Any, doc_id: str, text: str) -> dict:
    """Config A: no retrieval, the contract's first DOC_TOKEN_BUDGET tokens as one passage."""
    enc = tok(text[: DOC_TOKEN_BUDGET * 12], return_offsets_mapping=True, truncation=True,
              max_length=DOC_TOKEN_BUDGET)  # *12 chars: just a cheap pre-cut before tokenizing
    end = enc["offset_mapping"][-1][1] if enc["offset_mapping"] else 0
    return {"chunk_id": f"{doc_id}#first{DOC_TOKEN_BUDGET}tok", "doc_id": doc_id, "section": "",
            "start": 0, "end": end, "text": text[:end]}


def retrieve(question: str, route: Route, archive: ix.Archive, contracts: dict[str, str],
             tok: Any, config: str) -> list[dict]:
    """Passages for one question.

    A: first ~6k tokens of the routed contract (needs a single routed doc).
    B: BM25 top-8 inside the routed doc (or the whole split archive when no doc is routed).
    C: hybrid + cross-encoder rerank top-8. Brief questions use hybrid WITHOUT rerank: Phase 3
       showed the reranker hurts "summarize" questions (they match no single clause).
    candidates=0 makes `ix.search` skip the (slow) reranker entirely.
    """
    if config == "A":
        if not route.doc_ids or len(route.doc_ids) != 1:
            raise ValueError("config A needs exactly one routed contract")
        (doc_id,) = route.doc_ids
        return [first_tokens_passage(tok, doc_id, contracts[doc_id])]
    if config == "B":
        res = ix.search(archive, question, route.doc_ids, k=TOP_K, candidates=0)
        return [passage_of(h) for h in res.bm25[:TOP_K]]
    if config == "C" and route.kind == "brief":
        res = ix.search(archive, question, route.doc_ids, k=TOP_K, candidates=0)
        return [passage_of(h) for h in res.hybrid[:TOP_K]]
    if config == "C":
        res = ix.search(archive, question, route.doc_ids, k=TOP_K)
        return [passage_of(h) for h in res.reranked[:TOP_K]]
    raise ValueError(f"unknown config {config!r}")


# ---------------------------------------------------------------- one question -> one record

_PASSAGE_LABEL_RE = re.compile(r"^\[?P(\d+)\]?$", re.IGNORECASE)


def resolve_doc_id(doc_id: str, passages: list[dict]) -> str:
    """Map a passage label the model wrote instead of the doc_id ("P3", "[P3]") to that passage's doc_id.

    The 0.8B model sometimes cites the label it sees in the prompt. That is a formatting slip, not a
    fabrication, and the quote must still verify word for word in that contract (L3 is unchanged),
    so resolving the label cannot let a made-up claim through. Anything else is returned as is.
    """
    m = _PASSAGE_LABEL_RE.match(doc_id.strip())
    if m and 1 <= int(m.group(1)) <= len(passages):
        return passages[int(m.group(1)) - 1]["doc_id"]
    return doc_id


def answer_question(question: str, route: Route, archive: ix.Archive, contracts: dict[str, str],
                    lm: LM, config: str, meta: dict | None = None) -> dict[str, Any]:
    """Run router outcome -> retrieval -> model -> L3 -> L4 and return ONE record with every score.

    Nothing is thresholded here: `decide` does that later, offline. `meta` (doc_id -> metadata of the
    archive) is only needed for filter questions.
    """
    base: dict[str, Any] = {
        "question": question, "config": config, "route_kind": route.kind, "route_reason": route.reason,
        "model": lm.name, "dtype": lm.dtype, "device": lm.device,
        "device_name": torch.cuda.get_device_name(0) if lm.device == "cuda" else "cpu",
        "abstain_l0": route.abstain,
        # flash-linear-attention changes the kernels (and the floating-point results) of Qwen3.5
        "flash_linear_attention": importlib.util.find_spec("fla") is not None,
    }
    if route.abstain:  # L0: rules, no retrieval, no model call
        return {**base, "seconds": {"total": 0.0}}
    if route.kind == "filter":
        return {**base, **filter_question(question, route, archive, lm, meta or {})}

    t0 = time.perf_counter()
    passages = retrieve(question, route, archive, contracts, lm.tok, config)
    t_retrieve = time.perf_counter() - t0
    base["passages"] = [{k: v for k, v in p.items() if k != "text"} for p in passages]
    if not passages:  # nothing to read: no evidence is a rule-based "not found" too
        return {**base, "abstain_l0": True, "route_reason": "no passages retrieved",
                "seconds": {"retrieve": t_retrieve, "total": t_retrieve}}

    prompt = answer_prompt(lm.tok, question, passages)
    t1 = time.perf_counter()
    raw_text, n_prompt, pnf = generate_text(lm, prompt)  # L2 comes from the first generation step
    t_generate = time.perf_counter() - t1
    parsed = parse_answer(raw_text)

    # L3: verify each citation on its own (one claim per citation) so we know which ones pass.
    # allowed_doc_ids = the docs the model was shown: a quote from any other doc is rejected.
    t3 = time.perf_counter()
    allowed = {p["doc_id"] for p in passages}
    citations: list[dict[str, Any]] = []
    for raw_c in parsed.citations[:MAX_CITATIONS]:
        c = Citation(resolve_doc_id(raw_c.doc_id, passages), raw_c.section, raw_c.quote)
        kept, dropped = verify_answer([Claim(parsed.answer, [c])], contracts, allowed)
        entry: dict[str, Any] = {"doc_id": c.doc_id, "section": c.section, "quote": c.quote,
                                 "model_doc_id": raw_c.doc_id, "verified": bool(kept), "p_supports": None}
        if kept:
            v = kept[0].citations[0]
            entry.update(start=v.start, end=v.end, match=v.match, verified_quote=v.quote)
        else:
            entry["reason"] = dropped[0][1]
        citations.append(entry)
    t_verify = time.perf_counter() - t3

    # L4 only for VERIFIED citations, scored on the contract's own text (not the model's wording).
    t4 = time.perf_counter()
    for entry in citations:
        if entry["verified"]:
            entry["p_supports"] = p_supports(lm, question, entry["verified_quote"])
    t_sup = time.perf_counter() - t4

    total = time.perf_counter() - t0
    return {**base, "raw_text": raw_text, "answer": parsed.answer, "model_not_found": parsed.not_found,
            "parse_error": parsed.parse_error, "parse_lenient": parsed.lenient,
            "n_prompt_tokens": n_prompt, "p_not_found": pnf,
            "n_model_citations": len(parsed.citations), "citations": citations,
            "seconds": {"retrieve": t_retrieve, "generate": t_generate,
                        "verify": t_verify, "p_supports": t_sup, "total": total}}


# ---------------------------------------------------------------- filter questions (config C only)


def filter_question(question: str, route: Route, archive: ix.Archive, lm: LM,
                    meta: dict) -> dict[str, Any]:
    """"Which contracts have X?": metadata filter -> candidate docs -> a yes/no check per doc.

    For each candidate contract: hybrid search INSIDE it (no rerank, for speed), take the top 3
    chunks, ask the model "does this passage contain what the question asks about?" and keep the
    max P(yes). Thresholding (t_filter) happens in `decide_filter`. The best chunk is the
    citation; its text comes straight from the source, so it verifies trivially (we keep its
    offsets for highlighting). This is a preview of the Phase 6 clause table.
    """
    from archive_assistant.router import matches_filters

    t0 = time.perf_counter()
    candidates_docs = sorted(d for d, m in meta.items()
                             if d in archive.doc_ids and matches_filters(m, route.filters))
    candidates = []
    for doc_id in candidates_docs:
        res = ix.search(archive, question, {doc_id}, k=FILTER_TOP_CHUNKS, candidates=0)
        scored = []
        for h in res.hybrid[:FILTER_TOP_CHUNKS]:
            p_yes = yes_probability(lm, build_filter_messages(question, h.text)[0]["content"])
            scored.append((p_yes, h))
        if not scored:
            continue
        best_p, best = max(scored, key=lambda t: t[0])
        candidates.append({
            "doc_id": doc_id, "p_yes": [round(p, 6) for p, _ in scored], "p_yes_max": best_p,
            "chunk": {"chunk_id": best.chunk_id, "section": best.section, "start": best.start,
                      "end": best.end}})
    return {"kind": "filter", "n_candidates": len(candidates_docs), "candidates": candidates,
            "seconds": {"total": time.perf_counter() - t0}}


NO_MATCH = "No contracts in the archive match."


def decide_filter(record: dict, t_filter: float, layers_on: bool) -> dict[str, Any]:
    """Doc list from a stored filter record.

    Layers on: include a contract only if its best P(yes) >= t_filter (tuned on val, weighted toward
    fewer wrong contracts). Layers off: the raw yes/no vote (P(yes) >= 0.5). L0 still applies.
    An empty list means "No contracts in the archive match."
    """
    if record.get("abstain_l0"):
        return {"answer": NO_MATCH, "doc_ids": [], "citations": [], "abstained_by": "L0"}
    t = t_filter if layers_on else UNDECIDED_FILTER_THRESHOLD
    kept = [c for c in record["candidates"] if c["p_yes_max"] >= t]
    if not record["candidates"]:  # no candidate contract (metadata filter matched nothing): rules, not a model
        return {"answer": NO_MATCH, "doc_ids": [], "citations": [], "abstained_by": "L0-meta"}
    if not kept:
        return {"answer": NO_MATCH, "doc_ids": [], "citations": [], "abstained_by": "L4" if layers_on else "model"}
    return {"answer": f"{len(kept)} contract(s) match.", "doc_ids": [c["doc_id"] for c in kept],
            "citations": [{"doc_id": c["doc_id"], **c["chunk"]} for c in kept], "abstained_by": None}


# ---------------------------------------------------------------- the decision (thresholds applied offline)


def not_found(layer: str) -> dict[str, Any]:
    return {"answer": NOT_FOUND, "citations": [], "abstained_by": layer}


def decide(record: dict, thresholds: dict[str, float], layers_on: bool) -> dict[str, Any]:
    """Final answer (text + citations) or NOT_FOUND, and which layer abstained (None = answered).

    Layers on, in order:
      L0  router abstained (or nothing retrieved)                     -> "L0"
      L2  p_not_found >= t_nf                                         -> "L2"
      --  the model itself answered not_found / unparseable JSON      -> "model" / "parse"
      L3  keep only citations whose quote verified; none left         -> "L3"
      L4  keep only citations with p_supports >= t_sup; none left     -> "L4"
    Layers off: the parsed model answer as is, citations unfiltered (the record still says which
    verified, for scoring). L0 stays on in both modes: it is plain rules, not a model.
    Cheapest checks first, and each later layer only sees what the earlier ones let through.
    """
    if record.get("kind") == "filter":
        return decide_filter(record, thresholds.get("t_filter", UNDECIDED_FILTER_THRESHOLD), layers_on)
    if record["abstain_l0"]:
        return not_found("L0")
    if layers_on and record["p_not_found"] >= thresholds["t_nf"]:
        return not_found("L2")
    if record["model_not_found"]:
        return not_found("parse" if record["parse_error"] else "model")
    cits = record["citations"]
    if layers_on:
        cits = [c for c in cits if c["verified"]]
        if not cits:
            return not_found("L3")
        cits = [c for c in cits if c["p_supports"] >= thresholds["t_sup"]]
        if not cits:
            return not_found("L4")
    return {"answer": record["answer"], "citations": cits, "abstained_by": None}
