"""Phase 1 data pipeline: CUAD -> contracts, spans, simulated Halcyon metadata, split, chunks.

Run with `uv run python -m archive_assistant.ingest` (add `--force` to create a new split). It writes:
  data/processed/contracts.jsonl   one record per contract (509 after dropping one exact copy)
  data/processed/spans.jsonl       one record per labelled CUAD span
  data/company_meta.json           simulated Halcyon metadata (doc_id, date, department, owner, counterparty, parties)
  data/processed/split.json        contract-level train/val/test split (written once; later runs only load and verify it, `--force` rewrites)
  data/processed/chunks.jsonl      section-aware chunks (see chunking.py)
  results/phase1_data_stats.json   every statistic printed during the run

Everything is deterministic from SEED. `doc_id` (HAL-YYYY-NNNN) is THE id used downstream;
`cuad_title` is kept only for traceability back to the raw data.
"""

import hashlib
import json
import random
import re
import statistics
import sys
import zlib
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from archive_assistant.chunking import chunk_contract

SEED = 42
RAW = Path("data/raw/cuad/CUAD_v1/CUAD_v1.json")
# Pinned dataset revision (Phase 0): the same bytes everywhere, so every derived file is identical.
CUAD_REPO = "theatticusproject/cuad"
CUAD_REVISION = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"
PROCESSED = Path("data/processed")
META_PATH = Path("data/company_meta.json")
STATS_PATH = Path("results/phase1_data_stats.json")

# Split sizes requested by the plan: ~110 test, ~40 val, rest train.
N_TEST = 110
N_VAL = 40
# Near-duplicate detection: Jaccard overlap of character 8-grams of the normalized text.
# Why chars, not words: it also catches template siblings whose wording differs a little
# (NMF vs Palmer Square trademark licenses 0.65; Cerence vs Garrett IP agreements 0.42), which
# 5-word shingles missed. 0.35 was picked by looking at those known pairs.
NGRAM_CHARS = 8
JACCARD_THRESHOLD = 0.35
MAX_CHARS_FOR_NGRAMS = 20_000  # only the first 20k chars: caps the cost of the ~130k pairwise comparisons
# Pairs the text method cannot see but a human knows belong together (same brand family),
# written as cuad_title because doc_ids are derived from the data and could change.
MANUAL_GROUPS: list[tuple[str, str]] = [
    # EMERALDHEALTHTHERAPEUTICSINC vs EMERALDHEALTHBIOCEUTICALSINC: the same brand family, so the
    # company-name rule (exact match) misses it.
    (
        "EMERALDHEALTHTHERAPEUTICSINC_06_10_2020-EX-4.5-CONSULTING AGREEMENT - DR. GAETANO MORELLO N.D. INC.",
        "EmeraldHealthBioceuticalsInc_20200218_1-A_EX1A-6 MAT CTRCT_11987205_EX1A-6 MAT CTRCT_Development Agreement",
    ),
]
# A small share of contracts get routed to Legal regardless of type, for realism.
LEGAL_CHANCE = 0.10
SIM_YEARS = (1998, 2020)  # range for fully simulated dates (CUAD filings span about this)

Record = dict[str, Any]


# ---------------------------------------------------------------- 1. contracts and spans


def ensure_raw() -> None:
    """Download CUAD_v1.json (~40 MB) from the Hugging Face Hub on a fresh clone; no-op if present."""
    if RAW.exists():
        return
    from huggingface_hub import hf_hub_download

    print(f"downloading {CUAD_REPO} @ {CUAD_REVISION[:8]} ...", flush=True)
    hf_hub_download(CUAD_REPO, "CUAD_v1/CUAD_v1.json", repo_type="dataset", revision=CUAD_REVISION,
                    local_dir="data/raw/cuad")


def load_raw(path: Path = RAW) -> list[Record]:
    """Read CUAD (SQuAD format) into one plain dict per contract, with its spans."""
    data = json.loads(path.read_text())["data"]
    records: list[Record] = []
    for doc in data:
        para = doc["paragraphs"][0]  # CUAD has exactly one paragraph (the full text) per contract
        text = para["context"]
        seen: set[tuple[str, int, int]] = set()
        spans: list[Record] = []
        for qa in para["qas"]:
            category = qa["id"].split("__")[-1]  # id looks like "<title>__<Category>"
            for a in qa["answers"]:
                start, answer = a["answer_start"], a["text"]
                if not answer.strip():
                    continue
                end = start + len(answer)
                assert text[start:end] == answer, (doc["title"], category, start)
                if (category, start, end) in seen:  # CUAD sometimes repeats an identical span
                    continue
                seen.add((category, start, end))
                spans.append({"category": category, "start": start, "end": end, "text": answer})
        records.append({"cuad_title": doc["title"], "text": text, "spans": spans})
    return records


def drop_exact_duplicates(records: list[Record]) -> tuple[list[Record], list[dict[str, str]]]:
    """Drop byte-identical copies, keeping the one with the shortest title (no "(1)" suffix).

    Why: if both copies survived, one could land in train and one in test and the test
    score would be inflated by memorisation.
    """
    by_hash: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_hash[hashlib.sha256(r["text"].encode()).hexdigest()].append(r)
    keep: set[str] = set()
    dropped: list[dict[str, str]] = []
    for group in by_hash.values():
        group.sort(key=lambda r: (len(r["cuad_title"]), r["cuad_title"]))
        keep.add(group[0]["cuad_title"])
        for r in group[1:]:
            dropped.append(
                {
                    "dropped": r["cuad_title"],
                    "kept": group[0]["cuad_title"],
                    "reason": "exact duplicate text (sha256 identical)",
                }
            )
    return [r for r in records if r["cuad_title"] in keep], dropped


_DATE_FORMS = (
    re.compile(r"^(?P<company>.*?)_(?P<m>\d{2})_(?P<d>\d{2})_(?P<y>\d{4})"),  # NAME_MM_DD_YYYY-EX..
    re.compile(r"^(?P<company>.*?)_(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})_"),  # NAME_YYYYMMDD_8-K_..
)


def parse_title(title: str) -> tuple[str, str, int | None]:
    """Return (company, rest_of_title, filing_year) from a CUAD title.

    The company is the part before the date, uppercased, alphanumerics only. A few titles
    have no date ("VAPOTHERM, INC. - Manufacturing and Supply Agreement"); then the company
    is the part before " - " and there is no filing year.
    """
    for form in _DATE_FORMS:
        m = form.match(title)
        if m:
            return _norm_company(m["company"]), title[m.end("company") :], int(m["y"])
    company, _, rest = title.partition(" - ")
    return _norm_company(company), rest or title, None


def _norm_company(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


# First matching rule wins, so order matters. Keywords were tuned on titles only
# (never on contract text or labels). The company name is removed first so that
# "ADMA BioManufacturing" does not make an amendment a manufacturing contract.
TYPE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Franchise", ("franchise",)),
    ("Other", ("joint filing",)),  # SEC joint-filing statements, not commercial contracts
    ("Joint Venture/Collaboration", ("joint", "strategic alliance", "collaborat", "cooperation")),
    ("Distribution", ("distribut",)),
    (
        "Marketing/Reseller/Sponsorship",
        ("reseller", "remarketing", "marketing", "sponsorship", "endorsement", "promotion",
         "co-branding", "affiliate", "agency"),
    ),
    ("Supply/Manufacturing", ("supply", "manufactur")),
    ("Outsourcing", ("outsourc",)),
    ("License", ("licen", "intellectual property")),
    ("Development", ("development",)),
    (
        "Services/Consulting",
        ("consult", "service", "servicing", "maintenance", "hosting", "transportation", "support"),
    ),
]
OTHER = "Other"


def classify_type(title: str) -> str:
    rest = parse_title(title)[1].lower()
    for bucket, keywords in TYPE_RULES:
        if any(k in rest for k in keywords):
            return bucket
    return OTHER


# ---------------------------------------------------------------- 2. simulated Halcyon metadata

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MON = r"(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    # "March 1, 2010", "April. 1st 2019"
    re.compile(_MON + r"\s+(?P<d>\d{1,2})\s*(?:st|nd|rd|th)?\s*,?\s*(?P<y>\d{4})", re.IGNORECASE),
    # "the 15th day of June, 2012", "17t h day of February 2016", "20th day of Friday, March 2020"
    re.compile(
        r"(?P<d>\d{1,2})\s*(?:[a-z]\s?[a-z])?\s+day\s+of\s+(?:[a-z]+,\s*)?" + _MON + r"\W*(?P<y>\d{4})",
        re.IGNORECASE,
    ),
    # "15 June 2012"
    re.compile(r"(?P<d>\d{1,2})\s+" + _MON + r"\s*,?\s*(?P<y>\d{4})", re.IGNORECASE),
    # "1/1/2005", "12-31-1999"
    re.compile(r"(?P<m>\d{1,2})[/-](?P<d>\d{1,2})[/-](?P<y>\d{4})"),
]


def parse_date(text: str) -> date | None:
    """Parse the dates CUAD annotators highlighted. Returns None when no full date is found."""
    for pattern in _DATE_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        g = m.groupdict()
        month = _MONTHS.index(g["mon"].lower()) + 1 if g.get("mon") else int(g["m"])
        try:
            d = date(int(g["y"]), month, int(g["d"]))
        except ValueError:  # e.g. "February 30"
            continue
        if 1980 <= d.year <= 2021:  # sanity: CUAD filings are 1990s to 2020
            return d
    return None


def _random_date(rng: random.Random, year: int) -> date:
    # Day capped at 28 so every month is valid.
    return date(year, rng.randint(1, 12), rng.randint(1, 28))


DEPARTMENT_OF_TYPE = {
    "Distribution": "Sales",
    "Marketing/Reseller/Sponsorship": "Sales",
    "Franchise": "Sales",
    "Supply/Manufacturing": "Procurement",
    "Outsourcing": "Procurement",
    "Services/Consulting": "Procurement",
    "License": "R&D",
    "Development": "R&D",
    "Joint Venture/Collaboration": "R&D",
    "Other": "Legal",
}

# Fake employees, written out in code on purpose (no Faker): ~20 per department.
OWNERS = {
    "Sales": ["Alice Marlow", "Brian Castillo", "Chloe Nakamura", "Daniel Okafor", "Elena Petrova",
              "Felix Brandt", "Grace Lindholm", "Hector Salinas", "Isla Fraser", "Jamal Whitfield",
              "Katya Novak", "Liam O'Connell", "Mei Tanaka", "Nadia Haddad", "Oscar Lindqvist",
              "Priya Raman", "Quentin Bell", "Rosa Delgado", "Sven Eklund", "Tara Whitcomb"],
    "Procurement": ["Aaron Pike", "Bianca Rossi", "Carlos Mendes", "Dana Kowalski", "Emil Hartmann",
                    "Fatima Aziz", "Gustav Nilsson", "Hannah Brooks", "Ivan Sokolov", "Julia Moreau",
                    "Kenji Watanabe", "Lena Fischer", "Marcus Webb", "Nora Haugen", "Omar Farouk",
                    "Paula Greco", "Rafael Duarte", "Sofia Lund", "Tomas Vlach", "Ursula Keller"],
    "R&D": ["Amara Obi", "Benedikt Roth", "Camille Laurent", "Dmitri Volkov", "Esther Cohen",
            "Farid Karimi", "Greta Svensson", "Hiroshi Mori", "Ines Duval", "Jonas Berg",
            "Kavita Joshi", "Lucas Ferreira", "Mara Stein", "Nikhil Rao", "Olga Ivanova",
            "Pablo Navarro", "Rhea Kapoor", "Stefan Weiss", "Thea Madsen", "Viktor Horvat"],
    "Legal": ["Abigail Stone", "Bruno Costa", "Clara Hoffmann", "David Leclerc", "Eva Lindgren",
              "Francis Doyle", "Gabriela Ortiz", "Henrik Dahl", "Iris Vandenberg", "Jorge Ramos",
              "Karin Sommer", "Leon Baptiste", "Marta Zielinski", "Nils Andersen", "Odette Girard",
              "Pavel Kral", "Renata Silva", "Samuel Adler", "Tessa Morgan", "Umberto Conti"],
}


def build_metadata(records: list[Record], seed: int = SEED) -> list[Record]:
    """Assign doc_id, date, department and owner to every record (adds keys in place).

    Records are processed in cuad_title order with one seeded RNG, so the output depends
    only on the data and the seed, never on file order.
    """
    rng = random.Random(seed)
    records.sort(key=lambda r: r["cuad_title"])
    per_year: Counter[int] = Counter()
    for r in records:
        company, _, filing_year = parse_title(r["cuad_title"])
        r["company"] = company
        r["contract_type"] = classify_type(r["cuad_title"])

        # Date fallback chain: Agreement Date span, Effective Date span, filing year, simulated.
        d, source = None, ""
        for category, label in (("Agreement Date", "agreement_date"), ("Effective Date", "effective_date")):
            for span in r["spans"]:
                if span["category"] == category and (d := parse_date(span["text"])):
                    source = label
                    break
            if d:
                break
        if d is None and filing_year is not None:
            d, source = _random_date(rng, filing_year), "filing_year"
        if d is None:
            d, source = _random_date(rng, rng.randint(*SIM_YEARS)), "simulated"
        r["date"], r["date_source"] = d.isoformat(), source

        # Running number per year; titles are sorted, so numbering is stable.
        per_year[d.year] += 1
        r["doc_id"] = f"HAL-{d.year}-{per_year[d.year]:04d}"

        dept = DEPARTMENT_OF_TYPE[r["contract_type"]]
        if rng.random() < LEGAL_CHANCE:
            dept = "Legal"
        r["department"] = dept
        r["owner"] = rng.choice(OWNERS[dept])
    return records


# Counterparty names. The CUAD title holds the SEC *filer*, who is often not even a party, so a
# question about a contract should use a name from the "Parties" spans instead: that is what a
# Halcyon employee would say ("our agreement with Certegy"). Heuristic, not ground truth.
ROLE_WORDS = {
    "company", "licensee", "licensor", "distributor", "supplier", "seller", "purchaser", "buyer",
    "customer", "client", "agent", "manager", "sponsor", "shipper", "carrier", "transporter",
    "affiliate", "individual", "consultant", "contractor", "franchisee", "franchisor", "partner",
    "provider", "party", "parties", "party a", "party b", "you", "we", "us", "trust", "fund",
    "publisher", "reseller", "vendor", "manufacturer", "member", "owner", "lender", "borrower",
}
LEGAL_SUFFIX = re.compile(
    r"\b(inc|incorporated|corp|corporation|llc|l\.l\.c|ltd|limited|plc|gmbh|s\.a|sa|n\.v|nv|ag|co|"
    r"company|lp|l\.p|b\.v|a/s|ab)\b\.?$", re.IGNORECASE)
NOT_A_NAME = re.compile(r"referred|hereinafter|individually|collectively|together|each |signature|\"|\(", re.IGNORECASE)
MAX_PARTIES = 4


def clean_party(text: str) -> str | None:
    """One Parties span -> an organization-like name, or None. See the rules in the comments."""
    name = re.sub(r"\s+", " ", text).strip()
    name = re.split(r", (?:a|an) |, d/b/a| d/b/a", name)[0]  # "Foo Inc, a Delaware corporation" -> "Foo Inc"
    name = name.strip(" \t,;:\"'\u201c\u201d\u2018\u2019")
    if name.endswith(".") and not LEGAL_SUFFIX.search(name):  # keep the dot of "Inc." / "Co."
        name = name.rstrip(".")
    if not 2 <= len(name) <= 60 or not (name[0].isupper() or name[0].isdigit()):
        return None
    if name.lower() in ROLE_WORDS or name.lower().removeprefix("the ") in ROLE_WORDS:
        return None
    if NOT_A_NAME.search(name):
        return None
    # A bare capitalized word ("Tripath") is allowed but ranks below suffixed names.
    return name


def counterparty_names(spans: list[Record]) -> list[str]:
    """Cleaned party names, best first: legal-suffixed names, then the longest. Max MAX_PARTIES."""
    seen: dict[str, str] = {}
    for sp in spans:
        if sp["category"] == "Parties" and (n := clean_party(sp["text"])):
            seen.setdefault(n.lower(), n)
    ranked = sorted(seen.values(), key=lambda n: (not LEGAL_SUFFIX.search(n), -len(n), n))
    return ranked[:MAX_PARTIES]


# ---------------------------------------------------------------- 3. contract-level split


def ngram_set(text: str) -> set[int]:
    """Hashed character 8-grams of the normalized text (lowercase, non-alphanumerics -> one space).

    crc32 instead of hash(): Python's hash() is salted per process, crc32 is the same every run.
    """
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower())[:MAX_CHARS_FOR_NGRAMS]
    return {zlib.crc32(norm[i : i + NGRAM_CHARS].encode()) for i in range(max(1, len(norm) - NGRAM_CHARS + 1))}


def find_near_duplicates(records: list[Record]) -> list[tuple[str, str, float]]:
    """All pairs (doc_id, doc_id, jaccard) with Jaccard >= JACCARD_THRESHOLD."""
    sets = [ngram_set(r["text"]) for r in records]
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            small, big = sorted((len(sets[i]), len(sets[j])))
            # Jaccard can never exceed small/big, so skip pairs of very different size cheaply.
            if small / big < JACCARD_THRESHOLD:
                continue
            inter = len(sets[i] & sets[j])
            jac = inter / (len(sets[i]) + len(sets[j]) - inter)
            if jac >= JACCARD_THRESHOLD:
                pairs.append((records[i]["doc_id"], records[j]["doc_id"], round(jac, 3)))
    return pairs


def build_groups(
    records: list[Record], near_dups: list[tuple[str, str, float]],
    manual: list[tuple[str, str]] = MANUAL_GROUPS,
) -> dict[str, list[str]]:
    """Union-find: contracts of the same company, near-duplicate text or a manual pair share a group.

    Why: related contracts share boilerplate and parties. If siblings were split across
    train and test, the test would partly measure memorisation, not generalisation.
    """
    parent = {r["doc_id"]: r["doc_id"] for r in records}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving keeps the trees flat
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    first_of_company: dict[str, str] = {}
    for r in records:
        union(r["doc_id"], first_of_company.setdefault(r["company"], r["doc_id"]))
    for a, b, _ in near_dups:
        union(a, b)
    id_of_title = {r["cuad_title"]: r["doc_id"] for r in records}
    for t1, t2 in manual:
        if t1 in id_of_title and t2 in id_of_title:  # skip silently on test fixtures
            union(id_of_title[t1], id_of_title[t2])

    members: dict[str, list[str]] = defaultdict(list)
    for r in records:
        members[find(r["doc_id"])].append(r["doc_id"])
    ordered = sorted(sorted(m) for m in members.values())
    return {f"G{i:04d}": m for i, m in enumerate(ordered)}


def assign_split(
    records: list[Record], groups: dict[str, list[str]], seed: int = SEED,
    n_test: int = N_TEST, n_val: int = N_VAL,
) -> dict[str, list[str]]:
    """Greedy, roughly type-stratified assignment of whole groups to train/val/test.

    Shuffle groups with the seed, then place larger groups first (so they still fit), each
    into the split that is furthest below its per-type target share.
    """
    rng = random.Random(seed)
    type_of = {r["doc_id"]: r["contract_type"] for r in records}
    total = len(records)
    share = {"test": n_test / total, "val": n_val / total}
    share["train"] = 1 - share["test"] - share["val"]
    type_total = Counter(type_of.values())
    # target[split][type] = how many contracts of that type the split should end up with
    target = {s: {t: n * share[s] for t, n in type_total.items()} for s in share}
    have: dict[str, Counter[str]] = {s: Counter() for s in share}
    size = Counter[str]()
    goal = {"test": n_test, "val": n_val, "train": total - n_test - n_val}

    gids = list(groups)
    rng.shuffle(gids)
    gids.sort(key=lambda g: -len(groups[g]))  # stable sort keeps the shuffle among equal sizes
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for g in gids:
        members = groups[g]

        def score(s: str, members: list[str] = members) -> float:
            # Groups are indivisible and some are big (one company with many contracts), so a split
            # must be allowed to overshoot its goal a little (10% + 2), else big groups fit nowhere.
            if size[s] + len(members) > goal[s] * 1.1 + 2:
                return -1e9
            # relative deficit per type, plus a term for overall size
            per_type = sum((target[s][type_of[d]] - have[s][type_of[d]]) / target[s][type_of[d]]
                           for d in members)
            return per_type + (goal[s] - size[s]) / goal[s] * len(members)

        best = max(("test", "val", "train"), key=score)
        out[best].extend(members)
        size[best] += len(members)
        for d in members:
            have[best][type_of[d]] += 1
    return {s: sorted(v) for s, v in out.items()}


# ---------------------------------------------------------------- 5. runner


def _write_jsonl(path: Path, rows: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _summary(xs: list[int]) -> dict[str, float]:
    xs = sorted(xs)
    return {
        "mean": round(statistics.mean(xs), 1),
        "p50": statistics.median(xs),
        "p95": xs[int(0.95 * (len(xs) - 1))],
        "max": xs[-1],
    }


SPLIT_PATH = PROCESSED / "split.json"


def build_contracts(stats: Record) -> list[Record]:
    """Load CUAD, drop exact copies, add metadata, write contracts/spans/metadata files."""
    stats["seed"] = SEED
    stats["raw_sha256"] = hashlib.sha256(RAW.read_bytes()).hexdigest()
    records, dropped = drop_exact_duplicates(load_raw())
    stats["dropped_duplicates"] = dropped
    print("dropped:", json.dumps(dropped, indent=1))
    records = build_metadata(records)
    stats["n_contracts"] = len(records)
    type_counts = Counter(r["contract_type"] for r in records)
    stats["contract_type_counts"] = dict(type_counts.most_common())
    print(f"contracts: {len(records)}; types: {dict(type_counts.most_common())}")
    print(f"'Other' share: {type_counts[OTHER] / len(records):.1%}")

    contracts = [
        {"doc_id": r["doc_id"], "cuad_title": r["cuad_title"], "company": r["company"],
         "contract_type": r["contract_type"], "n_chars": len(r["text"]), "text": r["text"]}
        for r in records
    ]
    spans = [{"doc_id": r["doc_id"], **s} for r in records for s in r["spans"]]
    by_id = {r["doc_id"]: r for r in records}
    for s in spans:  # the round-trip check, once more on the final records
        assert by_id[s["doc_id"]]["text"][s["start"] : s["end"]] == s["text"]
    _write_jsonl(PROCESSED / "contracts.jsonl", contracts)
    _write_jsonl(PROCESSED / "spans.jsonl", spans)
    stats["n_spans"] = len(spans)
    print(f"spans: {len(spans)}")

    meta = {
        r["doc_id"]: {k: r[k] for k in ("cuad_title", "company", "contract_type", "department",
                                         "owner", "date", "date_source")}
        for r in records
    }
    for r in records:
        parties = counterparty_names(r["spans"])
        meta[r["doc_id"]]["counterparty"] = parties[0] if parties else None
        meta[r["doc_id"]]["parties"] = parties
    n_cp = sum(m["counterparty"] is not None for m in meta.values())
    stats["counterparty_coverage"] = round(n_cp / len(meta), 3)
    print(f"counterparty found for {n_cp}/{len(meta)} contracts")
    META_PATH.write_text(json.dumps({"seed": SEED, "docs": meta}, indent=1, ensure_ascii=False))
    stats["date_source_counts"] = dict(Counter(r["date_source"] for r in records))
    stats["department_counts"] = dict(Counter(r["department"] for r in records))
    print("date_source:", stats["date_source_counts"])
    print("department:", stats["department_counts"])
    return records


def make_split(records: list[Record], stats: Record, force: bool) -> dict[str, list[str]]:
    """Load the fixed split if it exists (and still matches the data); else create and write it.

    Why: everything downstream reads split.json, so it must never change silently. If the data
    changed under it we stop with an error; only --force rewrites it.
    """
    doc_ids = {r["doc_id"] for r in records}
    near = find_near_duplicates(records)
    print(f"near-duplicate pairs (Jaccard >= {JACCARD_THRESHOLD}): {len(near)}")
    title_of = {r["doc_id"]: r["cuad_title"] for r in records}
    for a, b, j in near:
        print(f"  {j}  {title_of[a]}  <->  {title_of[b]}")
    groups = build_groups(records, near)
    sizes = Counter(len(m) for m in groups.values())
    print("group size distribution (size: n groups):", dict(sorted(sizes.items())))

    if SPLIT_PATH.exists() and not force:
        saved = json.loads(SPLIT_PATH.read_text())
        split = {k: saved[k] for k in ("train", "val", "test")}
        saved_ids = {d for v in split.values() for d in v}
        if saved_ids != doc_ids:
            raise SystemExit(
                f"{SPLIT_PATH} does not match the current data: "
                f"{len(doc_ids - saved_ids)} doc_ids are new, {len(saved_ids - doc_ids)} are gone. "
                "The split is fixed on purpose; rerun with --force only if you accept a new split."
            )
        print(f"loaded and verified existing split from {SPLIT_PATH} (doc_ids match)")
    else:
        split = assign_split(records, groups)
        method = (
            "Union-find groups (same company, char-8-gram Jaccard >= 0.35, or manual pair) are "
            "shuffled with the seed and greedily assigned whole to test/val/train, balancing contract types."
        )
        SPLIT_PATH.write_text(json.dumps({"seed": SEED, "method": method, **split, "groups": groups}, indent=1))
        print(f"wrote new split to {SPLIT_PATH}")

    stats["near_duplicate_pairs"] = [
        {"a": title_of[a], "b": title_of[b], "jaccard": j} for a, b, j in near
    ]
    stats["group_size_distribution"] = {str(k): v for k, v in sorted(sizes.items())}
    stats["split_sizes"] = {s: len(v) for s, v in split.items()}
    type_of = {r["doc_id"]: r["contract_type"] for r in records}
    stats["split_type_distribution"] = {
        s: dict(Counter(type_of[d] for d in v).most_common()) for s, v in split.items()
    }
    return split


def split_report(stats: Record, split: dict[str, list[str]]) -> None:
    """Print split sizes, type mix and how evenly each CUAD category is spread over the splits."""
    has_cat: dict[str, set[str]] = defaultdict(set)
    for line in (PROCESSED / "spans.jsonl").open():
        s = json.loads(line)
        has_cat[s["category"]].add(s["doc_id"])
    stats["category_share_by_split"] = {
        c: {s: round(len(has_cat[c] & set(v)) / len(v), 2) for s, v in split.items()}
        for c in sorted(has_cat)
    }
    print("split sizes:", stats["split_sizes"])
    for s, dist in stats["split_type_distribution"].items():
        print(f"  {s}: {dist}")
    print("share of contracts having each category (train / val / test):")
    for c, sh in stats["category_share_by_split"].items():
        print(f"  {c:40s} {sh['train']:.2f} {sh['val']:.2f} {sh['test']:.2f}")


def make_chunks(records: list[Record], stats: Record) -> list[Record]:
    """Chunk every contract, check offsets, write chunks.jsonl and chunk statistics."""
    chunks: list[Record] = []
    text_of = {r["doc_id"]: r["text"] for r in records}
    for r in records:
        chunks.extend(chunk_contract(r["doc_id"], r["text"]))
    for c in chunks:
        assert text_of[c["doc_id"]][c["start"] : c["end"]] == c["text"]
    _write_jsonl(PROCESSED / "chunks.jsonl", chunks)

    sections_of: dict[str, list[str]] = defaultdict(list)  # doc_id -> section label of each chunk
    for c in chunks:
        sections_of[c["doc_id"]].append(c["section"])
    n = len(chunks)
    # "" = section unknown (no headings in that contract); "preamble" = text before the first heading.
    # Citations fall back to "chars start-end" when the section is empty.
    n_unknown = sum(c["section"] == "" for c in chunks)
    n_preamble = sum(c["section"] == "preamble" for c in chunks)
    no_heading = sum(all(sec == "" for sec in secs) for secs in sections_of.values())
    counts = [len(secs) for secs in sections_of.values()]
    stats["n_chunks"] = n
    stats["chunks_per_contract"] = {
        "mean": round(statistics.mean(counts), 1), "median": statistics.median(counts), "max": max(counts),
    }
    stats["chars_per_chunk"] = _summary([len(c["text"]) for c in chunks])
    stats["share_chunks_empty_section"] = round(n_unknown / n, 3)
    stats["share_chunks_preamble"] = round(n_preamble / n, 3)
    stats["share_chunks_labeled"] = round(1 - (n_unknown + n_preamble) / n, 3)
    stats["contracts_with_no_detected_heading"] = no_heading
    labeled = [c for c in chunks if c["section"] not in ("", "preamble")]
    step = max(1, len(labeled) // 2)  # two examples: one from the start, one from the middle
    stats["heading_examples"] = [
        {"doc_id": c["doc_id"], "section": c["section"], "title": c["section_title"]}
        for c in labeled[::step][:2]
    ]
    print(f"chunks: {n}; per contract {stats['chunks_per_contract']}")
    print(f"chars per chunk: {stats['chars_per_chunk']}")
    print(f"chunks with empty section: {n_unknown / n:.1%}; preamble: {n_preamble / n:.1%}; "
          f"labeled: {stats['share_chunks_labeled']:.1%}; "
          f"contracts with no detected heading: {no_heading}/{len(sections_of)}")
    print("heading examples:", stats["heading_examples"])
    return chunks


def span_coverage(chunks: list[Record], stats: Record) -> None:
    """Is each gold span fully inside at least one chunk? (matters for retrieval eval)"""
    chunks_of: dict[str, list[Record]] = defaultdict(list)
    for c in chunks:
        chunks_of[c["doc_id"]].append(c)
    spans = [json.loads(line) for line in (PROCESSED / "spans.jsonl").open()]
    inside = sum(
        any(c["start"] <= s["start"] and s["end"] <= c["end"] for c in chunks_of[s["doc_id"]])
        for s in spans
    )
    stats["span_coverage"] = {
        "inside_one_chunk": round(inside / len(spans), 4),
        "split_across_chunks": round(1 - inside / len(spans), 4),
    }
    print("span coverage:", stats["span_coverage"])


def main() -> None:
    force = "--force" in sys.argv[1:]
    ensure_raw()
    stats: Record = {}
    records = build_contracts(stats)
    split = make_split(records, stats, force)
    split_report(stats, split)
    chunks = make_chunks(records, stats)
    span_coverage(chunks, stats)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
