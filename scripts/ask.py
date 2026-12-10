"""Ask the contract archive assistant questions from the terminal (the project's demo).

    uv run python scripts/ask.py                      # menu: pick a showcase question or type your own
    uv run python scripts/ask.py "your question"      # one question, then exit
    uv run python scripts/ask.py --base               # base Qwen3.5-0.8B without the LoRA adapter (config C)
    uv run python scripts/ask.py --layers-off         # show the model's raw answer, no abstention layers
    uv run python scripts/ask.py --details            # also print every score behind the decision

Runs on a CPU (about 20-60 s per question; first run downloads ~3 GB of models). How it works:
docs/HOW_IT_WORKS.md. The answers come from a 0.8B model: expect mistakes, and read the "why" lines.
"""

import argparse
import time

from archive_assistant.assistant import Assistant, ask, load_assistant

# Showcase questions, all from the TEST split (never used for training or tuning). What the
# fine-tuned model (config D, layers on) did on each in the Phase 5 eval is in the note.
# Contract ids are HAL-YEAR-NUMBER; counterparty names come from the real CUAD contracts.
PRESETS: list[tuple[str, str]] = [
    ("How much notice is needed to stop HAL-2017-0017 (our joint venture agreement) from renewing?",
     "answerable: eval answer was correct (90 days, verified quote)"),
    ("What is the governing law of HAL-2011-0007 (our distribution agreement)?",
     "answerable: eval answer was correct (New York)"),
    ("What insurance must a party maintain under HAL-1998-0001 (our marketing agreement)?",
     "answerable: eval answer was correct"),
    ("Is there a minimum purchase or volume commitment in HAL-2018-0008 (our supply agreement)?",
     "answerable: eval answer was correct"),
    ("Does HAL-1998-0021 (our services agreement) allow termination for convenience?",
     "unanswerable: the contract has no such clause -> should say not found"),
    ("Does HAL-2017-0013 (our supply agreement) give any party most-favored-nation pricing?",
     "unanswerable near-miss: a related clause exists, but not this one -> should say not found"),
    ("Does our agreement with Sandoval Wire & Cable Co. assign ownership of IP to a party?",
     "unanswerable: no contract with this company -> the router (L0) says not found, no model call"),
    ("Who is the CEO of Halcyon?",
     "off-topic: not about contracts -> the router (L0) says not found"),
    ("What is the standard notice period for terminating a commercial lease in California?",
     ("general legal question (should be not found): in the test eval the model answered from an "
      "unrelated contract; on the whole archive L2 catches it, barely. Try --layers-off")),
]


def show(a: Assistant, question: str, layers_on: bool, details: bool) -> None:
    t0 = time.time()
    out = ask(a, question, layers_on)
    secs = time.time() - t0
    rec = out["record"]
    print(f"\nroute: {out['route']['kind']} ({out['route']['reason']})")
    if out["abstained_by"]:
        print(f"\nANSWER: {out['answer']}")
        print(f"   why: {explain(out, a.thresholds)}")
    else:
        print(f"\nANSWER: {out['answer']}")
        for c in out["citations"]:
            quote = c.get("verified_quote", c["quote"])
            ok = "verified in the contract text" if c["verified"] else "NOT verified (layers off)"
            print(f"  - {c['doc_id']}{section_label(c['section'])} [{ok}]")
            print(f"    \"{quote[:400]}{'...' if len(quote) > 400 else ''}\"")
    if details and rec:
        print("\ndetails:")
        print(f"  passages read: {[p['doc_id'] + section_label(p['section']) for p in rec.get('passages', [])]}")
        if "p_not_found" in rec:
            print(f"  L2 p_not_found = {rec['p_not_found']:.4f} (abstain if >= {a.thresholds['t_nf']})")
            print(f"  raw model output: {rec['raw_text'][:500]}")
            for c in rec["citations"]:
                ps = "-" if c["p_supports"] is None else f"{c['p_supports']:.4f}"
                print(f"  citation {c['doc_id']}: L3 verified={c['verified']}  "
                      f"L4 p_supports={ps} (keep if >= {a.thresholds['t_sup']})")
    print(f"\n({secs:.1f} s)")


def section_label(section: str | None) -> str:
    """ ", section 4.2" or "" (76 contracts have no detectable headings; the model writes "(none)")."""
    return f", {section}" if section and section != "(none)" else ""


def explain(out: dict, th: dict) -> str:
    """One line on which abstention layer said "not found" and why."""
    rec, by = out["record"], out["abstained_by"]
    return {
        "L0": f"the router stopped it before any model call: {out['route']['reason']}",
        "L2": f"the model's first-token probability of 'not_found' was "
              f"{rec.get('p_not_found', 0):.3f} >= threshold {th['t_nf']}",
        "model": "the model itself answered not_found",
        "parse": "the model's output was not valid JSON",
        "L3": "none of the model's quotes could be found word for word in the contract",
        "L4": f"the yes/no check judged no verified quote to answer the question (threshold {th['t_sup']})",
        "filter-off": "filter questions are disabled in the demo",
    }.get(by, str(by))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="ask one question and exit")
    ap.add_argument("--base", action="store_true", help="base model without the LoRA adapter (config C)")
    ap.add_argument("--layers-off", action="store_true", help="raw model answer, abstention layers L2-L4 off")
    ap.add_argument("--details", action="store_true", help="print every score behind the decision")
    args = ap.parse_args()

    a = load_assistant(use_adapter=not args.base)
    layers_on = not args.layers_off
    print(f"\nready: config {a.config} ({'base model' if args.base else 'base + LoRA adapter'}), "
          f"abstention layers {'ON' if layers_on else 'OFF'}")
    if args.question:
        show(a, args.question, layers_on, args.details)
        return
    while True:
        print("\nShowcase questions (from the held-out test split):")
        for i, (q, note) in enumerate(PRESETS, start=1):
            print(f"  {i}. {q}\n     [{note}]")
        choice = input("\nNumber, your own question, or q to quit: ").strip()
        if choice.lower() in ("q", "quit", "exit", ""):
            break
        question = PRESETS[int(choice) - 1][0] if choice.isdigit() and 1 <= int(choice) <= len(PRESETS) else choice
        print(f"\nQ: {question}")
        show(a, question, layers_on, args.details)


if __name__ == "__main__":
    main()
