"""Score config D (Phase 5 LoRA) on the Phase 4 headline subset, to compare like with like against config C.

Where it sits: after `eval_answers.py score` (Phase 5). Phase 4's headline table used the "common subset",
the questions every config ran, which equals the A-eligible set (A is a subset of B, which is a subset of C).
Only D's raw files are local (C's are on Drive), so this rebuilds that subset from the router and scores D on it
with D's val-tuned thresholds. Run from the repo root: `uv run python scripts/score_d_subset.py`.
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))  # import the sibling script eval_answers.py
import eval_answers as ev

THRESHOLDS_PATH = Path("configs/answer_phase5_D.yaml")  # written by `eval_answers.py score` on D's val run


def main() -> None:
    th = yaml.safe_load(THRESHOLDS_PATH.read_text())["thresholds"]["D"]
    for split in ("val", "test"):
        _, qs, routes = ev.load_meta_questions(split)
        recs = ev.load_raw(Path("results"), split)["D"]
        subset = {q["qid"] for q in qs if ev.eligible("A", routes[q["qid"]]) and q["qid"] in recs}
        out = ev.score_config(ev.items_for(qs, recs, subset), th)
        for layers in ev.LAYERS:
            a = out[layers]
            print(f"{split} {layers} n={a['n']} halluc {a['hallucination_rate']:.1%} "
                  f"unsup {a['unsupported_answer_rate']:.1%} correct {a['correct_answer_rate']:.1%} "
                  f"answered {a['answer_rate_answerable']:.1%}")


if __name__ == "__main__":
    main()
