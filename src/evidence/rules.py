"""The statements of protocol/PROTOCOL.md, as code. Fixed before the runs that they judge (protocol/lock.json).

    python -m evidence.rules results/runs

Every training run is evaluated once, at its end, on all the test items (final_test.json). A statement compares arms
by quote F1 (accuracy for 4, evidence F1 end to end for 5) on one model, with the runs' seeds as the cases, and is
judged on each model: it holds on all of them, fails on one of them, or is undecided. One arm beats another when each
of its runs scores above each of the other's, and their means differ by at least MARGIN. With five runs an arm, the
first happens by chance 1 time in 252 if the arms do not differ.
Only finished runs count: a run is finished when its folder has the file `done`. scripts/ci/check_lock.py checks that
every run on the list is there and finished.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

MODELS = ("Qwen3-4B",)
MARGIN = 0.05  # quote F1 or evidence F1
HALF = 0.5  # statement 3: the share of the human arm's gain over codes that plant must reach
QUARTER = 0.25  # below this share, statement 3 fails
SLACK = 0.02  # statement 4: how much accuracy plant may lose against codes
LOSS = 0.05  # statement 4 fails if plant loses this much or more


def at_least(x: float, y: float) -> bool:
    """x >= y, where a difference of rounding error is no difference (0.35 - 0.2 is just under 0.15 in floats)."""
    return x >= y - 1e-9


@dataclass(frozen=True)
class Run:
    name: str
    model: str
    arm: str
    seed: int
    quote_f1: float
    accuracy: float
    evidence_f1: float


def finished(folder: Path) -> bool:
    return (folder / "done").exists()


def runs(root: Path) -> list[Run]:
    out = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if not finished(folder) or not (folder / "final_test.json").exists():
            continue
        cfg = json.loads((folder / "config.json").read_text())
        if "arm" not in cfg:  # the model before training: a reference, not an arm
            continue
        final = json.loads((folder / "final_test.json").read_text())
        scores = final["quote_f1"], final["accuracy"], final["evidence_f1"]
        out.append(Run(folder.name, cfg["model"], cfg["arm"], cfg["seed"], *scores))
    return out


@dataclass
class Verdict:
    rule: str
    verdict: str
    detail: str


def of(rs: list[Run], model: str, arm: str, what: str = "quote_f1") -> list[float]:
    return [getattr(r, what) for r in rs if r.model == model and r.arm == arm]


def beats(a: list[float], b: list[float]) -> str:
    if not a or not b:
        return "undecided"
    if min(a) > max(b) and at_least(mean(a) - mean(b), MARGIN):
        return "holds"
    return "fails" if mean(a) <= mean(b) else "undecided"


def share_of_gain(plant: list[float], codes: list[float], human: list[float]) -> str:
    if not plant or not codes or not human or mean(human) <= mean(codes):
        return "undecided"
    share = (mean(plant) - mean(codes)) / (mean(human) - mean(codes))
    return "holds" if at_least(share, HALF) else "fails" if not at_least(share, QUARTER) else "undecided"


def keeps_verdicts(plant: list[float], codes: list[float]) -> str:
    if not plant or not codes:
        return "undecided"
    drop = mean(codes) - mean(plant)
    return "holds" if at_least(SLACK, drop) else "fails" if at_least(drop, LOSS) else "undecided"


def overall(per_model: dict[str, str]) -> str:
    """Holds if it holds on every model, fails if it fails on one."""
    found = list(per_model.values())
    if "fails" in found:
        return "fails"
    return "holds" if found and all(v == "holds" for v in found) else "undecided"


def verdicts(root: Path) -> list[Verdict]:
    rs = runs(root)

    def judged(rule: str, judge) -> Verdict:
        per = {m: judge(m) for m in MODELS}
        return Verdict(rule, overall(per), ", ".join(f"{m}: {v}" for m, v in per.items()))

    return [
        judged("0 human beats codes, a control", lambda m: beats(of(rs, m, "human"), of(rs, m, "codes"))),
        judged("1 plant beats codes", lambda m: beats(of(rs, m, "plant"), of(rs, m, "codes"))),
        judged("2 plant beats permuted", lambda m: beats(of(rs, m, "plant"), of(rs, m, "permuted"))),
        judged(
            "3 half of the human gain",
            lambda m: share_of_gain(of(rs, m, "plant"), of(rs, m, "codes"), of(rs, m, "human")),
        ),
        judged(
            "4 verdicts kept",
            lambda m: keeps_verdicts(of(rs, m, "plant", "accuracy"), of(rs, m, "codes", "accuracy")),
        ),
        judged(
            "5 plant beats codes end to end",
            lambda m: beats(of(rs, m, "plant", "evidence_f1"), of(rs, m, "codes", "evidence_f1")),
        ),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    waiting = [f.name for f in sorted(a.results.iterdir()) if f.is_dir() and not finished(f)]
    if waiting:
        print(f"not finished, so not counted: {', '.join(waiting)}")
    for v in verdicts(a.results):
        print(json.dumps(asdict(v)) if a.json else f"{v.rule:32s} {v.verdict:10s} {v.detail}")


if __name__ == "__main__":
    main()
