"""Protocol v2's selection rule (protocol/v2/PROTOCOL.md, section 4): the pool's statistics on a task's development
probe, computed without a model, and the slate that the rule gives.

    python -m evidence.pool preferred --task toxicspans --L 24 --out FILE.json.gz [--extra NAME=MODULE:FACTORY:ARG]
    python -m evidence.pool select --preferred FILE.json.gz --predictions FILE --core a,b,c --pool x,y,z \\
        [--exempt codes] [--report-only frozen] [--size 10] --out FILE.json

preferred reads the development probe's items (curve.chosen) and leaves out those that curve.read_item leaves out, for
the same reasons: an item without marks, without a candidate, or with no candidate that overlaps the marks. For each
other item it writes the item, its number of candidates (curve.candidates, runs of 1 to L words), and for each reward
of curve.Rewards, and each reward from a model given with --extra, its preferred set and its end. The preferred set is
the indices of the candidates within curve.TIE of the reward's best, none when every candidate ties (no preference).
The end is the mean human score over that set. The shuffled labels (permuted) have several statistics, so they get the
mean end over them and no set.

select applies the rule to the rewards listed, the core (--core) and then the rest of the pool (--pool), in the
protocol's order:
1. A reward that has a preference on fewer than half the items is dropped.
2. Every pair is checked on the full pool before any reward is dropped: of each pair whose preferred sets are the same
   on at least 9 items in 10, the later-listed reward is dropped.
3. If more than SIZE rewards remain, the core is kept and the others are added one at a time. Each time the one added
   is the one that adds the most pairs that the score and the equal-weight correlation call differently in the
   setting's predictions (a pair that the correlation or the score cannot call does not count), ties broken by the
   listed order, until SIZE rewards.
The exempt rewards (answer only, the comparison reward of H2) and the core are never dropped. The report-only rewards
(the frozen copy) are in the core: their statistics, which need the model and come in their addendum, are reported if
the file has them and change nothing (no reward is dropped for having their preferred sets, and the fill counts none
of their pairs). Written: the arguments (the lists, in their order, which breaks the fill's ties, and the size), every
statistic, each reward dropped and why, each pair with the same preferred sets on at least 9 items in 10, each step of
the fill with every candidate's gain, the slate, and the slate's pairs that the two call differently, each with both
calls and whether it needs human marks (predict.MARKS), and their counts: all, those the score calls strictly (not a
tie), those the two call in opposite directions, and those without marks, all and strict. select stops unless the
preferred sets are those of the predictions' task, L and items (the same items, in any order: the preferred sets keep
the probe's order, the predictions sort them). The file of preferred sets is written with no time in its gzip header,
and select records the SHA-256 of its JSON, so a rebuild gives the same hash.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from evidence import code_id, curve, tasks
from evidence.predict import MARKS, model_of, pair_call

PREFERS = 0.5  # a reward with a preference on fewer than this share of the items is dropped
SAME = 0.9  # of two rewards with the same preferred sets on at least this share of the items, the later is dropped
SIZE = 10  # the most rewards in a slate
EXEMPT = ("codes",)  # answer only: H2 compares every reward with it
REPORT_ONLY = ("frozen",)  # the frozen copy: its statistics are reported and change no slate


def preferred(task: str, L: int, extra: dict[str, curve.Scorer] | None = None) -> dict:
    """Each kept item's preferred sets and ends (module docstring), and how many items were left out, and why."""
    rewards = curve.Rewards(task, "dev", extra)
    rows, left = [], {}
    for x in curve.chosen("dev", "probe", task):
        why = None
        if not x.mentions:
            why = "without evidence"
        elif not (found := curve.candidates(x.note.text, L)):
            why = "without candidates"
        else:
            quotes = [q for _, _, q in found]
            scores = rewards(x, quotes, [start for start, _, _ in found])
            s = scores["human"][0]
            if s.max() == 0:
                why = "no candidate overlaps the evidence"
        if why:
            left[why] = left.get(why, 0) + 1
            continue
        row = {"note": x.note.id, "label": x.label, "n": len(quotes), "rewards": {}}
        for name, variants in scores.items():
            bests = [r >= r.max() - curve.TIE for r in variants]
            end = float(np.mean([s[best].mean() for best in bests]))
            if len(variants) > 1:
                row["rewards"][name] = {"end": end, "variants": len(variants)}
            else:
                row["rewards"][name] = {
                    "end": end,
                    "best": None if bests[0].all() else np.flatnonzero(bests[0]).tolist(),
                }
        rows.append(row)
    return {"task": task, "split": "dev", "L": L, "code": code_id(), "items": len(rows), "left": left, "rows": rows}


def as_set(best: list[int] | None, n: int) -> frozenset[int]:
    """A preferred set; none (no preference) is every candidate."""
    return frozenset(range(n)) if best is None else frozenset(best)


def statistics(rows: Sequence[dict], names: Sequence[str]) -> dict:
    """Per reward: its end (mean and standard error over the items), the share of items where it has a preference,
    and the median size of its preferred set. Per pair, in the order given: the share of items where the two prefer
    the same candidates."""
    out: dict = {"items": len(rows), "rewards": {}, "pairs": {}}
    for r in names:
        ends = np.array([row["rewards"][r]["end"] for row in rows])
        sets = [row["rewards"][r]["best"] for row in rows]
        out["rewards"][r] = {
            "end": float(ends.mean()),
            "se": float(ends.std(ddof=1) / math.sqrt(len(ends))) if len(ends) > 1 else None,
            "prefers": float(np.mean([b is not None for b in sets])),
            "set": float(np.median([len(b) if b is not None else row["n"] for b, row in zip(sets, rows, strict=True)])),
        }
    for a, b in itertools.combinations(names, 2):
        same = [
            as_set(row["rewards"][a]["best"], row["n"]) == as_set(row["rewards"][b]["best"], row["n"]) for row in rows
        ]
        out["pairs"][f"{a}|{b}"] = float(np.mean(same))
    return out


def select(
    rows: Sequence[dict],
    pred: dict,
    core: Sequence[str],
    pool: Sequence[str],
    exempt: Sequence[str] = EXEMPT,
    report_only: Sequence[str] = REPORT_ONLY,
    size: int = SIZE,
) -> dict:
    """The rule (module docstring) on the preferred sets of rows and the calls of a setting's predictions."""
    listed = [*core, *pool]
    if len(set(listed)) != len(listed):
        raise ValueError("a reward is listed twice")
    if not rows:
        raise ValueError("no items")
    if outside := [r for r in report_only if r in pool]:
        raise ValueError(f"report-only rewards must be in the core, not the pool: {', '.join(outside)}")
    have = rows[0]["rewards"]
    if missing := [r for r in listed if r not in have and r not in report_only]:
        raise ValueError(f"rewards that the file does not score: {', '.join(missing)}")
    if several := [r for r in listed if r in have and "variants" in have[r]]:
        raise ValueError(f"rewards with several statistics have no preferred set: {', '.join(several)}")
    scored = [r for r in listed if r in have]
    stats = statistics(rows, scored)
    kept = set(core) | set(exempt)
    dropped: dict[str, list[str]] = {}
    for r in scored:
        if r not in kept and stats["rewards"][r]["prefers"] < PREFERS:
            dropped.setdefault(r, []).append(f"a preference on {stats['rewards'][r]['prefers']:.1%} of the items")
    same = []
    for a, b in itertools.combinations(scored, 2):  # every pair on the full pool; a is listed before b
        share = stats["pairs"][f"{a}|{b}"]
        if share < SAME:
            continue
        if a in report_only or b in report_only:
            outcome = "nothing dropped: the frozen copy changes no slate"
        elif b in kept:
            outcome = f"nothing dropped: {b} is kept whatever the rule shows"
        else:
            outcome = f"{b} dropped"
            dropped.setdefault(b, []).append(f"the same preferred sets as {a} on {share:.1%} of the items")
        same.append({"pair": f"{a}|{b}", "share": share, "outcome": outcome})
    left = [r for r in listed if r not in dropped]
    score, corr = pred["methods"]["score"]["pairs"], pred["methods"]["correlation"]["pairs"]

    def differs(a: str, b: str) -> bool:
        if a in report_only or b in report_only:
            return False
        c, d = pair_call(corr, a, b), pair_call(score, a, b)
        return c is not None and d is not None and c != d

    steps = []
    if len(left) > size:
        slate = [r for r in left if r in kept]
        rest = [r for r in left if r not in kept]
        while len(slate) < size and rest:
            gains = {r: sum(differs(r, c) for c in slate) for r in rest}
            best = max(rest, key=lambda r: (gains[r], -rest.index(r)))
            steps.append({"added": best, "pairs": gains[best], "gains": gains})
            slate.append(best)
            rest.remove(best)
    else:
        slate = left
    detail = {
        f"{a}|{b}": {
            "score": pair_call(score, a, b),
            "correlation": pair_call(corr, a, b),
            "marks": bool({a, b} & MARKS),
        }
        for a, b in itertools.combinations(slate, 2)
        if differs(a, b)
    }
    entries = detail.values()
    return {
        "statistics": stats,
        "dropped": dropped,
        "same": same,
        "fill": steps,
        "slate": slate,
        "left_out": [r for r in left if r not in slate],
        "differ": list(detail),
        "differ_detail": detail,
        "differ_counts": {
            "pairs": len(detail),
            "score_strict": sum(v["score"] != 0 for v in entries),
            "opposite": sum(v["score"] * v["correlation"] < 0 for v in entries),
            "without_marks": sum(not v["marks"] for v in entries),
            "without_marks_strict": sum(not v["marks"] and v["score"] != 0 for v in entries),
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preferred", help="each reward's preferred sets on a task's development probe")
    p.add_argument("--task", required=True, choices=tasks.TASKS)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--extra", action="append", default=[], help="NAME=MODULE:FACTORY[:ARG], a reward from a model")
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select", help="the selection rule on the preferred sets and a setting's predictions")
    s.add_argument("--preferred", type=Path, required=True)
    s.add_argument("--predictions", type=Path, required=True)
    s.add_argument("--core", required=True, help="the core, joined by commas, in the protocol's order")
    s.add_argument("--pool", required=True, help="the rest of the pool, joined by commas, in the protocol's order")
    s.add_argument("--exempt", default=",".join(EXEMPT))
    s.add_argument("--report-only", default=",".join(REPORT_ONLY))
    s.add_argument("--size", type=int, default=SIZE)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "preferred":
        got = preferred(a.task, a.L, curve.extras(a.extra))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_bytes(gzip.compress(json.dumps(got).encode(), mtime=0))  # no time in the header: the same bytes
        print(f"{a.task}: {got['items']} items -> {a.out}; left out: {got['left'] or 'none'}")
        return
    raw, praw = gzip.decompress(a.preferred.read_bytes()), a.predictions.read_bytes()
    d, pred = json.loads(raw), json.loads(praw)
    try:
        model_of(pred["setting"], d["task"])  # the predictions are those of a setting of the file's task
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if d["task"] != pred["task"] or d["L"] != pred["L"]:
        raise SystemExit(
            f"the preferred sets are of {d['task']} at L {d['L']}, the predictions of {pred['task']} at L {pred['L']}"
        )
    if sorted([r["note"], r["label"]] for r in d["rows"]) != sorted(pred["items"]):  # the same items, in any order
        raise SystemExit("the preferred sets' items are not the predictions' items")
    names = [[r for r in x.split(",") if r] for x in (a.core, a.pool, a.exempt, a.report_only)]
    got = select(d["rows"], pred, *names, size=a.size)
    got = {
        "setting": pred["setting"],
        "task": d["task"],
        "L": d["L"],
        "code": code_id(),
        "arguments": dict(zip(("core", "pool", "exempt", "report_only"), names, strict=True)) | {"size": a.size},
        "preferred": {"file": a.preferred.name, "sha256_json": hashlib.sha256(raw).hexdigest(), "code": d["code"]},
        "predictions": {"file": a.predictions.name, "sha256": hashlib.sha256(praw).hexdigest()},
        "left": d["left"],
        **got,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(got, indent=1) + "\n")
    for r, why in got["dropped"].items():
        print(f"dropped {r}: {'; '.join(why)}")
    for step in got["fill"]:
        print(f"added {step['added']}: +{step['pairs']} pairs")
    print(f"slate ({len(got['slate'])}): {', '.join(got['slate'])}; left out: {', '.join(got['left_out']) or 'none'}")
    n = got["differ_counts"]
    print(
        f"{n['pairs']} of the slate's pairs called differently by the score and the correlation: {n['score_strict']}"
        f" called strictly by the score, {n['opposite']} in opposite directions, {n['without_marks']} without marks"
        f" ({n['without_marks_strict']} strictly)"
    )


if __name__ == "__main__":
    main()
