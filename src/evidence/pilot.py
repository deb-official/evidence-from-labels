"""The pilot's judge (protocol/v3/DEV_FORECAST.md), written before any pilot output was opened.

  forecast: freezes the judged forecast, prompt by prompt, from push.py's output into one file, with the simpler
            scores it is set against. The file is committed before the runs are read.
  read:     the runs against that file and nothing else: the curve and the clock (the pilot supports the forecast
            only if both pass), then what is reported beside them.
Nothing here is in the code id."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from evidence import push, tally

HORIZON = 250
RULES = ("kernel", "common", "row", "frozen")


def freeze(gram: Mapping, r: Mapping, gate: float, g: int = 8, among: Mapping[str, float] | None = None) -> dict:
    """The judged forecast ("kernel") and the other rules' from push.py's matrix and result r (its line, float32 slopes
    included), with every score who_flips reads (higher: likelier to flip). The prompts: those unpaid at the start and,
    if `among` (family_a's item_gaps) is given, with a positive gap there, which are the ones judged. A prompt that does
    not flip within push.take_off's horizon has no time (None)."""
    if "slopes" not in r:
        raise ValueError("the line's float32 slopes are missing: the push cannot be scaled without them")
    keys = [str(k) for k in gram["keys"]]
    if keys != list(r["keys"]):
        raise ValueError("the matrix and the line hold different prompts")
    lr, path = r["lr"], dict(r["path"], slopes=r["slopes"])
    start = np.asarray(gram["start"])
    unpaid = [i for i, k in enumerate(keys) if start[i, 1] < 0 and (among is None or among.get(k, 0) > 0)]
    times = {rule: push.take_off(gram, path, lr, r["share"], r["tokens"], gate, g, rule)["items"] for rule in RULES}
    own = np.diag(np.asarray(gram["ql"])) * push.push_of(start[:, 0], gate, g)
    speed = lr * np.asarray(gram["q_push"])[0]

    def soon(t: Sequence[float | None]) -> dict[str, float]:
        return {keys[i]: 1 / t[i] if t[i] is not None and t[i] <= HORIZON else 0.0 for i in unpaid}

    return {
        "items": {keys[i]: times["kernel"][i] for i in unpaid},
        "rules": {rule: {keys[i]: t[i] for i in unpaid} for rule, t in times.items()},
        "gaps": {keys[i]: float(-start[i, 1]) for i in unpaid},
        "start": {keys[i]: float(start[i, 0]) for i in unpaid},
        "scores": {
            "forecast": soon(times["kernel"]),
            "gap": {keys[i]: float(start[i, 1]) for i in unpaid},
            "start": {keys[i]: float(start[i, 0]) for i in unpaid},
            "first_push": {keys[i]: float(speed[i]) for i in unpaid},
            "push_over_gap": {keys[i]: float(speed[i] / -start[i, 1]) for i in unpaid},
            "own_push": {keys[i]: float(own[i]) for i in unpaid},
            "no_growth": soon(times["frozen"]),
        },
    }


def judge(frozen: Mapping, cells: Mapping[str, Sequence[Mapping[int, Mapping[str, bool]]]]) -> dict:
    """cells: {"N64": per seed {evaluation: {prompt: paid}}, "N256": ...}, plain SGD at the base rate. Per cell
    the curve, the clock, who flips (all prompts, and those the first push moves back) and tally.prompt_times;
    "supported" if both cells' curves and the pooled clock pass, None if anything judged is missing."""
    out: dict = {"cells": {}}
    back = {k for k, v in frozen["scores"]["first_push"].items() if v <= 0}
    for name, runs in cells.items():
        evals = sorted(set.intersection(*(set(r) for r in runs)))
        if evals[0] != 0 or evals[-1] != HORIZON:
            raise ValueError(f"{name}: evaluations from {evals[0]} to {evals[-1]}, not 0 to {HORIZON}")
        seeds = [tally.first_paid({s: r[s] for s in evals}) for r in runs]
        got = tally.prompt_times(frozen, seeds, HORIZON, evals=evals)
        scores = frozen["scores"]
        out["cells"][name] = {
            "times": got,
            "who_flips": tally.who_flips(scores, seeds, HORIZON),
            "who_flips_first_moved_back": tally.who_flips(
                {n: {k: v for k, v in s.items() if k in back} for n, s in scores.items()}, seeds, HORIZON
            ),
            "other_rules": {
                rule: {
                    k: (tally.prompt_times({**frozen, "items": t}, seeds, HORIZON, evals=evals) or {}).get(k)
                    for k in ("curve", "clock")
                }
                for rule, t in frozen["rules"].items()
                if rule != "kernel"
            },
        }
    got = [c["times"] for c in out["cells"].values()]
    out["clock"] = tally.clock_met([t and t["clock"] for t in got])
    whole = set(cells) == {"N64", "N256"} and all(got) and out["clock"] is not None
    out["supported"] = all(t["curve"]["met"] for t in got) and out["clock"]["met"] if whole else None
    flips = [c["who_flips"] for c in out["cells"].values()]
    out["who_flips_met"] = (
        all(w["auc"]["forecast"] >= tally.DIRECTION_BAR and w["auc"]["forecast"] > w["auc"]["gap"] for w in flips)
        if flips and all(flips)
        else None
    )
    return out


def against(
    frozen: Mapping, rivals: Mapping[str, Mapping[str, float | None]], cells: Mapping[str, Sequence[Mapping]]
) -> dict:
    """The rivals' flip times beside the judged ones, reported only. Per cell and rival: its curve and clock; who_flips
    with both scored 1/time (its "over": the judged area less the rival's, with the interval); and, over the prompts
    of which only one of the two says that they flip by HORIZON, the share the judged forecast calls rightly (the
    rival has the rest) with its 95% interval over bootstrap draws of those prompts."""
    soon = lambda t: {k: 0.0 if v is None or v > HORIZON else 1 / max(v, 0.1) for k, v in t.items()}  # noqa: E731
    calls = lambda t, k: t[k] is not None and t[k] <= HORIZON  # noqa: E731
    out: dict = {}
    for name, runs in cells.items():
        evals = sorted(set.intersection(*(set(r) for r in runs)))
        seeds = [tally.first_paid({s: r[s] for s in evals}) for r in runs]
        out[name] = {}
        for rival, t in rivals.items():
            if t.keys() != frozen["items"].keys():
                raise ValueError(f"{rival}: not the judged prompts")
            times = tally.prompt_times({**frozen, "items": t}, seeds, HORIZON, evals=evals) or {}
            split = [
                calls(frozen["items"], k) == (np.median([u.get(k, math.inf) for u in seeds]) <= HORIZON)
                for k in sorted(t)
                if calls(frozen["items"], k) != calls(t, k) and all(u.get(k, math.inf) > 0 for u in seeds)
            ]
            draws = np.random.default_rng(20261216).choice(split, (tally.PROMPT_DRAWS, len(split))) if split else None
            out[name][rival] = {
                "curve": times.get("curve"),
                "clock": times.get("clock"),
                "who_flips": tally.who_flips({"forecast": soon(frozen["items"]), rival: soon(t)}, seeds, HORIZON),
                "disagree": len(split),
                "judged_right": float(np.mean(split)) if split else None,
                "interval": [float(q) for q in np.quantile(draws.mean(1), [0.025, 0.975])] if split else None,
            }
    return out


def plain(x: object) -> object:
    """x with every number JSON can hold: one that is not finite (a prompt that never flips) becomes None."""
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [plain(v) for v in x]
    if isinstance(x, float | np.floating):
        return float(x) if math.isfinite(x) else None
    return bool(x) if isinstance(x, np.bool_) else x


def main(argv: list[str] | None = None) -> None:
    import argparse
    import hashlib

    ap = argparse.ArgumentParser(prog="python -m evidence.pilot", description="the pilot against its frozen forecast")
    sub = ap.add_subparsers(dest="do", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--push", required=True, help="push.py's folder")
    f.add_argument("--level", type=int, default=16)
    f.add_argument("--family-a", required=True, help="clock.family_a's file: the prompts' gaps and the pass rate")
    d = sub.add_parser("read")
    d.add_argument("--forecast", required=True)
    d.add_argument("--sha256", required=True, help="the forecast file's, as DEV_FORECAST.md records it")
    d.add_argument("--n64", nargs=3, required=True, help="the three seeds' run folders")
    d.add_argument("--n256", nargs=3, required=True)
    d.add_argument("--task", default="codiesp")
    d.add_argument("--rival", nargs=3, action="append", default=[], metavar=("NAME", "FILE", "SHA256"))
    for p in (f, d):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.do == "forecast":
        gram = dict(np.load(Path(a.push) / f"grams_k{a.level}.npz"))
        r, fa = (json.loads(Path(p).read_text()) for p in (Path(a.push) / f"push_k{a.level}.json", a.family_a))
        got = freeze(gram, r, fa["g0"], among=fa["per_level"][str(a.level)]["item_gaps"])
        got |= {"level": a.level, "gate": fa["g0"], "lr": r["lr"], "model": r["model"]}
        print(len(got["items"]), "prompts judged")
    else:
        from evidence import curve

        text = Path(a.forecast).read_bytes()
        if hashlib.sha256(text).hexdigest() != a.sha256:
            raise ValueError("not the forecast that was recorded")
        frozen, cuts = json.loads(text), {}
        xs = {f"{x.note.id}\t{x.label}": x for x in curve.chosen("dev", "probe", a.task)}
        cells = {}
        for name, folders, prompts in (("N64", a.n64, 8), ("N256", a.n256, 32)):
            configs = [json.loads((Path(d) / "config.json").read_text()) for d in folders]
            want = {"task": a.task, "top_k": frozen["level"], "k": 8, "prompts": prompts, "optimizer": "sgd"}
            want |= {"model": frozen["model"], "clip": 0.0, "dither": None, "reward_noise": None, "arm": "topk"}
            for folder, c in zip(folders, configs, strict=True):
                odd = [k for k, v in want.items() if c.get(k) != v]
                odd += [] if math.isclose(c["lr"], frozen["lr"], rel_tol=1e-4) else ["lr"]
                if odd:
                    raise ValueError(f"{folder}: its {', '.join(odd)} differ")
            if len({c["seed"] for c in configs}) != 3:
                raise ValueError(f"{name}: not three seeds")
            cells[name] = [
                tally.paid_by_step(d, xs, frozen["level"], c["top_words"], cuts)
                for d, c in zip(folders, configs, strict=True)
            ]
        rivals = {}
        for name, file, sha in a.rival:
            if hashlib.sha256(Path(file).read_bytes()).hexdigest() != sha:
                raise ValueError(f"{name}: not the forecast that was recorded")
            rivals[name] = json.loads(Path(file).read_text())["items"]
        got = judge(frozen, cells)
        if rivals:
            got["rivals"] = against(frozen, rivals, cells)
        print("supported:", got["supported"], "| who flips:", got["who_flips_met"])
    Path(a.out).write_text(json.dumps(plain(got), indent=1, allow_nan=False) + "\n")
    print(a.out, hashlib.sha256(Path(a.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
