"""The order of rewards, predicted before the confirmatory runs, and the tally of the predictions against the outcomes
(protocol/v2/PROTOCOL.md, sections 7 and 9).

    python -m evidence.predict calls --setting toxicspans-qwen --summaries DIR --L 24 --rewards a,b,c --out FILE
    python -m evidence.predict add --predictions FILE --values FILE
    python -m evidence.predict tally --predictions FILE [FILE ...] --outcomes FILE --out FILE

A method gives each reward a value on each item of a setting's development probe, or none (None) where it has no
value there. Its number for a reward is the mean of its values; the difference of two rewards is the mean, over the
items where both have a value, of the difference of their values. Its call on a pair (a, b): +1 when a comes first,
-1 when b does, 0 (a predicted tie) when the paired item-bootstrap 95% interval of the difference covers 0, and None
(no call) when fewer than MIN_ITEMS items have both values.

calls reads the curve module's model-free summaries (curve --uniform; <reward>_L<L>.json in DIR) and writes the
setting's predictions file with two methods that need no model:
    score        the preferred-quote score: an item's value is the end, the mean human score over the reward's
                 preferred set (curve.Curve.end)
    correlation  the equal-weight correlation: an item's value is the Pearson correlation of the reward and the human
                 score over the candidates, none where the reward does not vary (its preferred set is every candidate)
add puts another method's values in a predictions file: a JSON file with "method", "items" ([note, label] pairs, as
the predictions file's) and "values" ({reward: [value or null, ...]}).

model puts the starting model's methods in a predictions file (the addendum), from the curve module's per-item files
of a run with the model (curve --model ...: each candidate's log-probability and 16 sampled replies):
    start       the starting-model version of the score: the end with the candidates weighed by the starting model
    rerank1024  the mean human score of the best of 1,024 candidates drawn from the starting model, by the reward,
                ties broken by the draw (best_of, in closed form)
    rerank16    the human score of the valid sampled reply that the reward ranks first, ties averaged; 0 when no reply
                is valid
    agreement   the Pearson correlation of the reward and the human score over the valid sampled replies; none when
                fewer than 2 are valid or either does not vary
A sampled reply is valid when it passes the gate; its reward is training's (score.reward, less 1), the half-corrupted
reward's (corrupt50) on the item as the corrupt arm would give it, and the shuffled reward's the mean over the
permutations. Rewards from a model (the frozen copy) get their values from that model's run.

tally reads the predictions files (one per setting) and the outcomes (a TSV: setting, reward, seed, value; the
value is the run's test quote F1 after 150 updates) and writes, for each method against the score: the disagreement
pairs, how many each gets right, the difference with its bootstrap interval, and whether the score is promoted over
it (PROMOTE_AGAINST); Kendall's tau-b of each method's numbers against the outcome means, per setting; and, given a
"bar" method (the starting model's greedy quote F1 per item), the pass/fail calls against answer only (BASELINE).

A pair's outcome: the sign of the difference of seed means, or a tie (the pair is dropped) when the means are fewer
than OUTCOME_SE standard errors of the difference apart. A predicted tie is wrong. Disagreement pairs of the score and
a method: the pairs not dropped that both call (a tie is a call, None is not) and call differently. The tally's
bootstrap resamples each setting's items for the predictions and each cell's seeds for the outcomes; in each draw a
call is the sign of the resampled difference, and predicted ties, dropped pairs and pairs without a call keep their
status from the full data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from evidence import curve, score, tasks
from evidence.prompt import STARTED, parse
from evidence.untrained import PERMUTATIONS

DRAWS = 2000
SEED = "v2"  # the calls' bootstrap
TALLY_SEED = "v2-tally"
MIN_ITEMS = 30  # fewer items with values on both rewards: no call
OUTCOME_SE = 2.0  # outcome means closer than this many standard errors of the difference: a tie
MIN_PAIRS = 12  # promotion needs at least this many disagreement pairs against each method it is promoted over
PROMOTE_AGAINST = ("agreement", "correlation")
BASELINE = "codes"  # answer only: the pass/fail outcome compares each reward with it
Values = list[float | None]


def rng_of(seed: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))


def draws(n: int, seed: str, k: int = DRAWS) -> np.ndarray:
    """k resamples of n items (indices), the same for every pair and method of a setting."""
    return rng_of(seed).integers(0, n, size=(k, n))


def as_arrays(values: Values) -> tuple[np.ndarray, np.ndarray]:
    """The values with 0 where there is none, and where there is one."""
    has = np.array([v is not None for v in values])
    return np.array([v if v is not None else 0.0 for v in values], dtype=float), has


def number(values: Values) -> float | None:
    got = [v for v in values if v is not None]
    return float(np.mean(got)) if got else None


def difference(a: Values, b: Values, idx: np.ndarray | None = None) -> np.ndarray | float | None:
    """The mean over items with both values of a - b; with idx (draws x items), one mean per draw (nan where a draw
    has no such item)."""
    (va, ha), (vb, hb) = as_arrays(a), as_arrays(b)
    both, diff = ha & hb, va - vb
    if idx is None:
        return float(diff[both].mean()) if both.sum() >= MIN_ITEMS else None
    m = both[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (diff[idx] * m).sum(1) / m.sum(1)


def call(a: Values, b: Values, idx: np.ndarray) -> dict:
    """The call on (a, b), the difference and its bootstrap interval."""
    d = difference(a, b)
    if d is None:
        return {"call": None, "difference": None, "interval": None}
    boots = difference(a, b, idx)
    lo, hi = (float(x) for x in np.nanpercentile(boots, [2.5, 97.5]))
    return {"call": 0 if lo <= 0 <= hi else int(np.sign(d)), "difference": d, "interval": [lo, hi]}


def method_calls(values: dict[str, Values], idx: np.ndarray) -> dict:
    """A method's numbers and its calls on every pair of rewards, in the order the rewards are given."""
    names = list(values)
    return {
        "numbers": {r: number(v) for r, v in values.items()},
        "pairs": {f"{a}|{b}": call(values[a], values[b], idx) for a, b in itertools.combinations(names, 2)},
    }


# -- predictions -------------------------------------------------------------------------------------------------------


def from_summaries(root: Path, L: int, rewards: Sequence[str]) -> tuple[list[list[str]], dict[str, dict[str, Values]]]:
    """The items and the two model-free methods' values, from the curve module's summaries. Only the items that every
    reward's summary has are kept, in the first summary's order."""
    per = {}
    for r in rewards:
        d = json.loads((root / f"{r}_L{L}.json").read_text())
        per[r] = {(x["note"], x["label"]): x for x in d["per_item"]}
    first = list(per[rewards[0]])
    keys = [k for k in first if all(k in per[r] for r in rewards)]
    score = {r: [float(per[r][k]["end"]) for k in keys] for r in rewards}
    correlation: dict[str, Values] = {
        r: [float(per[r][k]["pearson"]) if per[r][k]["best"] < per[r][k]["candidates"] else None for k in keys]
        for r in rewards
    }
    return [list(k) for k in keys], {"score": score, "correlation": correlation}


def predictions(setting: str, items: list[list[str]], methods: dict[str, dict[str, Values]]) -> dict:
    idx = draws(len(items), f"{SEED}/{setting}")
    return {
        "setting": setting,
        "items": items,
        "methods": {m: {"values": v, **method_calls(v, idx)} for m, v in methods.items()},
    }


def add(pred: dict, method: str, items: list[list[str]], values: dict[str, Values]) -> dict:
    """The predictions with another method's values and calls. Its items must be the predictions' items."""
    if [list(k) for k in items] != pred["items"]:
        raise ValueError(f"{method}: its items are not the predictions' items")
    idx = draws(len(items), f"{SEED}/{pred['setting']}")
    out = dict(pred)
    out["methods"] = {**pred["methods"], method: {"values": values, **method_calls(values, idx)}}
    return out


# -- the starting model's methods -------------------------------------------------------------------------------------


def best_of(n: float, p: np.ndarray, r: np.ndarray, s: np.ndarray) -> float:
    """The mean human score of the best of n draws from p by the reward r, ties broken by the draw: over the reward's
    levels (r rounded to 12 places) from lowest to highest, the sum of (F_k^n - F_(k-1)^n) m_k, F_k the mass of the
    levels up to k and m_k the mean of s under p at level k. n = inf gives the end."""
    p = p / p.sum()
    values, inverse = np.unique(np.round(r, 12), return_inverse=True)
    w = np.bincount(inverse, weights=p, minlength=len(values))
    ws = np.bincount(inverse, weights=p * s, minlength=len(values))
    keep = w > 0
    w, m = w[keep], ws[keep] / w[keep]
    if n == math.inf:
        return float(m[-1])
    cum = np.minimum(np.cumsum(w), 1.0)
    prev = np.concatenate([[0.0], cum[:-1]])
    return float(((cum**n - prev**n) * m).sum())


class SampleRewards:
    """Each reward's score of a sampled reply that passes the gate, as training would give it, less 1."""

    def __init__(self, task: str, rewards: Sequence[str]):
        source = tasks.get(task)
        self.rewards = list(rewards)
        self.statistics = {kind: source.statistic(kind=kind) for kind in set(score.STATISTIC_OF.values())}
        self.shuffled = [source.statistic(permute=p) for p in PERMUTATIONS]
        gold = [x for x in curve.items("dev", task=task) if x.gold]
        self.corrupted = score.corrupt_choice(gold, 0.5)

    def __call__(self, item, text: str) -> dict[str, float]:
        out = {}
        for r in self.rewards:
            if r == "permuted":
                out[r] = float(
                    np.mean(
                        [
                            score.reward("permuted", item, text, g.weights(item.note, item.label)) - 1
                            for g in self.shuffled
                        ]
                    )
                )
            elif r == "corrupt50":
                chosen = (item.note.id, item.label) in self.corrupted
                out[r] = score.reward("corrupt", score.corrupted(item) if chosen else item, text) - 1
            else:
                kind = score.STATISTIC_OF.get(r)
                w = self.statistics[kind].weights(item.note, item.label) if kind else None
                out[r] = score.reward(r, item, text, w) - 1
        return out


def pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or a.std() <= curve.TIE or b.std() <= curve.TIE:
        return None
    return float(np.corrcoef(a, b)[0, 1])


MODEL_METHODS = ("start", "rerank1024", "rerank16", "agreement")


def item_row(d: dict, x, cand: curve.Rewards, on_samples: SampleRewards, rewards: Sequence[str]) -> dict | None:
    """One item's values of the four methods, from its per-item line; None when the item is left out (no candidate
    overlaps the human marks, as curve.read_item leaves it out)."""
    text = x.note.text
    kept: dict[str, float] = {}
    first: dict[str, int] = {}
    for (a, b), v in zip(d["spans"], d["logp"], strict=True):
        q = " ".join(text[a:b].split())
        kept.setdefault(q, v)
        first.setdefault(q, a)
    quotes = list(kept)
    if not x.mentions or not quotes:
        return None
    scored = cand(x, quotes, [first[q] for q in quotes])
    s = scored["human"][0]
    if s.max() == 0:
        return None
    lp = np.array(list(kept.values()))
    p = np.exp(lp - lp.max())
    valid = [STARTED + t for t in d.get("samples", []) if score.gate(parse(STARTED + t), x)]
    human = np.array([score.char_f1(parse(t).quotes, x) for t in valid])
    sampled = [on_samples(x, t) for t in valid]
    row: dict[str, dict[str, float | None]] = {m: {} for m in MODEL_METHODS}
    for r in rewards:
        if r in scored:
            row["start"][r] = float(np.mean([best_of(math.inf, p, v, s) for v in scored[r]]))
            row["rerank1024"][r] = float(np.mean([best_of(1024, p, v, s) for v in scored[r]]))
        if r in on_samples.rewards:
            if not valid:
                row["rerank16"][r], row["agreement"][r] = 0.0, None
                continue
            q = np.array([v[r] for v in sampled])
            row["rerank16"][r] = float(human[q >= q.max() - curve.TIE].mean())
            row["agreement"][r] = pearson(q, human)
    return row


def model_values(
    task: str, files: Sequence[Path], rewards: Sequence[str], keys: Sequence[Sequence[str]]
) -> dict[str, dict[str, Values]]:
    """The starting model's four methods, per reward, on the given items (none for an item that the files lack)."""
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev")
    on_samples = SampleRewards(task, [r for r in rewards if r in score.ARMS or r == "corrupt50"])
    got: dict[tuple[str, str], dict] = {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                row = item_row(d, xs[d["note"], d["label"]], cand, on_samples, rewards)
                if row is not None:
                    got[d["note"], d["label"]] = row
    out: dict[str, dict[str, Values]] = {}
    for m in MODEL_METHODS:
        names = [r for r in rewards if any(r in v[m] for v in got.values())]
        out[m] = {r: [got[k[0], k[1]][m].get(r) if (k[0], k[1]) in got else None for k in keys] for r in names}
    return out


# -- the tally ---------------------------------------------------------------------------------------------------------


def read_outcomes(path: Path) -> dict[tuple[str, str], list[float]]:
    """(setting, reward) -> the runs' values, in the file's order."""
    out: dict[tuple[str, str], list[float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out.setdefault((row["setting"], row["reward"]), []).append(float(row["value"]))
    return out


def outcome(a: Sequence[float], b: Sequence[float]) -> int:
    """+1, -1, or 0 (a tie: dropped) for two cells' seed values."""
    ma, mb = np.mean(a), np.mean(b)
    se = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)) if min(len(a), len(b)) > 1 else math.inf
    return 0 if abs(ma - mb) < OUTCOME_SE * se else int(np.sign(ma - mb))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    conc = disc = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif dx == dy:
            conc += 1
        else:
            disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / denom if denom else None


def pair_call(pairs: dict, a: str, b: str) -> int | None:
    """A method's call on (a, b), whichever order the pair was listed in."""
    if f"{a}|{b}" in pairs:
        return pairs[f"{a}|{b}"]["call"]
    c = pairs[f"{b}|{a}"]["call"]
    return None if c is None else -c


def tally(preds: Sequence[dict], outcomes: dict[tuple[str, str], list[float]], rewards: dict[str, list[str]]) -> dict:
    """rewards: per setting, the counted rewards (no reference reward)."""
    pairs = []  # (setting, a, b, outcome)
    for p in preds:
        s = p["setting"]
        for a, b in itertools.combinations(rewards[s], 2):
            pairs.append((s, a, b, outcome(outcomes[s, a], outcomes[s, b])))
    methods = sorted(set.intersection(*(set(p["methods"]) for p in preds)))
    by_setting = {p["setting"]: p for p in preds}

    def calls_of(m: str) -> dict[tuple[str, str, str], int | None]:
        return {(s, a, b): pair_call(by_setting[s]["methods"][m]["pairs"], a, b) for s, a, b, _ in pairs}

    full = {m: calls_of(m) for m in methods}
    result: dict = {"pairs": len(pairs), "dropped": sum(o == 0 for *_, o in pairs), "methods": {}}
    kept = [(s, a, b, o) for s, a, b, o in pairs if o != 0]
    for m in methods:
        right = sum(full[m][s, a, b] == o for s, a, b, o in kept)
        result["methods"][m] = {
            "right": right,
            "of": len(kept),
            "calls": sum(full[m][s, a, b] is not None for s, a, b, _ in kept),
        }

    # the bootstrap: per setting, item draws for the calls; per cell, seed draws for the outcomes
    rng = rng_of(TALLY_SEED)
    item_draws = {p["setting"]: rng.integers(0, len(p["items"]), size=(DRAWS, len(p["items"]))) for p in preds}
    seed_draws = {
        key: rng.integers(0, len(v), size=(DRAWS, len(v)))
        for key, v in sorted(outcomes.items())
        if key[0] in by_setting
    }

    def drawn_calls(m: str) -> dict[tuple[str, str, str], np.ndarray]:
        out = {}
        for s, a, b, _ in kept:
            c = full[m][s, a, b]
            if c in (None, 0):
                out[s, a, b] = np.full(DRAWS, c if c is not None else np.nan, dtype=float)
                continue
            v = by_setting[s]["methods"][m]["values"]
            d = difference(v[a], v[b], item_draws[s])
            out[s, a, b] = np.sign(d)
        return out

    drawn_outcomes = {}
    for s, a, b, _ in kept:
        va, vb = np.array(outcomes[s, a]), np.array(outcomes[s, b])
        ma = va[seed_draws[s, a]].mean(1)
        mb = vb[seed_draws[s, b]].mean(1)
        drawn_outcomes[s, a, b] = np.sign(ma - mb)
    score_drawn = drawn_calls("score")
    for m in methods:
        if m == "score":
            continue
        differ = [
            (s, a, b, o)
            for s, a, b, o in kept
            if full[m][s, a, b] is not None
            and full["score"][s, a, b] is not None
            and full[m][s, a, b] != full["score"][s, a, b]
        ]
        score_right = sum(full["score"][s, a, b] == o for s, a, b, o in differ)
        method_right = sum(full[m][s, a, b] == o for s, a, b, o in differ)
        boots = np.zeros(DRAWS)
        if differ:
            m_drawn = drawn_calls(m)
            for s, a, b, _ in differ:
                o = drawn_outcomes[s, a, b]
                boots += (score_drawn[s, a, b] == o).astype(float) - (m_drawn[s, a, b] == o).astype(float)
        lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        promoted = len(differ) >= MIN_PAIRS and score_right > method_right and lo > 0
        result["methods"][m]["against_score"] = {
            "disagreement_pairs": [f"{s}:{a}|{b}" for s, a, b, _ in differ],
            "score_right": score_right,
            "method_right": method_right,
            "difference": score_right - method_right,
            "interval": [lo, hi],
            "promoted": promoted if m in PROMOTE_AGAINST else None,
        }
    result["promoted"] = all(
        result["methods"][m]["against_score"]["promoted"] for m in PROMOTE_AGAINST if m in result["methods"]
    ) and all(m in result["methods"] for m in PROMOTE_AGAINST)
    result["tau"] = {
        s: {
            m: kendall_tau_b(
                [by_setting[s]["methods"][m]["numbers"][r] for r in rewards[s]],
                [float(np.mean(outcomes[s, r])) for r in rewards[s]],
            )
            for m in methods
            if all(by_setting[s]["methods"][m]["numbers"][r] is not None for r in rewards[s])
        }
        for s in by_setting
    }
    result["pass_fail"] = pass_fail(preds, outcomes, rewards)
    return result


def pass_fail(
    preds: Sequence[dict], outcomes: dict[tuple[str, str], list[float]], rewards: dict[str, list[str]]
) -> dict:
    """Per setting with a "bar" method: each reward's predicted pass (+1), fail (-1) or tie (0, wrong), from the paired
    item-bootstrap interval of its score less the bar, and its outcome against answer only (0: dropped)."""
    out = {}
    for p in preds:
        s = p["setting"]
        if "bar" not in p["methods"]:
            continue
        bar = next(iter(p["methods"]["bar"]["values"].values()))
        idx = draws(len(p["items"]), f"{SEED}/{s}/bar")
        rows = {}
        for r in rewards[s]:
            if r == BASELINE:
                continue
            predicted = call(p["methods"]["score"]["values"][r], bar, idx)["call"]
            happened = outcome(outcomes[s, r], outcomes[s, BASELINE])
            rows[r] = {
                "predicted": predicted,
                "outcome": happened,
                "right": None if happened == 0 else predicted == happened,
            }
        judged = [v["right"] for v in rows.values() if v["right"] is not None]
        out[s] = {"rewards": rows, "right": sum(judged), "of": len(judged)}
    return out


# -- the command line --------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calls", help="a setting's predictions from the curve module's model-free summaries")
    c.add_argument("--setting", required=True)
    c.add_argument("--summaries", type=Path, required=True)
    c.add_argument("--L", type=int, required=True)
    c.add_argument("--rewards", required=True, help="the rewards, joined by commas, the counted ones and the others")
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("add", help="another method's values, from the starting model")
    d.add_argument("--predictions", type=Path, required=True)
    d.add_argument("--values", type=Path, required=True)
    m = sub.add_parser("model", help="the starting model's methods, from the curve module's per-item files")
    m.add_argument("--predictions", type=Path, required=True)
    m.add_argument("--task", required=True, choices=tasks.TASKS)
    m.add_argument("--files", required=True, help="the per-item files (a glob)")
    m.add_argument("--rewards", required=True, help="the rewards, joined by commas")
    t = sub.add_parser("tally", help="the predictions against the outcomes")
    t.add_argument("--predictions", type=Path, nargs="+", required=True)
    t.add_argument("--outcomes", type=Path, required=True)
    t.add_argument("--counted", required=True, help="the counted rewards, joined by commas (the same in every setting)")
    t.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "calls":
        rewards = a.rewards.split(",")
        items, methods = from_summaries(a.summaries, a.L, rewards)
        a.out.write_text(json.dumps(predictions(a.setting, items, methods), indent=1) + "\n")
        print(f"{a.setting}: {len(items)} items, {len(rewards)} rewards -> {a.out}")
    elif a.command == "model":
        pred = json.loads(a.predictions.read_text())
        files = curve.matching(a.files)
        if not files:
            raise SystemExit(f"no files match {a.files}")
        for method, values in model_values(a.task, files, a.rewards.split(","), pred["items"]).items():
            pred = add(pred, method, pred["items"], values)
        a.predictions.write_text(json.dumps(pred, indent=1) + "\n")
        print(f"{pred['setting']}: added start, rerank1024, rerank16, agreement from {len(files)} files")
    elif a.command == "add":
        pred = json.loads(a.predictions.read_text())
        v = json.loads(a.values.read_text())
        a.predictions.write_text(json.dumps(add(pred, v["method"], v["items"], v["values"]), indent=1) + "\n")
        print(f"{pred['setting']}: added {v['method']}")
    else:
        preds = [json.loads(p.read_text()) for p in a.predictions]
        counted = a.counted.split(",")
        got = tally(preds, read_outcomes(a.outcomes), {p["setting"]: counted for p in preds})
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        for m, v in got["methods"].items():
            vs = v.get("against_score")
            print(
                f"{m:12s} right {v['right']}/{v['of']}"
                + (
                    f"; against the score: {len(vs['disagreement_pairs'])} pairs, score {vs['score_right']}, "
                    f"{m} {vs['method_right']}, interval {vs['interval']}"
                    if vs
                    else ""
                )
            )
        print("promoted:", got["promoted"])


if __name__ == "__main__":
    main()
