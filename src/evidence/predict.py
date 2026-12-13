"""The order of rewards, predicted before the confirmatory runs, and the tally of the predictions against the outcomes
(protocol/v2/PROTOCOL.md, sections 6 and 7).

    python -m evidence.predict calls --setting toxicspans-qwen --task toxicspans --summaries DIR --L 24 \
        --rewards a,b,c --out FILE
    python -m evidence.predict add-reward --predictions FILE --summary DIR/frozen_L24.json
    python -m evidence.predict model --predictions FILE --files GLOB --rewards a,b,c [--extra NAME=MODULE:FACTORY]
    python -m evidence.predict bar --predictions FILE --run DIR
    python -m evidence.predict trial --predictions FILE --runs REWARD=DIR [REWARD=DIR ...]
    python -m evidence.predict development --predictions FILE --outcomes FILE
    python -m evidence.predict add --predictions FILE --values FILE
    python -m evidence.predict tally --predictions FILE [FILE ...] --outcomes FILE --counted [SETTING=]a,b,c \
        [--rule se|welch] --out FILE

A method gives each reward a value on each item of a setting's development probe, or none (None) where it has no
value there. Its number for a reward is the mean of its values; the difference of two rewards is the mean, over the
items where both have a value, of the difference of their values. Its call on a pair (a, b): +1 when a comes first,
-1 when b does, 0 (a predicted tie) when the paired item-bootstrap 95% interval of the difference covers 0, and None
(no call) when fewer than MIN_ITEMS items have both values, or when the method has no value for a or b at all. The
bootstrap's draws of items are seeded by the task (SEED/<task>), so settings of one task share them.

calls reads the curve module's model-free summaries (curve --uniform; <reward>_L<L>.json in DIR, each checked to be
model-free, of the dev split, at that L) and writes the setting's predictions file, with the summaries' SHA-256 and
the code id, and two methods that need no model:
    score        the preferred-quote score: an item's value is the end, the mean human score over the reward's
                 preferred set (curve.Curve.end)
    correlation  the equal-weight correlation: an item's value is the Pearson correlation of the reward and the human
                 score over the candidates, none where the reward does not vary (its preferred set is every candidate)
add-reward merges one more reward into both, from its model-free summary (the frozen copy's, scored with each
setting's model), by item: none on an item the summary lacks; the other rewards' values and calls do not change.

model puts the starting model's methods in a predictions file (the addendum), from the curve module's per-item files
of a run with the model (curve --model ...: each candidate's log-probability and 16 sampled replies):
    start       the starting-model version of the score: the end with the candidates weighed by the starting model
    rerank1024  the mean human score of the best of 1,024 candidates drawn from the starting model, by the reward,
                ties broken by the draw (best_of, in closed form)
    rerank16    the human score of the valid sampled reply that the reward ranks first, ties averaged; 0 when no reply
                is valid
    agreement   the Pearson correlation of the reward and the human score over the valid sampled replies; none when
                fewer than 2 are valid or either does not vary
A sampled reply is valid when it passes the gate; its reward is training's (score.reward, less 1), corrupt50's as the
corrupt arm at share curve.CORRUPT would give it on the item, and the shuffled reward's the mean over the
permutations. A reward from a model (the frozen copy, given with --extra) gets start and rerank1024 values from its
scores of the candidates; rerank16 and agreement make no call on its pairs.

bar adds the pass bar: the starting model's greedy quote F1 per item (the replies begun as a yes in a run's update-0
evaluation, evals/step_0000.jsonl.gz). trial adds the one-seed trial run: per reward, the same quote F1 at update
TRIAL_STEP of that reward's seed-TRIAL_SEED run. development adds the development order: fixed calls from
development's outcomes (each reward's runs' values, by the outcome rule; a tie is a call), with no values, so that the
tally's bootstrap holds them; none for a reward development did not train. add puts any other method's values in
(a JSON file with "method", "items" and "values"); it replaces a method whole.

tally reads the predictions files (one per setting) and the outcomes (a TSV: setting, reward, seed, value; the value
is the run's test quote F1 after 150 updates). A cell (setting, reward) with fewer than MIN_SEEDS seeds leaves the
tally with its pairs, for every method (listed in the output). A pair's outcome: the sign of the difference of seed
means, or a tie (the pair is dropped) when the means are fewer than OUTCOME_SE standard errors of the difference apart
(rule "se"; rule "welch", reported beside it, puts the Welch t 97.5% quantile in place of OUTCOME_SE). A predicted tie
is wrong. Disagreement pairs of the score and a method: the pairs not dropped that both call (a tie is a call, None is
not) and call differently. Against the trial run, both are judged on the means of the seeds other than TRIAL_SEED.

For each method against the score: the disagreement pairs, how many each gets right, the difference with its
bootstrap interval, an exact one-sided sign test over the pairs where exactly one of the two is right, and the standing:
"ahead" when the score is right on more of at least MIN_PAIRS pairs, the interval lies above 0 and the sign test's p is
at most SIGN_ALPHA; "behind" when the interval lies below 0; else "level". The score is promoted when it is ahead of
every method in PROMOTE_AGAINST. Reported beside it: the verdict with each counted reward left out in turn, and on the
pairs of rewards that need no human marks (MARKS). The bootstrap draws items per task for the calls and seeds per cell
(each generator seeded by its own name, so the order of the files does not matter); in each draw a call is the sign of
the resampled difference, and predicted ties, fixed calls, dropped pairs and pairs without a call keep their status from
the full data. Descriptive, per setting: Kendall's tau-b of each method's numbers against the outcome means, over the
rewards it gives a number (with their count); top-1 regret, the best outcome mean less the mean outcome of the rewards
the method ranks first (ties within curve.TIE averaged); and, for settings of one task, the pairs decided in opposite
directions (two or more: the orders differ). Given a "bar" method: the pass/fail calls against answer only (BASELINE),
H2 per setting (holds when right on every decided reward, fails when wrong on two or more), right of decided over all
settings with its exact binomial interval, and the agreement baselines' own record (a predicted pass when the
interval of their mean lies above 0, a fail when below), reported.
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

from evidence import code_id, curve, score, tasks
from evidence.evaluate import read_lines
from evidence.prompt import STARTED, parse
from evidence.untrained import PERMUTATIONS

DRAWS = 2000
SEED = "v2"  # the calls' bootstrap, per task
TALLY_SEED = "v2-tally"
MIN_ITEMS = 30  # fewer items with values on both rewards: no call
OUTCOME_SE = 2.0  # outcome means closer than this many standard errors of the difference: a tie
MIN_SEEDS = 3  # a cell with fewer finished seeds leaves the tally, with its pairs
MIN_PAIRS = 12  # being ahead of a method needs at least this many disagreement pairs with it
SIGN_ALPHA = 0.05  # and the exact one-sided sign test at 1/2 over the pairs where exactly one is right
PROMOTE_AGAINST = ("agreement", "correlation")
BASELINE = "codes"  # answer only: the pass/fail outcome compares each reward with it
TRIAL_SEED = 1  # the trial run is this seed's run; against it, outcomes are the other seeds' means
TRIAL_STEP = 50
MARKS = frozenset({"human", "exact", "corrupt50", "annotated"})  # rewards built from human marks
SAMPLED = (*(a for a in score.ARMS if a not in ("corrupt", "annotated", "frozen", "silver")), "corrupt50")
Values = list[float | None]


def rng_of(seed: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))


def draws(n: int, seed: str, k: int = DRAWS) -> np.ndarray:
    """k resamples of n items (indices), the same for every pair and method of a task."""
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


def task_of(pred: dict) -> str:
    return pred.get("task") or pred["setting"].split("-")[0]


def pair_call(pairs: dict, a: str, b: str) -> int | None:
    """A method's call on (a, b), whichever order the pair was listed in; None when it has no such pair."""
    if f"{a}|{b}" in pairs:
        return pairs[f"{a}|{b}"]["call"]
    if f"{b}|{a}" in pairs:
        c = pairs[f"{b}|{a}"]["call"]
        return None if c is None else -c
    return None


# -- predictions -------------------------------------------------------------------------------------------------------


def read_summary(path: Path, L: int) -> tuple[dict, str]:
    """A model-free summary of the dev split at L, checked, and its SHA-256."""
    raw = path.read_bytes()
    d = json.loads(raw)
    for key, want in (("weights", "uniform"), ("split", "dev"), ("L", L)):
        if d.get(key) != want:
            raise ValueError(f"{path}: {key} is {d.get(key)!r}, not {want!r} (a model-free summary of dev at L {L})")
    return d, hashlib.sha256(raw).hexdigest()


def summary_values(d: dict, keys: Sequence[Sequence[str]]) -> tuple[Values, Values]:
    """A summary's score and correlation values on the given items (none on an item it lacks)."""
    per = {(x["note"], x["label"]): x for x in d["per_item"]}
    rows = [per.get((k[0], k[1])) for k in keys]
    ends = [float(x["end"]) if x else None for x in rows]
    corr = [float(x["pearson"]) if x and x["best"] < x["candidates"] else None for x in rows]
    return ends, corr


def from_summaries(
    root: Path, L: int, rewards: Sequence[str]
) -> tuple[list[list[str]], dict[str, dict[str, Values]], dict[str, str]]:
    """The items, the two model-free methods' values, and the summaries' SHA-256. Only the items that every reward's
    summary has are kept, in the first summary's order."""
    got, digests = {}, {}
    for r in rewards:
        path = root / f"{r}_L{L}.json"
        got[r], digests[path.name] = read_summary(path, L)
    first = [(x["note"], x["label"]) for x in got[rewards[0]]["per_item"]]
    have = [{(x["note"], x["label"]) for x in got[r]["per_item"]} for r in rewards]
    keys = [k for k in first if all(k in h for h in have)]
    methods: dict[str, dict[str, Values]] = {"score": {}, "correlation": {}}
    for r in rewards:
        methods["score"][r], methods["correlation"][r] = summary_values(got[r], keys)
    return [list(k) for k in keys], methods, digests


def predictions(
    setting: str,
    task: str,
    items: list[list[str]],
    methods: dict[str, dict[str, Values]],
    summaries: dict[str, str] | None = None,
    L: int | None = None,
) -> dict:
    idx = draws(len(items), f"{SEED}/{task}")
    return {
        "setting": setting,
        "task": task,
        "L": L,
        "provenance": {"code": code_id(), "summaries": dict(summaries or {})},
        "items": items,
        "methods": {m: {"values": v, **method_calls(v, idx)} for m, v in methods.items()},
    }


def with_method(pred: dict, method: str, values: dict[str, Values], **extra) -> dict:
    out = dict(pred)
    idx = draws(len(pred["items"]), f"{SEED}/{task_of(pred)}")
    out["methods"] = {**pred["methods"], method: {"values": values, **method_calls(values, idx), **extra}}
    return out


def add(pred: dict, method: str, items: list[list[str]], values: dict[str, Values]) -> dict:
    """The predictions with another method's values and calls (replacing a method of that name whole). Its items must
    be the predictions' items."""
    if [list(k) for k in items] != pred["items"]:
        raise ValueError(f"{method}: its items are not the predictions' items")
    return with_method(pred, method, values)


def add_reward(pred: dict, method: str, reward: str, items: Sequence[Sequence[str]], values: Values) -> dict:
    """The predictions with one more reward in a method: its values by item, none on an item it lacks. The method's
    calls are computed again with the same draws, so those of its other rewards do not change."""
    got = {(k[0], k[1]): v for k, v in zip(items, values, strict=True)}
    column = [got.get((k[0], k[1])) for k in pred["items"]]
    if all(v is None for v in column):
        raise ValueError(f"{reward}: no value on any of the predictions' items")
    old = pred["methods"].get(method, {}).get("values") or {}
    return with_method(pred, method, {**old, reward: column})


def add_summary(pred: dict, path: Path) -> dict:
    """One more reward in both model-free methods, from its model-free summary at the predictions' L."""
    d, digest = read_summary(path, pred["L"])
    ends, corr = summary_values(d, pred["items"])
    out = add_reward(pred, "score", d["reward"], pred["items"], ends)
    out = add_reward(out, "correlation", d["reward"], pred["items"], corr)
    out["provenance"] = {**pred["provenance"], "summaries": {**pred["provenance"]["summaries"], path.name: digest}}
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
    """Each reward's score of a sampled reply that passes the gate, as training would give it, less 1. Only the rewards
    in SAMPLED: the others need a model or items of their own."""

    def __init__(self, task: str, rewards: Sequence[str]):
        if odd := [r for r in rewards if r not in SAMPLED]:
            raise ValueError(f"no score of a sampled reply for {', '.join(odd)}")
        source = tasks.get(task)
        self.rewards = list(rewards)
        self.statistics = {kind: source.statistic(kind=kind) for kind in set(score.STATISTIC_OF.values())}
        self.shuffled = [source.statistic(permute=p) for p in PERMUTATIONS]
        gold = [x for x in curve.items("dev", task=task) if x.gold]
        self.corrupted = score.corrupt_choice(gold, curve.CORRUPT)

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
    task: str,
    files: Sequence[Path],
    rewards: Sequence[str],
    keys: Sequence[Sequence[str]],
    extra: dict[str, curve.Scorer] | None = None,
) -> dict[str, dict[str, Values]]:
    """The starting model's four methods, per reward, on the given items (none for an item that the files lack). extra:
    rewards from a model (the frozen copy), scored on the candidates only."""
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev", extra)
    on_samples = SampleRewards(task, [r for r in rewards if r in SAMPLED])
    got: dict[tuple[str, str], dict] = {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                key = (d["note"], d["label"] if "label" in d else d["code"])  # older files call the label "code"
                row = item_row(d, xs[key], cand, on_samples, rewards)
                if row is not None:
                    got[key] = row
    out: dict[str, dict[str, Values]] = {}
    for m in MODEL_METHODS:
        names = [r for r in rewards if any(r in v[m] for v in got.values())]
        out[m] = {r: [got[k[0], k[1]][m].get(r) if (k[0], k[1]) in got else None for k in keys] for r in names}
    return out


def started_values(run: Path, step: int, task: str, keys: Sequence[Sequence[str]]) -> Values:
    """Per item, the quote F1 of the greedy reply begun as a yes ("started" rows) in a run's evaluation at a step, as
    evaluate.started scores it; none for an item the evaluation lacks."""
    config = json.loads((run / "config.json").read_text())
    if config.get("task", "codiesp") != task:
        raise ValueError(f"{run}: a run on {config.get('task')}, not {task}")
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    got = {}
    for kind, note, label, text in read_lines(run / "evals" / f"step_{step:04d}.jsonl.gz"):
        if kind == "started" and (note, label) in xs:
            got[note, label] = score.char_f1(parse(STARTED + text).quotes, xs[note, label])
    return [got.get((k[0], k[1])) for k in keys]


def trial_values(runs: dict[str, Path], task: str, keys: Sequence[Sequence[str]]) -> dict[str, Values]:
    """The trial run's values: per reward, from its seed-TRIAL_SEED run's evaluation at update TRIAL_STEP."""
    out = {}
    for reward, run in runs.items():
        seed = json.loads((run / "config.json").read_text()).get("seed")
        if seed != TRIAL_SEED:
            raise ValueError(f"{run}: seed {seed}, but the trial run is seed {TRIAL_SEED}'s")
        out[reward] = started_values(run, TRIAL_STEP, task, keys)
    return out


def development(pred: dict, cells: dict[str, Sequence[float]]) -> dict:
    """The predictions with the development order: fixed calls on the pairs of rewards that development trained, from
    their runs' values by the outcome rule (a tie, 0, is a call); no values."""
    names = list(cells)
    pairs = {
        f"{a}|{b}": {
            "call": outcome(cells[a], cells[b]),
            "difference": float(np.mean(cells[a]) - np.mean(cells[b])),
            "interval": None,
        }
        for a, b in itertools.combinations(names, 2)
    }
    numbers = {r: float(np.mean(v)) for r, v in cells.items()}
    out = dict(pred)
    out["methods"] = {
        **pred["methods"],
        "development": {"values": None, "fixed": True, "numbers": numbers, "pairs": pairs},
    }
    return out


# -- statistics without scipy ------------------------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def t_quantile(p: float, df: float) -> float:
    """The p quantile (p > 1/2) of Student's t with df degrees of freedom, by bisection on its distribution."""

    def cdf(t: float) -> float:
        return 1 - 0.5 * betainc(df / 2, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def sign_p(k: int, n: int) -> float:
    """The exact one-sided p of k or more successes in n trials at 1/2."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n if n else 1.0


def binomial_interval(k: int, n: int, level: float = 0.95) -> list[float] | None:
    """The exact (Clopper-Pearson) interval of a share k/n."""
    if n == 0:
        return None
    a = (1 - level) / 2

    def tail_up(p: float) -> float:  # P(X >= k)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def tail_down(p: float) -> float:  # P(X <= k)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))

    def solve(f, rising: bool) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            below = f(mid) < a
            lo, hi = (mid, hi) if below == rising else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(tail_up, True)
    upper = 1.0 if k == n else solve(tail_down, False)
    return [lower, upper]


# -- the tally ---------------------------------------------------------------------------------------------------------

Cells = dict[tuple[str, str], dict[int, float]]


def read_outcomes(path: Path) -> Cells:
    """(setting, reward) -> {seed: the run's value}."""
    out: Cells = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cell = out.setdefault((row["setting"], row["reward"]), {})
            seed = int(row["seed"])
            if seed in cell:
                raise ValueError(f"{path}: two values for {row['setting']}, {row['reward']}, seed {seed}")
            cell[seed] = float(row["value"])
    return out


def outcome(a: Sequence[float], b: Sequence[float], rule: str = "se") -> int:
    """+1, -1, or 0 (a tie: dropped) for two cells' seed values."""
    if not len(a) or not len(b):
        raise ValueError("an outcome needs at least one value in each cell")
    ma, mb = np.mean(a), np.mean(b)
    if min(len(a), len(b)) < 2:
        return 0
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se = math.sqrt(va + vb)
    k = OUTCOME_SE
    if rule == "welch" and se > 0:
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        k = t_quantile(0.975, df)
    elif rule not in ("se", "welch"):
        raise ValueError(f"unknown outcome rule {rule!r}")
    return 0 if abs(ma - mb) < k * se or ma == mb else int(np.sign(ma - mb))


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


def standing(score_right: int, method_right: int, n: int, interval: Sequence[float]) -> dict:
    """The score against a method on n disagreement pairs."""
    p = sign_p(score_right, score_right + method_right)
    ahead = n >= MIN_PAIRS and score_right > method_right and interval[0] > 0 and p <= SIGN_ALPHA
    return {"sign_p": p, "standing": "ahead" if ahead else "behind" if interval[1] < 0 else "level"}


Pair = tuple[str, str, str]  # setting, a, b


def tally(preds: Sequence[dict], outcomes: Cells, counted: dict[str, list[str]], rule: str = "se") -> dict:
    """counted: per setting, the counted rewards (no reference reward)."""
    by_setting = {p["setting"]: p for p in preds}
    if len(by_setting) != len(preds):
        raise ValueError("two predictions files for one setting")
    settings = sorted(by_setting)
    methods = sorted(m for m in set.intersection(*(set(p["methods"]) for p in preds)) if m != "bar")
    if "score" not in methods:
        raise ValueError("every predictions file needs the score")

    def usable(cells: Cells) -> tuple[Cells, dict[str, int]]:
        keep, short = {}, {}
        for s in settings:
            for r in counted[s]:
                got = cells.get((s, r), {})
                if len(got) >= MIN_SEEDS:
                    keep[s, r] = got
                else:
                    short[f"{s}/{r}"] = len(got)
        return keep, short

    def decided(cells: Cells) -> dict[Pair, int]:
        return {
            (s, a, b): outcome(list(cells[s, a].values()), list(cells[s, b].values()), rule)
            for s in settings
            for a, b in itertools.combinations(counted[s], 2)
            if (s, a) in cells and (s, b) in cells
        }

    cells, short = usable(outcomes)
    outs = decided(cells)
    calls = {m: {k: pair_call(by_setting[k[0]]["methods"][m]["pairs"], k[1], k[2]) for k in outs} for m in methods}
    kept = [k for k, o in outs.items() if o != 0]
    result: dict = {
        "rule": rule,
        "pairs": len(outs),
        "dropped": sum(o == 0 for o in outs.values()),
        "cells_left_out": short,
        "methods": {
            m: {
                "right": sum(calls[m][k] == outs[k] for k in kept),
                "of": len(kept),
                "calls": sum(calls[m][k] is not None for k in kept),
            }
            for m in methods
        },
    }

    # the bootstrap: item draws per task, seed draws per cell, each from a generator of its own name
    tasks_of = {s: task_of(by_setting[s]) for s in settings}
    sizes: dict[str, int] = {}
    for s in settings:
        n = len(by_setting[s]["items"])
        if sizes.setdefault(tasks_of[s], n) != n:
            raise ValueError(f"the settings of {tasks_of[s]} have different items")
    item_draws = {t: draws(n, f"{TALLY_SEED}/{t}") for t, n in sizes.items()}

    def drawn_outcomes(cells: Cells, pairs: Sequence[Pair], tag: str) -> dict[Pair, np.ndarray]:
        means = {}
        for s, r in {(s, x) for s, a, b in pairs for x in (a, b)}:
            v = np.array(list(cells[s, r].values()))
            idx = rng_of(f"{TALLY_SEED}/{s}/{r}{tag}").integers(0, len(v), size=(DRAWS, len(v)))
            means[s, r] = v[idx].mean(1)
        return {(s, a, b): np.sign(means[s, a] - means[s, b]) for s, a, b in pairs}

    def drawn_calls(m: str, pairs: Sequence[Pair]) -> dict[Pair, np.ndarray]:
        out = {}
        for s, a, b in pairs:
            c = calls[m][s, a, b]
            method = by_setting[s]["methods"][m]
            if c in (None, 0) or method.get("fixed"):
                out[s, a, b] = np.full(DRAWS, c if c is not None else np.nan, dtype=float)
                continue
            v = method["values"]
            out[s, a, b] = np.sign(difference(v[a], v[b], item_draws[tasks_of[s]]))
        return out

    def versus(m: str, outs_m: dict[Pair, int], cells_m: Cells, tag: str) -> dict:
        differ = [
            k
            for k, o in outs_m.items()
            if o != 0 and calls[m][k] is not None and calls["score"][k] is not None and calls[m][k] != calls["score"][k]
        ]
        right_s = {k: calls["score"][k] == outs_m[k] for k in differ}
        right_m = {k: calls[m][k] == outs_m[k] for k in differ}
        o_drawn = drawn_outcomes(cells_m, differ, tag)
        s_drawn, m_drawn = drawn_calls("score", differ), drawn_calls(m, differ)
        each = {k: (s_drawn[k] == o_drawn[k]).astype(float) - (m_drawn[k] == o_drawn[k]).astype(float) for k in differ}

        def verdict(subset: Sequence[Pair]) -> dict:
            boots = sum((each[k] for k in subset), np.zeros(DRAWS))
            interval = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
            sr, mr = sum(right_s[k] for k in subset), sum(right_m[k] for k in subset)
            return {
                "pairs": len(subset),
                "score_right": sr,
                "method_right": mr,
                "difference": sr - mr,
                "interval": interval,
                **standing(sr, mr, len(subset), interval),
            }

        got = {"disagreement_pairs": [f"{s}:{a}|{b}" for s, a, b in differ], **verdict(differ)}
        if m in PROMOTE_AGAINST:
            got["promoted"] = got["standing"] == "ahead"
            rewards = sorted({r for s in settings for r in counted[s]})
            got["leave_one_out"] = {r: verdict([k for k in differ if r not in k[1:]])["standing"] for r in rewards}
            got["mark_free"] = verdict([k for k in differ if not set(k[1:]) & MARKS])
        return got

    trial_cells, trial_short = usable(
        {k: {seed: v for seed, v in c.items() if seed != TRIAL_SEED} for k, c in outcomes.items()}
    )
    for m in methods:
        if m == "score":
            continue
        if m == "trial":
            result["methods"][m]["against_score"] = versus(m, decided(trial_cells), trial_cells, "/trial")
            result["methods"][m]["cells_left_out"] = trial_short
        else:
            result["methods"][m]["against_score"] = versus(m, outs, cells, "")
    against = [result["methods"][m]["against_score"] for m in PROMOTE_AGAINST if m in result["methods"]]
    result["promoted"] = len(against) == len(PROMOTE_AGAINST) and all(v["promoted"] for v in against)

    # descriptive
    means = {k: float(np.mean(list(v.values()))) for k, v in cells.items()}
    result["tau"], result["top1_regret"] = {}, {}
    for s in settings:
        have = [r for r in counted[s] if (s, r) in cells]
        result["tau"][s], result["top1_regret"][s] = {}, {}
        for m in methods:
            numbers = by_setting[s]["methods"][m]["numbers"]
            ranked = [r for r in have if numbers.get(r) is not None]
            if len(ranked) < 2:
                continue
            tau = kendall_tau_b([numbers[r] for r in ranked], [means[s, r] for r in ranked])
            result["tau"][s][m] = {"tau": tau, "n": len(ranked)}
            best = max(numbers[r] for r in ranked)
            top = [r for r in ranked if numbers[r] >= best - curve.TIE]
            result["top1_regret"][s][m] = max(means[s, r] for r in have) - float(np.mean([means[s, r] for r in top]))

    def decided_in(s: str, a: str, b: str) -> int:
        """The outcome of (a, b) in a setting, whichever order its counted list gives them in; 0 when not decided."""
        if (s, a, b) in outs:
            return outs[s, a, b]
        return -outs.get((s, b, a), 0)

    result["orders_differ"] = {}
    for s1, s2 in itertools.combinations(settings, 2):
        if tasks_of[s1] != tasks_of[s2]:
            continue
        opposite = [f"{a}|{b}" for (s, a, b), o in outs.items() if s == s1 and o != 0 and decided_in(s2, a, b) == -o]
        result["orders_differ"][f"{s1}|{s2}"] = {"opposite": opposite, "differ": len(opposite) >= 2}
    result["pass_fail"] = pass_fail(preds, outcomes, counted, rule)
    return result


def pass_fail(preds: Sequence[dict], outcomes: Cells, counted: dict[str, list[str]], rule: str = "se") -> dict:
    """Per setting with a "bar" method: each reward's predicted pass (+1), fail (-1) or tie (0, wrong), from the paired
    item-bootstrap interval of its score less the bar, and its outcome against answer only (0: dropped); H2's verdict;
    and the agreement baselines' record. Over all settings: right of decided, with its exact interval."""
    out: dict = {"settings": {}}
    total_right = total_of = 0
    for p in preds:
        s = p["setting"]
        if "bar" not in p["methods"]:
            continue
        bar = next(iter(p["methods"]["bar"]["values"].values()))
        idx = draws(len(p["items"]), f"{SEED}/{task_of(p)}/bar")
        zeros: Values = [0.0] * len(p["items"])
        base = outcomes.get((s, BASELINE), {})
        rows, theirs = {}, {m: {} for m in PROMOTE_AGAINST if m in p["methods"]}
        for r in counted[s]:
            cell = outcomes.get((s, r), {})
            if r == BASELINE or len(cell) < MIN_SEEDS or len(base) < MIN_SEEDS:
                continue
            happened = outcome(list(cell.values()), list(base.values()), rule)
            predicted = call(p["methods"]["score"]["values"][r], bar, idx)["call"]
            rows[r] = {
                "predicted": predicted,
                "outcome": happened,
                "right": None if happened == 0 else predicted == happened,
            }
            for m in theirs:
                v = (p["methods"][m].get("values") or {}).get(r)
                c = None if v is None else call(v, zeros, idx)["call"]
                theirs[m][r] = {"predicted": c, "right": None if happened == 0 or c is None else c == happened}
        judged = [v["right"] for v in rows.values() if v["right"] is not None]
        wrong = len(judged) - sum(judged)
        verdict = "holds" if judged and not wrong else "fails" if wrong >= 2 else "neither"
        out["settings"][s] = {
            "rewards": rows,
            "right": sum(judged),
            "of": len(judged),
            "undecided": len(rows) - len(judged),
            "h2": verdict,
            "baselines": {
                m: {
                    "rewards": v,
                    "right": sum(bool(x["right"]) for x in v.values()),
                    "of": sum(x["right"] is not None for x in v.values()),
                }
                for m, v in theirs.items()
            },
        }
        total_right, total_of = total_right + sum(judged), total_of + len(judged)
    out["right"], out["of"], out["interval"] = total_right, total_of, binomial_interval(total_right, total_of)
    return out


# -- the command line --------------------------------------------------------------------------------------------------


def counted_lists(specs: Sequence[str], settings: Sequence[str]) -> dict[str, list[str]]:
    """--counted a,b,c (every setting) and SETTING=a,b,c (that setting), the latter winning."""
    default, own = None, {}
    for spec in specs:
        name, sep, rewards = spec.partition("=")
        if sep:
            own[name] = rewards.split(",")
        else:
            default = name.split(",")
    if unknown := set(own) - set(settings):
        raise ValueError(f"--counted names settings without predictions: {', '.join(sorted(unknown))}")
    out = {}
    for s in settings:
        if s not in own and default is None:
            raise ValueError(f"no counted rewards for {s}")
        out[s] = own.get(s, default)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calls", help="a setting's predictions from the curve module's model-free summaries")
    c.add_argument("--setting", required=True)
    c.add_argument("--task", required=True, choices=tasks.TASKS)
    c.add_argument("--summaries", type=Path, required=True)
    c.add_argument("--L", type=int, required=True)
    c.add_argument("--rewards", required=True, help="the rewards, joined by commas, the counted ones and the others")
    c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("add-reward", help="one more reward in the model-free methods, from its model-free summary")
    r.add_argument("--predictions", type=Path, required=True)
    r.add_argument("--summary", type=Path, required=True)
    m = sub.add_parser("model", help="the starting model's methods, from the curve module's per-item files")
    m.add_argument("--predictions", type=Path, required=True)
    m.add_argument("--files", required=True, help="the per-item files (a glob)")
    m.add_argument("--rewards", required=True, help="the rewards, joined by commas")
    m.add_argument("--extra", nargs="*", default=[], help="rewards from a model: NAME=MODULE:FACTORY")
    b = sub.add_parser("bar", help="the pass bar, from a run's update-0 evaluation")
    b.add_argument("--predictions", type=Path, required=True)
    b.add_argument("--run", type=Path, required=True)
    t = sub.add_parser("trial", help="the one-seed trial run, from each reward's seed-1 run at update 50")
    t.add_argument("--predictions", type=Path, required=True)
    t.add_argument("--runs", nargs="+", required=True, help="REWARD=RUN_DIR")
    v = sub.add_parser("development", help="the development order: fixed calls from development's outcomes")
    v.add_argument("--predictions", type=Path, required=True)
    v.add_argument("--outcomes", type=Path, required=True, help="a TSV: reward, seed, value")
    d = sub.add_parser("add", help="another method's values (replacing a method of that name whole)")
    d.add_argument("--predictions", type=Path, required=True)
    d.add_argument("--values", type=Path, required=True)
    y = sub.add_parser("tally", help="the predictions against the outcomes")
    y.add_argument("--predictions", type=Path, nargs="+", required=True)
    y.add_argument("--outcomes", type=Path, required=True)
    y.add_argument("--counted", action="append", required=True, help="a,b,c for every setting, or SETTING=a,b,c")
    y.add_argument("--rule", choices=("se", "welch"), default="se")
    y.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    def save(pred: dict, what: str) -> None:
        a.predictions.write_text(json.dumps(pred, indent=1) + "\n")
        print(f"{pred['setting']}: {what}")

    if a.command == "calls":
        rewards = a.rewards.split(",")
        items, methods, digests = from_summaries(a.summaries, a.L, rewards)
        a.out.write_text(json.dumps(predictions(a.setting, a.task, items, methods, digests, a.L), indent=1) + "\n")
        print(f"{a.setting}: {len(items)} items, {len(rewards)} rewards -> {a.out}")
        return
    if a.command == "tally":
        preds = [json.loads(p.read_text()) for p in a.predictions]
        counted = counted_lists(a.counted, [p["setting"] for p in preds])
        got = tally(preds, read_outcomes(a.outcomes), counted, a.rule)
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        for name, row in got["methods"].items():
            vs = row.get("against_score")
            print(
                f"{name:12s} right {row['right']}/{row['of']}"
                + (
                    f"; against the score: {vs['pairs']} pairs, score {vs['score_right']}, {name} {vs['method_right']},"
                    f" interval {vs['interval']}, sign p {vs['sign_p']:.3f}: {vs['standing']}"
                    if vs
                    else ""
                )
            )
        print("promoted:", got["promoted"])
        return
    pred = json.loads(a.predictions.read_text())
    if a.command == "add-reward":
        save(add_summary(pred, a.summary), f"added {a.summary.name} to score and correlation")
    elif a.command == "model":
        files = curve.matching(a.files)
        if not files:
            raise SystemExit(f"no files match {a.files}")
        got = model_values(task_of(pred), files, a.rewards.split(","), pred["items"], curve.extras(a.extra))
        for method, values in got.items():
            pred = add(pred, method, pred["items"], values)
        save(pred, f"added {', '.join(MODEL_METHODS)} from {len(files)} files")
    elif a.command == "bar":
        save(add(pred, "bar", pred["items"], {"bar": started_values(a.run, 0, task_of(pred), pred["items"])}), "bar")
    elif a.command == "trial":
        runs = {spec.partition("=")[0]: Path(spec.partition("=")[2]) for spec in a.runs}
        save(add(pred, "trial", pred["items"], trial_values(runs, task_of(pred), pred["items"])), "trial run")
    elif a.command == "development":
        cells: dict[str, list[float]] = {}
        with a.outcomes.open(newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                cells.setdefault(row["reward"], []).append(float(row["value"]))
        save(development(pred, cells), f"development order of {len(cells)} rewards")
    else:
        v = json.loads(a.values.read_text())
        save(add(pred, v["method"], v["items"], v["values"]), f"added {v['method']}")


if __name__ == "__main__":
    main()
