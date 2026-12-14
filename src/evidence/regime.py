"""Protocol v3a: the regime test on protocol v2's runs (protocol/v3/PROTOCOL.md).

Which method computed before training orders the rewards as training does, early and late in training: the first-order
term (the derivative at 0 of the human score under the starting model tilted toward the reward, curve.py's slope) or
v2's score P (the human score of the reward's preferred set). This module only adds to v2's analysis: it reads v2's
locked predictions, the starting model's passes that v2's addenda make, and v2's runs, and changes none of v2's files.

Its methods, per item, from the starting model's pass (the probability of every candidate):
- first_order: Cov_{pi_0}(z_r, s), z_r the reward standardized under pi_0 (curve.curve's slope; 0 for a reward constant
  under pi_0 on the item);
- reach: the chance that a group of GROUP replies sampled from pi_0 holds at least one of the reward's preferred
  candidates, 1 - (1 - m)^GROUP, m being pi_0's probability of the preferred set, not renormalized over the candidates;
- variance: the reward's variance under pi_0 renormalized over the candidates.
A reward with several variants (permuted) gets the mean over its variants, as curve does.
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

from evidence import code_id, curve, predict

GROUP = 8  # replies per item in v2's training (train.py --k)
SEED = "v3"  # the item bootstrap's draws are seeded "v3/<task>", so the two models of a task share them
METHODS = ("first_order", "reach", "variance")
HERE = Path(__file__)


def analysis_digest() -> str:
    """The SHA-256 of this file, which v3's lock names (it is not part of the code id: it decides no run)."""
    return hashlib.sha256(HERE.read_bytes()).hexdigest()


def read_candidates(d: dict, x, cand: curve.Rewards) -> tuple[np.ndarray, dict[str, list[np.ndarray]]] | None:
    """One item's candidates from its line of a starting-model pass, as curve.read_item reads them: each distinct quote
    once, with the log-probability of its first run. Gives (log-probabilities, every reward's scores of the candidates,
    human among them); None when curve.read_item would leave the item out (no mention, no candidate, or no candidate
    that overlaps the marks)."""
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
    if scored["human"][0].max() == 0:
        return None
    return np.array(list(kept.values()), dtype=float), scored


def item_terms(d: dict, x, cand: curve.Rewards, rewards: Sequence[str]) -> dict[str, dict[str, float]] | None:
    """One item's methods, per reward, from its line of a starting-model pass; None when read_candidates leaves the
    item out."""
    got = read_candidates(d, x, cand)
    if got is None:
        return None
    lp, scored = got
    s = scored["human"][0]
    mass = np.exp(lp)  # pi_0's probability of each candidate, as the model gives it
    p = np.exp(lp - curve.logsumexp(lp))  # renormalized over the candidates
    row: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    for r in rewards:
        if r not in scored:
            continue
        slopes, reach, var = [], [], []
        for v in scored[r]:
            slopes.append(curve.curve(lp, v, s, (0.0,)).slope)
            best = v >= v.max() - curve.TIE
            m = min(float(mass[best].sum()), 1.0)
            reach.append(1.0 - (1.0 - m) ** GROUP)
            mean = float(p @ v)
            var.append(max(float(p @ (v - mean) ** 2), 0.0))
        row["first_order"][r] = float(np.mean(slopes))
        row["reach"][r] = float(np.mean(reach))
        row["variance"][r] = float(np.mean(var))
    return row


def term_values(
    task: str,
    files: Sequence[Path],
    rewards: Sequence[str],
    keys: Sequence[Sequence[str]],
    extra: dict[str, curve.Scorer] | None = None,
) -> dict[str, dict[str, predict.Values]]:
    """The methods' per-item values, per reward, on the given items (none for an item the files lack or leave out)."""
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev", extra)
    got: dict[tuple[str, str], dict] = {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                key = (d["note"], d["label"] if "label" in d else d["code"])  # older files call the label "code"
                if key in got:
                    raise ValueError(f"{f}: {' '.join(key)} is read a second time")
                row = item_terms(d, xs[key], cand, rewards)
                if row is not None:
                    got[key] = row
    out: dict[str, dict[str, predict.Values]] = {}
    for m in METHODS:
        names = [r for r in rewards if any(r in v[m] for v in got.values())]
        out[m] = {r: [got[(k[0], k[1])][m].get(r) if (k[0], k[1]) in got else None for k in keys] for r in names}
    return out


def first_order(pred: dict, files: Sequence[Path], rewards: Sequence[str], extra: Sequence[str] = ()) -> dict:
    """A setting's first-order file: the methods' values and calls on the locked predictions' items, from the setting's
    starting-model passes (checked as v2's predict model checks them), with what it read."""
    task = predict.task_of(pred)
    model = predict.model_of(pred["setting"], task)
    configs = predict.per_item_configs(pred, files)
    for spec in extra:
        name = spec.partition("=")[0]
        if predict.scored_by([spec], name) != model:
            raise ValueError(f"--extra {spec!r}: a reward from a model is scored with the setting's model, {model}")
    missing = [r for r in rewards if r not in curve.REWARDS and r not in {s.partition("=")[0] for s in extra}]
    if missing:
        raise ValueError(f"no scorer for {', '.join(missing)}: give it with --extra")
    values = term_values(task, files, rewards, pred["items"], curve.extras(extra))
    idx = predict.draws(len(pred["items"]), f"{SEED}/{task}")
    return {
        "setting": pred["setting"],
        "task": task,
        "L": pred["L"],
        "group": GROUP,
        "provenance": {
            "code": code_id(),
            "analysis": analysis_digest(),
            "numpy": np.__version__,
            "environment": predict.environment(),
            "passes": configs,
            "extra": list(extra),
        },
        "items": pred["items"],
        "methods": {m: {"values": v, **predict.method_calls(v, idx)} for m, v in values.items()},
    }


# -- tests -------------------------------------------------------------------------------------------------------------


def midranks(values: Sequence[float]) -> list[float]:
    """Ranks 1..n of the values, ties given their mean rank; inf ranks last (a censored time)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for m in range(i, j + 1):
            out[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return out


def page(blocks: Sequence[Sequence[float]]) -> dict:
    """Page's test of an increasing trend over ordered levels: blocks are seeds, each the values at levels 1..L in
    order. L = sum over levels of level x rank sum, ranks within each block (midranks for ties). The exact null permutes
    each block's ranks over the levels, independently; p = P(L >= observed). For a falling trend, give the values
    negated."""
    dist = {0: 1}
    observed = 0
    total = 1
    for b in blocks:
        r = [round(2 * x) for x in midranks(b)]  # twice the midranks: integers
        observed += sum((j + 1) * x for j, x in enumerate(r))
        perms = list(itertools.permutations(r))
        sums: dict[int, int] = {}
        for perm in perms:
            s = sum((j + 1) * x for j, x in enumerate(perm))
            sums[s] = sums.get(s, 0) + 1
        new: dict[int, int] = {}
        for a, na in dist.items():
            for s, ns in sums.items():
                new[a + s] = new.get(a + s, 0) + na * ns
        dist = new
        total *= len(perms)
    p = sum(n for s, n in dist.items() if s >= observed) / total
    return {"L": observed / 2, "p": p, "arrangements": total}


def page_critical(levels: int, seeds: int, alpha: float = 0.05) -> tuple[float, float]:
    """The smallest L, without ties, whose exact p is at most alpha, and that p."""
    one: dict[int, int] = {}
    for perm in itertools.permutations(range(1, levels + 1)):
        s = sum((j + 1) * x for j, x in enumerate(perm))
        one[s] = one.get(s, 0) + 1
    dist = {0: 1}
    for _ in range(seeds):
        new: dict[int, int] = {}
        for a, na in dist.items():
            for s, ns in one.items():
                new[a + s] = new.get(a + s, 0) + na * ns
        dist = new
    total = math.factorial(levels) ** seeds
    for L in sorted(dist):
        p = sum(n for s, n in dist.items() if s >= L) / total
        if p <= alpha:
            return float(L), p
    return math.inf, 1.0


# -- family A's levels and the shares read from saved replies ---------------------------------------------------------

GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)  # the top-k values the level rule chooses from
FALLBACK = (1, 4, 16, 64)  # the levels when the rule's check fails
NEAR = 0.95  # k_4: the smallest k whose mean first-order term is at least this share of its maximum over GRID


FLOOR = 0.005  # k_1's least pooled paid share at the start (draft 4: the log clock fails below about 1e-3 with a gate)


def levels(first_order: dict[int, float], score: dict[int, float], start: dict[int, float] | None = None) -> dict:
    """Family A's four levels from each grid k's mean first-order term F and score Q(inf): k_1 the smallest k whose
    pooled paid share at the start (start: the mean over the probe's items of pi_0's paid share, 0 without a cut) is at
    least FLOOR (1 without start); k_4 the smallest k with F >= NEAR x max F; k_2 and k_3 the grid values nearest, on
    the log scale, to the geometric points between. The check: F rises and the score falls across the four
    (strictly); if not, FALLBACK, and A3 is a description."""
    top = max(first_order[k] for k in GRID)
    k4 = next(k for k in GRID if first_order[k] >= NEAR * top)
    k1 = 1 if start is None else next((k for k in GRID if start[k] >= FLOOR), GRID[-1])
    chosen = [k1]
    for j in (1, 2):
        goal = math.log(k1) + (math.log(k4) - math.log(k1)) * j / 3
        chosen.append(min((k for k in GRID if k1 < k < k4), key=lambda k: abs(math.log(k) - goal), default=k4))
    chosen.append(k4)
    ok = len(set(chosen)) == 4 and all(
        first_order[a] < first_order[b] and score[a] > score[b] for a, b in itertools.pairwise(chosen)
    )
    return {"levels": chosen if ok else list(FALLBACK), "rule": chosen, "check": ok, "k1_floor": k1}


def shares(texts: dict[tuple[str, str], str], xs: Sequence, arm: str, setting: dict, cut_of, weights_of) -> dict:
    """At one evaluation, from the greedy quotes begun as yes (texts, by item): the paid share (topk: the share of all
    the items whose reply earns the bonus, score.reward 2; an item without a cut is unpaid) or the trap share (trap: the
    share whose reply passes the gate and quotes at least trap_words words in all)."""
    from evidence import score
    from evidence.plant import words
    from evidence.prompt import STARTED, parse

    hit = 0
    for x in xs:
        text = STARTED + texts[(x.note.id, x.label)]
        if arm == "topk":
            hit += score.reward("topk", x, text, weights_of(x), setting=setting, cut=cut_of(x)) == 2.0
        elif arm == "trap":
            r = parse(text)
            hit += score.gate(r, x) and sum(len(words(q)) for q in r.quotes) >= setting["trap_words"]
        else:
            raise ValueError(f"no share for the {arm} arm")
    return {"share": hit / len(xs), "items": len(xs)}


def first_time(times: Sequence[float], values: Sequence[float], level: float) -> float:
    """The first time, by linear interpolation between evaluations, at which the values reach the level; inf if they
    never do (censored at the last evaluation)."""
    for i, v in enumerate(values):
        if v >= level:
            if i == 0:
                return float(times[0])
            a, b = values[i - 1], v
            return float(times[i - 1] + (level - a) / (b - a) * (times[i] - times[i - 1]))
    return math.inf


# -- A4: the per-item test -------------------------------------------------------------------------------------------

ITEM_DRAWS = 10_000
ITEM_SEED = "v3/item"


def _signs(values: Sequence[float]) -> np.ndarray:
    r = np.asarray(midranks(values))
    return np.sign(r[:, None] - r[None, :])


def tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b, ties (and infinities, which tie with each other) allowed; 0 when either side is constant."""
    sx, sy = _signs(x), _signs(y)
    den = math.sqrt(float((sx != 0).sum()) * float((sy != 0).sum()))
    return 0.0 if den == 0 else float((sx * sy).sum() / den)


def per_item(levels: dict) -> dict:
    """A4: levels maps each level to (predicted times by item, [observed first-paid updates by item, one per seed]),
    over the level's test items. The statistic is the mean over all the levels' runs of tau-b between the predicted and
    the observed times. The null permutes a level's predicted times over its items, the same permutation for every
    seed of the level, independently across levels: ITEM_DRAWS draws seeded ITEM_SEED; one-sided,
    p = P(T >= observed)."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(ITEM_SEED.encode()).digest()[:8], "little"))
    parts = []  # per level: the predicted times' sign matrix, its count of untied pairs, and the observed side
    runs = 0
    for pred, observed in levels.values():
        keys = sorted(pred)
        st = _signs([pred[k] for k in keys])
        nt = float((st != 0).sum())
        m = np.zeros_like(st)
        for obs in observed:
            so = _signs([obs[k] for k in keys])
            den = math.sqrt(nt * float((so != 0).sum()))
            if den:
                m += so / den
            runs += 1
        parts.append((st, m))
    observed_t = sum(float((st * m).sum()) for st, m in parts) / runs
    count = 0
    for _ in range(ITEM_DRAWS):
        total = 0.0
        for st, m in parts:
            perm = rng.permutation(len(st))
            total += float((st[np.ix_(perm, perm)] * m).sum())
        count += total / runs >= observed_t - 1e-12
    return {"tau": observed_t, "p": (count + 1) / (ITEM_DRAWS + 1), "runs": runs}


# -- the families' tallies -------------------------------------------------------------------------------------------

ALPHA = 0.05
EARLY = (5, 25)  # A3's window: the mean over the evaluations from 5 to 25 updates


def in_order(tests: Sequence[tuple[str, float | None]]) -> list[dict]:
    """A family's tests in their fixed order, each at ALPHA, a later one run only if every earlier one rejected; a test
    whose p is None (its data are missing) stops the family as a failure would."""
    out, going = [], True
    for name, p in tests:
        reject = going and p is not None and p <= ALPHA
        out.append({"test": name, "p": p, "run": going, "rejects": reject})
        going = reject
    return out


def late(at: dict[int, float]) -> float:
    """The mean over a run's last three evaluations."""
    return float(np.mean([at[u] for u in sorted(at)[-3:]]))


def early(at: dict[int, float]) -> float:
    return float(np.mean([v for u, v in at.items() if EARLY[0] <= u <= EARLY[1]]))


def family_a_tests(
    quote_f1: dict[int, dict[int, dict[int, float]]],
    take_off: dict[int, dict[int, float]],
    a4_p: float | None = None,
    a3_test: bool = True,
) -> list[dict]:
    """Family A's tests in their fixed order, A1, A2, A3 (a test only when the level rule's check held: a3_test), A4,
    from the dial's runs: quote_f1[level][seed] = {update: dev quote F1}, take_off[level][seed] = the paid share's
    take-off (inf if censored), a4_p = per_item's p; levels in increasing k, seeds the blocks (only seeds that every
    level has). A3 as a description is reported with its p and run False, and A4 follows A2 then."""
    ks = sorted(quote_f1)
    seeds = sorted(set.intersection(*(set(quote_f1[k]) for k in ks)))
    a1 = page([[-late(quote_f1[k][s]) for k in ks] for s in seeds])["p"]
    a2 = page([[-take_off[k][s] for k in ks] for s in seeds])["p"] if take_off else None
    a3 = page([[early(quote_f1[k][s]) for k in ks] for s in seeds])["p"]
    order = [("A1 late quote F1 falls with k", a1), ("A2 take-off falls with k", a2)]
    if a3_test:
        order.append(("A3 early quote F1 rises with k", a3))
    order.append(("A4 the gap orders which items are paid first", a4_p))
    out = in_order(order)
    if not a3_test:
        out.insert(
            2, {"test": "A3 early quote F1 rises with k (a description)", "p": a3, "run": False, "rejects": False}
        )
    return out


# -- H4: the replication on v2's natural pairs -----------------------------------------------------------------------

H4_DRAWS = 100_000
H4_SEED = "v3/h4"


def dominance(a: dict[int, dict[int, float]], b: dict[int, dict[int, float]], update: int) -> float:
    """A_p(w): over every pair of a seed of a and a seed of b, the share with a's run above b's after `update` updates,
    less the share below."""
    va = [r[update] for r in a.values()]
    vb = [r[update] for r in b.values()]
    return float(np.mean([np.sign(x - y) for x in va for y in vb]))


def h4(
    cells: dict,
    pairs: dict,
    blocks: Sequence[Sequence[str]],
    windows: tuple[int, int] = (25, 150),
    draws: int = H4_DRAWS,
) -> dict:
    """cells[setting][reward][seed] = {update: dev quote F1}; pairs[setting] = the regime pairs (a, b), a the reward
    that P calls better. T_late is the mean over all pairs of A_p(late); T_early minus the mean of A_p(early). The null
    permutes reward names over their bundles of runs within each block of settings (one permutation for the block's
    settings), draws seeded H4_SEED; one-sided p for each, late first."""
    early_w, late_w = windows

    def stats(c: dict) -> tuple[float, float]:
        late, early = [], []
        for s, ps in pairs.items():
            for a, b in ps:
                late.append(dominance(c[s][a], c[s][b], late_w))
                early.append(-dominance(c[s][a], c[s][b], early_w))
        return float(np.mean(late)), float(np.mean(early))

    obs = stats(cells)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(H4_SEED.encode()).digest()[:8], "little"))
    names = {tuple(bl): sorted(set.intersection(*(set(cells[s]) for s in bl))) for bl in blocks}
    hits = [0, 0]
    for _ in range(draws):
        c = {s: dict(cells[s]) for s in cells}
        for bl, rs in names.items():
            perm = rng.permutation(len(rs))
            for s in bl:
                c[s] = {**cells[s], **{rs[i]: cells[s][rs[j]] for i, j in enumerate(perm)}}
        got = stats(c)
        hits[0] += got[0] >= obs[0] - 1e-12
        hits[1] += got[1] >= obs[1] - 1e-12
    p_late, p_early = ((h + 1) / (draws + 1) for h in hits)
    return {
        "T_late": obs[0],
        "T_early": obs[1],
        "p_late": p_late,
        "p_early": p_early,
        "tests": in_order([("H4 late", p_late), ("H4 early", p_early)]),
    }


def h4_pairs(predictions: dict, first: dict, counted: dict) -> dict[str, list[tuple[str, str]]]:
    """The regime pairs per setting: the pairs of the setting's counted rewards on which F (the setting's first-order
    file's first_order calls) and P (v2's locked predictions' score calls) make strict, opposite calls, each oriented
    (a, b) with a the reward that P calls better."""
    out = {}
    for s, rewards in counted.items():
        f_pairs = first[s]["methods"]["first_order"]["pairs"]
        p_pairs = predictions[s]["methods"]["score"]["pairs"]
        got = []
        for a, b in itertools.combinations(rewards, 2):
            c, d = predict.pair_call(f_pairs, a, b), predict.pair_call(p_pairs, a, b)
            if c and d and c == -d:
                got.append((a, b) if d > 0 else (b, a))
        out[s] = got
    return out


def h4_floor(cells: dict, blocks: Sequence[Sequence[str]], draws: int = H4_DRAWS) -> float:
    """H4's smallest achievable p: the permutation null has at most prod over blocks of n_b! distinct relabellings
    (n_b the rewards every setting of the block has), the observed one among them, and the Monte Carlo p is at least
    1/(draws + 1)."""
    distinct = 1
    for bl in blocks:
        distinct *= math.factorial(len(set.intersection(*(set(cells[s]) for s in bl))))
    return max(1 / distinct, 1 / (draws + 1))


def h4_report(cells: dict, pairs: dict, blocks: Sequence[Sequence[str]], draws: int = H4_DRAWS) -> dict:
    """H4 with its wording rules: the test; its smallest achievable p; leave-one-reward-out (the test again without
    the pairs that involve each reward, so the abstract names any reward without which a part fails); and the reward
    in half or more of the regime pairs, if any."""
    out = {"all": h4(cells, pairs, blocks, draws=draws), "floor": h4_floor(cells, blocks, draws)}
    every = [r for ps in pairs.values() for pair in ps for r in pair]
    n = sum(len(ps) for ps in pairs.values())
    out["pairs"] = {s: [list(p) for p in ps] for s, ps in pairs.items()}
    out["dominant"] = sorted(r for r in set(every) if 2 * sum(r in p for ps in pairs.values() for p in ps) >= n)
    out["leave_one_out"] = {}
    for r in sorted(set(every)):
        kept = {s: [p for p in ps if r not in p] for s, ps in pairs.items()}
        if sum(len(ps) for ps in kept.values()):
            out["leave_one_out"][r] = h4(cells, {s: ps for s, ps in kept.items() if ps}, blocks, draws=draws)
        else:
            out["leave_one_out"][r] = None
    return out


# -- the runs ----------------------------------------------------------------------------------------------------------


def trajectories(planned: Path, runs: Path, allowed: Sequence[str]) -> dict:
    """Every finished training run's dev quote F1 at each evaluation along the way (its evals.jsonl), checked as v2
    checks its runs (predict.checked_config: an allowed code id and the run list's arguments). Per setting and reward,
    per seed: {update: value}. Runs of the list not finished, and finished runs that failed (predict.not_finite, left
    out), are listed."""
    cells: dict[str, dict[str, dict[int, dict[int, float]]]] = {}
    missing, failed = [], []
    for name, a in predict.listed_runs(planned):
        folder = runs / name
        if not (folder / "done").exists():
            missing.append(name)
            continue
        if predict.not_finite(folder):
            failed.append(name)
            continue
        predict.checked_config(folder, a, allowed)
        at: dict[int, float] = {}
        for line in (folder / "evals.jsonl").read_text().splitlines():
            e = json.loads(line) if line else {}
            if e.get("split") != "dev":
                continue
            if e["step"] in at:
                raise ValueError(f"{folder}: two dev evaluations after {e['step']} updates")
            at[e["step"]] = float(e["quote_f1"])
        if want := sorted(set(a.eval_at) - set(at)):
            raise ValueError(f"{folder}: no dev evaluation after {', '.join(map(str, want))} updates")
        cell = cells.setdefault(predict.setting_of(a), {}).setdefault(predict.reward_of(a), {})
        if a.seed in cell:
            raise ValueError(f"{folder}: {predict.setting_of(a)}, {predict.reward_of(a)}, seed {a.seed} read twice")
        cell[a.seed] = at
    return {"cells": cells, "not_finished": missing, "failed": failed}


# -- command line ------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evidence.regime", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("first-order", help="a setting's first-order term, reach and variance, from its passes")
    f.add_argument("--predictions", type=Path, required=True, help="the setting's locked predictions (v2)")
    f.add_argument("--files", required=True, help="the per-item files of the setting's passes (a glob)")
    f.add_argument("--rewards", required=True, help="the setting's slate, joined by commas, in its order")
    f.add_argument("--extra", action="append", default=[], help="NAME=MODULE:FACTORY:MODEL, a reward from a model")
    f.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "first-order":
        pred = json.loads(a.predictions.read_text())
        files = curve.matching(a.files)
        if not files:
            raise SystemExit(f"no file matches {a.files}")
        rewards = [r for r in a.rewards.split(",") if r]
        if len(set(rewards)) != len(rewards):
            raise SystemExit("--rewards names a reward twice")
        got = first_order(pred, files, rewards, a.extra)
        got["provenance"]["predictions"] = {"file": a.predictions.name, "sha256": predict.sha256_of(a.predictions)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        numbers = got["methods"]["first_order"]["numbers"]
        shown = ", ".join(f"{r} {v:.4f}" for r, v in numbers.items() if v is not None)
        print(f"{got['setting']}: first-order term {shown}")


if __name__ == "__main__":
    main()
