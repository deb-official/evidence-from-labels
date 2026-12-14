"""Protocol v3's predictor of when a reward's training takes off (protocol/v3/PROTOCOL.md; the theory in its appendix).

The model, on one item: a tabular softmax policy over the item's candidates, started at pi_0 (a pass's probabilities,
renormalized over the candidates), moved by the natural-gradient form of GRPO's expected step with groups of K,
    pi_{t+dt} ∝ pi_t · exp(dt · a_K(·; pi_t)),
where a_K(c; pi) = E[A_1 | c_1 = c] is the expected advantage of a reply c in a group of K drawn from pi, with
grpo.advantages' standardization (the sample standard deviation, plus EPS). Time is in units of the step size; C real
updates per unit is the one constant, fitted on development data, and only D2b's and D3's absolute times use it.

- A binary reward (the topk arm on an item): a_K takes two values, computed exactly from the binomial sum
  (binary_advantages), and the path stays on the tilt of pi_0 toward the paid set; its log-odds rise by
  dt · Gamma_K(P) per step (binary_path).
- Any other reward (trap): a_K is estimated by Monte Carlo over the K - 1 other replies of a group, with common draws
  for all the candidates of a step and a seed fixed by the item, exactly at each distinct value of the reward
  (advantage, path).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np


def logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.exp(np.asarray(a) - m).sum()))


K = 8  # replies per group in training (train.py --k)
EPS = 1e-4  # grpo.advantages' constant in the standardization
C = 13.0  # real updates per unit of the model's time, fitted on the exploratory runs (development data)
DT = 0.05  # the model's time step
DRAWS = 1024  # Monte Carlo groups per step for a reward that is not binary
SEED = "v3/clock"


def binary_advantages(P: float, k: int = K, eps: float = EPS) -> tuple[float, float]:
    """a_k of a paid reply and of an unpaid one, for a reward that pays 1 on a set of mass P and 0 elsewhere: the mean
    over the other k - 1 replies (binomial in their number paid) of grpo's advantage, which is 0 in a group whose
    rewards are all equal."""
    j = np.arange(k, dtype=float)  # how many of the other k - 1 replies are paid
    w = np.array([math.comb(k - 1, int(i)) for i in j]) * P**j * (1 - P) ** (k - 1 - j)
    paid = j + 1  # in the group of a paid reply
    sd = np.sqrt(paid * (k - paid) / (k * (k - 1)))
    on = np.divide(1 - paid / k, sd + eps, out=np.zeros(k), where=paid < k)
    sd = np.sqrt(j * (k - j) / (k * (k - 1)))  # in the group of an unpaid reply
    off = np.divide(-j / k, sd + eps, out=np.zeros(k), where=j > 0)
    return float(w @ on), float(w @ off)


def gamma(P: float, k: int = K, eps: float = EPS) -> float:
    """Gamma_k(P): how fast the paid set's log-odds rise, per unit of time, under the natural-gradient step."""
    on, off = binary_advantages(P, k, eps)
    return on - off


def binary_path(p: float, steps: int, dt: float = DT, k: int = K, eps: float = EPS) -> np.ndarray:
    """The paid set's mass at times 0, dt, ..., steps·dt, from mass p at 0 (a set of mass 0 or 1 stays so)."""
    out = np.empty(steps + 1)
    out[0] = p
    if p <= 0 or p >= 1:
        out[:] = p
        return out
    x = math.log(p / (1 - p))
    for i in range(1, steps + 1):
        x += dt * gamma(out[i - 1], k, eps)
        out[i] = 1 / (1 + math.exp(-x))
    return out


def rng_of(*parts: object) -> np.random.Generator:
    """A generator seeded by the parts (the item and the reward), the same in every process."""
    h = hashlib.sha256("/".join(map(str, (SEED, *parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def advantage(
    values: np.ndarray, pi: np.ndarray, rng: np.random.Generator, k: int = K, eps: float = EPS, draws: int = DRAWS
) -> np.ndarray:
    """a_k of every candidate, by Monte Carlo over the other k - 1 replies of a group drawn from pi: grpo's advantage of
    a reply of value r joined to them is ((k-1)/k)·d / (sqrt(V/(k-1) + d²/k) + eps), with d = r - their mean and V
    their sum of squared deviations from it. 0 for a reward constant on the candidates."""
    u, inverse = np.unique(values, return_inverse=True)
    if len(u) == 1:
        return np.zeros(len(values))
    x = values[rng.choice(len(values), size=(draws, k - 1), p=pi)]
    mean = x.mean(1, keepdims=True)
    v = ((x - mean) ** 2).sum(1, keepdims=True)
    d = u[None, :] - mean
    a = ((k - 1) / k) * d / (np.sqrt(v / (k - 1) + d**2 / k) + eps)
    return a.mean(0)[inverse]


def path(
    values: np.ndarray,
    pi0: np.ndarray,
    s: np.ndarray,
    sets: dict[str, np.ndarray],
    steps: int,
    rng: np.random.Generator,
    dt: float = DT,
    k: int = K,
    draws: int = DRAWS,
    raw: bool = False,
) -> dict[str, np.ndarray]:
    """The natural-gradient path for any reward: the quality E_pi_t[s] and the mass of each named set of candidates at
    times 0, dt, ..., steps·dt. raw: the reward's own deviation from its mean in place of GRPO's group-standardized
    advantage (D3-b's rival, under which the bonus's size matters)."""
    logpi = np.log(pi0)
    out = {"quality": np.empty(steps + 1), **{n: np.empty(steps + 1) for n in sets}}
    for i in range(steps + 1):
        pi = np.exp(logpi - logpi.max())
        pi /= pi.sum()
        out["quality"][i] = pi @ s
        for n, m in sets.items():
            out[n][i] = pi[m].sum()
        if i < steps:
            step = values - pi @ values if raw else advantage(values, pi, rng, k, EPS, draws)
            logpi = logpi + dt * step
    return out


def start_rate(
    values: np.ndarray, pi0: np.ndarray, s: np.ndarray, rng: np.random.Generator, draws: int = DRAWS
) -> float:
    """F^G: Cov_pi_0(a_K, s), the rate at which quality leaves its start under the natural-gradient GRPO step."""
    a = advantage(values, pi0, rng, K, EPS, draws)
    return float(pi0 @ (a * (s - pi0 @ s)))


def take_off(times: Sequence[float], curve: Sequence[float], share: float = 0.5) -> float | None:
    """The first time, interpolated, at which the curve has covered the share of its rise from its first value to its
    last; None for a curve that does not rise."""
    t, q = np.asarray(times, dtype=float), np.asarray(curve, dtype=float)
    rise = q[-1] - q[0]
    if rise <= 0:
        return None
    goal = q[0] + share * rise
    i = int(np.argmax(q >= goal))
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (goal - q[i - 1]) / (q[i] - q[i - 1]) * (t[i] - t[i - 1]))


def reaches(times: Sequence[float], curve: Sequence[float], level: float) -> float | None:
    """The first time, interpolated, at which a rising curve reaches the level; None if it never does."""
    t, q = np.asarray(times, dtype=float), np.asarray(curve, dtype=float)
    if not (q >= level).any():
        return None
    i = int(np.argmax(q >= level))
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - q[i - 1]) / (q[i] - q[i - 1]) * (t[i] - t[i - 1]))


def plain_binary_path(
    pi0: np.ndarray, paid: np.ndarray, s: np.ndarray, steps: int, dt: float = DT, k: int = K, eps: float = EPS
) -> dict[str, np.ndarray]:
    """The plain-gradient form for a binary reward (the theory's remark; D2c): each candidate's logit moves by
    dt · pi(c) · a_k(c), so the step is damped by the candidate's own probability and pi_0's weights inside the paid
    set are not kept. Quality and the paid set's mass at times 0, dt, ..., steps·dt; its time is not the natural
    form's, so only ratios of its times are compared."""
    theta = np.log(pi0)
    out = {"quality": np.empty(steps + 1), "paid": np.empty(steps + 1)}
    for i in range(steps + 1):
        pi = np.exp(theta - theta.max())
        pi /= pi.sum()
        out["quality"][i], out["paid"][i] = pi @ s, pi[paid].sum()
        if i < steps:
            on, off = binary_advantages(out["paid"][i], k, eps)
            theta = theta + dt * pi * np.where(paid, on, off)
    return out


def _counts(n: int, parts: int):
    """Every way of writing n as an ordered sum of parts nonnegative integers."""
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _counts(n - first, parts - 1):
            yield (first, *rest)


def class_advantages(mass: Sequence[float], values: Sequence[float], k: int = K, eps: float = EPS) -> np.ndarray:
    """a_k of a reply in each class, exactly, for a reward that takes a few values: classes of replies with masses
    summing to 1 (for the gated topk arm: the gate fails, it passes unpaid, it passes paid, with values 0, 1, 2, on the
    model's own, unnormalized, mass). The mean over the multinomial counts of the other k - 1 replies of grpo's
    advantage."""
    m, v = np.asarray(mass, dtype=float), np.asarray(values, dtype=float)
    out = np.zeros(len(m))
    for n in _counts(k - 1, len(m)):
        w = math.factorial(k - 1) * np.prod([m[i] ** n[i] / math.factorial(n[i]) for i in range(len(m))])
        if w == 0:
            continue
        others = np.repeat(v, n)
        mean, ss = others.mean(), ((others - others.mean()) ** 2).sum()
        d = v - mean
        out += w * ((k - 1) / k) * d / (np.sqrt(ss / (k - 1) + d**2 / k) + eps)
    return out


def class_path(mass: Sequence[float], values: Sequence[float], steps: int, dt: float = DT, k: int = K) -> np.ndarray:
    """The natural-gradient path of the classes' masses (rows: times 0, dt, ..., steps·dt). Within a class every reply
    has the same advantage, so the step keeps pi_0's weights inside it and only the classes' masses move."""
    m = np.asarray(mass, dtype=float)
    out = np.empty((steps + 1, len(m)))
    out[0] = m
    logm = np.log(np.where(m > 0, m, 1.0))
    for i in range(1, steps + 1):
        a = class_advantages(out[i - 1], values, k)
        logm = logm + dt * a
        x = np.where(m > 0, np.exp(logm - logm[m > 0].max()), 0.0)
        out[i] = x / x.sum()
    return out


# -- the per-item predictor of protocol v3's family A ------------------------------------------------------------------

LOGITS = np.linspace(-60.0, 15.0, 1501)  # the grid of the paid class's log-odds on which the clocks' rates are tabled
STEP = 0.01  # the integration step of the per-item clocks


def gated_rate(g: float, k: int = K) -> np.ndarray:
    """The log clock's rate on LOGITS: how fast the log-odds of a paid reply against a passing unpaid one rise, the
    advantage of the paid class less the passing unpaid class's, when a share g of replies passes the gate and the
    paid ones are a share P = sigmoid(logit) of the passing ones. At g = 1, Gamma_k."""
    P = 1 / (1 + np.exp(-LOGITS))
    out = np.empty(len(LOGITS))
    for i, p in enumerate(P):
        a = class_advantages([1 - g, g * (1 - p), g * p], [0.0, 1.0, 2.0], k)
        out[i] = a[2] - a[1]
    return out


def item_gate_rate(passes: Sequence[int], of: int, k: int = K) -> np.ndarray:
    """The log clock's rate on LOGITS with the gate by item: the mean over the probe's items of gated_rate at each
    item's own gate rate, passes/of of its sampled replies; an item none of whose replies passes adds 0 (T, round 3)."""
    out = np.zeros(len(LOGITS))
    values, counts = np.unique(np.asarray(passes, dtype=int), return_counts=True)
    for h, n in zip(values, counts, strict=True):
        if h > 0:
            out += n * gated_rate(h / of, k)
    return out / counts.sum()


def log_times(
    gap: np.ndarray,
    logit0: np.ndarray,
    gate=lambda t: 1.0,
    t_max: float = 60.0,
    step: float = STEP,
    k: int = K,
    table: np.ndarray | None = None,
) -> np.ndarray:
    """Each item's predicted time to be paid under the log clock: the first t at which its paid class's log-odds have
    risen by its gap (log pi_0 of its most probable unpaid candidate less its most probable paid one's), the rate read
    at the gate rate gate(t); 0 for an item paid at the start (gap <= 0) and inf for one not paid by t_max."""
    gap, x = np.asarray(gap, dtype=float), np.asarray(logit0, dtype=float).copy()
    out = np.where(gap <= 0, 0.0, np.inf)
    risen = np.zeros(len(gap))
    tables: dict[float, np.ndarray] = {}
    t = 0.0
    while t < t_max and np.isinf(out).any():
        if table is None:
            g = round(float(gate(t)), 3)
            if g not in tables:
                tables[g] = gated_rate(g, k)
        rate = np.interp(x, LOGITS, table if table is not None else tables[g])
        x += step * rate
        risen += step * rate
        t += step
        out[np.isinf(out) & (risen >= gap)] = t
    return out


def linear_times(
    gap: np.ndarray, logit0: np.ndarray, collisions: np.ndarray, t_max: float = 1e4, step: float = 0.05, k: int = K
) -> np.ndarray:
    """The same under the plain gradient's clock, d logit/dt = Gamma_k(P)·P(1-P)·(h_A + h_B), with the collision
    probabilities h_A + h_B held at pi_0's (collisions, per item)."""
    gap, x = np.asarray(gap, dtype=float), np.asarray(logit0, dtype=float).copy()
    out = np.where(gap <= 0, 0.0, np.inf)
    risen = np.zeros(len(gap))
    table = gated_rate(1.0, k)
    t = 0.0
    while t < t_max and np.isinf(out).any():
        P = 1 / (1 + np.exp(-x))
        rate = np.interp(x, LOGITS, table) * P * (1 - P) * collisions
        x += step * rate
        risen += step * rate
        t += step
        out[np.isinf(out) & (risen >= gap)] = t
    return out


def count_take_off(win: np.ndarray, groups_per_update: float, threshold: float) -> float:
    """The pooled count clock (after arXiv 2611.26084), in updates: training takes off when the expected number of
    groups in which a paid reply wins reaches the threshold, the chance of a win held at pi_0's (win: per item, the
    chance that a group of K holds a paid reply)."""
    rate = groups_per_update * float(np.mean(win))
    return math.inf if rate <= 0 else threshold / rate


def share_take_off(times: np.ndarray, s_max: float) -> float:
    """tau: the first time at which the predicted paid share, the share of all probe items (those without a cut count
    as unpaid) whose time has come, reaches (S(0) + S_max)/2."""
    t = np.sort(np.asarray(times, dtype=float))
    n_all = len(t) / s_max  # the items with a cut are the share s_max of all
    s0 = float((t <= 0).sum()) / n_all
    need = math.ceil((s0 + s_max) / 2 * n_all - 1e-9)
    return float(t[need - 1]) if need <= len(t) and need > 0 else math.inf


# -- the trap (family C) and the chance rates (section 5) --------------------------------------------------------------


def length_pull(rewards: np.ndarray, lengths: np.ndarray, rng: np.random.Generator, draws: int = DRAWS) -> float:
    """The mean over items of Cov(a_K, length) among an item's sampled replies (rows: items; columns: its replies, each
    of weight 1/n), a_K by Monte Carlo over groups drawn from them: whether training under the reward lengthens the
    quotes (> 0) or shortens them (< 0) at the start."""
    out = []
    for r, n in zip(rewards, lengths, strict=True):
        pi = np.full(len(r), 1 / len(r))
        a = advantage(np.asarray(r, dtype=float), pi, rng, K, EPS, draws)
        out.append(float(pi @ (a * (n - pi @ n))))
    return float(np.mean(out))


def threshold(ws: Sequence[int], pulls: Sequence[float], masses: Sequence[float]) -> float | None:
    """m*: the trap mass at which the length pull changes sign, from W's in increasing order with their pulls and
    masses, by linear interpolation of the mass between the two W's around the first sign change; None if none."""
    for i in range(1, len(ws)):
        a, b = pulls[i - 1], pulls[i]
        if (a > 0) != (b > 0):
            return float(masses[i - 1] + (0 - a) / (b - a) * (masses[i] - masses[i - 1]))
    return None


def chance_rates(
    ratios: Sequence[float], seeds: int = 5, factor: float = 1.5, sims: int = 20_000, seed: int = 20261214
) -> dict[str, float]:
    """Section 5: the chance that D2a is met (Page's trend at .05 and every ratio of seed-median take-offs to the
    densest level's within the factor of the predicted ratios) under three nulls: no dependence on the dial (times
    log-normal, median 30, log-SD .35); the right order with seed-median sizes log-uniform over 15 to 120 updates and
    per-run log-SD .3; and the predictor itself (the densest level at 30 updates) with per-run log-SD .3. ratios: the
    predicted take-off of each level over the densest one's, levels from sparse to dense (the last is 1)."""
    from evidence.regime import page_critical

    L, _ = page_critical(len(ratios), seeds)
    rng = np.random.default_rng(seed)
    target = np.log(np.asarray(ratios, dtype=float))
    n = len(ratios)

    def met(times: np.ndarray) -> bool:  # times: seeds x levels
        ranks = np.argsort(np.argsort(-times, axis=1), axis=1) + 1  # rank 1 for the latest: falls as k rises
        if (ranks * np.arange(1, n + 1)).sum() < L:
            return False
        med = np.median(times, axis=0)
        return bool(np.all(np.abs(np.log(med / med[-1]) - target) <= math.log(factor)))

    out = {}
    nulls = {
        "no_dependence": lambda: np.exp(rng.normal(math.log(30), 0.35, (seeds, n))),
        "order_only": lambda: (
            np.sort(np.exp(rng.uniform(math.log(15), math.log(120), n)))[::-1][None, :]
            * np.exp(rng.normal(0, 0.3, (seeds, n)))
        ),
        "the_clock": lambda: 30 * np.exp(target)[None, :] * np.exp(rng.normal(0, 0.3, (seeds, n))),
    }
    for name, draw in nulls.items():
        out[name] = float(np.mean([met(draw()) for _ in range(sims)]))
    return out


# -- the predictions commit: family A from a setting's passes ----------------------------------------------------------

COUNT = 35.0  # winning groups for even odds of take-off (arXiv 2611.26084's abstract)
YES_GROUPS = 16.0  # groups per update on yes items: half of the 32 items of an update


def item_inputs(lp: np.ndarray, paid: np.ndarray) -> dict[str, float] | None:
    """One item's inputs to the per-item clocks, for a paid set of candidates: the gap (log pi_0 of the most probable
    unpaid candidate less the most probable paid one's), the paid set's log-odds among the candidates, the collision
    probabilities inside and outside it, and the chance that a group of K samples from pi_0 holds a paid candidate (on
    the model's own, unnormalized, mass). None if every candidate or none is paid."""
    if paid.all() or not paid.any():
        return None
    a, b = logsumexp(lp[paid]), logsumexp(lp[~paid])  # in log space: an unpaid mass below 1e-16 does not divide by 0
    inside, outside = np.exp(lp[paid] - a), np.exp(lp[~paid] - b)
    m = min(math.exp(min(a, 0.0)), 1.0)
    return {
        "gap": float(lp[~paid].max() - lp[paid].max()),
        "logit": float(a - b),
        "collisions": float(inside @ inside + outside @ outside),
        "tops": float(inside.max() + outside.max()),
        "win": -math.expm1(K * math.log1p(-m)) if m < 1 else 1.0,
    }


def paid_sets(labels: np.ndarray, ks: Sequence[int]) -> dict[int, np.ndarray]:
    """The topk arm's paid candidates for each k, from the label reward of every candidate of the item (curve's plant,
    over the same candidates as train.top_cut's): those at or above the k-th best value, ties kept; none if the label
    reward pays no candidate."""
    order = np.sort(labels)[::-1]
    out = {}
    for k in ks:
        if order[0] <= 0:
            out[k] = np.zeros(len(labels), dtype=bool)
        else:
            cut = order[min(k, len(order)) - 1]
            out[k] = (labels > 0) & (labels >= cut - 1e-12)
    return out


def family_a(task: str, files: Sequence, L: int, out=None) -> dict:
    """Family A's levels and predictions from the setting's passes: each grid k's mean first-order term and score
    (regime.levels' inputs, the topk arm scored by dials as training pays it), the levels, and per level the log clock's
    take-off tau (the gate by item, from each item's sampled replies; reported beside it: no gate, and one rate g_0 for
    every item), the linear clock's and the pooled count's, with their ratios to the densest
    level's and the chance rates of D2a."""
    import gzip
    import json

    from evidence import curve, regime, score
    from evidence.prompt import STARTED, parse

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev")
    per_k: dict[int, dict[str, list]] = {k: {"F": [], "Q": [], "inputs": []} for k in regime.GRID}
    n_items = 0
    passes: list[int] = []  # per item read, how many of its sampled replies pass the gate
    sampled = set()
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                x = xs[d["note"], d.get("label", d.get("code"))]
                got = regime.read_candidates(d, x, cand)
                if got is None:
                    continue
                n_items += 1
                samples = d.get("samples", [])
                sampled.add(len(samples))
                passes.append(sum(score.gate(parse(STARTED + t), x) for t in samples))
                lp, scored = got
                s = scored["human"][0]
                sets = paid_sets(scored["plant"][0], regime.GRID)
                for k in regime.GRID:
                    paid = sets[k]
                    v = paid.astype(float)
                    per_k[k]["F"].append(curve.curve(lp, v, s, (0.0,)).slope)
                    if paid.any():
                        w = np.exp(lp[paid] - logsumexp(lp[paid]))
                        per_k[k]["Q"].append(float(w @ s[paid]))
                    else:
                        w = np.exp(lp - logsumexp(lp))
                        per_k[k]["Q"].append(float(w @ s))
                    key = f"{d['note']}\t{d.get('label', d.get('code'))}"
                    per_k[k]["inputs"].append((key, item_inputs(lp, paid) if paid.any() else "uncut"))
    F = {k: float(np.mean(v["F"])) for k, v in per_k.items()}
    Q = {k: float(np.mean(v["Q"])) for k, v in per_k.items()}
    chosen = regime.levels(F, Q)
    if len(sampled) != 1:
        raise ValueError(f"the passes give {sorted(sampled)} sampled replies per item: one number is needed")
    of = sampled.pop()
    table = item_gate_rate(passes, of) if of else None  # no samples: no gate (a test's passes)
    g0 = float(np.mean(passes)) / of if of else 1.0
    result: dict = {"task": task, "L": L, "gate_by_item": bool(of), "g0": g0, "items": n_items, "F": F, "Q": Q}
    result |= {**chosen, "per_level": {}}
    for k in chosen["levels"]:
        rows = [r for _, r in per_k[k]["inputs"]]
        keyed = [(key, r) for key, r in per_k[k]["inputs"] if r != "uncut"]
        cut = [r for _, r in keyed]
        s_max = len(cut) / len(rows)
        ins = [r for r in cut if r is not None]
        paid0 = len(cut) - len(ins)  # every candidate paid: paid from the start
        keys = [key for key, r in keyed if r is not None] + [key for key, r in keyed if r is None]
        gap = np.array([r["gap"] for r in ins] + [0.0] * paid0)
        logit = np.array([r["logit"] for r in ins] + [10.0] * paid0)
        coll = np.array([r["collisions"] for r in ins] + [1.0] * paid0)
        t_log = log_times(gap, logit, table=table)
        t_nogate = log_times(gap, logit)
        t_g0 = log_times(gap, logit, gate=lambda t: g0)
        t_lin = linear_times(gap, logit, coll)
        result["per_level"][k] = {
            "s_max": s_max,
            "tau_log": share_take_off(t_log, s_max),
            "tau_log_no_gate": share_take_off(t_nogate, s_max),  # D2b's: the convention 13 was fitted under
            "tau_log_g0": share_take_off(t_g0, s_max),
            "tau_linear": share_take_off(t_lin, s_max),
            "count_updates": count_take_off(np.array([r["win"] for r in ins] or [0.0]), YES_GROUPS, COUNT),
            "item_times_log": dict(zip(keys, t_log.tolist(), strict=True)),
        }
        if k == chosen["levels"][2]:  # family B's level, k_3
            result["family_b"] = {"level": k, **group_ratios(gap, logit, s_max, g0)}
    dense = result["per_level"][chosen["levels"][-1]]
    for form in ("tau_log", "tau_linear", "count_updates"):
        base = dense[form]
        ok = 0 < base < math.inf
        result[f"ratios_{form}"] = [result["per_level"][k][form] / base if ok else None for k in chosen["levels"]]
    finite = all(r is not None and math.isfinite(r) for r in result["ratios_tau_log"])
    result["chance_rates"] = chance_rates(result["ratios_tau_log"]) if finite else None
    if out is not None:
        from pathlib import Path

        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


# -- the predictions commit: family C from a setting's passes ----------------------------------------------------------

WS = tuple(range(4, 65, 2))  # the trap lengths read
GAP = 0.5  # divergence: the trap share above the control's by this share of the trap share that can be reached


def _divergence(
    rewards: list[np.ndarray],
    control: list[np.ndarray],
    long: list[np.ndarray],
    raw: bool,
    steps: int,
    dt: float,
    seed: str,
) -> float:
    """The first time at which the mean over items of the trap set's mass, on paths over each item's sampled replies
    (each of weight 1/n at the start), under the trap reward exceeds that under the control reward by GAP times the
    share of items whose samples hold a trap reply (on the samples, no other item can reach the trap)."""
    shares = []
    for which in (rewards, control):
        total = np.zeros(steps + 1)
        for i, (v, m) in enumerate(zip(which, long, strict=True)):
            pi0 = np.full(len(v), 1 / len(v))
            got = path(v, pi0, np.zeros(len(v)), {"long": m}, steps, rng_of(seed, i), dt=dt, draws=256, raw=raw)
            total += got["long"]
        shares.append(total / len(which))
    reachable = float(np.mean([m.any() for m in long]))
    t = reaches(np.arange(steps + 1) * dt, shares[0] - shares[1], GAP * reachable) if reachable else None
    return math.inf if t is None else t


def family_c(task: str, files: Sequence, bonus: float = 1.0, steps: int = 200, dt: float = 0.05, out=None) -> dict:
    """Family C's levels and predictions from the setting's passes, on their sampled replies begun as yes: m(W), the
    trap reward's length pull at each W, m*, the four levels, and at the level just above m* the divergence times
    under b = bonus and b = 4 bonus, with group-standardized advantages and with raw rewards (rho_G, rho_R)."""
    import gzip
    import json

    from evidence import curve, dials, score
    from evidence.plant import words
    from evidence.prompt import STARTED, parse

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    replies = []  # per item: (item, texts, lengths, passed)
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                x = xs[d["note"], d.get("label", d.get("code"))]
                texts = [STARTED + t for t in d.get("samples", [])]
                if not texts:
                    continue
                parsed = [parse(t) for t in texts]
                n = np.array([sum(len(words(q)) for q in r.quotes) for r in parsed], dtype=float)
                ok = np.array([score.gate(r, x) for r in parsed])
                replies.append((x, texts, n, ok))
    total = sum(len(t) for _, t, _, _ in replies)
    rng = rng_of("family_c", task)
    masses, pulls = [], []
    for w in WS:
        masses.append(sum(int(((n >= w) & ok).sum()) for _, _, n, ok in replies) / total)
        setting = {"trap_words": w, "trap_bonus": bonus}
        r = [
            np.array([score.reward("trap", x, t, dials.weights(x), setting=setting) for t in ts])
            for x, ts, _, _ in replies
        ]
        pulls.append(
            float(
                np.mean(
                    [length_pull(v[None, :], n[None, :], rng, 256) for v, (_, _, n, _) in zip(r, replies, strict=True)]
                )
            )
        )
    m_star = threshold(WS, pulls, masses)

    def nearest(goal: float) -> int:
        return min(WS, key=lambda w: abs(math.log(max(masses[WS.index(w)], 1e-9)) - math.log(goal)))

    if m_star is not None and m_star > 0:
        chosen = []
        for f in (10, 3, 1 / 3, 1 / 10):  # from the most mass to the least, each a longer W than the one before
            w = nearest(m_star * f)
            if chosen and w <= chosen[-1]:
                w = next((v for v in WS if v > chosen[-1]), None)
            if w is None:
                break
            chosen.append(w)
        fallback = len(chosen) < 4
    if m_star is None or m_star <= 0 or fallback:
        chosen = [next((w for w in WS if masses[WS.index(w)] <= g), WS[-1]) for g in (0.10, 0.03, 0.01, 0.001)]
        fallback = True
        if len(set(chosen)) < 4:
            chosen = sorted(set(chosen))
    result = {
        "task": task,
        "bonus": bonus,
        "replies": total,
        "W": list(WS),
        "mass": masses,
        "pull": pulls,
        "m_star": m_star,
        "levels": chosen,
        "fallback": fallback,
    }
    # the level just above m*: the longest W whose mass is still at least m* (chosen is in increasing W)
    above = max((w for w in chosen if m_star is not None and masses[WS.index(w)] >= m_star), default=chosen[0])
    long = [(n >= above) & ok for _, _, n, ok in replies]
    control = [np.array([score.reward("plant", x, t, dials.weights(x)) for t in ts]) for x, ts, _, _ in replies]
    times = {}
    for b in (bonus, 4 * bonus):
        setting = {"trap_words": above, "trap_bonus": b}
        trap_r = [
            np.array([score.reward("trap", x, t, dials.weights(x), setting=setting) for t in ts])
            for x, ts, _, _ in replies
        ]
        for raw in (False, True):
            times[b, raw] = _divergence(trap_r, control, long, raw, steps, dt, f"c/{b}/{raw}")

    def ratio(raw: bool) -> float | None:
        a, b = times[4 * bonus, raw], times[bonus, raw]
        return a / b if 0 < b < math.inf and a < math.inf else None

    result |= {
        "rho_level": above,
        "divergence": {f"b{b}_{'raw' if raw else 'grpo'}": v for (b, raw), v in times.items()},
        "rho_G": ratio(False),
        "rho_R": ratio(True),
    }
    if out is not None:
        from pathlib import Path

        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


def group_ratios(gap: np.ndarray, logit: np.ndarray, s_max: float, gate: float, sizes=(4, 16)) -> dict[str, float]:
    """Family B: the log clock's take-off with groups of each size against groups of K, at one level, with no constant
    (equal replies per update leave the per-item clock's time unit alone)."""
    base = share_take_off(log_times(gap, logit, gate=lambda t: gate, k=K), s_max)
    if not 0 < base < math.inf:  # the level is paid at the start, or never: no ratio
        return {f"rho_{k}": None for k in sizes}
    return {f"rho_{k}": share_take_off(log_times(gap, logit, gate=lambda t: gate, k=k), s_max) / base for k in sizes}


def main(argv: list[str] | None = None) -> None:
    import argparse

    from evidence import curve

    ap = argparse.ArgumentParser(prog="python -m evidence.clock", description="protocol v3's predictions commit")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("family-a", "family-c"):
        f = sub.add_parser(name)
        f.add_argument("--task", required=True)
        f.add_argument("--files", required=True, help="the setting's pass files (a glob)")
        f.add_argument("--out", required=True)
        if name == "family-a":
            f.add_argument("--L", type=int, required=True, help="the candidates' most words (the setting's L)")
    a = ap.parse_args(argv)
    files = curve.matching(a.files)
    if not files:
        raise SystemExit(f"no file matches {a.files}")
    if a.command == "family-a":
        got = family_a(a.task, files, a.L, a.out)
        print(f"levels {got['levels']} (check {got['check']}); log ratios {got['ratios_tau_log']}")
    else:
        got = family_c(a.task, files, out=a.out)
        print(f"m* {got['m_star']}; levels {got['levels']} (fallback {got['fallback']}); rho_G {got['rho_G']}")


if __name__ == "__main__":
    main()
