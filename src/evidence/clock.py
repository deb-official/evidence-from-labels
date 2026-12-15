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
import itertools
import math
from collections.abc import Callable, Sequence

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


HORIZON = math.inf  # no horizon: only the forms' ratios are compared, so an absolute cut would drop a form for nothing
POINTS = 4097  # Simpson's rule's points per item


def linear_times(
    gap: np.ndarray,
    logit0: np.ndarray,
    collisions: np.ndarray,
    tops: np.ndarray,
    table: np.ndarray | None = None,
    horizon: float = HORIZON,
    k: int = K,
) -> np.ndarray:
    """Each item's predicted time to be paid under the plain gradient's clock (T, round 3, section 3): the paid set's
    log-odds x move at r(x)·P(1-P)·(h_A + h_B) and the gap closes at r(x)·P(1-P)·(w_p + w_u), r the log clock's rate
    (table, the gate by item; Gamma_k without one), h_A + h_B the collision probabilities (collisions) and w_p + w_u
    the top candidates' shares inside and outside the paid set (tops), both held at pi_0's. The gap closes when x has
    risen by gap·collisions/tops, so the time is the integral of dx over that rise of 1/(r·P(1-P)·collisions), here by
    Simpson's rule, with no time step; 0 for an item paid at the start, inf where the rate is 0 or past horizon."""
    gap, x0 = np.asarray(gap, dtype=float), np.asarray(logit0, dtype=float)
    coll, tops = np.asarray(collisions, dtype=float), np.asarray(tops, dtype=float)
    rate = gated_rate(1.0, k) if table is None else table
    out = np.where(gap <= 0, 0.0, np.inf)
    todo = np.flatnonzero(gap > 0)
    if not len(todo):
        return out
    rise = gap[todo] * coll[todo] / tops[todo]
    u = np.linspace(0.0, 1.0, POINTS)
    x = x0[todo, None] + rise[:, None] * u[None, :]
    P = 1 / (1 + np.exp(-x))
    speed = np.interp(x, LOGITS, rate) * P * (1 - P) * coll[todo, None]
    with np.errstate(divide="ignore"):
        f = np.where(speed > 0, 1 / np.where(speed > 0, speed, 1.0), np.inf)
    w = np.ones(POINTS)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    t = rise / (3 * (POINTS - 1)) * (f @ w)
    out[todo] = np.where(t <= horizon, t, np.inf)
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


ONSET_RISE = 0.05  # Lyu et al.'s event (arXiv 2611.29651): the paid share up .05 over the start (tally.onset)


def share_onset(times: np.ndarray, s_max: float, rise: float = ONSET_RISE) -> float:
    """The predicted onset: the first time at which the predicted paid share (as share_take_off's) exceeds its start
    by `rise`. A per-item clock's onset is set by its smallest gaps, so its onset ratios are not its take-off ratios."""
    t = np.sort(np.asarray(times, dtype=float))
    n_all = len(t) / s_max
    s0 = float((t <= 0).sum()) / n_all
    need = math.ceil((s0 + rise) * n_all - 1e-9)
    return float(t[need - 1]) if 0 < need <= len(t) else math.inf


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
    """m*: the trap mass at the last change of the length pull from above 0 to at or below 0 as W grows (W's in
    increasing order with their pulls and masses), by linear interpolation of the mass between the two W's; None if
    there is none. The last, as the pull is near 0 at both ends (a bonus most replies earn is no trap; T, round 3)."""
    for i in range(len(ws) - 1, 0, -1):
        a, b = pulls[i - 1], pulls[i]
        if a > 0 >= b:
            return float(masses[i - 1] + (0 - a) / (b - a) * (masses[i] - masses[i - 1]))
    return None


def trap_rate(
    rewards: Sequence[np.ndarray],
    trap: Sequence[np.ndarray],
    passed: Sequence[np.ndarray],
    seed: str,
    raw: bool,
    draws: int = 4096,
) -> float:
    """D3-b's rate: the trap class's log-odds rate at the start, over the items whose sampled replies hold a trap reply
    and a passing reply that is not one, the mean of the trap replies' mean a_K less the other passing replies'
    (raw: of the rewards themselves). The ratio of divergence times, b = 4 to b = 1, is the inverse ratio of these
    rates at b = 1 and b = 4 while the class is rare (T, round 3, section 5)."""
    out = []
    for i, (v, t, ok) in enumerate(zip(rewards, trap, passed, strict=True)):
        o = ok & ~t
        if t.any() and o.any():
            v = np.asarray(v, dtype=float)
            a = v if raw else advantage(v, np.full(len(v), 1 / len(v)), rng_of(seed, i), K, EPS, draws)
            out.append(float(a[t].mean() - a[o].mean()))
    return float(np.mean(out)) if out else math.nan


D2B_FACTOR = 2.0  # D2b: each level's seed-median take-off within this factor of 13 tau_k (no gate)
UPDATES_PER_UNIT = 13.0  # D2b's constant, fitted on four overtakings of one reward in the exploratory study
HORIZON_UPDATES = 450  # the runs' length: a take-off later than this is censored
ANCHORS = (
    13.0,
    20.0,
)  # updates per unit for the chance rates' clock nulls: D2b's constant, and the one reported beside


CLASSES = {"count": "np", "exposure": "np"}  # D2c's choice: the count and Lyu et al.'s exposure, both on N·p, one row
SUBLINEAR = ("log", "root", "clock")  # the dial's clock class: log, root, or log with AdamW's measured noise factor


def form_class(form: str | None) -> str | None:
    return None if form is None else CLASSES.get(form, form)


def chance_rates(
    taus: Sequence[float],
    forms: dict[str, Sequence[float | None]] | None = None,
    seeds: int = 5,
    factor: float = 1.5,
    sims: int = 20_000,
    seed: int = 20261214,
    horizon: float = HORIZON_UPDATES,
    anchors: Sequence[float] = ANCHORS,
    absolute: Sequence[float] | None = None,
    skip: Sequence[str] = ("log",),
) -> dict[str, dict]:
    """Section 5: under each null, the chance that D2a is met (Page's trend at .05 on the take-offs and every ratio of
    seed-median take-offs to the densest level's within the factor of the log clock's), the share of experiments with a
    censored run, and D2c's chance of choosing each form (forms: each form's predicted ratios, levels from sparse to
    dense, the last 1; a form with a ratio that is not finite is not scored). The nulls: no dependence on the dial
    (times log-normal, median 30, log-SD .35); the right order with seed-median sizes log-uniform over 15 to 120
    updates and per-run log-SD .3; and the predictor itself at anchor·tau_k updates for each anchor, per-run log-SD
    .3, censored at the horizon; and each scored rival form as the truth (form_true: its ratios times the clock's
    densest time at the first anchor, per-run log-SD .3). taus: the log clock's take-off at each level, sparse to dense.
    absolute: D2b's predicted take-offs in updates (13 tau_k, no gate), whose chance of being met (every level's seed
    median within D2B_FACTOR, none censored) is given too. skip: the forms not drawn as a truth, being the clock's own
    (the_clock_at_* draws it): "log" for the plain clock; noise_scale's corrected clock skips "clock" and keeps the
    plain log as a truth (round 6)."""
    from evidence.regime import page_critical

    L, _ = page_critical(len(taus), seeds)
    rng = np.random.default_rng(seed)
    taus = np.asarray(taus, dtype=float)
    target = np.log(taus / taus[-1])
    n = len(taus)
    scored = {}
    for name, pred in (forms or {}).items():
        if pred is not None and all(v is not None and math.isfinite(v) and v > 0 for v in pred):
            scored[name] = np.log(np.asarray(pred, dtype=float))
    nulls = {
        "no_dependence": lambda: np.exp(rng.normal(math.log(30), 0.35, (seeds, n))),
        "order_only": lambda: (
            np.sort(np.exp(rng.uniform(math.log(15), math.log(120), n)))[::-1][None, :]
            * np.exp(rng.normal(0, 0.3, (seeds, n)))
        ),
        **{
            f"the_clock_at_{a:g}": (lambda a=a: a * taus[None, :] * np.exp(rng.normal(0, 0.3, (seeds, n))))
            for a in anchors
        },
        **{
            f"{f}_true": (
                lambda v=v: anchors[0] * taus[-1] * np.exp(v)[None, :] * np.exp(rng.normal(0, 0.3, (seeds, n)))
            )
            for f, v in scored.items()
            if f not in skip
        },
    }
    want = None if absolute is None else np.log(np.asarray(absolute, dtype=float))
    out = {}
    for name, draw in nulls.items():
        met = censored = joint = absolute_met = joint_absolute = sub = sub_absolute = 0
        picks = dict.fromkeys(dict.fromkeys(form_class(f) for f in scored), 0)
        for _ in range(sims):
            t = draw()
            t = np.where(t > horizon, np.inf, t)
            u = -t  # the latest run ranks first: a trend that falls as k rises
            ranks = (u[:, None, :] < u[:, :, None]).sum(2) + ((u[:, None, :] == u[:, :, None]).sum(2) + 1) / 2
            med = np.median(t, axis=0)
            finite = bool(np.isfinite(med).all())
            censored += bool(np.isinf(t).any())
            on_time = False
            if want is not None and finite:
                on_time = bool(np.all(np.abs(np.log(med) - want) <= math.log(D2B_FACTOR)))
                absolute_met += on_time
            obs = np.log(med / med[-1]) if finite else None
            here = False
            if (ranks * np.arange(1, n + 1)).sum() >= L and finite:
                here = bool(np.all(np.abs(obs - target) <= math.log(factor)))
                met += here
            if scored and math.isfinite(med[-1]):  # D2c as tally.nearest scores it: a censored median a lower bound
                lower = ~np.isfinite(med[:-1])
                o = np.log(np.where(lower, horizon, med[:-1]) / med[-1])
                err = {}
                for f, v in scored.items():
                    gap = o - v[:-1]
                    err[f] = float(
                        np.where(lower, np.maximum(gap, 0.0), gap) @ np.where(lower, np.maximum(gap, 0.0), gap)
                    )
                best = min(err.values())
                winners = {form_class(f) for f, e in err.items() if e <= best + 1e-12}
                if len(winners) == 1:
                    (pick,) = winners
                    picks[pick] += 1
                    joint += here and pick == "log"
                    joint_absolute += here and pick == "log" and on_time
                    sub += here and pick in SUBLINEAR
                    sub_absolute += here and pick in SUBLINEAR and on_time
        out[name] = {
            "d2a": met / sims,
            "d2a_and_log": joint / sims,  # family A's half of "supported": D2a met and D2c choosing log
            "d2b": absolute_met / sims if want is not None else None,
            "d2a_log_and_d2b": joint_absolute / sims if want is not None else None,
            "d2a_and_sublinear": sub / sims,  # the claim's dial half: D2a met, D2c choosing log or root
            "d2a_sublinear_and_d2b": sub_absolute / sims if want is not None else None,
            "censored": censored / sims,
            "d2c": {f: c / sims for f, c in picks.items()},  # by class (count and exposure one); the rest: no choice
        }
    return out


def call_chances(rates: dict | None, family_b: dict | None) -> dict | None:
    """The three calls' chances (section 1), each on its own evidence. The dial: under each family A truth
    (chance_rates), D2a met with D2c choosing the clock's class (log, root, or the clock with its noise factor), and
    the same with D2b met. G: under each AdamW truth crossed with each SGD truth, B1 choosing flat (or its noise form,
    once measured) and B1-SGD the clock (the optimizer cancels G). N: under each AdamW truth crossed with each SGD
    truth, BN choosing flat or root and BN-SGD flat (exposure does not set the take-off at a fixed rate). None for a
    call whose tables are missing."""
    fb = family_b or {}
    g5 = (fb.get("chances") or {}).get("table")
    g3 = (fb.get("chances_sgd") or {}).get("table")
    n_a = (fb.get("n_chances") or {}).get("table")
    n_s = (fb.get("n_chances_sgd") or {}).get("table")
    out: dict = {"dial": None, "G": None, "N": None}
    if rates is not None:
        out["dial"] = {
            a: {"supported": r.get("d2a_and_sublinear") or 0.0, "pace": r.get("d2a_sublinear_and_d2b") or 0.0}
            for a, r in rates.items()
        }
    if g5 and g3:
        out["G"] = {  # AdamW: flat, or the noise form (its measured noise across G, noise_scale)
            f"adamw_{x}_sgd_{y}": (g5[x].get("flat", 0.0) + g5[x].get("noise", 0.0)) * g3[y].get("clock", 0.0)
            for x in g5
            for y in g3
        }
    if n_a and n_s:
        out["N"] = {
            f"adamw_{x}_sgd_{y}": (n_a[x].get("flat", 0.0) + n_a[x].get("root", 0.0)) * n_s[y].get("flat", 0.0)
            for x in n_a
            for y in n_s
        }
    return out


# -- the predictions commit: family A from a setting's passes ----------------------------------------------------------

COUNT = 35.0  # winning groups for even odds of take-off (arXiv 2611.26084's abstract; its advantage is not divided)
DIVIDED = 1.5  # its Sec. 4: "a KL penalty or a divided advantage, about one and a half times as many" (ours divides)
YES_GROUPS = 16.0  # groups per update on yes items: half of the 32 items of an update
# Lyu, Zhao, Qin (arXiv 2611.29651): onset of exploitation at log t = 5.64 - 1.03 log x, x the rewarded replies per
# step at the start (their fit, recorded before their held-out runs; residual SD .38; lr 1e-6, 32 x 8 replies)
LYU_LOG_T0, LYU_SLOPE = 5.64, -1.03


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


def cut_of(labels: np.ndarray, k: int) -> float | None:
    """train.top_cut from the label reward of every candidate of the item: the k-th best value, ties kept; None if
    the label reward pays no candidate."""
    order = np.sort(labels)[::-1]
    return None if not len(order) or order[0] <= 0 else float(order[min(k, len(order)) - 1])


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


def quarter_ratio(gap: np.ndarray, times: np.ndarray) -> float | None:
    """A4b's ratio: among the items with a positive gap, ordered by gap, the median time of the second quarter over
    the first quarter's; None with fewer than 8 such items, inf if the second quarter's median is censored."""
    gap, times = np.asarray(gap, dtype=float), np.asarray(times, dtype=float)
    keep = gap > 0
    order = np.argsort(gap[keep], kind="stable")
    t = times[keep][order]
    q = len(t) // 4
    if q < 2:
        return None
    first, second = float(np.median(t[:q])), float(np.median(t[q : 2 * q]))
    if not math.isfinite(first):
        return None
    return math.inf if not math.isfinite(second) else (second / first if first > 0 else None)


ANALYSIS = (
    "clock.py",
    "regime.py",
    "tally.py",
    "dials.py",
    "curve.py",
    "predict.py",
    "__init__.py",
    "velocity.py",
)  # the files that compute the predictions and the tallies (velocity.py: R0, round 8)


def provenance(files: Sequence) -> dict:
    """What a predictions file was computed from: the code id, the SHA-256 of each analysis file (v3's lock names them),
    numpy and the machine, and each pass file's name and SHA-256."""
    from pathlib import Path

    from evidence import code_id, predict

    here = Path(__file__).parent
    return {
        "code": code_id(),
        "analysis": {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ANALYSIS},
        "numpy": np.__version__,
        "environment": predict.environment(),
        "files": [{"name": Path(f).name, "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest()} for f in files],
    }


def check_candidates(d: dict, text: str, L: int, where: object = "") -> None:
    """Draft 4's input check: a pass's quotes for an item are exactly curve.candidates(text, L)'s, every run of 1 to L
    words (so the pass was run at the training's --top-words), each quote at least once."""
    from evidence import curve

    got = {" ".join(text[a:b].split()) for a, b in d["spans"]}
    want = {q for _, _, q in curve.candidates(text, L)}
    if got != want:
        raise ValueError(
            f"{where}: note {d['note']} has {len(got)} distinct quotes, {len(got - want)} of them not a run of 1 to"
            f" {L} words, where curve.candidates gives {len(want)}"
        )


def family_a(task: str, files: Sequence, L: int, out=None) -> dict:
    """Family A's levels and predictions from the setting's passes: each grid k's mean first-order term and score
    (regime.levels' inputs, the topk arm scored by dials as training pays it), the levels, and per level the log clock's
    take-off tau (the gate by item, from each item's sampled replies; reported beside it: no gate, and one rate g_0 for
    every item), the linear clock's and the pooled count's, with their ratios to the densest
    level's and the chance rates of D2a."""
    import gzip
    import json

    from evidence import curve, dials, regime, score
    from evidence.prompt import STARTED, parse

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev")
    replies: list[tuple] = []  # per item read: (item, its sampled replies, its label reward per candidate)
    per_k: dict[int, dict[str, list]] = {k: {"F": [], "Q": [], "inputs": [], "start": []} for k in regime.GRID}
    n_items = 0
    passes: list[int] = []  # per item read, how many of its sampled replies pass the gate
    sampled = set()
    read: set[tuple[str, str]] = set()
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                item = (d["note"], d.get("label", d.get("code")))
                if item not in xs:
                    raise ValueError(f"{f}: an item the probe does not hold")
                if item in read:
                    raise ValueError(f"{f}: an item read twice")
                read.add(item)
                x = xs[item]
                check_candidates(d, x.note.text, L, f)
                got = regime.read_candidates(d, x, cand)
                if got is None:
                    continue
                n_items += 1
                samples = d.get("samples", [])
                sampled.add(len(samples))
                passes.append(sum(score.gate(parse(STARTED + t), x) for t in samples))
                lp, scored = got
                replies.append((x, samples, scored["plant"][0]))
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
                    share = math.exp(logsumexp(lp[paid]) - logsumexp(lp)) if paid.any() else 0.0
                    per_k[k]["start"].append(share)  # pi_0's paid share among the candidates
    if read != set(xs):
        raise ValueError(f"the passes miss {len(set(xs) - read)} of the probe's {len(xs)} items")
    F = {k: float(np.mean(v["F"])) for k, v in per_k.items()}
    Q = {k: float(np.mean(v["Q"])) for k, v in per_k.items()}
    start = {k: float(np.mean(v["start"])) for k, v in per_k.items()}
    chosen = regime.levels(F, Q, start)
    if len(sampled) != 1:
        raise ValueError(f"the passes give {sorted(sampled)} sampled replies per item: one number is needed")
    of = sampled.pop()
    weights = [dials.weights(x) for x, _, _ in replies]

    def paid_counts(k: int) -> list[int]:
        """Per item read, how many of its sampled replies training's topk reward pays (2: gate passed, cut met)."""
        topk = {"top_k": k, "top_words": L}
        return [
            sum(score.reward("topk", x, STARTED + t, w, setting=topk, cut=cut_of(labels, k)) == 2.0 for t in texts)
            for (x, texts, labels), w in zip(replies, weights, strict=True)
        ]

    # what training pays (round 6): the sampled share at every grid level; the exposure rival, its dial ratios and
    # the matched level read it (the protocol's "paid replies per update" is the sampled one), the share among the
    # candidates kept beside it
    counts = {k: paid_counts(k) for k in regime.GRID} if of else {}
    paid_share = {k: float(np.sum(h)) / (len(h) * of) for k, h in counts.items()} if counts else dict(start)
    k_match_candidates = match_level(start, chosen["levels"][2])
    k_match = match_level(paid_share, chosen["levels"][2])
    table = item_gate_rate(passes, of) if of else None  # no samples: no gate (a test's passes)
    g0 = float(np.mean(passes)) / of if of else 1.0
    result: dict = {"task": task, "L": L, "gate_by_item": bool(of), "g0": g0, "items": n_items, "F": F, "Q": Q}
    result["provenance"] = provenance(files)
    result["start_share"] = start
    result["paid_share"] = paid_share  # the sampled share per grid level (the candidates' share if no samples)
    result["k_match_candidates"] = k_match_candidates  # the matched level by the share among the candidates
    result |= {**chosen, "per_level": {}}
    for k in dict.fromkeys([*chosen["levels"], k_match]):  # the dial's levels, and the matched-exposure level
        h = counts[k] if counts else [0] * len(replies)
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
        tops = np.array([r["tops"] for r in ins] + [1.0] * paid0)
        t_log = log_times(gap, logit, table=table)
        t_nogate = log_times(gap, logit)
        t_g0 = log_times(gap, logit, gate=lambda t: g0)
        t_lin = linear_times(gap, logit, coll, tops, table=table)
        result["per_level"][k] = {
            "s_max": s_max,
            "tau_log": share_take_off(t_log, s_max),
            "tau_log_no_gate": share_take_off(t_nogate, s_max),  # D2b's: the convention 13 was fitted under
            "tau_log_g0": share_take_off(t_g0, s_max),
            "tau_linear": share_take_off(t_lin, s_max),
            "onset_log": share_onset(t_log, s_max),  # D2c-onset's per-item forms
            "onset_linear": share_onset(t_lin, s_max),
            # the count over every yes item read (one with no cut never wins), from the sampled replies training
            # pays; beside it, from pi_0's own mass on the paid candidates' strings
            "count_updates": count_take_off(np.array([win_from_samples(h, of)]), YES_GROUPS, COUNT) if of else None,
            "count_updates_divided": (
                count_take_off(np.array([win_from_samples(h, of)]), YES_GROUPS, DIVIDED * COUNT) if of else None
            ),
            "count_updates_own_mass": count_take_off(
                np.array([r["win"] for r in ins] + [0.0] * (len(rows) - len(ins))), YES_GROUPS, COUNT
            ),
            # what training pays, from the sampled replies (round 5): the protocol's p is the share among the
            # candidates, about twice this on development; the scope sentence and Figure 1 read these
            "sampled_share": float(np.sum(h)) / (len(h) * of) if of else None,
            "items_any_paid": float(np.mean(np.array(h) > 0)) if of else None,
            "group_win": win_from_samples(h, of) if of else None,
            "updates_without_paid": (1 - win_from_samples(h, of)) ** YES_GROUPS if of else None,  # N = 256, G = 8
            "updates_without_paid_n64": (1 - win_from_samples(h, of)) ** (YES_GROUPS / 4) if of else None,  # 8 items
            "item_times_log": dict(zip(keys, t_log.tolist(), strict=True)),
            "item_times_linear": dict(zip(keys, t_lin.tolist(), strict=True)),
            "item_gaps": dict(zip(keys, gap.tolist(), strict=True)),
            # A4b's predictions: the median time of the second quarter of the items by gap over the first's, among
            # the items not paid at the start (the runs' test items are read from V's runs; the tally recomputes it on
            # them from these per-item times); the count's is 1
            "a4b": {"log": quarter_ratio(gap, t_log), "linear": quarter_ratio(gap, t_lin), "count": 1.0},
            # the dither test's count-level credited exposure at the protocol's two z, .75 and .875 (round 9)
            "credited_count": {str(z): credited_count(h, of, z) for z in (0.75, 0.875)} if of else None,
            # the ReDit contrast's credited forms and the code's skip rule, read before the runs (round 10)
            "credited_noise": noise_credited(h, of) if of else None,
            "equal_groups": equal_groups(passes, h, of) if of else None,
        }
        if k == chosen["levels"][2]:  # family B's level, k_3
            forms = {
                "clock": group_ratios(gap, logit, s_max, passes, of),
                "count": count_ratios(h, of) if of else None,
                "flat": {f"G{g}": 1.0 for g in SIZES},
            }
            listed = {n: [f[f"G{g}"] for g in SIZES] for n, f in forms.items() if f is not None}
            ok = len(listed) == len(forms) and all(v is not None for r in listed.values() for v in r)
            result["family_b"] = {
                "level": k,
                "G": [K, *SIZES],
                **forms,
                "chances": {"seeds": 5, "sd": B_SD, "table": b_chances(listed) if ok else None},
                "chances_sgd": {"seeds": 3, "sd": B_SD, "table": b_chances(listed, seeds=3) if ok else None},
                "N": [N_BASE, *N_SIZES],
                "n_forms": n_forms(),
                "n_chances": {
                    "seeds": 3,
                    "sd": B_SD,
                    "table": b_chances({f: [v[f"N{n}"] for n in N_SIZES] for f, v in n_forms().items()}, seeds=3),
                },
                "n_chances_sgd": {  # BN-SGD, at N = 64 and 1024 (round 5: the bigger batch under SGD), 3 seeds
                    "seeds": 3,
                    "sd": B_SD,
                    "table": b_chances({f: [v[f"N{n}"] for n in N_SIZES] for f, v in n_forms().items()}, seeds=3),
                },
                "n_chances_sgd_wide": {  # the same at a per-run log-SD of .45 (unclipped SGD at N = 64 the noisiest)
                    "seeds": 3,
                    "sd": WIDE_SD,
                    "table": b_chances(
                        {f: [v[f"N{n}"] for n in N_SIZES] for f, v in n_forms().items()}, seeds=3, sd=WIDE_SD
                    ),
                },
                "k_forms": k_forms(),
            }
    for k in chosen["levels"]:  # A4b's chance table per level: its scored forms (finite, positive ratios), 5 seeds
        a = result["per_level"][k]["a4b"]
        forms_k = {n: [v] for n, v in a.items() if v is not None and 0 < v < math.inf}
        a["chances"] = b_chances(forms_k) if len(forms_k) > 1 else None
    dense = result["per_level"][chosen["levels"][-1]]
    for form in ("tau_log", "tau_linear", "count_updates", "count_updates_own_mass"):
        base = dense[form]
        ok = base is not None and 0 < base < math.inf
        result[f"ratios_{form}"] = [result["per_level"][k][form] / base if ok else None for k in chosen["levels"]]
    for k in chosen["levels"]:  # Lyu et al.'s law, with their constants, at the expected paid replies per update
        x = YES_GROUPS * K * paid_share[k]  # sampled (round 6); the candidates' share beside it
        result["per_level"][k]["exposure"] = x
        result["per_level"][k]["exposure_updates"] = math.exp(LYU_LOG_T0) * x**LYU_SLOPE if x > 0 else None
        result["per_level"][k]["exposure_candidates"] = YES_GROUPS * K * start[k]
    densest = paid_share[chosen["levels"][-1]]
    result["ratios_exposure"] = [
        (paid_share[k] / densest) ** LYU_SLOPE if paid_share[k] > 0 and densest > 0 else None for k in chosen["levels"]
    ]
    dense_c = start[chosen["levels"][-1]]
    result["ratios_exposure_candidates"] = [
        (start[k] / dense_c) ** LYU_SLOPE if start[k] > 0 else None for k in chosen["levels"]
    ]
    result["ratios_root"] = [  # on the sampled share, as the exposure law (round 7)
        (paid_share[k] / densest) ** -0.5 if paid_share[k] > 0 and densest > 0 else None for k in chosen["levels"]
    ]
    taus = [result["per_level"][k]["tau_log"] for k in chosen["levels"]]
    finite = all(0 < t < math.inf for t in taus)
    forms = {
        "log": result["ratios_tau_log"],
        "linear": result["ratios_tau_linear"],
        "count": result["ratios_count_updates"],
        "exposure": result["ratios_exposure"],
        "root": result["ratios_root"],
        "flat": [1.0] * len(taus),
    }
    result["d2c_forms"] = forms
    result["published_rarity"] = published_rarity(  # round 11: beside D2c's forms, never scored
        [list(result["per_level"][k]["item_gaps"].values()) for k in chosen["levels"]],
        [paid_share[k] for k in chosen["levels"]],
    )
    if "family_b" in result and k_match is not None:  # the matched-exposure pair and the rate cross (family B)
        k3 = chosen["levels"][2]
        t_m, t_3 = result["per_level"][k_match]["tau_log"], result["per_level"][k3]["tau_log"]
        matched = {
            # the cell at k_m with N = 256 over the cell at k_3 with N = 64: their expected paid replies per update
            "exposure": ((N_BASE * paid_share[k_match]) / (64 * paid_share[k3])) ** LYU_SLOPE
            if paid_share[k3] > 0 and paid_share[k_match] > 0
            else None,
            "clock": t_m / t_3 if 0 < t_3 < math.inf and 0 < t_m < math.inf else None,  # SGD: N does not enter
        }
        listed = {f: [v] for f, v in matched.items() if v is not None}
        result["k_match"] = k_match
        result["family_b"]["matched"] = matched
        result["family_b"]["matched_chances"] = {
            "seeds": 3,
            "sd": B_SD,
            "table": b_chances(listed, seeds=3) if len(listed) > 1 else None,
        }
        result["family_b"]["matched_chances_wide"] = {
            "seeds": 3,
            "sd": WIDE_SD,
            "table": b_chances(listed, seeds=3, sd=WIDE_SD) if len(listed) > 1 else None,
        }
        result["family_b"]["lr_forms"] = LR_FORMS
        result["family_b"]["lr_chances"] = {
            "seeds": 3,
            "sd": B_SD,
            "table": b_chances({f: [v["half"]] for f, v in LR_FORMS.items()}, seeds=3),  # twice cut (round 5)
        }
    # D2c-onset's forms: the per-item clocks' own onset ratios; the pooled forms' are their take-off ratios
    onset_forms = dict(forms)
    for form in ("log", "linear"):
        on = [result["per_level"][k][f"onset_{form}"] for k in chosen["levels"]]
        good = 0 < on[-1] < math.inf
        onset_forms[form] = [v / on[-1] if good and v is not None else None for v in on]
    result["d2c_onset_forms"] = onset_forms
    for k in chosen["levels"]:  # the clock's onset in updates beside Lyu et al.'s (a description; 13 per unit)
        result["per_level"][k]["onset_log_updates"] = UPDATES_PER_UNIT * result["per_level"][k]["onset_log"]
    absolute = [UPDATES_PER_UNIT * result["per_level"][k]["tau_log_no_gate"] for k in chosen["levels"]]
    result["d2b_predicted"] = absolute
    ok = finite and all(0 < t < math.inf for t in absolute)
    result["chance_rates"] = chance_rates(taus, forms, absolute=absolute if ok else None) if finite else None
    result["calls"] = call_chances(result["chance_rates"], result.get("family_b"))
    if out is not None:
        from pathlib import Path

        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


# -- the predictions commit: family D's mixture weight from a setting's passes -----------------------------------------

MIX_SHARES = tuple(round(0.05 * i, 2) for i in range(1, 20))  # the brevity weights read
MATCH = 0.9  # the least share of items whose preferred set is the label reward's


def mixture(plant: np.ndarray, brevity: np.ndarray, share: float) -> np.ndarray:
    """The mixw arm's dial on the candidates, as score.dial computes it: the label reward and brevity mixed."""
    return (1 - share) * plant + share * brevity


def preferred(values: np.ndarray) -> frozenset:
    """A reward's preferred set on an item's candidates: those at its largest value (ties kept)."""
    return frozenset(np.flatnonzero(values >= values.max() - 1e-12).tolist())


def family_d(task: str, files: Sequence, L: int, out=None) -> dict:
    """Family D's mixture weight from the setting's passes: for each brevity weight, the mixture's mean first-order term
    F and the share of the probe's items whose preferred set is the label reward's; F of the verdict-only reward
    (which pays every candidate alike); and the weight chosen, the smallest whose F is below verdict-only's while the
    share is at least MATCH (None if there is none)."""
    import gzip
    import json

    from evidence import curve, regime

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev")
    f = {w: [] for w in MIX_SHARES}
    same = {w: [] for w in MIX_SHARES}
    f_codes = []
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                x = xs[d["note"], d.get("label", d.get("code"))]
                check_candidates(d, x.note.text, L, path)
                got = regime.read_candidates(d, x, cand)
                if got is None:
                    continue
                lp, scored = got
                hum, plant, brev = scored["human"][0], scored["plant"][0], scored["brevity"][0]
                f_codes.append(curve.curve(lp, np.ones(len(lp)), hum, (0.0,)).slope)
                best = preferred(plant)
                for w in MIX_SHARES:
                    v = mixture(plant, brev, w)
                    f[w].append(curve.curve(lp, v, hum, (0.0,)).slope)
                    same[w].append(preferred(v) == best)
    F = {w: float(np.mean(v)) for w, v in f.items()}
    match = {w: float(np.mean(v)) for w, v in same.items()}
    fc = float(np.mean(f_codes))
    chosen = next((w for w in MIX_SHARES if F[w] < fc and match[w] >= MATCH), None)
    result = {
        "task": task,
        "L": L,
        "provenance": provenance(files),
        "F": F,
        "match": match,
        "F_codes": fc,
        "share": chosen,
    }
    if out is not None:
        from pathlib import Path

        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


# -- the predictions commit: family C from a setting's passes ----------------------------------------------------------

WS = tuple(range(4, 65, 2))  # the trap lengths read
PULL_DRAWS, PULL_BOOTS = 4096, 2000  # a_K's groups per item; the item resamples of the pull's interval
SUPPRESSED_MASS = 0.002  # a level is predicted suppressed only above this mass (the count's 35 wins within 140 updates)
TRAP_REPLIES = 8  # S2's fewest trap replies


def family_c(task: str, files: Sequence, bonus: float = 1.0, draws: int = PULL_DRAWS, out=None) -> dict:
    """Family C from the setting's passes, on their sampled replies begun as yes (draft 4: descriptive). For the label
    reward alone and for the trap reward at each W: the length pull, the mean over items of Cov(a_K, words quoted), a_K
    with the same draws for every W (the generator seeded by the item), with its 95% percentile interval over item
    resamples (seed "v3/pull"); the trap mass m(W), the share of replies that pass the gate with at least W words
    quoted; m*; the levels R1 (the largest pull), R2 (the largest W predicted to run away: its interval above 0), S1
    (the smallest W predicted suppressed: its interval below 0, at mass >= SUPPRESSED_MASS) and S2 (a W predicted
    suppressed at the mass nearest, on the log scale, a third of S1's, with at least TRAP_REPLIES trap replies);
    whether C1 is a test (S1 and S2 exist); at R2, D3-b's start-rate ratios rho_G and rho_R, b to 4b; and each level's
    F^G beside the label reward's."""
    import gzip
    import json

    from evidence import curve, dials, score
    from evidence.plant import words
    from evidence.prompt import STARTED, parse

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    replies = []  # per item: (item, texts, lengths, passed, human score)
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
                s = np.array([score.char_f1(r.quotes, x) for r in parsed])
                replies.append((x, texts, n, ok, s))
    if not replies:
        raise ValueError("no sampled replies in the passes")
    total = sum(len(t) for _, t, _, _, _ in replies)
    weights = [dials.weights(x) for x, *_ in replies]

    def rewards_of(arm: str, setting: dict | None = None) -> list[np.ndarray]:
        return [
            np.array([score.reward(arm, x, t, w, setting=setting) for t in ts])
            for (x, ts, *_), w in zip(replies, weights, strict=True)
        ]

    def per_item_pull(rewards: list[np.ndarray]) -> np.ndarray:
        out = np.empty(len(replies))
        for i, (v, (x, _, n, _, _)) in enumerate(zip(rewards, replies, strict=True)):
            out[i] = length_pull(v[None, :], n[None, :], rng_of("v3/pull", x.note.id, x.label), draws)
        return out

    label = rewards_of("plant")
    cols = {"label": per_item_pull(label)}
    masses, trap_counts = [], []
    for w in WS:
        trap_counts.append(sum(int(((n >= w) & ok).sum()) for _, _, n, ok, _ in replies))
        masses.append(trap_counts[-1] / total)
        cols[w] = per_item_pull(rewards_of("trap", {"trap_words": w, "trap_bonus": bonus}))
    names = list(cols)
    M = np.stack([cols[c] for c in names], axis=1)  # items x (label, W...)
    boot = rng_of("v3/pull", "items").integers(0, len(replies), size=(PULL_BOOTS, len(replies)))
    means = M[boot].mean(1)  # resamples x columns
    lo, hi = np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)
    diff = means[:, 1:] - means[:, :1]
    pull = {
        str(c): {"pull": float(M[:, j].mean()), "lo": float(lo[j]), "hi": float(hi[j])} for j, c in enumerate(names)
    }
    for j, c in enumerate(names[1:]):
        pull[str(c)]["minus_label"] = [float(np.percentile(diff[:, j], q)) for q in (2.5, 97.5)]
    pulls = [pull[str(w)]["pull"] for w in WS]
    m_star = threshold(WS, pulls, masses)
    runs_away = [w for w in WS if pull[str(w)]["lo"] > 0]
    suppressed = [w for w, m in zip(WS, masses, strict=True) if pull[str(w)]["hi"] < 0 and m >= SUPPRESSED_MASS]
    r1 = max(WS, key=lambda w: pull[str(w)]["pull"])
    r2 = max(runs_away, default=None)
    s1 = min(suppressed, default=None)
    s2 = None
    if s1 is not None:
        goal = masses[WS.index(s1)] / 3
        ok2 = [w for w in suppressed if w != s1 and trap_counts[WS.index(w)] >= TRAP_REPLIES]
        s2 = min(ok2, key=lambda w: abs(math.log(masses[WS.index(w)]) - math.log(goal)), default=None)
    test = s1 is not None and s2 is not None
    levels = {"R1": r1, "R2": r2, **({"S1": s1, "S2": s2} if test else {})}
    result: dict = {
        "task": task,
        "bonus": bonus,
        "provenance": provenance(files),
        "items": len(replies),
        "replies": total,
        "W": list(WS),
        "mass": masses,
        "trap_replies": trap_counts,
        "pull": pull,
        "m_star": m_star,
        "runs_away": runs_away,
        "suppressed": suppressed,
        "c1_is_a_test": test,
        "levels": levels,
        "b4_level": r2,
    }
    rng = rng_of("v3/start", task)
    f_label = [start_rate(v, np.full(len(v), 1 / len(v)), s, rng) for v, (*_, s) in zip(label, replies, strict=True)]
    result["F_label"] = float(np.mean(f_label))
    result["F"] = {}
    for name, w in levels.items():
        if w is None:
            continue
        r = rewards_of("trap", {"trap_words": w, "trap_bonus": bonus})
        fs = [start_rate(v, np.full(len(v), 1 / len(v)), s, rng) for v, (*_, s) in zip(r, replies, strict=True)]
        result["F"][name] = float(np.mean(fs))
    if r2 is not None:
        trap = [(n >= r2) & ok for _, _, n, ok, _ in replies]
        passed = [ok for _, _, _, ok, _ in replies]
        rates = {}
        for b in (bonus, 4 * bonus):
            r = rewards_of("trap", {"trap_words": r2, "trap_bonus": b})
            for raw in (False, True):
                rates[b, raw] = trap_rate(r, trap, passed, "v3/trap", raw)
        result["trap_rates"] = {f"b{b}_{'raw' if raw else 'grpo'}": v for (b, raw), v in rates.items()}
        for raw, key in ((False, "rho_G"), (True, "rho_R")):
            small, large = rates[bonus, raw], rates[4 * bonus, raw]
            result[key] = small / large if large and math.isfinite(small) and math.isfinite(large) else None
        two = {k: [result[k]] for k in ("rho_G", "rho_R")}
        ok = all(v[0] is not None and v[0] > 0 for v in two.values())
        result["d3b_chances"] = {"seeds": 3, "sd": B_SD, "table": b_chances(two, seeds=3) if ok else None}
    else:
        result |= {"trap_rates": None, "rho_G": None, "rho_R": None, "d3b_chances": None}
    if out is not None:
        from pathlib import Path

        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


SIZES = (2, 16)  # family B's group sizes G at equal replies per update, against groups of K (4 cut, round 4)
LR_FORMS = {  # the rate cross at k_3, N = 256 under AdamW: T(rate)/T(5e-5) at half and twice the rate. An exposure
    # law in which each rewarded reply pushes by the rate (T ~ 1/(rate·N·p)) gives the clock's numbers here: B-lr reads
    # "the published laws carry no rate", never "exposure refuted"; that law parts from the clock on N and on the
    # retuned arm (noise_scale's retuned_n64: 8)
    "clock": {"half": 2.0, "twice": 0.5},  # the clock's time is in units of 1/rate
    "flat": {"half": 1.0, "twice": 1.0},  # the count and the exposure law carry no rate
}
MATCH_FRACTION = 0.25  # the matched-exposure level's pooled paid share, as a share of k_3's (N = 64 against 256)


def match_level(start: dict, k3: int, grid=None) -> int | None:
    """The matched-exposure level: the grid k, other than k_3, whose pooled paid share at the start is nearest on the
    log scale to MATCH_FRACTION of k_3's, so that 256 replies per update at it see about as many paid replies as 64 at
    k_3. None if k_3's share is 0."""
    if not start.get(k3):
        return None
    want = math.log(MATCH_FRACTION * start[k3])
    ks = [k for k in (grid or sorted(start)) if k != k3 and start.get(k, 0) > 0]
    return min(ks, key=lambda k: (abs(math.log(start[k]) - want), k)) if ks else None


N_BASE, N_SIZES = 256, (64, 1024)  # family B's replies per update at G = K (8, 32, 128 items), against N_BASE


def n_forms() -> dict[str, dict[str, float]]:
    """Family B's replies-per-update dial, three forms of T(N)/T(N_BASE) at G = K. flat: the clock under SGD at any
    noise (the loss is a mean over the batch, so N sets only the noise), and under AdamW when the signal dominates;
    root: the clock under AdamW when the noise dominates (its step divides by an RMS that falls as 1/sqrt(N); between
    the two, noise_curve); count: the count, or Lyu et al.'s exposure (arXiv 2611.29651), both standing on the paid
    replies per update N·p: 1/N."""
    return {
        "flat": {f"N{n}": 1.0 for n in N_SIZES},
        "root": {f"N{n}": math.sqrt(N_BASE / n) for n in N_SIZES},
        "count": {f"N{n}": N_BASE / n for n in N_SIZES},
    }


B_SD, B_SIMS = 0.3, 200_000  # the chance table's per-run log-SD and draws
WIDE_SD = 0.45  # the SGD tables' second log-SD (round 5)


def k_forms() -> dict[str, dict[str, float]]:
    """K, the rewarded replies seen before take-off, as a ratio to the base's, under each N form: K is about N times
    the take-off, so K(N)/K(N_BASE) = (N/N_BASE)·T(N)/T(N_BASE). The exposure laws make K a recipe's constant (the
    count's form gives 1); the clock under SGD makes it grow as N."""
    return {f: {k: (int(k[1:]) / N_BASE) * v for k, v in form.items()} for f, form in n_forms().items()}


def group_ratios(
    gap: np.ndarray, logit: np.ndarray, s_max: float, passes: Sequence[int] = (), of: int = 0, sizes=SIZES
) -> dict[str, float | None]:
    """Family B's clock form: the log clock's take-off with groups of G against groups of K, at one level, the gate by
    item (passes of `of` sampled replies; none: no gate), with no constant. It is Prop. B under a plain gradient step:
    the loss is a mean over the batch's reply tokens, so the time unit does not depend on the items per update (T,
    round 3, section 4). None when the level is paid at the start or never."""

    def tau(g: int) -> float:
        table = item_gate_rate(passes, of, g) if of else gated_rate(1.0, g)
        return share_take_off(log_times(gap, logit, table=table), s_max)

    base = tau(K)
    if not 0 < base < math.inf:
        return {f"G{g}": None for g in sizes}
    return {f"G{g}": tau(g) / base for g in sizes}


def credited_count(paid: Sequence[int], of: int, z: float, g: int = K) -> float | None:
    """The count's credited forecast for the dither test (round 9): a group of g wins if it holds a paid reply; with
    each advantage zeroed with chance z, a winning group with m paid replies stays credited with chance 1 − z^m. So
    T(dithered)/T(plain) = P(win)/P(win and credited), over each item's groups drawn without replacement from its `of`
    sampled replies (h paid). Near 1/(1 − z) when winning groups hold one paid reply, near 1 when they hold many. None
    if no group can win."""
    win = credited = 0.0
    for h in paid:
        for m in range(1, min(int(h), g) + 1):
            p = math.comb(int(h), m) * math.comb(of - int(h), g - m) / math.comb(of, g)
            win += p
            credited += p * (1 - z**m)
    return win / credited if credited > 0 else None


def noise_credited(paid: Sequence[int], of: int, g: int = K) -> dict[str, float | None]:
    """The credited forecasts for the ReDit contrast (round 10): with reward noise before standardizing, a group whose
    g replies are all paid gets advantages (from the noise) and its paid replies are credited, where plain GRPO gives
    it none. Over each item's groups drawn without replacement from its `of` sampled replies (h paid), m paid in a
    group: reply-level, T(noise)/T(plain) = E[m·1{m < g}]/E[m]; the count's, P(1 <= m <= g − 1)/P(m >= 1). Below 1
    (a speed-up) when all-paid groups are common; None if no group can win."""
    mean_m = credited_m = win = mixed = 0.0
    for h in paid:
        for m in range(1, min(int(h), g) + 1):
            p = math.comb(int(h), m) * math.comb(of - int(h), g - m) / math.comb(of, g)
            mean_m += p * m
            win += p
            if m < g:
                credited_m += p * m
                mixed += p
    if win == 0:
        return {"credited_reply": None, "credited_count": None}
    return {"credited_reply": credited_m / mean_m, "credited_count": mixed / win}


def group_weight(p: float, g: int | None = K) -> float:
    """The rate at which GRPO's expected standardized step raises a prompt's log-odds at success rate p, in units of
    its step constant: E[√(m(g − m))]/(g·p(1 − p)), m ~ Bin(g, p) (Okonkwo et al., arXiv 2609.38018, Prop. 1, on the
    log-odds); g None: the limit of many replies, 1/√(p(1 − p)), Heckel et al.'s GRPO weight (arXiv 2602.11128, Prop.
    3). Rare prompts: √(g − 1), a constant, at a finite group; 1/√p, growing, in the limit."""
    if g is None:
        return 1 / math.sqrt(p * (1 - p))
    e = sum(math.comb(g, m) * p**m * (1 - p) ** (g - m) * math.sqrt(m * (g - m)) for m in range(1, g))
    return e / (g * p * (1 - p))


def published_rarity(gaps: Sequence[Sequence[float]], paid: Sequence[float], g: int = K) -> dict[str, list | None]:
    """Round 11: what published accounts forecast for the dial's ratios to the densest level, printed beside D2c's
    forms and never scored. gaps: each level's item gaps, a prompt's start being log-odds −gap; paid: its sampled paid
    share. Heckel et al.'s time to .5 under their GRPO weight (an arcsine), run per prompt (the median over the
    prompts not yet there) and pooled (the level's paid share as one prompt), the latter also with RLOO's weight (the
    log-odds, as Mroueh, arXiv 2503.06639) and with the weight of a group of g; and the exponent that Razin et al.'s
    lower bound allows (arXiv 2503.15477, Thm. 1), (p(1 − p))^(−1/3)."""

    def arcsine(p: float) -> float:
        return 2 * (math.asin(math.sqrt(0.5)) - math.asin(math.sqrt(p)))

    def finite(p: float) -> float:
        x = np.linspace(math.log(p / (1 - p)), 0.0, 801)
        y = [1 / group_weight(1 / (1 + math.exp(-v)), g) for v in x]
        return float(sum((a + b) / 2 * (x[1] - x[0]) for a, b in itertools.pairwise(y)))

    def ratios(times: list) -> list | None:
        return [t / times[-1] for t in times] if all(t is not None and 0 < t < math.inf for t in times) else None

    def pooled(f: Callable[[float], float]) -> list | None:
        return ratios([f(p) for p in paid]) if all(0 < p < 0.5 for p in paid) else None

    each = [[arcsine(1 / (1 + math.exp(min(v, 700.0)))) for v in level if v > 0] for level in gaps]
    return {
        "heckel_grpo_per_prompt": ratios([float(np.median(v)) if v else None for v in each]),
        "heckel_grpo_pooled": pooled(arcsine),
        "log_odds_pooled": pooled(lambda p: -math.log(p / (1 - p))),
        "finite_group_pooled": pooled(finite),
        "razin_bound_exponent": pooled(lambda p: (p * (1 - p)) ** (-1 / 3)),
    }


def equal_groups(passes: Sequence[int], paid: Sequence[int], of: int, g: int = K) -> dict[str, float] | None:
    """The code's skip rule read before the runs (round 10): a group is equal when its g replies all fail the gate,
    all pass it unpaid, or are all paid (rewards 0, 1, 2; grpo.update skips an update with no group whose rewards
    differ). Per yes item from its sampled replies (passes passing the gate, paid of them paid), the chance that a
    group drawn without replacement is equal, averaged over the items; q0 at N = 64 and 256 as that chance to the
    power of the update's yes groups, and the skip factor √((1 − q0(256))/(1 − q0(64))). An estimate of the code's
    q0, not a bound: the no items' groups must be equal too and the passes do not hold them, which puts it too high, yet
    the development runs skipped more updates than it says."""
    if not passes or g > of:
        return None
    e = float(
        np.mean(
            [
                (math.comb(of - int(n), g) + math.comb(int(n) - int(h), g) + math.comb(int(h), g)) / math.comb(of, g)
                for n, h in zip(passes, paid, strict=True)
            ]
        )
    )
    q64, q256 = e ** (YES_GROUPS / 4), e**YES_GROUPS
    return {
        "equal_group": e,
        "q0_N64": q64,
        "q0_N256": q256,
        "skip": math.sqrt((1 - q256) / (1 - q64)) if q64 < 1 else None,
    }


def win_from_samples(paid: Sequence[int], of: int, g: int = K) -> float:
    """The chance that a group of g holds a paid reply, from each item's count of paid replies among its `of` sampled
    ones: the share of the g-subsets of the samples that hold one (unbiased for 1 - (1 - q)^g), over the items."""
    if g > of:
        raise ValueError(f"groups of {g} from {of} sampled replies")
    return float(np.mean([1 - math.comb(of - int(h), g) / math.comb(of, g) for h in paid]))


def count_ratios(paid: Sequence[int], of: int, sizes=SIZES) -> dict[str, float | None]:
    """Family B's count form (arXiv 2611.26084's count made into a time): with K·YES_GROUPS replies per update on yes
    items, groups of G give K·YES_GROUPS/G yes groups an update, each holding a paid reply with chance w_G, so
    T(G)/T(K) = G·w_K/(K·w_G). None when no group can win."""
    w = {g: win_from_samples(paid, of, g) for g in (K, *sizes)}
    return {f"G{g}": g * w[K] / (K * w[g]) if w[g] > 0 and w[K] > 0 else None for g in sizes}


def b_chances(
    forms: dict[str, Sequence[float]], seeds: int = 5, sd: float = B_SD, sims: int = B_SIMS, seed: int = 20261214
) -> dict[str, dict[str, float]] | None:
    """A choice among forms' chance table (B1's; D3-b's with one ratio): for each form taken as the truth (its ratios
    to a base arm, every run's time log-normal with SD sd about it), the share of simulated experiments of `seeds`
    seeds per arm in which each form is chosen, the form whose ratios are nearest, by the sum of squared log errors,
    to the ratios of the seed medians to the base's. None when a form's ratios are not all finite and positive."""
    names = list(forms)
    vals = np.array([list(forms[n]) for n in names], dtype=float)
    if vals.ndim != 2 or not (np.isfinite(vals).all() and (vals > 0).all()):
        return None
    pred = np.log(vals)
    rng = np.random.default_rng(seed)
    out = {}
    for n, row in zip(names, vals, strict=True):
        t = np.concatenate([[1.0], row])[None, None, :] * np.exp(rng.normal(0, sd, (sims, seeds, len(row) + 1)))
        med = np.median(t, axis=1)
        obs = np.log(med[:, 1:] / med[:, :1])
        pick = ((obs[:, None, :] - pred[None, :, :]) ** 2).sum(2).argmin(1)
        out[n] = {m: float((pick == j).mean()) for j, m in enumerate(names)}
    return out


MEASURE_N64 = 256  # round 6: a measuring run at N = 64 (8 items) runs this many updates, its |s|^2 the noisiest


def measure_steps(items: int) -> int:
    """A measuring cell's updates: MEASURE_N64 at 8 items per update (N = 64), SGD_BATCHES otherwise."""
    return MEASURE_N64 if items == 8 else SGD_BATCHES


SGD_BATCHES = 64  # a measuring run's updates (at --lr 0 the model never moves: the starting model's gradients)
NOISE_BLOCKS = 8  # grpo.GradSums' blocks of updates: the jackknife's units
JACK_Z = 1.895  # the noise scale's interval: 90%, on the log scale, Student's t with 7 degrees (8 blocks; round 6)


CLIP_SHARE = 0.5  # the binding clip: this share of the measuring run's median gradient norm
R0_HALVINGS = 2  # R0's lower-rate branch halves the SGD rate at most this many times (PROTOCOL.md section 4)


def halvings(rate_file: dict) -> int:
    """R0's halvings in force in an sgd_rate.json: its factors of 1/2 whose reason names R0."""
    return sum(1 for f in rate_file.get("factors", []) if f["factor"] == 0.5 and "R0" in f["reason"])


def undithered(folder: object, config: dict) -> None:
    """Refuse a dithered run where a plain measuring run is wanted (its gradients are noisier: the code check)."""
    if config.get("dither") not in (None, 0, 0.0):
        raise ValueError(f"{folder}: a dithered run (dither {config.get('dither')}), not a plain measuring run")
    if config.get("reward_noise") not in (None, 0, 0.0):
        raise ValueError(f"{folder}: a run with reward noise ({config.get('reward_noise')}), not a plain measuring run")


def sgd_rate(run: object, family_a: dict, out=None, factors: Sequence[tuple[float, str, str]] = ()) -> dict:
    """Family B's SGD rate, one for every arm: from the measuring run (train --arm topk --top-k k_3 --k 8 --prompts 32
    --optimizer sgd --clip 0 --lr 0 --steps SGD_BATCHES, by this code), the geometric mean over its updates of the
    rate that matches AdamW's first step (grpo.matched_rate, logged as matched_rate in steps.jsonl), times every
    factor in force: the pilot's doubling or halving, R0's halvings (PROTOCOL.md sections 4 and 10), each (factor,
    reason, date), all kept in order, the date as YYYY-MM-DD; R0's halvings (a factor of 1/2 whose reason names R0) at
    most R0_HALVINGS. "rate" is the rate in force, which v3_runs and velocity scope read; "matched" the geometric mean
    itself. A dithered run is refused."""
    import datetime
    import json
    from pathlib import Path

    from evidence import code_id

    folder = Path(run)
    config = json.loads((folder / "config.json").read_text())
    want = {"arm": "topk", "top_k": family_a["family_b"]["level"], "top_words": family_a["L"], "k": 8, "prompts": 32}
    want |= {"optimizer": "sgd", "lr": 0.0, "steps": SGD_BATCHES, "clip": 0.0}  # SGD runs unclipped (a clipped step
    # has norm lr whatever G, which cancels G too)
    if odd := sorted(k for k, v in want.items() if config.get(k) != v):
        raise ValueError(f"{folder}: not the measuring run ({', '.join(odd)} differ)")
    undithered(folder, config)
    if config.get("code") != code_id():
        raise ValueError(f"{folder}: made by code {config.get('code')}, not this code ({code_id()})")
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines() if line]
    rates = [r["matched_rate"] for r in rows if r.get("matched_rate")]
    if len(rates) != len(rows) or len(rows) != SGD_BATCHES:
        raise ValueError(f"{folder}: {len(rates)} rates over {len(rows)} updates, not {SGD_BATCHES}")
    for f, why, when in factors:
        if f <= 0 or not why or not when:
            raise ValueError(f"a rate factor ({f}) must be positive and carry its reason and its date")
        datetime.date.fromisoformat(when)  # raises on a date that is not YYYY-MM-DD
    kept = [{"factor": f, "reason": why, "dated": when} for f, why, when in factors]
    if halvings({"factors": kept}) > R0_HALVINGS:
        raise ValueError(f"R0 halves the SGD rate at most {R0_HALVINGS} times; then the cells run at a quarter")
    matched = float(np.exp(np.mean(np.log(rates))))
    rate = matched * math.prod(f for f, _, _ in factors)
    norms = [r["grad_norm"] for r in rows if r.get("grad_norm")]  # updates with a gradient (a mixed group)
    clip = CLIP_SHARE * float(np.median(norms)) if norms else None
    result = {
        "rate": rate,
        # the binding-clip arm (round 8): clipped at half the median gradient norm, at twice the rate, so that a typical
        # clipped step at N = 256 has the unclipped step's size; it binds in nearly every update that has a gradient
        # (the clipped share is reported per run, with its own clip)
        "clip": clip,
        "clip_rate": rate / CLIP_SHARE if clip else None,
        "matched": matched,
        "factors": kept,
        "rates": rates,
        "log_sd": float(np.std(np.log(rates), ddof=1)),
        "provenance": provenance([folder / "config.json", folder / "steps.jsonl"]),
    }
    if out is not None:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


def noise_curve(b: float, sizes=N_SIZES, base: int = N_BASE) -> dict[str, float]:
    """AdamW's predicted T(N)/T(base) at a gradient noise scale b = tr(Sigma)/|s|^2 (McCandlish et al., arXiv
    1812.06162): an RMS-normalized step's drift goes as |s|/sqrt(|s|^2 + tr(Sigma)/N), so the time as
    sqrt((1 + b/N)/(1 + b/base)): flat when b << N, root when b >> N (the square-root rule, Malladi et al., arXiv
    2205.10287). Homogeneous coordinates assumed; b = inf gives root."""
    if not math.isfinite(b):
        return {f"N{n}": math.sqrt(base / n) for n in sizes}
    return {f"N{n}": math.sqrt((1 + b / n) / (1 + b / base)) for n in sizes}


CURVE_FACTOR = 1.5  # BN-curve: each observed N ratio within this factor of the measured curve's


def curve_chances(
    curve: dict[str, float], seeds=(5, 3), sd: float = B_SD, sims: int = B_SIMS, seed: int = 20261214
) -> dict[str, float]:
    """BN-curve's chance of being met (every observed ratio within CURVE_FACTOR of the curve's) when each N form
    (n_forms) or the curve itself is the truth; seeds: per N size (N_SIZES' order), the base at the first."""
    rng = np.random.default_rng(seed)
    want = np.log([curve[f"N{n}"] for n in N_SIZES])
    truths = {**n_forms(), "curve": curve}
    out = {}
    for name, form in truths.items():
        true = np.log([form[f"N{n}"] for n in N_SIZES])
        base = np.median(rng.normal(0, sd, (sims, seeds[0])), axis=1)
        obs = np.stack(
            [true[j] + np.median(rng.normal(0, sd, (sims, s)), axis=1) - base for j, s in enumerate(seeds)], axis=1
        )
        out[name] = float((np.abs(obs - want) <= math.log(CURVE_FACTOR)).all(1).mean())
    return out


def noise_cells(family_a: dict) -> list[tuple[int, int, int]]:
    """The measuring runs' cells (level, G, items per update): N = 64 and 256 at G = 8 at every level of the dial and
    at the matched-exposure level; at k_3 also N = 1024 at G = 8, and G = 2 and 16 at N = 256."""
    k3 = family_a["family_b"]["level"]
    levels = list(dict.fromkeys([*family_a["levels"], *([family_a["k_match"]] if family_a.get("k_match") else [])]))
    cells = [(k, 8, items) for k in levels for items in (8, 32)]
    return [*cells, (k3, 8, 128), (k3, 2, 128), (k3, 16, 16)]


def block_estimates(summary: dict, n: int, keep: Sequence[int]) -> tuple[float, float]:
    """One measuring cell's (|s|^2, c) over the kept blocks of grpo.GradSums' summary: |s|^2 = the mean dot product of
    distinct updates' gradients (the blocks' Gram sum less each update's own |g|^2, over T(T - 1)), unbiased since the
    updates are independent draws at one point; c = n·(mean |g|^2 - |s|^2), the noise per reply, so that a batch of n
    replies has E|g|^2 = |s|^2 + c/n."""
    per, sq, gram = summary["per_block"], summary["sq_norms"], summary["gram"]
    t = per * len(keep)
    own = sum(sq[j * per + i] for j in keep for i in range(per))
    cross = sum(gram[i][j] for i in keep for j in keep) - own
    s2 = cross / (t * (t - 1))
    return s2, n * (own / t - s2)


def pooled_noise(cells: Sequence[tuple[dict, int]]) -> dict:
    """The noise scale b = c/|s|^2 from one or more measuring cells of one level and G (the same |s|^2 and c in each,
    whatever n: the loss is a mean over the batch), each cell's |s|^2 and c averaged; with its leave-one-block-out
    jackknife (the same block dropped in every cell) and a JACK_Z interval on the log scale. The cells' |s|^2 and c are
    averaged with weights in proportion to n (the N = 64 cell's |s|^2 is the noisiest; round 6). b is infinite when
    |s|^2 <= 0 (no signal measured above the noise), 0 when c <= 0. Also each cell's own b (the 1/N law's check)."""

    weights = [n for _, n in cells]

    def b_of(keep) -> float:
        est = [block_estimates(s, n, keep) for s, n in cells]
        s2 = float(np.average([e[0] for e in est], weights=weights))
        c = float(np.average([e[1] for e in est], weights=weights))
        return 0.0 if c <= 0 else (c / s2 if s2 > 0 else math.inf)

    blocks = len(cells[0][0]["gram"])
    full = list(range(blocks))
    est = [block_estimates(s, n, full) for s, n in cells]
    s2 = float(np.average([e[0] for e in est], weights=weights))
    c = float(np.average([e[1] for e in est], weights=weights))
    b = b_of(full)
    jack = [b_of([j for j in full if j != drop]) for drop in full]
    if all(0 < v < math.inf for v in jack) and 0 < b < math.inf:
        logs = np.log(jack)
        se = math.sqrt((blocks - 1) / blocks * float(((logs - logs.mean()) ** 2).sum()))
        interval = [b * math.exp(-JACK_Z * se), b * math.exp(JACK_Z * se)]
    else:
        interval = [min(jack), math.inf]
    own = [0.0 if e[1] <= 0 else (e[1] / e[0] if e[0] > 0 else math.inf) for e in est]
    return {"signal_sq": s2, "noise": c, "b": b, "interval": interval, "jackknife": jack, "cells": own}


G_CANCEL = 1.25  # the noise form "cancels" G only within this factor of 1 at G = 2 and 16 (round 6)


def noise_scale(runs: Sequence, family_a: dict, out=None) -> dict:
    """The gradient noise on the starting model, from the measuring runs (train --arm topk --top-k k --top-words L
    --k G --prompts items --optimizer sgd --clip 0 --lr 0 --steps measure_steps(items), by this code, one per
    noise_cells cell; k_3's G = 8, 32-item run is sgd_rate's too). Each run's noise.json (grpo.GradSums) gives the
    cell's |s|^2 and noise per reply without bias (block_estimates); per level, b_k from its G = 8 cells
    (pooled_noise; k_3's from its three), and at k_3 b_G from the G = 2 and 16 cells alone (the standardized
    advantage makes |s|^2 and the noise depend on G, so no fit across G). From them: AdamW's N curve at k_3's b
    (noise_curve), with BN-curve's chances and the curve at b's interval; per level AdamW's factor sqrt(1 + b_k/256)
    and the dial's clock ratios with it (tau_k times the factor) and their chance rates and the three calls' chances
    with it; if any b_k is infinite, no factor: D2a and D2c fall back to the plain log ratios, and the file says why
    (fallback); the G dial's noise form, sqrt((1 + b_G/256)/(1 + b_8/256)), and B1's table with it; the matched
    pair's AdamW ratio and BM's table; and the retuned N = 64 arm's prediction."""
    import json
    from pathlib import Path

    from evidence import code_id

    want_cells = noise_cells(family_a)
    got: dict[tuple[int, int, int], dict] = {}
    files = []
    for run in runs:
        folder = Path(run)
        config = json.loads((folder / "config.json").read_text())
        want = {"arm": "topk", "top_words": family_a["L"], "optimizer": "sgd", "lr": 0.0}
        want |= {"clip": 0.0, "steps": measure_steps(config.get("prompts"))}
        if odd := sorted(k for k, v in want.items() if config.get(k) != v):
            raise ValueError(f"{folder}: not a measuring run ({', '.join(odd)} differ)")
        undithered(folder, config)  # the dithered measuring run is the dither test's, not a noise cell
        cell = (config.get("top_k"), config.get("k"), config.get("prompts"))
        if cell not in want_cells:
            raise ValueError(f"{folder}: cell {cell} is not a measuring cell")
        if cell in got:
            raise ValueError(f"{folder}: a second measuring run at {cell}")
        if config.get("code") != code_id():
            raise ValueError(f"{folder}: made by code {config.get('code')}, not this code ({code_id()})")
        summary = json.loads((folder / "noise.json").read_text())
        steps = measure_steps(cell[2])
        if summary.get("updates") != steps or len(summary.get("gram", [])) != NOISE_BLOCKS:
            raise ValueError(f"{folder}: noise.json holds {summary.get('updates')} updates, not {steps}")
        got[cell] = summary
        files += [folder / "config.json", folder / "noise.json"]
    if missing := [c for c in want_cells if c not in got]:
        raise ValueError(f"measuring runs missing at cells {missing}")
    k3 = family_a["family_b"]["level"]
    levels: dict = {}
    for k in dict.fromkeys(c[0] for c in want_cells):
        cells = [(got[c], c[1] * c[2]) for c in want_cells if c[0] == k and c[1] == K]
        levels[k] = pooled_noise(cells)
        bk = levels[k]["b"]
        levels[k]["factor"] = math.sqrt(1 + bk / N_BASE) if math.isfinite(bk) else math.inf
    b = levels[k3]["b"]
    curve = noise_curve(b)
    groups = {g: pooled_noise([(got[(k3, g, N_BASE // g)], N_BASE)]) for g in SIZES}
    lv = family_a["levels"]
    taus = [
        family_a["per_level"][str(k)]["tau_log"]
        if str(k) in family_a["per_level"]
        else family_a["per_level"][k]["tau_log"]
        for k in lv
    ]
    corrected = [t * levels[k]["factor"] for t, k in zip(taus, lv, strict=True)]
    ok = all(0 < t < math.inf for t in corrected)
    dial_clock = [t / corrected[-1] for t in corrected] if ok else None
    infinite = [k for k in lv if not math.isfinite(levels[k]["b"])]
    fallback = None if ok else f"b is infinite at levels {infinite}: D2a and D2c use the plain log ratios"
    forms = {**family_a["d2c_forms"], "clock": dial_clock}
    absolute = family_a.get("d2b_predicted")
    fb = dict(family_a["family_b"])
    g_noise = None
    g_fallback = None
    if all(math.isfinite(groups[g]["b"]) for g in SIZES) and math.isfinite(b):
        g_noise = {f"G{g}": math.sqrt((1 + groups[g]["b"] / N_BASE) / (1 + b / N_BASE)) for g in SIZES}
    else:  # named, not dropped silently (round 6)
        bad = [f"G{g}" for g in SIZES if not math.isfinite(groups[g]["b"])] + ([] if math.isfinite(b) else ["G8"])
        g_fallback = f"b is infinite at {bad}: B1 has no noise form"
    # "AdamW cancels G" only if both noise ratios are within G_CANCEL of 1; otherwise AdamW's response to G is set by
    # its measured noise (round 6)
    g_cancels = None if g_noise is None else all(abs(math.log(v)) <= math.log(G_CANCEL) for v in g_noise.values())
    b1_forms = {f: [fb[f][f"G{g}"] for g in SIZES] for f in ("clock", "count", "flat") if fb.get(f)}
    if g_noise is not None:
        b1_forms["noise"] = [g_noise[f"G{g}"] for g in SIZES]
    km = family_a.get("k_match")
    matched = fb.get("matched") or {}
    matched_adamw = None
    if matched.get("clock") is not None and km in levels and math.isfinite(b):
        fm = levels[km]["factor"]
        if math.isfinite(fm):
            matched_adamw = matched["clock"] * fm / math.sqrt(1 + b / 64)
    bm = None
    if matched_adamw is not None and matched.get("exposure"):
        bm = {
            "forms": {"exposure": matched["exposure"], "clock": matched_adamw},
            "description": abs(math.log(matched_adamw / matched["exposure"])) < math.log(CURVE_FACTOR),
            "table": b_chances({"exposure": [matched["exposure"]], "clock": [matched_adamw]}, seeds=3),
        }
    dial_rates = chance_rates(corrected, forms, absolute=absolute, skip=("clock",)) if ok else None
    # D2b's target carries no noise factor and no gate (the convention 13 was fitted under): where a level's factor
    # times its gate ratio (tau_k over tau_k with no gate) exceeds D2B_FACTOR, D2b would fail by construction under
    # the corrected clock, so it is reported as a description (round 6)
    no_gate = [
        (family_a["per_level"].get(str(k)) or family_a["per_level"].get(k) or {}).get("tau_log_no_gate") for k in lv
    ]
    d2b_factors = [
        levels[k]["factor"] * t / t0 if t0 and 0 < t0 < math.inf and math.isfinite(levels[k]["factor"]) else None
        for k, t, t0 in zip(lv, taus, no_gate, strict=True)
    ]
    d2b_description = (
        any(f > D2B_FACTOR for f in d2b_factors) if ok and all(f is not None for f in d2b_factors) else None
    )
    if g_noise is not None:
        fb["noise"] = g_noise
        fb["chances"] = {"seeds": 5, "sd": B_SD, "table": b_chances(b1_forms, seeds=5)}
    result = {
        "levels": {str(k): v for k, v in levels.items()},
        "groups": {f"G{g}": v for g, v in groups.items()},
        "b": b,
        "curve": curve,
        "curve_interval": [noise_curve(v) for v in levels[k3]["interval"]],
        "curve_chances": curve_chances(curve),
        "dial_clock": dial_clock,
        "fallback": fallback,
        "g_fallback": g_fallback,
        "g_cancels": g_cancels,
        "d2b_factors": d2b_factors,
        "d2b_description": d2b_description,
        # if the corrected clock's rarest ratio is within CURVE_FACTOR of an N·p law's, the dial call is a description
        "dial_near_np": None
        if dial_clock is None
        else any(
            abs(math.log(dial_clock[0] / family_a["d2c_forms"][f][0])) < math.log(CURVE_FACTOR)
            for f in ("count", "exposure")
            if (family_a["d2c_forms"].get(f) or [0])[0] > 0
        ),
        "dial_chance_rates": dial_rates,
        "g_noise": g_noise,
        "b1_chances": fb["chances"] if g_noise is not None else None,
        "matched_adamw": matched_adamw,
        "bm": bm,
        "calls": call_chances(dial_rates, fb) if ok else None,
        "retuned_n64": {  # half the rate, N = 64, vs the base: the clock, the published law, exposure with the rate
            "clock": 2 * curve["N64"],
            "exposure": N_BASE / 64,
            "exposure_rate": 2 * N_BASE / 64,
        },
        "provenance": provenance(files),
    }
    if out is not None:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    import argparse

    from evidence import curve

    ap = argparse.ArgumentParser(prog="python -m evidence.clock", description="protocol v3's predictions commit")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("family-a", "family-c", "family-d"):
        f = sub.add_parser(name)
        f.add_argument("--task", required=True)
        f.add_argument("--files", required=True, help="the setting's pass files (a glob)")
        f.add_argument("--out", required=True)
        if name in ("family-a", "family-d"):
            f.add_argument("--L", type=int, required=True, help="the candidates' most words (the setting's L)")
    r = sub.add_parser("sgd-rate", help="family B's one SGD rate, from the measuring run")
    r.add_argument("--run", required=True, help="the measuring run's folder")
    r.add_argument("--family-a", required=True, help="the family_a predictions file")
    r.add_argument("--out", required=True)
    r.add_argument(
        "--factor",
        nargs=3,
        action="append",
        default=[],
        metavar=("FACTOR", "REASON", "DATE"),
        help="a factor on the matched rate, its reason and its date (YYYY-MM-DD); once per change, all in order",
    )
    q = sub.add_parser("noise-scale", help="AdamW's predicted N curve, from the three measuring runs")
    q.add_argument("--runs", required=True, nargs="+", help="the measuring runs' folders (clock.noise_cells)")
    q.add_argument("--family-a", required=True, help="the family_a predictions file")
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.command == "noise-scale":
        import json
        from pathlib import Path

        got = noise_scale(a.runs, json.loads(Path(a.family_a).read_text()), a.out)
        print(f"noise scale b {got['b']:.4g}; AdamW's N curve {got['curve']}")
        return
    if a.command == "sgd-rate":
        import json
        from pathlib import Path

        factors = [(float(f), why, when) for f, why, when in a.factor]
        got = sgd_rate(a.run, json.loads(Path(a.family_a).read_text()), a.out, factors)
        print(f"SGD rate {got['rate']:.4g}, matched {got['matched']:.4g} (log-SD over batches {got['log_sd']:.3f})")
        return
    files = curve.matching(a.files)
    if not files:
        raise SystemExit(f"no file matches {a.files}")
    if a.command == "family-a":
        got = family_a(a.task, files, a.L, a.out)
        print(f"levels {got['levels']} (check {got['check']}); log ratios {got['ratios_tau_log']}")
    elif a.command == "family-d":
        got = family_d(a.task, files, a.L, a.out)
        print(f"brevity weight {got['share']} (F of verdict-only {got['F_codes']:.4f})")
    else:
        got = family_c(a.task, files, out=a.out)
        print(f"m* {got['m_star']}; levels {got['levels']} (C1 a test: {got['c1_is_a_test']}); rho_G {got['rho_G']}")


if __name__ == "__main__":
    main()
