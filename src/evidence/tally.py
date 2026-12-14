"""Protocol v3's criteria, judged from the runs' outcomes against the predictions commit (clock.family_a, family_c).

Every function here takes plain numbers: per level (or group size, or bonus) and seed, a time in updates, inf where
the run is censored at the horizon. The runs' readers (regime.trajectories, regime.shares, regime.first_time) give
them. The predictions are the commit's, read before any outcome.

A seed median that is inf is censored. A ratio with a censored median is no ratio: a criterion that needs it is not met
(D2a) or makes no choice (D2c, A4b, B1, D3-b)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence

import numpy as np

FACTOR = 1.5  # D2a's tolerance on each ratio, and D3-b's least separation of its two predictions
ALPHA = 0.05
UPDATES_PER_UNIT = 13.0  # D2b's constant, fitted on four overtakings of one reward in the exploratory study


def median(values: Sequence[float]) -> float:
    """The seed median; inf if censored (the median is a censored run, or the mean of two with one censored)."""
    return float(np.median(np.asarray(list(values), dtype=float)))


def ratios(times: Mapping, order: Sequence, base) -> list[float | None]:
    """The ratio of each key's seed median to base's, in order; None where either median is censored or base's is 0."""
    b = median(times[base].values())
    out = []
    for k in order:
        m = median(times[k].values())
        out.append(m / b if math.isfinite(m) and math.isfinite(b) and b > 0 else None)
    return out


RATIO_DRAWS = 10_000


def ratio_intervals(times: Mapping, order: Sequence, base, seed: str, draws: int = RATIO_DRAWS) -> list[list[float]]:
    """A seed bootstrap of ratios(): each key's seeds and base's resampled with replacement (draws seeded by `seed`),
    the 95% percentile interval (order statistics) of the ratio of the medians; a resample with a censored median
    gives inf (or 0 when only base's is), so an interval can reach them."""
    import hashlib

    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))

    def medians(k) -> np.ndarray:
        v = np.asarray(list(times[k].values()), dtype=float)
        return np.median(v[rng.integers(0, len(v), (draws, len(v)))], axis=1)

    b = medians(base)
    out = []
    for k in order:
        m = medians(k)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(np.isinf(m) & np.isinf(b), np.nan, m / b)
        r = r[~np.isnan(r)]
        q = [float(np.percentile(r, v, method="inverted_cdf")) for v in (2.5, 97.5)]  # order statistics: inf is kept
        out.append(q if len(r) else [math.nan, math.nan])
    return out


HORIZON = 450  # the runs' last update: a censored median is at least this


def bounded(times: Mapping, order: Sequence, base, horizon: float = HORIZON) -> list[tuple[float, bool]] | None:
    """ratios() with censoring kept as information: each key's (ratio, lower) to base's seed median, where a censored
    median gives the lower bound horizon/base's median (lower True); None if base's median is censored or 0."""
    b = median(times[base].values())
    if not math.isfinite(b) or b <= 0:
        return None
    out = []
    for k in order:
        m = median(times[k].values())
        out.append((m / b, False) if math.isfinite(m) else (horizon / b, True))
    return out


def nearest(observed: Sequence, forms: Mapping[str, Sequence[float | None]]) -> dict:
    """Each form's sum of squared log errors against the observed ratios, and the form with the smallest. An observed
    ratio is a number or (value, lower): a lower bound (a censored median) adds (log bound - log predicted)^2 only where
    the prediction is below the bound. A form whose prediction has a ratio that is not finite and positive is not
    scored (it predicted no take-off there), and the paper says what it predicted. No choice if an observed ratio is
    missing (None: the base's median is censored) or if the smallest error is tied."""
    obs = [o if isinstance(o, tuple) or o is None else (o, False) for o in observed]
    missing = any(o is None or not math.isfinite(o[0]) or o[0] <= 0 for o in obs)
    errors: dict[str, float | None] = {}
    for name, pred in forms.items():
        ok = pred is not None and all(p is not None and math.isfinite(p) and p > 0 for p in pred)
        if not ok or missing:
            errors[name] = None
            continue
        total = 0.0
        for (v, lower), p in zip(obs, pred, strict=True):
            gap = math.log(v) - math.log(p)
            total += max(gap, 0.0) ** 2 if lower else gap**2
        errors[name] = float(total)
    scored = {n: e for n, e in errors.items() if e is not None}
    best = min(scored.values()) if scored else None
    winners = [n for n, e in scored.items() if best is not None and e <= best + 1e-12]
    return {"errors": errors, "chosen": winners[0] if len(winners) == 1 else None}


def d2a(take_off: Mapping[int, Mapping[int, float]], predicted: Sequence[float], page_p: float) -> dict:
    """D2a: met if Page's test on the take-offs has p <= ALPHA (whether or not A1 rejected) and each of the three
    ratios of the seed-median take-offs to the densest level's lies within FACTOR of the log clock's tau_{k_j}/tau_{k_4}
    (predicted, from the commit, in level order and ending at the densest's 1). A censored ratio is not met."""
    ks = sorted(take_off)
    obs = ratios(take_off, ks, ks[-1])
    within = [
        o is not None and p is not None and math.isfinite(p) and abs(math.log(o) - math.log(p)) <= math.log(FACTOR)
        for o, p in zip(obs[:-1], predicted[:-1], strict=True)
    ]
    return {
        "ratios": obs,
        "intervals": ratio_intervals(take_off, ks, ks[-1], "v3/d2a"),
        "predicted": list(predicted),
        "within": within,
        "page_p": page_p,
        "met": page_p <= ALPHA and all(within),
    }


def d2b(take_off: Mapping[int, Mapping[int, float]], tau: Mapping[int, float]) -> dict:
    """D2b, a description: 13·tau_k (the log clock with no gate, the convention 13 was fitted under) beside each level's
    seed-median take-off, in updates."""
    return {
        k: {"predicted": UPDATES_PER_UNIT * tau[k], "observed": median(take_off[k].values())} for k in sorted(take_off)
    }


def c_dial(take_off: Mapping[int, Mapping[int, float]], tau: Mapping[int, float]) -> float | None:
    """c_dial: updates per unit of the log clock on the dial's runs, the geometric mean over family A's levels of the
    seed-median take-off over tau_k (the commit's); None if a median is censored or a tau is not finite and positive.
    A constant fitted on family A, used to read other families' predicted times in updates, never to judge family A."""
    logs = []
    for k in sorted(take_off):
        m = median(take_off[k].values())
        if not math.isfinite(m) or m <= 0 or not 0 < tau[k] < math.inf:
            return None
        logs.append(math.log(m / tau[k]))
    return float(math.exp(np.mean(logs)))


def d2c(take_off: Mapping[int, Mapping[int, float]], forms: Mapping[str, Sequence[float | None]]) -> dict:
    """D2c: which form's ratios to the densest level (log, linear, count, flat) are nearest the observed ones'."""
    ks = sorted(take_off)
    got = bounded(take_off, ks[:-1], ks[-1])
    obs = got if got is not None else [None] * (len(ks) - 1)
    return {
        "observed": obs,
        "intervals": ratio_intervals(take_off, ks[:-1], ks[-1], "v3/d2c"),
        **nearest(obs, {n: list(v)[:-1] if v is not None else None for n, v in forms.items()}),
    }


def quarter_ratio(gaps: Mapping[str, float], times: Mapping[str, float]) -> float | None:
    """One run's A4b ratio: its test items ordered by gap (the commit's item_gaps), the median first time paid U of the
    second quarter over the first quarter's; None with fewer than 8 test items or a first quarter's median that is
    censored or 0, inf when only the second quarter's median is censored."""
    keys = sorted((k for k in times if k in gaps), key=lambda k: (gaps[k], k))
    q = len(keys) // 4
    if q < 2:
        return None
    first = median([times[k] for k in keys[:q]])
    second = median([times[k] for k in keys[q : 2 * q]])
    if not math.isfinite(first) or first <= 0:
        return None
    return second / first if math.isfinite(second) else math.inf


def a4b(
    u: Mapping[int, Mapping[int, Mapping[str, float]]],
    gaps: Mapping[int, Mapping[str, float]],
    item_times: Mapping[int, Mapping[str, Mapping[str, float]]],
) -> dict:
    """A4b, per level: the seed median of each run's quarter ratio (u[level][seed][item] = the item's first update at
    which its greedy quote is paid and stays paid, inf if never, over the test items), and the form nearest it on the
    log scale. Each form's prediction is the same quarter ratio of the commit's per-item times (item_times[level][form],
    the log and linear forms) on the same test items; the count's is 1 (the items flip together). A censored or
    missing median makes no choice."""
    out = {}
    for k in sorted(u):
        test = {i for s in u[k] for i in u[k][s]}
        pred = {
            f: quarter_ratio({i: gaps[k][i] for i in test}, {i: t[i] for i in test}) for f, t in item_times[k].items()
        }
        pred["count"] = 1.0
        per_seed = [quarter_ratio(gaps[k], u[k][s]) for s in sorted(u[k])]
        value = None if any(r is None for r in per_seed) else median(per_seed)
        choice = nearest([value], {n: [p] for n, p in pred.items()})
        out[k] = {"per_seed": per_seed, "value": value, "predicted": pred, **choice}
    return out


def b1(
    take_off: Mapping[int, Mapping[int, float]], forms: Mapping[str, Mapping[str, float | None]], base: int = 8
) -> dict:
    """B1: the ratios of seed-median take-offs at each group size G to G = base's, and the form (clock, count, flat;
    each {"G4": ..., "G16": ...} from the commit) with the smallest sum of squared log errors. A censored median makes
    no choice."""
    sizes = sorted(g for g in take_off if g != base)
    got = bounded(take_off, sizes, base)
    obs = got if got is not None else [None] * len(sizes)
    preds = {n: (None if f is None else [f[f"G{g}"] for g in sizes]) for n, f in forms.items()}
    return {
        "G": sizes,
        "observed": obs,
        "intervals": ratio_intervals(take_off, sizes, base, "v3/b1"),
        **nearest(obs, preds),
    }


def d3b(divergence: Mapping[float, Mapping[int, float]], rho_g: float | None, rho_r: float | None) -> dict:
    """D3-b: the observed ratio of seed-median divergence times, the larger bonus's to the smaller's, against the
    start-rate ratios of group-standardized advantages (rho_G) and of raw rewards (rho_R). Met if nearer rho_G on the
    log scale; a description (no verdict) if the two predictions are less than FACTOR apart, either is missing, or a
    median is censored."""
    small, large = sorted(divergence)
    obs = ratios(divergence, [large], small)[0]
    usable = all(r is not None and math.isfinite(r) and r > 0 for r in (rho_g, rho_r))
    apart = usable and abs(math.log(rho_g) - math.log(rho_r)) >= math.log(FACTOR)
    if obs is None or not apart:
        return {"observed": obs, "rho_G": rho_g, "rho_R": rho_r, "judged": False, "met": None}
    met = abs(math.log(obs) - math.log(rho_g)) < abs(math.log(obs) - math.log(rho_r))
    return {"observed": obs, "rho_G": rho_g, "rho_R": rho_r, "judged": True, "met": met}


# -- the descriptive families: D and O4 --------------------------------------------------------------------------------

BOOT_DRAWS = 10_000


def difference(a: Sequence[float], b: Sequence[float], seed: str) -> dict:
    """The difference of two cells' seed means, with its 95% percentile interval over BOOT_DRAWS resamples of each
    cell's seeds (draws seeded by `seed`)."""
    import hashlib

    a, b = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))
    boots = a[rng.integers(0, len(a), (BOOT_DRAWS, len(a)))].mean(1) - b[
        rng.integers(0, len(b), (BOOT_DRAWS, len(b)))
    ].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"difference": float(a.mean() - b.mean()), "interval": [float(lo), float(hi)]}


def family_d(quote_f1: Mapping[str, Mapping[int, Mapping[int, float]]], control: str, reference: str) -> dict:
    """Family D, descriptive: per arm (quote_f1[arm][seed] = {update: dev quote F1}), the mean dev quote F1 over updates
    5 to 25 against the reference's (V, the verdict-only cell), and over the last three evaluations against the
    control's (the label reward's), each a difference of seed means with its interval."""
    from evidence.regime import early, late

    def upto(runs: Mapping[int, Mapping[int, float]], last: int) -> list[dict[int, float]]:
        return [{u: v for u, v in r.items() if u <= last} for r in runs.values()]

    out = {}
    for arm, runs in quote_f1.items():
        if arm in (control, reference):
            continue
        last = min(max(r) for r in runs.values())  # the arm's own horizon: the control is read to the same update
        out[arm] = {
            "early_vs_reference": difference(
                [early(r) for r in runs.values()], [early(r) for r in quote_f1[reference].values()], f"v3/d/{arm}/early"
            ),
            "late_vs_control": difference(
                [late(r) for r in upto(runs, last)],
                [late(r) for r in upto(quote_f1[control], last)],
                f"v3/d/{arm}/late",
            ),
            "late_window_ends": last,
        }
    return out


O4_READINGS = {  # draft 2's readings, fixed before the runs
    "answer_verdict_loss": "transfer of representation",
    "answer": "credit on the quote tokens (if answer with the loss on the verdict line does not lift)",
    "gate": "the gate (if it alone lifts)",
    "random": "an artifact",
}


def o4(quote_f1: Mapping[str, Mapping[int, Mapping[int, float]]], reference: str, update: int = 150) -> dict:
    """O4, descriptive: each arm against the reference (V) at the update, by v2's outcome rule (predict.outcome, "se"):
    +1 it lifts, -1 it falls short, 0 no call; with the difference of seed means and its interval, and the reading
    fixed for the arm if it lifts."""
    from evidence.predict import outcome

    ref = [r[update] for r in quote_f1[reference].values()]
    out = {}
    for arm, runs in quote_f1.items():
        if arm == reference:
            continue
        vals = [r[update] for r in runs.values()]
        call = outcome(vals, ref)
        out[arm] = {
            "call": call,
            **difference(vals, ref, f"v3/o4/{arm}"),
            "reading": O4_READINGS.get(arm) if call > 0 else None,
        }
    return out


# -- A4 and A4b's inputs: the test items and U, from the runs' saved replies --------------------------------------


def paid_by_step(run: object, xs: Mapping[str, object], k: int, L: int, cuts: dict | None = None) -> dict:
    """A run's greedy quotes begun as yes (its --save-replies files evals/step_<step>.jsonl.gz, rows of kind
    "started"), scored by the topk reward at level k as training pays it: {step: {item: paid}}, the item keyed
    "note<TAB>label". cuts caches train.top_cut by (item, k)."""
    from pathlib import Path

    from evidence import dials, score, train
    from evidence.evaluate import read_lines
    from evidence.prompt import STARTED

    cuts = {} if cuts is None else cuts
    out = {}
    for f in sorted((Path(run) / "evals").glob("step_*.jsonl.gz")):
        step = int(f.name.removeprefix("step_").removesuffix(".jsonl.gz"))
        row = {}
        for kind, note, label, text in read_lines(f):
            key = f"{note}\t{label}"
            if kind != "started" or key not in xs:
                continue
            x = xs[key]
            w = dials.weights(x)
            if (key, k) not in cuts:
                cuts[key, k] = train.top_cut(x, w, k, L)
            setting = {"top_k": k, "top_words": L}
            row[key] = score.reward("topk", x, STARTED + text, w, setting=setting, cut=cuts[key, k]) == 2.0
        out[step] = row
    return out


def first_paid(paid: Mapping[int, Mapping[str, bool]]) -> dict[str, float]:
    """U per item: the first evaluation at which its quote is paid and stays paid at the next evaluation; inf if never
    (paid at the last evaluation alone is censored)."""
    steps = sorted(paid)
    keys = set().union(*(paid[s] for s in steps)) if steps else set()
    out = {}
    for key in keys:
        out[key] = next(
            (float(a) for a, b in itertools.pairwise(steps) if paid[a].get(key) and paid[b].get(key)),
            math.inf,
        )
    return out


def a4_inputs(
    level_runs: Mapping[int, Mapping[int, object]],
    v_runs: Sequence[object],
    predicted: Mapping[int, Mapping[str, float]],
    gaps: Mapping[int, Mapping[str, float]],
    xs: Mapping[str, object],
    L: int,
) -> dict:
    """A4 and A4b's inputs per level k (level_runs[k][seed] = the run's folder; v_runs: V's folders; predicted[k] and
    gaps[k]: the commit's item_times_log and item_gaps). The test items are the probe items with a cut (those the
    commit lists) whose quote is unpaid at update 0 in the level's runs and never paid at level k in any evaluation of
    any run of V. Gives, per level: the test items, regime.per_item's (predicted times, [U by item per seed]), and
    A4b's u[seed] and gaps over the test items; beside them, V's own U at the level over the same test items' complement
    that V does flip (reported, not tested)."""
    cuts: dict = {}
    out = {}
    for k, runs in level_runs.items():
        v_paid = [paid_by_step(r, xs, k, L, cuts) for r in v_runs]
        flipped = {key for p in v_paid for row in p.values() for key, ok in row.items() if ok}
        per_seed = {s: paid_by_step(r, xs, k, L, cuts) for s, r in runs.items()}
        start = {key for p in per_seed.values() for key, ok in p.get(0, {}).items() if ok}
        test = sorted(key for key in predicted[k] if key not in flipped and key not in start)
        u = {s: {key: v for key, v in first_paid(p).items() if key in test} for s, p in per_seed.items()}
        for s in u:
            u[s] |= {key: math.inf for key in test if key not in u[s]}
        out[k] = {
            "test_items": test,
            "per_item": ({key: predicted[k][key] for key in test}, [u[s] for s in sorted(u)]),
            "u": u,
            "gaps": {key: gaps[k][key] for key in test},
            "v_flipped": sorted(flipped & set(predicted[k])),
        }
    return out


# -- family C: divergence and C1 ---------------------------------------------------------------------------------------

LEAD, HOLD = 0.10, 3  # divergence: a lead over the control of at least LEAD, held at HOLD evaluations in a row


def divergence(trap: Mapping[int, float], control: Mapping[int, float], lead: float = LEAD, hold: int = HOLD) -> float:
    """A run's divergence: the first update at which its trap share exceeds the same seed's control's (read at the run's
    own W) by `lead` at that
    evaluation and the next hold - 1, by linear interpolation of the lead from the evaluation before; inf if never
    (the evaluations both runs have)."""
    steps = sorted(set(trap) & set(control))
    d = [trap[s] - control[s] for s in steps]
    for i in range(len(steps) - hold + 1):
        if all(v >= lead - 1e-12 for v in d[i : i + hold]):
            if i == 0 or d[i - 1] >= lead - 1e-12:
                return float(steps[i])
            a, b = d[i - 1], d[i]
            return float(steps[i - 1] + (lead - a) / (b - a) * (steps[i] - steps[i - 1]))
    return math.inf


def c1(
    pairs: Mapping[tuple[int, str], tuple[float, float]], down: Sequence[str], up: Sequence[str], alpha: float = ALPHA
) -> dict:
    """C1: pairs[(seed, level)] = (the level's run's trap share, the same seed's control run's trap share at its W),
    both at the last evaluation (each level's share counts quotes of at least its own W words, so each is compared with
    the control at that W). A pair is sign-consistent if a level in `down` (S1, S2) is at or below the control and a
    level in `up` (R1, R2) above it. The statistic is the count of sign-consistent pairs. Its exact null swaps the two
    labels within each pair with chance 1/2, independently; p = P(count >= observed), and the critical count is the
    smallest c with P(count >= c) <= alpha under the null of these pairs (ties are consistent both ways)."""

    def consistent(level: str, trap: float, control: float) -> bool:
        return trap <= control if level in down else trap > control

    observed = 0
    dist = np.ones(1)
    for (_, level), (trap, control) in pairs.items():
        if level not in down and level not in up:
            raise ValueError(f"C1: level {level!r} is neither down nor up")
        here, swapped = consistent(level, trap, control), consistent(level, control, trap)
        observed += here
        dist = np.convolve(dist, [1 - (here + swapped) / 2, (here + swapped) / 2])
    tail = np.cumsum(dist[::-1])[::-1]
    critical = next((c for c in range(len(tail)) if tail[c] <= alpha), None)
    return {"count": int(observed), "p": float(tail[observed]), "critical": critical, "runs": len(pairs)}
