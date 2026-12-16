"""Protocol v3's criteria, judged from the runs' outcomes against the predictions commit (clock.family_a, family_c).

Every function here takes plain numbers: per level (or group size, or bonus) and seed, a time in updates, inf where
the run is censored at the horizon. The runs' readers (regime.trajectories, regime.shares, regime.first_time) give
them. The predictions are the commit's, read before any outcome.

A seed median that is inf is censored. A ratio with a censored median is no ratio: a criterion that needs it is not met
(D2a) or makes no choice (D2c, A4b, B1, D3-b)."""

from __future__ import annotations

import itertools
import math
import re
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


def alike(a: Mapping | None, b: Mapping | None, keys: Sequence[str]) -> bool:
    """Two forms within velocity.MERGE_FACTOR of each other at every key (round 11); False where a value is missing."""
    from evidence.velocity import MERGE_FACTOR

    pairs = [((a or {}).get(k), (b or {}).get(k)) for k in keys]
    return bool(pairs) and all(x and y and abs(math.log(x / y)) <= math.log(MERGE_FACTOR) for x, y in pairs)


def curve_met(within: Sequence[bool]) -> bool | None:
    """BN-curve's verdict: both of AdamW's N ratios (64 and 1024, in every setting) within the factor; None, no
    verdict, where one was not run (N = 1024 cut)."""
    return all(within) if len(within) == 2 else None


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
        if not len(r):  # both medians censored in every resample
            out.append([math.nan, math.nan])
            continue
        out.append([float(np.percentile(r, v, method="inverted_cdf")) for v in (2.5, 97.5)])  # inf is kept
    return out


N_FIT = 256  # the N cell that SGD's fitted and carried baselines are fitted on (round 11)
HORIZON = 450  # the runs' last update: a censored median is at least this


def bounded(
    times: Mapping, order: Sequence, base, horizon: float | Mapping = HORIZON
) -> list[tuple[float, bool]] | None:
    """ratios() with censoring kept as information: each key's (ratio, lower) to base's seed median, where a censored
    median gives the lower bound horizon/base's median (lower True; horizon a number, or per key, its runs' last
    update); None if base's median is censored or 0."""
    b = median(times[base].values())
    if not math.isfinite(b) or b <= 0:
        return None
    out = []
    for k in order:
        m = median(times[k].values())
        h = horizon.get(k, HORIZON) if isinstance(horizon, Mapping) else horizon
        out.append((m / b, False) if math.isfinite(m) else (h / b, True))
    return out


def nearest(
    observed: Sequence, forms: Mapping[str, Sequence[float | None]], classes: Mapping[str, str] | None = None
) -> dict:
    """Each form's sum of squared log errors against the observed ratios, and the form with the smallest. An observed
    ratio is a number or (value, lower): a lower bound (a censored median) adds (log bound - log predicted)^2 only where
    the prediction is below the bound. A form whose prediction has a ratio that is not finite and positive is not
    scored (it predicted no take-off there), and the paper says what it predicted. No choice if an observed ratio is
    missing (None: the base's median is censored) or if the smallest error is tied. classes: forms chosen as one
    (clock.CLASSES: the count and the exposure law); then "chosen" is the class and "form" the nearest form (None if
    tied inside the class)."""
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
    named = {(classes or {}).get(n, n) for n in winners}
    two = len({(classes or {}).get(n, n) for n in scored}) >= 2  # a choice needs two forms (classes) scored
    chosen = next(iter(named)) if len(named) == 1 and two else None
    form = winners[0] if len(winners) == 1 and chosen is not None else None
    return {"errors": errors, "chosen": chosen, "form": form}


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
    """D2b, the absolute time: 13·tau_k (the log clock with no gate, the convention 13 was fitted under) beside each
    level's seed-median take-off, in updates; met if every level's median is within D2B_FACTOR of it (a censored median
    is not met)."""
    from evidence.clock import D2B_FACTOR

    levels = {
        k: {"predicted": UPDATES_PER_UNIT * tau[k], "observed": median(take_off[k].values())} for k in sorted(take_off)
    }
    met = all(
        math.isfinite(v["observed"]) and abs(math.log(v["observed"] / v["predicted"])) <= math.log(D2B_FACTOR)
        for v in levels.values()
    )
    return {"levels": levels, "met": met}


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
    """D2c: which form's ratios to the densest level (log, root, linear, flat, and the count and exposure law as one
    class, "np") are nearest the observed ones'."""
    from evidence.clock import CLASSES

    ks = sorted(take_off)
    got = bounded(take_off, ks[:-1], ks[-1])
    obs = got if got is not None else [None] * (len(ks) - 1)
    return {
        "observed": obs,
        "intervals": ratio_intervals(take_off, ks[:-1], ks[-1], "v3/d2c"),
        **nearest(obs, {n: list(v)[:-1] if v is not None else None for n, v in forms.items()}, CLASSES),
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


BINS = 5  # A4c's bins of the test items by gap (quintiles)


def bin_medians(gaps: Mapping[str, float], times: Mapping[str, float], bins: int = BINS) -> list[float] | None:
    """The median time in each of `bins` equal bins of the items ordered by gap (ties by name); None with fewer than
    two items per bin."""
    keys = sorted((k for k in times if k in gaps), key=lambda k: (gaps[k], k))
    if len(keys) < 2 * bins:
        return None
    return [median([times[k] for k in part]) for part in np.array_split(np.array(keys, dtype=object), bins)]


def a4c(
    u: Mapping[int, Mapping[int, Mapping[str, float]]],
    gaps: Mapping[int, Mapping[str, float]],
    item_times: Mapping[int, Mapping[str, Mapping[str, float]]],
    horizon: float = HORIZON,
) -> dict:
    """A4c, the per-item shape: per level, the test items in BINS bins by gap; in each bin the seed median of the runs'
    median U; the ratios of bins 2 to BINS to bin 1 (a censored bin a lower bound, horizon over bin 1; no choice if
    bin 1 is censored or 0) against each form's same ratios from the commit's per-item times on the same items (log,
    linear; the count's are 1, the items flipping together), the nearest form chosen (nearest), with its chance table
    (clock.b_chances at the level's seeds). The log clock's times grow about linearly in the gap, the 1/p forms'
    about exponentially."""
    from evidence.clock import b_chances

    out = {}
    for k in sorted(u):
        test = {i for s in u[k] for i in u[k][s]}
        per_seed = [bin_medians(gaps[k], u[k][s]) for s in sorted(u[k])]
        if any(m is None for m in per_seed) or not per_seed:
            out[k] = {"observed": None, "chosen": None}
            continue
        bins = [median([m[b] for m in per_seed]) for b in range(BINS)]
        first = bins[0]
        if not math.isfinite(first) or first <= 0:
            obs = [None] * (BINS - 1)
        else:
            obs = [(b / first, False) if math.isfinite(b) else (horizon / first, True) for b in bins[1:]]
        pred = {}
        for f, t in item_times[k].items():
            m = bin_medians({i: gaps[k][i] for i in test}, {i: t[i] for i in test})
            pred[f] = None if m is None or not (math.isfinite(m[0]) and m[0] > 0) else [v / m[0] for v in m[1:]]
        pred["count"] = [1.0] * (BINS - 1)
        scored = {f: v for f, v in pred.items() if v is not None and all(math.isfinite(x) and x > 0 for x in v)}
        out[k] = {
            "bins": bins,
            "observed": obs,
            "predicted": pred,
            **nearest(obs, pred),
            "chances": b_chances(scored, seeds=len(per_seed)) if len(scored) > 1 else None,
        }
    return out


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
    take_off: Mapping[int, Mapping[int, float]],
    forms: Mapping[str, Mapping[str, float | None]],
    base: int = 8,
    key: str = "G",
    horizon: float | Mapping = HORIZON,
) -> dict:
    """B1 (and BN, key "N"): the ratios of seed-median take-offs at each size (group size G, or replies per update N)
    to the base's, and the form (each {"G4": ..., "G16": ...} from the commit) with the smallest sum of squared log
    errors, over the sizes that have runs. A censored median makes no choice."""
    sizes = sorted(g for g in take_off if g != base)
    got = bounded(take_off, sizes, base, horizon)
    obs = got if got is not None else [None] * len(sizes)
    preds = {n: (None if f is None else [f[f"{key}{g}"] for g in sizes]) for n, f in forms.items()}
    return {
        key: sizes,
        "observed": obs,
        "intervals": ratio_intervals(take_off, sizes, base, f"v3/b1/{key}"),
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


RARITY_SGD = {"b_sgd_k1": 0, "b_sgd_g8": 2, "b_sgd_k4": 3}  # cell -> its place among family A's levels


def rarity_sgd(took: Mapping, forms: Mapping, horizon: Mapping, sgd_cells: Mapping) -> dict:
    """Which law of rarity plain SGD's take-off follows (round 12): T(k_1)/T(k_4) and T(k_3)/T(k_4) at N = 256 against
    D2c's forms at those levels (the logarithm, the root, the linear and flat forms, and the count and the exposure
    law as one class, 1/p). A censored k_1 is a lower bound at its own horizon. forecast: the same two ratios of the
    replay's times with the push growing, reported beside the laws and not one of them."""
    from evidence.clock import CLASSES

    *rarer, base = RARITY_SGD
    got = bounded(took, rarer, base, horizon)
    seen = got if got is not None else [None, None]
    laws = {f: [v[RARITY_SGD[c]] for c in rarer] if v is not None else None for f, v in forms.items()}
    times = {c: (sgd_cells.get(c) or {}).get("feedback") for c in RARITY_SGD}
    timed = all(isinstance(t, float) for t in times.values())
    return {
        "observed": seen,
        "laws": laws,
        **nearest(seen, laws, CLASSES),
        "forecast": [times[c] / times[base] for c in rarer] if timed else None,
    }


SGD_KINDS = ("frozen", "feedback", "feedback_shared")  # velocity.forecasts' sgd_cells
CALIBRATION_SPREAD = 2.0  # a slope is read only if the forecasts differ by at least this factor


def calibration(
    forecast: Mapping[str, float | str | None],
    took: Mapping[str, Mapping[int, float]],
    draws: int = 2000,
    seed: int = 20261215,
) -> dict | None:
    """Forecast times against observed ones over cells whose times differ (round 12): log(observed seed median) =
    intercept + slope * log(forecast), least squares. A right forecast with no fitted constant has slope 1 and lies on
    the line observed = forecast, so "factor", exp of the mean log error, is read beside the slope (the intercept
    itself is at a forecast of one update, far outside the cells). 95% intervals over draws of each cell's seeds.
    within_1.5 and median_factor over the timed cells; "met": calibration_met, None if the
    forecasts spread too little for a slope. A cell with no time forecast, or whose median is censored, is
    left out and named: "stalls" where both agree it never takes off, else "missed". None under three timed cells."""
    cells = {c: v for c, v in forecast.items() if v is not None and took.get(c)}
    timed, stalls, missed = [], [], []
    for c, v in cells.items():
        seen = median(took[c].values())
        if isinstance(v, str) or not math.isfinite(seen):
            (stalls if isinstance(v, str) and not math.isfinite(seen) else missed).append(c)
        elif seen > 0:
            timed.append(c)
    if len(timed) < 3:
        return None
    x = np.log([cells[c] for c in timed])
    wide = float(np.exp(x.max() - x.min())) >= CALIBRATION_SPREAD

    def fit(y: np.ndarray) -> tuple[float, float]:
        return (float(np.polyfit(x, y, 1)[0]) if wide else math.nan), float(np.exp(np.mean(y - x)))

    y = np.log([median(took[c].values()) for c in timed])
    rng = np.random.default_rng(seed)
    values = [np.array(list(took[c].values()), dtype=float) for c in timed]
    reps = []
    for _ in range(draws):
        m = np.array([np.median(rng.choice(v, len(v))) for v in values])
        if np.isfinite(m).all() and (m > 0).all():
            reps.append(fit(np.log(m)))
    slope, factor = fit(y)
    low, high = np.quantile(np.array(reps), [0.025, 0.975], axis=0) if reps else ([math.nan] * 2, [math.nan] * 2)
    err = np.abs(y - x)
    return {
        "cells": {c: {"forecast": cells[c], "observed": float(math.exp(v))} for c, v in zip(timed, y, strict=True)},
        "stalls": stalls,
        "missed": missed,
        "spread": float(np.exp(x.max() - x.min())),
        "slope": slope if wide else None,
        "slope_interval": [float(low[0]), float(high[0])] if wide else None,
        "factor": factor,
        "factor_interval": [float(low[1]), float(high[1])],
        "median_factor": float(np.exp(np.median(err))),
        "rms": float(np.sqrt(np.mean(err**2))),  # of the log error: what the forecast and its rivals are compared on
        "within_1.5": float(np.mean(err <= math.log(1.5))),
        "met": calibration_met(slope, err, len(missed)) if wide else None,
    }


# round 13: the calibration as the criterion "when", its bars fixed on simulated power before the lock
SLOPE_BAR, TYPICAL_BAR, WORST_BAR = (0.67, 1.5), 1.5, 2.0


def calibration_met(slope: float, err: np.ndarray, missed: int) -> bool:
    """Met if the slope lies in SLOPE_BAR, the median factor between observed and forecast over all cells is at most
    TYPICAL_BAR, and all cells but one at most lie within WORST_BAR. err: the timed cells' |log error|; a missed cell
    (one side a time, the other none) counts as infinitely far."""
    e = np.sort(np.concatenate([err, np.full(missed, np.inf)]))
    low, high = SLOPE_BAR
    return bool(low <= slope <= high and np.median(e) <= math.log(TYPICAL_BAR) and e[-2] <= math.log(WORST_BAR))


def when_call(b_out: Mapping, which: str | None) -> bool | None:
    """What the call "when" reads (round 13): the calibration over the SGD cells, of the kind the predictions were made
    with, where its forecasts spread enough for a slope; else (the replication settings) the N cells within 1.5."""
    kind = {"absolute_feedback_shared": "feedback_shared"}.get(which or "", "feedback")
    met = ((b_out.get("calibration") or {}).get(kind) or {}).get("met")
    return met if met is not None else (b_out.get("absolute_sgd") or {}).get("met")


def calibration_chance(
    forecast: Mapping[str, float],
    true: Mapping[str, float],
    seeds: Mapping[str, int],
    horizons: Mapping[str, float],
    sd: float = 0.3,
    common: float = 0.15,
    own: float = 0.15,
    sims: int = 4000,
    seed: int = 20261215,
) -> float:
    """The chance that the calibration is met when the cells' median take-offs are `true` (a form's times) and the
    forecasts are `forecast`, each run log-normal with log-SD sd and censored past its cell's horizon; common and own:
    the log-SDs of the forecast's own error, one draw for every cell and one for each."""
    rng = np.random.default_rng(seed)
    cells = [c for c, v in forecast.items() if isinstance(v, (int, float)) and c in true]
    at, ok = np.array([float(forecast[c]) for c in cells]), 0
    for _ in range(sims):
        x = np.log(at) + rng.normal(0, common) + rng.normal(0, own, len(cells))
        y = np.array([np.median(math.log(true[c]) + rng.normal(0, sd, seeds[c])) for c in cells])
        late = y > np.log([horizons[c] for c in cells])
        if len(cells) - late.sum() < 3:
            continue
        slope = float(np.polyfit(x[~late], y[~late], 1)[0])
        ok += calibration_met(slope, np.abs(y - x)[~late], int(late.sum()))
    return ok / sims


PROMPT_DRAWS = 2000  # bootstrap draws over the prompts


DIRECTION_BAR = 0.8  # DEV_FORECAST: the first push's direction against who ever flips, area under the ROC curve


def direction(
    speeds: Mapping[str, float], gaps: Mapping[str, float], per_seed: Sequence[Mapping[str, float]], horizon: float
) -> dict | None:
    """Does a prompt's first push say whether it ever flips? speeds: the measured first-order speed of each prompt's
    margin at the start; gaps: its starting gap; per_seed: each seed's first_paid. Over the prompts unpaid at the start
    in every seed, "flipped" if the seeds' median first paid update is within horizon. "rising" and "backwards": the
    share flipped among prompts whose speed is above 0, and the others; "auc": the chance that a flipped prompt's speed
    is above an unflipped one's (ties count half); "auc_gap" the same for the smaller gap. "met": auc at least
    DIRECTION_BAR and above auc_gap. None if every prompt flipped, or none, or all move one way."""
    keys = sorted(k for k in speeds if all(u.get(k, math.inf) > 0 for u in per_seed))
    if not keys or not per_seed:
        return None
    flipped = np.array([np.median([u.get(k, math.inf) for u in per_seed]) <= horizon for k in keys])
    v, near = np.array([speeds[k] for k in keys]), -np.array([gaps[k] for k in keys])
    up = v > 0
    if flipped.all() or not flipped.any() or up.all() or not up.any():
        return None

    def auc(x: np.ndarray) -> float:
        d = x[flipped][:, None] - x[~flipped][None]
        return float(((d > 0) + 0.5 * (d == 0)).mean())

    a, b = auc(v), auc(near)
    return {
        "prompts": len(keys),
        "rising": float(flipped[up].mean()),
        "backwards": float(flipped[~up].mean()),
        "auc": a,
        "auc_gap": b,
        "met": a >= DIRECTION_BAR and a > b,
    }


def who_flips(
    scores: Mapping[str, Mapping[str, float]],
    per_seed: Sequence[Mapping[str, float]],
    horizon: float,
    seed: int = 20261215,
) -> dict | None:
    """Who ever flips, by several scores read before training (higher: likelier to flip). Over the prompts every score
    covers that are unpaid at the start in every seed; flipped: the seeds' median first paid update is within
    horizon. Per score the area under the ROC curve (ties half); "over": the first score's area less each rival's, with
    its 95% interval over bootstrap draws of the prompts. "ceiling": one seed's flips against the median of the others'
    times, on average: what another run of the same training would tell. None if every prompt flipped, or none."""
    keys = sorted(
        k for k in set.intersection(*(set(s) for s in scores.values())) if all(u.get(k, math.inf) > 0 for u in per_seed)
    )
    if not keys or not per_seed:
        return None
    seen = np.array([[u.get(k, math.inf) for k in keys] for u in per_seed])

    def auc(x: np.ndarray, y: np.ndarray) -> float | None:
        if y.all() or not y.any():
            return None
        a, b = x[y][:, None], x[~y][None]
        return float(((a > b) + 0.5 * (a == b)).mean())

    flipped = np.median(seen, 0) <= horizon
    if flipped.all() or not flipped.any():
        return None
    by = {name: np.array([s[k] for k in keys], dtype=float) for name, s in scores.items()}
    got = {name: auc(x, flipped) for name, x in by.items()}
    rng, first = np.random.default_rng(seed), next(iter(by))
    draws = [rng.integers(0, len(keys), len(keys)) for _ in range(PROMPT_DRAWS)]
    draws = [d for d in draws if 0 < flipped[d].sum() < len(d)]
    base, over = [auc(by[first][d], flipped[d]) for d in draws], {}
    for name in list(by)[1:]:
        diff = [a - auc(by[name][d], flipped[d]) for a, d in zip(base, draws, strict=True)]
        low, high = np.quantile(diff, [0.025, 0.975])
        over[name] = {"difference": got[first] - got[name], "interval": [float(low), float(high)]}
    again = [auc(-np.median(np.delete(seen, i, 0), 0), seen[i] <= horizon) for i in range(len(seen)) if len(seen) > 1]
    again = [a for a in again if a is not None]
    return {
        "prompts": len(keys),
        "flipped": float(flipped.mean()),
        "auc": got,
        "over": over,
        "ceiling": float(np.mean(again)) if again else None,
    }


def prompt_times(
    forecast: Mapping,
    per_seed: Sequence[Mapping[str, float]],
    horizon: float,
    seed: int = 20261215,
    evals: Sequence[int] | None = None,
):
    """The take-off forecast prompt by prompt (round 12): velocity.item_take_off's crossing gap_i/v_i against the seed
    median of the first evaluation at which the prompt's greedy quote is paid (first_paid; inf if never), over the
    prompts unpaid at the start in every seed (first_paid 0 leaves a prompt out). Two orderings that need no replay
    are read beside it: the starting gap alone, and the starting paid share (its log-odds, the less likely later).
    Per ordering: Spearman's rank correlation with the observed time, every never-paid prompt tied last. "over_gap"
    and "over_start": the forecast's correlation less the rival's, with its 95% interval over bootstrap draws of the
    prompts; "met" if over_gap's interval lies above 0. For the prompts both forecast and observed inside the horizon:
    the median factor between the two and the share within 1.5; "agree": the share of all prompts whose crossing
    inside the horizon, or not, is as forecast. "curve": the whole curve of the share paid so far (paid_curve). None
    with under 10 prompts."""
    from evidence.untrained import spearman

    keys = sorted(k for k in forecast["items"] if all(u.get(k, math.inf) > 0 for u in per_seed))
    if len(keys) < 10 or not per_seed:
        return None
    seen = np.array([np.median([u.get(k, math.inf) for u in per_seed]) for k in keys])
    want = np.array([math.inf if forecast["items"][k] is None else forecast["items"][k] for k in keys])
    by = {"forecast": want, "gap": np.array([forecast["gaps"][k] for k in keys])}
    if forecast.get("start"):
        by["start"] = -np.array([forecast["start"][k] for k in keys])
    out: dict = {"prompts": len(keys), "seeds": len(per_seed), "rho": {f: spearman(x, seen) for f, x in by.items()}}
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(keys), len(keys)) for _ in range(PROMPT_DRAWS)]
    reps = {f: [spearman(x[d], seen[d]) for d in draws] for f, x in by.items()}
    for rival in ("gap", "start"):
        if rival not in by or None in (out["rho"]["forecast"], out["rho"][rival]):
            continue
        diff = [a - b for a, b in zip(reps["forecast"], reps[rival], strict=True) if None not in (a, b)]
        low, high = np.quantile(diff, [0.025, 0.975])
        out[f"over_{rival}"] = {
            "difference": out["rho"]["forecast"] - out["rho"][rival],
            "interval": [float(low), float(high)],
        }
    out["met"] = out["over_gap"]["interval"][0] > 0 if "over_gap" in out else None
    both = (want <= horizon) & (seen <= horizon)
    err = np.abs(np.log(seen[both] / want[both]))
    out["timed"] = int(both.sum())
    out["median_factor"] = float(np.exp(np.median(err))) if both.any() else None
    out["within_1.5"] = float(np.mean(err <= math.log(1.5))) if both.any() else None
    out["agree"] = float(np.mean((want <= horizon) == (seen <= horizon)))
    out["stall"] = stall_test(want, by["gap"], seen, horizon, draws)
    each = np.array([[u.get(k, math.inf) for k in keys] for u in per_seed])
    out["curve"] = paid_curve(want, each, horizon)
    out["clock"] = clock_factor(want, each, evals) if evals else None  # evals: the runs' evaluation updates
    return out


STALL_LEAST = 10  # the stall test needs this many prompts that flipped, and this many that did not


def stall_test(
    want: np.ndarray, gap: np.ndarray, seen: np.ndarray, horizon: float, draws: Sequence[np.ndarray]
) -> dict | None:
    """Will it ever move (round 13)? The prompts forecast not to be paid by the run's last update (want past the
    horizon, or inf) against those that were not (the seed median of the first paid evaluation). "precision": of the
    prompts forecast to stall, the share that did; "recall": of those that stalled, the share forecast to; "youden":
    recall less the share of the prompts that flipped but were forecast to stall, 0 for a forecast that knows nothing,
    with its 95% interval over bootstrap draws of the prompts; "met" if the interval lies above 0. "auc": the chance
    that a prompt that stalled is ordered after one that flipped, by the forecast and by the gap alone (the gap gives
    an order but no update, so it cannot say which prompts stall). None under STALL_LEAST of either kind."""
    said, did = want > horizon, seen > horizon
    if min(did.sum(), (~did).sum()) < STALL_LEAST:
        return None

    def youden(a: np.ndarray, b: np.ndarray) -> float:
        return float(a[b].mean() - a[~b].mean()) if b.any() and not b.all() else math.nan

    def auc(x: np.ndarray) -> float:
        a, b = x[did][:, None], x[~did][None]
        return float(np.mean((a > b) + 0.5 * (a == b)))

    reps = [youden(said[d], did[d]) for d in draws]
    low, high = np.nanquantile(reps, [0.025, 0.975])
    return {
        "forecast": int(said.sum()),
        "observed": int(did.sum()),
        "both": int((said & did).sum()),
        "precision": float(did[said].mean()) if said.any() else None,
        "recall": float(said[did].mean()),
        "youden": youden(said, did),
        "interval": [float(low), float(high)],
        "met": bool(low > 0),
        "auc": {"forecast": auc(want), "gap": auc(gap)},
    }


CLOCK_BAR, CLOCK_WINDOW = 1.5, (4.0, 100.0)


def clock_factor(want: np.ndarray, seen: np.ndarray, evals: Sequence[int]) -> dict | None:
    """The forecast's clock (round 13): the median over prompts of log(observed flip / forecast flip), as a factor; 1 if
    the clock is right, 2 if the prompts flip twice as late as forecast. The prompts are chosen by their forecast alone,
    inside CLOCK_WINDOW, so one that never flipped counts as infinitely late instead of being left out. want: each
    prompt's forecast; seen: seeds by prompts, the first evaluation at which it was paid (inf if never), read as the
    geometric middle of the interval since the evaluation before (from 1 if that is 0). None under 10 prompts."""
    use = (want >= CLOCK_WINDOW[0]) & (want <= CLOCK_WINDOW[1])
    if use.sum() < 10:
        return None
    steps = sorted(evals)
    middle = {b: math.sqrt(max(a, 1) * b) for a, b in itertools.pairwise(steps)} | {steps[0]: 1.0, math.inf: math.inf}
    mid = np.array([[middle[t] for t in row] for row in seen[:, use]])
    log = float(np.median(np.log(np.median(mid, axis=0) / want[use])))
    return {"prompts": int(use.sum()), "factor": math.exp(log), "log": log}


def clock_met(cells: Sequence[dict | None]) -> dict | None:
    """The timing criterion over the cells of one forecast (under SGD, N = 64 and 256 share theirs): the geometric mean
    of their clock factors within CLOCK_BAR either way. None if a cell has none."""
    if not cells or any(c is None for c in cells):
        return None
    log = float(np.mean([c["log"] for c in cells]))
    return {"factor": math.exp(log), "met": abs(log) <= math.log(CLOCK_BAR)}


CURVE_BAR = 0.15  # the largest vertical distance between the forecast and the observed share of prompts flipped


def paid_curve(want: np.ndarray, seen: np.ndarray, horizon: float) -> dict:
    """The take-off as a curve, not one update: the share of the prompts paid so far, as forecast (want: each prompt's
    crossing) and as observed (seen: seeds by prompts, the first paid evaluation; the seeds' mean share). "met":
    the distance is at most CURVE_BAR (round 13: the curve is judged, since the median can lie on a flat stretch of it).
    "quartiles": the update at which a quarter, half and three quarters are paid, forecast and observed
    (None past the horizon). "distance": the largest vertical distance between the two curves over the evaluations at
    which a prompt was first paid, and the horizon; "at": where."""
    late = np.where(seen <= horizon, seen, np.inf)
    times = np.unique(np.append(late[np.isfinite(late)], horizon))
    gap = np.array([np.mean(want <= t) - np.mean(late <= t) for t in times])

    def reach(x: np.ndarray, share: float) -> float | None:
        at = float(np.sort(x)[math.ceil(share * len(x) - 1e-9) - 1])
        return at if at <= horizon else None

    far = float(np.max(np.abs(gap)))
    return {
        "met": far <= CURVE_BAR,
        "quartiles": {str(q): [reach(want, q), reach(late.ravel(), q)] for q in (0.25, 0.5, 0.75)},
        "distance": far,
        "at": float(times[int(np.argmax(np.abs(gap)))]),
    }


CURVE_WORST = 0.25  # the main study: every cell but one lies at most this far from its forecast curve


def curves_met(cells: Mapping[str, Mapping | None]) -> dict | None:
    """The main study's "when" over one setting's SGD cells (a draft), from what the pilot is judged on. cells: per
    cell {"distance": paid_curve's, "log": clock_factor's, or None where too few prompts are timed}. Met if the typical
    cell passes the pilot's marks (the median distance at most CURVE_BAR, the median |log clock factor| at most
    CLOCK_BAR's) and every cell but one at most lies within CURVE_WORST and WORST_BAR. Waits that grow across the cells
    otherwise than forecast show in the clock factors, so no slope is read apart. None with under 3 cells, or with a
    cell without a curve."""
    if len(cells) < 3 or any(c is None for c in cells.values()):
        return None
    far = np.sort([c["distance"] for c in cells.values()])
    off = np.sort([math.inf if c["log"] is None else abs(c["log"]) for c in cells.values()])
    return {
        "cells": len(cells),
        "distance": float(np.median(far)),
        "factor": math.exp(float(np.median(off))),
        "met": bool(
            np.median(far) <= CURVE_BAR
            and far[-2] <= CURVE_WORST
            and np.median(off) <= math.log(CLOCK_BAR)
            and off[-2] <= math.log(WORST_BAR)
        ),
    }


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


# -- the driver: the finished runs' folders to every criterion above ---------------------------------------------------

NAME = re.compile(  # v3hx_ and v3ll_: section 4b's replication settings' runs, whose cells are named as the first's
    r"v3(?:hx|ll)?_(?P<cell>v|a_k[1-4]|b_g(?:2|4|16)|b_n(?:64|1024)|b_sgd_g(?:2|4|8|16)|b_sgd_n(?:64|1024)"
    r"|b_sgd_n64_quarter|b_m|b_sgd_m|b_sgd_k[14]|b_lr_half|b_lr_twice|b_n64_half"
    r"|b_dither|b_sgd_dither|b_redit|b_redit_k4|b_sgd_redit|b_sgd_clip_x(?:8|32)"
    r"|c_(?:control|r1|r2|s1|s2|b4)|d_mix|o4_[a-z_]+)_s(?P<seed>\d+)"
)
B_BASE = 8  # family B's G = 8 arm is family A's k_3 cell
O4_AT = 150  # O4's update, its runs' last


def dev_f1(folder: object, a: object) -> dict[int, float]:
    """A run's dev quote F1 at each evaluation (its evals.jsonl), every evaluation of its --eval-at present once."""
    import json
    from pathlib import Path

    at: dict[int, float] = {}
    for line in (Path(folder) / "evals.jsonl").read_text().splitlines():
        e = json.loads(line) if line else {}
        if e.get("split") != "dev":
            continue
        if e["step"] in at:
            raise ValueError(f"{folder}: two dev evaluations after {e['step']} updates")
        at[e["step"]] = float(e["quote_f1"])
    if want := sorted(set(a.eval_at) - set(at)):
        raise ValueError(f"{folder}: no dev evaluation after {', '.join(map(str, want))} updates")
    return at


def started(folder: object, keys: set[str]) -> dict[int, dict[str, str]]:
    """A run's saved greedy replies begun as yes (evals/step_<step>.jsonl.gz, rows of kind "started"), by evaluation and
    item ("note<TAB>label"); every evaluation must hold every item of keys once."""
    from pathlib import Path

    from evidence.evaluate import read_lines

    out = {}
    for f in sorted((Path(folder) / "evals").glob("step_*.jsonl.gz")):
        step = int(f.name.removeprefix("step_").removesuffix(".jsonl.gz"))
        row: dict[str, str] = {}
        for kind, note, label, text in read_lines(f):
            key = f"{note}\t{label}"
            if kind != "started" or key not in keys:
                continue
            if key in row:
                raise ValueError(f"{f}: {key!r} twice")
            row[key] = text
        if missing := keys - set(row):
            raise ValueError(f"{f}: no reply begun as yes for {len(missing)} of the probe's yes items")
        out[step] = row
    return out


def paid_shares(paid: Mapping[int, Mapping[str, bool]], keys: Sequence[str]) -> dict[int, float]:
    """S at each evaluation: the share of the probe's yes items (keys) whose quote is paid; an item without a cut is
    unpaid."""
    return {s: sum(bool(row.get(k)) for k in keys) / len(keys) for s, row in sorted(paid.items())}


def take_off(shares: Mapping[int, float], s_max: float) -> float:
    """Take-off: the first time, interpolated, at which S reaches (S(0) + S_max)/2, S(0) the run's own evaluation at
    update 0 (the starting model's); inf if it never does."""
    from evidence.regime import first_time

    steps = sorted(shares)
    if not steps or steps[0] != 0:
        raise ValueError("a run's paid shares need its evaluation at update 0")
    return first_time(steps, [shares[s] for s in steps], (shares[0] + s_max) / 2 - 1e-12)  # a tie reaches it


def trap_shares(texts: Mapping[int, Mapping[str, str]], xs: Mapping[str, object], w: int) -> dict[int, float]:
    """A run's trap share at each evaluation at W = w words (regime.shares, the trap arm)."""
    from evidence.regime import shares

    items = list(xs.values())
    out = {}
    for step, row in sorted(texts.items()):
        by_item = {(x.note.id, x.label): row[key] for key, x in xs.items()}
        out[step] = shares(by_item, items, "trap", {"trap_words": w}, None, None)["share"]
    return out


def paid_seen(folder: object, upto: float) -> float | None:
    """K: the replies training paid (steps.jsonl's paid_replies) over a run's updates before its take-off; over all
    its updates if censored. None if the run did not log them."""
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines() if line]
    vals = [r["paid_replies"] for r in rows if r.get("step", -1) < upto and r.get("paid_replies") is not None]
    return float(sum(vals)) if vals else None


def paid_early(folder: object, last: int = 9) -> float | None:
    """A run's mean paid replies per update (steps.jsonl's paid_replies) over updates 0 to last."""
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines() if line]
    vals = [r["paid_replies"] for r in rows if r.get("step", -1) <= last and r.get("paid_replies") is not None]
    return float(np.mean(vals)) if vals else None


def no_mixed_share(folder: object, upto: float) -> float | None:
    """q0: the share of a run's updates before `upto` (all if censored) with no mixed group (mixed_groups 0), which
    grpo.update skips before the optimizer."""
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines() if line]
    vals = [r["mixed_groups"] == 0 for r in rows if r.get("step", -1) < upto and r.get("mixed_groups") is not None]
    return float(np.mean(vals)) if vals else None


def mixed_early(folder: object, last: int = 24) -> float | None:
    """A run's mean share of mixed groups (grpo's mixed_groups, steps.jsonl) over updates 0 to last."""
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines() if line]
    vals = [r["mixed_groups"] for r in rows if r.get("step", -1) <= last and r.get("mixed_groups") is not None]
    return float(np.mean(vals)) if vals else None


def finished(planned: object, runs: object, allowed: Sequence[str]) -> dict:
    """The run list's runs (predict.listed_runs) by cell and seed, each finished one checked (predict.checked_config);
    those not finished and those that failed (predict.not_finite) listed and left out."""
    from pathlib import Path

    from evidence import predict

    cells: dict[str, dict[int, tuple[Path, object]]] = {}
    missing, failed = [], []
    for name, a in predict.listed_runs(Path(planned)):
        m = NAME.fullmatch(name)
        if m is None:
            raise ValueError(f"{name}: not a run name of protocol v3")
        if int(m["seed"]) != a.seed:
            raise ValueError(f"{name}: named seed {m['seed']}, run with seed {a.seed}")
        folder = Path(runs) / name
        if not (folder / "done").exists():
            missing.append(name)
            continue
        if predict.not_finite(folder):
            failed.append(name)
            continue
        predict.checked_config(folder, a, allowed)
        cells.setdefault(m["cell"], {})[a.seed] = (folder, a)
    return {"cells": cells, "not_finished": missing, "failed": failed}


def checked_shares(folder: object, a: object, xs: Mapping, k: int, L: int, cuts: dict) -> dict[int, float]:
    """A topk run's paid share S at each evaluation at level k, its saved replies checked first: one per probe yes item
    at each evaluation (started), and the evaluations those of its --eval-at."""
    got = started(folder, set(xs))
    if sorted(got) != sorted(a.eval_at):
        raise ValueError(f"{folder}: saved replies at {sorted(got)}, not at its --eval-at {sorted(a.eval_at)}")
    return paid_shares(paid_by_step(folder, xs, k, L, cuts), sorted(xs))


def checked_take_off(folder: object, a: object, xs: Mapping, k: int, L: int, s_max: float, cuts: dict) -> float:
    """A topk run's take-off at level k (checked_shares, take_off)."""
    return take_off(checked_shares(folder, a, xs, k, L, cuts), s_max)


ONSET_RISE, ONSET_HOLD = 0.05, 2  # Lyu et al.'s event: a rise of .05 over update 0 at two evaluations in a row


def onset(shares: Mapping[int, float], rise: float = ONSET_RISE, hold: int = ONSET_HOLD) -> float:
    """The second outcome, Lyu et al.'s onset: the first evaluation at which S exceeds S(0) by at least `rise`, there
    and at the next hold - 1 evaluations; inf if never."""
    steps = sorted(shares)
    up = [shares[t] >= shares[steps[0]] + rise - 1e-12 for t in steps]
    return next((float(steps[i]) for i in range(len(steps) - hold + 1) if all(up[i : i + hold])), math.inf)


SLOPE_FACTOR, SLOPE_SD, SLOPE_SIMS = 1.5, 0.3, 2000  # D2d's tolerance, and its chance table's log-SD and draws


def bin_slope(gap_bins: Sequence[float], time_bins: Sequence[float]) -> float | None:
    """The least-squares slope of the bins' median times on their median gaps, over the bins with a finite time (at
    least 3); None otherwise. Through bin medians, an item censored in a bin whose median is finite does not bias it."""
    pts = [(g, t) for g, t in zip(gap_bins, time_bins, strict=True) if math.isfinite(t)]
    if len(pts) < 3 or len({g for g, _ in pts}) < 2:
        return None
    g, t = np.array(pts).T
    return float(np.polyfit(g, t, 1)[0])


def d2d(
    u: Mapping[int, Mapping[int, Mapping[str, float]]],
    gaps: Mapping[int, Mapping[str, float]],
    times: Mapping[int, Mapping[str, float]],
    c: float | None,
    horizon: float = HORIZON,
) -> dict:
    """D2d, the per-item clock: per level, the test items in A4c's bins by gap; the observed slope of the bins' seed
    median U on their median gaps (bin_slope), against the log clock's per-item slope from the commit's per-item times
    on the same bins, in updates at c (c_dial: family A's own updates per unit, so D2d tests the per-item shape and
    rate, not the constant). Met if every level's slope is within SLOPE_FACTOR of its prediction. Its chance under the
    clock (per-run and per-item log-SD SLOPE_SD) and under items that flip together (each at the level's median
    predicted time) is simulated on the same items."""
    if c is None or not 0 < c < math.inf:
        return {"met": None, "levels": {}, "c": c}
    rng = np.random.default_rng(20261214)
    levels: dict = {}
    for k in sorted(u):
        test = sorted({i for s in u[k] for i in u[k][s]}, key=lambda i: (gaps[k][i], i))
        if len(test) < 2 * BINS:
            levels[k] = {"observed": None, "predicted": None, "within": False}
            continue
        g_bins = bin_medians({i: gaps[k][i] for i in test}, {i: gaps[k][i] for i in test})
        per_seed = [bin_medians(gaps[k], u[k][s]) for s in sorted(u[k])]
        obs = (
            None
            if any(m is None for m in per_seed)
            else bin_slope(g_bins, [median([m[b] for m in per_seed]) for b in range(BINS)])
        )
        t = np.array([c * times[k][i] for i in test])
        pred = bin_slope(g_bins, bin_medians({i: gaps[k][i] for i in test}, dict(zip(test, t, strict=True))))
        within = (
            obs is not None
            and pred is not None
            and obs > 0
            and pred > 0
            and abs(math.log(obs / pred)) <= math.log(SLOPE_FACTOR)
        )
        levels[k] = {"observed": obs, "predicted": pred, "within": within, "_t": t, "_test": test, "_g": g_bins}
    chances = {}
    for truth in ("clock", "together"):
        hits = 0
        for _ in range(SLOPE_SIMS):
            ok = True
            for k, v in levels.items():
                if v.get("predicted") is None:
                    ok = False
                    break
                base = v["_t"] if truth == "clock" else np.full(len(v["_t"]), float(np.median(v["_t"])))
                seeds = len(u[k])
                draw = base[None, :] * np.exp(
                    rng.normal(0, SLOPE_SD, (seeds, 1)) + rng.normal(0, SLOPE_SD, (seeds, len(base)))
                )
                draw = np.where(draw > horizon, np.inf, draw)
                bins = np.median([[median(part) for part in np.array_split(row, BINS)] for row in draw], axis=0)
                sl = bin_slope(v["_g"], list(bins))
                if sl is None or sl <= 0 or abs(math.log(sl / v["predicted"])) > math.log(SLOPE_FACTOR):
                    ok = False
                    break
            hits += ok
        chances[truth] = hits / SLOPE_SIMS
    for v in levels.values():
        for key in ("_t", "_test", "_g"):
            v.pop(key, None)
    return {"met": all(v["within"] for v in levels.values()), "levels": levels, "c": c, "chances": chances}


STALLED = {"chosen": None, "description": True, "reading": "no take-off, as the replay forecast"}


def replay_stall(final_row: Mapping | None, take_off: Mapping) -> bool:
    """Round 9: the choice's replay forecast no take-off ("velocity not positive") and one of its cells is censored in
    most of its seeds. The choice is then a description: no form can explain a stall the replay forecast."""
    if not final_row or final_row.get("why") != "velocity not positive":
        return False
    return any(
        2 * sum(not math.isfinite(v) for v in seeds.values()) > len(seeds) for seeds in take_off.values() if seeds
    )


READINGS = {  # round 9: what each new choice's outcome says, fixed before the runs
    "BD": {
        "exposure": "AdamW's take-off does not move when the update noise grows at fixed exposure",
        "credited_reply": "AdamW's take-off counts only the replies whose advantage is kept (reply-level credited "
        "exposure)",
        "credited_count": "AdamW's take-off counts the groups still credited (the count's credited exposure)",
        "replay": "AdamW is slowed by the noise its normalizer feels, by what the replayed steps say",
    },
    "BD_sgd": {
        "mean_step": "SGD's take-off does not move when the noise grows at a fixed mean step (exposure forecasts the "
        "same)",
        "credited_reply": "SGD's take-off counts only the replies whose advantage is kept (reply-level credited "
        "exposure)",
        "credited_count": "SGD's take-off counts the groups still credited (the count's credited exposure)",
        "replay": "SGD is delayed by the noise's drag, by what the replayed steps say",
    },
    "BR": {
        "exposure": "ReDit's reward noise leaves AdamW's take-off where it was",
        "credited_reply": "ReDit's reward noise speeds AdamW up by crediting the replies of groups that were all paid",
        "credited_count": "ReDit's reward noise speeds AdamW up by crediting the groups that were all paid",
        "replay": "ReDit's reward noise moves AdamW's take-off by what the replayed steps say",
    },
    "BR_sgd": {
        "mean_step": "ReDit's reward noise leaves SGD's take-off where it was (its mean step is unchanged)",
        "credited_reply": "ReDit's reward noise speeds SGD up by crediting the replies of groups that were all paid",
        "credited_count": "ReDit's reward noise speeds SGD up by crediting the groups that were all paid",
        "replay": "ReDit's reward noise moves SGD's take-off by what the replayed steps say",
    },
    "BR4": {  # round 10: the ReDit contrast at k_4, the least rare level
        "exposure": "at k_4 ReDit's reward noise leaves AdamW's take-off where it was",
        "credited_reply": "at k_4 ReDit's reward noise speeds AdamW up by crediting the replies of all-paid groups",
        "credited_count": "at k_4 ReDit's reward noise speeds AdamW up by crediting the groups that were all paid",
        "replay": "at k_4 ReDit's reward noise moves AdamW's take-off by what the replayed steps say",
    },
    "BJ": {  # round 10: AdamW's dither read jointly with the batch
        "replay": "AdamW's N = 64 and dithered runs are slowed as the replays say: its normalizer feels the noise",
        "exposure": "AdamW's N = 64 is slower by its exposure and the dithered run is not (reply-level exposure)",
        "credited_reply": "AdamW's N = 64 and dithered runs are both slower by what reply-level credited counts",
        "credited_count": "AdamW's N = 64 is slower by its exposure and the dithered run by the groups still credited",
    },
    "BX_sgd": {
        "replay": "under SGD the dithered run is delayed as N = 64 is, as the replays say: a drag at fixed exposure",
        "exposure": "under SGD N = 64 is slower by its exposure and the dithered run is not (reply-level exposure)",
        "credited_reply": "under SGD both are slower by what credited exposure counts",
        "credited_count": "under SGD N = 64 is slower by its exposure, the dithered run by the groups still credited",
    },
    "BX": {
        "skip": "AdamW's N = 64 is slower than the dithered run by its skipped updates alone",
        "exposure": "AdamW's N = 64 is slower than the dithered run by its exposure (reply-level exposure)",
        "credited_reply": "AdamW's two cells take off together, as reply-level credited exposure says",
        "credited_count": "AdamW's two cells differ as the count's credited exposure says",
        "replay": "AdamW's two cells differ as the replays say",
    },
    "BC": {
        "flat": "the clipped step's take-off does not move with N",
        "root": "a normalized step lets the batch enter through its noise, towards a root; it does not bring the count",
        "count": "the clipped step follows N·p, which the noise account does not forecast",
        "replay": "the clipped step follows N as its replayed steps say",
    },
}


def clipped_share(folder: object, upto: float, clip: float = 1.0) -> float | None:
    """The share of a run's updates up to `upto` (its take-off; all if censored) whose gradient norm was clipped."""
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in (Path(folder) / "steps.jsonl").read_text().splitlines() if line]
    norms = [r["grad_norm"] for r in rows if r.get("step", 0) <= upto and r.get("grad_norm")]
    return float(np.mean([n > clip for n in norms])) if norms else None


CALLS = {  # section 1's three calls, each on its own evidence
    "N": {
        "supported": "at a fixed rate, the replies per update do not set the take-off as exposure would: SGD ignores "
        "them, and AdamW feels them less steeply than N·p (flat, a root, or as its replay says)",
        "supported_reworded": "at a fixed rate the batch does not enter SGD's mean step; its noise delays take-off by "
        "what the replayed steps say, and AdamW feels the batch less steeply than N·p",
        "adamw_exposure_reworded": "AdamW follows N·p (the count); under SGD the batch's noise delays take-off by what "
        "the replayed steps say",
        "adamw_exposure": "AdamW follows N·p (the count), SGD does not",
        "adamw_exposure_only": "AdamW follows N·p (the count); the SGD arm makes no call",
        "sgd_exposure": "the take-off follows N·p even under plain SGD: refuted",
        "sgd_root": "plain SGD feels N through a root: not predicted by the mean step (a time that counts only the "
        "updates holding a rewarded reply would look like this)",
        "sgd_coincident": "the count's form and SGD's replayed form coincide over the batches run: no call "
        "between them",
        "supported_no_split": "SGD ignores the replies per update and AdamW feels them less steeply than N·p, but "
        "AdamW's own forecast is within 1.25 of flat: these batches cannot tell the two optimizers apart",
        "adamw_only": "AdamW does not follow N·p; the SGD arm makes no call",
        "adamw_steep": "AdamW's chosen form is at least as steep in N as N·p at N = 64: AdamW does not feel the batch "
        "less steeply than the count; SGD ignores the batch",
        "adamw_steep_reworded": "AdamW's chosen form is at least as steep in N as N·p at N = 64; under SGD the batch's "
        "noise delays take-off by what the replayed steps say",
        "adamw_steep_only": "AdamW's chosen form is at least as steep in N as N·p at N = 64; the SGD arm makes no call",
        "no_call": "no call (BN made no choice)",
    },
    "G": {
        "optimizer_cancels": "AdamW cancels the group size and plain SGD does not: the optimizer decides",
        "noise_optimizer": "AdamW's response to the group size is set by its measured noise, not by the clock's G "
        "factor, and plain SGD follows the clock: the optimizer decides",
        "noise_sgd_uninformative": "AdamW's response to the group size is set by its measured noise; the SGD arm makes "
        "no call or reads otherwise",
        "g_does_not_matter": "the group size matters under neither optimizer",
        "sgd_uninformative": "AdamW flat in G; the SGD arm makes no call or reads the count",
        "adamw_scales": "AdamW does not cancel the group size",
        "count": "the group size follows the count",
        "no_call": "no call (B1 made no choice)",
    },
    "dial": {
        "clock": "the take-off follows the clock across sparsity (log, root, or log with its noise factor)",
        "ratios_off": "the clock's class is nearest, but the ratios are not within 1.5",
        "steep": "p enters steeply, about 1/p (the count's and the exposure law's shape on the dial)",
        "linear": "the linear form",
        "flat": "no dependence on sparsity",
        "description": "the corrected clock is within 1.5 of an N·p law at the rarest level: the dial is a description",
        "no_call": "no call (D2c made no choice)",
    },
    "when": {  # round 11: the third headline call; the dial is a criterion since
        "on_time": "SGD's take-offs come when the starting model forecasts, with no fitted constant (each batch's "
        "within 1.5)",
        "missed": "SGD's take-offs do not all come within 1.5 of the forecast",
        "no_call": "no call (a batch's forecast or runs are missing)",
    },
}


def calls(
    d2a_met: bool | None,
    d2c: str | None,
    d2b_met: bool | None,
    b1_form: str | None,
    b1_sgd: str | None,
    bn_form: str | None,
    bn_sgd: str | None,
    g_cancels: bool | None = None,
    dial_near_np: bool | None = None,
    d2b_description: bool | None = None,
    r0_sgd: str | None = None,
    bn_steep: bool = False,
    sgd_coincides: bool = False,
    adamw_flat: bool = False,
    when_met: bool | None = None,
) -> dict:
    """Section 1's three calls, each read on its own evidence: N (BN, BN-SGD) is the headline; G (B1, B1-SGD); the
    dial (D2a, D2c; "on time" if D2b is met as well). Round 6: B1's noise form reads "cancels" only if g_cancels
    (noise_scale: both ratios within 1.25 of 1); the dial is a description if dial_near_np; "on time" is not read if
    d2b_description (D2b's target lacks the noise factor that the corrected clock carries). Since the code check:
    bn_steep (BN chose a replay at least as steep as the count at N = 64) gives its own row; r0_sgd is R0's outcome
    under SGD, and BN-SGD cannot choose its replay when R0 passed (the pooled ρ then merges into flat). Round 11:
    sgd_coincides, SGD's replayed form lies within 1.25 of the count at every batch that ran (one N cell cut), so
    neither is called over the other; adamw_flat, AdamW's own N forecast is within 1.25 of flat, so "supported" shows
    no split; "when", SGD's absolute times (absolute_sgd's met), is a call, and the dial is read as a criterion."""
    from evidence.clock import SUBLINEAR

    if b1_form == "replay":  # round 8: AdamW's replayed G ratios, read as its measured response (not a cancellation:
        b1_form, g_cancels = "noise", False  # a replay within 1.25 of flat confirms "flat" instead)
    if b1_sgd == "replay":  # SGD's replayed G ratios: the clock's G factor as the replayed steps measure it
        b1_sgd = "clock"
    if bn_form is None:
        n = "no_call"
    elif sgd_coincides and bn_sgd in ("count", "replay"):
        n = "sgd_coincident"
    elif bn_sgd == "count":
        n = "sgd_exposure"
    elif bn_sgd == "root":
        n = "sgd_root"
    elif bn_sgd == "replay" and r0_sgd == "passed":
        raise ValueError("BN-SGD chose its replay form though R0 passed under SGD (it merges into flat then)")
    elif bn_steep:  # round 9: whatever BN chose, if as steep as the count at N = 64; split by BN-SGD's reading
        n = {"flat": "adamw_steep", "replay": "adamw_steep_reworded"}.get(bn_sgd, "adamw_steep_only")
    elif bn_sgd == "replay":  # BN-SGD chose its replay form: the claim as reworded before the runs
        n = "adamw_exposure_reworded" if bn_form == "count" else "supported_reworded"
    elif bn_form == "count":
        n = "adamw_exposure" if bn_sgd == "flat" else "adamw_exposure_only"
    else:
        n = ("supported_no_split" if adamw_flat else "supported") if bn_sgd == "flat" else "adamw_only"
    if b1_form is None:
        g = "no_call"
    elif b1_form == "noise" and g_cancels is False:  # the noise form far from 1: not a cancellation
        g = "noise_optimizer" if b1_sgd == "clock" else "noise_sgd_uninformative"
    elif b1_form in ("flat", "noise"):  # the noise form: AdamW's normalization with its measured noise across G
        g = {"clock": "optimizer_cancels", "flat": "g_does_not_matter"}.get(b1_sgd, "sgd_uninformative")
    else:
        g = "adamw_scales" if b1_form == "clock" else "count"
    if d2c is None:
        d = "no_call"
    elif dial_near_np:
        d = "description"
    elif d2c in SUBLINEAR:
        d = "clock" if d2a_met else "ratios_off"
    else:
        d = {"np": "steep"}.get(d2c, d2c)
    w = "no_call" if when_met is None else "on_time" if when_met else "missed"
    return {
        "N": {"row": n, "called": CALLS["N"][n], "inputs": [bn_form, bn_sgd]},
        "G": {"row": g, "called": CALLS["G"][g], "inputs": [b1_form, b1_sgd, g_cancels]},
        "dial": {
            "row": d,
            "called": CALLS["dial"][d],
            "form": d2c,
            "pace": bool(d2b_met) if d == "clock" and not d2b_description else None,  # D2b, not the call "when"
            "inputs": [d2a_met, d2c, d2b_met, dial_near_np, d2b_description],
        },
        "when": {"row": w, "called": CALLS["when"][w], "inputs": [when_met]},
    }


def baselines(
    observed: Mapping[int, float],
    forecast: Mapping[int, float],
    tau: float | None = None,
    rate: float | None = None,
    carried: Mapping | None = None,
    horizons: Mapping[int, float] | None = None,
    first_order: Mapping[int, float] | None = None,
    early: float | str | None = None,
) -> dict:
    """SGD's absolute times against forecasts that need a run (round 11): observed and forecast take-offs by N. "fit":
    one constant fitted on this setting's own N = 256 cell, and no batch effect (Heckel et al.'s and Mroueh's time,
    whose step constant is free, with every update counted), scored on the other cells. Carried from the first
    setting's N = 256 cell, scored on every cell: its updates per unit of the clock's time tau ("carried"), and the
    same scaled by the SGD rates' ratio, as the first-order step scales ("carried_rate"). Each row: the summed squared
    log errors of the baseline and of the replay over the cells scored, and whether the replay's is smaller. A censored
    median is an infinite error; where both are infinite the replay is not better. Round 12, three more, scored on every
    cell: "naive", half of each cell's horizon; "first_order", the median gap over the first-order speed, with no
    replay; "early_slope", seed 1's N = 256 run extrapolated from its first 64 updates (velocity.early_slope), the same
    compute as the measuring run."""

    def row(times: Mapping[int, float]) -> dict:
        def loss(f: Mapping[int, float]) -> float:
            return sum(math.log(observed[n] / f[n]) ** 2 for n in times)

        own, theirs = loss(forecast), loss(times)
        return {"times": dict(times), "loss": theirs, "replay_loss": own, "replay_better": own < theirs}

    out: dict = {}
    cells = [n for n in sorted(observed) if n in forecast]
    others = [n for n in cells if n != N_FIT]
    if others and math.isfinite(observed.get(N_FIT, math.inf)):
        out["fit"] = row(dict.fromkeys(others, observed[N_FIT]))
    if carried and cells and tau and math.isfinite(tau):
        per = carried["updates_per_unit"]
        out["carried"] = row(dict.fromkeys(cells, per * tau))
        if rate and carried.get("rate"):
            out["carried_rate"] = row(dict.fromkeys(cells, per * tau * carried["rate"] / rate))
    if cells and horizons:
        out["naive"] = row({n: horizons[n] / 2 for n in cells})
    if cells and first_order and all(isinstance(first_order.get(n), float) for n in cells):
        out["first_order"] = row({n: first_order[n] for n in cells})
    if cells and early is not None:
        out["early_slope"] = (
            row(dict.fromkeys(cells, early)) | {"observed_not_forecast": early <= 64}
            if not isinstance(early, str)
            else {"times": early, "replay_better": True}  # it says "no take-off" where the cells have times
        )
    return out


def per_level(pred: Mapping, k: int) -> Mapping:
    got = pred["per_level"]
    return got[str(k)] if str(k) in got else got[k]


def v3(
    planned: object,
    runs: object,
    allowed: Sequence[str],
    fa: Mapping,
    fc: Mapping | None = None,
    fd: Mapping | None = None,
    noise: Mapping | None = None,
    scope: Mapping | None = None,
    carried: Mapping | None = None,
    path: Mapping | None = None,
) -> dict:
    """Every v3 tally from the finished runs, against the predictions commit (fa, fc, fd: clock.family_a, family_c,
    family_d). Family A: per level and seed the dev quote F1 and the paid share's take-off; A1 to A4 in their order
    (regime.family_a_tests, A4 from a4_inputs and regime.per_item), D2a, D2b, c_dial, D2c and A4b. Family B: B1 on
    the take-offs at k_3 (G = 8 from family A), with each arm's share of mixed groups over updates 0 to 24. Family C:
    each run's trap share at its W and the same seed's control's at that W, the divergences, C1 (a test only if the
    commit says so) and D3-b. Family D and O4 on the dev quote F1. A cell with no finished run is left out of what
    needs it. scope: R0 and the forecasts (velocity scope, predictions/velocity.json): AdamW's replayed N forecast is
    BN-curve's target, and every family B choice reads its final forms from its "choices" (velocity.final_choices),
    whose chance tables cover them; without it (development) the first-order forms. carried (a replication setting):
    the first setting's absolute_sgd["constant"], for SGD's carried baselines (round 11). path: velocity's path.json,
    for the early-slope baseline (round 12)."""
    from evidence import curve, regime
    from evidence.velocity import DITHER, REWARD_NOISE, steep

    got = finished(planned, runs, allowed)
    cells = got["cells"]
    task, L = fa["task"], fa["L"]
    xs = {f"{x.note.id}\t{x.label}": x for x in curve.chosen("dev", "probe", task)}
    keys = sorted(xs)
    f1 = {c: {s: dev_f1(folder, a) for s, (folder, a) in runs_.items()} for c, runs_ in cells.items()}
    out: dict = {"task": task, "L": L, "planned": str(planned), "not_finished": got["not_finished"]}
    out["failed"] = got["failed"]

    # family A
    levels = list(fa["levels"])
    cuts: dict = {}
    level_runs, take, quote, onsets = {}, {}, {}, {}
    for j, k in enumerate(levels, 1):
        runs_ = cells.get(f"a_k{j}", {})
        for s, (_, a) in runs_.items():
            if a.top_k != k:
                raise ValueError(f"family A's level {j} is k = {k}, but seed {s} ran top-k {a.top_k}")
        level_runs[k] = {s: folder for s, (folder, _) in runs_.items()}
        s_max = per_level(fa, k)["s_max"]
        shares = {s: checked_shares(f, a, xs, k, L, cuts) for s, (f, a) in runs_.items()}
        take[k] = {s: take_off(v, s_max) for s, v in shares.items()}
        onsets[k] = {s: onset(v) for s, v in shares.items()}
        quote[k] = f1.get(f"a_k{j}", {})
    a_out: dict = {"take_off": take, "quote_f1": quote}
    common = sorted(set.intersection(*(set(r) for r in level_runs.values()))) if levels else []
    a_out["seeds"] = common  # every family A statistic uses the seeds that every level has
    a_out["seeds_left_out"] = {k: sorted(set(r) - set(common)) for k, r in level_runs.items()}
    if common:
        take_c = {k: {s: take[k][s] for s in common} for k in levels}
        quote_c = {k: {s: quote[k][s] for s in common} for k in levels}
        runs_c = {k: {s: level_runs[k][s] for s in common} for k in levels}
        a4 = a4_test = None
        if "v" in cells:  # only A4 and A4b need V (its runs define the test items)
            v_runs = [folder for folder, _ in cells["v"].values()]
            predicted = {k: per_level(fa, k)["item_times_log"] for k in levels}
            gaps = {k: per_level(fa, k)["item_gaps"] for k in levels}
            a4 = a4_inputs(runs_c, v_runs, predicted, gaps, xs, L)
            a4_test = regime.per_item({k: a4[k]["per_item"] for k in levels})
        tests = regime.family_a_tests(quote_c, take_c, a4_test["p"] if a4_test else None, a3_test=bool(fa["check"]))
        page_p = next(t["p"] for t in tests if t["test"].startswith("A2"))
        tau = {k: per_level(fa, k)["tau_log"] for k in levels}
        a_out |= {
            "tests": tests,
            "A4": a4_test,
            "D2a": d2a(take_c, (noise or {}).get("dial_clock") or fa["ratios_tau_log"], page_p),
            "D2b": d2b(take_c, {k: per_level(fa, k)["tau_log_no_gate"] for k in levels}),
            "c_dial": c_dial(take_c, tau),
            "published_rarity": fa.get("published_rarity"),  # round 11: beside D2c's forms, never scored
            "D2c": d2c(take_c, {**fa["d2c_forms"], **({"clock": noise["dial_clock"]} if noise else {})}),
            "onset": {k: {s: onsets[k][s] for s in common} for k in levels},  # the second outcome (Lyu et al.'s)
            "D2c_onset": d2c({k: {s: onsets[k][s] for s in common} for k in levels}, fa["d2c_onset_forms"]),
            "exposure_absolute": {  # their law with their constants, beside the median onset (lr 1e-6 there)
                k: {
                    "predicted": per_level(fa, k).get("exposure_updates"),
                    "clock": per_level(fa, k).get("onset_log_updates"),  # the clock's own onset at 13 per unit
                    "observed": median([onsets[k][s] for s in common]),
                }
                for k in levels
            },
        }
        if a4 is not None:
            times = {
                k: {"log": per_level(fa, k)["item_times_log"], "linear": per_level(fa, k)["item_times_linear"]}
                for k in levels
            }
            a_out["A4_items"] = {
                k: {"test_items": len(a4[k]["test_items"]), "v_flipped": len(a4[k]["v_flipped"])} for k in levels
            }
            a_out["A4_v_runs"] = len(cells["v"])  # more V runs, fewer test items
            a_out["A4b"] = a4b({k: a4[k]["u"] for k in levels}, {k: a4[k]["gaps"] for k in levels}, times)
            a_out["A4c"] = a4c({k: a4[k]["u"] for k in levels}, {k: a4[k]["gaps"] for k in levels}, times)
            a_out["D2d"] = d2d(
                {k: a4[k]["u"] for k in levels},
                {k: a4[k]["gaps"] for k in levels},
                {k: per_level(fa, k)["item_times_log"] for k in levels},
                a_out["c_dial"],
            )
    out["family_a"] = a_out

    # family B: the group size G at 256 replies per update and the replies per update N at G = 8, under AdamW and
    # under plain SGD (one rate, unclipped); G = 8 at N = 256 under AdamW is family A's k_3 cell
    fb = fa["family_b"]
    k3 = fb["level"]
    km = fa.get("k_match")
    arms = {  # cell -> (optimizer, G, items per update, level, AdamW's rate or None)
        **{f"b_g{g}": ("adamw", g, 256 // g, k3, 5e-5) for g in (2, 16)},
        **{f"b_n{n}": ("adamw", 8, n // 8, k3, 5e-5) for n in (64, 1024)},
        **{f"b_sgd_g{g}": ("sgd", g, 256 // g, k3, None) for g in (2, 8, 16)},
        "b_sgd_n64": ("sgd", 8, 8, k3, None),
        "b_sgd_n1024": ("sgd", 8, 128, k3, None),
        "b_sgd_n64_quarter": ("sgd", 8, 8, k3, None),  # a quarter of the SGD rate (checked below)
        "b_m": ("adamw", 8, 32, km, 5e-5),
        "b_sgd_m": ("sgd", 8, 32, km, None),
        "b_sgd_k1": ("sgd", 8, 32, fa["levels"][0], None),  # round 12: rarity under SGD
        "b_sgd_k4": ("sgd", 8, 32, fa["levels"][3], None),
        "b_lr_half": ("adamw", 8, 32, k3, 2.5e-5),
        "b_lr_twice": ("adamw", 8, 32, k3, 1e-4),
        "b_n64_half": ("adamw", 8, 8, k3, 2.5e-5),
        "b_dither": ("adamw", 8, 32, k3, 5e-5),  # round 8: the dither test (--dither .75)
        "b_sgd_dither": ("sgd", 8, 32, k3, None),
        "b_redit": ("adamw", 8, 32, k3, 5e-5),  # round 9: the ReDit contrast (reward noise)
        "b_sgd_redit": ("sgd", 8, 32, k3, None),
        "b_redit_k4": ("adamw", 8, 32, fa["levels"][3], 5e-5),  # round 10: the ReDit contrast at k_4
        "b_sgd_clip_x8": ("sgd", 8, 8, k3, None),  # round 8: SGD with a clip that binds
        "b_sgd_clip_x32": ("sgd", 8, 32, k3, None),
    }
    took: dict = {"b_g8": take.get(k3, {}), "a_k4": take.get(fa["levels"][3], {})}  # a_k4: BR4's base
    onset_b: dict = {"b_g8": onsets.get(k3, {})}
    runs_b: dict = {"b_g8": {s: (f, cells["a_k3"][s][1]) for s, f in level_runs.get(k3, {}).items()}}
    for cell, (opt, g, items, level, rate) in arms.items():
        runs_ = cells.get(cell, {})
        for s, (_, a) in runs_.items():
            if (a.optimizer, a.k, a.prompts, a.top_k) != (opt, g, items, level):
                raise ValueError(
                    f"family B's {cell}, seed {s}: ran {a.optimizer}, G {a.k}, {a.prompts} items, k {a.top_k}"
                )
            if opt == "sgd" and a.clip != 0 and "_clip_" not in cell:
                raise ValueError(f"family B's {cell}, seed {s}: SGD clipped at {a.clip}")
            if ("dither" in cell) != bool(getattr(a, "dither", None)):
                raise ValueError(f"family B's {cell}, seed {s}: dither {getattr(a, 'dither', None)}")
            if "dither" in cell and not math.isclose(a.dither, DITHER):
                raise ValueError(f"family B's {cell}, seed {s}: dither {a.dither}")
            if ("redit" in cell) != bool(getattr(a, "reward_noise", None)):
                raise ValueError(f"family B's {cell}, seed {s}: reward noise {getattr(a, 'reward_noise', None)}")
            if "redit" in cell and not math.isclose(a.reward_noise, REWARD_NOISE):
                raise ValueError(f"family B's {cell}, seed {s}: reward noise {a.reward_noise}, not {REWARD_NOISE}")
            if rate is not None and not math.isclose(a.lr, rate):
                raise ValueError(f"family B's {cell}, seed {s}: rate {a.lr}, not {rate}")
        runs_b[cell] = runs_
        s_max = per_level(fa, level)["s_max"] if runs_ else None
        shares_b = {s: checked_shares(f, a, xs, level, L, cuts) for s, (f, a) in runs_.items()}
        took[cell] = {s: take_off(v, s_max) for s, v in shares_b.items()}
        onset_b[cell] = {s: onset(v) for s, v in shares_b.items()}
    clipped = {  # each run's own clip (the binding-clip arm's is not 1.0); unclipped SGD: none
        c: {s: clipped_share(f, took[c][s], a.clip if a.clip > 0 else math.inf) for s, (f, a) in r.items()}
        for c, r in runs_b.items()
    }
    mixed = {c: {s: mixed_early(f) for s, (f, _) in r.items()} for c, r in runs_b.items()}
    mu = {c: float(np.mean(list(v.values()))) if v and None not in v.values() else None for c, v in mixed.items()}
    g_forms = {n: fb[n] for n in ("clock", "count", "flat")}
    g_adamw = g_forms | ({"noise": noise["g_noise"]} if noise and noise.get("g_noise") else {})  # AdamW's measured
    # noise across G (clock.noise_scale); not SGD's, whose step is not normalized
    last = {c: min((a.steps for _, a in r.values()), default=HORIZON) for c, r in runs_b.items()}  # a censored

    # median is bounded at its own runs' last update (N = 1024 runs 250)
    fcast = (scope or {}).get("forecasts") or {}
    final = (scope or {}).get("choices") or {}
    confirms: dict = {}

    def with_replay(name: str, forms: Mapping | None) -> Mapping | None:
        # round 8: the choice's final forms as velocity scope built them (velocity.final_choices: the replay's ratios
        # always a form unless they confirm a first-order one), so the chance tables cover what is chosen among
        if name in final:
            confirms[name] = final[name]["why"]
            return final[name]["forms"]
        return forms

    dials = {
        "B1": (
            {g: took.get(f"b_g{g}", {}) for g in (2, 8, 16)},
            with_replay("B1", g_adamw),
            B_BASE,
            "G",
            {},
        ),
        "BN": (
            {64: took.get("b_n64", {}), 256: took["b_g8"], 1024: took.get("b_n1024", {})},
            with_replay("BN", fb.get("n_forms")),
            256,
            "N",
            {64: last.get("b_n64", HORIZON), 1024: last.get("b_n1024", HORIZON)},
        ),
        "B1_sgd": (
            {g: took.get(f"b_sgd_g{g}", {}) for g in (2, 8, 16)},
            with_replay("B1_sgd", g_forms),
            B_BASE,
            "G",
            {},
        ),
        "BN_sgd": (  # N = 64 and, since round 5, 1024 (250 updates): the bigger batch under SGD
            {64: took.get("b_sgd_n64", {}), 256: took.get("b_sgd_g8", {}), 1024: took.get("b_sgd_n1024", {})},
            with_replay("BN_sgd", fb.get("n_forms")),
            256,
            "N",
            {64: last.get("b_sgd_n64", HORIZON), 1024: last.get("b_sgd_n1024", HORIZON)},
        ),
    }
    b_out: dict = {"take_off": took, "clipped": clipped, "mixed_groups_0_24": mixed, "mu": mu}
    b_out["drawn"] = {  # items drawn by take-off (repetition grows with N; the paper sets it against the split's size)
        c: {s: took[c][s] * a.prompts for s, (_, a) in r.items()} for c, r in runs_b.items()
    }
    for name, (t, forms, base, key, horizon) in dials.items():
        t = {size: v for size, v in t.items() if v}
        if forms and base in t and len(t) > 1:
            b_out[name] = b1(t, forms, base=base, key=key, horizon=horizon)
            if name in final:
                b_out[name] |= {"why": final[name]["why"], "chances": final[name]["chances"]}
            if replay_stall(final.get(name), t):
                b_out[name] |= STALLED
    forecast = ((scope or {}).get("adamw") or {}).get("n_forecast") or {}
    replayed = bool(forecast) and None not in forecast.values() and bool(scope["adamw"].get("n_forecast_tight"))
    if (noise or replayed) and b_out.get("BN"):  # BN-curve: AdamW's N ratios against its first-order forecast, the
        # replay's L(256)/L(N) when R0 was read (round 7), else the curve the measured noise scale predicts
        from evidence.clock import CURVE_FACTOR, curve_chances

        bn = b_out["BN"]
        target = forecast if replayed else noise["curve"]
        want = [target[f"N{n}"] for n in bn["N"]]
        within = [
            o is not None and not o[1] and abs(math.log(o[0] / w)) <= math.log(CURVE_FACTOR)
            for o, w in zip(bn["observed"], want, strict=True)
        ]
        b_out["BN_curve"] = {
            "target": "replay" if replayed else "b_curve",
            "b": (noise or {}).get("b"),
            "b_curve": [noise["curve"][f"N{n}"] for n in bn["N"]] if noise else None,
            "predicted": want,
            "within": within,
            "met": curve_met(within),
            "chances": curve_chances(forecast) if replayed else (noise or {}).get("curve_chances"),
        }
    if mu.get("b_g8"):
        b_out["flat_correction"] = {
            g: math.sqrt(mu[f"b_g{g}"] * (g - 1) * B_BASE / (mu["b_g8"] * (B_BASE - 1) * g))
            if mu.get(f"b_g{g}")
            else None
            for g in (2, 16)
        }
    b_out["K"] = {  # the replies training paid before each run's take-off (the exposure laws: a recipe's constant)
        c: {s: paid_seen(f, took[c][s]) for s, (f, _) in r.items()} for c, r in runs_b.items()
    }
    b_out["K_onset"] = {  # and before its onset (Lyu et al. count to their event)
        c: {s: paid_seen(f, onset_b[c][s]) for s, (f, _) in r.items()} for c, r in runs_b.items()
    }
    b_out["K_censored"] = {  # a censored run's K is a lower bound (round 6): it sums over every update it ran
        c: {s: not math.isfinite(took[c][s]) for s in r} for c, r in runs_b.items()
    }
    b_out["onset"] = onset_b  # the cells' onsets, written out (round 6)
    b_out["no_mixed_share"] = {  # q0: the share of updates with no mixed group up to take-off, which AdamW skips and
        # the noise estimate counts as zero (round 6; material at N = 64)
        c: {s: no_mixed_share(f, took[c][s]) for s, (f, _) in r.items()}
        for c, r in runs_b.items()
    }

    def k_ratios(key: str) -> dict:
        k_obs = {c: median([v for v in r.values() if v is not None]) for c, r in b_out[key].items() if r}
        k_obs = {c: v for c, v in k_obs.items() if v is not None}
        return {
            "observed": {c: k_obs[c] / k_obs["b_g8"] for c in ("b_n64", "b_n1024") if c in k_obs}
            if k_obs.get("b_g8")
            else None,
            "observed_sgd": {c: k_obs[c] / k_obs["b_sgd_g8"] for c in ("b_sgd_n64", "b_sgd_n1024") if c in k_obs}
            if k_obs.get("b_sgd_g8")
            else None,
            "censored": {c: any(b_out["K_censored"][c].values()) for c in k_obs},  # its median a lower bound if so
        }

    b_out["K_ratios"] = k_ratios("K") | {"predicted": fb.get("k_forms")}  # against each N form's K ratio
    b_out["K_onset_ratios"] = k_ratios("K_onset")  # Lyu et al.'s own event (round 6)
    if "v" in cells and k3 in levels:  # the per-prompt slope across family B's cells (round 5), reported: the
        # slope of the first-rewarded update on the gap, per cell at k_3, and its ratio to its optimizer's base cell
        # (under SGD the same at every N; under AdamW scaled as noise_scale's curve)
        v_folders = [folder for folder, _ in cells["v"].values()]
        pred3 = {k3: per_level(fa, k3)["item_times_log"]}
        gaps3 = {k3: per_level(fa, k3)["item_gaps"]}
        slopes: dict = {}
        binned: dict = {}  # per cell, (gap bins, seed-median time bins)
        for c, r in runs_b.items():
            if c.startswith(("b_m", "b_sgd_m", "b_sgd_k")) or not r:
                continue
            got_c = a4_inputs({k3: {s: f for s, (f, _) in r.items()}}, v_folders, pred3, gaps3, xs, L)[k3]
            per_seed = [bin_medians(got_c["gaps"], got_c["u"][s]) for s in sorted(got_c["u"])]
            g_bins = bin_medians(got_c["gaps"], got_c["gaps"])
            if any(m is None for m in per_seed) or g_bins is None:
                slopes[c] = None
                continue
            binned[c] = (g_bins, [median([m[b] for m in per_seed]) for b in range(BINS)])
            slopes[c] = bin_slope(*binned[c])

        def ratio(c: str, base: str) -> float | None:
            """The slope ratio on the bins finite in both cells (round 6: N = 1024 stops at 250 updates)."""
            if c not in binned or base not in binned:
                return None
            both = [math.isfinite(x) and math.isfinite(y) for x, y in zip(binned[c][1], binned[base][1], strict=True)]
            pick = [[v for v, keep in zip(seq, both, strict=True) if keep] for seq in (*binned[c], *binned[base])]
            top, low = bin_slope(pick[0], pick[1]), bin_slope(pick[2], pick[3])
            return top / low if top and low else None

        b_out["slopes"] = {
            "observed": slopes,
            "adamw": {c: ratio(c, "b_g8") for c in ("b_n64", "b_n1024")},
            "sgd": {c: ratio(c, "b_sgd_g8") for c in ("b_sgd_n64", "b_sgd_n1024")},
            "curve": (noise or {}).get("curve"),
        }
    matched = fb.get("matched") or {}
    pairs = {  # the matched-exposure pairs: k_m at N = 256 over k_3 at N = 64, per optimizer
        "BM": ("b_m", "b_n64", {"exposure": matched.get("exposure"), "clock": (noise or {}).get("matched_adamw")}),
        "BM_sgd": ("b_sgd_m", "b_sgd_n64", {"exposure": matched.get("exposure"), "clock": matched.get("clock")}),
    }
    for name, (top, bottom, forms) in pairs.items():
        forms = {f: v for f, v in forms.items() if v is not None}
        if took.get(top) and took.get(bottom) and len(forms) > 1:
            b_out[name] = b1({1: took[top], 0: took[bottom]}, {f: {"M1": v} for f, v in forms.items()}, 0, "M")
            if onset_b.get(top) and onset_b.get(bottom):  # on onsets too (round 6), reported
                b_out[f"{name}_onset"] = b1(
                    {1: onset_b[top], 0: onset_b[bottom]}, {f: {"M1": v} for f, v in forms.items()}, 0, "M"
                )
    if b_out.get("BM") and ((noise or {}).get("bm") or {}).get("description"):  # BM's two forms within 1.5: no choice
        for key in ("BM", "BM_onset"):
            if b_out.get(key):
                b_out[key] = b_out[key] | {"chosen": None, "description": True}
    if "replay" in (final.get("BN_sgd") or {}).get("forms", {}):  # round 8: a drag at N = 64 would read as exposure
        # in BM-SGD, whose clock form has no drag factor; with R0's pooled drag a BN-SGD form, BM-SGD is a description
        # (one decision for both, the code check)
        for key in ("BM_sgd", "BM_sgd_onset"):
            if b_out.get(key):
                b_out[key] = b_out[key] | {"chosen": None, "description": True}
    if took.get("b_sgd_m") and took.get("b_sgd_g8"):  # SGD's own dial ratio, k_m over k_3 at N = 256 (reported)
        got = bounded({0: took["b_sgd_m"], 1: took["b_sgd_g8"]}, [0], 1, {0: last.get("b_sgd_m", HORIZON)})
        b_out["sgd_dial_ratio"] = {"observed": got[0] if got else None, "predicted": matched.get("clock")}
    if all(took.get(c) for c in RARITY_SGD):  # round 12: which law of rarity SGD follows
        b_out["rarity_sgd"] = rarity_sgd(took, fa["d2c_forms"], last, fcast.get("sgd_cells") or {})
    b_out["paid_early"] = {  # the paid replies per update each matched cell logged over updates 0 to 9 (reported)
        c: {s: paid_early(f) for s, (f, _) in runs_b[c].items()}
        for c in ("b_m", "b_n64", "b_sgd_m", "b_sgd_n64")
        if runs_b.get(c)
    }
    b_out["replay_confirms"] = confirms  # round 8: the first-order form each replay confirmed, if any
    pairs_m = (
        ("BD", "b_dither", "b_g8"),
        ("BD_sgd", "b_sgd_dither", "b_sgd_g8"),
        ("BR4", "b_redit_k4", "a_k4"),  # round 10: ReDit's lever at k_4, against family A's k_4 cell
        ("BR", "b_redit", "b_g8"),  # round 9: the ReDit contrast
        ("BR_sgd", "b_sgd_redit", "b_sgd_g8"),
    )
    for name, top, base in pairs_m:  # BD (round 8):
        # exposure or the mean step (1), credited exposure by reply and by the count, and the replay
        if took.get(top) and took.get(base) and final.get(name):
            t = {1: took[top], 0: took[base]}
            got = b1(t, final[name]["forms"], 0, "M", horizon={1: last.get(top, HORIZON)})
            b_out[name] = got | {"why": final[name]["why"], "chances": final[name]["chances"]}
            if final[name]["description"]:
                b_out[name] |= {"chosen": None, "description": True}
            if name.startswith("BR"):  # against ReDit's speed-up: the ratio's direction, by its interval (reported)
                iv = (got.get("intervals") or [None])[0]
                b_out[name]["direction"] = (
                    None if not iv else "faster" if iv[1] < 1 else "slower" if iv[0] > 1 else "not resolved"
                )
            if replay_stall(final[name], t):
                b_out[name] |= STALLED
    bx = {  # round 9: the dither beside the batch; base 0, then the keys X1 (and X2)
        "BX_sgd": ("b_sgd_g8", "b_sgd_n64", "b_sgd_dither"),
        "BX": ("b_dither", "b_n64"),
        "BJ": ("b_g8", "b_n64", "b_dither"),  # round 10: AdamW's dither with the batch, X1 = T(64)/T(256), X2
    }
    for name, cells_x in bx.items():
        if final.get(name) and all(took.get(c) for c in cells_x):
            t = {i: took[c] for i, c in enumerate(cells_x)}
            got = b1(t, final[name]["forms"], 0, "X", horizon={i: last.get(c, HORIZON) for i, c in enumerate(cells_x)})
            b_out[name] = got | {"why": final[name]["why"], "chances": final[name]["chances"]}
            if replay_stall(final[name], t):
                b_out[name] |= STALLED
    if took.get("b_sgd_clip_x8") and took.get("b_sgd_clip_x32") and final.get("BC"):  # BC (round 8)
        got = b1({64: took["b_sgd_clip_x8"], 256: took["b_sgd_clip_x32"]}, final["BC"]["forms"], 256, "N")
        got |= {"why": final["BC"]["why"], "chances": final["BC"]["chances"]}
        if final["BC"]["description"]:  # the clipped replay confirms flat: a choice between flat and root on noise
            got |= {"chosen": None, "description": True}
        if replay_stall(final["BC"], {0: took["b_sgd_clip_x8"], 1: took["b_sgd_clip_x32"]}):
            got |= STALLED
        b_out["BC"] = got | {"clipped": {c: v for c, v in b_out["clipped"].items() if "_clip_" in c}}
    for name, sentences in READINGS.items():  # round 9: each new choice's reading, fixed before the runs
        if b_out.get(name) and b_out[name].get("chosen"):
            chosen = b_out[name]["chosen"]
            b_out[name]["reading"] = sentences.get(chosen)
            if (final.get(name) or {}).get("coincides") and chosen in ("replay", final[name]["coincides"]):
                # round 10: the replay and a rival form that coincide are one class, named together
                b_out[name]["reading"] = " / ".join(sentences.get(f) or f for f in ("replay", final[name]["coincides"]))
                b_out[name]["coincide"] = ["replay", final[name]["coincides"]]
            if (
                name.startswith("BR")
                and b_out[name].get("direction") == "faster"
                and chosen in ("exposure", "mean_step")
            ):
                b_out[name]["reading"] = None  # round 10: "where it was" is not read against a resolved speed-up
                b_out[name]["withheld"] = "the direction is faster"
    from evidence.velocity import ABSOLUTE_HORIZONS, when_time

    which = (final.get("absolute_sgd") or {}).get("forecast")  # the kind the predictions were made with
    absolute = {}  # round 8: absolute take-off times forecast by the replay, against the seed medians (reported)
    for opt, cells_n in (
        ("adamw", {64: "b_n64", 256: "b_g8", 1024: "b_n1024"}),
        ("sgd", {64: "b_sgd_n64", 256: "b_sgd_g8", 1024: "b_sgd_n1024"}),
    ):
        for n, cell in cells_n.items():
            # round 13: AdamW's push grows too (its step is mostly the noise's size); its frozen speed stays beside it
            want = when_time(fcast.get(opt), n, which)
            frozen = when_time(fcast.get(opt), n, "absolute_margin")
            want = frozen if want is None and opt == "adamw" else want
            beside = (((fcast.get(opt) or {}).get("absolute_deficit")) or {}).get(f"N{n}")
            seen = [v for v in took.get(cell, {}).values() if v is not None]
            if want and seen:
                med = float(np.median(seen))
                row = {"forecast": want, "forecast_deficit": beside, "observed": med}
                row["forecast_frozen"] = frozen
                row["forecast_shared"] = when_time(fcast.get(opt), n, "absolute")  # one velocity for every item
                row["forecast_item"] = when_time(fcast.get(opt), n, "absolute_item")  # each item's own
                if isinstance(want, str):  # "no take-off": the replay's velocity was not positive
                    row |= {"censored": not math.isfinite(med)}
                    row["as_forecast"] = row["censored"]  # a stall forecast, and the median run did not take off
                else:
                    row |= {
                        "within_1.5": abs(math.log(med / want)) <= math.log(1.5),
                        "within_2": abs(math.log(med / want)) <= math.log(2.0),
                    }
                    row["as_forecast"] = row["within_1.5"]
                absolute[f"{opt}_N{n}"] = row
    b_out["absolute"] = absolute
    sgd_fc = fcast.get("sgd_cells") or {}
    if sgd_fc:  # round 12: every SGD cell's time, and the rival: the N = 256 run's time scaled by published ratios
        g_clock = (((final.get("B1_sgd") or {}).get("forms") or {}).get("clock")) or {}
        scaled = {"b_sgd_n64": 1.0, "b_sgd_n1024": 1.0, "b_sgd_n64_quarter": 4.0, "b_sgd_dither": 1.0}
        scaled |= {"b_sgd_redit": 1.0} | {f"b_sgd_g{g}": g_clock.get(f"G{g}") for g in (2, 16)}
        pilot = median(took["b_sgd_g8"].values()) if took.get("b_sgd_g8") else math.inf
        rival = {c: pilot * v for c, v in scaled.items() if v and c in sgd_fc} if math.isfinite(pilot) else {}
        b_out["calibration"] = {
            kind: calibration({c: v.get(kind) for c, v in sgd_fc.items()}, took) for kind in SGD_KINDS
        } | {
            "pilot_scaled": calibration(rival, took),  # its own cell left out; on these cells the forecasts' too:
            "pilot_alone": calibration(dict.fromkeys(rival, pilot), took),  # one number for every cell
            "on_its_cells": {kind: calibration({c: sgd_fc[c].get(kind) for c in rival}, took) for kind in SGD_KINDS},
        }
    prompts: dict = {}  # round 12: the same forecasts prompt by prompt, from the saved replies
    for opt, cells_n in (
        ("adamw", {64: "b_n64", 256: "b_g8", 1024: "b_n1024"}),
        ("sgd", {64: "b_sgd_n64", 256: "b_sgd_g8", 1024: "b_sgd_n1024"}),
    ):
        for n, cell in cells_n.items():
            kind = "absolute_feedback" if opt == "sgd" else "absolute_margin"
            item = ((fcast.get(opt) or {}).get(kind) or {}).get(f"N{n}") or {}
            if not item.get("items") or not runs_b.get(cell):
                continue
            by_step = [paid_by_step(f, xs, k3, L) for _, (f, _) in sorted(runs_b[cell].items())]
            evals = sorted(set().union(*by_step))
            prompts[f"{opt}_N{n}"] = prompt_times(
                item, [first_paid(x) for x in by_step], last.get(cell, HORIZON), evals=evals
            )
    b_out["prompts"] = prompts
    judged = (final.get("absolute_sgd") or {}).get(
        "cells", [64, 256, 1024]
    )  # in every setting; met None if one was not run
    rows_sgd = [absolute.get(f"sgd_N{n}") for n in judged]
    timed_cells = sum(not isinstance(r["forecast"], str) for r in rows_sgd if r)
    b_out["absolute_sgd"] = {  # round 9: a criterion under SGD (each N cell within 1.5); AdamW's reported only
        "cells": judged,  # a stall that comes true is met, but "when" needs a time forecast in at least two cells
        "met": all(r["as_forecast"] for r in rows_sgd) if all(rows_sgd) and timed_cells >= 2 else None,
        "chance_if_right": (final.get("absolute_sgd") or {}).get("chance_if_right"),
        "chance_if_early": (final.get("absolute_sgd") or {}).get("chance_if_early"),
    }
    rows_adamw = [absolute.get(f"adamw_N{n}") for n in judged]
    b_out["absolute_adamw"] = {  # round 13: AdamW's own criterion, at a factor of 2 in every N cell
        "cells": judged,
        "met": all(r.get("within_2", r["as_forecast"]) for r in rows_adamw) if all(rows_adamw) else None,
    }
    timed = {n: r for n, r in zip(judged, rows_sgd, strict=True) if r and not isinstance(r["forecast"], str)}
    tau_3 = per_level(fa, fa["levels"][2]).get("tau_log")
    rate_sgd = (fcast.get("rates") or {}).get("sgd")
    b_out["absolute_sgd"]["baselines"] = baselines(  # round 11: what one pilot run, or the first setting's, would say
        {n: r["observed"] for n, r in timed.items()},
        {n: r["forecast"] for n, r in timed.items()},
        tau_3,
        rate_sgd,
        carried,
        dict(zip((64, 256, 1024), ABSOLUTE_HORIZONS, strict=True)),
        {n: ((fcast.get("sgd") or {}).get("absolute_first_order") or {}).get(f"N{n}") for n in (64, 256, 1024)},
        (((path or {}).get("early_slope") or {}).get("1") or {}).get("64"),
    )
    if N_FIT in timed and tau_3 and math.isfinite(tau_3) and math.isfinite(timed[N_FIT]["observed"]):
        b_out["absolute_sgd"]["constant"] = {  # what a replication setting's tally carries (--first)
            "updates_per_unit": timed[N_FIT]["observed"] / tau_3,
            "rate": rate_sgd,
        }
    if took.get("b_lr_half") or took.get("b_lr_twice"):  # the rate cross: T(rate)/T(5e-5) at k_3, N = 256
        lr_t = {1: took["b_g8"]}
        lr_t |= {0: took["b_lr_half"]} if took.get("b_lr_half") else {}
        lr_t |= {2: took["b_lr_twice"]} if took.get("b_lr_twice") else {}
        lr_f = {f: {"lr0": v["half"], "lr2": v["twice"]} for f, v in (fb.get("lr_forms") or {}).items()}
        b_out["B_lr"] = b1(lr_t, lr_f, base=1, key="lr")
    if took.get("b_sgd_n64_quarter") and took.get("b_sgd_g8"):  # the linear rule under SGD (round 6): N = 64 at a
        # quarter of the rate, 1800 updates; the forecast 4 (the dynamics depend on N through rate/N, the drag
        # included), the published exposure law 4, an exposure law with the rate 16
        rates = {a.lr for _, a in runs_b["b_sgd_n64_quarter"].values()} | {a.lr for _, a in runs_b["b_sgd_g8"].values()}
        quarter = {a.lr for _, a in runs_b["b_sgd_n64_quarter"].values()}
        base_lr = {a.lr for _, a in runs_b["b_sgd_g8"].values()}
        if len(quarter) != 1 or len(base_lr) != 1 or not math.isclose(4 * quarter.pop(), base_lr.pop()):
            raise ValueError(f"the linear-rule arm's rate is not a quarter of the SGD rate: {sorted(rates)}")
        got = bounded(
            {0: took["b_sgd_n64_quarter"], 1: took["b_sgd_g8"]}, [0], 1, {0: last.get("b_sgd_n64_quarter", HORIZON)}
        )
        b_out["linear_rule_sgd"] = {
            "observed": got[0] if got else None,
            "predicted": {"clock": 4.0, "exposure": 4.0, "exposure_rate": 16.0},
        }
    if took.get("b_n64_half") and took.get("b_g8"):  # N = 64 at half the rate (the square-root rule), 900 updates
        got = bounded({0: took["b_n64_half"], 1: took["b_g8"]}, [0], 1, {0: last.get("b_n64_half", HORIZON)})
        b_out["retuned_n64"] = {"observed": got[0] if got else None, "predicted": (noise or {}).get("retuned_n64")}
    b_out["dissociation"] = {  # the clock: AdamW flat on G, flat or root on N (by the noise); SGD the clock, flat
        "adamw_G": (b_out.get("B1") or {}).get("chosen"),
        "adamw_N": (b_out.get("BN") or {}).get("chosen"),
        "sgd_G": (b_out.get("B1_sgd") or {}).get("chosen"),
        "sgd_N": (b_out.get("BN_sgd") or {}).get("chosen"),
    }
    out["family_b"] = b_out
    bn_chosen = (b_out.get("BN") or {}).get("chosen")
    bn_forms = (final.get("BN") or {}).get("forms") or fb.get("n_forms") or {}
    sgd_forms = (final.get("BN_sgd") or {}).get("forms") or {}
    sgd_keys = [f"N{n}" for n in (b_out.get("BN_sgd") or {}).get("N") or ()]
    target_n = forecast if replayed else (noise or {}).get("curve") or {}
    out["calls"] = calls(
        (a_out.get("D2a") or {}).get("met"),
        (a_out.get("D2c") or {}).get("chosen"),
        (a_out.get("D2b") or {}).get("met"),
        (b_out.get("B1") or {}).get("chosen"),
        (b_out.get("B1_sgd") or {}).get("chosen"),
        (b_out.get("BN") or {}).get("chosen"),
        (b_out.get("BN_sgd") or {}).get("chosen"),
        (noise or {}).get("g_cancels"),
        (noise or {}).get("dial_near_np"),
        (noise or {}).get("d2b_description"),
        r0_sgd=((scope or {}).get("sgd") or {}).get("outcome"),
        bn_steep=bn_chosen not in (None, "count") and steep(bn_forms.get(bn_chosen) or {}),
        sgd_coincides=alike(sgd_forms.get("count"), sgd_forms.get("replay"), sgd_keys),
        adamw_flat=alike(target_n, {"N64": 1.0, "N1024": 1.0}, ("N64", "N1024")),
        when_met=when_call(b_out, (final.get("absolute_sgd") or {}).get("forecast")),
    )

    # family C (not run in v3 as cut; read if its runs and predictions exist)
    lv = dict((fc or {}).get("levels") or {})
    width = {"r1": lv.get("R1"), "r2": lv.get("R2"), "s1": lv.get("S1"), "s2": lv.get("S2")}
    width["b4"] = lv.get(fc["b4_level"]) if (fc or {}).get("b4_level") else lv.get("R2")
    control = cells.get("c_control", {})
    texts = {s: started(folder, set(keys)) for s, (folder, _) in control.items()}
    shares_c: dict = {}
    div: dict = {}
    pairs: dict = {}
    for name, w in width.items():
        runs_ = cells.get(f"c_{name}", {})
        if w is None or not runs_:
            continue
        bonus = 4.0 if name == "b4" else 1.0
        for s, (folder, a) in runs_.items():
            if (a.trap_words, float(a.trap_bonus)) != (w, bonus):
                raise ValueError(f"family C's {name}, seed {s}: ran W {a.trap_words}, b {a.trap_bonus}")
            mine = trap_shares(started(folder, set(keys)), xs, w)
            theirs = trap_shares(texts[s], xs, w) if s in texts else None
            shares_c.setdefault(name, {})[s] = {"trap": mine, "control": theirs}
            if theirs is not None:
                div.setdefault(name, {})[s] = divergence(mine, theirs)
                last = max(set(mine) & set(theirs))
                if name != "b4":
                    pairs[s, name.upper()] = (mine[last], theirs[last])
    c_out: dict = {
        "W": width,
        "trap_shares": shares_c,
        "divergence": div,
        "c1_is_a_test": bool((fc or {}).get("c1_is_a_test")),
    }
    if pairs and c_out["c1_is_a_test"]:
        c_out["C1"] = c1(pairs, ("S1", "S2"), ("R1", "R2"))
    elif pairs:  # no test: the count of sign-consistent runs, described
        got = c1(pairs, ("S1", "S2"), ("R1", "R2"))
        c_out["C1_description"] = {"count": got["count"], "runs": got["runs"]}
    if div.get("r2") and div.get("b4"):
        c_out["D3b"] = d3b({1.0: div["r2"], 4.0: div["b4"]}, fc.get("rho_G"), fc.get("rho_R"))  # fc exists here
    out["family_c"] = c_out

    # family D and O4
    if fd is not None and fd.get("share") is not None and f1.get("d_mix") and f1.get("c_control") and f1.get("v"):
        for s, (_, a) in cells["d_mix"].items():
            if a.mix_share != fd["share"]:
                raise ValueError(f"family D, seed {s}: ran brevity weight {a.mix_share}, not {fd['share']}")
        out["family_d"] = family_d({"V": f1["v"], "label": f1["c_control"], "mix": f1["d_mix"]}, "label", "V")
    o4_cells = {c.removeprefix("o4_"): v for c, v in f1.items() if c.startswith("o4_")}
    if o4_cells and f1.get("v"):
        out["O4"] = o4({"V": f1["v"], **o4_cells}, "V", O4_AT)
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json
    from pathlib import Path

    from evidence import predict

    ap = argparse.ArgumentParser(prog="python -m evidence.tally", description="Protocol v3's tallies from its runs.")
    ap.add_argument("--protocol", type=Path, default=Path("protocol/v3"), help="lock.json, runs.tsv, predictions/")
    ap.add_argument("--runs", type=Path, default=Path("results/v3/runs"))
    ap.add_argument("--codes", type=Path, help="code ids that amendments allow")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--setting",
        choices=("toxicspans", "hatexplain", "llama"),
        default="toxicspans",
        help="a replication setting (section 4b): runs_<setting>.tsv against predictions/<setting>/",
    )
    ap.add_argument("--first", type=Path, help="a replication setting: the first setting's tally, for SGD's baselines")
    ap.add_argument("--path", type=Path, help="velocity's path.json of the trained runs, for the early-slope baseline")
    a = ap.parse_args(argv)
    lock = a.protocol / "lock.json"
    second = a.setting != "toxicspans"
    carried = None
    if second and a.first is None:
        ap.error("--setting hatexplain or llama needs --first, the first setting's tally (SGD's carried baselines)")
    if second:
        carried = (json.loads(a.first.read_text())["family_b"].get("absolute_sgd") or {}).get("constant")
    planned = a.protocol / (f"runs_{a.setting}.tsv" if second else "runs.tsv")
    where = a.protocol / "predictions" / (a.setting if second else "")
    named = {"planned": predict.check_named(lock, planned)}
    preds = {}
    for f in ("a", "c", "d"):  # C and D are cut in v3: their files may be absent
        path = where / f"family_{f}.json"
        if f != "a" and not path.exists():
            preds[f] = None
            continue
        named[f"family_{f}"] = predict.check_named(lock, path)
        preds[f] = json.loads(path.read_text())
    noise = None
    if (path := where / "noise_scale.json").exists():
        named["noise_scale"] = predict.check_named(lock, path)
        noise = json.loads(path.read_text())
    scope = None
    if (path := where / "velocity.json").exists():  # R0's file (step 2d)
        named["velocity"] = predict.check_named(lock, path)
        scope = json.loads(path.read_text())
    got = v3(
        planned,
        a.runs,
        predict.allowed_codes(lock, a.codes),
        preds["a"],
        preds["c"],
        preds["d"],
        noise,
        scope,
        carried,
        json.loads(a.path.read_text()) if a.path else None,
    )
    got["inputs"] = named
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(got, indent=1, default=str) + "\n")
    print(f"v3 tallies: {len(got['not_finished'])} runs not finished, {len(got['failed'])} failed; {a.out}")


if __name__ == "__main__":
    main()
