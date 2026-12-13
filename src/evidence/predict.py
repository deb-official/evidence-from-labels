"""The order of rewards, predicted before the confirmatory runs, and the tally of the predictions against the outcomes
(protocol/v2/PROTOCOL.md, sections 6 and 7).

    python -m evidence.predict calls --setting toxicspans-Qwen3-4B --task toxicspans --summaries DIR --L 24 \
        --rewards a,b,c --out FILE
    python -m evidence.predict add-reward --predictions FILE --summary DIR/frozen_L24.json
    python -m evidence.predict model --predictions FILE --files GLOB --rewards a,b,c \
        [--extra frozen=evidence.predict:frozen_copy:MODEL [--extra-items N]]
    python -m evidence.predict bar --predictions FILE --run DIR --planned protocol/v2/addendum.tsv \
        --lock protocol/v2/lock.json [--codes protocol/v2/codes.tsv]
    python -m evidence.predict trial --predictions FILE --planned protocol/v2/runs.tsv --runs results/v2/runs \
        --lock protocol/v2/lock.json [--codes protocol/v2/codes.tsv]
    python -m evidence.predict development-runs --runs DIR [DIR ...] --out protocol/v2/development.tsv
    python -m evidence.predict development --predictions FILE --outcomes protocol/v2/development.tsv
    python -m evidence.predict add --predictions FILE --values FILE
    python -m evidence.predict outcomes --planned protocol/v2/runs.tsv --runs results/v2/runs \
        --lock protocol/v2/lock.json [--not-run protocol/v2/not_run.tsv] [--codes protocol/v2/codes.tsv] --out FILE
    python -m evidence.predict long-order --planned protocol/v2/runs.tsv --runs results/v2/runs \
        --lock protocol/v2/lock.json [--codes protocol/v2/codes.tsv] --out FILE
    python -m evidence.predict count --predictions FILE [FILE ...] --locked protocol/v2/predictions \
        --selection protocol/v2/selection --planned protocol/v2/runs.tsv --lock protocol/v2/lock.json \
        --counted [SETTING=]a,b,c [--pass-fail-only SETTING] [--preview] --out FILE
    python -m evidence.predict tally --predictions FILE [FILE ...] --locked protocol/v2/predictions --outcomes FILE \
        --counted [SETTING=]a,b,c --planned FILE --lock protocol/v2/lock.json [--pass-fail-only SETTING] \
        [--count FILE] [--rule se|welch] --out FILE
    python -m evidence.predict pass-fail --predictions FILE --outcomes FILE --planned FILE \
        --lock protocol/v2/lock.json --counted a,b,c [--rule se|welch] --out FILE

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
setting's model), by item: none on an item the summary lacks; the other rewards' values and calls do not change. A
setting is named TASK-MODEL (setting_of); a reward from a model that a summary's head names (extra, from curve
--extra NAME=MODULE:FACTORY:MODEL) must have been scored with the setting's model, which the provenance records.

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
corrupt arm at share curve.CORRUPT would give it on the item, and the shuffled reward's the mean over the permutations.
A reward from a model (the frozen copy with the setting's model: --extra frozen=evidence.predict:frozen_copy:MODEL)
scores each candidate alone for start and rerank1024, and each valid sampled reply's quotes together, as training scores
a reply, for rerank16 and agreement; with --extra-items N, only on the first N probe items (hotel's 50, where the frozen
copy's model-free values are computed), and none elsewhere. The config beside each per-item file (config_<i>of<n>.json)
must give the setting's model (not --tiny) and task, dev's probe, the predictions' L, SAMPLES replies per item and
weights in DTYPE, the files being the shards 0 to n-1 of one n, and each --extra must name the setting's model; the
configs and the extras go in the provenance. The files' code id is recorded and not checked: passes made before the lock
serve (per_item_configs).

bar adds the pass bar: the starting model's greedy quote F1 per item (the replies begun as a yes in a run's update-0
evaluation, evals/step_0000.jsonl.gz), from the setting's start run, checked (bar_run: the run of the setting's one line
with no update in the addenda's run list, --planned, under that line's name, finished, and made with that line's
arguments by an allowed code id, as outcomes checks a run). Every command that saves a predictions file with a bar
records its pass/fail calls in it ("pass_fail": the score's, and each agreement baseline's; pass_fail_calls), in the
addendum (the four settings' before the count, CodiEsp with Llama's before its first training run). A recorded call
never changes: a reward or baseline added later gets its own, and a command that would change one stops (the call itself
compared exactly, its difference and interval within CLOSE, since another machine may round a mean's last bits
otherwise; the recorded entry is kept). trial adds the one-seed trial run: per reward, the same quote F1 at update
TRIAL_STEP of that reward's seed-TRIAL_SEED run (trial_runs: the run list's run of each reward that the setting's score
holds, finished, not failed, and checked as outcomes checks a run). development adds the development order: fixed calls
from development's outcomes (each reward's runs' values, by the outcome rule with OUTCOME_SE; a tie is no call, since
development did not decide the pair), with no values, so that the tally's bootstrap holds them; none for a reward
development did not train. development-runs writes those outcomes from the development runs' folders (each run's dev
quote F1 after STEPS updates, from its evals.jsonl, with its name and code id). add puts the values of a method that no
command of its own writes in (a JSON file with "method", "items" and "values"); it replaces a method whole, and refuses
those of OWN.

outcomes writes the tally's outcomes file from a run list's training runs of STEPS updates: for each finished run
(its folder has a "done" file), checked to have been made by the lock's code id (--lock) or one that an amendment
allows (--codes, protocol/v2/codes.tsv), not merely by the code that reads it, with the run list's arguments as
train.py writes them into config.json (the evaluation steps it works out included; FREE, which a resumed run may
change, may differ), its setting, reward, seed, test quote F1 (measures.run_measures), name and code id. Beside it
(the same name, .json) it writes the runs not finished, less those that the order of work dropped (--not-run; a
missing file drops none), and every finished run of the list, of any module, that failed (a gradient norm in
steps.jsonl that is not finite), which gives no outcome. long-order reads the runs of LONG updates the same way, leaves
out and names the failed ones, says whether every long run finished and none failed ("complete"), and gives the order
at LONG against the order at STEPS (long_order).

count records, once, after every addendum and before the first counted training run, the counted pairs over the settings
that give pairs that each method of NO_TEST_BELOW (agreement) and the score both call (a tie is a call) and call
differently: the pairs, their count, whether the comparison is a test (at least MIN_PAIRS), and the counted lists of
every setting it was given, the pass/fail-only ones too, with the SHA-256 of lock.json and of each file it read; it
stops if its file holds another count, if a method has no number for a counted reward other than answer only, if the
score has no number for a counted reward, if a setting that gives pairs had its rewards from a model scored on some
items only (--extra-items, recorded by model), or if a predictions file does not keep its locked file (--locked;
check_locked). The frozen copy's pairs are in it when the frozen copy is in H1 at that time (its P committed), and so in
the counted lists: the count stops unless "frozen" is in a setting's list exactly when the score has its P. It records,
per setting, the SHA-256 of each method's entry and of the pass/fail calls, all that the addenda hold before the runs
(method_digests; the trial run, added after them, is left out). With --preview it writes a preview, which decides
nothing; made before lock.json exists (the lock then names it), it checks its inputs against nothing. Without --preview,
the count stops unless every file holds its bar, its pass/fail calls and the starting model's methods (MODEL_METHODS),
unless it is given one file for each setting of --locked and no other, and unless each file's recorded pass/fail calls
are those its data give (same_calls); a --pass-fail-only name must be one of the settings given. It reads the locked
slates (--selection) and the run list (--planned) and stops unless each counted list is its setting's slate, or a
pass/fail-only setting's planned rewards, less the frozen copy without its P (check_lists), and unless the frozen copy
is in every list or in none. Each file the lock names is checked against lock.json's SHA-256 (--lock, check_named), and
the count gives the SHA-256 of every file it read. The tally takes the file (--count) and stops if it is a preview, if
its lists are not the tally's counted lists, if the predictions now give other pairs on them, or if a method's entry or
the pass/fail calls differ from those the count recorded.

tally reads the predictions files (one per setting), each checked against its locked file (--locked: the task, L and
items, the score's and the correlation's values, numbers and pair calls on the locked rewards, and the development order
must be the locked ones), with the locked files and the run list checked against lock.json (--lock); tally.json gives
the SHA-256 of every file it read, lock.json's too. It stops unless each file names its start run (bar_run, written by
bar) and, in a setting that gives pairs, a trial run for every counted reward (trial_runs, written by trial), unless the
trial run, the starting-model version and both forms of reranking (COVERED) have a number for every counted reward, the
outcomes (a TSV: setting, reward, seed, value; the value is the run's test quote F1 after STEPS updates; the runs' code
ids are reported) and the planned runs (a run list, protocol/v2/runs.tsv: its training runs of STEPS updates, by
setting_of and reward_of). Each setting's tally uses every planned seed of its counted cells (setting, reward) once each
has a value for all of them; until then, seeds 1 to k in every counted cell, the same seeds in each, k the largest
number for which every counted cell has values for seeds 1 to k. A setting with fewer than MIN_SEEDS seeds in a cell
leaves the tally, for every method (reported). A value for a seed that is not planned is an error. Settings given as
pass/fail only (hotel) give no pairs. A pair's outcome: the sign of the difference of seed means, or a tie (the pair is
dropped) when the means are fewer than OUTCOME_SE standard errors of the difference apart (rule "se"; rule "welch",
reported beside it, puts the Welch t 97.5% quantile in place of OUTCOME_SE). A predicted tie is wrong. Disagreement
pairs of the score and a method: the pairs not dropped that both call (a tie is a call, None is not) and call
differently. Against the trial run, both are judged on the means of the seeds other than TRIAL_SEED, in the settings
with at least MIN_SEEDS of them.

For each method against the score: the disagreement pairs, how many each gets right, the difference with its bootstrap
interval, an exact one-sided sign test over the pairs where exactly one of the two is right, and the standing: "ahead"
when the score is right on more of at least MIN_PAIRS pairs, the interval lies above 0 and the sign test's p is at most
SIGN_ALPHA; "behind" when the interval lies below 0; else "level". Each method of PROMOTE_AGAINST is a test unless it is
in NO_TEST_BELOW and its recorded count (count) is below MIN_PAIRS. Every setting that gives pairs must have each method
of PROMOTE_AGAINST, and on the command line each of WORDING too (the baselines that set the claims' wording: the
starting-model version, both rerankings, the trial run and the development order); the methods of the tally are those
that all of them have. The score is promoted when it is ahead of
every method that is a test, and not behind any that is not. Reported beside it, for those methods: the verdict with
each counted reward left out in turn (without the MIN_PAIRS minimum); on the pairs of rewards that need no human marks
(MARKS; with it); and per setting, how many of its disagreement pairs each gets right. For every method: the verdict
without the pairs with label recall (RECALL; without the minimum), overall and per setting; of the decided pairs it
calls, how many it and the score call right; and, before any outcome, the counted pairs it calls and those on which it
calls as the score does. The bootstrap draws items per task for the calls and seeds per cell (each generator seeded by
its own name, so the order of the files does not matter); in each draw a call is the sign of the resampled difference,
and predicted ties, fixed calls, dropped pairs and pairs without a call keep their status from the full data. For the
starting-model version (start), the swap test: true when it is ahead of the score by the same standard, the two
exchanged. Per counted pair: its outcome, each method's call, and whether it was right (none when the pair is dropped or
the method makes no call). With the frozen copy counted, its outcome against its predicted place: it contradicts the
place when, in a setting that gives pairs, its pass/fail call is wrong on a decided outcome, or when the score is wrong
(a tie, or no call, is wrong) on more than half of the frozen copy's decided pairs over those settings. Descriptive, per
setting: Kendall's tau-b of each method's numbers against the outcome means, over the rewards it gives a number (with
their count); and, for settings of one task, the pairs decided in opposite directions (two or more: the orders differ).
Given a "bar" method: the recorded pass/fail calls against answer only (BASELINE) in every setting, the pass/fail-only
ones included (the tally stops if a setting has no bar while another has one, if the calls are missing, or if the data
now give other calls; on the command line every setting must have its bar); H2 per setting (it fails when
the score is wrong on two or more decided rewards, however few are decided; otherwise, with fewer than H2_DECIDED
decided, it is no test; else it holds when the score is right on every decided reward, and is right on all but one when
wrong on one; a setting that left the tally reads "left the tally", which is no test too); right of decided over all
settings with its exact binomial interval, and the undecided; and the agreement
baselines' own record (a predicted pass when the interval of their mean lies above 0, a fail when below), reported.

pass-fail gives one setting's pass/fail record alone, from its predictions file, the outcomes and the run list, as the
tally gives it (pass_fail, the seeds chosen by the same rule): for CodiEsp with Llama, which runs after the counted
settings, gives no pairs, has no locked file and is reported apart, descriptive. It stops unless the file has its bar
and the pass/fail calls it recorded, still given by its data; it writes the SHA-256 of the file and the runs' code ids.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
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
MIN_SEEDS = 3  # a setting whose tally would use fewer seeds per cell leaves it
STEPS = 150  # the updates of a counted run
LONG = 450  # the updates of a long run: the order at LONG is read from dev quote F1 at STEPS and LONG (long_order)
MEMORY_ONLY = ("eval_batch", "budget", "checkpointing")  # train.py's arguments that change memory use only
FREE = (
    *MEMORY_ONLY,
    "snapshot_every",
)  # what a run's config may hold apart from its run-list line: train.py's FREE, the
# arguments that a resumed run may change, but the device, which no line names (a run records its GPU)
WORDING = ("start", "rerank16", "rerank1024", "trial", "development")  # the baselines that set the wording: the tally
# command stops unless every setting that gives pairs has them, with the agreement baselines
MIN_PAIRS = 12  # being ahead of a method needs at least this many disagreement pairs with it
SIGN_ALPHA = 0.05  # and the exact one-sided sign test at 1/2 over the pairs where exactly one is right
PROMOTE_AGAINST = ("agreement", "correlation")
NO_TEST_BELOW = ("agreement",)  # a test only with at least MIN_PAIRS predicted disagreement pairs with the score
H2_DECIDED = 3  # H2 needs at least this many decided rewards in a setting
BASELINE = "codes"  # answer only: the pass/fail outcome compares each reward with it
CLOSE = 1e-9  # a recorded call's difference and interval, recomputed, must be within this (the call: exactly)
SAMPLES = 16  # the replies sampled per item in the starting model's passes (curve --model --samples)
DTYPE = "bfloat16"  # the starting model's weights in those passes
COVERED = ("trial", "start", "rerank16", "rerank1024")  # wording baselines: a number for every counted reward
TRIAL_SEED = 1  # the trial run is this seed's run; against it, outcomes are the other seeds' means
TRIAL_STEP = 50
MARKS = frozenset({"human", "exact", "corrupt50", "annotated"})  # rewards built from human marks
RECALL = "recall"  # label recall, added to create pairs: every tally is also reported without it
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


def model_of(setting: str, task: str) -> str:
    """The model of a setting, which setting_of names TASK-MODEL."""
    if not setting.startswith(f"{task}-"):
        raise ValueError(f"the setting {setting} is not named {task}-MODEL")
    return setting.removeprefix(f"{task}-")


def scored_by(extra: Sequence[str], reward: str) -> str | None:
    """The model that scored a reward from a model, from its --extra NAME=MODULE:FACTORY:MODEL (curve.extras); None
    when no spec names the reward, and an error when its spec names no model."""
    for spec in extra:
        name, _, target = spec.partition("=")
        if name == reward:
            model = target.partition(":")[2].partition(":")[2]
            if not model:
                raise ValueError(f"--extra {spec!r} does not name the model that scores {reward}")
            return model
    return None


def check_scorer(d: dict, reward: str, model: str, where: str) -> str | None:
    """A summary's reward from a model (its head's extra) must have been scored with the setting's model."""
    got = scored_by(d.get("extra", []), reward)
    if got is not None and got != model:
        raise ValueError(f"{where}: {reward} was scored with {got}, not the setting's model {model}")
    return got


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
    root: Path, L: int, rewards: Sequence[str], model: str | None = None
) -> tuple[list[list[str]], dict[str, dict[str, Values]], dict[str, str]]:
    """The items, the two model-free methods' values, and the summaries' SHA-256. Only the items that every reward's
    summary has are kept, in the first summary's order. model: the setting's, which must have scored any reward from
    a model."""
    got, digests = {}, {}
    for r in rewards:
        path = root / f"{r}_L{L}.json"
        got[r], digests[path.name] = read_summary(path, L)
        if model is not None:
            check_scorer(got[r], r, model, path.name)
    first = [(x["note"], x["label"]) for x in got[rewards[0]]["per_item"]]
    have = [{(x["note"], x["label"]) for x in got[r]["per_item"]} for r in rewards]
    keys = [k for k in first if all(k in h for h in have)]
    methods: dict[str, dict[str, Values]] = {"score": {}, "correlation": {}}
    for r in rewards:
        methods["score"][r], methods["correlation"][r] = summary_values(got[r], keys)
    return [list(k) for k in keys], methods, digests


def environment() -> dict:
    """Where the numbers were computed: the platform and numpy's build (its BLAS sums a dot product in its own order,
    so the last bits of a value can differ on another machine)."""
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas = {k: blas.get(k) for k in ("name", "version")}
    except Exception:  # an older numpy: no dicts
        blas = None
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas,
    }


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
        "provenance": {
            "code": code_id(),
            "numpy": np.__version__,
            "environment": environment(),
            "summaries": dict(summaries or {}),
        },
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
    model = check_scorer(d, d["reward"], model_of(pred["setting"], task_of(pred)), path.name)
    ends, corr = summary_values(d, pred["items"])
    out = add_reward(pred, "score", d["reward"], pred["items"], ends)
    out = add_reward(out, "correlation", d["reward"], pred["items"], corr)
    out["provenance"] = {**pred["provenance"], "summaries": {**pred["provenance"]["summaries"], path.name: digest}}
    if model is not None:
        out["provenance"]["scored_by"] = {**pred["provenance"].get("scored_by", {}), d["reward"]: model}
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


class FrozenCopy:
    """The frozen copy (frozen.Frozen) as a reward from a model for `model`: each candidate quote scored alone, as
    frozen.for_curves scores it, and each sampled reply's quotes together, as training scores a reply (train.py)."""

    def __init__(self, frozen):
        self.frozen = frozen

    def __call__(self, item, quotes: list[str]) -> list[float]:
        return [q for q, _, _ in self.frozen.scores([(item, (quote,)) for quote in quotes])]

    def replies(self, item, replies: Sequence[Sequence[str]]) -> list[float]:
        return [q for q, _, _ in self.frozen.scores([(item, tuple(r)) for r in replies])]


def frozen_copy(model: str = "", policy=None) -> FrozenCopy:
    """The frozen copy for --extra frozen=evidence.predict:frozen_copy:MODEL, MODEL a name from models.py: the setting's
    model, which must be named (a policy instead, in the tests). The tokens per batch are read as frozen.for_curves
    reads them (EVIDENCE_FROZEN_BUDGET, 32000 by default)."""
    from evidence.frozen import Frozen
    from evidence.lm import Policy
    from evidence.models import resolve

    if policy is None:
        if not model:
            raise ValueError("name the frozen copy's model: --extra frozen=evidence.predict:frozen_copy:MODEL")
        policy = Policy.load(resolve(model))
    return FrozenCopy(Frozen(policy, int(os.environ.get("EVIDENCE_FROZEN_BUDGET", "32000"))))


def reply_scores(name: str, scorer: curve.Scorer, item, replies: Sequence[Sequence[str]]) -> np.ndarray:
    """A reward from a model's score of each sampled reply, the reply's quotes taken together (its replies method)."""
    if not replies:
        return np.zeros(0)
    got = np.asarray(scorer.replies(item, [tuple(r) for r in replies]), dtype=float)  # type: ignore[attr-defined]
    if got.shape != (len(replies),):
        raise ValueError(f"reward {name!r} gave scores of shape {got.shape} for {len(replies)} replies")
    return got


def pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or a.std() <= curve.TIE or b.std() <= curve.TIE:
        return None
    return float(np.corrcoef(a, b)[0, 1])


MODEL_METHODS = ("start", "rerank1024", "rerank16", "agreement")
OWN = ("score", "correlation", "development", "bar", "trial", *MODEL_METHODS)  # what a command of its own writes
# (calls and add-reward, development, bar, trial, model), with its checks: predict add refuses them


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
    on_replies = {r: np.array([v[r] for v in sampled]) for r in on_samples.rewards}
    for name, scorer in cand.extra.items():
        if name in rewards:
            on_replies[name] = reply_scores(name, scorer, x, [parse(t).quotes for t in valid])
    row: dict[str, dict[str, float | None]] = {m: {} for m in MODEL_METHODS}
    for r in rewards:
        if r in scored:
            row["start"][r] = float(np.mean([best_of(math.inf, p, v, s) for v in scored[r]]))
            row["rerank1024"][r] = float(np.mean([best_of(1024, p, v, s) for v in scored[r]]))
        if r in on_replies:
            if not valid:
                row["rerank16"][r], row["agreement"][r] = 0.0, None
                continue
            q = on_replies[r]
            row["rerank16"][r] = float(human[q >= q.max() - curve.TIE].mean())
            row["agreement"][r] = pearson(q, human)
    return row


def model_values(
    task: str,
    files: Sequence[Path],
    rewards: Sequence[str],
    keys: Sequence[Sequence[str]],
    extra: dict[str, curve.Scorer] | None = None,
    extra_items: int | None = None,
) -> dict[str, dict[str, Values]]:
    """The starting model's four methods, per reward, on the given items (none for an item that the files lack). extra:
    rewards from a model (the frozen copy), each scoring the candidates one by one and, with its replies method, the
    valid sampled replies, each reply's quotes together; extra_items: if given, they score only the first that many
    probe items (curve.chosen), and have none on the others."""
    if odd := sorted(n for n, f in (extra or {}).items() if n in rewards and not callable(getattr(f, "replies", None))):
        raise ValueError(f"no score of a whole sampled reply from {', '.join(odd)}: give one with a replies method")
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev", extra)
    if extra_items is None:
        first, plain = set(xs), cand
    else:
        first = {(x.note.id, x.label) for x in curve.chosen("dev", str(extra_items), task)}
        plain = curve.Rewards(task, "dev")
    on_samples = SampleRewards(task, [r for r in rewards if r in SAMPLED])
    got: dict[tuple[str, str], dict] = {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                key = (d["note"], d["label"] if "label" in d else d["code"])  # older files call the label "code"
                row = item_row(d, xs[key], cand if key in first else plain, on_samples, rewards)
                if row is not None:
                    got[key] = row
    out: dict[str, dict[str, Values]] = {}
    for m in MODEL_METHODS:
        names = [r for r in rewards if any(r in v[m] for v in got.values())]
        out[m] = {r: [got[k[0], k[1]][m].get(r) if (k[0], k[1]) in got else None for k in keys] for r in names}
    return out


def per_item_configs(pred: dict, files: Sequence[Path]) -> dict[str, dict]:
    """The config beside each per-item file of curve --model (config_<i>of<n>.json beside candidates_<i>of<n>.jsonl.gz),
    checked against the predictions: the setting's model (not --tiny's small random one) and task, dev's probe, the
    predictions' L, SAMPLES replies sampled per item and weights in DTYPE; and the files must be the shards 0 to n-1
    of one n, so that they cover the probe. Their code id is recorded, not checked: passes made before the lock serve
    (protocol section 7)."""
    task = task_of(pred)
    want = {
        "model": model_of(pred["setting"], task),
        "task": task,
        "split": "dev",
        "items": "probe",
        "L": pred["L"],
        "samples": SAMPLES,
        "dtype": DTYPE,
        "tiny": False,
    }
    out, shards = {}, set()
    for f in files:
        tag = f.name.removeprefix("candidates_").removesuffix(".jsonl.gz")
        path = f.with_name(f"config_{tag}.json")
        if not path.exists():
            raise ValueError(f"{f}: no {path.name} beside it")
        cfg = json.loads(path.read_text())
        for key, value in want.items():
            if cfg.get(key) != value:
                raise ValueError(f"{path}: {key} is {cfg.get(key)!r}, not {value!r}")
        shards.add((cfg.get("shard", 0), cfg.get("shards", 1)))
        out[f.name] = {k: cfg.get(k) for k in ("model", "revision", "dtype", "samples", "code", "shard", "shards")}
    ns = {n for _, n in shards}
    if len(ns) != 1 or {i for i, _ in shards} != set(range(next(iter(ns)))):
        raise ValueError(f"the files are not the shards 0 to n-1 of one n: {sorted(shards)}")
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


def start_line(pred: dict, planned: Path) -> tuple[str, argparse.Namespace]:
    """The setting's start run in the addenda's run list (protocol/v2/addendum.tsv): the one training line of the
    setting's model and task with no update, its name and arguments."""
    lines = [(name, a) for name, a in listed_runs(planned) if a.steps == 0 and setting_of(a) == pred["setting"]]
    if len(lines) != 1:
        raise ValueError(f"{planned}: {len(lines)} lines with no update for {pred['setting']}, not one")
    return lines[0]


def bar_run(run: Path, pred: dict, planned: Path, allowed: Sequence[str]) -> dict:
    """The start run's config.json, checked: the run of the setting's start line (start_line), under that line's
    name, finished, and made with the line's arguments (not --tiny, not another --eval-n, ...) by an allowed code id
    (checked_config, as outcomes checks a run)."""
    name, a = start_line(pred, planned)
    if run.name != name:
        raise ValueError(f"{run}: not {pred['setting']}'s start run, {name} ({planned.name})")
    if not (run / "done").exists():
        raise ValueError(f"{run}: not finished (no done file)")
    return checked_config(run, a, allowed)


def trial_runs(pred: dict, planned: Path, runs: Path, allowed: Sequence[str]) -> dict[str, Path]:
    """The setting's trial runs, reward by reward: the run list's seed-TRIAL_SEED training runs of STEPS updates
    with an outcome (training_runs) of the rewards that the setting's score holds (not the reference arms, which may
    be dropped under a shortage), each finished, not failed, and checked (checked_config)."""
    out, have = {}, set(pred["methods"]["score"]["values"])
    for name, a in training_runs(planned):
        if setting_of(a) != pred["setting"] or a.seed != TRIAL_SEED or reward_of(a) not in have:
            continue
        folder = runs / name
        if not (folder / "done").exists():
            raise ValueError(f"{folder}: {reward_of(a)}'s trial run has not finished")
        if not_finite(folder):
            raise ValueError(f"{folder}: {reward_of(a)}'s trial run failed (a gradient norm that is not finite)")
        checked_config(folder, a, allowed)
        out[reward_of(a)] = folder
    if not out:
        raise ValueError(f"{pred['setting']}: no seed-{TRIAL_SEED} run of {STEPS} updates in {planned}")
    return out


def trial_values(runs: dict[str, Path], task: str, keys: Sequence[Sequence[str]]) -> dict[str, Values]:
    """The trial run's values: per reward, from its seed-TRIAL_SEED run's evaluation at update TRIAL_STEP."""
    out = {}
    for reward, run in runs.items():
        seed = json.loads((run / "config.json").read_text()).get("seed")
        if seed != TRIAL_SEED:
            raise ValueError(f"{run}: seed {seed}, but the trial run is seed {TRIAL_SEED}'s")
        out[reward] = started_values(run, TRIAL_STEP, task, keys)
    return out


DEVELOPMENT = ("codiesp", "Qwen3-4B")  # the task and model of the development runs


def development_runs(folders: Sequence[Path]) -> list[dict]:
    """The development order's outcomes file: for each training run of STEPS updates on CodiEsp with Qwen3-4B, its
    reward, seed, dev quote F1 after STEPS updates (the dev evaluation at that update in its evals.jsonl), name and code
    id; one run per reward and seed, every value over the same number of dev items. The annotated arm's reward is named
    with its count of notes (annotated50): it is not the held-out settings' annotated arm."""
    rows, seen, sizes = [], set(), set()
    for folder in folders:
        config = json.loads((folder / "config.json").read_text())
        got = (config.get("task", "codiesp"), config.get("model"))  # the first runs' configs have no task: CodiEsp
        if got != DEVELOPMENT or config.get("steps") != STEPS:
            raise ValueError(f"{folder}: {got[0]} with {got[1]}, {config.get('steps')} updates; not development's")
        arm = argparse.Namespace(arm=config["arm"], corrupt=config.get("corrupt"))
        reward = f"annotated{config['annotated']}" if config["arm"] == "annotated" else reward_of(arm)
        if (reward, config["seed"]) in seen:
            raise ValueError(f"{folder}: a second run of {reward}, seed {config['seed']}")
        seen.add((reward, config["seed"]))
        evals = [json.loads(line) for line in (folder / "evals.jsonl").read_text().splitlines() if line]
        at = [e for e in evals if e.get("step") == STEPS and e.get("split") == "dev"]
        if len(at) != 1:
            raise ValueError(f"{folder}: {len(at)} dev evaluations after {STEPS} updates")
        sizes.add(at[0]["items"])
        value = at[0]["quote_f1"]
        rows.append(
            {"reward": reward, "seed": config["seed"], "value": value, "run": folder.name, "code": config["code"]}
        )
    if len(sizes) > 1:
        raise ValueError(f"dev evaluations over different numbers of items: {sorted(sizes)}")
    return sorted(rows, key=lambda r: (r["reward"], r["seed"]))


def development(pred: dict, cells: dict[str, Sequence[float]]) -> dict:
    """The predictions with the development order: fixed calls on the pairs of rewards that development trained, from
    their runs' values by the outcome rule, with OUTCOME_SE standard errors whatever rule the tally uses. Where the rule
    gives a tie, development did not decide the pair, and the order makes no call on it (None). No values."""
    names = list(cells)
    pairs = {
        f"{a}|{b}": {
            "call": outcome(cells[a], cells[b]) or None,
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


def standing(score_right: int, method_right: int, n: int, interval: Sequence[float], minimum: int = MIN_PAIRS) -> dict:
    """The score against a method on n disagreement pairs."""
    p = sign_p(score_right, score_right + method_right)
    ahead = n >= minimum and score_right > method_right and interval[0] > 0 and p <= SIGN_ALPHA
    return {"sign_p": p, "standing": "ahead" if ahead else "behind" if interval[1] < 0 else "level"}


Pair = tuple[str, str, str]  # setting, a, b
Planned = dict[tuple[str, str], list[int]]  # (setting, reward) -> its planned seeds


def reward_of(a: argparse.Namespace) -> str:
    """The reward of a training run, as the predictions name it: its arm, but corrupt50 for the corrupt arm at share
    curve.CORRUPT and annotated for the annotated arm."""
    if a.arm == "corrupt":
        if a.corrupt != curve.CORRUPT:
            raise ValueError(f"the corrupt arm at share {a.corrupt}, not {curve.CORRUPT}")
        return "corrupt50"
    return a.arm


def setting_of(a: argparse.Namespace) -> str:
    """The setting of a training run: its task and model joined by a hyphen, as the predictions files name settings."""
    return f"{a.task}-{a.model}"


def listed_runs(path: Path) -> list[tuple[str, argparse.Namespace]]:
    """Every training run of a run list: each one's name and arguments. A run list has one run per line: its name, a
    tab, and the module with its arguments (slurm/runs.sbatch); lines of other modules are not read."""
    from evidence import train  # the training module, for its arguments only

    out = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, args = line.split("\t")
        module, *argv = args.split()
        if module != "train":
            continue
        ap = train.arguments()
        a = train.checked(ap, ap.parse_args([*argv, "--out", name]))
        a.eval_at = train.evaluated_at(a)  # as train.Run writes it into config.json
        out.append((name, a))
    return out


def line_names(path: Path) -> list[str]:
    """The name of every run of a run list, whatever its module (train, sft, ...)."""
    return [line.split("\t")[0] for line in path.read_text().splitlines() if line and not line.startswith("#")]


def training_runs(path: Path) -> list[tuple[str, argparse.Namespace]]:
    """A run list's training runs of STEPS updates with the test evaluation, the ones that have an outcome."""
    return [(name, a) for name, a in listed_runs(path) if a.steps == STEPS and "test" in a.final.split(",")]


def planned_runs(path: Path) -> Planned:
    """(setting, reward) -> the seeds of a run list's training runs that have an outcome (training_runs)."""
    out: Planned = {}
    for _, a in training_runs(path):
        seeds = out.setdefault((setting_of(a), reward_of(a)), [])
        if a.seed in seeds:
            raise ValueError(f"{path}: {setting_of(a)}, {reward_of(a)}, seed {a.seed} is planned twice")
        seeds.append(a.seed)
    return {k: sorted(v) for k, v in out.items()}


def as_config(v):
    """An argument as train.py writes it in a run's config.json."""
    return (
        sorted(v) if isinstance(v, set) else str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v
    )


def not_finite(folder: Path) -> bool:
    """Whether a finished run logged a gradient norm that is not finite (steps.jsonl): such a run failed."""
    lines = (folder / "steps.jsonl").read_text().splitlines()
    return any(not math.isfinite(json.loads(line).get("grad_norm", 0.0)) for line in lines if line)


def read_codes(path: Path | None) -> list[str]:
    """The code ids that amendments allow besides the lock's (protocol/v2/codes.tsv: one per line, the id first, then
    the amendment's date and name, tab-separated; a line that begins with # is a comment, and a blank one is skipped,
    as scripts/ci/check_lock.py reads it). None or a missing file: none."""
    if path is None or not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [x.split("\t")[0].strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


def allowed_codes(lock: Path, codes: Path | None) -> list[str]:
    """The code ids whose runs count: the lock's (protocol/v2/lock.json) and those amendments allow (codes.tsv); not
    the id of the code that reads them, unless it is one of these."""
    return [json.loads(lock.read_text())["code"], *read_codes(codes)]


def checked_config(folder: Path, a: argparse.Namespace, allowed: Sequence[str]) -> dict:
    """A finished run's config.json, checked: made by an allowed code id (allowed_codes: the lock's, or one that an
    amendment allows), with the run list's arguments (FREE, which a resumed run may change, may differ)."""
    if not allowed:
        raise ValueError("no allowed code id: give the lock (and codes.tsv)")
    config = json.loads((folder / "config.json").read_text())
    if config.get("code") not in allowed:
        raise ValueError(f"{folder}: made by code {config.get('code')}, not an allowed one ({', '.join(allowed)})")
    for key, value in vars(a).items():
        if key not in ("out", *FREE) and config.get(key) != as_config(value):
            raise ValueError(f"{folder}: {key} is {config.get(key)!r}, not the run list's {as_config(value)!r}")
    return config


def run_outcomes(
    planned: Path, runs: Path, skipped: Sequence[str], allowed: Sequence[str]
) -> tuple[list[dict], list[str], list[str]]:
    """The outcome of each finished training run of STEPS updates in a run list (training_runs), from its folder in
    runs: its setting, reward, seed, test quote F1 (measures.run_measures' quote_f1, over the yes items with marks),
    name and code id. A run is finished when its folder has a "done" file; it must then have been made by an allowed
    code id, with the run list's arguments (checked_config). Also returned: the runs with an outcome that have not
    finished, less those named in skipped (dropped by the order of work, with their reason, in not_run.tsv); and every
    finished run of the list, of any module (train, sft), that failed, with a gradient norm that is not finite
    (not_finite): it gives no outcome."""
    from evidence import measures

    rows, missing, xs = [], [], {}
    failed = [name for name in line_names(planned) if (runs / name / "done").exists() and not_finite(runs / name)]
    counted = {name for name, _ in training_runs(planned)}
    for name, a in listed_runs(planned):
        folder = runs / name
        if not (folder / "done").exists():
            if name in counted and name not in skipped:
                missing.append(name)
            continue
        if name in failed or name not in counted:
            continue
        config = checked_config(folder, a, allowed)
        if a.task not in xs:
            xs[a.task] = measures.yes_items("test", a.task)
        got = measures.run_measures(folder, "test", a.task, xs[a.task], None)
        rows.append(
            {
                "setting": setting_of(a),
                "reward": reward_of(a),
                "seed": a.seed,
                "value": got["quote_f1"],
                "run": name,
                "code": config["code"],
            }
        )
    return rows, missing, failed


def outcome_codes(path: Path, setting: str | None = None) -> dict[str, int]:
    """How many runs of an outcomes file (of one setting, if given) each code id made."""
    with path.open(newline="") as f:
        rows = [row for row in csv.DictReader(f, delimiter="\t") if setting is None or row["setting"] == setting]
    codes = [row.get("code") or "not recorded" for row in rows]
    return {c: codes.count(c) for c in sorted(set(codes))}


def long_order(planned: Path, runs: Path, allowed: Sequence[str]) -> dict:
    """The order at LONG updates (protocol/v2/PROTOCOL.md, section 10), from a run list's training runs of LONG
    updates: each finished run's dev quote F1 after STEPS and after LONG updates (its evals.jsonl, the evaluations
    along the way); per setting, each reward's values at the two, over the seeds finished in every one of the
    setting's long cells; and for each pair, its outcome at each (the outcome rule, OUTCOME_SE standard errors). The
    order differs when a pair is decided in opposite directions at STEPS and at LONG. Runs not finished, and finished
    runs that failed (not_finite, left out), are listed; "complete" says that every long run finished and none failed,
    without which the protocol words every claim "at 150 updates"."""
    cells: dict[str, dict[str, dict[int, tuple[float, float]]]] = {}
    missing, failed, planned_long = [], [], 0
    for name, a in listed_runs(planned):
        if a.steps != LONG:
            continue
        planned_long += 1
        folder = runs / name
        if not (folder / "done").exists():
            missing.append(name)
            continue
        if not_finite(folder):
            failed.append(name)
            continue
        checked_config(folder, a, allowed)
        evals = [json.loads(line) for line in (folder / "evals.jsonl").read_text().splitlines() if line]
        at = {}
        for step in (STEPS, LONG):
            got = [e["quote_f1"] for e in evals if e.get("step") == step and e.get("split") == "dev"]
            if len(got) != 1:
                raise ValueError(f"{folder}: {len(got)} dev evaluations after {step} updates")
            at[step] = got[0]
        cells.setdefault(setting_of(a), {}).setdefault(reward_of(a), {})[a.seed] = (at[STEPS], at[LONG])
    out: dict = {
        "settings": {},
        "planned": planned_long,
        "not_finished": missing,
        "failed": failed,
        "complete": planned_long > 0 and not missing and not failed,
        "differs": False,
    }
    for s, rewards in sorted(cells.items()):
        seeds = sorted(set.intersection(*(set(v) for v in rewards.values())))
        values = {
            r: {"seeds": seeds, **{f"at_{k}": [v[x][i] for x in seeds] for i, k in enumerate((STEPS, LONG))}}
            for r, v in rewards.items()
        }
        pairs, opposite = {}, []
        for x, y in itertools.combinations(sorted(values), 2):
            o = {
                f"at_{k}": outcome(values[x][f"at_{k}"], values[y][f"at_{k}"]) if len(seeds) >= 2 else 0
                for k in (STEPS, LONG)
            }
            pairs[f"{x}|{y}"] = o
            if o[f"at_{STEPS}"] * o[f"at_{LONG}"] == -1:
                opposite.append(f"{x}|{y}")
        out["settings"][s] = {"rewards": values, "pairs": pairs, "opposite": opposite}
        out["differs"] = out["differs"] or bool(opposite)
    return out


def seeds_used(outcomes: Cells, counted: dict[str, list[str]], planned: Planned) -> tuple[Cells, dict[str, dict]]:
    """Per setting, the values that its tally uses (the module docstring's rule) and how they were chosen: complete
    (every planned seed), or k (seeds 1 to k of each cell). A setting that leaves the tally gives no cells."""
    used: Cells = {}
    report = {}
    for s, rewards in counted.items():
        plans = {}
        for r in rewards:
            plans[r] = planned.get((s, r), [])
            if not plans[r]:
                raise ValueError(f"no planned runs of {s}, {r}")
            if extra := sorted(set(outcomes.get((s, r), {})) - set(plans[r])):
                raise ValueError(f"{s}, {r}: values for seeds that are not planned: {extra}")
        have = {r: set(outcomes.get((s, r), {})) for r in rewards}
        if all(set(p) <= have[r] for r, p in plans.items()):
            k, chosen = None, plans
        else:
            k = 0
            while k < min(map(len, plans.values())) and all(set(p[: k + 1]) <= have[r] for r, p in plans.items()):
                k += 1
            chosen = {r: p[:k] for r, p in plans.items()}
        fewest = min(map(len, chosen.values()))
        report[s] = {"complete": k is None, "k": k, "in_tally": fewest >= MIN_SEEDS}
        if fewest >= MIN_SEEDS:
            used |= {(s, r): {seed: outcomes[s, r][seed] for seed in p} for r, p in chosen.items()}
    return used, report


def disagreement_count(
    preds: Sequence[dict], counted: dict[str, list[str]], pass_fail_only: Sequence[str] = ()
) -> dict:
    """For each method of NO_TEST_BELOW, before any outcome: the counted pairs, over the settings that give pairs, that
    it and the score both call (a predicted tie is a call) and call differently; their count; and whether its
    comparison is a test (at least MIN_PAIRS). Recorded once (`predict count`), after every addendum and before the
    first counted training run; the tally stops if its own count differs. The counted lists of every setting, the
    pass/fail-only ones too, are recorded with it. Rather than count fewer pairs, it stops if a method has no number
    for a counted reward other than answer only (its pass with the starting model is missing, or gave no value); if
    the score has no number for a counted reward; if the frozen copy is in a setting's counted list and the score has
    no values for it, or the other way round (it is in H1 exactly when its P was committed in time, and a P committed
    late stays out of the predictions files); or if a setting that gives pairs had its rewards from a model scored on
    some items only (--extra-items, which is hotel's alone). With it, each setting's method_digests, so that the tally
    can tell whether an addendum changed after the count."""
    by_setting = {p["setting"]: p for p in preds}
    settings = sorted(s for s in by_setting if s not in pass_fail_only)
    if len({"frozen" in counted[s] for s in by_setting}) > 1:
        raise ValueError("the frozen copy is in H1 in every setting or in none: it is in some counted lists only")
    for s, p in sorted(by_setting.items()):
        numbers = p["methods"]["score"]["numbers"]
        if lacking := [r for r in counted[s] if numbers.get(r) is None]:
            raise ValueError(f"{s}: the score has no values for {', '.join(lacking)}")
        if (numbers.get("frozen") is not None) != ("frozen" in counted[s]):
            raise ValueError(
                f"{s}: the frozen copy is in the counted list exactly when the score has its P"
                f" ({'it has' if numbers.get('frozen') is not None else 'it has not'})"
            )
        if s in settings and p.get("provenance", {}).get("extra_items") is not None:
            raise ValueError(f"{s}: its rewards from a model were scored on some items only (--extra-items)")
    out = {}
    for m in NO_TEST_BELOW:
        pairs = []
        for s in settings:
            methods = by_setting[s]["methods"]
            if m not in methods:
                raise ValueError(f"{s}: no {m} to count")
            have = methods[m].get("numbers") or {}
            if lacking := [r for r in counted[s] if r != BASELINE and have.get(r) is None]:
                raise ValueError(f"{s}: {m} has no values for {', '.join(lacking)} (its pass is missing)")
            for a, b in itertools.combinations(counted[s], 2):
                c, d = pair_call(methods[m]["pairs"], a, b), pair_call(methods["score"]["pairs"], a, b)
                if c is not None and d is not None and c != d:
                    pairs.append(f"{s}:{a}|{b}")
        out[m] = {"pairs": pairs, "count": len(pairs), "test": len(pairs) >= MIN_PAIRS}
    return {
        "methods": out,
        "counted": {s: list(counted[s]) for s in settings},
        "pass_fail_only": {s: list(counted[s]) for s in sorted(pass_fail_only)},
        "digests": {s: method_digests(p) for s, p in sorted(by_setting.items())},
    }


def check_lists(
    preds: Sequence[dict],
    counted: dict[str, list[str]],
    pass_fail_only: Sequence[str],
    slates: dict[str, Sequence[str]],
    plan: Planned,
) -> None:
    """Stops unless each setting's counted list is what the lock fixed: a setting that gives pairs, its locked slate
    (protocol/v2/selection/<setting>.json); a pass/fail-only one, the rewards the run list plans for it; in each, less
    the frozen copy when the score has no P for it (outside H1). The order does not matter."""
    for p in sorted(preds, key=lambda p: p["setting"]):
        s = p["setting"]
        if s in pass_fail_only:
            want = {r for x, r in plan if x == s}
        elif s in slates:
            want = set(slates[s])
        else:
            raise ValueError(f"{s}: no locked slate (protocol/v2/selection/{s}.json)")
        if p["methods"]["score"]["numbers"].get("frozen") is None:
            want.discard("frozen")
        if set(counted[s]) != want:
            missing, extra = sorted(want - set(counted[s])), sorted(set(counted[s]) - want)
            raise ValueError(f"{s}: the counted list is not the locked one (missing: {missing}; not in it: {extra})")


AFTER_RUNS = ("trial",)  # the methods added to the addenda after the runs, which the count's digests leave out


def method_digests(pred: dict) -> dict[str, str]:
    """The SHA-256 of each method's entry (its values, numbers, calls and anything else it holds) but those of
    AFTER_RUNS, and of the pass/fail calls ("pass_fail"), as canonical JSON (sorted keys)."""

    def digest(v) -> str:
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    out = {m: digest(v) for m, v in sorted(pred["methods"].items()) if m not in AFTER_RUNS}
    if "pass_fail" in pred:
        out["pass_fail"] = digest(pred["pass_fail"])
    return out


def check_locked(pred: dict, locked: dict) -> None:
    """Stops unless a setting's predictions keep what its locked file (protocol/v2/predictions/<setting>.json) fixed:
    the task, L and items; the score's and the equal-weight correlation's values and numbers of every locked reward
    (the values exactly, as the addenda copy them; the numbers within CLOSE, as adding a reward computes them again,
    perhaps on another machine), and their calls on pairs of locked rewards (the same pairs, with the same calls);
    and the development order. What the addenda add (rewards, methods, the bar) is not compared."""
    s = pred["setting"]
    if locked.get("setting") != s:
        raise ValueError(f"{s}: the locked file is that of {locked.get('setting')}")
    for key in ("task", "L"):
        if pred.get(key) != locked.get(key):
            raise ValueError(f"{s}: the {key} is not the locked one")
    if pred["items"] != locked["items"]:
        raise ValueError(f"{s}: the items are not the locked ones")
    for m in ("score", "correlation"):
        mine, theirs = pred["methods"].get(m) or {}, locked["methods"][m]
        for r, v in theirs["values"].items():
            if (mine.get("values") or {}).get(r) != v:
                raise ValueError(f"{s}: {m}'s values of {r} are not the locked ones")
            got, fixed_n = (mine.get("numbers") or {}).get(r), theirs["numbers"].get(r)
            if (got is None) != (fixed_n is None) or (got is not None and not abs(got - fixed_n) <= CLOSE):
                raise ValueError(f"{s}: {m}'s number of {r} is not the locked one")
        rewards = set(theirs["values"])
        fixed = {k: c["call"] for k, c in theirs["pairs"].items()}
        held = {k: c["call"] for k, c in (mine.get("pairs") or {}).items() if set(k.split("|")) <= rewards}
        for k in sorted(fixed.keys() | held.keys()):
            if k not in fixed:
                raise ValueError(f"{s}: {m} has an entry for {k}, which the locked file lacks")
            if k not in held or held[k] != fixed[k]:
                raise ValueError(f"{s}: {m}'s call on {k} is not the locked one")
    if pred["methods"].get("development") != locked["methods"].get("development"):
        raise ValueError(f"{s}: the development order is not the locked one")


def tally(
    preds: Sequence[dict],
    outcomes: Cells,
    counted: dict[str, list[str]],
    planned: Planned,
    rule: str = "se",
    pass_fail_only: Sequence[str] = (),
    count: dict | None = None,
    locked: dict[str, dict] | None = None,
) -> dict:
    """counted: per setting, the counted rewards (no reference reward). pass_fail_only: settings that give no pairs.
    count: the count of predicted disagreement pairs as recorded before the runs (disagreement_count); needed when a
    method of NO_TEST_BELOW is in the predictions, and it must be what the predictions give; a preview decides
    nothing. locked: each setting's locked predictions, which its file must keep (check_locked)."""
    by_setting = {p["setting"]: p for p in preds}
    if len(by_setting) != len(preds):
        raise ValueError("two predictions files for one setting")
    if locked is not None:
        for s, p in by_setting.items():
            if s not in locked:
                raise ValueError(f"{s}: no locked predictions")
            check_locked(p, locked[s])
    if unknown := set(pass_fail_only) - set(by_setting):
        raise ValueError(f"pass/fail-only settings without predictions: {', '.join(sorted(unknown))}")
    settings = sorted(s for s in by_setting if s not in pass_fail_only)
    if not settings:
        raise ValueError("no setting gives pairs")
    methods = sorted(m for m in set.intersection(*(set(by_setting[s]["methods"]) for s in settings)) if m != "bar")
    if "score" not in methods:
        raise ValueError("every predictions file needs the score")
    if lacking := sorted({m for s in settings for m in PROMOTE_AGAINST if m not in by_setting[s]["methods"]}):
        raise ValueError(f"a setting that gives pairs lacks {', '.join(lacking)}")
    if testable := [m for m in NO_TEST_BELOW if m in methods]:
        if count is None:
            raise ValueError("give the count of predicted disagreement pairs recorded before the runs (predict count)")
        if count.get("preview"):
            raise ValueError(
                "the count given is a preview, which decides nothing: give the count made after the addenda"
            )
        lists, theirs = count["counted"], count.get("pass_fail_only", {})
        if (
            set(lists) != set(settings)
            or any(set(lists[s]) != set(counted[s]) for s in settings)
            or set(theirs) != set(pass_fail_only)
            or any(set(theirs[s]) != set(counted[s]) for s in pass_fail_only)
        ):
            raise ValueError("the recorded count's settings or rewards are not those the tally counts")
        now = disagreement_count(preds, {**lists, **theirs}, pass_fail_only)
        for m in testable:
            if count["methods"].get(m) != now["methods"][m]:
                raise ValueError(f"{m}: the predicted disagreement pairs are not those recorded before the runs")
        recorded = count.get("digests")
        if recorded is None:
            raise ValueError("the count records no digests of the addenda (make it with predict count)")
        for s in sorted(by_setting):
            mine, theirs_d = now["digests"][s], recorded.get(s, {})
            if changed := sorted(k for k in mine.keys() | theirs_d.keys() if mine.get(k) != theirs_d.get(k)):
                raise ValueError(f"{s}: changed since the count: {', '.join(changed)}")

    def decided(cells: Cells) -> dict[Pair, int]:
        return {
            (s, a, b): outcome(list(cells[s, a].values()), list(cells[s, b].values()), rule)
            for s in settings
            for a, b in itertools.combinations(counted[s], 2)
            if (s, a) in cells and (s, b) in cells
        }

    def predicted_call(m: str, k: Pair) -> int | None:
        return pair_call(by_setting[k[0]]["methods"][m]["pairs"], k[1], k[2])

    used, seeds = seeds_used(outcomes, counted, planned)
    cells = {k: v for k, v in used.items() if k[0] in settings}
    outs = decided(cells)
    calls = {m: {k: predicted_call(m, k) for k in outs} for m in methods}
    kept = [k for k, o in outs.items() if o != 0]
    every = [(s, a, b) for s in settings for a, b in itertools.combinations(counted[s], 2)]
    result: dict = {
        "rule": rule,
        "seeds": seeds,
        "pairs": len(outs),
        "dropped": sum(o == 0 for o in outs.values()),
        "methods": {
            m: {
                "right": sum(calls[m][k] == outs[k] for k in kept),
                "of": len(kept),
                "calls": sum(calls[m][k] is not None for k in kept),
                # of the decided pairs it calls, how many it and the score call right
                "on_its_calls": {
                    "pairs": sum(calls[m][k] is not None for k in kept),
                    "method_right": sum(calls[m][k] is not None and calls[m][k] == outs[k] for k in kept),
                    "score_right": sum(calls[m][k] is not None and calls["score"][k] == outs[k] for k in kept),
                },
                # before any outcome: the counted pairs it calls, those on which it calls as the score does, and those
                # that it and the score call differently
                "called_pairs": sum(predicted_call(m, k) is not None for k in every),
                "agrees_with_score": sum(
                    (c := predicted_call(m, k)) is not None and c == predicted_call("score", k) for k in every
                ),
                "predicted_disagreements": sum(
                    (c := predicted_call(m, k)) is not None and (d := predicted_call("score", k)) is not None and c != d
                    for k in every
                ),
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

        def verdict(subset: Sequence[Pair], minimum: int = MIN_PAIRS) -> dict:
            boots = sum((each[k] for k in subset), np.zeros(DRAWS))
            interval = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
            sr, mr = sum(right_s[k] for k in subset), sum(right_m[k] for k in subset)
            return {
                "pairs": len(subset),
                "score_right": sr,
                "method_right": mr,
                "difference": sr - mr,
                "interval": interval,
                **standing(sr, mr, len(subset), interval, minimum),
            }

        def per_setting(subset: Sequence[Pair]) -> dict:
            out = {}
            for s in settings:
                mine = [k for k in subset if k[0] == s]
                sr, mr = sum(right_s[k] for k in mine), sum(right_m[k] for k in mine)
                out[s] = {"pairs": len(mine), "score_right": sr, "method_right": mr, "method_better": mr > sr}
            return out

        got = {"disagreement_pairs": [f"{s}:{a}|{b}" for s, a, b in differ], **verdict(differ)}
        no_recall = [k for k in differ if RECALL not in k[1:]]  # without the 12-pair minimum, as leaving one out
        got["without_recall"] = {**verdict(no_recall, 0), "per_setting": per_setting(no_recall)}
        if m == "start":  # the swap test: the starting-model version ahead of the score, by the same standard
            flipped = [-got["interval"][1], -got["interval"][0]]
            got["swap"] = standing(got["method_right"], got["score_right"], len(differ), flipped)["standing"] == "ahead"
        if m in PROMOTE_AGAINST:
            test = m not in NO_TEST_BELOW or count["methods"][m]["test"]
            got["test"] = test
            got["promoted"] = got["standing"] == "ahead" if test else got["standing"] != "behind"
            rewards = sorted({r for s in settings for r in counted[s]})
            got["leave_one_out"] = {r: verdict([k for k in differ if r not in k[1:]], 0) for r in rewards}
            got["mark_free"] = verdict([k for k in differ if not set(k[1:]) & MARKS])
            got["per_setting"] = per_setting(differ)
        return got

    besides = {k: {seed: v for seed, v in c.items() if seed != TRIAL_SEED} for k, c in cells.items()}
    fewest = {s: min(len(c) for k, c in besides.items() if k[0] == s) for s in {k[0] for k in besides}}
    trial_cells = {k: c for k, c in besides.items() if fewest[k[0]] >= MIN_SEEDS}
    for m in methods:
        if m == "score":
            continue
        if m == "trial":
            result["methods"][m]["against_score"] = versus(m, decided(trial_cells), trial_cells, "/trial")
            result["methods"][m]["settings"] = sorted({s for s, _ in trial_cells})
        else:
            result["methods"][m]["against_score"] = versus(m, outs, cells, "")
    against = [result["methods"][m]["against_score"] for m in PROMOTE_AGAINST if m in result["methods"]]
    result["promoted"] = len(against) == len(PROMOTE_AGAINST) and all(v["promoted"] for v in against)
    result["count"] = None if not testable else {"counted": count["counted"], "methods": count["methods"]}

    # descriptive
    means = {k: float(np.mean(list(v.values()))) for k, v in cells.items()}
    result["tau"] = {}
    for s in settings:
        have = [r for r in counted[s] if (s, r) in cells]
        result["tau"][s] = {}
        for m in methods:
            numbers = by_setting[s]["methods"][m]["numbers"]
            ranked = [r for r in have if numbers.get(r) is not None]
            if len(ranked) >= 2:
                tau = kendall_tau_b([numbers[r] for r in ranked], [means[s, r] for r in ranked])
                result["tau"][s][m] = {"tau": tau, "n": len(ranked)}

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
    result["pass_fail"] = pass_fail(preds, used, counted, rule, [s for s, v in seeds.items() if not v["in_tally"]])

    # every counted pair: its outcome, each method's call and whether it was right (a predicted tie is wrong)
    result["pair_record"] = [
        {
            "setting": s,
            "pair": f"{a}|{b}",
            "outcome": o,
            "calls": {m: calls[m][s, a, b] for m in methods},
            "right": {m: None if o == 0 or calls[m][s, a, b] is None else calls[m][s, a, b] == o for m in methods},
        }
        for (s, a, b), o in outs.items()
    ]
    if any("frozen" in counted[s] for s in settings):  # the frozen copy's outcome against its predicted place
        decided_frozen = [(k, o) for k, o in outs.items() if o != 0 and "frozen" in k[1:]]
        score_wrong = sum(calls["score"][k] != o for k, o in decided_frozen)  # a tie, or no call, is wrong
        bar_wrong = [
            s
            for s in settings
            if result["pass_fail"]["settings"].get(s, {}).get("rewards", {}).get("frozen", {}).get("right") is False
        ]
        result["frozen"] = {
            "decided_pairs": len(decided_frozen),
            "score_wrong": score_wrong,
            "pass_fail_wrong_in": bar_wrong,
            "contradicts": bool(bar_wrong) or 2 * score_wrong > len(decided_frozen),
        }
    return result


def pass_fail_calls(pred: dict) -> dict:
    """A setting's predicted pass/fail calls, recorded in its addendum before the count (CodiEsp with Llama's: before
    its first training run; each command that saves predictions with a bar records them):
    for each reward but answer only, the score's call on (its values, the bar), +1 a pass, -1 a fail, 0 a predicted tie
    (wrong whatever happens); and for each agreement baseline the predictions have, its call on (its values, 0). Paired
    item-bootstrap intervals, drawn as SEED/<task>/bar."""
    if "bar" not in pred["methods"]:
        raise ValueError(f"{pred['setting']}: no bar (predict bar first)")
    bar = next(iter(pred["methods"]["bar"]["values"].values()))
    idx = draws(len(pred["items"]), f"{SEED}/{task_of(pred)}/bar")
    zeros: Values = [0.0] * len(pred["items"])
    out = {"score": {r: call(v, bar, idx) for r, v in pred["methods"]["score"]["values"].items() if r != BASELINE}}
    for m in PROMOTE_AGAINST:
        if m in pred["methods"]:
            out[m] = {r: call(v, zeros, idx) for r, v in (pred["methods"][m].get("values") or {}).items()}
    return out


def same_call(a: dict | None, b: dict | None) -> bool:
    """Two entries of call() agree: the same call, and the difference and interval within CLOSE (another machine may
    round the last bits of a mean otherwise)."""
    if a is None or b is None:
        return a is b

    def close(x, y) -> bool:
        if x is None or y is None:
            return x is y
        if isinstance(x, list) or isinstance(y, list):
            return isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and all(map(close, x, y))
        return abs(x - y) <= CLOSE

    return a.keys() == b.keys() and a["call"] == b["call"] and all(close(a[k], b[k]) for k in a if k != "call")


def same_calls(a: dict, b: dict) -> bool:
    """Two sets of pass/fail calls (pass_fail_calls) agree, entry by entry (same_call)."""
    return a.keys() == b.keys() and all(
        a[m].keys() == b[m].keys() and all(same_call(a[m][r], b[m][r]) for r in a[m]) for m in a
    )


def with_pass_fail(pred: dict) -> dict:
    """The predictions with their pass/fail calls recorded (pass_fail_calls). A recorded call never changes: a reward
    or baseline added later gets its own call, an error comes if one already recorded would now be different
    (same_call), and the recorded entries are kept as they were."""
    now, old = pass_fail_calls(pred), pred.get("pass_fail") or {}
    for m, rows in old.items():
        for r, c in rows.items():
            if not same_call(now.get(m, {}).get(r), c):
                raise ValueError(f"{pred['setting']}: {m}'s recorded pass/fail call for {r} would change")
    return {**pred, "pass_fail": {m: {**rows, **old.get(m, {})} for m, rows in now.items()}}


def pass_fail(
    preds: Sequence[dict], cells: Cells, counted: dict[str, list[str]], rule: str = "se", left: Sequence[str] = ()
) -> dict:
    """Per setting with a "bar" method: each reward's predicted pass (+1), fail (-1) or tie (0, wrong), as its addendum
    recorded it (with_pass_fail; an error if the data now give other calls), and its outcome against answer only (0:
    dropped); H2's verdict; and the agreement baselines' record. Over all settings: right of decided, with its exact
    interval. cells: the values that the tallies use (seeds_used); a setting without them has no decided reward. left:
    the settings that left the tally (fewer than MIN_SEEDS seeds in a cell): their verdict is "left the tally", which
    is no test, told apart from too few decided rewards."""
    out: dict = {"settings": {}}
    total_right = total_of = total_undecided = 0
    lacking = [p["setting"] for p in preds if "bar" not in p["methods"]]
    if lacking and len(lacking) < len(preds):  # a setting without its bar would leave H2 without a word
        raise ValueError(f"no bar for {', '.join(lacking)}: every setting's addendum records one")
    for p in preds:
        s = p["setting"]
        if "bar" not in p["methods"]:
            continue
        if "pass_fail" not in p:
            raise ValueError(f"{s}: no recorded pass/fail calls (predict bar records them, in the addendum)")
        if not same_calls(p["pass_fail"], pass_fail_calls(p)):
            raise ValueError(f"{s}: the pass/fail calls are not those the addendum recorded")
        recorded = p["pass_fail"]
        base = cells.get((s, BASELINE), {})
        rows, theirs = {}, {m: {} for m in PROMOTE_AGAINST if m in p["methods"]}
        for r in counted[s]:
            cell = cells.get((s, r), {})
            if r == BASELINE or not cell or not base:
                continue
            happened = outcome(list(cell.values()), list(base.values()), rule)
            predicted = recorded["score"][r]["call"]
            rows[r] = {
                "predicted": predicted,
                "outcome": happened,
                "right": None if happened == 0 else predicted == happened,
            }
            for m in theirs:
                c = recorded[m][r]["call"] if r in recorded[m] else None
                theirs[m][r] = {"predicted": c, "right": None if happened == 0 or c is None else c == happened}
        judged = [v["right"] for v in rows.values() if v["right"] is not None]
        wrong = [r for r, v in rows.items() if v["right"] is False]
        if s in left:
            verdict = "left the tally"
        elif len(wrong) >= 2:  # two wrong calls fail, however few are decided
            verdict = "fails"
        elif len(judged) < H2_DECIDED:
            verdict = "no test"
        else:
            verdict = "holds" if not wrong else "all but one"
        undecided = sum(r != BASELINE for r in counted[s]) - len(judged)
        out["settings"][s] = {
            "rewards": rows,
            "right": sum(judged),
            "of": len(judged),
            "undecided": undecided,
            "wrong": wrong,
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
        total_right, total_of, total_undecided = (
            total_right + sum(judged),
            total_of + len(judged),
            total_undecided + undecided,
        )
    out["right"], out["of"], out["interval"] = total_right, total_of, binomial_interval(total_right, total_of)
    out["undecided"] = total_undecided
    return out


# -- the command line --------------------------------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_named(lock: Path, path: Path) -> str:
    """Stops unless a file is one that the lock (protocol/v2/lock.json, two folders below the repository's root)
    names, with the SHA-256 it names; gives that SHA-256."""
    if not lock.exists():
        raise SystemExit(f"{lock}: no lock (before the lock, the count is a preview: --preview)")
    root = lock.resolve().parents[2]
    try:
        rel = path.resolve().relative_to(root).as_posix()
    except ValueError:
        raise SystemExit(f"{path}: not in the repository of {lock}") from None
    named = json.loads(lock.read_text()).get("files", {})
    if rel not in named:
        raise SystemExit(f"{rel}: not a file that {lock} names")
    got = sha256_of(path)
    if got != named[rel]:
        raise SystemExit(f"{rel}: not the file that {lock} names (its SHA-256 differs)")
    return got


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
    m.add_argument("--extra", nargs="*", default=[], help="rewards from a model: NAME=MODULE:FACTORY[:ARG]")
    m.add_argument("--extra-items", type=int, help="score the rewards from a model on the first N probe items only")
    b = sub.add_parser("bar", help="the pass bar, from the setting's start run (update 0), and the pass/fail calls")
    b.add_argument("--predictions", type=Path, required=True)
    b.add_argument("--run", type=Path, required=True, help="the setting's start run (addendum.tsv: <setting>_start)")
    b.add_argument("--planned", type=Path, required=True, help="the addenda's run list (protocol/v2/addendum.tsv)")
    b.add_argument("--lock", type=Path, required=True, help="the lock, whose code id the run needs")
    b.add_argument("--codes", type=Path, help="code ids that amendments allow (protocol/v2/codes.tsv)")
    t = sub.add_parser("trial", help="the one-seed trial run, from each reward's seed-1 run at update 50")
    t.add_argument("--predictions", type=Path, required=True)
    t.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    t.add_argument("--runs", type=Path, required=True, help="the folder of the runs (results/v2/runs)")
    t.add_argument("--lock", type=Path, required=True, help="the lock, whose code id the runs need")
    t.add_argument("--codes", type=Path, help="code ids that amendments allow (protocol/v2/codes.tsv)")
    v = sub.add_parser("development", help="the development order: fixed calls from development's outcomes")
    v.add_argument("--predictions", type=Path, required=True)
    v.add_argument("--outcomes", type=Path, required=True, help="a TSV: reward, seed, value")
    d = sub.add_parser("add", help="another method's values (replacing a method of that name whole)")
    d.add_argument("--predictions", type=Path, required=True)
    d.add_argument("--values", type=Path, required=True)
    w = sub.add_parser("development-runs", help="the development order's outcomes file, from its training runs")
    w.add_argument("--runs", type=Path, nargs="+", required=True, help="the run folders (config.json, evals.jsonl)")
    w.add_argument("--out", type=Path, required=True)
    o = sub.add_parser("outcomes", help="the outcomes file of the tally, from the finished runs of a run list")
    o.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    o.add_argument("--runs", type=Path, required=True, help="the folder of the runs (results/v2/runs)")
    o.add_argument("--not-run", type=Path, help="the runs the order of work dropped (protocol/v2/not_run.tsv)")
    o.add_argument(
        "--lock", type=Path, required=True, help="the lock, whose code id the runs need (protocol/v2/lock.json)"
    )
    o.add_argument("--codes", type=Path, help="code ids that amendments allow (protocol/v2/codes.tsv)")
    o.add_argument("--out", type=Path, required=True, help="the outcomes (TSV); beside it, .json: the runs left out")
    g = sub.add_parser("long-order", help="the order at 450 updates against 150, from the long runs' dev quote F1")
    g.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    g.add_argument("--runs", type=Path, required=True, help="the folder of the runs (results/v2/runs)")
    g.add_argument(
        "--lock", type=Path, required=True, help="the lock, whose code id the runs need (protocol/v2/lock.json)"
    )
    g.add_argument("--codes", type=Path, help="code ids that amendments allow (protocol/v2/codes.tsv)")
    g.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("count", help="the predicted disagreement pairs that decide whether agreement is a test")
    k.add_argument("--predictions", type=Path, nargs="+", required=True)
    k.add_argument("--locked", type=Path, required=True, help="the locked predictions (protocol/v2/predictions)")
    k.add_argument("--selection", type=Path, required=True, help="the locked slates (protocol/v2/selection)")
    k.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    k.add_argument("--lock", type=Path, required=True, help="the lock, which names those files (protocol/v2/lock.json)")
    k.add_argument("--counted", action="append", required=True, help="a,b,c for every setting, or SETTING=a,b,c")
    k.add_argument("--pass-fail-only", action="append", default=[], help="a setting tested on pass/fail only")
    k.add_argument(
        "--preview",
        action="store_true",
        help="a preview, which decides nothing (the tally refuses it); before the lock, --lock may not exist yet",
    )
    k.add_argument("--out", type=Path, required=True, help="written once: an error if it holds another count")
    y = sub.add_parser("tally", help="the predictions against the outcomes")
    y.add_argument("--predictions", type=Path, nargs="+", required=True)
    y.add_argument("--locked", type=Path, required=True, help="the locked predictions (protocol/v2/predictions)")
    y.add_argument("--outcomes", type=Path, required=True)
    y.add_argument("--counted", action="append", required=True, help="a,b,c for every setting, or SETTING=a,b,c")
    y.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    y.add_argument("--pass-fail-only", action="append", default=[], help="a setting tested on pass/fail only")
    y.add_argument("--count", type=Path, help="the count as recorded before the runs (predict count)")
    y.add_argument("--lock", type=Path, required=True, help="the lock, which names the locked files and the run list")
    y.add_argument("--rule", choices=("se", "welch"), default="se")
    y.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("pass-fail", help="one setting's pass/fail record alone (CodiEsp with Llama), descriptive")
    f.add_argument("--predictions", type=Path, required=True, help="the setting's file, with its bar and calls")
    f.add_argument("--outcomes", type=Path, required=True)
    f.add_argument("--planned", type=Path, required=True, help="the run list (protocol/v2/runs.tsv)")
    f.add_argument("--lock", type=Path, required=True, help="the lock, which names the run list")
    f.add_argument("--counted", required=True, help="the setting's rewards, joined by commas")
    f.add_argument("--rule", choices=("se", "welch"), default="se")
    f.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    def named(path: Path) -> str:
        """The SHA-256 of a file the lock names, checked against it; before the lock (a count preview, which the lock
        then names), checked against nothing."""
        return sha256_of(path) if before_lock else check_named(a.lock, path)

    before_lock = a.command == "count" and a.preview and not a.lock.exists()

    def locked_files(preds: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
        """Each setting's locked predictions, from --locked (an error if one is missing), and the SHA-256 of each file
        read, to be set beside the lock's."""
        out, digests = {}, {}
        for p in preds:
            path = a.locked / f"{p['setting']}.json"
            if not path.exists():
                raise SystemExit(f"{path}: no locked predictions for {p['setting']}")
            digests[path.as_posix()] = named(path)  # the file the lock names, and no other
            out[p["setting"]] = json.loads(path.read_bytes())
        return out, digests

    def save(pred: dict, what: str) -> None:
        if "bar" in pred["methods"]:
            pred = with_pass_fail(pred)
            what += f"; pass/fail calls of {', '.join(pred['pass_fail'])}"
        a.predictions.write_text(json.dumps(pred, indent=1) + "\n")
        print(f"{pred['setting']}: {what}")

    if a.command == "calls":
        rewards = a.rewards.split(",")
        items, methods, digests = from_summaries(a.summaries, a.L, rewards, model_of(a.setting, a.task))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(predictions(a.setting, a.task, items, methods, digests, a.L), indent=1) + "\n")
        print(f"{a.setting}: {len(items)} items, {len(rewards)} rewards -> {a.out}")
        return
    if a.command == "development-runs":
        rows = development_runs(a.runs)
        with a.out.open("w", newline="") as f:
            w = csv.DictWriter(f, ["reward", "seed", "value", "run", "code"], delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} development runs of {len({r['reward'] for r in rows})} rewards -> {a.out}")
        return
    if a.command == "outcomes":
        skipped = []
        if a.not_run is not None and a.not_run.exists():
            skipped = [line.split("\t")[0] for line in a.not_run.read_text().splitlines() if line and line[0] != "#"]
        elif a.not_run is not None:
            print(f"{a.not_run} does not exist: no run was dropped by the order of work")
        allowed = allowed_codes(a.lock, a.codes)
        planned_sha = check_named(a.lock, a.planned)
        rows, missing, failed = run_outcomes(a.planned, a.runs, skipped, allowed)
        with a.out.open("w", newline="") as f:
            names = ["setting", "reward", "seed", "value", "run", "code"]
            w = csv.DictWriter(f, names, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        left = {
            "not_finished": missing,
            "failed": failed,
            "skipped": skipped,
            "allowed_codes": allowed,
            "inputs": {
                "planned": {a.planned.as_posix(): planned_sha},
                "not_run": {a.not_run.as_posix(): sha256_of(a.not_run)} if a.not_run and a.not_run.exists() else {},
            },
        }
        a.out.with_suffix(".json").write_text(json.dumps(left, indent=1) + "\n")
        print(
            f"{len(rows)} finished runs -> {a.out}; not finished: {len(missing)}"
            + (f" ({', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''})" if missing else "")
            + (f"; failed (a gradient norm that is not finite): {', '.join(failed)}" if failed else "")
        )
        return
    if a.command == "long-order":
        planned_sha = check_named(a.lock, a.planned)
        got = long_order(a.planned, a.runs, allowed_codes(a.lock, a.codes))
        got["inputs"] = {"planned": {a.planned.as_posix(): planned_sha}}
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        for s, v in got["settings"].items():
            print(f"{s}: opposite at {STEPS} and {LONG} updates: {', '.join(v['opposite']) or 'none'}")
        print(
            f"the order at {LONG} updates differs: {got['differs']}; complete: {got['complete']} (not finished:"
            f" {len(got['not_finished'])}, failed: {len(got['failed'])})"
        )
        return
    if a.command == "count":
        preds = [json.loads(p.read_text()) for p in a.predictions]
        if odd := sorted(set(a.pass_fail_only) - {p["setting"] for p in preds}):
            raise SystemExit(f"--pass-fail-only names a setting whose file is not given: {', '.join(odd)}")
        if not a.preview and (
            lacking := sorted(
                f"{p['setting']}: {m}"
                for p in preds
                for m in ("bar", *MODEL_METHODS)
                if m not in p["methods"] or (m == "bar" and "pass_fail" not in p)
            )
        ):
            raise SystemExit(
                f"the count comes after every addendum (each file with its bar, its recorded pass/fail calls and the"
                f" starting model's baselines); missing: {lacking}. Before that, --preview"
            )
        locked, digests = locked_files(preds)
        for s, lock in locked.items():
            check_locked(next(p for p in preds if p["setting"] == s), lock)
        if not a.preview:
            given, want = sorted(p["setting"] for p in preds), sorted(f.stem for f in a.locked.glob("*.json"))
            if given != want:
                raise SystemExit(
                    f"the count takes one file for each locked setting ({', '.join(want)}), and no other; given:"
                    f" {', '.join(given)}"
                )
            if changed := [p["setting"] for p in preds if not same_calls(p["pass_fail"], pass_fail_calls(p))]:
                raise SystemExit(f"the pass/fail calls are not those the addendum recorded: {', '.join(changed)}")
        counted = counted_lists(a.counted, [p["setting"] for p in preds])
        planned_sha = named(a.planned)
        slates, selection = {}, {}
        for p in preds:
            path = a.selection / f"{p['setting']}.json"
            if p["setting"] not in a.pass_fail_only:
                if not path.exists():
                    raise SystemExit(f"{path}: no locked slate for {p['setting']}")
                selection[path.as_posix()] = named(path)
                slates[p["setting"]] = json.loads(path.read_text())["slate"]
        check_lists(preds, counted, a.pass_fail_only, slates, planned_runs(a.planned))
        got = {
            "provenance": {
                "code": code_id(),
                "lock": {a.lock.as_posix(): sha256_of(a.lock)} if a.lock.exists() else {},
                "predictions": {p.as_posix(): sha256_of(p) for p in a.predictions},
                "locked": digests,
                "selection": selection,
                "planned": {a.planned.as_posix(): planned_sha},
            },
            "preview": a.preview,
            "before_lock": before_lock,  # a preview made before lock.json existed: its inputs checked against nothing
            **disagreement_count(preds, counted, a.pass_fail_only),
        }
        if a.out.exists():
            old = json.loads(a.out.read_text())
            if {k: v for k, v in old.items() if k != "provenance"} != {
                k: v for k, v in got.items() if k != "provenance"
            }:
                raise SystemExit(f"{a.out} holds another count: it is recorded once")
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        for m, v in got["methods"].items():
            print(
                f"{m}: {v['count']} predicted disagreement pairs with the score: {'a test' if v['test'] else 'no test'}"
            )
        return
    if a.command == "tally":
        preds = [json.loads(p.read_text()) for p in a.predictions]
        if lacking := [p["setting"] for p in preds if "bar" not in p["methods"]]:
            raise SystemExit(f"no bar for {', '.join(lacking)}: every setting's addendum records one (predict bar)")
        if lacking := sorted(
            f"{p['setting']}: {m}"
            for p in preds
            if p["setting"] not in a.pass_fail_only
            for m in (*PROMOTE_AGAINST, *WORDING)
            if m not in p["methods"]
        ):
            raise SystemExit(f"a setting that gives pairs lacks a baseline the protocol words its claims by: {lacking}")
        counted = counted_lists(a.counted, [p["setting"] for p in preds])
        if lacking := sorted(
            f"{p['setting']}: {m} for {r}"
            for p in preds
            if p["setting"] not in a.pass_fail_only
            for m in COVERED
            for r in counted[p["setting"]]
            if (p["methods"][m].get("numbers") or {}).get(r) is None
        ):
            raise SystemExit(
                f"a baseline the protocol words its claims by has no number for a counted reward: {lacking}"
            )
        unnamed = [f"{p['setting']}: its start run (predict bar)" for p in preds if "bar_run" not in p["provenance"]]
        unnamed += [
            f"{p['setting']}: {r}'s trial run (predict trial)"
            for p in preds
            if p["setting"] not in a.pass_fail_only
            for r in counted[p["setting"]]
            if r not in (p["provenance"].get("trial_runs") or {})
        ]
        if unnamed:
            raise SystemExit(f"a file does not name the run its bar or trial run comes from: {unnamed}")
        count = json.loads(a.count.read_text()) if a.count else None
        planned_sha = check_named(a.lock, a.planned)
        outcomes, plan = read_outcomes(a.outcomes), planned_runs(a.planned)
        locked, digests = locked_files(preds)
        got = tally(preds, outcomes, counted, plan, a.rule, a.pass_fail_only, count, locked)
        got["codes"] = outcome_codes(a.outcomes)  # the number of runs that gave an outcome, per code id
        got["locked"] = digests  # the locked files read, each checked against the lock
        got["inputs"] = {  # every other file the tally read
            "lock": {a.lock.as_posix(): sha256_of(a.lock)},
            "predictions": {p.as_posix(): sha256_of(p) for p in a.predictions},
            "outcomes": {a.outcomes.as_posix(): sha256_of(a.outcomes)},
            "count": {a.count.as_posix(): sha256_of(a.count)} if a.count else {},
            "planned": {a.planned.as_posix(): planned_sha},
        }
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
    if a.command == "pass-fail":
        raw = a.predictions.read_bytes()
        pred = json.loads(raw)
        s = pred["setting"]
        if "bar" not in pred["methods"] or "pass_fail" not in pred:
            raise SystemExit(f"{s}: no bar or no recorded pass/fail calls (predict bar records both)")
        if "bar_run" not in pred["provenance"]:
            raise SystemExit(f"{s}: the file does not name the start run its bar comes from (predict bar)")
        counted = {s: a.counted.split(",")}
        if BASELINE not in counted[s]:
            raise SystemExit(f"--counted needs {BASELINE}, which the outcome compares each reward with")
        if lacking := [r for r in counted[s] if r != BASELINE and r not in pred["pass_fail"]["score"]]:
            raise SystemExit(f"{s}: no recorded pass/fail call for {', '.join(lacking)}")
        planned_sha = check_named(a.lock, a.planned)
        outcomes = read_outcomes(a.outcomes)
        cells, seeds = seeds_used({k: v for k, v in outcomes.items() if k[0] == s}, counted, planned_runs(a.planned))
        got = pass_fail([pred], cells, counted, a.rule, [x for x, v in seeds.items() if not v["in_tally"]])
        got = {
            "setting": s,
            "predictions": {"file": a.predictions.name, "sha256": hashlib.sha256(raw).hexdigest()},
            "inputs": {
                "lock": {a.lock.as_posix(): sha256_of(a.lock)},
                "outcomes": {a.outcomes.as_posix(): sha256_of(a.outcomes)},
                "planned": {a.planned.as_posix(): planned_sha},
            },
            "counted": counted[s],
            "rule": a.rule,
            "seeds": seeds[s],
            "codes": outcome_codes(a.outcomes, s),  # the code id of each of the setting's runs that gave an outcome
            **got,
        }
        a.out.write_text(json.dumps(got, indent=1) + "\n")
        row = got["settings"].get(s, {})
        print(f"{s}: right {row.get('right', 0)}/{row.get('of', 0)}, undecided {row.get('undecided')}: {row.get('h2')}")
        return
    pred = json.loads(a.predictions.read_text())
    if a.command == "add-reward":
        save(add_summary(pred, a.summary), f"added {a.summary.name} to score and correlation")
    elif a.command == "model":
        files = curve.matching(a.files)
        if not files:
            raise SystemExit(f"no files match {a.files}")
        model = model_of(pred["setting"], task_of(pred))
        configs = per_item_configs(pred, files)
        for spec in a.extra:
            name = spec.partition("=")[0]
            if scored_by(a.extra, name) != model:
                raise SystemExit(f"--extra {spec!r}: score {name} with the setting's model, {model}")
        extra = curve.extras(a.extra)
        got = model_values(task_of(pred), files, a.rewards.split(","), pred["items"], extra, a.extra_items)
        for method, values in got.items():
            pred = add(pred, method, pred["items"], values)
        pred["provenance"] = {
            **pred["provenance"],
            "model_files": configs,
            "model_extra": list(a.extra),
            "extra_items": a.extra_items,
        }
        save(pred, f"added {', '.join(MODEL_METHODS)} from {len(files)} files")
    elif a.command == "bar":
        planned_sha = check_named(a.lock, a.planned)
        config = bar_run(a.run, pred, a.planned, allowed_codes(a.lock, a.codes))
        pred = add(pred, "bar", pred["items"], {"bar": started_values(a.run, 0, task_of(pred), pred["items"])})
        pred["provenance"] = {
            **pred["provenance"],
            "bar_run": {"name": a.run.name, "code": config["code"], "planned": {a.planned.as_posix(): planned_sha}},
        }
        save(pred, f"bar from {a.run.name}")
    elif a.command == "trial":
        check_named(a.lock, a.planned)
        runs = trial_runs(pred, a.planned, a.runs, allowed_codes(a.lock, a.codes))
        pred = add(pred, "trial", pred["items"], trial_values(runs, task_of(pred), pred["items"]))
        pred["provenance"] = {**pred["provenance"], "trial_runs": {r: f.name for r, f in sorted(runs.items())}}
        save(pred, f"trial run of {len(runs)} rewards")
    elif a.command == "development":
        cells: dict[str, list[float]] = {}
        with a.outcomes.open(newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                cells.setdefault(row["reward"], []).append(float(row["value"]))
        save(development(pred, cells), f"development order of {len(cells)} rewards")
    else:
        v = json.loads(a.values.read_text())
        if v["method"] in OWN:
            raise SystemExit(f"{v['method']}: a command of its own writes it, with its checks (predict add: {OWN})")
        save(add(pred, v["method"], v["items"], v["values"]), f"added {v['method']}")


if __name__ == "__main__":
    main()
