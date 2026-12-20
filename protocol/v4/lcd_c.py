"""lcd_c.py: protocol v4, section 5. It validates the training checks on development probes, counts c (and c200),
applies the fixed fallback rule, and writes the dated addendum that lcd_read.py reads and rebuilds.

usage: python lcd_c.py DEDUP CHECK100 --job100 ID --minutes100 M --out ADDENDUM.json
                       [--check200 FOLDER --job200 ID --minutes200 M] [--check-only]

DEDUP is dedup_lcd.json from lcd_dedup.py. n_v is its development kept count and n_h its held-out kept count. No
argument overrides them. A CHECK folder is a training run with config.json and evals/0000.json, 0025, ... up to its
last update.
- Each check's config.json must be section 5's check (check_spec): Qwen3-4B (the exact id), seed 1, lr 5e-5, 16
  problems of 8 replies an update, 1,024 tokens, no reward shuffling, 100 or 200 updates, greedy evaluations every 25
  updates from 0. Any difference stops the script.
- c: kept development probes whose greedy reply fails at update 0 and passes at update 100 of the 100-update check.
- c200: the same at update 200 of the 200-update check, counted against that check's own update 0. Its count at
  update 100 is reported, not used.
- E[m] = count x (n_h / n_v) x 48/62. F30 and F16 are the least counts with E[m] >= 30 and E[m] >= 16. Both are
  computed in exact fractions: F30 = ceil(38.75 n_v / n_h), F16 = ceil((62/3) n_v / n_h).
- Steps: 1 if c >= F30 (H = 100; order H1, H3, H2). Otherwise step 2 needs c200: if c200 >= F30, H = 200 with the
  same order. Otherwise, if max(c, c200) >= F16, step 3: H is the horizon with the larger count (100 on a tie) and
  the order is H1, H2. Otherwise step 4: no held-out run. Under step 1 a 200-update check, if given, is reported only.
- Each check given needs its job id and its minutes (section 7.2). lcd_read.py requires the ids to be the check jobs
  locked in jobs_prelock.json, with the state COMPLETED and the output path of the folder read. No decision uses the
  minutes.
- If step 2 applies and no 200-update check is given, nothing is written (exit 3).
- --check-only validates the inputs and prints the decision, writing nothing. Section 7.1 runs it on the real checks
  before the lock, which confirms QWEN, LR and the CFG names the checks use against a real config.json. The checks
  are Qwen runs, so they cannot confirm LLAMA or CFG's sampling fields (sample_at, sample_n, end_sample): section
  7.1's format rehearsal confirms those, from a real Llama run and a real short run (lcd_read.py --rehearse).
lcd_read.py imports is01(), same(), now_et(), QWEN, LLAMA, LR, CFG, config_diff(), check_files() and build() from this
file, and rebuilds the addendum with build() to check it.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
from fractions import Fraction

RATIO = Fraction(48, 62)  # MBPP: outcome 16 against the single seeds' mean 62/3 (27, 15 and 20 solved)
EVERY = 25                # the checks evaluate every 25 updates
# Model ids as numeric.py's config.json writes them, matched exactly ("Qwen3-4B-Base" is not "Qwen3-4B"). The rates
# file of the base-rate job records "Qwen3-4B" (DEV_RESULTS.md section 5); --check-only confirms QWEN at the lock, and
# the format rehearsal's Llama run confirms LLAMA (section 7.1).
QWEN, LLAMA, LR = "Qwen3-4B", "Llama-3.1-8B-Instruct", 5e-5
# numeric.py's config.json field names. --check-only confirms those a check's config.json holds; the format rehearsal
# confirms the sampling fields (sample_at, sample_n, end_sample) from a real short run and real training runs.
CFG = {"model": "model", "seed": "seed", "lr": "lr", "steps": "steps", "prompts": "prompts", "k": "k",
       "max_new": "max_new", "shuffle": "shuffle_reward", "eval_at": "eval_at", "sample_at": "sample_at",
       "sample_n": "sample_n", "end_sample": "end_sample"}


def is01(x):
    """A reply's score: 0 or 1, as a JSON integer or boolean; never a float or null."""
    return x is True or x is False or (type(x) is int and x in (0, 1))


def same(v, want):
    """A config or made_with value against the required one: booleans by identity, numbers to 1e-9, lists element by
    element, everything else (model ids included) by exact equality."""
    if isinstance(want, bool):
        return v is want
    if isinstance(want, (int, float)):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isclose(v, want, rel_tol=1e-9)
    if isinstance(want, list):
        return isinstance(v, list) and len(v) == len(want) and all(same(a, b) for a, b in zip(v, want))
    return v == want


def now_et():
    """The time now, US Eastern, with its UTC offset (UTC if the time-zone data is absent)."""
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/New_York")
    except Exception:
        tz = datetime.timezone.utc
    return datetime.datetime.now(tz).isoformat(timespec="seconds")


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _no_constant(x):
    raise ValueError(f"non-finite number {x}")


def _load(path):
    with open(path, "rb") as f:
        return json.loads(f.read(), parse_constant=_no_constant)


def floor_for(target, n_h, n_v):
    """The least count c with c x (n_h/n_v) x 48/62 >= target, in exact arithmetic."""
    return math.ceil(Fraction(target) / RATIO * Fraction(n_v, n_h))


def expected_m(count, n_h, n_v):
    return round(float(count * Fraction(n_h, n_v) * RATIO), 6)


def decide(c, c200, n_h, n_v):
    """Section 5's steps. c200 is None until the 200-update check is read. 'final' is False only while step 2
    waits for c200."""
    F30, F16 = floor_for(30, n_h, n_v), floor_for(16, n_h, n_v)
    d = {"n_h": n_h, "n_v": n_v, "c": c, "c200": c200, "F30": F30, "F16": F16}
    if c >= F30:
        d.update(step=1, H=100, order=["H1", "H3", "H2"], held_out_runs=True, count_at_H=c)
    elif c200 is None:
        d.update(step=2, H=None, order=None, held_out_runs=None, count_at_H=None)
    elif c200 >= F30:
        d.update(step=2, H=200, order=["H1", "H3", "H2"], held_out_runs=True, count_at_H=c200)
    elif max(c, c200) >= F16:
        H = 100 if c >= c200 else 200  # the horizon with the larger count; 100 on a tie
        d.update(step=3, H=H, order=["H1", "H2"], held_out_runs=True, count_at_H=c if H == 100 else c200)
    else:
        d.update(step=4, H=None, order=None, held_out_runs=False, count_at_H=None)
    d["E_m"] = None if d["count_at_H"] is None else expected_m(d["count_at_H"], n_h, n_v)
    d["final"] = d["held_out_runs"] is not None
    return d


def check_spec(last):
    """Section 5's training check, in the reader's terms (CFG maps them to config.json's names)."""
    return {"model": QWEN, "seed": 1, "lr": LR, "steps": last, "prompts": 16, "k": 8, "max_new": 1024,
            "shuffle": False, "eval_at": list(range(0, last + 1, EVERY))}


def config_diff(d, spec):
    """The keys of spec on which config d differs (a key absent from d differs)."""
    return [k for k, v in spec.items() if CFG[k] not in d or not same(d[CFG[k]], v)]


def eval_files(last):
    return [f"evals/{u:04d}.json" for u in range(0, last + 1, EVERY)]


def check_files(last):
    """A check's files that the addendum hashes and lcd_read.py finds in the manifest."""
    return ["config.json"] + eval_files(last)


def check_config(folder, last, what):
    d = _load(os.path.join(folder, "config.json"))
    if not isinstance(d, dict):
        raise ValueError(f"{what}: config.json is not an object")
    bad = config_diff(d, check_spec(last))
    if bad:
        raise ValueError(f"{what}: configuration differs from section 5's check in {', '.join(bad)}")


def fixed_counts(folder, ids, last):
    """A check's greedy evaluations at 0, 25, ..., last, checked on the kept development ids. Returns
    ({update: count failing at 0 and passing there}, {update: count passing}). Raises ValueError if invalid."""
    if not ids:
        raise ValueError("no kept development probes")
    right = {}
    for rel in eval_files(last):
        d = _load(os.path.join(folder, rel))
        if not isinstance(d, dict):
            raise ValueError(f"{rel}: not an object")
        row = {}
        for i in ids:
            r = d.get(i)
            if not isinstance(r, dict) or not is01(r.get("right")):
                raise ValueError(f"{rel}: probe {i} is absent or its right is not 0/1")
            row[i] = int(r["right"])
        right[int(rel[6:10])] = row
    fixed = {u: sum(1 for i in ids if not right[0][i] and right[u][i]) for u in right if u}
    passing = {u: sum(right[u].values()) for u in right}
    return fixed, passing


def minutes_ok(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def job_records(jobs, with200):
    """The checks' job records: exactly "100" (and "200" when the 200-update check is given), each a job id and
    finite, non-negative minutes."""
    want = ["100", "200"] if with200 else ["100"]
    if not isinstance(jobs, dict) or sorted(jobs) != want:
        raise ValueError(f"job records: the checks given need exactly the records {', '.join(want)}")
    out = {}
    for k in want:
        j = jobs[k]
        if not (isinstance(j, dict) and set(j) == {"job", "minutes"} and isinstance(j["job"], str) and j["job"]
                and minutes_ok(j["minutes"])):
            raise ValueError(f"job record {k}: needs a job id and finite, non-negative minutes")
        out[k] = {"job": j["job"], "minutes": j["minutes"]}
    return out


def build(dedup, check100, check200=None, jobs=None, written=None):
    """The addendum record. `written` is given by lcd_read.py when it rebuilds an addendum, and by synthetic sets (a
    fixed time keeps their outputs identical). Raises ValueError (or OSError) on any invalid input."""
    dd = _load(dedup)
    if not isinstance(dd, dict) or not isinstance(dd.get("dev"), dict) or not isinstance(dd.get("held"), dict):
        raise ValueError("dedup_lcd.json: no dev or held part")
    dev, held = dd["dev"].get("kept"), dd["held"].get("kept")
    for name, x in (("development", dev), ("held-out", held)):
        if not isinstance(x, list) or len(set(x)) != len(x):
            raise ValueError(f"dedup_lcd.json: the {name} kept list is not a list of distinct ids")
    if dd.get("n_v") != len(dev) or dd.get("n_h") != len(held):
        raise ValueError("dedup_lcd.json: n_h or n_v is not the kept count")
    n_v, n_h = len(dev), len(held)
    jobs = job_records(jobs, bool(check200))
    check_config(check100, 100, "check100")
    if check200:
        check_config(check200, 200, "check200")
    f100, p100 = fixed_counts(check100, dev, 100)
    f200 = p200 = None
    if check200:
        f200, p200 = fixed_counts(check200, dev, 200)
    d = decide(f100[100], None if f200 is None else f200[200], n_h, n_v)
    return {
        "protocol": "v4, section 5",
        "written": written or now_et(),
        "lcd_c_sha256": file_sha(os.path.abspath(__file__)),
        "inputs": {"dedup": file_sha(dedup),
                   "check100": {r: file_sha(os.path.join(check100, r)) for r in check_files(100)},
                   "check200": None if not check200 else
                   {r: file_sha(os.path.join(check200, r)) for r in check_files(200)}},
        "decision": d,
        "reported": {"check100": {"fixed_by_update": f100, "passing_by_update": p100},
                     "check200": None if f200 is None else {"fixed_by_update": f200, "passing_by_update": p200,
                                                            "c200_at_100": f200[100]},
                     "jobs": jobs}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dedup")
    ap.add_argument("check100")
    ap.add_argument("--out")
    ap.add_argument("--job100", required=True)
    ap.add_argument("--minutes100", type=float, required=True)
    ap.add_argument("--check200")
    ap.add_argument("--job200")
    ap.add_argument("--minutes200", type=float)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not (a.check200 is None) == (a.job200 is None) == (a.minutes200 is None):
        ap.error("--check200, --job200 and --minutes200 go together")
    if not a.check_only and not a.out:
        ap.error("--out is required unless --check-only")
    jobs = {"100": {"job": a.job100, "minutes": a.minutes100}}
    if a.check200:
        jobs["200"] = {"job": a.job200, "minutes": a.minutes200}
    try:
        rec = build(a.dedup, a.check100, a.check200, jobs)
    except (ValueError, OSError, KeyError, TypeError) as e:
        sys.exit(f"stop: {e}")
    d = rec["decision"]
    print(f"kept probes: development n_v = {d['n_v']}, held-out n_h = {d['n_h']}")
    print("checks' configurations: section 5's check; jobs " + ", ".join(
        f"{k}-update {j['job']} ({j['minutes']} minutes)" for k, j in rec["reported"]["jobs"].items()))
    for name in ("check100", "check200"):
        r = rec["reported"][name]
        if r:
            print(f"{name}: passing by update {r['passing_by_update']}; failing at 0 and passing by update "
                  f"{r['fixed_by_update']}")
    print(f"c = {d['c']}; c200 = {d['c200']}; F30 = {d['F30']}, F16 = {d['F16']}")
    if not d["final"]:
        print("section 5 step 2: run the 200-update check on development probes (seed 1, same settings, evaluations "
              "every 25), then rerun with --check200. Nothing written.")
        sys.exit(0 if a.check_only else 3)
    print(f"step {d['step']}: " + (f"H = {d['H']}; order {', '.join(d['order'])}; E[m] = {d['E_m']}"
                                   if d["held_out_runs"] else "no held-out run; the probes stay unread")
          + ("; the 200-update check is reported only" if d["step"] == 1 and a.check200 else ""))
    if a.check_only:
        print("--check-only: the inputs are valid; nothing written")
        return
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"wrote {a.out} (sha256 {file_sha(a.out)})")


if __name__ == "__main__":
    main()
