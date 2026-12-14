#!/usr/bin/env python3
"""Protocol v2's held-out results in the form the paper reports them: every number and word that its sentences and
tables take, read from what the locked commands wrote (protocol/v2/PROTOCOL.md, sections 7 and 11).

    python scripts/report_v2.py --tally results/v2/tally.json --predictions protocol/v2/addenda/<setting>.json ... \
        --count protocol/v2/addenda/count.json --outcomes <the outcomes file> --planned protocol/v2/runs.tsv \
        [--out results/v2]
    python scripts/report_v2.py ... --check     fail if a written file is not what the inputs give

Writes, into --out:
- numbers.json: each held-out number or word by the key that the paper gives it (its \\Slot{k}{key}), as text; the
  lock's numbers (lk_, lock_numbers: from the locked files, each checked against lock.json, and the data); the
  exploratory study's (x_, exploratory and share_numbers: from the committed files of results/explore/); and the
  design's constants (d_, design_numbers: from the locked run list and selection files, and the code the lock names);
- tables.json: the rows of the order test's table ("order") and of the pass/fail table ("passfail"), and the
  appendix's tables of the exploratory study's runs and pairs ("explore_runs", "explore_pairs": exploratory_tables),
  in the form of report.py's tables (head, left, rows, and groups over the columns, bands before rows);
- figures.json: what the figures draw: "order", Figure 1's right half (figure_order).

The inputs must be those the tally read: the tally by the outcome rule that the paper reports (se), and every setting's
file, the count, the outcomes file and the run list, each with the SHA-256 that the tally recorded. Nothing that the
tally computed is computed again for a number: the order test's records, standings, intervals and p-values, and the
pass/fail record are the tally's (predict tally). Read from the settings' files is only what the tally does not write,
all of it known before any outcome: each measure's predicted orders on the order test's pairs (the contested columns,
checked against the tally's count of them); whether the order seen in the exploratory study makes the score's call on
every pair it orders; and the rewards between the two points, those whose pass/fail call and whose score's call against
the verdict-only reward are strict and opposite (the rewards scored between the two points with a predicted tie in
either call are counted apart). Read from the outcomes file and the run list is only what Figure 1 draws: the means
over the values the tally used (predict.seeds_used, checked against the tally's seeds), and the pairs' outcomes, which
must be those of the tally's pair record. The day the addenda were complete is the author date, US Eastern, of the
commit that first added the count's file, whose content (its provenance aside) must be the file's now. An input that
lacks something a key needs stops the script, so no key is left empty; "—" marks a value that does not apply, as for a
setting that left the test. Intervals are rounded outward.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import itertools
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

from evidence import curve, pool, predict

ROOT = Path(__file__).resolve().parents[1]
RULE = "se"  # the outcome rule of the tally that the paper reports (the Welch tally is reported beside it)
NAMES = {  # predict's methods, by the paper's names for them (protocol v2's names table)
    "score": "the score",
    "correlation": "agreement over all candidates",
    "agreement": "agreement on the starting model's samples",
    "rerank16": "best of 16 samples",
    "rerank1024": "best of 1,024 in closed form",
    "trial": "the trial run",
    "start": "the weighted score",
    "development": "the order seen in the exploratory study",
}
REWARDS = {  # the rewards, by the names of the paper's tables (protocol v2's names table, without the article)
    "codes": "verdict-only reward",
    "plant": "label reward",
    "brevity": "brevity",
    "exact": "exact-match reward",
    "corrupt50": "half-corrupted marks",
    "frozen": "frozen-copy reward",
    "logodds": "log-odds reward",
    "ratio": "frequency-ratio reward",
    "mix25": "label reward + .25 brevity",
    "mix50": "label reward + .5 brevity",
    "lead": "first-words reward",
    "description": "description overlap",
    "sentence": "key-sentence reward",
    "recall": "key-word recall",
    "human": "human-marks reward",
    "permuted": "shuffled-label reward",
    "annotated": "marked-subset reward",
    "annotated50": "marked-subset reward",  # the exploratory study's: 50 marked training notes (development.tsv)
}
OTHERS = ("frozen", "human", "permuted", "annotated50")  # the exploratory runs of rewards that Table 2 leaves out
TABLE3 = ("score", "correlation", "agreement", "rerank16", "trial")  # the order test's table, in its order
SETTINGS = {  # each setting: the suffix of its keys in the paper, and its name in the paper's tables
    "toxicspans-Qwen3-4B": ("tq", "ToxicSpans, Qwen3-4B"),
    "toxicspans-Llama-3.1-8B-Instruct": ("tl", "ToxicSpans, Llama-3.1-8B-Instruct"),
    "hatexplain-Qwen3-4B": ("hx", "HateXplain, Qwen3-4B"),
    "hotel-Qwen3-4B": ("ho", "hotel reviews, Qwen3-4B"),
}
VERDICTS = {  # predict.pass_fail's result in a setting, in the paper's words ("dropped out" for "left the test")
    "holds": "holds",
    "all but one": "all but one",
    "fails": "fails",
    "no test": "not tested",
    "left the tally": "dropped out",
}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
NONE = "—"  # a value that does not apply
EASTERN = ZoneInfo("America/New_York")
HOTEL = "hotel-Qwen3-4B"
# hotel's frozen copy scores the first 50 probe pairs in the order drawn (protocol v2 section 4; slurm/addenda.sbatch,
# --extra-items 50)
FROZEN_ITEMS = 50
TABLE2 = ("exact", "plant", "corrupt50", "description", "codes", "brevity")  # the exploratory study's Table 2, in order
SHORT = {"corrupt50": "corrupt"}  # a reward's name in the x_ keys, where it is not its own
EXPLORE = "results/explore/predictions/codiesp-Qwen3-4B.json"  # CodiEsp's predictions (results/explore/README.md)
SHARE = "results/explore/share_codiesp.json"  # the share on CodiEsp's exploratory runs (results/explore/README.md)
# a code id covers the files that decide the runs and their evaluation, not the analysis code (predict.py, curve.py,
# pool.py, share.py): results/explore/README.md names the commits that made each file
COVERS = "(the code id covers the files that decide the runs)"
ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


def word(n: int) -> str:
    """A count in words, for the counts the paper spells out; a count it has no word for stops the report."""
    if n not in WORDS:
        raise SystemExit(f"a count of {n}, which the paper's wording does not take")
    return WORDS[n]


def hold(claims: dict[str, bool]) -> None:
    """Stop unless each sentence the paper says of these numbers holds: each claim names where the paper says it."""
    if failed := [claim for claim, ok in claims.items() if not ok]:
        raise SystemExit("not as the paper says: " + "; ".join(failed))


def signed(s: str) -> str:
    """A minus sign, not a hyphen."""
    return s.replace("-", "−")


def exact(x: float | Fraction | Decimal) -> Decimal:
    """x as a decimal: a fraction exactly (to 28 digits), a float (numpy's too) by its shortest form, so that a value
    such as .285 rounds as written."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(repr(float(x)))


def written(x: float) -> Fraction:
    """A float as written, by its shortest form (.285 as 57/200), exactly: for means and differences of values."""
    return Fraction(repr(float(x)))


def average(values) -> Fraction:
    """The mean of values as written (written), exactly, so that it rounds as the mean of the written values does."""
    values = list(values)
    return sum((written(v) for v in values), Fraction(0)) / len(values)


def rounded(x: float | Fraction | Decimal, k: int) -> str:
    """x with k decimals, halves rounded away from zero."""
    return f"{exact(x).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP):.{k}f}"


def decimals(x: float | Fraction, k: int = 2) -> str:
    """k decimals, without a leading zero: .79, 1.00, −.05 (halves rounded away from zero, as in percent); a value
    that rounds to zero has no sign."""
    s = rounded(x, k)
    if s.startswith("-") and not s.strip("-0."):
        s = s[1:]
    return signed(s.replace("0.", ".", 1) if s.lstrip("-").startswith("0.") else s)


def outward(x: float, k: int, up: bool) -> float:
    """x rounded to k decimals away from the inside of an interval: up for its upper bound, down for its lower."""
    f = 10**k
    return (math.ceil(x * f - 1e-9) if up else math.floor(x * f + 1e-9)) / f


def bound(x: float, up: bool) -> str:
    """A bound of an interval in pairs: whole, or with two decimals when the bootstrap's percentile falls between two
    draws (they fall on multiples of .025, so the sign of a bound is kept)."""
    return signed(f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{outward(x, 2, up):.2f}")


def interval(v: list[float]) -> str:
    return f"[{bound(v[0], False)}, {bound(v[1], True)}]"


def call_interval(c: dict) -> str:
    """A pass/fail call's difference and its 95% interval, the interval rounded outward: −.220 [−.245, −.196]. Three
    decimals, or as many more as an interval that excludes zero needs so as not to touch it once rounded (the call is
    not a tie): −.0004 [−.0030, −.0002]."""
    lo, hi = c["interval"]
    k = 3
    while (lo > 0 and outward(lo, k, False) <= 0) or (hi < 0 and outward(hi, k, True) >= 0):
        if (k := k + 1) > 6:
            raise SystemExit(f"a call's interval [{lo}, {hi}] is within 10^-6 of zero: write it by hand")
    return f"{decimals(c['difference'], k)} [{decimals(outward(lo, k, False), k)}, {decimals(outward(hi, k, True), k)}]"


def shares(v: list[float]) -> str:
    """The exact interval of a share, two decimals."""
    return f"[{decimals(outward(v[0], 2, False))}, {decimals(outward(v[1], 2, True))}]"


def p_value(p: float) -> str:
    """Three decimals, or more where three would put p on the other side of SIGN_ALPHA (the test rejects at p <=
    SIGN_ALPHA)."""
    if p < 0.001:
        return "<.001"
    for k in range(3, 9):
        s = f"{p:.{k}f}"
        if (float(s) <= predict.SIGN_ALPHA) == (p <= predict.SIGN_ALPHA):
            break
    return s.replace("0.", ".", 1) if s.startswith("0.") else s


def name_of(setting: str) -> str:
    return SETTINGS[setting][1] if setting in SETTINGS else setting


def reward_name(r: str) -> str:
    """A reward's name in the paper's tables; a code name with none stops the report rather than reach the paper."""
    if r not in REWARDS:
        raise SystemExit(f"the reward {r!r} has no name in the paper's tables (REWARDS)")
    return REWARDS[r]


def order_lists(tally: dict) -> dict[str, list[str]]:
    """The order test's settings and their rewards, as the count recorded them before the runs."""
    if not tally.get("count"):
        raise SystemExit("the tally records no count, so the order test's settings and rewards are not known")
    return tally["count"]["counted"]


def standing(tally: dict, m: str) -> str:
    """The score against a measure: the tally's ahead, level or behind; not compared when the tally has no record of
    it, or, for the trial run, when no setting of the order test has MIN_SEEDS seeds besides the trial's own (the tally
    then gives "level" on no pairs)."""
    method = tally["methods"].get(m)
    if method is None or "against_score" not in method or (m == "trial" and not method.get("settings")):
        return "not compared"
    return method["against_score"]["standing"]


def contested(preds: dict[str, dict], lists: dict[str, list[str]], m: str) -> dict[str, int]:
    """Before any outcome: the order test's pairs that m and the score both order, and order differently, split into
    opposite directions, the score's ties and m's ties (a predicted tie is an order here)."""
    out = {"pairs": 0, "opposite": 0, "score_ties": 0, "its_ties": 0}
    for s, rewards in lists.items():
        methods = preds[s]["methods"]
        for a, b in itertools.combinations(rewards, 2):
            c = predict.pair_call(methods[m]["pairs"], a, b)
            d = predict.pair_call(methods["score"]["pairs"], a, b)
            if c is None or d is None or c == d:
                continue
            out["pairs"] += 1
            out["opposite"] += c * d < 0
            out["score_ties"] += d == 0
            out["its_ties"] += c == 0
    return out


def between(pred: dict, rewards: list[str]) -> tuple[dict[str, int], list[str]]:
    """The rewards between the two points: those whose recorded pass/fail call (against the starting level) and whose
    score's call against the verdict-only reward are strict and opposite, so that the two predict opposite outcomes
    against that reward, with the order's call; and apart, the rewards that the score places strictly between the
    verdict-only reward's score and the starting level (the bar's number) but with a predicted tie in either call."""
    numbers = pred["methods"]["score"]["numbers"]
    bar = next(iter((pred["methods"].get("bar") or {}).get("numbers", {}).values()), None)
    if bar is None or numbers.get(predict.BASELINE) is None or "pass_fail" not in pred:
        raise SystemExit(f"{pred['setting']}: no starting level, no pass/fail calls or no score for {predict.BASELINE}")
    low, high = sorted((numbers[predict.BASELINE], bar))
    opposite, tied = {}, []
    for r in rewards:
        if r == predict.BASELINE:
            continue
        p = pred["pass_fail"]["score"][r]["call"]
        o = predict.pair_call(pred["methods"]["score"]["pairs"], r, predict.BASELINE)
        if p is not None and o is not None and p * o == -1:
            opposite[r] = o
        elif numbers.get(r) is not None and low < numbers[r] < high:
            tied.append(r)
    return opposite, tied


def heldout(tally: dict, preds: dict[str, dict]) -> tuple[dict[str, str], dict[str, dict]]:
    """The held-out numbers and the two tables (module docstring)."""
    if tally.get("rule") != RULE:
        raise SystemExit(f"a tally by the outcome rule {tally.get('rule')!r}: the paper reports the tally by {RULE!r}")
    lists = order_lists(tally)
    if missing := sorted((set(lists) | set(tally["pass_fail"]["settings"])) - set(preds)):
        raise SystemExit(f"no setting file for {', '.join(missing)}")
    methods = tally["methods"]
    for m in ("score", "correlation", "agreement", "development"):
        if m not in methods:
            raise SystemExit(f"the tally has no record of {NAMES[m]} ({m})")
    left = sorted(s for s, v in tally["seeds"].items() if not v["in_tally"])
    n: dict[str, str] = {"h_left": ", ".join(name_of(s) for s in left) or "none"}

    # the claim, against agreement over all candidates on the separated contested pairs; the same against agreement on
    # the starting model's samples, which decides too when its count is a test (branch B1)
    for tag, m in (("claim", "correlation"), ("b1", "agreement")):
        v = methods[m]["against_score"]
        n[f"h_{tag}_k"], n[f"h_{tag}_j"], n[f"h_{tag}_n"] = (
            str(v["score_right"]),
            str(v["method_right"]),
            str(v["pairs"]),
        )
        n[f"h_{tag}_lead"] = signed(str(v["difference"]))
        n[f"h_{tag}_interval"] = interval(v["interval"])
        n[f"h_{tag}_p"] = p_value(v["sign_p"])
        n[f"h_{tag}_standing"] = v["standing"]
    n["h_promoted"] = "yes" if tally["promoted"] else "no"

    # the order test's pairs, as the count listed them before the runs (a setting that left the test included), those
    # of the settings in the test, and those training separated; agreement on the starting model's samples on all of
    # them before any outcome
    n["h_b2_n"] = str(sum(comb(len(r), 2) for r in lists.values()))
    n["h_pairs_in"] = str(tally["pairs"])
    n["h_pairs_sep"] = str(tally["pairs"] - tally["dropped"])
    agreement = methods["agreement"]
    n["h_b2_x"], n["h_b2_y"] = str(agreement["called_pairs"]), str(agreement["agrees_with_score"])
    n["h_b2_test"] = "yes" if agreement["against_score"]["test"] else "no"

    # the other measures' standing
    for key, m in (
        ("h_result_best16", "rerank16"),
        ("h_result_best1024", "rerank1024"),
        ("h_result_trial", "trial"),
        ("h_result_weighted", "start"),
    ):
        n[key] = standing(tally, m)

    # robustness. (1) Each reward left out, against each measure whose comparison is a test and against which the
    # score is ahead: the rewards without which it is not
    lost = []
    for m in predict.PROMOTE_AGAINST:
        v = methods[m]["against_score"]
        if v["test"] and v["standing"] == "ahead":
            names = [reward_name(r) for r, w in sorted(v["leave_one_out"].items()) if w["standing"] != "ahead"]
            lost.append(f"against {NAMES[m]}: {', '.join(names) or 'none'}")
    n["h_rob_leave_out"] = "; ".join(lost) or NONE
    # (2) without key-word recall: any change of standing against an agreement measure
    changed = [
        f"{v['without_recall']['standing']} against {NAMES[m]} ({v['standing']} with it)"
        for m in predict.PROMOTE_AGAINST
        if (v := methods[m]["against_score"])["without_recall"]["standing"] != v["standing"]
    ]
    n["h_rob_recall"] = "; ".join(changed) or "unchanged"
    # (3) rewards that need no human marks: the tally over their contested pairs (the 12-pair minimum included), and
    # the score's record on all their separated pairs
    free = methods["correlation"]["against_score"]["mark_free"]
    n["h_rob_free_n"], n["h_rob_free_standing"] = str(free["pairs"]), free["standing"]
    decided = [p for p in tally["pair_record"] if p["outcome"] != 0]
    mark_free = [p for p in decided if not set(p["pair"].split("|")) & predict.MARKS]
    n["h_rob_v"], n["h_rob_u"] = str(len(mark_free)), str(sum(p["right"]["score"] is True for p in mark_free))
    # (4) each setting alone: an agreement measure right on more of a setting's separated contested pairs
    better = [
        f"{NAMES[m]} did better on {name_of(s)}"
        for m in predict.PROMOTE_AGAINST
        for s, v in sorted(methods[m]["against_score"]["per_setting"].items())
        if v["method_better"]
    ]
    n["h_rob_setting"] = "; ".join(better) or "unchanged"

    # the order seen in the exploratory study: before any outcome, whether it makes the score's call on every pair it
    # orders; then the separated pairs it orders, and the others
    same = all(
        (c := predict.pair_call(preds[s]["methods"]["development"]["pairs"], a, b)) is None
        or c == predict.pair_call(preds[s]["methods"]["score"]["pairs"], a, b)
        for s, rewards in lists.items()
        for a, b in itertools.combinations(rewards, 2)
    )
    n["h_dev_same"] = "yes" if same else "no"
    ordered = [p for p in decided if p["calls"]["development"] is not None]
    others = [p for p in decided if p["calls"]["development"] is None]
    n["h_dev_y"] = str(len(ordered))
    n["h_dev_x"] = str(sum(p["right"]["development"] is True and p["right"]["score"] is True for p in ordered))
    n["h_dev_w"], n["h_dev_z"] = str(len(others)), str(sum(p["right"]["score"] is True for p in others))

    # the pass/fail test: over the settings, and each setting's result with the rewards whose call was wrong
    record = tally["pass_fail"]
    n["h_pf_r"], n["h_pf_of"], n["h_pf_undecided"] = str(record["right"]), str(record["of"]), str(record["undecided"])
    n["h_pf_interval"] = NONE if record["interval"] is None else shares(record["interval"])
    for s, v in record["settings"].items():
        if s in SETTINGS:
            tag = SETTINGS[s][0]
            n[f"h_pf_result_{tag}"] = VERDICTS[v["h2"]]
            n[f"h_pf_wrong_{tag}"] = ", ".join(reward_name(r) for r in v["wrong"]) or "none"

    # the rewards between the two points, per setting of the order test: how many, how many training separated from
    # the verdict-only reward, for how many of those the pass/fail call held and for how many the score's order did;
    # and how many lie between the two numbers with a predicted tie
    mids: dict[str, dict | None] = {}
    for s in sorted(lists):
        opposite, tied = between(preds[s], lists[s])
        if s in left:
            mids[s] = None
        else:
            rows = record["settings"][s]["rewards"]
            apart = [r for r in opposite if rows[r]["outcome"] != 0]
            mids[s] = {
                "between": list(opposite),
                "separated": apart,
                "pass_fail": [r for r in apart if rows[r]["right"]],
                "order": [r for r in apart if rows[r]["outcome"] == opposite[r]],
                "tied": tied,
            }
        if s in SETTINGS:
            tag, mid = SETTINGS[s][0], mids[s]
            for x, key in (("n", "between"), ("s", "separated"), ("b", "pass_fail"), ("o", "order"), ("t", "tied")):
                n[f"h_mid_{x}_{tag}"] = NONE if mid is None else str(len(mid[key]))
    return n, {"order": table3(tally, preds, lists), "passfail": table4(record, mids, left)}


def table3(tally: dict, preds: dict[str, dict], lists: dict[str, list[str]]) -> dict:
    """The order test's table. "Separated pairs ordered right" is over all the separated pairs, a pair that a measure
    cannot order counting as not right. The trial run's is not given: those outcomes include its own seed, so it is
    judged only on the other seeds' means (its contested pairs). Its title line gives the order test's pairs and those
    training separated, and also, if a setting dropped out, the pairs of the settings that did not; its bands put the
    measures that decide the claim (agreement over all candidates, and agreement on the starting model's samples if
    its comparison is a test) before those reported, the score's row first. If it is not a test, the claim still asks
    that the score not be behind it (predict.tally's "promoted"), and the band says so."""
    head = [
        "method",
        "pairs it can order",
        "separated pairs ordered right",
        "opposite directions",
        "the score's ties",
        "its ties",
        "separated contested (n)",
        "score right",
        "measure right",
        "lead [95%], p",
        "result",
    ]
    rows = []
    for m in TABLE3:
        method = tally["methods"].get(m)
        if method is None:
            rows.append([NAMES[m], *[NONE] * 9, "not compared"])
            continue
        mine = [str(method["called_pairs"]), NONE if m == "trial" else f"{method['right']} of {method['of']}"]
        if m == "score":
            rows.append([NAMES[m], *mine, *[""] * 8])
            continue
        c = contested(preds, lists, m)
        if c["pairs"] != method["predicted_disagreements"]:
            raise SystemExit(
                f"{m}: {c['pairs']} contested pairs in the settings' files, "
                f"{method['predicted_disagreements']} in the tally"
            )
        known = [str(c["opposite"]), str(c["score_ties"]), str(c["its_ties"])]
        if m == "trial" and not method.get("settings"):
            rows.append([NAMES[m], *mine, *known, *[NONE] * 4, "not compared"])
            continue
        v = method["against_score"]
        lead = f"{signed(str(v['difference']))} {interval(v['interval'])}, {p_value(v['sign_p'])}"
        rows.append(
            [
                NAMES[m],
                *mine,
                *known,
                str(v["pairs"]),
                str(v["score_right"]),
                str(v["method_right"]),
                lead,
                v["standing"],
            ]
        )
    every = sum(comb(len(r), 2) for r in lists.values())
    separated = tally["pairs"] - tally["dropped"]
    if tally["pairs"] == every:
        title = f"{every} pairs of the order test, of which training separated {separated}"
    else:
        title = (
            f"{every} pairs of the order test, {tally['pairs']} of them in the settings that did not drop out, "
            f"of which training separated {separated}"
        )
    agreement = tally["methods"].get("agreement", {}).get("against_score", {})
    decides = 1 + bool(agreement.get("test"))  # rows after the score's: TABLE3 has correlation, then agreement
    reported = "Reported"
    if decides == 1:
        reported += f"; the claim asks only that the score not be behind {NAMES['agreement']}"
    return {
        "head": head,
        "left": 1,
        "groups": [["", 3], ["contested with the score", 3], ["", 5]],
        "title": title,
        "bands": [[1, "Decides the claim"], [1 + decides, reported]],
        "rows": rows,
    }


def table4(record: dict, mids: dict[str, dict | None], left: list[str]) -> dict:
    """The pass/fail table. A setting that left the test has only its rewards, all of them not separated. The last row's
    result is the share right over the settings, with its exact binomial interval."""
    head = [
        "setting",
        "rewards with a pass/fail call",
        "separated from verdict-only",
        "right",
        "result",
        "between, and which held",
        "agreement over all candidates",
        "agreement on samples",
        "not separated",
    ]
    rows, calls, theirs = [], 0, {m: [0, 0] for m in ("correlation", "agreement")}
    order = [s for s in SETTINGS if s in record["settings"]] + sorted(set(record["settings"]) - set(SETTINGS))
    for s in order:
        v = record["settings"][s]
        calls += v["of"] + v["undecided"]
        result = VERDICTS[v["h2"]]
        if v["h2"] in ("all but one", "fails"):
            result += f" ({', '.join(reward_name(r) for r in v['wrong'])})"
        if s in left:
            rows.append([name_of(s), str(v["undecided"]), NONE, NONE, result, NONE, NONE, NONE, str(v["undecided"])])
            continue
        mid = mids.get(s)
        if mid is None:
            cell = NONE  # no order test in this setting
        elif not mid["between"]:
            cell = "none"
        else:
            cell = f"{len(mid['between'])}: pass/fail {len(mid['pass_fail'])}, order {len(mid['order'])}"
        if mid and mid["tied"]:
            cell += f"; {len(mid['tied'])} more with a predicted tie"
        record_of = []
        for m, total in theirs.items():
            b = v["baselines"].get(m)
            if b is None:
                record_of.append(NONE)
                continue
            total[0] += b["right"]
            total[1] += b["of"]
            record_of.append(f"{b['right']} of {b['of']}")
        rows.append(
            [
                name_of(s),
                str(v["of"] + v["undecided"]),
                str(v["of"]),
                str(v["right"]),
                result,
                cell,
                *record_of,
                str(v["undecided"]),
            ]
        )
    # over the settings, the result is the share right with its exact interval (none if no reward was separated)
    share = NONE
    if record["interval"] is not None:
        share = f"{decimals(Fraction(record['right'], record['of']))} {shares(record['interval'])}"
    rows.append(
        [
            f"over the {WORDS.get(len(order), len(order))}",
            str(calls),
            str(record["of"]),
            str(record["right"]),
            share,
            "",
            *(f"{r} of {k}" for r, k in theirs.values()),
            str(record["undecided"]),
        ]
    )
    return {"head": head, "left": 1, "rule_before": [len(rows) - 1], "rows": rows}


CALLS = {1: "pass", -1: "fail", 0: "tie"}  # a pass/fail call in words
FIGURE_MEASURE = (
    "correlation"  # Figure 1's segments: the pairs that the score and agreement over all candidates contest
)


def figure_order(tally: dict, preds: dict[str, dict], cells: predict.Cells, planned: predict.Planned) -> dict:
    """Figure 1's right half: per setting of the order test that stayed in the tally, the starting level (its bar's
    mean), the verdict-only reward's outcome, one point per reward of its count (its score; its outcome, the mean of
    the values that the tally used, predict.seeds_used; its pass/fail call as the tally recorded it, none for the
    verdict-only reward; whether training separated it from the verdict-only reward), and the segments: the separated
    pairs that the score and agreement over all candidates order differently (a predicted tie is an order), each with
    the measure that was right and the reward that agreement orders higher (none for its predicted tie). The segments
    are computed here, from the predictions' calls and the outcomes of the cells the tally used, and checked against
    the tally: the seeds it used, each pair's outcome and calls in its pair record, and its record of agreement against
    the score (the disagreement pairs, those of each setting, and the totals)."""
    lists = order_lists(tally)
    try:
        used, seeds = predict.seeds_used(cells, lists, planned)
    except ValueError as e:
        raise SystemExit(f"the outcomes and the run list: {e}") from None
    if any(seeds[s] != tally["seeds"].get(s) for s in lists):
        raise SystemExit("the outcomes and the run list do not give the seeds that the tally used")
    record = tally["pass_fail"]["settings"]
    paired = {(p["setting"], *p["pair"].split("|")): p for p in tally["pair_record"]}
    out: dict[str, dict] = {}
    right = {"score": 0, "agreement": 0, "neither": 0}
    each: dict[str, dict[str, int]] = {}  # per setting: the segments, and those the score and agreement were right on
    keys = []  # the segments as the tally names its disagreement pairs, setting:a|b
    for s, rewards in lists.items():
        if not seeds[s]["in_tally"]:
            continue  # a setting that dropped out has no panel
        methods = preds[s]["methods"]
        if "bar" not in methods or len(bars := list(methods["bar"]["numbers"].values())) != 1:
            raise SystemExit(f"{s}: no starting level (its bar) in its predictions")
        points = []
        for r in rewards:
            versus = record.get(s, {}).get("rewards", {}).get(r)
            if r != predict.BASELINE and versus is None:
                raise SystemExit(f"{s}: the tally records no pass/fail call for {r}")
            points.append(
                {
                    "reward": r,
                    "name": reward_name(r),
                    "score": methods["score"]["numbers"][r],
                    "outcome": sum(used[s, r].values()) / len(used[s, r]),
                    "call": "none" if versus is None else CALLS[versus["predicted"]],
                    "separated_from_codes": None if versus is None else versus["outcome"] != 0,
                }
            )
        segments = []
        each[s] = {"pairs": 0, "score_right": 0, "method_right": 0}
        for a, b in itertools.combinations(rewards, 2):
            o = predict.outcome(list(used[s, a].values()), list(used[s, b].values()), RULE)
            by_score = predict.pair_call(methods["score"]["pairs"], a, b)
            by_measure = predict.pair_call(methods[FIGURE_MEASURE]["pairs"], a, b)
            pair = paired.get((s, a, b))
            if pair is None or (pair["outcome"], pair["calls"]["score"], pair["calls"][FIGURE_MEASURE]) != (
                o,
                by_score,
                by_measure,
            ):
                raise SystemExit(f"{s}: {a}|{b}: the tally's pair record is not what the predictions and outcomes give")
            if o == 0 or None in (by_score, by_measure) or by_score == by_measure:
                continue
            who = "score" if by_score == o else "agreement" if by_measure == o else "neither"
            right[who] += 1
            each[s]["pairs"] += 1
            each[s]["score_right"] += who == "score"
            each[s]["method_right"] += who == "agreement"
            keys.append(f"{s}:{a}|{b}")
            segments.append({"a": a, "b": b, "right": who, "higher": {1: a, -1: b, 0: None}[by_measure]})
        base = used[s, predict.BASELINE]
        out[s] = {
            "name": name_of(s),
            "start": bars[0],
            "codes": sum(base.values()) / len(base),
            "points": points,
            "segments": segments,
        }
    v = (tally["methods"].get(FIGURE_MEASURE) or {}).get("against_score")
    if v is not None and (
        (sum(right.values()), right["score"], right["agreement"]) != (v["pairs"], v["score_right"], v["method_right"])
        or sorted(keys) != sorted(v["disagreement_pairs"])
        or any(
            each.get(s, {"pairs": 0, "score_right": 0, "method_right": 0})
            != {k: mine[k] for k in ("pairs", "score_right", "method_right")}
            for s, mine in v.get("per_setting", {}).items()
        )
    ):
        raise SystemExit("the figure's contested pairs are not those of the tally's record of agreement")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(tally: dict, predictions: list[Path], count: Path, outcomes: Path, planned: Path) -> None:
    """Stops unless the files given are those the tally read, by the SHA-256 that predict tally recorded."""
    inputs = tally.get("inputs")
    if not inputs:
        raise SystemExit("the tally records no inputs: give the file that predict tally wrote")
    if sorted(sha256(p) for p in predictions) != sorted(inputs["predictions"].values()):
        raise SystemExit("the settings' files are not those the tally read (their SHA-256 are not its record's)")
    for path, kind in ((count, "count"), (outcomes, "outcomes"), (planned, "planned")):
        if sha256(path) not in inputs.get(kind, {}).values():
            raise SystemExit(f"{path}: not the {'run list' if kind == 'planned' else kind} that the tally read")


def committed(path: Path) -> str:
    """The day, US Eastern, of the commit that first added path, by its author date ("13 December 2026"); stops unless
    the file's content, its provenance aside, is the same now as in that commit (predict count rewrites only the
    provenance when it is run again)."""
    where, name = str(path.resolve().parent), path.name

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", where, *args], capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    added = git("log", "--diff-filter=A", "--format=%H %aI", "--", name).splitlines()
    if not added:
        raise SystemExit(f"{path}: not committed, so the day the addenda were complete is not known")
    first, when = added[-1].split()

    def content(text: str) -> dict:
        d = json.loads(text)
        d.pop("provenance", None)
        return d

    then = git("show", f"{first}:./{name}")
    if not then or content(then) != content(path.read_text()):
        raise SystemExit(f"{path}: changed since the commit that added it ({first[:12]}), and not only its provenance")
    return day(when)


def day(when: str) -> str:
    """An ISO time's day, US Eastern ("13 December 2026")."""
    t = datetime.fromisoformat(when).astimezone(EASTERN)
    return f"{t.day} {t:%B %Y}"


def locked_file(root: Path, lock: dict, rel: str) -> dict:
    """A file of the lock, read; stops unless lock.json records it with this SHA-256."""
    path = root / rel
    if lock["files"].get(rel) != sha256(path):
        raise SystemExit(f"{rel}: not the file that lock.json records")
    return json.loads(path.read_text())


def lock_numbers(root: Path = ROOT) -> dict[str, str]:
    """The lock's numbers (the lk_ keys), from protocol v2's locked files, each checked against lock.json: the
    predictions (the examples each setting's score reads), the selection files (each setting of the order test: its
    contested pairs before any run, among the rewards scored without a model, with each pair's two calls) and the
    lock's time. Two need the data: the exploratory study's examples (CodiEsp's probe) and hotel's frozen-copy items,
    those of the first FROZEN_ITEMS probe pairs that the predictions keep."""
    lock = json.loads((root / "protocol" / "v2" / "lock.json").read_text())
    preds = {}
    for rel in sorted(lock["files"]):
        if rel.startswith("protocol/v2/predictions/"):
            p = locked_file(root, lock, rel)
            preds[p["setting"]] = p
    if set(preds) != set(SETTINGS):
        raise SystemExit(f"the lock's predictions are for {', '.join(sorted(preds))}, not the four settings")
    n: dict[str, str] = {"lk_date": day(lock["locked"])}
    examples = {s: len(p["items"]) for s, p in preds.items()}
    by_task: dict[str, set[int]] = {}
    for s, p in preds.items():
        by_task.setdefault(p["task"], set()).add(examples[s])
    for task, sizes in sorted(by_task.items()):
        if len(sizes) != 1:
            raise SystemExit(f"{task}: its settings read {sorted(sizes)} examples, not one number")
        n[f"lk_examples_{task}"] = str(sizes.pop())
    n["lk_examples_min"], n["lk_examples_max"] = str(min(examples.values())), str(max(examples.values()))
    n["lk_examples_codiesp"] = str(len(curve.chosen("dev", "probe", "codiesp")))
    kept = {tuple(k) for k in preds[HOTEL]["items"]}
    first = curve.chosen("dev", str(FROZEN_ITEMS), "hotel")
    n["lk_frozen_hotel"] = str(sum((x.note.id, x.label) in kept for x in first))

    each = {}  # per setting of the order test: contested pairs, those the score calls strictly, opposite, with exact
    for rel in sorted(lock["files"]):
        if not rel.startswith("protocol/v2/selection/"):
            continue
        sel = locked_file(root, lock, rel)
        detail = sel["differ_detail"]
        if sorted(detail) != sorted(sel["differ"]):
            raise SystemExit(f"{rel}: its contested pairs and their details differ")
        opposite = [pair for pair, d in detail.items() if d["score"] * d["correlation"] == -1]
        got = (len(detail), sum(d["score"] != 0 for d in detail.values()), len(opposite))
        counts = sel["differ_counts"]
        if got != (counts["pairs"], counts["score_strict"], counts["opposite"]):
            raise SystemExit(f"{rel}: differ_counts is not what its pairs give")
        each[sel["setting"]] = (*got, sum("exact" in pair.split("|") for pair in opposite))
    if not each:
        raise SystemExit("lock.json records no selection files")
    if len(per_setting := sorted({v[0] for v in each.values()})) != 1:
        raise SystemExit(f"the order test's settings have {per_setting} contested pairs: Section 4 says one number")
    pairs, strict, opposite, exact = (sum(v[i] for v in each.values()) for i in range(4))
    n["lk_contested"], n["lk_contested_per_setting"] = str(pairs), str(per_setting[0])
    n["lk_opposite"], n["lk_opposite_exact"] = str(opposite), str(exact)
    n["lk_score_ties"], n["lk_agree_ties"] = str(pairs - strict), str(strict - opposite)  # the score's, agreement's
    n["lk_tox_strict"] = str(sum(v[1] for s, v in each.items() if s.startswith("toxicspans-")))
    return n


def percent(x: float | Fraction, k: int = 0) -> str:
    """A share as a percent with k decimals, halves rounded up; give a share of counts as a Fraction."""
    return f"{rounded(exact(x) * 100, k)}%"


# the runs' committed logs: v1's, the exploratory runs of 150 updates and of 750 (results/explore/README.md)
RUN_LOGS = ("results/runs", "results/explore/runs", "results/explore/long")
DEVELOPMENT = "protocol/v2/development.tsv"


def run_folder(root: Path, run: str) -> Path:
    """A run's committed log folder (config.json, evals.jsonl), in one of RUN_LOGS."""
    found = [root / d / run for d in RUN_LOGS if (root / d / run).is_dir()]
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} folders of its log")
    return found[0]


def run_eval(root: Path, run: str, step: int) -> dict:
    """A run's dev evaluation at an update, from its committed log."""
    rows = [json.loads(x) for x in (run_folder(root, run) / "evals.jsonl").read_text().splitlines() if x.strip()]
    at = [e for e in rows if e.get("step") == step and e.get("split") == "dev"]
    if len(at) != 1:
        raise SystemExit(f"{run}: {len(at)} dev evaluations at update {step}")
    return at[0]


def dev_curve(root: Path, run: str) -> dict[int, float]:
    """A run's dev quote quality at each update it was evaluated at, from its committed log."""
    rows = [json.loads(x) for x in (run_folder(root, run) / "evals.jsonl").read_text().splitlines() if x.strip()]
    out: dict[int, float] = {}
    for e in rows:
        if e.get("split") == "dev":
            if e["step"] in out:
                raise SystemExit(f"{run}: two dev evaluations at update {e['step']}")
            out[e["step"]] = e["quote_f1"]
    return out


def development(root: Path, lock: dict) -> tuple[dict[str, dict[int, float]], dict[tuple[str, int], str]]:
    """The development order's values (DEVELOPMENT, checked against lock.json): each reward's value by seed, and the
    run of each reward and seed."""
    if lock["files"].get(DEVELOPMENT) != sha256(root / DEVELOPMENT):
        raise SystemExit(f"{DEVELOPMENT}: not the file that lock.json records")
    cells: dict[str, dict[int, float]] = {}
    runs: dict[tuple[str, int], str] = {}
    with (root / DEVELOPMENT).open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cells.setdefault(row["reward"], {})[int(row["seed"])] = float(row["value"])
            runs[row["reward"], int(row["seed"])] = row["run"]
    return cells, runs


def exploratory(root: Path = ROOT) -> dict[str, str]:
    """The exploratory study's numbers (x_ keys; CodiEsp with Qwen3-4B, 150 updates), for Table 2's six rewards. From
    development.tsv (checked against lock.json): each reward's outcome, the mean over its seeds, and the pairs that
    training separates (two standard errors, and by Welch's t), with each run's value checked against its log; from
    the runs' logs: the starting level (every run's dev quote quality at update 0, all equal) and the trial run (each
    reward's lowest-seed run at predict.TRIAL_STEP, its aggregate value: the runs kept no per-example rows); from
    CodiEsp's predictions (EXPLORE): each method's numbers and what it orders. A method can order a pair when it makes a
    call, a predicted tie included, and orders it right when the call is training's outcome (a tie is never right).
    The pass/fail calls are those the predictions record (predict.with_pass_fail): the score against the bar, the
    starting model's quote quality on each example, whose mean must be the runs' starting level; brevity's three calls
    (the score's and the two agreement measures', x_pf_*_brevity) with their intervals. hold checks what the paper's
    sentences say of these numbers beyond their values: a rank, a call, which pairs training separated."""
    lock = json.loads((root / "protocol" / "v2" / "lock.json").read_text())
    cells, runs = development(root, lock)
    if lacking := [r for r in TABLE2 if r not in cells]:
        raise SystemExit(f"{DEVELOPMENT} has no runs of {', '.join(lacking)}")
    for (r, s), run in runs.items():
        if abs(run_eval(root, run, predict.STEPS)["quote_f1"] - cells[r][s]) > 1e-12:
            raise SystemExit(f"{run}: its log's value at update {predict.STEPS} is not {DEVELOPMENT}'s")
    starts = {run_eval(root, run, 0)["quote_f1"] for run in runs.values()}
    if len(starts) != 1:
        raise SystemExit(f"the development runs start at {len(starts)} levels, not one")
    start = starts.pop()
    vals = {r: list(cells[r].values()) for r in cells}
    mean = {r: average(v) for r, v in vals.items()}
    pairs = list(itertools.combinations(TABLE2, 2))
    out = {k: predict.outcome(vals[k[0]], vals[k[1]]) for k in pairs}
    separated = [k for k in pairs if out[k] != 0]
    key = {r: SHORT.get(r, r) for r in TABLE2}
    n = {
        "x_table2_rewards": word(len(TABLE2)),
        "x_table2_pairs": str(len(pairs)),
        "x_sep_pairs": str(len(separated)),
        "x_sep_welch": str(sum(predict.outcome(vals[a], vals[b], "welch") != 0 for a, b in pairs)),
        "x_two_seed_rewards": word(sum(len(cells[r]) == 2 for r in TABLE2)),
        "x_start_level": decimals(start, 3),
    }
    for r in TABLE2:
        n[f"x_out_{key[r]}"], n[f"x_seeds_{key[r]}"] = decimals(mean[r], 3), str(len(cells[r]))
    # brevity's runs: below the starting level, and the others above the verdict-only reward's mean
    below = [v for v in vals["brevity"] if v < start]
    above = [v for v in vals["brevity"] if v > mean["codes"]]
    if len(below) + len(above) != len(vals["brevity"]):
        raise SystemExit("a brevity run ends between the starting level and the verdict-only reward's mean")
    n["x_brevity_runs"], n["x_brevity_below_start"] = word(len(vals["brevity"])), word(len(below))
    n["x_brevity_above_codes"] = word(len(above))
    # without each reward's lowest seed
    rest = {r: [v for s, v in cells[r].items() if s != min(cells[r])] for r in TABLE2}
    n["x_trial_without_sep"] = str(sum(predict.outcome(rest[a], rest[b]) != 0 for a, b in pairs))

    pred = json.loads((root / EXPLORE).read_text())
    if (pred["task"], pred["setting"]) != ("codiesp", "codiesp-Qwen3-4B"):
        raise SystemExit(f"{EXPLORE}: not CodiEsp's predictions")
    if pred["provenance"]["code"] != lock["code"]:
        raise SystemExit(
            f"{EXPLORE}: made at code id {pred['provenance']['code']}, not the lock's {lock['code']} {COVERS}"
        )
    methods = pred["methods"]
    # each method's numbers and calls, computed again from its values with the predictions' own draws
    idx = predict.draws(len(pred["items"]), f"{predict.SEED}/{predict.task_of(pred)}")
    for m in ("score", "correlation", "agreement", "rerank16", "bar"):
        if m in methods:  # (without the bar the pass/fail calls below stop the report)
            stored = {"numbers": methods[m]["numbers"], "pairs": methods[m]["pairs"]}
            now = predict.method_calls(methods[m]["values"], idx)
            if json.dumps(now, sort_keys=True) != json.dumps(stored, sort_keys=True):
                raise SystemExit(f"{EXPLORE}: {m}'s numbers or calls are not what its values give")

    def record(m: str) -> tuple[int, int, int]:
        """Of the pairs: those m can order; of the separated, those it can order and those it orders right."""
        calls = {k: predict.pair_call(methods[m]["pairs"], *k) for k in pairs}
        sep = [k for k in separated if calls[k] is not None]
        return sum(c is not None for c in calls.values()), len(sep), sum(calls[k] == out[k] for k in sep)

    score = methods["score"]["numbers"]
    for prefix, m in (("score", "score"), ("agree", "correlation"), ("samples", "agreement"), ("best16", "rerank16")):
        can, can_sep, right = record(m)
        n[f"x_{prefix}_orderable"], n[f"x_{prefix}_sep_right"] = str(can), str(right)
        if m != "score":
            n[f"x_{prefix}_sep_orderable"] = str(can_sep)
        elif can_sep != len(separated):
            raise SystemExit("the score cannot order every pair that training separated, as Table 2 says it does")
    for r in TABLE2:
        n[f"x_score_{key[r]}"] = decimals(score[r], 3)
        if (
            r != predict.BASELINE
        ):  # agreement has no number for the verdict-only reward, which pays every quote the same
            n[f"x_agree_{key[r]}"] = decimals(methods["correlation"]["numbers"][r], 3)
            values = methods["agreement"]["values"][r]
            n[f"x_samples_{key[r]}"] = decimals(methods["agreement"]["numbers"][r], 3)
            n[f"x_samples_share_{key[r]}"] = percent(Fraction(sum(v is not None for v in values), len(values)))
    # the separated pairs where agreement over all candidates and the score both make a call, and differ
    by_score = {k: predict.pair_call(methods["score"]["pairs"], *k) for k in separated}
    by_agree = {k: predict.pair_call(methods["correlation"]["pairs"], *k) for k in separated}
    contested = [k for k in separated if None not in (by_score[k], by_agree[k]) and by_score[k] != by_agree[k]]
    if any(by_score[k] != out[k] for k in contested):
        raise SystemExit("the score is wrong on a separated pair it contests with agreement: Section 3 says otherwise")
    n["x_agree_sep_contested"] = str(len(contested))
    # agreement over all candidates ranks the exact-match reward below rewards that training separated below it
    corr = methods["correlation"]["numbers"]
    n["x_out_trained_above"] = word(
        sum(
            corr.get(r) is not None and corr[r] > corr["exact"] and out[("exact", r)] == 1
            for r in TABLE2
            if r != "exact"
        )
    )
    n["x_exact_varies_share"] = n["x_samples_share_exact"]
    n["x_brevity_agree_start"] = decimals(methods["agreement"]["numbers"]["brevity"], 2)
    # the pass/fail calls, the score against the bar by the protocol's rule (a paired item-bootstrap, a predicted tie
    # wrong), as the predictions record them, and those that training bore out
    if "bar" not in methods or "pass_fail" not in pred:
        raise SystemExit(f"{EXPLORE}: no bar or no pass/fail calls (results/explore/README.md)")
    if len(bars := list(methods["bar"]["numbers"].values())) != 1 or abs(bars[0] - start) > 1e-12:
        raise SystemExit(f"{EXPLORE}: its bar's mean is not the runs' starting level, {start}")
    recorded = pred["pass_fail"]
    now = predict.pass_fail_calls(pred)
    if any(not predict.same_call(now.get(m, {}).get(r), c) for m, rows in recorded.items() for r, c in rows.items()):
        raise SystemExit(f"{EXPLORE}: a recorded pass/fail call is not what its values give")
    calls = {r: c["call"] for r, c in recorded["score"].items()}
    if set(calls) != set(TABLE2) - {predict.BASELINE} or not set(calls.values()) <= {1, -1, 0}:
        raise SystemExit(f"{EXPLORE}: its pass/fail calls are not one for each of Table 2's rewards")
    for r, c in calls.items():
        n[f"x_call_{key[r]}"] = {1: "pass", -1: "fail", 0: "tie"}[c]
    n[f"x_call_{predict.BASELINE}"] = "none"
    against = {r: predict.outcome(vals[r], vals[predict.BASELINE]) for r in calls}
    if any(against[r] not in (0, c) for r, c in calls.items()):
        raise SystemExit("a pass/fail call on a reward that training separated is wrong: Section 3 says all were right")
    n["x_pf_cases"] = word(sum(o != 0 for o in against.values()))
    n["x_fail_below_brevity"] = decimals(written(score[predict.BASELINE]) - written(score["brevity"]), 3)
    n["x_fail_below_start"] = decimals(written(start) - written(score["brevity"]), 2)
    # the trial run: each reward's lowest-seed run at TRIAL_STEP, which orders every pair (no ties among these values)
    trial = {r: run_eval(root, runs[r, min(cells[r])], predict.TRIAL_STEP)["quote_f1"] for r in TABLE2}
    if len(set(trial.values())) != len(trial):
        raise SystemExit("two trial values are equal: the trial run would predict a tie")
    n["x_trial_orderable"], n["x_trial_sep_orderable"] = str(len(pairs)), str(len(separated))
    n["x_trial_sep_right"] = str(sum((trial[a] > trial[b]) == (out[(a, b)] > 0) for a, b in separated))
    n["x_exact_trial_rank"] = ORDINALS[sorted(TABLE2, key=lambda r: -trial[r]).index("exact") + 1]
    # the most that a measure other than the score orders as training did (Section 3's "at most")
    others = [int(n[f"x_{m}_sep_right"]) for m in ("agree", "samples", "best16", "trial")]
    n["x_other_sep_right_max"] = str(max(others))

    def outcome(a: str, b: str) -> int:
        return out[(a, b)] if (a, b) in out else -out[(b, a)]

    if len({score[r] for r in TABLE2}) != len(TABLE2):
        raise SystemExit("two rewards have the same score: the paper's ranks by score would not be defined")
    ranked = sorted(TABLE2, key=lambda r: -score[r])  # by the score, highest first
    i = ranked.index("corrupt50")
    neighbours = ranked[max(i - 1, 0) : i] + ranked[i + 1 : i + 2]
    welch = [k for k in pairs if predict.outcome(vals[k[0]], vals[k[1]], "welch") != 0]
    by_agreement = sorted((r for r in TABLE2 if corr.get(r) is not None), key=lambda r: corr[r])
    label = (
        calls["plant"] == 1
        and ranked[1] == "plant"
        and predict.pair_call(methods["score"]["pairs"], "plant", "corrupt50") == 0
        and outcome("plant", "corrupt50") == 0
        and against["plant"] == 1
    )
    brevity = (
        mean["brevity"] < mean[predict.BASELINE]
        and calls["brevity"] == -1
        and by_agreement[0] == "brevity"
        and min(TABLE2, key=lambda r: mean[r]) == "brevity"
    )
    samples_pass = (recorded.get("agreement", {}).get("brevity") or {}).get("call") == 1
    agree_fail = (recorded.get("correlation", {}).get("brevity") or {}).get("call") == -1
    hold(
        {
            "Section 3: the score orders every separated pair as training did": int(n["x_score_sep_right"])
            == len(separated),
            "Section 3: each other measure orders fewer of them so": max(others) < len(separated),
            "Section 3: description overlap is the one reward not separated from the verdict-only reward": (
                [r for r in calls if against[r] == 0] == ["description"]
            ),
            "Section 3: Welch's t separates fewer pairs, each with brevity": (
                len(welch) < len(separated) and all("brevity" in k for k in welch)
            ),
            "Section 3: verdict-only training ends above the starting level": mean[predict.BASELINE] > start,
            "Section 3: brevity is the one reward that training separated below the verdict-only reward": (
                [r for r in calls if against[r] == -1] == ["brevity"]
            ),
            "Section 3: brevity scores below the verdict-only reward and the starting level": (
                score["brevity"] < min(score[predict.BASELINE], start)
            ),
            "Section 3: the label reward passes, second by score, in a predicted tie with half-corrupted marks, "
            "which training did not separate from it, and training bore out the pass": label,
            "Section 5: training did not separate half-corrupted marks from its two neighbours in score": (
                len(neighbours) == 2 and all(outcome("corrupt50", r) == 0 for r in neighbours)
            ),
            "Section 5: its separated pairs are all with rewards far from it in score, farther than both neighbours": (
                min(abs(score[r] - score["corrupt50"]) for r in TABLE2 if r != "corrupt50" and outcome("corrupt50", r))
                > max(abs(score[r] - score["corrupt50"]) for r in neighbours)
            ),
            "Section 1: the score ranks the exact-match reward first": ranked[0] == "exact",
            "Section 1: brevity ends below the verdict-only reward on average, its pass/fail call is a fail, and it is "
            "last by agreement over all candidates and by training": brevity,
            "Section 1: agreement on the starting model's samples gives brevity a pass": samples_pass,
            "Appendix, brevity's pass/fail calls: agreement over all candidates calls brevity a fail": agree_fail,
        }
    )
    # the appendix's brevity calls, with their intervals (the three calls are as the claims above say)
    for prefix, m in (("score", "score"), ("samples", "agreement"), ("agree", "correlation")):
        n[f"x_pf_{prefix}_brevity"] = call_interval(recorded[m]["brevity"])
    return n


def seeds_text(seeds: list[int]) -> str:
    """Seeds as a table gives them: three or more consecutive ones as a range (11–15), others listed (1, 2)."""
    s = sorted(seeds)
    return f"{s[0]}–{s[-1]}" if len(s) > 2 and s == list(range(s[0], s[-1] + 1)) else ", ".join(map(str, s))


def exploratory_tables(root: Path = ROOT) -> dict[str, dict]:
    """The appendix's tables of the exploratory study's outcomes, from development.tsv (checked against lock.json):
    explore_runs, each reward's runs by seed, with the mean and the standard error over its seeds, Table 2's rewards
    and then the others (OTHERS), each group by mean, highest first; and explore_pairs, each pair of Table 2's rewards
    in one cell, the higher mean first ("exact-match reward over brevity", so that no first cell repeats), by
    difference, largest first: the difference of the means, its standard error, and whether two standard errors (the
    protocol's rule) and Welch's t separate it (predict.outcome)."""
    lock = json.loads((root / "protocol" / "v2" / "lock.json").read_text())
    cells = development(root, lock)[0]
    if sorted(cells) != sorted([*TABLE2, *OTHERS]):
        raise SystemExit(f"{DEVELOPMENT}'s rewards are not Table 2's and {', '.join(OTHERS)}")
    vals = {r: [cells[r][k] for k in sorted(cells[r])] for r in cells}
    mean = {r: average(v) for r, v in vals.items()}
    if min(len(v) for v in vals.values()) < 2:
        raise SystemExit(f"{DEVELOPMENT}: a reward with one run has no standard error")
    var = {r: statistics.variance(v) / len(v) for r, v in vals.items()}  # the squared standard error of the mean
    rows = [
        [
            reward_name(r),
            seeds_text(list(cells[r])),
            ", ".join(decimals(v, 3) for v in vals[r]),
            decimals(mean[r], 3),
            decimals(math.sqrt(var[r]), 3),
        ]
        for group in (TABLE2, OTHERS)
        for r in sorted(group, key=lambda r: -mean[r])
    ]
    runs = {
        "head": ["reward", "seeds", "quote quality of each run", "mean", "standard error"],
        "rows": rows,
        "left": 3,
        "bands": [
            [0, "the rewards whose scores were computed"],
            [len(TABLE2), "the frozen-copy reward and the comparison rewards"],
        ],
    }
    pairs = []
    for a, b in itertools.combinations(TABLE2, 2):
        hi, lo = (a, b) if mean[a] >= mean[b] else (b, a)
        sep = [predict.outcome(vals[hi], vals[lo], rule) != 0 for rule in ("se", "welch")]
        pairs.append((mean[hi] - mean[lo], hi, lo, math.sqrt(var[hi] + var[lo]), sep))
    pairs.sort(key=lambda p: -p[0])
    yes = {True: "yes", False: "no"}
    table = {
        "head": ["pair", "difference", "standard error", "two standard errors", "Welch's t"],
        "rows": [
            [f"{reward_name(hi)} over {reward_name(lo)}", decimals(d, 3), decimals(e, 3), yes[sep[0]], yes[sep[1]]]
            for d, hi, lo, e, sep in pairs
        ],
        "left": 1,
    }
    return {"explore_runs": runs, "explore_pairs": table}


def share_numbers(root: Path = ROOT) -> dict[str, str]:
    """The share's numbers (x_share_, x_sharet_ and x_moved_ keys; exploratory, CodiEsp with Qwen3-4B), from
    evidence.share's output (SHARE): per reward, its runs, the share of examples where it has a preference, and the
    share of those whose greedy quote is one of its preferred passages at updates 0 and predict.STEPS (its runs
    pooled); on the validation examples where half-corrupted marks' rule moves the marks (marks its runs never paid
    for: they moved marks on training notes), its replies' quote quality against the human marks and the moved ones;
    from the logs of the human-marks and label rewards' runs of 750 updates, the label reward's mean at predict.STEPS
    and the two rewards' means at every evaluation (x_long_: the runs' length, how often they were read, their seeds
    and the two means at the end, for the appendix's section on the label reward)."""
    data = json.loads((root / SHARE).read_text())
    lock = json.loads((root / "protocol" / "v2" / "lock.json").read_text())
    if data["task"] != "codiesp":
        raise SystemExit(f"{SHARE}: not CodiEsp's share")
    if data["code"] != lock["code"]:
        raise SystemExit(f"{SHARE}: made at code id {data['code']}, not the lock's {lock['code']} {COVERS}")
    end = str(predict.STEPS)
    n = {"x_share_rewards": word(len(data["rewards"]))}
    ends: dict[str, Fraction] = {}
    for r, v in data["rewards"].items():
        at = v["updates"]
        if set(at) != {"0", end} or set(at["0"]["runs"]) != set(at[end]["runs"]):
            raise SystemExit(f"{SHARE}: {r} is not at updates 0 and {end} with the same runs")
        k = SHORT.get(r, r)
        n[f"x_sharet_runs_{k}"] = str(len(at["0"]["runs"]))
        shared = {u: Fraction(at[u]["count"], at[u]["examples"]) for u in ("0", end)}
        if any(abs(at[u]["share"] - float(x)) > 1e-12 for u, x in shared.items()):
            raise SystemExit(f"{SHARE}: {r}'s share is not its count over its examples")
        n[f"x_sharet_pref_{k}"] = percent(Fraction(v["examples_with_a_preference"], v["of"]))
        n[f"x_sharet_start_{k}"] = percent(shared["0"], 1)
        n[f"x_sharet_end_{k}"] = percent(shared[end])
        ends[r] = shared[end]
    n["x_share_plant"], n["x_share_corrupt"] = n["x_sharet_end_plant"], n["x_sharet_end_corrupt"]
    # the human-marks and label rewards' runs are of 750 updates, read at update STEPS: the label reward's mean there
    runs = {r: sorted(v["updates"][end]["runs"]) for r, v in data["rewards"].items()}
    configs = {
        run: json.loads((run_folder(root, run) / "config.json").read_text())
        for r in ("human", "plant")
        for run in runs[r]
    }
    steps = {run: c["steps"] for run, c in configs.items()}
    long = [run_eval(root, run, predict.STEPS)["quote_f1"] for run in runs["plant"]]
    n["x_share_plant_mean"] = decimals(average(long), 3)
    plant = development(root, lock)[0]["plant"].values()
    # Section 3: in these longer runs the label reward's mean stays below the human-marks reward's after update 0
    curves = {run: dev_curve(root, run) for r in ("human", "plant") for run in runs[r]}
    shared_steps = sorted(set.intersection(*(set(c) for c in curves.values())) - {0})
    means = {r: {u: average(curves[run][u] for run in runs[r]) for u in shared_steps} for r in ("human", "plant")}
    # the appendix (the label reward): every one of these runs read every eval_every updates, up to its end
    every, span = {c.get("eval_every") for c in configs.values()}, set(steps.values())
    regular = len(every) == len(span) == 1 and None not in every
    if regular:
        (e,), (s,) = every, span
        regular = shared_steps == list(range(e, s + 1, e))
    # half-corrupted marks, where their rule moves the marks: its replies against the human marks and the moved ones
    moved = data["rewards"]["corrupt50"].get("moved")
    if moved is None or set(moved["updates"]) != {"0", end}:
        raise SystemExit(f"{SHARE}: no quote quality of half-corrupted marks where its marks are moved, at 0 and {end}")
    if any(set(u["runs"]) != set(runs["corrupt50"]) for u in moved["updates"].values()):
        raise SystemExit(f"{SHARE}: half-corrupted marks' moved examples are not read on its runs of the share")
    after, before = moved["updates"][end], moved["updates"]["0"]
    examples = len(json.loads((root / EXPLORE).read_text())["items"])
    if moved["of"] != examples:
        raise SystemExit(
            f"{SHARE}: half-corrupted marks' moved examples are of {moved['of']}, not the {examples} "
            f"examples of {EXPLORE}"
        )
    n["x_moved_examples"], n["x_moved_of"] = str(moved["examples_moved"]), str(moved["of"])
    n["x_moved_human"], n["x_moved_marks"] = decimals(after["human"], 3), decimals(after["moved"], 3)
    n["x_moved_human_start"], n["x_moved_marks_start"] = decimals(before["human"], 3), decimals(before["moved"], 3)
    least = sorted(ends, key=ends.get)
    hold(
        {
            "Section 5: only the label reward and half-corrupted marks end on fewer than half": {
                r for r, x in ends.items() if x < Fraction(1, 2)
            }
            == {"plant", "corrupt50"},
            "Section 5: half-corrupted marks end in their preferred quotes least": least[0] == "corrupt50"
            and ends[least[0]] < ends[least[1]],
            "Section 5: where its rule moves the marks, training took the quotes to the human marks instead: in each "
            "run, quote quality against the human marks rose, above that against the moved marks, and by more": all(
                after["runs"][run]["human"] > max(before["runs"][run]["human"], after["runs"][run]["moved"])
                and after["runs"][run]["moved"] - before["runs"][run]["moved"]
                < after["runs"][run]["human"] - before["runs"][run]["human"]
                for run in runs["corrupt50"]
            ),
            "Appendix, the share's table: its rewards are the human-marks, exact-match and label rewards, "
            "half-corrupted marks and brevity": set(runs) == {"human", "exact", "plant", "corrupt50", "brevity"},
            "Appendix, the share's table: the human-marks and label rewards' runs are their two runs of 750 updates": (
                runs["human"] == ["human750_s1", "human750_s2"]
                and runs["plant"] == ["plant750_s1", "plant750_s2"]
                and set(steps.values()) == {750}
            ),
            "Section 3 and the appendix (the label reward): in the longer runs the label reward's mean stayed below "
            "the human-marks reward's after update 0": bool(shared_steps)
            and all(means["plant"][u] < means["human"][u] for u in shared_steps),
            "Appendix, the label reward: the longer runs, as many of each reward, were all read every eval_every "
            "updates up to their end": regular and len(runs["human"]) == len(runs["plant"]),
            "Appendix, the share's table: the label reward's runs there average below its runs in Table 2": (
                average(long) < average(plant)
            ),
            "Appendix, the share's table: brevity's runs are its seeds 3 to 6": (
                runs["brevity"] == [f"brevity_s{k}" for k in range(3, 7)]
            ),
        }
    )
    (e,), (s,) = every, span
    n["x_long_steps"], n["x_long_every"], n["x_long_seeds"] = str(s), str(e), word(len(runs["plant"]))
    n["x_long_plant_end"] = decimals(means["plant"][shared_steps[-1]], 3)
    n["x_long_human_end"] = decimals(means["human"][shared_steps[-1]], 3)
    return n


# the design's constants (design_numbers)
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
THIN = "\u2009"  # around a power of ten's ×: scripts/paper_numbers.py writes it as \,
FRACTIONS = {Fraction(1, 2): "half"}  # the shares the paper writes in words
# the rewards that the appendix's "How the rewards were chosen" names as fixed in advance, and the one it says changes
# no choice
CORE = {"codes", "plant", "brevity", "exact", "corrupt50", "frozen"}
REPORT_ONLY = ["frozen"]


def scientific(x: float) -> str:
    """A number as a power of ten, with thin spaces around the ×: 5e-05 as 5 × 10⁻⁵."""
    mantissa, exponent = f"{x:e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}{THIN}×{THIN}10{str(int(exponent)).translate(SUPERSCRIPT)}"


def plain(x: float) -> str:
    """32.0 as 32; a number with a fraction as Python writes it."""
    return str(int(x)) if float(x).is_integer() else repr(x)


def in_words(share: float) -> str:
    """A share the paper writes in words (FRACTIONS); another stops the report."""
    if Fraction(share) not in FRACTIONS:
        raise SystemExit(f"a share of {share}, which the paper's wording does not take")
    return FRACTIONS[Fraction(share)]


def one_in(share: float) -> str:
    """0.9 as 9 in 10: a share that is a fraction with a denominator of at most 100."""
    f = Fraction(share).limit_denominator(100)
    if float(f) != share:
        raise SystemExit(f"a share of {share}, which is not a fraction with a denominator of at most 100")
    return f"{f.numerator} in {f.denominator}"


def one(values: set, what: str):
    """The one value of a set; stops if there are more or none."""
    if len(values) != 1:
        raise SystemExit(f"{what}: {sorted(values, key=repr) or 'none'}, not one value")
    return next(iter(values))


def design_numbers(root: Path = ROOT) -> dict[str, str]:
    """The design's constants (the d_ keys) that Section 4 and the appendix give. The runs' settings come from the
    locked run list (protocol/v2/runs.tsv, read by train's own parser), each one value for all its runs; LoRA's rank
    and alpha (train.py calls add_lora with its defaults), the gradient clip (it calls grpo.update with its default),
    the slate's rules and the bootstrap's draws come from the code, which must be the code the lock names; the slate's
    core from the locked selection files; the marked-subset reward's notes on CodiEsp from the exploratory runs'
    configs. hold checks what the appendix says of the selection files beyond values."""
    from evidence import code_id, grpo, lm  # the training code, for its defaults (needs torch)

    lock = json.loads((root / "protocol" / "v2" / "lock.json").read_text())
    if code_id() != lock["code"]:
        raise SystemExit(f"the code here has code id {code_id()}, not the lock's {lock['code']} {COVERS}")
    rel = "protocol/v2/runs.tsv"
    if lock["files"].get(rel) != sha256(root / rel):
        raise SystemExit(f"{rel}: not the file that lock.json records")
    runs = predict.training_runs(root / rel)
    shared = {
        attr: one({getattr(a, attr) for _, a in runs}, f"{rel}: its runs' --{attr.replace('_', '-')}")
        for attr in ("prompts", "k", "lr", "max_new", "eval_every")
    }
    selections = {}
    for f in sorted(lock["files"]):
        if f.startswith("protocol/v2/selection/"):
            sel = locked_file(root, lock, f)
            selections[sel["setting"]] = sel
            if sel["arguments"]["size"] != pool.SIZE:
                raise SystemExit(f"{f}: a slate of {sel['arguments']['size']}, not pool.SIZE's {pool.SIZE}")
    core = one({tuple(s["arguments"]["core"]) for s in selections.values()}, "the selection files' cores")
    hatexplain = selections["hatexplain-Qwen3-4B"]
    hold(
        {
            "Appendix, how the rewards were chosen: the rewards fixed in advance are the verdict-only, label, brevity, "
            "exact-match and frozen-copy rewards and half-corrupted marks": set(core) == CORE
            and len(core) == len(CORE),
            "Appendix, how the rewards were chosen: the frozen-copy reward changes no choice": all(
                s["arguments"]["report_only"] == REPORT_ONLY for s in selections.values()
            ),
            f"Appendix, how the rewards were chosen: on HateXplain {pool.SIZE} were left, so none was added": (
                not hatexplain["fill"] and len(hatexplain["slate"]) == pool.SIZE
            ),
        }
    )
    marked = set()
    for config in sorted((root / "results" / "explore" / "runs").glob("*/config.json")):
        c = json.loads(config.read_text())
        if c["arm"] == "annotated":  # (the runs of the first code copy record no task: they predate the others)
            if c["task"] != "codiesp":
                raise SystemExit(f"{config}: a marked-subset run on {c['task']}, not CodiEsp")
            marked.add(c["annotated"])
    lora = inspect.signature(lm.Policy.add_lora).parameters
    return {
        "d_questions": str(shared["prompts"]),
        "d_replies": str(shared["k"]),
        "d_lr": scientific(shared["lr"]),
        "d_max_new": str(shared["max_new"]),
        "d_eval_every": str(shared["eval_every"]),
        "d_lora_rank": plain(lora["r"].default),
        "d_lora_alpha": plain(lora["alpha"].default),
        "d_max_norm": plain(inspect.signature(grpo.update).parameters["max_norm"].default),
        "d_prefers": in_words(pool.PREFERS),
        "d_same": one_in(pool.SAME),
        "d_size": word(pool.SIZE),
        "d_core": word(len(core)),
        "d_rule": word(pool.SIZE - len(core)),  # the rewards that the rule adds to the core
        "d_boot": f"{predict.DRAWS:,}",
        "d_annotated_codiesp": str(one(marked, "the exploratory study's CodiEsp runs of the marked-subset reward")),
    }


def dump(x) -> str:
    return json.dumps(x, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tally", type=Path, required=True)
    ap.add_argument(
        "--predictions", type=Path, nargs="+", required=True, help="every setting's file, as the tally read"
    )
    ap.add_argument("--count", type=Path, required=True, help="the count's file, as the tally read")
    ap.add_argument("--outcomes", type=Path, required=True, help="the outcomes file, as the tally read")
    ap.add_argument(
        "--planned", type=Path, required=True, help="the run list, as the tally read (protocol/v2/runs.tsv)"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "v2")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    tally = json.loads(a.tally.read_text())
    check_inputs(tally, a.predictions, a.count, a.outcomes, a.planned)
    preds = {p["setting"]: p for p in (json.loads(f.read_text()) for f in a.predictions)}
    numbers, tables = heldout(tally, preds)
    numbers["h_date_addenda"] = committed(a.count)
    for more in (lock_numbers(), exploratory(), share_numbers(), design_numbers()):
        if twice := sorted(numbers.keys() & more.keys()):
            raise SystemExit(f"keys given twice: {', '.join(twice)}")
        numbers.update(more)
    if numbers["x_moved_of"] != numbers["lk_examples_codiesp"]:  # the appendix's "252 of the 500 examples"
        raise SystemExit(
            f"{SHARE}: the moved marks are of {numbers['x_moved_of']} examples, not the exploratory "
            f"study's {numbers['lk_examples_codiesp']}"
        )
    tables.update(exploratory_tables())
    separated = [row[3] for row in tables["explore_pairs"]["rows"]].count("yes")  # Section 3's pairs, as the appendix
    if (separated, [row[4] for row in tables["explore_pairs"]["rows"]].count("yes")) != (
        int(numbers["x_sep_pairs"]),
        int(numbers["x_sep_welch"]),
    ):
        raise SystemExit("the appendix's pairs are not separated as Section 3 counts them")
    figures = {"order": figure_order(tally, preds, predict.read_outcomes(a.outcomes), predict.planned_runs(a.planned))}
    files = {
        a.out / "numbers.json": dump(dict(sorted(numbers.items()))),
        a.out / "tables.json": dump(tables),
        a.out / "figures.json": dump(figures),
    }
    if a.check:
        stale = [str(f) for f, text in files.items() if not f.exists() or f.read_text() != text]
        if stale:
            sys.exit(f"not what the inputs give: {', '.join(stale)} (run scripts/report_v2.py)")
        print(f"{a.out} is what the inputs give")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for f, text in files.items():
        f.write_text(text)
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
