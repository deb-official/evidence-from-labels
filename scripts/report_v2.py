#!/usr/bin/env python3
"""Protocol v2's held-out results in the form the paper reports them: every number and word that its sentences and
tables take, read from what the locked commands wrote (protocol/v2/PROTOCOL.md, sections 7 and 11).

    python scripts/report_v2.py --tally results/v2/tally.json --predictions protocol/v2/addenda/<setting>.json ... \
        [--count protocol/v2/addenda/count.json] [--out results/v2]
    python scripts/report_v2.py ... --check     fail if a written file is not what the inputs give

Writes, into --out:
- numbers.json: each held-out number or word by the key that the paper gives it (its \\Slot{k}{key}), as text;
- tables.json: the rows of the order test's table ("order") and of the pass/fail table ("passfail"), in the form of
  report.py's tables (head, left, rows, and groups over the columns).

Nothing that the tally computed is computed again: the order test's records, standings, intervals and p-values, and
the pass/fail record are the tally's (predict tally). Read from the settings' files (the addenda, which the tally read
too) is only what the tally does not write: each measure's predicted orders on the order test's pairs, known before any
outcome (the contested columns, checked against the tally's count of them), whether the order seen in the exploratory
study makes the score's call on every pair it orders, and the score's numbers and the starting level (the rewards
scored between the verdict-only reward's score and the starting level). An input that lacks something a key needs stops
the script, so no key is left empty; "—" marks a value that does not apply. --count names the count's file: the day,
US Eastern, of its last commit is the day the addenda were complete.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from datetime import datetime
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

from evidence import predict

ROOT = Path(__file__).resolve().parents[1]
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
TABLE3 = ("score", "correlation", "agreement", "rerank16", "trial")  # the order test's table, in its order
SETTINGS = {  # each setting: the suffix of its keys in the paper, and its name in the paper's tables
    "toxicspans-Qwen3-4B": ("tq", "ToxicSpans, Qwen3-4B"),
    "toxicspans-Llama-3.1-8B-Instruct": ("tl", "ToxicSpans, Llama-3.1-8B-Instruct"),
    "hatexplain-Qwen3-4B": ("hx", "HateXplain, Qwen3-4B"),
    "hotel-Qwen3-4B": ("ho", "hotel reviews, Qwen3-4B"),
}
VERDICTS = {  # predict.pass_fail's result in a setting, in the paper's words
    "holds": "holds",
    "all but one": "all but one",
    "fails": "fails",
    "no test": "not tested",
    "left the tally": "dropped out",
}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
NONE = "—"  # a value that does not apply
EASTERN = ZoneInfo("America/New_York")


def signed(s: str) -> str:
    """A minus sign, not a hyphen."""
    return s.replace("-", "−")


def decimals(x: float, k: int = 2) -> str:
    """k decimals, without a leading zero: .79, 1.00, −.05."""
    s = f"{x:.{k}f}"
    return signed(s.replace("0.", ".", 1) if s.lstrip("-").startswith("0.") else s)


def bound(x: float) -> str:
    """A bound of an interval in pairs: whole, or with two decimals when the bootstrap's percentile falls between two
    draws (one decimal could show a bound just above zero as 0.0)."""
    return signed(f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.2f}")


def interval(v: list[float]) -> str:
    return f"[{bound(v[0])}, {bound(v[1])}]"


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


def order_lists(tally: dict) -> dict[str, list[str]]:
    """The order test's settings and their rewards, as the count recorded them before the runs."""
    if not tally.get("count"):
        raise SystemExit("the tally records no count, so the order test's settings and rewards are not known")
    return tally["count"]["counted"]


def standing(tally: dict, m: str) -> str:
    """The score against a measure: the tally's ahead, level or behind; not compared when the tally has no record of
    it, or, for the trial run, when no setting of the order test has MIN_SEEDS seeds besides the trial's own."""
    method = tally["methods"].get(m)
    if method is None or "against_score" not in method or (m == "trial" and not method.get("settings")):
        return "not compared"
    return method["against_score"]["standing"]


def met(v: dict, test: bool) -> bool:
    """What the claim asks of the score against a measure of PROMOTE_AGAINST (predict.tally's "promoted"): ahead of it
    when its comparison is a test, not behind it when not."""
    return v["standing"] == "ahead" if test else v["standing"] != "behind"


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


def between(pred: dict, rewards: list[str]) -> list[str]:
    """The rewards that the score places strictly between the verdict-only reward's score and the starting level (the
    bar's number, as the addendum recorded it): there the score's order and the pass/fail call predict opposite
    outcomes against that reward."""
    numbers = pred["methods"]["score"]["numbers"]
    bar = next(iter((pred["methods"].get("bar") or {}).get("numbers", {}).values()), None)
    if bar is None or numbers.get(predict.BASELINE) is None:
        raise SystemExit(f"{pred['setting']}: no starting level or no score for {predict.BASELINE}")
    low, high = sorted((numbers[predict.BASELINE], bar))
    return [r for r in rewards if r != predict.BASELINE and numbers.get(r) is not None and low < numbers[r] < high]


def heldout(tally: dict, preds: dict[str, dict]) -> tuple[dict[str, str], dict[str, dict]]:
    """The held-out numbers and the two tables (module docstring)."""
    lists = order_lists(tally)
    if missing := sorted((set(lists) | set(tally["pass_fail"]["settings"])) - set(preds)):
        raise SystemExit(f"no setting file for {', '.join(missing)}")
    methods = tally["methods"]
    for m in ("score", "correlation", "agreement", "development"):
        if m not in methods:
            raise SystemExit(f"the tally has no record of {NAMES[m]} ({m})")
    n: dict[str, str] = {}

    # the claim: against agreement over all candidates, on the separated contested pairs
    cor = methods["correlation"]["against_score"]
    n["h_claim_k"], n["h_claim_j"], n["h_claim_n"] = (
        str(cor["score_right"]),
        str(cor["method_right"]),
        str(cor["pairs"]),
    )
    n["h_claim_lead"] = signed(str(cor["difference"]))
    n["h_claim_interval"] = interval(cor["interval"])
    n["h_claim_p"] = p_value(cor["sign_p"])
    n["h_claim_standing"] = cor["standing"]
    n["h_promoted"] = "yes" if tally["promoted"] else "no"

    # the order test's pairs; agreement on the starting model's samples on them, before any outcome
    n["h_b2_n"] = str(sum(comb(len(r), 2) for r in lists.values()))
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

    # robustness: (1) each reward left out, (2) without key-word recall, (3) rewards that need no human marks, (4) each
    # setting alone
    lost = [r for r, v in sorted(cor["leave_one_out"].items()) if v["standing"] != "ahead"]
    n["h_rob_leave_out"] = (", ".join(lost) or "none") if cor["standing"] == "ahead" else NONE
    changed = []
    for m in predict.PROMOTE_AGAINST:
        v = methods[m]["against_score"]
        if met(v["without_recall"], v["test"]) != met(v, v["test"]):
            changed.append(f"{v['without_recall']['standing']} against {NAMES[m]}")
    n["h_rob_recall"] = "; ".join(changed) or "unchanged"
    decided = [p for p in tally["pair_record"] if p["outcome"] != 0]
    free = [p for p in decided if not set(p["pair"].split("|")) & predict.MARKS]
    n["h_rob_v"], n["h_rob_u"] = str(len(free)), str(sum(p["right"]["score"] is True for p in free))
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

    # the pass/fail test
    record = tally["pass_fail"]
    n["h_pf_r"], n["h_pf_of"], n["h_pf_undecided"] = str(record["right"]), str(record["of"]), str(record["undecided"])
    n["h_pf_interval"] = (
        NONE
        if record["interval"] is None
        else (f"[{decimals(record['interval'][0])}, {decimals(record['interval'][1])}]")
    )

    # the rewards between the two points, per setting of the order test: separated from the verdict-only reward, and
    # which of the two predictions held (the pass/fail call, or the score's order on the pair with that reward)
    mids = {}
    for s in sorted(lists):
        rows = record["settings"].get(s, {}).get("rewards", {})
        with_codes = {
            next(iter(set(p["pair"].split("|")) - {predict.BASELINE})): p
            for p in tally["pair_record"]
            if p["setting"] == s and predict.BASELINE in p["pair"].split("|")
        }
        mid = between(preds[s], lists[s])
        apart = [r for r in mid if rows.get(r, {}).get("outcome", 0) != 0]
        held = [r for r in apart if rows[r]["right"]]
        order = [r for r in apart if with_codes[r]["right"]["score"]]
        mids[s] = {"between": mid, "separated": apart, "pass_fail": held, "order": order}
        if s in SETTINGS:
            tag = SETTINGS[s][0]
            n[f"h_mid_n_{tag}"], n[f"h_mid_s_{tag}"], n[f"h_mid_b_{tag}"] = (
                str(len(mid)),
                str(len(apart)),
                str(len(held)),
            )
    return n, {"order": table3(tally, preds, lists), "passfail": table4(record, mids)}


def table3(tally: dict, preds: dict[str, dict], lists: dict[str, list[str]]) -> dict:
    """The order test's table. The trial run's record over the separated pairs is not given: those outcomes include its
    own seed, so it is judged only on the other seeds' means (its contested pairs)."""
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
    return {"head": head, "left": 1, "groups": [["", 3], ["contested with the score", 3], ["", 5]], "rows": rows}


def table4(record: dict, mids: dict[str, dict[str, list[str]]]) -> dict:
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
        mid = mids.get(s)
        if mid is None:
            cell = NONE  # no order test in this setting
        elif not mid["between"]:
            cell = "none"
        else:
            cell = f"{len(mid['between'])}: pass/fail {len(mid['pass_fail'])}, order {len(mid['order'])}"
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
                VERDICTS[v["h2"]],
                cell,
                *record_of,
                str(v["undecided"]),
            ]
        )
    share = (
        ""
        if record["interval"] is None
        else (
            f" ({decimals(record['right'] / record['of'])} [{decimals(record['interval'][0])}, "
            f"{decimals(record['interval'][1])}])"
        )
    )
    rows.append(
        [
            f"over the {WORDS.get(len(order), len(order))}",
            str(calls),
            str(record["of"]),
            f"{record['right']}{share}",
            "",
            "",
            *(f"{r} of {k}" for r, k in theirs.values()),
            str(record["undecided"]),
        ]
    )
    return {"head": head, "left": 1, "rows": rows}


def committed(path: Path) -> str:
    """The day, US Eastern, of the last commit that changed path: "13 December 2026"."""
    r = subprocess.run(
        ["git", "-C", str(path.resolve().parent), "log", "-1", "--format=%cI", "--", path.name],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode or not r.stdout.strip():
        raise SystemExit(f"{path}: not committed, so the day the addenda were complete is not known")
    t = datetime.fromisoformat(r.stdout.strip()).astimezone(EASTERN)
    return f"{t.day} {t:%B %Y}"


def dump(x) -> str:
    return json.dumps(x, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tally", type=Path, required=True)
    ap.add_argument(
        "--predictions", type=Path, nargs="+", required=True, help="every setting's file, as the tally read"
    )
    ap.add_argument("--count", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "v2")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    tally = json.loads(a.tally.read_text())
    preds = {p["setting"]: p for p in (json.loads(f.read_text()) for f in a.predictions)}
    numbers, tables = heldout(tally, preds)
    if a.count:
        numbers["h_date_addenda"] = committed(a.count)
    files = {a.out / "numbers.json": dump(dict(sorted(numbers.items()))), a.out / "tables.json": dump(tables)}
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
