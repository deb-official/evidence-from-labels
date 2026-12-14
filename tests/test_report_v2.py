"""scripts/report_v2.py on a tally that the locked predict.tally makes: three settings of the order test and a
pass/fail-only one, under the held-out settings' names. Every mean is far enough from the others that no call and no
outcome depends on the noise, so each number below is counted by hand from the means."""

import hashlib
import json
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import evidence
from evidence import predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report_v2

TQ, TL, HX, HO = "toxicspans-Qwen3-4B", "toxicspans-Llama-3.1-8B-Instruct", "hatexplain-Qwen3-4B", "hotel-Qwen3-4B"
TASKS = {TQ: "toxicspans", TL: "toxicspans", HX: "hatexplain", HO: "hotel"}
REWARDS = ["codes", "plant", "brevity", "exact", "recall", "logodds"]
N = 80  # items per setting
BAR = 0.5  # the starting level: plant and recall are scored between it and codes
# the score: exact > logodds > plant > recall > codes > brevity
SCORE = {"codes": 0.2, "plant": 0.4, "brevity": 0.1, "exact": 0.8, "recall": 0.35, "logodds": 0.6}
TRUTH = {  # the outcome means: the score is wrong on codes|plant and plant|recall in each setting, on codes|recall in
    # TL, and on plant|brevity in HX, where codes and brevity tie
    TQ: {"codes": 0.30, "plant": 0.25, "brevity": 0.20, "exact": 0.70, "recall": 0.45, "logodds": 0.55},
    TL: {"codes": 0.30, "plant": 0.25, "brevity": 0.20, "exact": 0.70, "recall": 0.28, "logodds": 0.55},
    HX: {"codes": 0.30, "plant": 0.25, "brevity": 0.30, "exact": 0.70, "recall": 0.45, "logodds": 0.55},
}
CORRELATION = {"codes": None, "plant": 0.1, "brevity": 0.3, "exact": -0.2, "recall": 0.2, "logodds": -0.1}  # reversed
AGREEMENT = {"codes": None, "plant": 0.3, "brevity": 0.1, "exact": 0.4, "recall": 0.2, "logodds": 0.5}  # exact|logodds
RERANK16 = dict(SCORE, exact=0.6, logodds=0.8)  # the score's order but exact|logodds
DEVELOPMENT = {  # the score's call on 9 pairs; plant|recall a tie there, so no call on it, nor on any pair with logodds
    "codes": [0.30, 0.301],
    "plant": [0.50, 0.501],
    "exact": [0.70, 0.701],
    "brevity": [0.10, 0.101],
    "recall": [0.5002, 0.5008],
}
HOTEL = {  # (score, outcome, correlation, agreement): plant and sentence pass, brevity fails, all three right
    "codes": (0.2, 0.30, None, None),
    "plant": (0.6, 0.40, 0.2, 0.1),
    "sentence": (0.7, 0.50, -0.1, 0.2),
    "brevity": (0.1, 0.10, 0.1, -0.1),
}
OFFSETS = (-0.002, -0.001, 0.0, 0.001, 0.002)  # seeds 1 to 5 of every cell: equal means tie, .02 apart do not


def column(mean, rng):
    return [None] * N if mean is None else [mean + rng.gauss(0, 0.02) for _ in range(N)]


def values(means, rng):
    return {r: column(m, rng) for r, m in means.items()}


def order_setting(name, rng, correlation=CORRELATION):
    items = [[f"{TASKS[name]}{i}", "x"] for i in range(N)]
    methods = {
        "score": values(SCORE, rng),
        "correlation": values(correlation, rng),
        "agreement": values(AGREEMENT, rng),
    }
    pred = predict.predictions(name, TASKS[name], items, methods)
    trial = dict(TRUTH[name], brevity=0.35) if name == HX else TRUTH[name]  # the trial calls brevity above codes there
    for m, means in (("start", SCORE), ("rerank16", RERANK16), ("rerank1024", SCORE), ("trial", trial)):
        pred = predict.add(pred, m, items, values(means, rng))
    pred = predict.development(pred, DEVELOPMENT)
    return predict.with_pass_fail(predict.add(pred, "bar", items, {"bar": column(BAR, rng)}))


def hotel(rng):
    items = [[f"hotel{i}", "x"] for i in range(N)]
    methods = {
        m: values({r: v[k] for r, v in HOTEL.items()}, rng)
        for m, k in (("score", 0), ("correlation", 2), ("agreement", 3))
    }
    pred = predict.predictions(HO, "hotel", items, methods)
    return predict.with_pass_fail(predict.add(pred, "bar", items, {"bar": column(BAR, rng)}))


def runs_of(seeds=5, short=None):
    """The outcomes and the planned seeds that build's tally reads. short: a (setting, reward) whose runs gave seeds 1
    and 2 only."""
    truth = {**TRUTH, HO: {r: v[1] for r, v in HOTEL.items()}}
    outcomes = {(s, r): {k + 1: m + OFFSETS[k] for k in range(seeds)} for s, t in truth.items() for r, m in t.items()}
    planned = {key: list(range(1, seeds + 1)) for key in outcomes}
    if short:
        outcomes[short] = {k: v for k, v in outcomes[short].items() if k <= 2}
    return outcomes, planned


def write_runs(outcomes, planned, folder):
    """The outcomes file and the run list, as predict outcomes and scripts/v2_runs.py write them."""
    rows = ["setting\treward\tseed\tvalue"]
    rows += [f"{s}\t{r}\t{k}\t{v!r}" for (s, r), cell in sorted(outcomes.items()) for k, v in sorted(cell.items())]
    (folder / "outcomes.tsv").write_text("\n".join(rows) + "\n")
    lines = []
    for (s, r), seeds in sorted(planned.items()):
        task = TASKS[s]
        for k in seeds:
            lines.append(
                f"{s}_{r}_s{k}\ttrain --model {s.removeprefix(task + '-')} --task {task} --arm {r} --seed {k} "
                "--steps 150 --final test"
            )
    (folder / "runs.tsv").write_text("\n".join(lines) + "\n")
    return folder / "outcomes.tsv", folder / "runs.tsv"


def build(seeds=5, correlation_hx=CORRELATION, short=None):
    """The settings' files, the tally and the count. short: a (setting, reward) whose runs gave seeds 1 and 2 only."""
    rng = random.Random(1)
    preds = [order_setting(s, rng, correlation_hx if s == HX else CORRELATION) for s in (TQ, TL, HX)] + [hotel(rng)]
    outcomes, planned = runs_of(seeds, short)
    counted = {TQ: REWARDS, TL: REWARDS, HX: REWARDS, HO: list(HOTEL)}
    count = predict.disagreement_count(preds, counted, [HO])  # as predict count records it before the runs
    tally = predict.tally(preds, outcomes, counted, planned, pass_fail_only=[HO], count=count)
    as_written = json.loads(json.dumps(tally))  # as the tally command writes it
    return {p["setting"]: p for p in preds}, as_written, count


@pytest.fixture(scope="module")
def made():
    preds, tally, count = build()
    numbers, tables = report_v2.heldout(tally, preds)
    return preds, tally, numbers, tables, count


def test_the_numbers_of_the_claim_and_of_the_order_test(made):
    _, _, n, _, _ = made
    # correlation orders the ten pairs without codes in each setting, all against the score: right on plant|recall
    # (and on plant|brevity in HX), the score on the others
    assert (n["h_claim_k"], n["h_claim_j"], n["h_claim_n"]) == ("26", "4", "30")
    assert (n["h_claim_lead"], n["h_claim_interval"], n["h_claim_p"]) == ("22", "[22, 22]", "<.001")
    assert (n["h_claim_standing"], n["h_promoted"]) == ("ahead", "yes")
    # agreement on samples orders exact|logodds against the score in each setting: 3 contested pairs, no test
    assert [n[f"h_b1_{x}"] for x in ("k", "j", "n", "lead", "interval", "p", "standing")] == [
        "3",
        "0",
        "3",
        "3",
        "[3, 3]",
        ".125",
        "level",
    ]
    assert (n["h_b2_n"], n["h_pairs_in"], n["h_pairs_sep"], n["h_left"]) == ("45", "45", "44", "none")
    assert (n["h_b2_x"], n["h_b2_y"], n["h_b2_test"]) == ("30", "27", "no")
    assert (n["h_result_best16"], n["h_result_trial"]) == ("level", "behind")
    assert (n["h_result_best1024"], n["h_result_weighted"]) == ("level", "level")


def test_the_robustness_numbers(made):
    _, _, n, _, _ = made
    assert n["h_rob_leave_out"] == "against agreement over all candidates: none"
    assert (n["h_rob_recall"], n["h_rob_setting"]) == ("unchanged", "unchanged")
    # correlation's contested pairs without exact: 6 in each setting, the score right on 5, 5 and 4
    assert (n["h_rob_free_n"], n["h_rob_free_standing"]) == ("18", "ahead")
    # the separated pairs without exact: 10 + 10 + 9, the score wrong on 2, 3 and 3 of them
    assert (n["h_rob_u"], n["h_rob_v"]) == ("21", "29")


def test_each_change_in_robustness_is_named(made):
    preds, tally, _, _, _ = made
    t = json.loads(json.dumps(tally))
    cor = t["methods"]["correlation"]["against_score"]
    cor["without_recall"]["standing"] = "level"
    cor["leave_one_out"]["exact"]["standing"] = "level"
    t["methods"]["agreement"]["against_score"]["per_setting"][HX]["method_better"] = True
    n, _ = report_v2.heldout(t, preds)
    assert n["h_rob_recall"] == "level against agreement over all candidates (ahead with it)"
    assert n["h_rob_leave_out"] == "against agreement over all candidates: exact-match reward"
    assert n["h_rob_setting"] == "agreement on the starting model's samples did better on HateXplain, Qwen3-4B"
    t["methods"]["agreement"]["against_score"]["test"] = True  # branch B1: a test, but the score is level against it
    assert report_v2.heldout(t, preds)[0]["h_rob_leave_out"] == n["h_rob_leave_out"]
    cor["standing"] = "level"  # ahead of neither: no reward is left out
    assert report_v2.heldout(t, preds)[0]["h_rob_leave_out"] == "—"
    t["rule"] = "welch"
    with pytest.raises(SystemExit, match="the paper reports the tally by 'se'"):
        report_v2.heldout(t, preds)


def test_the_development_order_s_numbers(made):
    _, _, n, _, _ = made
    assert n["h_dev_same"] == "yes"
    # its 9 pairs in each setting, less codes|brevity in HX; the score (its call) wrong on codes|plant, on codes|recall
    # in TL and on plant|brevity in HX
    assert (n["h_dev_y"], n["h_dev_x"]) == ("26", "21")
    # plant|recall and the five pairs with logodds in each setting: the score wrong on plant|recall
    assert (n["h_dev_w"], n["h_dev_z"]) == ("18", "15")


def test_the_pass_fail_numbers(made):
    _, tally, n, _, _ = made
    assert (n["h_pf_r"], n["h_pf_of"], n["h_pf_undecided"]) == ("15", "17", "1")
    assert tally["pass_fail"]["interval"] == pytest.approx([0.6356, 0.9854], abs=1e-4)
    assert n["h_pf_interval"] == "[.63, .99]"  # rounded outward
    assert [n[f"h_pf_result_{t}"] for t in ("tq", "tl", "hx", "ho")] == ["all but one", "holds", "all but one", "holds"]
    assert [n[f"h_pf_wrong_{t}"] for t in ("tq", "tl", "hx", "ho")] == [
        "key-word recall",
        "none",
        "key-word recall",
        "none",
    ]
    # plant and recall are called to fail and ordered above codes; recall trains better than codes but in TL
    assert [n[f"h_mid_{x}_tq"] for x in "nsbot"] == ["2", "2", "1", "1", "0"]
    assert [n[f"h_mid_{x}_tl"] for x in "nsbot"] == ["2", "2", "2", "0", "0"]
    assert [n[f"h_mid_{x}_hx"] for x in "nsbot"] == ["2", "2", "1", "1", "0"]
    assert not any(k.endswith("_ho") and k.startswith("h_mid") for k in n)  # hotel has no order test


def test_a_reward_between_the_two_points_with_a_predicted_tie_is_counted_apart(made):
    preds, tally, _, _, _ = made
    tied = json.loads(json.dumps(preds))
    tied[TQ]["pass_fail"]["score"]["recall"]["call"] = 0
    n, tables = report_v2.heldout(tally, tied)
    assert [n[f"h_mid_{x}_tq"] for x in "nsbot"] == ["1", "1", "1", "0", "1"]
    assert tables["passfail"]["rows"][0][5] == "1: pass/fail 1, order 0; 1 more with a predicted tie"


def test_the_order_test_s_table(made):
    _, _, _, tables, _ = made
    t = tables["order"]
    assert [len(r) for r in t["rows"]] == [len(t["head"])] * 5
    assert sum(span for _, span in t["groups"]) == len(t["head"])
    assert t["title"] == "45 pairs of the order test, of which training separated 44"
    # B2: agreement on the starting model's samples is no test, so it is reported, with best of 16 and the trial
    assert t["bands"] == [
        [1, "Decides the claim"],
        [2, "Reported; the claim asks only that the score not be behind agreement on the starting model's samples"],
    ]
    assert t["rows"] == [
        ["the score", "45", "36 of 44", *[""] * 8],
        [
            "agreement over all candidates",
            "30",
            "4 of 44",
            "30",
            "0",
            "0",
            "30",
            "26",
            "4",
            "22 [22, 22], <.001",
            "ahead",
        ],
        [
            "agreement on the starting model's samples",
            "30",
            "23 of 44",
            "3",
            "0",
            "0",
            "3",
            "3",
            "0",
            "3 [3, 3], .125",
            "level",
        ],
        ["best of 16 samples", "45", "33 of 44", "3", "0", "0", "3", "3", "0", "3 [3, 3], .125", "level"],
        # on the means of seeds 2 to 5; its record over all separated pairs would count its own seed
        ["the trial run", "45", "—", "9", "0", "0", "8", "0", "8", "−8 [−8, −8], 1.000", "behind"],
    ]


def test_agreement_on_samples_decides_when_its_comparison_is_a_test(made):
    """B1 (a count of 12 pairs or more): its row moves under "Decides the claim"."""
    preds, tally, _, _, _ = made
    b1 = json.loads(json.dumps(tally))
    b1["methods"]["agreement"]["against_score"]["test"] = True
    lists = report_v2.order_lists(b1)
    assert report_v2.table3(b1, preds, lists)["bands"] == [[1, "Decides the claim"], [3, "Reported"]]


def test_the_pass_fail_table(made):
    _, _, _, tables, _ = made
    assert tables["passfail"]["rule_before"] == [4]  # the row over the four settings
    assert tables["passfail"]["rows"] == [
        [
            "ToxicSpans, Qwen3-4B",
            "5",
            "5",
            "4",
            "all but one (key-word recall)",
            "2: pass/fail 1, order 1",
            "1 of 5",
            "3 of 5",
            "0",
        ],
        [
            "ToxicSpans, Llama-3.1-8B-Instruct",
            "5",
            "5",
            "5",
            "holds",
            "2: pass/fail 2, order 0",
            "0 of 5",
            "2 of 5",
            "0",
        ],
        [
            "HateXplain, Qwen3-4B",
            "5",
            "4",
            "3",
            "all but one (key-word recall)",
            "2: pass/fail 1, order 1",
            "1 of 4",
            "3 of 4",
            "1",
        ],
        ["hotel reviews, Qwen3-4B", "3", "3", "3", "holds", "—", "1 of 3", "3 of 3", "0"],
        ["over the four", "18", "17", "15", ".88 [.63, .99]", "", "3 of 17", "11 of 17", "1"],
    ]


def test_the_pass_fail_table_when_no_reward_was_separated():
    v = {"of": 0, "undecided": 3, "right": 0, "h2": "no test", "wrong": [], "baselines": {}}
    record = {"settings": {"toxicspans-Qwen3-4B": v}, "right": 0, "of": 0, "interval": None, "undecided": 3}
    rows = report_v2.table4(record, {"toxicspans-Qwen3-4B": None}, [])["rows"]
    assert rows[-1][:5] == ["over the one", "3", "0", "0", "—"]


def test_a_setting_that_left_the_test():
    """TL's runs of the label reward gave 2 seeds only, so TL leaves the test: what it would have given is "—"."""
    preds, tally, _ = build(short=(TL, "plant"))
    n, tables = report_v2.heldout(tally, preds)
    assert n["h_left"] == "ToxicSpans, Llama-3.1-8B-Instruct"
    assert (n["h_claim_k"], n["h_claim_j"], n["h_claim_n"]) == ("17", "3", "20")  # TQ's 9 and 1, HX's 8 and 2
    assert (n["h_b2_n"], n["h_pairs_in"], n["h_pairs_sep"]) == ("45", "30", "29")
    assert [n[f"h_mid_{x}_tl"] for x in "nsbot"] == ["—"] * 5
    assert (n["h_pf_result_tl"], n["h_pf_wrong_tl"]) == ("dropped out", "none")
    assert (n["h_pf_r"], n["h_pf_of"], n["h_pf_undecided"], n["h_pf_interval"]) == ("10", "12", "6", "[.51, .98]")
    rows = tables["passfail"]["rows"]
    assert rows[1] == ["ToxicSpans, Llama-3.1-8B-Instruct", "5", "—", "—", "dropped out", "—", "—", "—", "5"]
    assert rows[-1] == ["over the four", "18", "12", "10", ".83 [.51, .98]", "", "3 of 12", "9 of 12", "6"]
    assert tables["order"]["rows"][-1][6:] == ["5", "0", "5", "−5 [−5, −5], 1.000", "behind"]  # TQ's 2, HX's 3
    assert tables["order"]["title"] == (
        "45 pairs of the order test, 30 of them in the settings that did not drop out, of which training separated 29"
    )


def test_too_few_seeds_besides_the_trial_s_and_a_measure_better_in_a_setting():
    # with seeds 1 to 3, no setting has 3 seeds besides the trial's own; in HX, correlation orders as training does
    preds, tally, _ = build(seeds=3, correlation_hx={"codes": None, **{r: TRUTH[HX][r] - 0.5 for r in REWARDS[1:]}})
    n, tables = report_v2.heldout(tally, preds)
    assert n["h_result_trial"] == "not compared"
    assert tables["order"]["rows"][-1] == ["the trial run", "45", "—", "9", "0", "0", *["—"] * 4, "not compared"]
    assert n["h_rob_setting"] == "agreement over all candidates did better on HateXplain, Qwen3-4B"
    # in HX it is right on plant|recall, plant|brevity and on the pairs the score gets right: 2 contested pairs there
    assert (n["h_claim_k"], n["h_claim_j"], n["h_claim_n"]) == ("18", "4", "22")


def test_what_the_inputs_lack_stops_the_report(made):
    preds, tally, _, _, _ = made
    with pytest.raises(SystemExit, match="no setting file for hotel-Qwen3-4B"):
        report_v2.heldout(tally, {s: p for s, p in preds.items() if s != HO})
    changed = json.loads(json.dumps(preds))
    changed[TQ]["methods"]["correlation"]["pairs"]["plant|brevity"]["call"] = 1  # now the score's call
    with pytest.raises(SystemExit, match="29 contested pairs in the settings' files, 30 in the tally"):
        report_v2.heldout(tally, changed)
    with pytest.raises(SystemExit, match="records no count"):
        report_v2.heldout({**tally, "count": None}, preds)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_files_the_check_and_the_day_of_the_count(made, tmp_path, monkeypatch):
    preds, tally, numbers, tables, count = made
    chosen_stand_in(monkeypatch, [])  # the lock's numbers, which the file also holds, read the data
    lock = report_v2.lock_numbers()
    folder = tmp_path / "addenda"
    folder.mkdir()
    files = []
    for s, p in preds.items():
        files.append(folder / f"{s}.json")
        files[-1].write_text(json.dumps(p))
    count_file = folder / "count.json"
    outcomes, planned = runs_of()
    outcomes_file, planned_file = write_runs(outcomes, planned, tmp_path)

    def record(provenance, **over):
        count_file.write_text(json.dumps({**count, **over, "provenance": provenance}))
        inputs = {
            "predictions": {f"protocol/v2/addenda/{f.name}": sha(f) for f in files},
            "count": {"protocol/v2/addenda/count.json": sha(count_file)},
            "outcomes": {"results/v2/outcomes.tsv": sha(outcomes_file)},
            "planned": {"protocol/v2/runs.tsv": sha(planned_file)},
        }
        (tmp_path / "tally.json").write_text(json.dumps({**tally, "inputs": inputs}))  # as predict tally records them

    def commit(when):
        git = ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        git += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        subprocess.run([*git, "add", "count.json"], check=True)
        dates = {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        subprocess.run([*git, "commit", "-q", "-m", "count"], check=True, env={**os.environ, **dates})

    args = ["--tally", str(tmp_path / "tally.json"), "--predictions", *map(str, files)]
    args += ["--count", str(count_file), "--outcomes", str(outcomes_file), "--planned", str(planned_file)]
    args += ["--out", str(tmp_path / "out")]
    record({"run": 1})
    with pytest.raises(SystemExit, match="not committed"):
        report_v2.main(args)
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    commit("2026-12-14T03:00:00+00:00")  # 22:00 on the 13th, US Eastern
    record({"run": 2})  # predict count run again: only its provenance changes
    commit("2026-12-16T15:00:00+00:00")
    report_v2.main(args)
    written = json.loads((tmp_path / "out" / "numbers.json").read_text())
    exploratory = {**report_v2.exploratory(), **report_v2.share_numbers()}
    design = report_v2.design_numbers()
    assert written == {**numbers, "h_date_addenda": "13 December 2026", **lock, **exploratory, **design}
    assert json.loads((tmp_path / "out" / "tables.json").read_text()) == {**tables, **report_v2.exploratory_tables()}
    figures = json.loads((tmp_path / "out" / "figures.json").read_text())
    assert figures == {"order": json.loads(json.dumps(report_v2.figure_order(tally, preds, outcomes, planned)))}
    real = report_v2.exploratory_tables
    # the appendix's table separates a pair that Section 3 does not: by two standard errors, then by Welch's t
    for column in (3, 4):

        def flipped(root=report_v2.ROOT, column=column):
            t = real(root)
            next(row for row in t["explore_pairs"]["rows"] if row[column] == "no")[column] = "yes"
            return t

        monkeypatch.setattr(report_v2, "exploratory_tables", flipped)
        with pytest.raises(SystemExit, match="not separated as Section 3 counts them"):
            report_v2.main(args)
    monkeypatch.setattr(report_v2, "exploratory_tables", real)
    report_v2.main([*args, "--check"])
    (tmp_path / "out" / "tables.json").write_text("{}\n")
    with pytest.raises(SystemExit, match="not what the inputs give"):
        report_v2.main([*args, "--check"])
    files[0].write_text(json.dumps(preds[TQ], indent=1))  # the same predictions in other bytes: not the file it read
    with pytest.raises(SystemExit, match="not those the tally read"):
        report_v2.main(args)
    files[0].write_text(json.dumps(preds[TQ]))
    record({"run": 3}, methods={})  # changed in more than its provenance
    with pytest.raises(SystemExit, match="and not only its provenance"):
        report_v2.main(args)
    tally_file = json.loads((tmp_path / "tally.json").read_text())
    tally_file["inputs"]["count"] = {"protocol/v2/addenda/count.json": "0" * 64}
    (tmp_path / "tally.json").write_text(json.dumps(tally_file))
    with pytest.raises(SystemExit, match="not the count that the tally read"):
        report_v2.main(args)
    with pytest.raises(SystemExit):  # --count is required
        report_v2.main(args[: args.index("--count")])
    record({"run": 2})
    outcomes_file.write_text(outcomes_file.read_text() + "\n")  # not the outcomes file that the tally read
    with pytest.raises(SystemExit, match="not the outcomes that the tally read"):
        report_v2.main(args)


def test_figure_1_s_right_half(made):
    """Per setting: the starting level, the verdict-only outcome, each reward's point, and the separated pairs that
    the score and agreement over all candidates order differently: 30 over the three settings (agreement's calls are
    the score's reversed), the score right on 26, as Table 3 says."""
    preds, tally, _, tables, _ = made
    outcomes, planned = runs_of()
    got = report_v2.figure_order(tally, preds, outcomes, planned)
    assert set(got) == {TQ, TL, HX}
    tq = got[TQ]
    assert tq["name"] == report_v2.name_of(TQ) and tq["start"] == preds[TQ]["methods"]["bar"]["numbers"]["bar"]
    assert tq["codes"] == pytest.approx(TRUTH[TQ]["codes"], abs=1e-12)
    points = {p["reward"]: p for p in tq["points"]}
    assert list(points) == REWARDS
    assert points["exact"]["outcome"] == pytest.approx(0.70, abs=1e-12)
    assert points["exact"]["score"] == preds[TQ]["methods"]["score"]["numbers"]["exact"]
    assert (points["codes"]["call"], points["codes"]["separated_from_codes"]) == ("none", None)
    assert points["plant"]["call"] in ("pass", "fail", "tie") and points["exact"]["separated_from_codes"] is True
    segments = [g for v in got.values() for g in v["segments"]]
    assert len(segments) == 30 and sum(g["right"] == "score" for g in segments) == 26
    assert sum(g["right"] == "agreement" for g in segments) == 4
    row = next(r for r in tables["order"]["rows"] if r[0] == report_v2.NAMES["correlation"])
    assert row[6:9] == ["30", "26", "4"]  # Table 3's separated contested pairs, the score right, the measure right
    # agreement has no number for the verdict-only reward, so no segment has it; on plant|recall the score is wrong and
    # agreement, which orders recall higher, right
    assert all("codes" not in (g["a"], g["b"]) for g in segments)
    (one,) = [g for g in tq["segments"] if {g["a"], g["b"]} == {"plant", "recall"}]
    assert (one["right"], one["higher"]) == ("agreement", "recall")


def test_figure_1_s_segments_are_checked_pair_by_pair(made):
    """The segments are computed from the predictions and the outcomes, and the tally must record each pair as they
    give it: a pair record with a pair reversed, or with two pairs' settings swapped, stops the figure even though the
    totals are unchanged; so do disagreement pairs that are not the segments."""
    preds, tally, _, _, _ = made
    outcomes, planned = runs_of()
    record = tally["pair_record"]

    def with_record(changed):
        return {**tally, "pair_record": changed}

    i = next(i for i, p in enumerate(record) if p["outcome"] != 0)
    p = record[i]
    a, b = p["pair"].split("|")
    reversed_pair = {
        **p,
        "pair": f"{b}|{a}",
        "outcome": -p["outcome"],
        "calls": {m: None if c is None else -c for m, c in p["calls"].items()},
    }
    # two records of one pair in two settings that differ in outcome or calls, their settings swapped
    k, m = next(
        (k, m)
        for k, q in enumerate(record)
        for m, r in enumerate(record)
        if q["pair"] == r["pair"]
        and q["setting"] < r["setting"]
        and (q["outcome"], q["calls"]) != (r["outcome"], r["calls"])
    )
    swapped = [dict(q) for q in record]
    swapped[k]["setting"], swapped[m]["setting"] = record[m]["setting"], record[k]["setting"]
    for changed in ([*record[:i], reversed_pair, *record[i + 1 :]], swapped):
        with pytest.raises(SystemExit, match="the tally's pair record is not what the predictions and outcomes give"):
            report_v2.figure_order(with_record(changed), preds, outcomes, planned)
    v = tally["methods"]["correlation"]["against_score"]
    others = {**v, "disagreement_pairs": [*v["disagreement_pairs"][1:], "toxicspans-Qwen3-4B:codes|plant"]}
    changed = {
        **tally,
        "methods": {**tally["methods"], "correlation": {**tally["methods"]["correlation"], "against_score": others}},
    }
    with pytest.raises(SystemExit, match="the figure's contested pairs are not those of the tally's record"):
        report_v2.figure_order(changed, preds, outcomes, planned)


def test_figure_1_without_a_setting_that_dropped_out_and_with_seeds_the_tally_did_not_use():
    preds, tally, _ = build(short=(TL, "plant"))
    outcomes, planned = runs_of(short=(TL, "plant"))
    got = report_v2.figure_order(tally, preds, outcomes, planned)
    assert set(got) == {TQ, HX}  # TL dropped out: no panel
    with pytest.raises(SystemExit, match="do not give the seeds that the tally used"):
        report_v2.figure_order(tally, preds, *runs_of())  # all five seeds of TL's label reward: not the tally's


def test_the_forms_of_numbers():
    assert [report_v2.decimals(x) for x in (0.5, 10.5, -0.05, 1.0)] == [".50", "10.50", "−.05", "1.00"]
    # halves round away from zero: a share of counts exactly, a float as written (.285 is .28499999... in binary)
    assert [report_v2.decimals(x) for x in (Fraction(5, 8), 0.625, 0.285, -0.125)] == [".63", ".63", ".29", "−.13"]
    assert report_v2.decimals(0.2279275895682586, 3) == ".228"
    # numpy's floats as Python's; a value that rounds to zero has no sign
    assert report_v2.decimals(np.float64(0.285)) == ".29" and report_v2.percent(np.float64(0.285)) == "29%"
    assert [report_v2.decimals(x, 3) for x in (-0.0004, -0.0005, 0.0004)] == [".000", "−.001", ".000"]
    # a mean and a difference of values as written, exactly: (.285 + .286) / 2 = .2855 rounds up to .286
    assert report_v2.average([0.285, 0.286]) == Fraction(2855, 10000)
    assert report_v2.decimals(report_v2.average([0.285, 0.286]), 3) == ".286"
    assert report_v2.written(0.3) - report_v2.written(0.1) == Fraction(1, 5)
    assert report_v2.word(4) == "four"
    with pytest.raises(SystemExit, match="a count of 0"):
        report_v2.word(0)
    # bounds in pairs: whole, or rounded outward with two decimals
    assert [report_v2.bound(x, up) for x, up in ((4.0, False), (-3.0, True), (0.025, False), (0.025, True))] == [
        "4",
        "−3",
        "0.02",
        "0.03",
    ]
    assert report_v2.bound(-0.025, False) == "−0.03" and report_v2.shares([0.0, 1.0]) == "[.00, 1.00]"
    # three decimals unless they would put p on the other side of .05
    assert [report_v2.p_value(p) for p in (0.0004, 0.0503, 0.0497, 0.125, 1.0)] == [
        "<.001",
        ".0503",
        ".050",
        ".125",
        "1.000",
    ]


def chosen_stand_in(monkeypatch, hotel_keys):
    """curve.chosen without the data: CodiEsp's probe of 500 pairs, and as hotel's first 50 pairs drawn the given
    keys."""
    from types import SimpleNamespace

    def chosen(split, items, task):
        if task == "codiesp" and items == "probe":
            keys = [(f"note{i}", "code") for i in range(500)]
        elif task == "hotel" and items == str(report_v2.FROZEN_ITEMS):
            keys = hotel_keys
        else:
            raise AssertionError((split, items, task))
        return [SimpleNamespace(note=SimpleNamespace(id=a), label=b) for a, b in keys]

    monkeypatch.setattr(report_v2.curve, "chosen", chosen)


def test_the_lock_s_numbers_from_the_locked_files(monkeypatch):
    """On the locked files themselves (protocol/v2 at the lock): the numbers the paper's sections 3, 4 and 7 give."""
    hotel = json.loads((report_v2.ROOT / "protocol/v2/predictions/hotel-Qwen3-4B.json").read_text())["items"]
    chosen_stand_in(monkeypatch, [tuple(k) for k in hotel[:49]] + [("not kept", "a pair")])
    assert report_v2.lock_numbers() == {
        "lk_date": "13 December 2026",  # locked 17:09 UTC, 12:09 Eastern
        "lk_examples_codiesp": "500",
        "lk_examples_toxicspans": "502",
        "lk_examples_hatexplain": "599",
        "lk_examples_hotel": "147",
        "lk_examples_min": "147",
        "lk_examples_max": "599",
        "lk_frozen_hotel": "49",
        # the selection files: 8 contested pairs in each setting; 20 the score calls strictly, 16 of them in the
        # opposite direction to agreement over all candidates, 15 of those with the exact-match reward
        "lk_contested": "24",
        "lk_contested_per_setting": "8",
        "lk_opposite": "16",
        "lk_opposite_exact": "15",
        "lk_score_ties": "4",
        "lk_agree_ties": "4",
        "lk_tox_strict": "12",  # 6 in each ToxicSpans setting
    }


def test_a_file_that_is_not_the_locked_one_stops_the_lock_s_numbers(monkeypatch, tmp_path):
    chosen_stand_in(monkeypatch, [])
    for rel in ("protocol/v2/lock.json", *json.loads((report_v2.ROOT / "protocol/v2/lock.json").read_text())["files"]):
        if rel.startswith("protocol/v2/"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes((report_v2.ROOT / rel).read_bytes())
    sel = tmp_path / "protocol/v2/selection/hatexplain-Qwen3-4B.json"
    d = json.loads(sel.read_text())
    d["differ_counts"]["opposite"] += 1
    sel.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match=r"not the file that lock\.json records"):
        report_v2.lock_numbers(tmp_path)
    lock = json.loads((tmp_path / "protocol/v2/lock.json").read_text())
    lock["files"]["protocol/v2/selection/hatexplain-Qwen3-4B.json"] = hashlib.sha256(sel.read_bytes()).hexdigest()
    (tmp_path / "protocol/v2/lock.json").write_text(json.dumps(lock))
    with pytest.raises(SystemExit, match="differ_counts is not what its pairs give"):
        report_v2.lock_numbers(tmp_path)


def test_the_exploratory_study_s_numbers_from_the_committed_files():
    """On the committed files (development.tsv, the runs' logs, CodiEsp's predictions): the numbers of the exploratory
    study, Table 2 and its sections."""
    assert report_v2.exploratory() == {
        # Table 2: six rewards, 15 pairs, 12 separated by two standard errors and 5 by Welch's t
        "x_table2_rewards": "six",
        "x_table2_pairs": "15",
        "x_sep_pairs": "12",
        "x_sep_welch": "5",
        "x_two_seed_rewards": "three",
        "x_start_level": ".228",
        # training: the mean dev quote F1 after 150 updates, and the seeds
        "x_out_exact": ".771",
        "x_out_plant": ".759",
        "x_out_corrupt": ".752",
        "x_out_description": ".689",
        "x_out_codes": ".565",
        "x_out_brevity": ".278",
        "x_seeds_exact": "2",
        "x_seeds_plant": "5",
        "x_seeds_corrupt": "2",
        "x_seeds_description": "2",
        "x_seeds_codes": "5",
        "x_seeds_brevity": "6",
        "x_brevity_runs": "six",
        "x_brevity_below_start": "four",
        "x_brevity_above_codes": "two",
        "x_trial_without_sep": "3",
        # the score, and agreement over all candidates and on the starting model's samples (with the share of
        # examples where the reward varies)
        "x_score_exact": ".864",
        "x_score_plant": ".536",
        "x_score_corrupt": ".491",
        "x_score_description": ".388",
        "x_score_codes": ".013",
        "x_score_brevity": ".008",
        "x_agree_exact": ".211",
        "x_agree_plant": ".653",
        "x_agree_corrupt": ".501",
        "x_agree_description": ".712",
        "x_agree_brevity": "−.024",
        "x_samples_exact": ".773",
        "x_samples_plant": ".748",
        "x_samples_corrupt": ".887",
        "x_samples_description": ".927",
        "x_samples_brevity": ".568",
        "x_samples_share_exact": "3%",
        "x_samples_share_plant": "25%",
        "x_samples_share_corrupt": "20%",
        "x_samples_share_description": "18%",
        "x_samples_share_brevity": "33%",
        "x_exact_varies_share": "3%",
        "x_brevity_agree_start": ".57",
        # what each orders: of the 15 pairs, of the 12 separated, and as training did
        "x_score_orderable": "15",
        "x_score_sep_right": "12",
        "x_agree_orderable": "10",
        "x_agree_sep_orderable": "8",
        "x_agree_sep_right": "4",
        "x_samples_orderable": "6",
        "x_samples_sep_orderable": "4",
        "x_samples_sep_right": "2",
        "x_best16_orderable": "15",
        "x_best16_sep_orderable": "12",
        "x_best16_sep_right": "3",
        "x_trial_orderable": "15",
        "x_trial_sep_orderable": "12",
        "x_trial_sep_right": "6",
        "x_exact_trial_rank": "fifth",
        "x_other_sep_right_max": "6",  # the trial run's: agreement 4, agreement on samples 2, best of 16 3
        # agreement against the score: 4 separated pairs contested, the score right on each; three rewards that trained
        # worse than the exact-match reward are above it by agreement
        "x_agree_sep_contested": "4",
        "x_out_trained_above": "three",
        # the pass/fail calls, the score against the bar (each example's starting quote quality) by a paired bootstrap,
        # and the four that training separated from the verdict-only reward
        "x_call_exact": "pass",
        "x_call_plant": "pass",
        "x_call_corrupt": "pass",
        "x_call_description": "pass",
        "x_call_brevity": "fail",
        "x_call_codes": "none",
        "x_pf_cases": "four",
        "x_fail_below_brevity": ".005",
        "x_fail_below_start": ".22",
        # brevity's pass/fail calls, each a difference and its 95% interval, rounded outward
        "x_pf_score_brevity": "−.220 [−.245, −.196]",
        "x_pf_samples_brevity": ".568 [.448, .682]",
        "x_pf_agree_brevity": "−.024 [−.027, −.021]",
    }


def explore_tree(tmp_path):
    """A copy of what the exploratory and share numbers read: the lock, the development order, the runs' logs, CodiEsp's
    predictions and the share."""
    root = report_v2.ROOT
    rels = ["protocol/v2/lock.json", "protocol/v2/development.tsv", report_v2.EXPLORE, report_v2.SHARE]
    for logs in report_v2.RUN_LOGS:
        rels += [str(f.relative_to(root)) for f in root.glob(f"{logs}/*/*") if f.name in ("config.json", "evals.jsonl")]
    for rel in rels:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((root / rel).read_bytes())
    return tmp_path


def set_eval(root, run, step, value):
    """A run's dev quote F1 at an update, in its log."""
    log = report_v2.run_folder(root, run)
    rows = [json.loads(x) for x in (log / "evals.jsonl").read_text().splitlines() if x.strip()]
    for e in rows:
        if e.get("step") == step and e.get("split") == "dev":
            e["quote_f1"] = value
    (log / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows))


def set_development(root, run, value):
    """A run's value in development.tsv and in its log, with lock.json recording the new file."""
    rel = "protocol/v2/development.tsv"
    lines = (root / rel).read_text().splitlines(keepends=True)
    head = lines[0].rstrip("\n").split("\t")
    for i, line in enumerate(lines[1:], 1):
        cells = line.rstrip("\n").split("\t")
        if cells[head.index("run")] == run:
            cells[head.index("value")] = repr(value)
            lines[i] = "\t".join(cells) + "\n"
    (root / rel).write_text("".join(lines))
    lock = json.loads((root / "protocol/v2/lock.json").read_text())
    lock["files"][rel] = sha(root / rel)
    (root / "protocol/v2/lock.json").write_text(json.dumps(lock))
    set_eval(root, run, predict.STEPS, value)


def test_what_does_not_match_stops_the_exploratory_numbers(tmp_path):
    root = explore_tree(tmp_path)
    assert report_v2.exploratory(root) == report_v2.exploratory()
    tsv = root / "protocol/v2/development.tsv"
    kept = tsv.read_bytes()
    tsv.write_bytes(kept + b"\n")
    with pytest.raises(SystemExit, match=r"not the file that lock\.json records"):
        report_v2.exploratory(root)
    tsv.write_bytes(kept)
    set_eval(root, "exact_s1", predict.STEPS, 0.5)
    with pytest.raises(SystemExit, match="exact_s1: its log's value at update 150"):
        report_v2.exploratory(root)
    root = explore_tree(tmp_path)
    set_eval(root, "plant_s11", 0, 0.3)
    with pytest.raises(SystemExit, match="start at 2 levels, not one"):
        report_v2.exploratory(root)
    root = explore_tree(tmp_path)
    set_development(root, "brevity_s1", 0.4)  # between the starting level, .228, and the verdict-only mean, .565
    with pytest.raises(SystemExit, match="a brevity run ends between"):
        report_v2.exploratory(root)
    root = explore_tree(tmp_path)
    pred = json.loads((root / report_v2.EXPLORE).read_text())
    (root / report_v2.EXPLORE).write_text(json.dumps({**pred, "task": "hotel"}))
    with pytest.raises(SystemExit, match="not CodiEsp's predictions"):
        report_v2.exploratory(root)


def test_the_share_s_numbers_from_the_committed_file():
    """On results/explore/share_codiesp.json: the share's table and section. At update 150 only the label reward and
    half-corrupted marks are under half."""
    assert report_v2.share_numbers() == {
        "x_share_rewards": "five",
        "x_sharet_runs_human": "2",
        "x_sharet_runs_exact": "2",
        "x_sharet_runs_plant": "2",
        "x_sharet_runs_corrupt": "2",
        "x_sharet_runs_brevity": "4",
        "x_sharet_pref_human": "100%",
        "x_sharet_pref_exact": "86%",  # 431 of 500
        "x_sharet_pref_plant": "85%",  # 427 of 500
        "x_sharet_pref_corrupt": "100%",
        "x_sharet_pref_brevity": "100%",
        "x_sharet_start_human": "2.8%",
        "x_sharet_start_exact": "3.2%",
        "x_sharet_start_plant": "0.9%",
        "x_sharet_start_corrupt": "2.2%",
        "x_sharet_start_brevity": "0.8%",
        "x_sharet_end_human": "65%",
        "x_sharet_end_exact": "72%",
        "x_sharet_end_plant": "46%",
        "x_sharet_end_corrupt": "31%",
        "x_sharet_end_brevity": "94%",
        "x_share_plant": "46%",
        "x_share_corrupt": "31%",
        "x_share_plant_mean": ".691",  # plant750_s1-2 at update 150: (.6367 + .7458) / 2
        # half-corrupted marks on the 252 of 500 validation examples whose marks its rule moves (marks its runs never
        # paid for), its two runs pooled
        "x_moved_examples": "252",
        "x_moved_of": "500",
        "x_moved_human": ".738",
        "x_moved_marks": ".015",
        "x_moved_human_start": ".207",
        "x_moved_marks_start": ".013",
        # the longer runs, read every 50 updates; at update 750 the label reward's two runs average .731 (.7428, .7193)
        # and the human-marks reward's .813 (.8024, .8226)
        "x_long_steps": "750",
        "x_long_every": "50",
        "x_long_seeds": "two",
        "x_long_plant_end": ".731",
        "x_long_human_end": ".813",
    }


def test_a_share_file_that_does_not_fit_stops_the_share_s_numbers(tmp_path):
    root = explore_tree(tmp_path)
    assert report_v2.share_numbers(root) == report_v2.share_numbers()
    kept = json.loads((root / report_v2.SHARE).read_text())

    def at_end(reward, count):
        """The share with a reward's count at update 150 changed, and its share with it."""
        v = kept["rewards"][reward]
        end = {**v["updates"]["150"], "count": count, "share": count / v["updates"]["150"]["examples"]}
        return {**kept, "rewards": {**kept["rewards"], reward: {**v, "updates": {**v["updates"], "150": end}}}}

    plant = kept["rewards"]["plant"]["updates"]["150"]

    def with_moved(data, run=None, of=None, **values):
        """The share with one run's quote quality where the marks are moved (against the human marks, the moved ones)
        after 150 updates changed, or the examples they are of."""
        moved = json.loads(json.dumps(data["rewards"]["corrupt50"]["moved"]))
        if run is not None:
            moved["updates"]["150"]["runs"][run].update(values)
        if of is not None:
            moved["of"] = of
        return {**data, "rewards": {**data["rewards"], "corrupt50": {**data["rewards"]["corrupt50"], "moved": moved}}}

    for changed, match in (
        ({**kept, "task": "hotel"}, "not CodiEsp's share"),
        ({**kept, "code": "0" * 16}, "made at code id 0000000000000000, not the lock's"),
        (
            {**kept, "rewards": {**kept["rewards"], "exact": {**kept["rewards"]["exact"], "updates": {}}}},
            "exact is not",
        ),
        (
            {
                **kept,
                "rewards": {
                    **kept["rewards"],
                    "plant": {
                        **kept["rewards"]["plant"],
                        "updates": {**kept["rewards"]["plant"]["updates"], "150": {**plant, "share": 0.9}},
                    },
                },
            },
            "count over its examples",
        ),
        (at_end("plant", plant["examples"] // 2 + 1), "only the label reward and half-corrupted marks"),
        (at_end("brevity", 1), "half-corrupted marks end in their preferred quotes least"),
        (
            {
                **kept,
                "rewards": {
                    **kept["rewards"],
                    "corrupt50": {k: v for k, v in kept["rewards"]["corrupt50"].items() if k != "moved"},
                },
            },
            "no quote quality of half-corrupted marks where its marks are moved",
        ),
        (with_moved(kept, "corrupt50_s1", human=0.01), "training took the quotes to the human marks instead"),
        # above the moved marks, but it gained less against the human marks (.207 to .30) than against those (.013 to
        # .29)
        (
            with_moved(kept, "corrupt50_s1", human=0.3, moved=0.29),
            "training took the quotes to the human marks instead",
        ),
        (with_moved(kept, of=499), "are of 499, not the 500 examples of"),
    ):
        (root / report_v2.SHARE).write_text(json.dumps(changed))
        with pytest.raises(SystemExit, match=match):
            report_v2.share_numbers(root)
    (root / report_v2.SHARE).write_text(json.dumps(kept))
    set_eval(root, "plant750_s1", predict.STEPS, 0.9)  # the label reward's long runs now average above its runs
    with pytest.raises(SystemExit, match="average below its runs in Table 2"):
        report_v2.share_numbers(root)
    root = explore_tree(tmp_path)
    set_eval(root, "plant750_s1", 50, 0.9)  # at update 50, the label reward's mean above the human-marks reward's
    with pytest.raises(SystemExit, match="label reward's mean stayed below the human-marks reward's after update 0"):
        report_v2.share_numbers(root)
    root = explore_tree(tmp_path)
    config = report_v2.run_folder(root, "plant750_s2") / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "steps": 150}))  # not a run of 750 updates
    with pytest.raises(SystemExit, match="their two runs of 750 updates"):
        report_v2.share_numbers(root)
    root = explore_tree(tmp_path)
    config = report_v2.run_folder(root, "plant750_s2") / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "eval_every": 25}))  # read at another interval
    with pytest.raises(SystemExit, match="were all read every eval_every updates up to their end"):
        report_v2.share_numbers(root)


def test_the_paper_s_sentences_on_the_exploratory_study_are_checked(tmp_path):
    """The pass/fail calls come from the predictions' bar, recorded as their values give them; a sentence of the paper
    that the numbers no longer bear out stops the report."""
    root = explore_tree(tmp_path)
    kept = json.loads((root / report_v2.EXPLORE).read_text())
    bar = kept["methods"]["bar"]

    def write(pred):
        (root / report_v2.EXPLORE).write_text(json.dumps(pred))

    lacking = {**kept, "methods": {m: v for m, v in kept["methods"].items() if m != "bar"}}
    plant = kept["pass_fail"]["score"]["plant"]
    # a bar whose values (and so its numbers and calls) are lower than the starting model's quotes
    idx = predict.draws(len(kept["items"]), f"{predict.SEED}/codiesp")
    lower = {r: [None if v is None else v - 0.2 for v in vs] for r, vs in bar["values"].items()}
    score = kept["methods"]["score"]
    for changed, match in (
        (lacking, "no bar or no pass/fail calls"),
        ({k: v for k, v in kept.items() if k != "pass_fail"}, "no bar or no pass/fail calls"),
        (
            {
                **kept,
                "methods": {**kept["methods"], "bar": {**bar, "values": lower, **predict.method_calls(lower, idx)}},
            },
            "starting level",
        ),
        (  # numbers that are not what the values give: the bar's, or one of the score's (Table 2 would print it)
            {**kept, "methods": {**kept["methods"], "bar": {**bar, "numbers": {"bar": 0.3}}}},
            "bar's numbers or calls are not what its values give",
        ),
        (
            {
                **kept,
                "methods": {**kept["methods"], "score": {**score, "numbers": {**score["numbers"], "description": 0.3}}},
            },
            "score's numbers or calls are not what its values give",
        ),
        (
            {
                **kept,
                "pass_fail": {
                    **kept["pass_fail"],
                    "score": {**kept["pass_fail"]["score"], "plant": {**plant, "call": -1}},
                },
            },
            "a recorded pass/fail call is not what its values give",
        ),
    ):
        write(changed)
        with pytest.raises(SystemExit, match=match):
            report_v2.exploratory(root)
    # agreement on the starting model's samples without its call on brevity: the introduction's sentence fails
    agreement = {r: c for r, c in kept["pass_fail"]["agreement"].items() if r != "brevity"}
    write({**kept, "pass_fail": {**kept["pass_fail"], "agreement": agreement}})
    with pytest.raises(SystemExit, match="agreement on the starting model's samples gives brevity a pass"):
        report_v2.exploratory(root)
    # agreement over all candidates without its call on brevity: the appendix's sentence fails
    correlation = {r: c for r, c in kept["pass_fail"]["correlation"].items() if r != "brevity"}
    write({**kept, "pass_fail": {**kept["pass_fail"], "correlation": correlation}})
    with pytest.raises(SystemExit, match="agreement over all candidates calls brevity a fail"):
        report_v2.exploratory(root)
    with pytest.raises(SystemExit, match="not as the paper says: one; three"):
        report_v2.hold({"one": False, "two": True, "three": False})


EXPLORE_RUNS = [  # every development run's dev quote F1 after 150 updates, by seed; the mean and standard error
    ["exact-match reward", "1, 2", ".768, .775", ".771", ".004"],
    ["label reward", "11–15", ".762, .747, .756, .772, .755", ".759", ".004"],
    ["half-corrupted marks", "1, 2", ".746, .757", ".752", ".005"],
    ["description overlap", "1, 2", ".655, .723", ".689", ".034"],
    ["verdict-only reward", "11–15", ".679, .275, .687, .552, .631", ".565", ".076"],
    ["brevity", "1–6", ".579, .126, .113, .610, .113, .125", ".278", ".100"],
    ["human-marks reward", "11–15", ".789, .785, .793, .766, .783", ".783", ".005"],
    ["marked-subset reward", "1, 2", ".709, .701", ".705", ".004"],
    ["frozen-copy reward", "1, 2", ".310, .619", ".464", ".155"],
    ["shuffled-label reward", "11–15", ".180, .301, .610, .456, .493", ".408", ".075"],
]
EXPLORE_PAIRS = [  # Table 2's 15 pairs by difference: 12 separated by two standard errors, 5 by Welch's t
    ["exact-match reward over brevity", ".494", ".100", "yes", "yes"],
    ["label reward over brevity", ".481", ".100", "yes", "yes"],
    ["half-corrupted marks over brevity", ".474", ".100", "yes", "yes"],
    ["description overlap over brevity", ".411", ".106", "yes", "yes"],
    ["verdict-only reward over brevity", ".287", ".126", "yes", "yes"],
    ["exact-match reward over verdict-only reward", ".206", ".076", "yes", "no"],
    ["label reward over verdict-only reward", ".194", ".076", "yes", "no"],
    ["half-corrupted marks over verdict-only reward", ".187", ".076", "yes", "no"],
    ["description overlap over verdict-only reward", ".124", ".083", "no", "no"],
    ["exact-match reward over description overlap", ".083", ".034", "yes", "no"],
    ["label reward over description overlap", ".070", ".034", "yes", "no"],
    ["half-corrupted marks over description overlap", ".063", ".034", "no", "no"],
    ["exact-match reward over half-corrupted marks", ".020", ".007", "yes", "no"],
    ["exact-match reward over label reward", ".013", ".006", "yes", "no"],
    ["label reward over half-corrupted marks", ".007", ".007", "no", "no"],
]


def test_the_exploratory_study_s_outcome_tables_from_the_committed_files(tmp_path):
    """Every development run, and Table 2's pairs with both separation rules, as the appendix gives them; a reward
    that neither Table 2 nor the others name stops them."""
    tables = report_v2.exploratory_tables()
    assert tables["explore_runs"] == {
        "head": ["reward", "seeds", "quote quality of each run", "mean", "standard error"],
        "rows": EXPLORE_RUNS,
        "left": 3,
        "bands": [
            [0, "the rewards whose scores were computed"],
            [6, "the frozen-copy reward and the comparison rewards"],
        ],
    }
    assert tables["explore_pairs"] == {
        "head": ["pair", "difference", "standard error", "two standard errors", "Welch's t"],
        "rows": EXPLORE_PAIRS,
        "left": 1,
    }
    root = explore_tree(tmp_path)
    rel = "protocol/v2/development.tsv"
    with (root / rel).open("a") as f:
        f.write("lead\t1\t0.5\tlead_s1\t01712b4f6d04f884\n")
    lock = json.loads((root / "protocol/v2/lock.json").read_text())
    lock["files"][rel] = sha(root / rel)
    (root / "protocol/v2/lock.json").write_text(json.dumps(lock))
    with pytest.raises(SystemExit, match="rewards are not Table 2's and frozen, human, permuted, annotated50"):
        report_v2.exploratory_tables(root)


def test_the_forms_of_seeds():
    assert [report_v2.seeds_text(s) for s in ([11, 12, 13, 14, 15], [2, 1], [1, 3, 4], [1, 2, 3])] == [
        "11–15",
        "1, 2",
        "1, 3, 4",
        "1–3",
    ]


def test_a_reward_s_name_in_the_paper_s_tables():
    """Every reward the protocol names has the paper's name; a code name without one stops the report."""
    assert report_v2.reward_name("annotated") == "marked-subset reward"
    assert report_v2.reward_name("corrupt50") == "half-corrupted marks"
    with pytest.raises(SystemExit, match="'corrupt' has no name in the paper's tables"):
        report_v2.reward_name("corrupt")


def test_the_forms_of_a_call_s_interval():
    """Three decimals; the interval rounded away from its inside, so it never looks narrower than it is."""
    assert report_v2.call_interval({"difference": 0.56838, "interval": [0.448632, 0.681191]}) == ".568 [.448, .682]"
    assert report_v2.call_interval({"difference": -0.2196, "interval": [-0.2443, -0.1966]}) == "−.220 [−.245, −.196]"
    # a bound on a multiple of .001 stays; an interval that covers zero keeps three decimals
    assert report_v2.call_interval({"difference": 0.0005, "interval": [-0.0004, 0.002]}) == ".001 [−.001, .002]"
    assert report_v2.call_interval({"difference": 0.0002, "interval": [0, 0.003]}) == ".000 [.000, .003]"
    # one that excludes zero gets the decimals it needs not to touch zero (a tie's look) once rounded outward
    assert report_v2.call_interval({"difference": -0.0004, "interval": [-0.003, -0.0002]}) == "−.0004 [−.0030, −.0002]"
    assert report_v2.call_interval({"difference": 0.00004, "interval": [0.00001, 0.0001]}) == ".00004 [.00001, .00010]"
    with pytest.raises(SystemExit, match="within 10"):
        report_v2.call_interval({"difference": 1e-8, "interval": [1e-9, 1e-7]})


def test_the_forms_of_percents():
    assert [report_v2.percent(x) for x in (0.459, 0.4549, 0.0051, 1.0)] == ["46%", "45%", "1%", "100%"]
    assert [report_v2.percent(x, 1) for x in (0.0094, 0.03248, 0.0286)] == ["0.9%", "3.2%", "2.9%"]
    # a share of counts rounds exactly, halves up: 285 of 1000, 1001 of 2000, 1 of 8
    assert [report_v2.percent(Fraction(285, 1000)), report_v2.percent(Fraction(1001, 2000), 1)] == ["29%", "50.1%"]
    assert report_v2.percent(Fraction(1, 8), 1) == "12.5%" and report_v2.percent(Fraction(1, 8)) == "13%"


DESIGN = {  # the constants Section 4 and the appendix give
    "d_questions": "32",
    "d_replies": "8",
    "d_lr": "5 × 10⁻⁵",
    "d_max_new": "128",
    "d_eval_every": "25",
    "d_lora_rank": "16",
    "d_lora_alpha": "32",
    "d_max_norm": "1",
    "d_prefers": "half",
    "d_same": "9 in 10",
    "d_size": "ten",
    "d_core": "six",
    "d_rule": "four",
    "d_boot": "2,000",
    "d_annotated_codiesp": "50",
}


def test_the_design_s_constants_from_the_locked_files_and_code():
    """On the locked run list and selection files, the code the lock names and the exploratory runs' configs."""
    assert report_v2.design_numbers() == DESIGN


def design_tree(tmp_path):
    """A copy of what the design's constants read: the lock and its files, and the exploratory runs' configs."""
    root = report_v2.ROOT
    lock = json.loads((root / "protocol/v2/lock.json").read_text())
    rels = ["protocol/v2/lock.json", *(f for f in lock["files"] if f.startswith("protocol/v2/"))]
    rels += [str(f.relative_to(root)) for f in root.glob("results/explore/runs/*/config.json")]
    for rel in rels:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((root / rel).read_bytes())
    return tmp_path


def rewrite(root, rel, change):
    """A file of the lock changed, and lock.json made to record the changed file, as if it were the locked one."""
    path = root / rel
    if rel.endswith(".json"):
        d = json.loads(path.read_text())
        change(d)
        path.write_text(json.dumps(d))
    else:
        path.write_text(change(path.read_text()))
    lock = json.loads((root / "protocol/v2/lock.json").read_text())
    lock["files"][rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "protocol/v2/lock.json").write_text(json.dumps(lock))


def test_what_does_not_fit_stops_the_design_s_constants(tmp_path, monkeypatch):
    root = design_tree(tmp_path)
    assert report_v2.design_numbers(root) == DESIGN
    runs = root / "protocol/v2/runs.tsv"
    runs.write_text(runs.read_text() + "\n")
    with pytest.raises(SystemExit, match=r"runs\.tsv: not the file that lock\.json records"):
        report_v2.design_numbers(root)

    def other_lr(text):  # one training run of the list with another learning rate
        lines = text.splitlines(keepends=True)
        i = next(i for i, x in enumerate(lines) if "--steps 150" in x and "--final test" in x and "--lr 5e-5" in x)
        lines[i] = lines[i].replace("--lr 5e-5", "--lr 1e-4")
        return "".join(lines)

    rewrite(root, "protocol/v2/runs.tsv", other_lr)
    with pytest.raises(SystemExit, match=r"its runs' --lr: \[0\.0001, 5e-05\], not one value"):
        report_v2.design_numbers(root)

    selections = sorted(
        f
        for f in json.loads((report_v2.ROOT / "protocol/v2/lock.json").read_text())["files"]
        if f.startswith("protocol/v2/selection/")
    )
    hatexplain = "protocol/v2/selection/hatexplain-Qwen3-4B.json"
    root = design_tree(tmp_path)
    rewrite(root, selections[0], lambda d: d["arguments"].update(core=d["arguments"]["core"][:-1]))
    with pytest.raises(SystemExit, match=r"the selection files' cores: .*not one value"):
        report_v2.design_numbers(root)
    for rel in selections[1:]:  # every setting with the same core, but not the one the appendix names
        rewrite(root, rel, lambda d: d["arguments"].update(core=d["arguments"]["core"][:-1]))
    with pytest.raises(SystemExit, match="how the rewards were chosen: the rewards fixed in advance"):
        report_v2.design_numbers(root)
    root = design_tree(tmp_path)
    rewrite(root, hatexplain, lambda d: d["arguments"].update(report_only=[]))
    with pytest.raises(SystemExit, match="how the rewards were chosen: the frozen-copy reward changes no choice"):
        report_v2.design_numbers(root)
    root = design_tree(tmp_path)
    rewrite(root, hatexplain, lambda d: d.update(fill=["recall"]))
    with pytest.raises(SystemExit, match="how the rewards were chosen: on HateXplain 10 were left"):
        report_v2.design_numbers(root)
    root = design_tree(tmp_path)
    rewrite(root, selections[-1], lambda d: d["arguments"].update(size=12))
    with pytest.raises(SystemExit, match=r"a slate of 12, not pool\.SIZE's 10"):
        report_v2.design_numbers(root)

    root = design_tree(tmp_path)
    config = root / "results/explore/runs/annotated50_s2/config.json"
    c = json.loads(config.read_text())
    config.write_text(json.dumps({**c, "annotated": 60}))
    with pytest.raises(SystemExit, match=r"marked-subset reward: \[50, 60\], not one value"):
        report_v2.design_numbers(root)
    config.write_text(json.dumps({**c, "task": "toxicspans"}))
    with pytest.raises(SystemExit, match="a marked-subset run on toxicspans, not CodiEsp"):
        report_v2.design_numbers(root)

    root = design_tree(tmp_path)
    monkeypatch.setattr(evidence, "code_id", lambda: "0" * 16)
    with pytest.raises(SystemExit, match="code id 0000000000000000, not the lock's fd10f2a47b846423"):
        report_v2.design_numbers(root)


def test_the_forms_of_the_design_s_constants():
    assert report_v2.scientific(5e-5) == "5 × 10⁻⁵"
    assert report_v2.scientific(1.5e-4) == "1.5 × 10⁻⁴"
    assert report_v2.scientific(300.0) == "3 × 10²"
    assert (report_v2.plain(32.0), report_v2.plain(16), report_v2.plain(0.5)) == ("32", "16", "0.5")
    assert report_v2.in_words(0.5) == "half"
    with pytest.raises(SystemExit, match=r"a share of 0\.25, which the paper's wording does not take"):
        report_v2.in_words(0.25)
    assert (report_v2.one_in(0.9), report_v2.one_in(0.95)) == ("9 in 10", "19 in 20")
    with pytest.raises(SystemExit, match="not a fraction with a denominator of at most 100"):
        report_v2.one_in(0.123456)
    assert report_v2.word(10) == "ten"
    with pytest.raises(SystemExit, match="none, not one value"):
        report_v2.one(set(), "the runs")
