import math

import pytest

from evidence import tally

INF = math.inf


def runs(medians: dict, seeds=(1, 2, 3, 4, 5), spread=(0.9, 0.95, 1.0, 1.05, 1.1)) -> dict:
    """Seeds whose median is the given value."""
    return {k: {s: m * f for s, f in zip(seeds, spread, strict=True)} for k, m in medians.items()}


def test_d2a_needs_page_and_every_ratio_within_the_factor():
    t = runs({1: 275, 4: 200, 16: 140, 64: 100})
    pred = [2.75, 2.0, 1.4, 1.0]
    got = tally.d2a(t, pred, 0.01)
    assert got["met"] and got["ratios"] == pytest.approx([2.75, 2.0, 1.4, 1.0])
    assert not tally.d2a(t, pred, 0.2)["met"]  # Page's test did not reject
    assert not tally.d2a(t, [5.0, 2.0, 1.4, 1.0], 0.01)["met"]  # 2.75 is not within 1.5 of 5
    censored = runs({1: INF, 4: 200, 16: 140, 64: 100})
    assert not tally.d2a(censored, pred, 0.01)["met"] and tally.d2a(censored, pred, 0.01)["ratios"][0] is None


def test_d2c_picks_the_nearest_form_and_skips_a_form_with_no_take_off():
    t = runs({1: 900, 4: 500, 16: 210, 64: 100})
    forms = {
        "log": [2.75, 2.0, 1.4, 1.0],
        "linear": [None, None, None, None],
        "count": [9.3, 5.1, 2.1, 1.0],
        "flat": [1.0, 1.0, 1.0, 1.0],
    }
    got = tally.d2c(t, forms)
    assert got["chosen"] == "count" and got["errors"]["linear"] is None
    # a censored sparse level is a lower bound (450/100): it counts against log (2.75 < 4.5), not against count
    late = tally.d2c(runs({1: INF, 4: 480, 16: 200, 64: 100}), forms)
    assert late["observed"][0] == (4.5, True) and late["errors"]["count"] < late["errors"]["log"]
    assert tally.d2c(runs({1: 900, 4: 500, 16: 210, 64: INF}), forms)["chosen"] is None  # the base censored


def test_c_dial_is_the_geometric_mean_of_updates_per_unit():
    got = tally.c_dial(runs({1: 260, 64: 90}), {1: 20.0, 64: 10.0})
    assert got == pytest.approx(math.sqrt(13 * 9))
    assert tally.c_dial(runs({1: INF, 64: 90}), {1: 20.0, 64: 10.0}) is None


def test_d2b_is_thirteen_tau_beside_the_median():
    got = tally.d2b(runs({1: 260, 64: 90}), {1: 20.0, 64: 7.0})
    assert got[1] == {"predicted": 260.0, "observed": pytest.approx(260)} and got[64]["predicted"] == 91.0


def test_a4b_ratio_of_quarters_and_its_form():
    gaps = {f"i{j}": float(j) for j in range(16)}
    u = {s: {f"i{j}": 10.0 + 10.0 * (j >= 4) for j in range(16)} for s in (1, 2, 3)}  # the second quarter at twice
    assert tally.quarter_ratio(gaps, u[1]) == pytest.approx(2.0)
    times = {"log": {f"i{j}": 1.0 + 0.1 * j for j in range(16)}, "linear": {f"i{j}": 10.0**j for j in range(16)}}
    got = tally.a4b({4: u}, {4: gaps}, {4: times})
    assert got[4]["predicted"]["log"] == pytest.approx(1.55 / 1.15)  # the commit's times on the test items
    assert got[4]["value"] == pytest.approx(2.0) and got[4]["chosen"] == "log"
    assert tally.quarter_ratio(dict(list(gaps.items())[:7]), u[1]) is None  # too few test items
    late = {f"i{j}": (INF if j >= 4 else 10.0) for j in range(16)}
    assert tally.quarter_ratio(gaps, late) == INF


def test_b1_chooses_among_three_forms():
    forms = {"clock": {"G4": 1.56, "G16": 0.72}, "count": {"G4": 0.54, "G16": 1.84}, "flat": {"G4": 1.0, "G16": 1.0}}
    assert tally.b1(runs({4: 105, 8: 100, 16: 98}), forms)["chosen"] == "flat"
    assert tally.b1(runs({4: 55, 8: 100, 16: 190}), forms)["chosen"] == "count"
    assert tally.b1(runs({4: 150, 8: 100, 16: 70}), forms)["chosen"] == "clock"
    assert tally.b1(runs({4: 150, 8: INF, 16: 70}), forms)["chosen"] is None  # the base censored
    bound = tally.b1(runs({4: 55, 8: 100, 16: INF}), forms)  # G16 at least 4.5: the count's 1.84 is the nearest
    assert bound["observed"][1] == (4.5, True) and bound["chosen"] == "count"
    assert tally.b1(runs({4: 150, 8: 100, 16: 70}), {**forms, "count": None})["errors"]["count"] is None


def test_d3b_judges_only_when_the_predictions_are_apart():
    div = runs({1.0: 100, 4.0: 85})
    got = tally.d3b(div, 0.84, 0.25)
    assert got["judged"] and got["met"] and got["observed"] == pytest.approx(0.85)
    assert tally.d3b(runs({1.0: 100, 4.0: 30}), 0.84, 0.25)["met"] is False
    assert not tally.d3b(div, 0.84, 0.7)["judged"]  # less than 1.5 apart: a description
    assert not tally.d3b(runs({1.0: INF, 4.0: 85}), 0.84, 0.25)["judged"]


def curves(level: float, seeds=(1, 2, 3), updates=(5, 10, 15, 20, 25, 140, 145, 150)) -> dict:
    return {s: dict.fromkeys(updates, level + 0.01 * s) for s in seeds}


def test_family_d_and_o4_compare_cells_with_intervals():
    f1 = {
        "V": curves(0.3),
        "label": curves(0.5, updates=(5, 10, 15, 20, 25, 140, 145, 150, 400, 425, 450)),
        "mix": curves(0.6),
    }
    got = tally.family_d(f1, control="label", reference="V")
    assert set(got) == {"mix"}
    assert got["mix"]["early_vs_reference"]["difference"] == pytest.approx(0.3)
    lo, hi = got["mix"]["late_vs_control"]["interval"]
    assert lo <= 0.1 <= hi and got["mix"]["late_window_ends"] == 150  # the control read to the mixture's horizon
    shifted = dict(f1, label={s: {**r, 400: 9.0, 425: 9.0, 450: 9.0} for s, r in f1["label"].items()})
    assert tally.family_d(shifted, "label", "V")["mix"]["late_vs_control"]["difference"] == pytest.approx(0.1)
    o = tally.o4({"V": curves(0.3), "answer": curves(0.5), "random": curves(0.3)}, reference="V")
    assert o["answer"]["call"] == 1 and o["answer"]["reading"] and o["random"]["call"] == 0
    assert o["random"]["reading"] is None


def test_first_paid_needs_two_evaluations_in_a_row():
    paid = {0: {"a": False, "b": False, "c": True}, 10: {"a": True, "b": True}, 20: {"a": True, "b": False, "c": True}}
    got = tally.first_paid(paid)
    assert got == {"a": 10.0, "b": INF, "c": INF}


def test_a4_inputs_read_saved_replies_and_leave_out_what_v_flips(corpus, tmp_path):
    import numpy as np

    from evidence import clock, curve
    from evidence.evaluate import write_lines

    L, k = 4, 1
    rewards = curve.Rewards("codiesp", "dev")
    xs, quotes = {}, {}
    for x in curve.chosen("dev", "probe", "codiesp"):
        qs = [q for _, _, q in curve.candidates(x.note.text, L)]
        labels = rewards(x, qs)["plant"][0]
        paid = clock.paid_sets(labels, (k,))[k]
        if paid.any() and not paid.all():
            key = f"{x.note.id}\t{x.label}"
            xs[key] = x
            quotes[key] = (qs[int(np.argmax(paid))], qs[int(np.argmin(paid))])
        if len(xs) == 3:
            break
    keys = sorted(xs)

    def run(name, plan):  # plan[step][key] = paid or not
        for step, row in plan.items():
            (tmp_path / name / "evals").mkdir(parents=True, exist_ok=True)
            lines = [["started", *key.split("\t"), f' "{quotes[key][0 if p else 1]}"'] for key, p in row.items()]
            write_lines(tmp_path / name / "evals" / f"step_{step:04d}.jsonl.gz", lines)
        return tmp_path / name

    a, b = keys
    seed1 = run("s1", {0: {a: False, b: False}, 10: {a: True, b: True}, 20: {a: True, b: True}})
    seed2 = run("s2", {0: {a: False, b: False}, 10: {a: False, b: False}, 20: {a: True, b: True}})
    v = run("v", {0: {a: False, b: False}, 10: {a: False, b: True}})  # V flips b
    pred = {k: dict.fromkeys(keys, 1.0)}
    gaps = {k: dict.fromkeys(keys, 0.5)}
    got = tally.a4_inputs({k: {1: seed1, 2: seed2}}, [v], pred, gaps, xs, L)[k]
    assert got["test_items"] == [a] and got["v_flipped"] == [b]
    assert got["u"] == {1: {a: 10.0}, 2: {a: INF}}  # seed 2: paid at the last evaluation only, censored
    assert got["per_item"] == ({a: 1.0}, [{a: 10.0}, {a: INF}])


def test_ratio_intervals_cover_the_ratio_and_reach_inf_when_censored():
    t = runs({1: 275, 64: 100})
    (lo, hi), _ = tally.ratio_intervals(t, [1, 64], 64, "t", draws=2000)
    assert lo <= 2.75 <= hi and hi < 3.5
    t[1][5] = t[1][4] = t[1][3] = INF  # three of five censored: the median is censored
    (lo, hi), _ = tally.ratio_intervals(t, [1, 64], 64, "t", draws=2000)
    assert hi == INF


def test_divergence_needs_a_held_lead():
    control = {0: 0.1, 10: 0.1, 20: 0.1, 30: 0.1, 40: 0.1}
    # the lead is .05 at 10 and .2 from 20 on: held from 20, crossing .10 at 10 + (.05/.15)·10
    assert tally.divergence({0: 0.1, 10: 0.15, 20: 0.3, 30: 0.3, 40: 0.3}, control) == pytest.approx(40 / 3)
    assert tally.divergence({0: 0.1, 10: 0.3, 20: 0.1, 30: 0.3, 40: 0.3}, control) == INF  # not held
    assert tally.divergence({0: 0.1, 10: 0.1, 20: 0.1, 30: 0.25, 40: 0.3}, control) == INF  # too few evaluations left


def test_c1_pairs_each_level_with_the_control_at_its_own_w_and_holds_its_size_without_an_effect():
    import numpy as np

    down, up = ["S1", "S2"], ["R1", "R2"]
    good = {(s, lv): ((0.01, 0.02) if lv in down else (0.5, 0.3)) for s in (1, 2, 3) for lv in down + up}
    got = tally.c1(good, down, up)
    assert (
        got["count"] == 12 and got["runs"] == 12 and got["p"] == pytest.approx(0.5**12) and got["critical"] == 10
    )  # P(>= 10) = .019, P(>= 9) = .073
    rng = np.random.default_rng(0)
    rejects = 0
    for _ in range(400):  # no effect: each level's share and the control's at the same W drawn alike
        base = {"S1": 0.01, "S2": 0.005, "R1": 0.4, "R2": 0.2}
        pairs = {(s, lv): tuple(base[lv] * np.exp(rng.normal(0, 0.3, 2))) for s in (1, 2, 3) for lv in down + up}
        rejects += tally.c1(pairs, down, up)["p"] <= 0.05
    assert rejects / 400 < 0.06
