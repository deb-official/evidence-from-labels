import math

import numpy as np
import pytest

from evidence import tally, velocity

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
    assert got["chosen"] == "np" and got["form"] == "count" and got["errors"]["linear"] is None
    # a censored sparse level is a lower bound (450/100): it counts against log (2.75 < 4.5), not against count
    late = tally.d2c(runs({1: INF, 4: 480, 16: 200, 64: 100}), forms)
    assert late["observed"][0] == (4.5, True) and late["errors"]["count"] < late["errors"]["log"]
    assert tally.d2c(runs({1: 900, 4: 500, 16: 210, 64: INF}), forms)["chosen"] is None  # the base censored


def test_c_dial_is_the_geometric_mean_of_updates_per_unit():
    got = tally.c_dial(runs({1: 260, 64: 90}), {1: 20.0, 64: 10.0})
    assert got == pytest.approx(math.sqrt(13 * 9))
    assert tally.c_dial(runs({1: INF, 64: 90}), {1: 20.0, 64: 10.0}) is None


def test_d2b_is_thirteen_tau_beside_the_median_and_met_within_a_factor_of_two():
    got = tally.d2b(runs({1: 260, 64: 90}), {1: 20.0, 64: 7.0})
    assert got["levels"][1] == {"predicted": 260.0, "observed": pytest.approx(260)}
    assert got["levels"][64]["predicted"] == 91.0 and got["met"]
    assert not tally.d2b(runs({1: 600, 64: 90}), {1: 20.0, 64: 7.0})["met"]  # 600 is more than twice 260
    assert not tally.d2b(runs({1: INF, 64: 90}), {1: 20.0, 64: 7.0})["met"]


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


def test_v3_reads_finished_runs_into_every_family(corpus, tmp_path, monkeypatch):
    import gzip
    import json

    import numpy as np

    from evidence import clock, curve, predict, regime

    monkeypatch.setattr(regime, "ITEM_DRAWS", 200)
    monkeypatch.setattr(tally, "O4_AT", 40)
    L, levels, grid = 4, [1, 2, 3, 4], [0, 10, 20, 30, 40]
    rewards = curve.Rewards("codiesp", "dev")
    best, worst = {}, {}
    for x in curve.chosen("dev", "probe", "codiesp"):
        qs = [q for _, _, q in curve.candidates(x.note.text, L)]
        labels = rewards(x, qs)["plant"][0]
        key = f"{x.note.id}\t{x.label}"
        best[key], worst[key] = qs[int(np.argmax(labels))], qs[int(np.argmin(labels))]
    keys = sorted(best)
    common = f"--model Qwen3-4B --task codiesp --steps 40 --eval-at {','.join(map(str, grid))} --eval-begun"
    lines = [f"v3_v_s{s}\ttrain {common} --arm codes --seed {s}" for s in (1, 2)]
    lines += [
        f"v3_a_k{j}_s{s}\ttrain {common} --arm topk --top-k {k} --top-words {L} --seed {s}"
        for j, k in enumerate(levels, 1)
        for s in (1, 2)
    ]
    sgd = f"--arm topk --top-k 3 --top-words {L} --optimizer sgd --clip 0 --seed 1"
    lines += [f"v3_b_sgd_g{g}_s1\ttrain {common} {sgd} --k {g} --prompts {32 * 8 // g}" for g in (2, 8, 16)]
    lines += [f"v3_b_sgd_n64_s1\ttrain {common} {sgd} --k 8 --prompts 8"]
    lines += [f"v3_b_sgd_n64_quarter_s1\ttrain {common} {sgd} --k 8 --prompts 8 --lr 1.25e-5"]
    lines += [f"v3_b_sgd_m_s1\ttrain {common} {sgd.replace('--top-k 3', '--top-k 2')} --k 8 --prompts 32"]
    lines += [f"v3_b_n64_s1\ttrain {common} --arm topk --top-k 3 --top-words {L} --k 8 --prompts 8 --seed 1"]
    lines += [f"v3_b_m_s1\ttrain {common} --arm topk --top-k 2 --top-words {L} --k 8 --prompts 32 --seed 1"]
    lr_half = f"--arm topk --top-k 3 --top-words {L} --k 8 --prompts 32 --lr 2.5e-5 --seed 1"
    lines += [f"v3_b_lr_half_s1\ttrain {common} {lr_half}"]
    redit = f"--arm topk --top-k 3 --top-words {L} --k 8 --prompts 32 --reward-noise 0.05"
    lines += [f"v3_b_redit_s{s}\ttrain {common} {redit} --seed {s}" for s in (1, 2)]  # round 9: the ReDit contrast
    lines += [f"v3_c_control_s1\ttrain {common} --arm plant --seed 1"]
    lines += [f"v3_c_r2_s1\ttrain {common} --arm trap --trap-words 2 --trap-bonus 1 --seed 1"]
    lines += [f"v3_o4_answer_s{s}\ttrain {common} --arm answer --seed {s}" for s in (1, 2)]
    lines += [f"v3_o4_gate_s1\ttrain {common} --arm gate --seed 1"]
    planned = tmp_path / "runs.tsv"
    planned.write_text("\n".join(lines) + "\n")
    runs = tmp_path / "runs"

    def made(name, a, switch):  # replies: the worst candidate before `switch` updates, the best from then on
        folder = runs / name
        (folder / "evals").mkdir(parents=True)
        config = {k: predict.as_config(v) for k, v in vars(a).items() if k != "out"} | {"code": "c1"}
        (folder / "config.json").write_text(json.dumps(config))
        evals = []
        for step in grid:
            pick = best if step >= switch else worst
            with gzip.open(folder / "evals" / f"step_{step:04d}.jsonl.gz", "wt", encoding="utf-8") as f:
                for key in keys:
                    f.write(json.dumps(["started", *key.split("\t"), f' "{pick[key]}"']) + "\n")
            evals.append({"step": step, "split": "dev", "quote_f1": 0.3 + 0.001 * step * (switch < 99)})
        (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
        rows = [{"step": t, "grad_norm": 0.1, "mixed_groups": 0.5, "paid_replies": 2} for t in range(40)]
        (folder / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "done").write_text("")

    switch = {"v": 99, "c_control": 99, "c_r2": 10, "o4_answer": 0, "o4_gate": 99}
    switch |= {f"a_k{j}": 50 - 10 * j for j in levels} | {"b_sgd_g2": 30, "b_sgd_g8": 20, "b_sgd_g16": 10, "b_n64": 30}
    switch |= {"b_sgd_n64": 20, "b_sgd_m": 30, "b_lr_half": 40, "b_m": 25, "b_sgd_n64_quarter": 30, "b_redit": 40}
    for name, a in predict.listed_runs(planned):
        made(name, a, switch[tally.NAME.fullmatch(name)["cell"]])
    (runs / "v3_o4_gate_s1" / "done").unlink()  # not finished
    item_times = {key: float(i + 1) for i, key in enumerate(keys)}
    fa = {
        "task": "codiesp",
        "L": L,
        "levels": levels,
        "check": True,
        "per_level": {
            str(k): {
                "s_max": float(
                    np.mean(
                        [
                            clock.paid_sets(rewards(x, [best[f"{x.note.id}\t{x.label}"]])["plant"][0], (k,))[k].any()
                            for x in curve.chosen("dev", "probe", "codiesp")
                        ]
                    )
                ),
                "item_times_log": item_times,
                "item_times_linear": item_times,
                "item_gaps": dict.fromkeys(keys, 0.5),
                "tau_log": 1.0 / k,
                "tau_log_no_gate": 1.0 / k,
            }
            for k in levels
        },
        "ratios_tau_log": [4.0, 3.0, 2.0, 1.0],
        "k_match": 2,
        "d2c_forms": {"log": [4.0, 3.0, 2.0, 1.0], "flat": [1.0, 1.0, 1.0, 1.0]},
        "d2c_onset_forms": {"log": [5.0, 3.5, 2.0, 1.0], "flat": [1.0, 1.0, 1.0, 1.0]},
        "family_b": {
            "level": 3,
            "clock": {"G2": 1.5, "G16": 0.7},
            "count": {"G2": 0.5, "G16": 1.8},
            "flat": {"G2": 1, "G16": 1},
            "n_forms": {"flat": {"N64": 1.0}, "root": {"N64": 2.0}, "count": {"N64": 4.0}},
            "matched": {"exposure": 0.83, "clock": 1.5},
            "lr_forms": {"clock": {"half": 2.0, "twice": 0.5}, "flat": {"half": 1.0, "twice": 1.0}},
        },
    }
    fc = {"levels": {"R1": None, "R2": 2}, "b4_level": "R2", "c1_is_a_test": False, "rho_G": 0.8, "rho_R": 0.25}
    got = tally.v3(planned, runs, ["c1"], fa, fc, {"share": None})
    assert got["not_finished"] == ["v3_o4_gate_s1"] and got["failed"] == []
    a = got["family_a"]
    assert [t["test"][:2] for t in a["tests"]] == ["A1", "A2", "A3", "A4"]
    assert all(40 - 10 * j < a["take_off"][k][s] <= 50 - 10 * j for j, k in enumerate(levels, 1) for s in (1, 2))
    assert all(r is not None and r > 1 for r in a["D2a"]["ratios"][:-1])
    assert {"D2a", "D2b", "c_dial", "D2c", "A4b", "A4c", "D2d", "onset", "D2c_onset", "exposure_absolute"} <= set(a)
    assert "B1" not in got["family_b"]  # no AdamW G = 2 or 16 runs
    assert got["family_b"]["B1_sgd"]["observed"][0][0] > 1 > got["family_b"]["B1_sgd"]["observed"][1][0]
    assert got["family_b"]["mu"]["b_g8"] == 0.5
    assert got["family_b"]["flat_correction"] == {2: None, 16: None}
    fb = got["family_b"]
    assert fb["BM_sgd"]["chosen"] == "clock" and fb["BM_sgd"]["observed"][0][0] == pytest.approx(25 / 15)
    assert fb["B_lr"]["chosen"] == "clock" and fb["B_lr"]["lr"] == [0]
    assert fb["K"]["b_sgd_g8"][1] == 2 * 15 and fb["K"]["b_sgd_m"][1] == 2 * 25  # paid replies before take-off
    ratio_sgd = fb["K"]["b_sgd_n64"][1] / fb["K"]["b_sgd_g8"][1]
    assert fb["K_ratios"]["observed_sgd"] == {"b_sgd_n64": pytest.approx(ratio_sgd)}
    assert fb["K_onset"]["b_sgd_g8"][1] == 2 * 20  # to the onset, the first evaluation at the switch
    assert set(fb["slopes"]["sgd"]) == {"b_sgd_n64", "b_sgd_n1024"} and "b_sgd_g8" in fb["slopes"]["observed"]
    assert fb["onset"]["b_sgd_g8"][1] == 20 and fb["K_onset_ratios"]["observed_sgd"]["b_sgd_n64"] == 1.0
    assert fb["K_censored"]["b_sgd_g8"] == {1: False} and fb["K_ratios"]["censored"]["b_sgd_g8"] is False
    assert fb["paid_early"]["b_sgd_m"] == {1: 2.0} and fb["no_mixed_share"]["b_n64"] == {1: 0.0}
    assert fb["sgd_dial_ratio"]["observed"][0] == pytest.approx(25 / 15) and fb["sgd_dial_ratio"]["predicted"] == 1.5
    assert fb["linear_rule_sgd"]["observed"][0] == pytest.approx(25 / 15)
    assert fb["linear_rule_sgd"]["predicted"] == {"clock": 4.0, "exposure": 4.0, "exposure_rate": 16.0}
    assert fb["BM_sgd_onset"]["chosen"] == "clock" and "BM" not in fb  # BM: no AdamW form without the noise file
    noise = {"bm": {"description": True}, "matched_adamw": 1.2, "curve": {"N64": 1.5}, "b": 300.0}
    noise |= {"dial_clock": [4.0, 3.0, 2.0, 1.0]}
    fb_n = tally.v3(planned, runs, ["c1"], fa, fc, None, noise)["family_b"]
    assert fb_n["BM"]["chosen"] is None and fb_n["BM"]["description"] is True  # forms within 1.5: no choice
    assert fb_n["BN_curve"]["target"] == "b_curve" and fb_n["BN_curve"]["predicted"] == [1.5]
    rows = {"N64": {"ratio": 1.9, "v_ratio": 2.6}, "N1024": {"ratio": 0.9, "v_ratio": 0.6}}
    scope = {"replay_forms": ["sgd"], "sgd": {"ratios": rows, "outcome": "failed"}, "adamw": {"ratios": rows}}
    scope["adamw"]["n_forecast"] = {"N64": 1.8, "N1024": 0.7}
    scope["adamw"]["n_forecast_tight"] = True
    fb_s = tally.v3(planned, runs, ["c1"], fa, fc, None, noise, scope)["family_b"]
    assert fb_s["BN_curve"]["target"] == "replay" and fb_s["BN_curve"]["predicted"] == [1.8]
    assert fb_s["BN_curve"]["met"] is None and tally.curve_met([True]) is None  # N = 1024 not run: no verdict
    assert tally.curve_met([True, True]) is True and tally.curve_met([True, False]) is False
    assert fb_s["BN_curve"]["b_curve"] == [1.5] and set(fb_s["BN_curve"]["chances"]) >= {"flat", "root", "curve"}
    assert "replay" not in fb_s["BN_sgd"]["errors"]  # no choices in the scope (development): the first-order forms
    assert "BM_sgd_onset" in fb_s and not fb_s["BM_sgd"].get("description")
    scope["adamw"]["n_forecast_tight"] = False
    assert tally.v3(planned, runs, ["c1"], fa, fc, None, noise, scope)["family_b"]["BN_curve"]["target"] == "b_curve"
    from evidence import velocity

    def row(x):
        return {"ratio": x, "interval": None, "why": None, "label": "x"}

    scope["forecasts"] = {  # round 8: the replay's forecasts, always a form unless they confirm a first-order one
        "sgd": {
            "n": {"N64": row(3.0), "N1024": row(1.0)},
            "g": {"G2": row(3.0), "G16": row(0.7)},
            "dither": {"M1": row(1.1)},
            "absolute_feedback": {"N64": {"updates": 20.0}, "N256": {"updates": "no take-off"}},
        },
        "adamw": {
            "n": {"N64": row(1.05), "N1024": row(1.0)},
            "g": {"G2": row(1.0), "G16": row(1.0)},
            "dither": {"M1": row(1.6)},
            "redit": {"M1": row(1.0)},
            "absolute_margin": {"N64": {"updates": 30.0}},
        },
    }
    scope["choices"] = velocity.final_choices(scope, fa["family_b"], noise)  # as velocity scope writes them
    fb_f = tally.v3(planned, runs, ["c1"], fa, fc, None, noise, scope)["family_b"]
    assert "replay" in fb_f["BN_sgd"]["errors"] and fb_f["replay_confirms"]["BN_sgd"] == "R0's replay form"
    assert fb_f["replay_confirms"]["BN"] == "confirms flat" and "curve" in fb_f["BN"]["errors"]
    assert fb_f["BN_sgd"]["chances"] == scope["choices"]["BN_sgd"]["chances"]  # the table covers the forms chosen among
    assert fb_f["BM_sgd"]["chosen"] is None and fb_f["BM_sgd"]["description"]  # R0's drag a BN-SGD form: one decision
    assert "within_1.5" in fb_f["absolute"]["sgd_N64"] and fb_f["absolute"]["adamw_N64"]["forecast"] == 30.0
    assert fb_f["absolute_sgd"]["met"] is None and set(fb_f["absolute_sgd"]["baselines"]) == {"naive"}  # no N = 1024
    assert fb_f["BR"]["description"] and fb_f["BR"]["direction"] == "slower"  # ReDit's lever, slower here (40 vs 20)
    assert fb_f["absolute"]["sgd_N256"]["forecast"] == "no take-off" and "censored" in fb_f["absolute"]["sgd_N256"]
    assert fb_f["absolute"]["sgd_N256"]["as_forecast"] == fb_f["absolute"]["sgd_N256"]["censored"]
    stuck = json.loads(json.dumps(scope))  # a forecast stall is as forecast if the runs stall, missed if they do not
    stuck["choices"]["absolute_sgd"]["cells"] = [64, 256]
    absolute = stuck["forecasts"]["sgd"]["absolute_feedback"]
    by_cell = fb_f["absolute"]
    seen = {n: by_cell[f"sgd_N{n}"]["observed"] for n in (64, 256)}
    assert all(math.isfinite(v) for v in seen.values())

    def when(at_64, at_256):
        absolute.update({"N64": {"updates": at_64}, "N256": {"updates": at_256}})
        return tally.v3(planned, runs, ["c1"], fa, fc, None, noise, stuck)["family_b"]["absolute_sgd"]["met"]

    assert when(seen[64], seen[256]) is True and when(seen[64], 2 * seen[256]) is False
    assert when(seen[64], "no take-off") is None  # one time only: no call
    stuck["choices"]["absolute_sgd"]["forecast"] = "absolute_item"  # the call follows the predictions' choice
    stuck["forecasts"]["sgd"]["absolute_item"] = {f"N{n}": {"updates": seen[n]} for n in (64, 256)}
    assert when(3 * seen[64], 3 * seen[256]) is True
    c = got["family_c"]
    assert c["divergence"]["r2"][1] <= 10 or c["divergence"]["r2"][1] == INF
    assert "C1" not in c and c["C1_description"]["runs"] == 1 and "family_d" not in got
    assert all(got["calls"][c]["row"] in tally.CALLS[c] for c in ("N", "G", "dial"))
    assert got["family_b"]["clipped"]["b_sgd_g8"] == {1: 0.0}
    assert got["family_b"]["BN"]["N"] == [64] and got["family_b"]["BN"]["chosen"] in ("flat", "root", "count", None)
    assert set(got["family_b"]["dissociation"]) == {"adamw_G", "adamw_N", "sgd_G", "sgd_N"}
    gone = runs.parent / "gone"
    (runs / "v3_v_s1").rename(gone)
    (runs / "v3_v_s2" / "done").unlink()
    no_v = tally.v3(planned, runs, ["c1"], fa, fc, None)["family_a"]  # V missing: all but A4 and A4b
    assert {"D2a", "D2c", "c_dial"} <= set(no_v) and "A4b" not in no_v and no_v["tests"][-1]["p"] is None
    gone.rename(runs / "v3_v_s1")
    (runs / "v3_v_s2" / "done").write_text("")
    step = runs / "v3_a_k2_s2" / "evals" / "step_0020.jsonl.gz"
    with gzip.open(step, "rt") as f:
        rows = f.read().splitlines()
    with gzip.open(step, "wt") as f:
        f.write("\n".join(rows[1:]) + "\n")
    with pytest.raises(ValueError, match="no reply begun as yes"):
        tally.v3(planned, runs, ["c1"], fa, fc, None)
    step.unlink()
    with pytest.raises(ValueError, match="not at its --eval-at"):
        tally.v3(planned, runs, ["c1"], fa, fc, None)
    with gzip.open(step, "wt") as f:
        f.write("\n".join(rows) + "\n")
    assert got["O4"]["answer"]["difference"] > 0
    cfg = json.loads((runs / "v3_b_redit_s1" / "config.json").read_text())
    (runs / "v3_b_redit_s1" / "config.json").write_text(json.dumps({**cfg, "reward_noise": 0.1}))
    with pytest.raises(ValueError, match=r"reward.noise"):  # the ReDit arm at another a than its list's
        tally.v3(planned, runs, ["c1"], fa, fc, None)
    (runs / "v3_b_redit_s1" / "config.json").write_text(json.dumps(cfg))
    cfg = json.loads((runs / "v3_a_k1_s1" / "config.json").read_text())
    (runs / "v3_a_k1_s1" / "config.json").write_text(json.dumps({**cfg, "top_k": 7}))
    with pytest.raises(ValueError, match="top_k"):
        tally.v3(planned, runs, ["c1"], fa, fc, None)


def test_the_three_calls_follow_section_1():
    c = tally.calls
    got = c(True, "log", True, "flat", "clock", "root", "flat")
    assert (got["N"]["row"], got["G"]["row"], got["dial"]["row"]) == ("supported", "optimizer_cancels", "clock")
    assert got["dial"]["pace"] is True and got["dial"]["form"] == "log"
    assert c(True, "clock", None, "flat", "flat", "flat", "flat")["G"]["row"] == "g_does_not_matter"
    assert c(True, "log", None, "flat", None, "count", "flat")["N"]["row"] == "adamw_exposure"
    assert c(True, "log", None, "flat", None, "flat", "count")["N"]["row"] == "sgd_exposure"
    assert c(True, "log", None, "flat", None, "flat", None)["N"]["row"] == "adamw_only"
    assert c(True, "log", None, "flat", None, "curve", "replay")["N"]["row"] == "supported_reworded"  # R0's wording
    assert c(True, "log", None, "flat", None, "count", "replay")["N"]["row"] == "adamw_exposure_reworded"
    assert c(True, "log", None, "flat", None, "curve", "flat")["N"]["row"] == "supported"  # AdamW as its replay says
    steep = c(True, "log", None, "flat", None, "replay", "flat", bn_steep=True)["N"]["row"]
    assert steep == "adamw_steep"  # a form as steep as the count at N = 64 is not "less steeply than N·p"
    assert c(True, "log", None, "flat", None, "curve", "replay", bn_steep=True)["N"]["row"] == "adamw_steep_reworded"
    assert c(True, "log", None, "flat", None, "curve", None, bn_steep=True)["N"]["row"] == "adamw_steep_only"
    with pytest.raises(ValueError, match="R0 passed"):  # the pooled ρ merges into flat when R0 passes
        c(True, "log", None, "flat", None, "flat", "replay", r0_sgd="passed")
    assert c(True, "log", None, "clock", None, None, None)["G"]["row"] == "adamw_scales"
    assert c(True, "np", None, "count", None, None, None)["dial"]["row"] == "steep"  # not an N·p law: N is not read
    assert c(False, "root", None, None, None, None, None)["dial"]["row"] == "ratios_off"
    assert c(None, None, None, None, None, None, None)["N"]["row"] == "no_call"
    assert c(True, "log", None, "flat", None, "count", None)["N"]["row"] == "adamw_exposure_only"  # SGD made no call
    assert c(True, "log", None, "noise", "clock", None, None, g_cancels=False)["G"]["row"] == "noise_optimizer"
    assert c(True, "log", None, "noise", "clock", None, None, g_cancels=True)["G"]["row"] == "optimizer_cancels"
    assert c(True, "log", None, "noise", None, None, None, g_cancels=False)["G"]["row"] == "noise_sgd_uninformative"
    assert c(True, "log", True, None, None, None, None, dial_near_np=True)["dial"]["row"] == "description"
    late = c(True, "log", True, None, None, None, None, d2b_description=True)["dial"]
    assert late["row"] == "clock" and late["pace"] is None  # D2b's target lacks the noise factor


def test_round_11_s_calls_the_split_the_coincidence_and_when():
    c = tally.calls
    base = (True, "log", None, "flat", None)
    assert c(*base, "curve", "flat", adamw_flat=True)["N"]["row"] == "supported_no_split"
    assert c(*base, "count", "flat", adamw_flat=True)["N"]["row"] == "adamw_exposure"  # only where it was supported
    for form in ("count", "replay"):  # one N cell cut and the two forms alike: neither is called over the other
        assert c(*base, "curve", form, sgd_coincides=True)["N"]["row"] == "sgd_coincident"
    assert c(*base, "curve", "flat", sgd_coincides=True)["N"]["row"] == "supported"
    rows = [c(*base, None, None, when_met=m)["when"]["row"] for m in (True, False, None)]
    assert rows == ["on_time", "missed", "no_call"]
    assert tally.alike({"N64": 4.0}, {"N64": 3.5}, ["N64"]) and not tally.alike({"N64": 4.0}, {"N64": 3.0}, ["N64"])
    both = ["N64", "N1024"]
    assert not tally.alike({"N64": 4.0, "N1024": 0.25}, {"N64": 3.9, "N1024": 0.85}, both)  # N = 1024 parts them
    assert not tally.alike({"N64": 4.0}, None, ["N64"]) and not tally.alike({}, {}, [])


def test_sgd_s_absolute_times_against_what_a_run_would_say():
    inf = math.inf
    drag = {64: 200.0, 256: 110.0, 1024: 100.0}  # the replay forecasts a drag at N = 64, and the runs follow it
    got = tally.baselines(drag, {64: 190.0, 256: 100.0, 1024: 95.0})
    assert set(got) == {"fit"} and got["fit"]["times"] == {64: 110.0, 1024: 110.0} and got["fit"]["replay_better"]
    flat = tally.baselines({64: 100.0, 256: 100.0, 1024: 100.0}, {64: 70.0, 256: 70.0, 1024: 70.0})
    assert not flat["fit"]["replay_better"]  # an early forecast loses to one pilot run where the batch does nothing
    moved = tally.baselines(drag, drag, 10.0, 0.2, {"updates_per_unit": 5.0, "rate": 0.4})
    assert moved["carried"]["times"] == {64: 50.0, 256: 50.0, 1024: 50.0} and moved["carried"]["replay_better"]
    assert moved["carried_rate"]["times"][256] == 100.0  # half the rate, twice the updates
    late = tally.baselines({64: inf, 256: 100.0}, {64: 120.0, 256: 100.0})
    assert late["fit"]["loss"] == inf and not late["fit"]["replay_better"]  # censored: no one is nearer
    more = tally.baselines(drag, drag, horizons={64: 450, 256: 450, 1024: 250}, first_order=drag, early=100.0)
    assert more["naive"]["times"] == {64: 225.0, 256: 225.0, 1024: 125.0} and more["naive"]["replay_better"]
    assert more["first_order"]["loss"] == 0 and not more["first_order"]["replay_better"]
    assert more["early_slope"]["times"][64] == 100.0 and not more["early_slope"]["observed_not_forecast"]
    assert tally.baselines(drag, drag, early=40.0)["early_slope"]["observed_not_forecast"]
    assert tally.baselines(drag, drag, early="no take-off")["early_slope"]["replay_better"]
    assert "fit" not in tally.baselines({64: 90.0, 256: inf}, drag) and tally.baselines({}, {}) == {}


def test_the_clipped_share_reads_the_run_s_own_clip(tmp_path):
    import json

    rows = "".join(json.dumps({"step": i, "grad_norm": 0.3}) + "\n" for i in range(10))
    (tmp_path / "steps.jsonl").write_text(rows)
    assert tally.clipped_share(tmp_path, 100, 0.15) == 1.0  # the binding clip, half the median norm: every update
    assert tally.clipped_share(tmp_path, 100) == 0.0 and tally.clipped_share(tmp_path, 100, math.inf) == 0.0


def test_a_stall_the_replay_forecast_is_a_description():
    inf = float("inf")
    row = {"why": "velocity not positive"}
    assert tally.replay_stall(row, {0: {1: 10.0, 2: 12.0}, 1: {1: inf, 2: inf, 3: 30.0}})
    assert not tally.replay_stall(row, {0: {1: 10.0}, 1: {1: inf, 2: 30.0, 3: 31.0}})  # censored in a minority
    assert not tally.replay_stall({"why": "none confirmed"}, {1: {1: inf}})


def test_a_choice_needs_two_forms_scored():
    assert tally.nearest([2.0], {"log": [None], "count": [1.0]})["chosen"] is None
    assert tally.nearest([2.0], {"log": [2.1], "count": [1.0]})["chosen"] == "log"


def test_a4c_reads_the_shape_of_u_over_the_gap():
    keys = [f"i{n:02d}" for n in range(40)]
    gaps = {k: 0.1 * (n + 1) for n, k in enumerate(keys)}
    times = {"log": {k: 10 * g for k, g in gaps.items()}, "linear": {k: 10 * math.exp(2 * g) for k, g in gaps.items()}}
    seeds = (1, 2, 3)
    linear_in_gap = {s: {k: 13 * 10 * g * (1 + 0.01 * s) for k, g in gaps.items()} for s in seeds}
    got = tally.a4c({1: linear_in_gap}, {1: gaps}, {1: times})[1]
    assert got["chosen"] == "log" and len(got["observed"]) == tally.BINS - 1
    assert set(got["chances"]) == {"log", "linear", "count"}
    together = {s: dict.fromkeys(keys, 50.0) for s in seeds}
    assert tally.a4c({1: together}, {1: gaps}, {1: times})[1]["chosen"] == "count"
    late = {s: {k: (13 * 10 * g if n < 8 else INF) for n, (k, g) in enumerate(gaps.items())} for s in seeds}
    got = tally.a4c({1: late}, {1: gaps}, {1: times})[1]
    assert got["observed"][1] == (tally.HORIZON / got["bins"][0], True)  # censored bins are bounds


def test_onset_is_a_rise_of_05_held_at_two_evaluations():
    assert tally.onset({0: 0.10, 5: 0.16, 10: 0.12, 15: 0.16, 20: 0.17}) == 15.0  # 5 is not held
    assert tally.onset({0: 0.10, 5: 0.12, 10: 0.149}) == INF


def test_d2d_reads_the_per_item_slope_through_bin_medians():
    keys = [f"i{n:02d}" for n in range(40)]
    gaps = {k: 1.0 + n for n, k in enumerate(keys)}
    times = {k: 0.5 * g for k, g in gaps.items()}  # the clock: 0.5 units per nat
    c = 13.0
    seeds = (1, 2, 3)
    clock_u = {s: {k: c * t * (1 + 0.02 * s) for k, t in times.items()} for s in seeds}
    got = tally.d2d({1: clock_u}, {1: gaps}, {1: times}, c)
    lv = got["levels"][1]
    assert got["met"] is True and lv["predicted"] == pytest.approx(6.5, rel=0.05)
    assert got["chances"]["clock"] > got["chances"]["together"]
    together = {s: dict.fromkeys(keys, 150.0) for s in seeds}
    assert tally.d2d({1: together}, {1: gaps}, {1: times}, c)["met"] is False
    late = {s: {k: (v if n < 30 else INF) for n, (k, v) in enumerate(clock_u[s].items())} for s in seeds}
    assert tally.d2d({1: late}, {1: gaps}, {1: times}, c)["levels"][1]["within"] is True  # censored tail: no bias
    assert tally.d2d({1: clock_u}, {1: gaps}, {1: times}, None)["met"] is None


def test_a_censored_n1024_median_is_bounded_at_its_own_horizon():
    t = {256: {1: 100.0, 2: 100.0, 3: 100.0}, 1024: {1: INF, 2: INF, 3: INF}}
    assert tally.bounded(t, [1024], 256, {1024: 250})[0] == (2.5, True)
    forms = {"flat": {"N1024": 1.0}, "root": {"N1024": 0.5}, "count": {"N1024": 0.25}}
    assert tally.b1(t, forms, base=256, key="N", horizon={1024: 250})["observed"][0] == (2.5, True)


def test_count_and_exposure_are_one_choice():
    forms = {"log": [2.0], "count": [4.0], "exposure": [4.1]}
    got = tally.nearest([4.05], forms, {"count": "np", "exposure": "np"})
    assert got["chosen"] == "np"
    assert tally.nearest([4.05], forms)["chosen"] in ("count", "exposure")


def test_prompt_times_score_the_forecast_prompt_by_prompt_against_the_gap_alone():
    rng = np.random.default_rng(0)
    keys = [f"p{i}" for i in range(80)]
    gap = dict(zip(keys, rng.uniform(2, 20, 80), strict=True))
    v = dict(zip(keys, np.exp(rng.normal(math.log(0.1), 0.8, 80)), strict=True))
    v["p0"] = -0.1  # never crosses
    cell = {"v_items": v, "start_items": {k: -gap[k] for k in keys}}
    forecast = velocity.item_take_off(gap, cell)
    assert forecast["items"]["p0"] is None and forecast["items"]["p1"] == pytest.approx(gap["p1"] / v["p1"])
    true = {k: math.inf if t is None or t > 450 else t for k, t in forecast["items"].items()}
    seeds = [{k: t * math.exp(rng.normal(0, 0.2)) for k, t in true.items()} for _ in range(5)]
    stepped = [{k: float(math.ceil(t)) if math.isfinite(t) else t for k, t in u.items()} for u in seeds]
    timed = tally.prompt_times(forecast, stepped, 450, evals=range(2000))
    assert timed["clock"]["factor"] == pytest.approx(1, abs=0.1)
    got = tally.prompt_times(forecast, seeds, 450)
    assert got["clock"] is None and got["prompts"] == 80 and got["rho"]["forecast"] > 0.95 and got["met"]
    assert got["rho"]["gap"] == pytest.approx(got["rho"]["start"]) and got["over_gap"]["interval"][0] > 0
    assert 1 <= got["median_factor"] < 1.2 and got["within_1.5"] > 0.95 and got["agree"] > 0.95
    by_gap = [{k: 10 * g * math.exp(rng.normal(0, 0.05)) for k, g in gap.items()} for _ in range(5)]
    assert tally.prompt_times(forecast, by_gap, 450)["met"] is False  # times that follow the gap alone
    started = [{**u, "p1": 0.0} for u in seeds]
    assert tally.prompt_times(forecast, started, 450)["prompts"] == 79
    assert tally.prompt_times({"items": {"a": 1.0}, "gaps": {"a": 1.0}}, [{"a": 1.0}], 450) is None


def test_the_calibration_passes_a_right_forecast_and_fails_the_rivals():
    cells = [f"c{i}" for i in range(12)]
    wait = np.array([1, 1, 1, 2.6, 0.7, 2, 0.7, 0.85, 4, 1.3, 1, 1.2])
    right = dict(zip(cells, 25 * wait, strict=True))
    seeds, far = dict.fromkeys(cells, 3), dict.fromkeys(cells, 1e4)
    assert tally.calibration_chance(right, right, seeds, far, sims=400) > 0.85
    assert tally.calibration_chance(dict.fromkeys(cells, 25.0), right, seeds, far, sims=400) < 0.02
    assert tally.calibration_chance({c: 3 * t for c, t in right.items()}, right, seeds, far, sims=400) < 0.02
    assert tally.calibration_chance(right, {c: t**2 / 25 for c, t in right.items()}, seeds, far, sims=400) < 0.05
    assert tally.calibration_met(1.0, np.array([0.1, 0.1, 0.1, 0.9]), 0)  # one cell may be far off
    assert not tally.calibration_met(1.0, np.array([0.1, 0.1, 0.1, 0.9]), 1)  # not two
    assert not tally.calibration_met(0.5, np.zeros(5), 0)


def test_when_reads_the_calibration_where_the_cells_spread_and_the_n_cells_elsewhere():
    cal = {"feedback": {"met": False}, "feedback_shared": {"met": True}}
    both = {"calibration": cal, "absolute_sgd": {"met": False}}
    assert tally.when_call(both, "absolute_feedback_shared") is True
    assert tally.when_call(both, "absolute_feedback") is False
    assert tally.when_call({"calibration": {"feedback": {"met": None}}, "absolute_sgd": {"met": True}}, None) is True
    assert tally.when_call({}, None) is None


def test_the_stall_test_knows_a_forecast_from_a_guess():
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, 60, 60) for _ in range(400)]
    seen = np.r_[np.full(20, INF), np.linspace(10, 440, 40)]
    want = np.r_[np.full(18, INF), [100.0, 200.0], np.linspace(12, 400, 38), [INF, 900.0]]
    got = tally.stall_test(want, np.arange(60.0), seen, 450, draws)
    assert (got["forecast"], got["observed"], got["both"]) == (20, 20, 18) and got["met"]
    assert got["precision"] == got["recall"] == 0.9 and got["youden"] == pytest.approx(0.9 - 2 / 40)
    assert got["auc"]["forecast"] > 0.9 and got["auc"]["gap"] == 0  # a gap that runs the wrong way
    guess = tally.stall_test(rng.permutation(want), np.arange(60.0), seen, 450, draws)
    assert not guess["met"] and guess["interval"][0] < 0 < guess["interval"][1]
    never = tally.stall_test(np.full(60, 5.0), np.arange(60.0), seen, 450, draws)
    assert never["precision"] is None and never["youden"] == 0 and not never["met"]
    assert tally.stall_test(want, want, np.full(60, 5.0), 450, draws) is None  # every prompt flipped


def test_the_clock_factor_pairs_each_prompt_with_its_own_forecast():
    evals = [0, *range(1, 401)]
    want = np.r_[np.linspace(5, 90, 40), 2.0, 300.0, INF]  # the last three are outside the window
    on_time = np.ceil(np.r_[want[:40], 9, 9, 9])
    got = tally.clock_factor(want, np.tile(on_time, (3, 1)), evals)
    assert got["prompts"] == 40 and got["factor"] == pytest.approx(1, abs=0.03)
    late = tally.clock_factor(want, np.ceil(2 * np.tile(on_time, (3, 1))), evals)
    assert late["factor"] == pytest.approx(2, abs=0.06)
    assert tally.clock_met([got, got])["met"] and not tally.clock_met([late, late])["met"]
    assert tally.clock_met([got, late])["factor"] == pytest.approx(math.sqrt(2), rel=0.03)
    stuck = np.tile(on_time, (3, 1))
    stuck[:, :25] = INF  # most of the window's prompts never flip: late without bound, not left out
    assert tally.clock_factor(want, stuck, evals)["factor"] == INF
    assert not tally.clock_met([tally.clock_factor(want, stuck, evals)])["met"]
    assert tally.clock_factor(want[:5], on_time[None, :5], evals) is None and tally.clock_met([None, got]) is None


def test_the_paid_curve_is_compared_at_its_quartiles_and_by_its_largest_distance():
    want = np.array([10.0, 20.0, 30.0, math.inf])
    same = tally.paid_curve(want, np.array([[10.0, 20.0, 30.0, math.inf]] * 2), 100)
    assert (
        same["met"]
        and same["distance"] == 0
        and same["quartiles"] == {"0.25": [10, 10], "0.5": [20, 20], "0.75": [30, 30]}
    )
    late = tally.paid_curve(want, np.array([[20.0, 40.0, 60.0, 120.0]]), 100)  # 120 is past the horizon
    assert not late["met"] and late["quartiles"]["0.5"] == [20, 40] and late["distance"] == 0.25 and late["at"] == 20
    none = tally.paid_curve(want, np.full((1, 4), math.inf), 100)
    assert none["quartiles"]["0.25"] == [10, None] and none["distance"] == 0.75 and none["at"] == 100


def test_calibration_reads_slope_one_and_factor_one_when_the_forecast_is_right():
    right = {"a": 30.0, "b": 60.0, "c": 120.0, "d": 240.0, "e": "no take-off", "f": 50.0, "g": None}
    seen = runs({c: t for c, t in right.items() if isinstance(t, float)}) | {"e": {1: INF, 2: INF, 3: 400.0}}
    seen["f"] = {1: INF, 2: INF, 3: 60.0}
    got = tally.calibration(right, seen)
    assert got["slope"] == pytest.approx(1) and got["factor"] == pytest.approx(1) and got["within_1.5"] == 1.0
    assert got["slope_interval"][0] < 1 < got["slope_interval"][1] and got["spread"] == pytest.approx(8)
    assert got["stalls"] == ["e"] and got["missed"] == ["f"] and set(got["cells"]) == {"a", "b", "c", "d"}
    late = tally.calibration({c: 2 * t if isinstance(t, float) else t for c, t in right.items()}, seen)
    assert late["slope"] == pytest.approx(1) and late["factor"] == pytest.approx(0.5) and late["within_1.5"] == 0.0
    flat = tally.calibration({"a": 80.0, "b": 80.0, "c": 80.0, "d": 80.0}, seen)
    assert flat["slope"] is None and flat["median_factor"] > 1.5  # one constant has no slope to read
    assert tally.calibration({"a": 30.0, "b": 60.0}, seen) is None


def test_rarity_under_sgd_picks_the_nearest_law_and_reads_a_censored_level_as_a_bound():
    forms = {"log": [2.7, 2.0, 1.4, 1.0], "root": [4.3, 2.9, 1.6, 1.0], "count": [15.0, 6.7, 2.3, 1.0]}
    forms |= {"exposure": [19.8, 8.9, 2.7, 1.0], "linear": [7e8, 1e5, 98.0, 1.0], "flat": [1.0] * 4}
    horizon = {"b_sgd_k1": 900, "b_sgd_g8": 450, "b_sgd_k4": 450}
    cells = {c: {"feedback": t} for c, t in (("b_sgd_k1", 130.0), ("b_sgd_g8", 70.0), ("b_sgd_k4", 50.0))}

    def read(k1, k3, k4):
        took = runs({"b_sgd_k1": k1, "b_sgd_g8": k3, "b_sgd_k4": k4})
        return tally.rarity_sgd(took, forms, horizon, cells)

    got = read(135.0, 70.0, 50.0)
    assert got["chosen"] == "log" and got["forecast"] == pytest.approx([2.6, 1.4]) and got["laws"]["log"] == [2.7, 1.4]
    assert read(215.0, 80.0, 50.0)["chosen"] == "root" and read(800.0, 120.0, 50.0)["chosen"] == "np"
    late = read(INF, 120.0, 50.0)  # at least 900/50 = 18 times
    assert late["observed"][0] == (18.0, True) and late["chosen"] == "np"
    assert read(135.0, 70.0, INF)["chosen"] is None
    assert (
        tally.rarity_sgd(runs({"b_sgd_k1": 1.0, "b_sgd_g8": 1.0, "b_sgd_k4": 1.0}), forms, horizon, {})["forecast"]
        is None
    )


def test_direction_tells_who_flips_from_who_does_not():
    speeds = {"a": 0.5, "b": 0.2, "c": -0.1, "d": -0.4, "paid": 1.0}
    gaps = {"a": 4.0, "b": 9.0, "c": 1.0, "d": 5.0, "paid": 0.5}
    seeds = [{"a": 8, "b": 60, "paid": 0}, {"a": 4, "b": 90, "c": 30, "paid": 0}, {"a": 8, "b": math.inf, "paid": 0}]
    r = tally.direction(speeds, gaps, seeds, 250)  # medians: a 8, b 90, c and d never; "paid" is left out
    assert r["prompts"] == 4 and r["rising"] == 1 and r["backwards"] == 0 and r["auc"] == 1 and r["met"]
    assert r["auc_gap"] == 0.25  # of a-c, a-d, b-c, b-d only a's gap is below d's
    assert not tally.direction({k: -v for k, v in speeds.items()}, gaps, seeds, 250)["met"]
    assert tally.direction(speeds, gaps, seeds, 2) is None


def test_who_flips_sets_the_forecast_against_its_rivals():
    rng = np.random.default_rng(0)
    keys = [f"p{i}" for i in range(60)]
    time = dict(zip(keys, np.where(rng.random(60) < 0.4, math.inf, rng.uniform(5, 200, 60)), strict=True))
    seeds = [{k: t * f for k, t in time.items()} for f in (1.0, 1.2, 0.9)]
    good = {k: 0.0 if math.isinf(t) else 1 / t for k, t in time.items()}
    noise = dict(zip(keys, rng.normal(size=60), strict=True))
    r = tally.who_flips({"forecast": good, "gap": noise}, seeds, 250)
    assert r["auc"]["forecast"] == 1 and r["ceiling"] == 1 and 0.2 < r["auc"]["gap"] < 0.8
    assert r["over"]["gap"]["interval"][0] > 0 and r["prompts"] == 60
    assert tally.who_flips({"forecast": good}, seeds, 1) is None


def test_curves_met_allows_one_bad_cell_and_no_typical_miss():
    good, far, late = {"distance": 0.1, "log": 0.2}, {"distance": 0.4, "log": 0.2}, {"distance": 0.1, "log": None}
    assert tally.curves_met({"a": good, "b": good, "c": good, "d": far})["met"]
    assert not tally.curves_met({"a": good, "b": good, "c": far, "d": far})["met"]
    assert not tally.curves_met({"a": good, "b": good, "c": good, "d": far, "e": late, "f": late})["met"]
    typical = {k: {"distance": 0.1, "log": s * 0.5} for k, s in zip("abcd", (1, -1, 1, -1), strict=True)}
    assert not tally.curves_met(typical)["met"]  # each within a factor of 2, the typical one not within 1.5
    assert (
        tally.curves_met({"a": good, "b": good}) is None and tally.curves_met({"a": good, "b": good, "c": None}) is None
    )
