import itertools
import math

import numpy as np
import pytest
import torch

from evidence import clock, grpo


def enumerated(values: np.ndarray, pi: np.ndarray, k: int) -> np.ndarray:
    """a_k of each candidate by enumerating every group of k, with grpo's own advantages."""
    total, weight = np.zeros(len(values)), np.zeros(len(values))
    for g in itertools.product(range(len(values)), repeat=k):
        w = float(np.prod(pi[list(g)]))
        a = grpo.advantages(torch.from_numpy(values[list(g)][None, :]))[0]
        total[g[0]] += w * float(a[0])
        weight[g[0]] += w
    return total / weight


def test_the_binary_advantages_are_grpo_s_by_enumeration_and_have_mean_zero():
    for P in (0.03, 0.3, 0.8):
        on, off = clock.binary_advantages(P, 4)
        want = enumerated(np.array([1.0, 0.0]), np.array([P, 1 - P]), 4)
        assert (on, off) == pytest.approx(tuple(want), abs=1e-12)
        for k in (2, 8, 16):
            on, off = clock.binary_advantages(P, k)
            assert P * on + (1 - P) * off == pytest.approx(0, abs=1e-12)


def test_gamma_lies_within_the_theory_s_bounds_and_a_lone_success_gets_its_bound():
    for k in (2, 3, 4, 8, 16):
        lo, hi = 2 * (1 - 1 / k) ** 1.5, (k - 1) / math.sqrt(k)
        g = [clock.gamma(P, k, eps=0.0) for P in np.linspace(1e-4, 1 - 1e-4, 401)]
        assert lo - 1e-9 <= min(g) and max(g) <= hi + 1e-9
    assert clock.binary_advantages(1e-9, 8, eps=0.0)[0] == pytest.approx(7 / math.sqrt(8), rel=1e-6)


def test_the_binary_path_rises_by_gamma_and_keeps_masses_of_0_and_1():
    got = clock.binary_path(0.01, 40, dt=0.1)
    assert np.all(np.diff(got) > 0) and got[-1] < 1
    x = math.log(0.01 / 0.99) + 0.1 * clock.gamma(0.01)
    assert got[1] == pytest.approx(1 / (1 + math.exp(-x)))
    assert np.all(clock.binary_path(0.0, 5) == 0) and np.all(clock.binary_path(1.0, 5) == 1)


def test_the_monte_carlo_advantage_matches_enumeration_and_the_binary_form():
    values, pi = np.array([0.0, 0.4, 1.0, 1.0]), np.array([0.5, 0.3, 0.15, 0.05])
    got = clock.advantage(values, pi, clock.rng_of("test"), 4, draws=200_000)
    assert got == pytest.approx(enumerated(values, pi, 4), abs=0.01)
    assert got[2] == got[3]  # equal rewards, equal advantages: the tilt keeps pi_0's weights among them
    binary = clock.advantage(np.array([1.0, 0.0, 0.0]), np.array([0.1, 0.6, 0.3]), clock.rng_of("b"), draws=200_000)
    on, off = clock.binary_advantages(0.1)
    assert binary == pytest.approx([on, off, off], abs=0.02)
    assert np.all(clock.advantage(np.ones(3), np.ones(3) / 3, clock.rng_of("c")) == 0)


def test_the_general_path_follows_the_binary_one_for_a_binary_reward():
    values, pi0 = np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.02, 0.6, 0.35, 0.03])
    s = np.array([0.9, 0.1, 0.2, 0.7])
    got = clock.path(values, pi0, s, {"paid": values == 1}, 40, clock.rng_of("p"), dt=0.1, draws=20_000)
    want = clock.binary_path(0.05, 40, dt=0.1)
    assert got["paid"] == pytest.approx(want, abs=0.01)
    inside = (0.02 * 0.9 + 0.03 * 0.7) / 0.05
    outside = (0.6 * 0.1 + 0.35 * 0.2) / 0.95
    assert got["quality"] == pytest.approx(want * inside + (1 - want) * outside, abs=0.01)


def test_the_start_rate_tends_to_the_first_order_term_for_large_groups():
    values, pi0, s = np.array([0.0, 0.5, 1.0]), np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.5, 0.8])
    z = (values - pi0 @ values) / math.sqrt(pi0 @ (values - pi0 @ values) ** 2)
    first_order = float(pi0 @ (z * (s - pi0 @ s)))
    rng = clock.rng_of("s")
    big = clock.advantage(values, pi0, rng, k=256, draws=4000)
    assert float(pi0 @ (big * (s - pi0 @ s))) == pytest.approx(first_order, rel=0.02)
    assert 0 < clock.start_rate(values, pi0, s, rng, draws=20_000) < first_order


def test_take_off_and_reaches_interpolate_and_refuse_a_flat_curve():
    t = [0, 1, 2, 3]
    assert clock.take_off(t, [0.2, 0.2, 0.6, 0.6]) == pytest.approx(1.5)
    assert clock.take_off(t, [0.5, 0.4, 0.3, 0.3]) is None
    assert clock.reaches(t, [0.0, 0.1, 0.3, 0.5], 0.2) == pytest.approx(1.5)
    assert clock.reaches(t, [0.0, 0.1, 0.1, 0.1], 0.2) is None


def test_the_plain_form_is_damped_by_each_candidate_s_probability_and_slower_for_a_rare_set():
    pi0, s = np.array([0.001, 0.009, 0.99]), np.array([1.0, 0.8, 0.0])
    paid = np.array([True, True, False])
    plain = clock.plain_binary_path(pi0, paid, s, 200, dt=0.1)
    natural = clock.binary_path(0.01, 200, dt=0.1)
    assert np.all(np.diff(plain["paid"]) >= 0) and plain["paid"][-1] < natural[-1]
    pi = np.exp(np.log(pi0) + 0.1 * pi0 * np.where(paid, *clock.binary_advantages(0.01)))
    assert plain["paid"][1] == pytest.approx(pi[paid].sum() / pi.sum())
    # the likelier member of the paid set gains on the other: pi_0's weights inside the set are not kept
    assert plain["quality"][-1] / plain["paid"][-1] < (0.001 * 1.0 + 0.009 * 0.8) / 0.01


def test_class_advantages_are_grpo_s_by_enumeration_and_reduce_to_the_binary_form():
    mass, values = [0.25, 0.7, 0.05], [0.0, 1.0, 2.0]
    want = enumerated(np.array(values), np.array(mass), 4)
    assert clock.class_advantages(mass, values, 4) == pytest.approx(want, abs=1e-12)
    on, off = clock.binary_advantages(0.05)
    assert clock.class_advantages([0.95, 0.05], [0.0, 1.0]) == pytest.approx([off, on], abs=1e-12)
    assert clock.class_advantages([0.3, 0.7], [1.0, 1.0]) == pytest.approx([0, 0], abs=1e-12)


def test_the_class_path_matches_the_binary_path_and_the_gate_slows_the_paid_class():
    got = clock.class_path([0.99, 0.01], [0.0, 1.0], 30, dt=0.1)
    assert got[:, 1] == pytest.approx(clock.binary_path(0.01, 30, dt=0.1), abs=1e-12)
    gated = clock.class_path([0.25, 0.74, 0.01], [0.0, 1.0, 2.0], 30, dt=0.1)
    assert gated[1, 2] - 0.01 < got[1, 1] - 0.01  # the gate's own variance dilutes a paid reply's advantage


def test_the_gated_rate_is_gamma_ungated_and_slower_with_a_gate():
    P = 1 / (1 + np.exp(-clock.LOGITS))
    want = [clock.gamma(p) for p in P[::100]]
    assert clock.gated_rate(1.0)[::100] == pytest.approx(want, abs=1e-9)
    assert np.all(clock.gated_rate(0.75) < clock.gated_rate(1.0))


def test_log_times_close_each_item_s_gap_and_the_share_take_off_counts_items():
    gap, x0 = np.array([0.0, 2.0, 4.0, 1e6]), np.full(4, -10.0)
    t = clock.log_times(gap, x0, t_max=10)
    assert t[0] == 0 and 0 < t[1] < t[2] < 10 and np.isinf(t[3])
    g = clock.gated_rate(1.0)[np.searchsorted(clock.LOGITS, -10.0)]
    assert t[1] == pytest.approx(2.0 / g, rel=0.02)  # the rate barely changes over a gap of 2 at log-odds -10
    assert clock.log_times(gap[1:3], x0[1:3], gate=lambda t: 0.75, t_max=10)[0] > t[1]
    lin = clock.linear_times(gap[:2], x0[:2], np.ones(2), np.ones(2))
    assert np.isinf(lin[1]) or lin[1] > 100 * t[1]  # the plain clock is linear in 1/p
    times = np.array([0.0, 1.0, 2.0, 3.0, np.inf])  # 5 items with a cut, of 10 in all
    assert clock.share_take_off(times, 0.5) == 2.0  # S(0) = .1; half way to .5 is .3, the third item
    assert clock.count_take_off(np.array([0.1, 0.3]), 16, 32) == pytest.approx(10.0)


def test_raw_rewards_make_the_bonus_matter_and_standardized_ones_barely():
    pi0 = np.array([0.9, 0.09, 0.01])
    s = np.zeros(3)
    trap = np.array([False, False, True])
    times = {}
    for raw in (False, True):
        for b in (1.0, 4.0):
            values = np.array([0.0, 0.5, 0.2 + b])
            got = clock.path(values, pi0, s, {"trap": trap}, 400, clock.rng_of("r"), dt=0.05, draws=4000, raw=raw)
            times[raw, b] = clock.reaches(np.arange(401) * 0.05, got["trap"], 0.5)
    assert times[True, 4.0] < times[True, 1.0] / 2  # raw: four times the bonus, much sooner
    assert times[False, 4.0] > times[False, 1.0] / 2  # standardized: far less difference


def test_the_length_pull_and_the_threshold():
    rng = clock.rng_of("l")
    lengths = np.array([[1, 2, 30, 40]] * 3, dtype=float)
    longer = np.array([[0.0, 0.0, 1.0, 1.0]] * 3)
    assert clock.length_pull(longer, lengths, rng) > 0 and clock.length_pull(-longer, lengths, rng) < 0
    assert clock.threshold([4, 8, 16], [1.0, 0.5, -0.5], [0.4, 0.2, 0.1]) == pytest.approx(0.15)
    assert clock.threshold([4, 8, 16], [-1.0, -0.5, 0.5], [0.4, 0.2, 0.1]) is None  # rising through 0 is not m*
    assert clock.threshold([4, 8], [1.0, 2.0], [0.4, 0.2]) is None
    # the last crossing, not the first: near 0 at W = 4 (a bonus most replies earn), the crossing meant at W = 32
    ws, pulls, masses = [4, 8, 16, 32, 64], [0.02, -0.01, 0.3, -0.1, -0.2], [0.77, 0.5, 0.1, 0.004, 0.001]
    assert clock.threshold(ws, pulls, masses) == pytest.approx(0.1 + 0.3 / 0.4 * (0.004 - 0.1))


def test_the_trap_rate_is_faster_with_a_larger_bonus_raw_but_barely_standardized():
    trap = [np.array([False, False, False, True])] * 4
    passed = [np.array([True, True, False, True])] * 4
    r = {b: [np.array([1.0, 1.5, 0.0, 1.5 + b])] * 4 for b in (1.0, 4.0)}
    raw = {b: clock.trap_rate(r[b], trap, passed, "t", raw=True) for b in r}
    std = {b: clock.trap_rate(r[b], trap, passed, "t", raw=False, draws=2048) for b in r}
    assert raw[4.0] / raw[1.0] > 2.5 and 1 <= std[4.0] / std[1.0] < 1.6
    assert math.isnan(clock.trap_rate(r[1.0], [np.zeros(4, dtype=bool)] * 4, passed, "t", raw=True))


def test_chance_rates_are_low_without_the_dial_and_high_for_the_clock():
    taus = [18.63, 13.63, 9.54, 6.78]  # the development dry run's (T, round 3: .82 met, .10 censored at 13)
    forms = {
        "log": [t / taus[-1] for t in taus],
        "linear": [None] * 4,
        "count": [9.3, 5.1, 2.1, 1.0],
        "flat": [1.0] * 4,
    }
    got = clock.chance_rates(taus, forms, sims=2000, absolute=[13 * t for t in taus])
    at13, at20 = got["the_clock_at_13"], got["the_clock_at_20"]
    assert {"count_true", "flat_true"} <= set(got) and "linear_true" not in got and "log_true" not in got
    assert got["count_true"]["d2c"]["np"] > 0.8 and got["count_true"]["d2a_and_log"] < 0.05  # count and exposure: np
    assert at13["d2b"] > 0.9 and at20["d2b"] < at13["d2b"] and got["no_dependence"]["d2b"] < 0.05
    assert got["order_only"]["d2a_log_and_d2b"] <= min(got["order_only"]["d2a_and_log"], got["order_only"]["d2b"])
    calls = clock.call_chances(got, None)
    assert calls["dial"]["order_only"]["on_time"] == got["order_only"]["d2a_sublinear_and_d2b"]
    assert calls["G"] is None and calls["N"] is None
    assert all(r["d2a_and_log"] <= r["d2a_and_sublinear"] + 1e-12 for r in got.values())
    assert got["no_dependence"]["d2a"] < 0.01 and got["order_only"]["d2a"] < at13["d2a"]
    assert at13["d2a"] == pytest.approx(0.82, abs=0.04) and at13["censored"] == pytest.approx(0.10, abs=0.03)
    assert at20["d2a"] < at13["d2a"] and at20["censored"] > 0.7
    assert at13["d2c"]["log"] > 0.9 and "linear" not in at13["d2c"] and got["no_dependence"]["d2c"]["flat"] > 0.5
    assert all(r["d2a_and_log"] <= min(r["d2a"], r["d2c"]["log"]) + 1e-12 for r in got.values())
    assert at13["d2a_and_log"] > 0.7 and got["no_dependence"]["d2a_and_log"] < 0.01
    table = {"clock": {"clock": 0.9, "count": 0.0, "flat": 0.1}, "flat": {"clock": 0.05, "count": 0.0, "flat": 0.95}}
    n_table = {"flat": {"flat": 0.9, "root": 0.05, "count": 0.05}, "count": {"flat": 0.0, "root": 0.1, "count": 0.9}}
    fb = {"chances": {"table": table}, "chances_sgd": {"table": table}}
    fb |= {"n_chances": {"table": n_table}, "n_chances_sgd": {"table": n_table}}
    calls = clock.call_chances(got, fb)
    assert calls["G"]["adamw_flat_sgd_clock"] == pytest.approx(0.95 * 0.9)
    assert calls["N"]["adamw_flat_sgd_flat"] == pytest.approx(0.95 * 0.9)
    assert calls["N"]["adamw_count_sgd_count"] == pytest.approx(0.1 * 0.0)


@pytest.mark.parametrize("sampled", [False, True])
def test_family_a_reads_passes_and_predicts_every_form(corpus, tmp_path, sampled):
    import gzip
    import json

    from evidence import curve

    path = tmp_path / "pass.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for x in curve.chosen("dev", "probe", "codiesp"):
            found = curve.candidates(x.note.text, 4)
            logp = [-1.0 - 0.5 * i for i in range(len(found))]
            row = {"note": x.note.id, "label": x.label, "spans": [[a, b] for a, b, _ in found], "logp": logp}
            if sampled:  # 15 replies quoting the first 15 candidates, and one that is not verbatim
                row["samples"] = [f' "{q}"' for _, _, q in found[:15]] + [' "not in the note at all"']
            f.write(json.dumps(row) + "\n")
    got = clock.family_a("codiesp", [path], 4, out=tmp_path / "pred.json")
    assert got["items"] > 0 and len(got["levels"]) == 4 and got["gate_by_item"] == sampled
    assert got["provenance"]["files"][0]["name"] == "pass.jsonl.gz" and set(got["provenance"]["analysis"]) == set(
        clock.ANALYSIS
    )
    if sampled:
        assert 0.5 < got["g0"] < 1 and got["per_level"][got["levels"][0]]["count_updates"] > 0
        b = got["family_b"]
        assert b["G"] == [8, 2, 16] and b["flat"] == {"G2": 1.0, "G16": 1.0}
        assert got["k_match"] in got["per_level"] and set(b["matched"]) == {"exposure", "clock"}
        assert set(got["paid_share"]) == set(got["start_share"]) and got["k_match_candidates"] in got["start_share"]
        first = got["per_level"][got["levels"][0]]
        assert first["exposure"] == pytest.approx(clock.YES_GROUPS * clock.K * got["paid_share"][got["levels"][0]])
        assert first["updates_without_paid_n64"] == pytest.approx(first["updates_without_paid"] ** 0.25)
        assert b["lr_forms"]["clock"] == {"half": 2.0, "twice": 0.5}
        assert b["N"] == [256, 64, 1024] and b["n_forms"]["count"] == {"N64": 4.0, "N1024": 0.25}
        assert set(b["n_chances"]["table"]) == {"flat", "root", "count"}
        if b["count"]["G2"] is not None and b["clock"]["G2"] is not None:
            assert set(b["chances"]["table"]) == {"clock", "count", "flat"} == set(b["chances_sgd"]["table"])
    else:
        assert got["per_level"][got["levels"][0]]["count_updates"] is None and got["family_b"]["count"] is None
    assert set(got["F"]) == set(clock_grid()) and json.loads((tmp_path / "pred.json").read_text())["L"] == 4
    assert set(got["d2c_forms"]) == {"log", "linear", "count", "exposure", "root", "flat"}
    assert got["ratios_exposure"][-1] == pytest.approx(1.0) and got["ratios_exposure"][0] >= got["ratios_root"][0]
    for k in got["levels"]:
        level = got["per_level"][str(k)] if isinstance(next(iter(got["per_level"])), str) else got["per_level"][k]
        assert 0 < level["s_max"] <= 1 and level["tau_log"] >= 0
    assert got["ratios_tau_log"][-1] in (1.0, None)


def clock_grid():
    from evidence import regime

    return regime.GRID


def test_the_paid_sets_are_the_dial_s(corpus):
    from evidence import curve, dials

    rewards = curve.Rewards("codiesp", "dev")
    seen = 0
    for x in curve.chosen("dev", "probe", "codiesp"):
        quotes = [q for _, _, q in curve.candidates(x.note.text, 4)]
        labels = rewards(x, quotes)["plant"][0]
        sets = clock.paid_sets(labels, (1, 2, 8))
        for k in (1, 2, 8):
            want = dials.topk(f"{k},4")(x, quotes) >= 1 - 1e-12
            assert np.array_equal(sets[k], want), k
            seen += bool(want.any())
    assert seen


def test_family_c_reads_the_sampled_replies(corpus, tmp_path, monkeypatch):
    import gzip
    import json

    from evidence import curve

    monkeypatch.setattr(clock, "WS", (1, 2, 3, 4))
    path = tmp_path / "pass.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for x in curve.chosen("dev", "probe", "codiesp"):
            ws = x.note.text.split()
            samples = [' "' + " ".join(ws[: 1 + j % 4]) + '"' for j in range(8)]
            f.write(
                json.dumps({"note": x.note.id, "label": x.label, "spans": [], "logp": [], "samples": samples}) + "\n"
            )
    got = clock.family_c("codiesp", [path], draws=256, out=tmp_path / "c.json")
    assert got["replies"] > 0 and len(got["mass"]) == 4 and got["mass"] == sorted(got["mass"], reverse=True)
    assert set(got["pull"]) == {"label", "1", "2", "3", "4"}
    for v in got["pull"].values():
        assert v["lo"] <= v["pull"] <= v["hi"]
    assert got["levels"]["R1"] in (1, 2, 3, 4) and isinstance(got["c1_is_a_test"], bool)
    assert set(got["runs_away"]) <= {1, 2, 3, 4} and json.loads((tmp_path / "c.json").read_text())["W"] == [1, 2, 3, 4]
    if got["levels"]["R2"] is not None:
        assert set(got["trap_rates"]) == {"b1.0_grpo", "b1.0_raw", "b4.0_grpo", "b4.0_raw"}


def test_group_ratios_follow_the_lone_success_bound():
    gap, logit = np.full(20, 3.0), np.full(20, -20.0)
    got = clock.group_ratios(gap, logit, 1.0, sizes=(4, 16))
    c = {k: (k - 1) / math.sqrt(k) for k in (4, 8, 16)}
    assert got["G4"] == pytest.approx(c[8] / c[4], rel=0.03)
    assert got["G16"] == pytest.approx(c[8] / c[16], rel=0.03)
    gated = clock.group_ratios(gap, logit, 1.0, [12] * 20, 16, sizes=(4, 16))  # a gate of .75 on every item
    assert gated["G4"] < got["G4"] and gated["G16"] > got["G16"]  # the gate pulls the ratios towards 1


def test_the_win_from_samples_is_unbiased_and_the_count_s_ratios_are_on_the_other_side_of_1():
    of, q = 16, 0.07
    pmf = [math.comb(of, h) * q**h * (1 - q) ** (of - h) for h in range(of + 1)]
    for g in (4, 8, 16):
        mean = sum(p * clock.win_from_samples([h], of, g) for h, p in enumerate(pmf))
        assert mean == pytest.approx(1 - (1 - q) ** g, abs=1e-12)
    with pytest.raises(ValueError, match="groups of 8 from 4"):
        clock.win_from_samples([1], 4, 8)
    paid = [0] * 90 + [3, 5, 8, 12, 16, 2, 1, 4, 6, 10]  # paid replies concentrated on a few items
    got = clock.count_ratios(paid, of, sizes=(4, 16))
    assert got["G4"] < 1 < got["G16"]
    w = {g: clock.win_from_samples(paid, of, g) for g in (4, 8, 16)}
    assert got["G4"] == pytest.approx(4 * w[8] / (8 * w[4]))
    assert clock.count_ratios([0] * 10, of) == {"G2": None, "G16": None}


def test_b_chances_pick_each_form_when_it_is_the_truth():
    forms = {"clock": (1.56, 0.72), "count": (0.54, 1.84), "flat": (1.0, 1.0)}
    got = clock.b_chances(forms, seeds=5, sims=20000)
    for n in forms:
        assert got[n][n] > 0.9 and sum(got[n].values()) == pytest.approx(1.0)
    assert clock.b_chances({"clock": (1.5, math.inf), "flat": (1.0, 1.0)}) is None
    two = clock.b_chances({"rho_G": [0.84], "rho_R": [0.25]}, seeds=3, sims=20000)  # D3-b's, on development
    assert two["rho_G"]["rho_G"] > 0.95 and two["rho_R"]["rho_R"] > 0.95


def test_the_cut_is_training_s(corpus):
    from evidence import curve, dials, train

    rewards = curve.Rewards("codiesp", "dev")
    for x in list(curve.chosen("dev", "probe", "codiesp"))[:6]:
        quotes = [q for _, _, q in curve.candidates(x.note.text, 4)]
        labels = rewards(x, quotes)["plant"][0]
        for k in (1, 3, 8):
            want = train.top_cut(x, dials.weights(x), k, 4)
            got = clock.cut_of(labels, k)
            assert (got is None) == (want is None) and (got is None or got == pytest.approx(want, abs=1e-12))


def test_item_inputs_in_log_space_where_the_unpaid_mass_is_below_float_precision():
    lp = np.array([-0.1, -45.0, -50.0])
    got = clock.item_inputs(lp, np.array([True, False, False]))
    assert math.isfinite(got["logit"]) and got["logit"] > 40 and got["gap"] == pytest.approx(-44.9)
    ordinary = clock.item_inputs(np.log(np.array([0.5, 0.3, 0.2])), np.array([False, True, True]))
    assert ordinary["logit"] == pytest.approx(math.log(0.5 / 0.5)) and ordinary["collisions"] == pytest.approx(
        (0.6**2 + 0.4**2) + 1.0
    )


def test_the_gate_by_item_is_gamma_when_every_reply_passes_and_a_mean_otherwise():
    assert clock.item_gate_rate([16, 16], 16) == pytest.approx(clock.gated_rate(1.0))
    mixed = clock.item_gate_rate([16, 8, 0], 16)
    assert mixed == pytest.approx((clock.gated_rate(1.0) + clock.gated_rate(0.5)) / 3)
    gap, x0 = np.array([2.0]), np.array([-10.0])
    assert clock.log_times(gap, x0, table=mixed, t_max=20)[0] > clock.log_times(gap, x0, t_max=20)[0]


def test_the_linear_clock_s_quadrature_matches_small_time_steps():
    gap, x0 = np.array([0.0, 0.5, 1.5]), np.array([-2.0, -1.0, 0.5])
    coll, tops = np.array([1.0, 0.6, 0.3]), np.array([1.0, 0.9, 0.5])
    got = clock.linear_times(gap, x0, coll, tops)
    table = clock.gated_rate(1.0)
    x, risen, t, want = x0.copy(), np.zeros(3), 0.0, np.where(gap <= 0, 0.0, np.inf)
    while np.isinf(want).any():
        P = 1 / (1 + np.exp(-x))
        speed = np.interp(x, clock.LOGITS, table) * P * (1 - P)
        x, risen, t = x + 1e-4 * speed * coll, risen + 1e-4 * speed * tops, t + 1e-4
        want[np.isinf(want) & (risen >= gap)] = t
    assert got == pytest.approx(want, rel=1e-3, abs=1e-3)
    assert got[0] == 0
    assert clock.linear_times(np.array([30.0]), np.array([-5.0]), np.ones(1), np.ones(1))[0] > 1e6  # no horizon
    assert np.isinf(clock.linear_times(np.array([30.0]), np.array([-5.0]), np.ones(1), np.ones(1), horizon=1e4)[0])
    assert np.isinf(clock.linear_times(gap[1:], x0[1:], coll[1:], tops[1:], table=np.zeros(len(clock.LOGITS)))).all()


def test_family_a_refuses_passes_that_are_not_the_training_s_candidates(corpus, tmp_path):
    import gzip
    import json

    from evidence import curve

    items = list(curve.chosen("dev", "probe", "codiesp"))

    def write(rows, name):
        path = tmp_path / name
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return path

    def row(x, L):
        found = curve.candidates(x.note.text, L)
        spans = [[a, b] for a, b, _ in found]
        return {"note": x.note.id, "label": x.label, "spans": spans, "logp": [-1.0] * len(found)}

    with pytest.raises(ValueError, match="distinct quotes"):
        clock.family_a("codiesp", [write([row(x, 3) for x in items], "short.gz")], 4)
    with pytest.raises(ValueError, match="read twice"):
        clock.family_a("codiesp", [write([row(x, 4) for x in items] + [row(items[0], 4)], "twice.gz")], 4)
    with pytest.raises(ValueError, match="miss 1 of"):
        clock.family_a("codiesp", [write([row(x, 4) for x in items[1:]], "miss.gz")], 4)


def test_the_mixture_is_the_dial_s_and_family_d_chooses_a_weight(corpus, tmp_path):
    import gzip
    import json

    from evidence import curve, dials

    rewards = curve.Rewards("codiesp", "dev")
    for x in list(curve.chosen("dev", "probe", "codiesp"))[:5]:
        quotes = [q for _, _, q in curve.candidates(x.note.text, 4)]
        got = rewards(x, quotes)
        for w in (0.25, 0.6):
            want = dials.mixw(str(w))(x, quotes)
            assert clock.mixture(got["plant"][0], got["brevity"][0], w) == pytest.approx(want, abs=1e-12)
    assert clock.preferred(np.array([0.2, 0.5, 0.5, 0.1])) == frozenset({1, 2})
    path = tmp_path / "pass.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for x in curve.chosen("dev", "probe", "codiesp"):
            found = curve.candidates(x.note.text, 4)
            row = {"note": x.note.id, "label": x.label, "spans": [[a, b] for a, b, _ in found]}
            f.write(json.dumps(row | {"logp": [-1.0 - 0.5 * i for i in range(len(found))]}) + "\n")
    got = clock.family_d("codiesp", [path], 4)
    assert set(got["F"]) == set(clock.MIX_SHARES) and got["F_codes"] == pytest.approx(0.0, abs=1e-12)
    assert got["share"] is None or (got["F"][got["share"]] < got["F_codes"] and got["match"][got["share"]] >= 0.9)


def test_sgd_rate_is_the_geometric_mean_of_the_measuring_run_s_rates(tmp_path):
    import json

    from evidence import code_id

    fa = {"L": 24, "family_b": {"level": 16}}
    config = {"arm": "topk", "top_k": 16, "top_words": 24, "k": 8, "prompts": 32, "optimizer": "sgd", "lr": 0.0}
    config |= {"steps": clock.SGD_BATCHES, "code": code_id(), "clip": 0.0}
    (tmp_path / "config.json").write_text(json.dumps(config))
    rates = [0.5, 2.0] * (clock.SGD_BATCHES // 2)
    (tmp_path / "steps.jsonl").write_text(
        "".join(
            json.dumps({"step": i, "matched_rate": r, "grad_norm": 2.0 + i % 2}) + "\n" for i, r in enumerate(rates)
        )
    )
    got = clock.sgd_rate(tmp_path, fa)
    assert got["rate"] == pytest.approx(1.0) and got["rates"] == rates
    assert got["clip"] == pytest.approx(1.25) and got["clip_rate"] == pytest.approx(2.0)  # half the median norm
    two = [(2.0, "pilot: no take-off by 120", "2026-12-20"), (0.5, "R0: L - D_64 not above 0", "2026-12-22")]
    got = clock.sgd_rate(tmp_path, fa, factors=two)
    assert got["rate"] == pytest.approx(1.0) and got["matched"] == pytest.approx(1.0) and len(got["factors"]) == 2
    assert clock.sgd_rate(tmp_path, fa, factors=two[1:])["rate"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="reason"):
        clock.sgd_rate(tmp_path, fa, factors=[(2.0, "", "2026-12-20")])
    with pytest.raises(ValueError, match=r"isoformat|Invalid"):
        clock.sgd_rate(tmp_path, fa, factors=[(2.0, "pilot", "Dec 20")])
    r0 = [(0.5, "R0: L - D_64 not above 0", f"2026-12-2{i}") for i in range(3)]
    assert clock.halvings(clock.sgd_rate(tmp_path, fa, factors=r0[:2])) == 2
    with pytest.raises(ValueError, match="at most 2 times"):  # then the cells run at a quarter
        clock.sgd_rate(tmp_path, fa, factors=r0)
    (tmp_path / "config.json").write_text(json.dumps(config | {"dither": 0.75}))
    with pytest.raises(ValueError, match="dithered"):  # the dither test's measuring run is not the rate's
        clock.sgd_rate(tmp_path, fa)
    (tmp_path / "config.json").write_text(json.dumps(config | {"lr": 5e-5}))
    with pytest.raises(ValueError, match="not the measuring run"):
        clock.sgd_rate(tmp_path, fa)


def test_the_count_s_credited_exposure_lies_between_1_and_the_reply_level_forecast():
    reply = 1 / (1 - 0.75)
    hard = clock.credited_count([1] * 20, 64, 0.75)  # one paid sample of 64: a winning group holds one paid reply
    assert hard == pytest.approx(reply)
    easy = clock.credited_count([48] * 20, 64, 0.75)  # most samples paid: a winning group holds many
    assert 1 < easy < 1.3 and clock.credited_count([0] * 5, 64, 0.75) is None  # about 6 paid of 8: 1/(1 - .75^6)


def test_reward_noise_credits_all_paid_groups_and_the_skip_rule_counts_the_gate():
    assert clock.noise_credited([1] * 20, 64) == {"credited_reply": 1.0, "credited_count": 1.0}  # none all paid
    fast = clock.noise_credited([60] * 5, 64)  # most groups all paid: the noise credits them, a speed-up
    assert fast["credited_reply"] < fast["credited_count"] < 0.5
    assert clock.noise_credited([0] * 5, 64)["credited_reply"] is None
    assert clock.equal_groups([64] * 5, [0] * 5, 64)["skip"] is None  # every reply passes unpaid: every group equal
    mixed = clock.equal_groups([32] * 5, [0] * 5, 64)  # half pass the gate: a group is rarely equal
    want = 2 * math.comb(32, 8) / math.comb(64, 8)
    assert mixed["equal_group"] == pytest.approx(want) and mixed["q0_N256"] == pytest.approx(want**16)
    gated = clock.equal_groups([56] * 5, [0] * 5, 64)  # the gate mostly passed, nothing paid: skips at N = 64
    assert gated["q0_N64"] > gated["q0_N256"] and gated["skip"] > 1


def test_root_and_log_and_count_and_exposure_as_classes():
    taus = [18.63, 13.63, 9.54, 6.78]
    forms = {
        "log": [t / taus[-1] for t in taus],
        "root": [3.68, 2.44, 1.52, 1.0],
        "count": [15.0, 6.7, 2.3, 1.0],
        "exposure": [14.7, 6.3, 2.4, 1.0],
        "flat": [1.0] * 4,
    }
    got = clock.chance_rates(taus, forms, sims=2000)
    assert set(got["the_clock_at_13"]["d2c"]) == {"log", "root", "np", "flat"}
    assert got["count_true"]["d2c"]["np"] > 0.9 and got["exposure_true"]["d2c"]["np"] > 0.9
    at13 = got["the_clock_at_13"]
    assert at13["d2a_and_sublinear"] >= at13["d2a_and_log"] and at13["d2a_and_sublinear"] > 0.75


def test_share_onset_is_set_by_the_smallest_gaps():
    times = np.array([0.0] * 10 + [1.0] * 10 + list(range(2, 82)))  # 100 items with a cut, s_max .5: 200 in all
    assert clock.share_onset(times, 0.5) == pytest.approx(1.0)  # 10 of 200 more paid: S up .05
    assert clock.share_take_off(times, 0.5) > clock.share_onset(times, 0.5)
    assert clock.share_onset(np.array([0.0] * 5 + [math.inf] * 5), 1.0, rise=0.6) == math.inf


def test_noise_curve_runs_from_flat_to_root():
    assert clock.noise_curve(0.0) == {"N64": 1.0, "N1024": 1.0}
    assert clock.noise_curve(math.inf) == pytest.approx({"N64": 2.0, "N1024": 0.5})
    big = clock.noise_curve(1e9)
    assert big["N64"] == pytest.approx(2.0, rel=1e-3) and big["N1024"] == pytest.approx(0.5, rel=1e-3)
    mid = clock.noise_curve(256.0)
    assert 1 < mid["N64"] < 2 and 0.5 < mid["N1024"] < 1
    ch = clock.curve_chances(clock.noise_curve(1e9), sims=4000)
    assert ch["root"] > 0.6 and ch["count"] < 0.05 and ch["curve"] == pytest.approx(ch["root"], abs=0.03)


def exact_summary(signal: float, noise: float, n: int, updates: int = clock.SGD_BATCHES) -> dict:
    """A GradSums summary whose estimates are exactly |s|^2 = signal and c = noise at n replies per update: every
    update's |g|^2 the expected one, and the blocks' Gram matrix that of independent draws."""
    per, blocks = updates // clock.NOISE_BLOCKS, clock.NOISE_BLOCKS
    m = signal + noise / n
    gram = [
        [per * per * signal + (per * (m - signal) if i == j else 0.0) for j in range(blocks)] for i in range(blocks)
    ]
    return {"updates": updates, "per_block": per, "sq_norms": [m] * updates, "gram": gram}


def test_block_estimates_recover_signal_and_noise_from_gradsums():
    import torch

    from evidence import grpo

    torch.manual_seed(0)
    d, n, signal, noise = 40000, 64, 4.0, 2048.0  # b = 512; per update E|g|^2 = 4 + 32
    s = torch.randn(d)
    s *= math.sqrt(signal) / s.norm()
    p = torch.nn.Parameter(torch.zeros(d))
    sums = grpo.GradSums([p], clock.SGD_BATCHES, clock.NOISE_BLOCKS)
    for t in range(clock.SGD_BATCHES):
        if t == 5:
            assert sums.add([p], present=False) == 0.0  # no mixed group: a zero gradient
            continue
        p.grad = s + torch.randn(d) * math.sqrt(noise / n / d)
        sums.add([p])
    summary = sums.summary()
    assert summary["updates"] == clock.SGD_BATCHES and len(summary["gram"]) == clock.NOISE_BLOCKS
    got = clock.pooled_noise([(summary, n)])
    # the zero update lowers the mean signal by 1/64 and adds its square to the noise: a small, known bias
    assert got["signal_sq"] == pytest.approx(signal, rel=0.1) and got["b"] == pytest.approx(512.0, rel=0.25)
    assert got["interval"][0] < got["b"] < got["interval"][1] < math.inf
    assert len(sums.tensors()["sum"]) == 1


def test_noise_scale_reads_every_measuring_cell(tmp_path):
    import json

    from evidence import code_id

    fa = {"L": 24, "levels": [1, 4, 16, 64], "k_match": 2}
    fa["family_b"] = {"level": 16, "matched": {"clock": 1.4, "exposure": 0.83}}
    fa["family_b"] |= {"clock": {"G2": 3.2, "G16": 0.72}, "count": {"G2": 0.3, "G16": 1.84}}
    fa["family_b"] |= {"flat": {"G2": 1.0, "G16": 1.0}}
    fa["per_level"] = {str(k): {"tau_log": 40.0 / k**0.3, "tau_log_no_gate": 40.0 / k**0.3} for k in (1, 2, 4, 16, 64)}
    fa["d2c_forms"] = {"log": [3.0, 2.0, 1.4, 1.0], "flat": [1.0] * 4}
    noise_g = {2: 1024.0, 8: 2048.0, 16: 4096.0}  # per reply, at signal 4: b 256, 512, 1024
    folders = []
    for k, g, items in clock.noise_cells(fa):
        f = tmp_path / f"m{k}_{g}_{items}"
        f.mkdir()
        config = {"arm": "topk", "top_k": k, "top_words": 24, "k": g, "prompts": items, "optimizer": "sgd"}
        config |= {"lr": 0.0, "steps": clock.measure_steps(items), "code": code_id(), "clip": 0.0}
        (f / "config.json").write_text(json.dumps(config))
        (f / "noise.json").write_text(json.dumps(exact_summary(4.0, noise_g[g], g * items, clock.measure_steps(items))))
        folders.append(f)
    got = clock.noise_scale(folders, fa)
    assert got["b"] == pytest.approx(512.0) and got["curve"] == pytest.approx(clock.noise_curve(512.0))
    assert got["levels"]["16"]["cells"] == pytest.approx([512.0] * 3)  # each N's own b: the 1/N law holds
    assert got["levels"]["16"]["interval"] == pytest.approx([512.0, 512.0])
    assert got["levels"]["1"]["b"] == pytest.approx(512.0) and got["fallback"] is None
    assert got["groups"]["G2"]["b"] == pytest.approx(256.0) and got["groups"]["G16"]["b"] == pytest.approx(1024.0)
    assert got["g_noise"]["G2"] == pytest.approx(math.sqrt(2 / 3)) and got["g_noise"]["G16"] == pytest.approx(
        math.sqrt(5 / 3)
    )
    assert "noise" in got["b1_chances"]["table"] and got["calls"]["G"] is None  # no SGD table in this fa
    assert got["dial_clock"][-1] == 1.0 and got["dial_chance_rates"] is not None and got["dial_near_np"] is False
    assert got["matched_adamw"] == pytest.approx(1.4 * math.sqrt(1 + 512 / 256) / math.sqrt(1 + 512 / 64))
    assert got["bm"]["forms"]["clock"] == got["matched_adamw"] and got["bm"]["table"] is not None
    assert set(got["curve_chances"]) == {"flat", "root", "count", "curve"}
    assert got["g_cancels"] is False and got["g_fallback"] is None  # G16's ratio 1.29: beyond 1.25, not "cancels"
    assert got["d2b_factors"] == pytest.approx([math.sqrt(3)] * 4) and got["d2b_description"] is False
    assert "log_true" in got["dial_chance_rates"] and "clock_true" not in got["dial_chance_rates"]  # plain log a truth
    with pytest.raises(ValueError, match="missing"):
        clock.noise_scale(folders[:-1], fa)
    dithered = tmp_path / "dithered"
    dithered.mkdir()
    k3_256 = next(f for f in folders if f.name == "m16_8_32")
    (dithered / "config.json").write_text(
        json.dumps(json.loads((k3_256 / "config.json").read_text()) | {"dither": 0.75})
    )
    with pytest.raises(ValueError, match="dithered"):  # it would stand in for k_3's N = 256 cell
        clock.noise_scale([f for f in folders if f != k3_256] + [dithered], fa)
    (folders[0] / "noise.json").write_text(json.dumps(exact_summary(-1.0, 2048.0, 64, clock.MEASURE_N64)))  # no signal
    (folders[1] / "noise.json").write_text(json.dumps(exact_summary(-1.0, 2048.0, 256)))
    worse = clock.noise_scale(folders, fa)
    assert worse["levels"]["1"]["b"] == math.inf and worse["dial_clock"] is None and "[1]" in worse["fallback"]


def test_the_published_rarity_forecasts():
    rare = [clock.group_weight(p) for p in (1e-6, 1e-4)]
    assert rare == pytest.approx([math.sqrt(7)] * 2, rel=1e-3)  # a finite group: a constant log-odds rate while rare
    assert clock.group_weight(1e-4, None) == pytest.approx(100, rel=1e-3)  # the limit of many replies: it grows
    assert clock.group_weight(0.3, 400) == pytest.approx(clock.group_weight(0.3, None), rel=0.01)
    got = clock.published_rarity([[-1.0, 25.0, 30.0], [5.0, 6.0, 7.0]], [0.01, 0.1])
    assert got["log_odds_pooled"] == pytest.approx([math.log(99) / math.log(9), 1.0])
    assert got["heckel_grpo_per_prompt"][0] < 1.15  # run per prompt, a rare start costs almost nothing
    assert 1 < got["heckel_grpo_pooled"][0] < got["finite_group_pooled"][0]
    assert got["razin_bound_exponent"][0] == pytest.approx((0.0099 / 0.09) ** (-1 / 3))
    assert clock.published_rarity([[], [1.0]], [0.0, 0.1]) == dict.fromkeys(got)  # nothing to time: no forecast
