import gzip
import json
import math
import random
import shutil

import numpy as np
import pytest

from evidence import code_id, curve, measures, predict, score
from evidence.evaluate import write_lines
from evidence.prompt import STARTED, parse


def noisy(mean: float, n: int, rng: random.Random, sd: float = 0.1) -> list[float]:
    return [mean + rng.gauss(0, sd) for _ in range(n)]


def seeds(values) -> dict[int, float]:
    return dict(enumerate(values, start=1))


def test_calls_order_tie_and_no_call():
    rng = random.Random(0)
    idx = predict.draws(200, "test")
    high, low = noisy(0.6, 200, rng), noisy(0.3, 200, rng)
    same = [v + rng.gauss(0, 0.001) for v in high]
    assert predict.call(high, low, idx)["call"] == 1
    assert predict.call(low, high, idx)["call"] == -1
    got = predict.call(high, same, idx)
    assert got["call"] == 0 and got["interval"][0] <= 0 <= got["interval"][1]  # a predicted tie
    sparse = [v if i < 20 else None for i, v in enumerate(high)]  # values on 20 items only
    assert predict.call(sparse, low, idx) == {"call": None, "difference": None, "interval": None}
    assert predict.number(sparse) == pytest.approx(np.mean(high[:20]))
    assert predict.number([None, None]) is None
    pairs = {"a|b": {"call": 1}}
    assert predict.pair_call(pairs, "a", "b") == 1 and predict.pair_call(pairs, "b", "a") == -1
    assert predict.pair_call(pairs, "a", "c") is None  # a pair the method does not have: no call


def test_the_difference_reads_only_items_with_both_values():
    a = [1.0] * 40 + [None] * 10
    b = [0.5] * 30 + [9.0] * 20  # its last 10 values meet no value of a
    assert predict.difference(a, b) == pytest.approx((30 * 0.5 + 10 * -8.0) / 40)


def summary(reward, rows, **over):
    return {
        "reward": reward,
        "weights": "uniform",
        "split": "dev",
        "L": 24,
        **over,
        "per_item": [
            {"note": n, "label": "x", "end": e, "pearson": p, "best": bst, "candidates": 10} for n, e, p, bst in rows
        ],
    }


def test_predictions_from_the_curve_summaries(tmp_path):
    rng = random.Random(1)
    notes = [f"n{i}" for i in range(60)]
    (tmp_path / "plant_L24.json").write_text(
        json.dumps(summary("plant", [(n, 0.6 + rng.gauss(0, 0.05), 0.5, 1) for n in notes]))
    )
    (tmp_path / "codes_L24.json").write_text(
        json.dumps(summary("codes", [(n, 0.2 + rng.gauss(0, 0.05), 0.0, 10) for n in notes[:-1]]))  # one item fewer
    )
    items, methods, digests = predict.from_summaries(tmp_path, 24, ["plant", "codes"])
    assert items == [[n, "x"] for n in notes[:-1]]  # the items that both have
    assert methods["correlation"]["codes"] == [None] * 59  # it never varies: no correlation
    assert methods["correlation"]["plant"] == [0.5] * 59
    assert set(digests) == {"plant_L24.json", "codes_L24.json"}
    p = predict.predictions("codiesp-Qwen3-4B", "codiesp", items, methods, digests, 24)
    assert p["task"] == "codiesp" and p["L"] == 24 and p["provenance"]["code"] == code_id()
    assert p["methods"]["score"]["pairs"]["plant|codes"]["call"] == 1
    assert p["methods"]["correlation"]["pairs"]["plant|codes"]["call"] is None
    out = tmp_path / "pred.json"
    args = ["--setting", "codiesp-Qwen3-4B", "--task", "codiesp", "--summaries", str(tmp_path), "--L", "24"]
    predict.main(["calls", *args, "--rewards", "plant,codes", "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(json.dumps(p))
    with pytest.raises(ValueError, match="not named codiesp-MODEL"):
        predict.main(["calls", *args[2:], "--setting", "toy", "--rewards", "plant,codes", "--out", str(out)])
    frozen = summary(
        "frozen", [(n, 0.4, 0.1, 1) for n in notes], extra=["frozen=evidence.predict:frozen_copy:Qwen3-4B"]
    )
    (tmp_path / "frozen_L24.json").write_text(json.dumps(frozen))
    assert predict.from_summaries(tmp_path, 24, ["plant", "frozen"], "Qwen3-4B")[0] == [[n, "x"] for n in notes]
    with pytest.raises(ValueError, match="frozen was scored with Qwen3-4B, not the setting's model Llama"):
        predict.from_summaries(tmp_path, 24, ["plant", "frozen"], "Llama-3.1-8B-Instruct")
    for bad, match in ((summary("plant", [], weights="pi0"), "uniform"), (summary("plant", [], L=32), "L")):
        (tmp_path / "plant_L24.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):  # weighed by a model, or at another cap: refused
            predict.from_summaries(tmp_path, 24, ["plant", "codes"])


def test_adding_a_method_needs_the_same_items():
    items = [[f"n{i}", "x"] for i in range(40)]
    p = predict.predictions("toy", "toy", items, {"score": {"a": [0.5] * 40, "b": [0.4] * 40}})
    got = predict.add(p, "agreement", items, {"a": [0.1] * 40, "b": [0.3] * 40})
    assert got["methods"]["agreement"]["pairs"]["a|b"]["call"] == -1 and "agreement" not in p["methods"]
    with pytest.raises(ValueError, match="items"):
        predict.add(p, "agreement", items[:-1], {"a": [0.1] * 39, "b": [0.3] * 39})


def test_adding_one_reward_changes_no_other_call(tmp_path):
    rng = random.Random(5)
    items = [[f"n{i}", "x"] for i in range(60)]
    p = predict.predictions(
        "toy-Qwen3-4B", "toy", items, {"score": {"a": noisy(0.5, 60, rng), "b": noisy(0.45, 60, rng)}}, {}, 24
    )
    got = predict.add_reward(p, "score", "c", [*items[:50], ["elsewhere", "x"]], noisy(0.9, 51, rng))
    assert got["methods"]["score"]["pairs"]["a|b"] == p["methods"]["score"]["pairs"]["a|b"]
    assert got["methods"]["score"]["values"]["c"][50:] == [None] * 10  # none on the items it lacks
    assert got["methods"]["score"]["pairs"]["a|c"]["call"] == -1
    with pytest.raises(ValueError, match="no value"):
        predict.add_reward(p, "score", "d", [["elsewhere", "x"]], [0.1])
    path = tmp_path / "frozen_L24.json"
    path.write_text(json.dumps(summary("frozen", [(f"n{i}", 0.3, 0.2, 1) for i in range(50)])))
    both = predict.add_summary(p, path)  # the frozen copy's summary on 50 items, into both model-free methods
    assert both["methods"]["score"]["values"]["frozen"] == [0.3] * 50 + [None] * 10
    assert both["methods"]["correlation"]["values"]["frozen"] == [0.2] * 50 + [None] * 10
    assert both["methods"]["score"]["pairs"]["a|b"] == p["methods"]["score"]["pairs"]["a|b"]
    assert "frozen_L24.json" in both["provenance"]["summaries"] and "scored_by" not in both["provenance"]
    rows = [(f"n{i}", 0.3, 0.2, 1) for i in range(50)]
    for model in ("Qwen3-4B", "Llama-3.1-8B-Instruct"):  # the frozen copy, scored with a model named on its line
        path.write_text(json.dumps(summary("frozen", rows, extra=[f"frozen=evidence.predict:frozen_copy:{model}"])))
        if model == "Qwen3-4B":
            assert predict.add_summary(p, path)["provenance"]["scored_by"] == {"frozen": "Qwen3-4B"}
        else:
            with pytest.raises(
                ValueError, match=r"scored with Llama-3\.1-8B-Instruct, not the setting's model Qwen3-4B"
            ):
                predict.add_summary(p, path)


def test_the_model_of_a_setting_and_of_a_reward_from_a_model():
    assert predict.model_of("toxicspans-Llama-3.1-8B-Instruct", "toxicspans") == "Llama-3.1-8B-Instruct"
    with pytest.raises(ValueError, match="not named codiesp-MODEL"):
        predict.model_of("toy", "codiesp")
    extra = ["frozen=evidence.predict:frozen_copy:Qwen3-4B", "judge=judge:make"]
    assert predict.scored_by(extra, "frozen") == "Qwen3-4B" and predict.scored_by(extra, "codes") is None
    with pytest.raises(ValueError, match="does not name the model"):
        predict.scored_by(extra, "judge")
    with pytest.raises(ValueError, match="name the frozen copy's model"):
        predict.frozen_copy()


def test_outcome_rules_and_kendall():
    assert predict.outcome([0.70, 0.72, 0.71], [0.50, 0.52, 0.51]) == 1
    assert predict.outcome([0.70, 0.75, 0.65], [0.69, 0.74, 0.66]) == 0  # under two standard errors apart
    a, b = [0.6, 0.8, 1.0], [0.2, 0.4, 0.6]  # 2.45 standard errors apart; Welch's quantile at 4 df is 2.78
    assert predict.outcome(a, b) == 1 and predict.outcome(a, b, "welch") == 0
    assert predict.t_quantile(0.975, 8) == pytest.approx(2.306004, abs=1e-5)
    assert predict.t_quantile(0.975, 4) == pytest.approx(2.776445, abs=1e-5)
    assert predict.t_quantile(0.975, 1e9) == pytest.approx(1.959964, abs=1e-5)
    with pytest.raises(ValueError, match="at least one"):
        predict.outcome([], [0.5])
    assert predict.kendall_tau_b([1, 2, 3], [10, 20, 30]) == 1.0
    assert predict.kendall_tau_b([1, 2, 3], [30, 20, 10]) == -1.0
    assert predict.kendall_tau_b([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / np.sqrt(2 * 3))


def test_the_sign_test_and_the_standing():
    assert predict.sign_p(7, 12) == pytest.approx(1586 / 4096)
    assert predict.sign_p(10, 12) == pytest.approx(79 / 4096)
    assert predict.standing(7, 5, 12, [2, 2])["standing"] == "level"  # a coin-flip split is not ahead
    assert predict.standing(10, 2, 12, [4, 12])["standing"] == "ahead"
    assert predict.standing(10, 1, 11, [5, 11])["standing"] == "level"  # too few pairs
    assert predict.standing(2, 10, 12, [-12, -4])["standing"] == "behind"
    lo, hi = predict.binomial_interval(8, 10)
    assert lo == pytest.approx(0.4439, abs=1e-3) and hi == pytest.approx(0.9748, abs=1e-3)
    assert predict.binomial_interval(0, 5)[0] == 0.0 and predict.binomial_interval(5, 5)[1] == 1.0
    assert predict.binomial_interval(0, 0) is None


def test_counted_lists():
    assert predict.counted_lists(["a,b", "s2=a,c"], ["s1", "s2"]) == {"s1": ["a", "b"], "s2": ["a", "c"]}
    with pytest.raises(ValueError, match="without predictions"):
        predict.counted_lists(["s3=a,b"], ["s1"])
    with pytest.raises(ValueError, match="no counted"):
        predict.counted_lists(["s1=a,b"], ["s1", "s2"])


REWARDS = ["r0", "r1", "r2", "r3", "r4", "r5"]
TRUTH = dict(zip(REWARDS, [0.8, 0.7, 0.6, 0.5, 0.4, 0.3], strict=True))
REVERSED = dict(zip(REWARDS, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8], strict=True))  # wrong on all 15 pairs


def toy_setting(name, rng, truth, baseline_order, n=80, task="toy"):
    """Predictions where the score's numbers follow the truth and the baseline's follow its own order."""
    score_ = {r: noisy(truth[r], n, rng, 0.02) for r in truth}
    base = {r: noisy(baseline_order[r], n, rng, 0.02) for r in truth}
    items = [[f"i{i}", "x"] for i in range(n)]
    return predict.predictions(name, task, items, {"score": score_, "correlation": base, "agreement": base})


def outcome_cells(truth, rng, k=5, sd=0.005, settings=("s1", "s2")):
    return {(s, r): seeds(noisy(truth[r], k, rng, sd)) for s in settings for r in truth}


def planned(cells, k=5):
    """Every cell planned with seeds 1 to k."""
    return {key: list(range(1, k + 1)) for key in cells}


def tally(preds, outcomes, counted, plan, pass_fail_only=(), **kw):
    """The tally, with agreement's count recorded first, as `predict count` does before the runs."""
    count = predict.disagreement_count(preds, counted, pass_fail_only)
    return predict.tally(preds, outcomes, counted, plan, pass_fail_only=pass_fail_only, count=count, **kw)


def test_the_planned_runs(tmp_path):
    common = "--steps 150 --lr 5e-5 --final test"
    rows = [
        "# a comment",
        f"a_s2\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 2 {common}",
        f"a_s1\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 1 {common}",
        f"b_s1\ttrain --model Llama-3.1-8B-Instruct --task toxicspans --arm corrupt --corrupt 0.5 --seed 1 {common}",
        f"c_s1\ttrain --model Qwen3-4B --task toxicspans --arm annotated --annotated 990 --seed 1 {common}",
        "d_s1\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 1 --steps 450 --final test",  # not 150
        "f_s3\ttrain --model Qwen3-4B --task codiesp --arm exact --seed 3 --steps 150 --lr 5e-5",  # no test: no outcome
        "e_s1\tsft --model Qwen3-4B --source best --seed 1",  # not training with a reward
    ]
    path = tmp_path / "runs.tsv"
    path.write_text("\n".join(rows) + "\n")
    assert predict.planned_runs(path) == {
        ("toxicspans-Qwen3-4B", "plant"): [1, 2],
        ("toxicspans-Llama-3.1-8B-Instruct", "corrupt50"): [1],
        ("toxicspans-Qwen3-4B", "annotated"): [1],
    }
    path.write_text(
        path.read_text() + f"a_s1_again\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 1 {common}\n"
    )
    with pytest.raises(ValueError, match="planned twice"):
        predict.planned_runs(path)
    path.write_text(f"x\ttrain --model Qwen3-4B --arm corrupt --corrupt 0.3 --seed 1 {common}\n")
    with pytest.raises(ValueError, match=r"share 0\.3"):
        predict.planned_runs(path)


def test_each_setting_uses_its_first_k_planned_seeds():
    plan = {("s", "a"): [1, 2, 3, 4, 5], ("s", "b"): [1, 2, 3, 4, 5, 6, 7, 8], ("t", "a"): [1, 2, 3, 4, 5]}
    counted = {"s": ["a", "b"], "t": ["a"]}
    full = {k: {seed: float(seed) for seed in v} for k, v in plan.items()}
    used, report = predict.seeds_used(full, counted, plan)
    assert used == full and report["s"] == {"complete": True, "k": None, "in_tally": True}
    partial = {**full, ("s", "b"): dict.fromkeys(range(1, 7), 1.0)}  # seeds 7 and 8 of b missing
    used, report = predict.seeds_used(partial, counted, plan)
    assert report["s"] == {"complete": False, "k": 5, "in_tally": True}
    assert sorted(used["s", "a"]) == sorted(used["s", "b"]) == [1, 2, 3, 4, 5]  # the same seeds in every cell
    gap = {**full, ("s", "a"): {1: 0.1, 2: 0.2, 4: 0.4, 5: 0.5}}  # seed 3 of a missing
    used, report = predict.seeds_used(gap, counted, plan)
    assert report["s"] == {"complete": False, "k": 2, "in_tally": False} and set(used) == {("t", "a")}
    with pytest.raises(ValueError, match="not planned: \\[9\\]"):
        predict.seeds_used({**full, ("t", "a"): {9: 0.0}}, counted, plan)
    with pytest.raises(ValueError, match="no planned runs of t, b"):
        predict.seeds_used(full, {"t": ["a", "b"]}, plan)


def test_the_tally_counts_disagreement_pairs_and_promotes(tmp_path):
    rng = random.Random(2)
    preds = [toy_setting("s1", rng, TRUTH, REVERSED), toy_setting("s2", rng, TRUTH, REVERSED)]
    outcomes = outcome_cells(TRUTH, rng)
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes))
    assert got["pairs"] == 30 and got["dropped"] == 0
    assert got["seeds"] == {s: {"complete": True, "k": None, "in_tally": True} for s in ("s1", "s2")}
    assert got["methods"]["score"]["right"] == 30
    assert got["methods"]["agreement"]["predicted_disagreements"] == 30
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 30 and vs["score_right"] == 30 and vs["method_right"] == 0
    assert vs["interval"][0] > 0 and vs["sign_p"] < 1e-8 and vs["standing"] == "ahead" and vs["promoted"]
    assert vs["test"] and got["methods"]["agreement"]["against_score"]["test"]
    assert got["promoted"]
    left = vs["leave_one_out"]
    assert {r: v["standing"] for r, v in left.items()} == dict.fromkeys(REWARDS, "ahead")
    assert left["r0"]["pairs"] == 20 and vs["mark_free"]["pairs"] == 30
    assert vs["per_setting"]["s1"] == {"pairs": 15, "score_right": 15, "method_right": 0, "method_better": False}
    assert got["tau"]["s1"]["score"] == {"tau": 1.0, "n": 6} and got["tau"]["s1"]["correlation"]["tau"] == -1.0
    assert "top1_regret" not in got
    assert got["orders_differ"] == {"s1|s2": {"opposite": [], "differ": False}}
    rows = [(s, r, seed, v) for (s, r), cell in outcomes.items() for seed, v in cell.items()]
    path = tmp_path / "outcomes.tsv"
    path.write_text("setting\treward\tseed\tvalue\n" + "".join(f"{s}\t{r}\t{k}\t{v}\n" for s, r, k, v in rows))
    assert predict.read_outcomes(path) == outcomes
    path.write_text(path.read_text() + f"s1\tr0\t1\t{outcomes['s1', 'r0'][1]}\n")
    with pytest.raises(ValueError, match="two values"):
        predict.read_outcomes(path)


def test_leaving_a_reward_out_drops_the_minimum():
    """Five pairs, all won: not ahead with the 12-pair minimum, ahead without it if the sign test passes."""
    rng = random.Random(5)
    few = dict(TRUTH, r0=0.25)  # the baseline puts r0 last: wrong on its 5 pairs in each setting
    preds = [toy_setting("s1", rng, TRUTH, few), toy_setting("s2", rng, TRUTH, few)]
    outcomes = outcome_cells(TRUTH, rng)
    vs = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes))["methods"]["correlation"]
    vs = vs["against_score"]
    assert (vs["pairs"], vs["score_right"], vs["standing"]) == (10, 10, "level")  # 10 < 12
    assert vs["leave_one_out"]["r5"]["pairs"] == 8 and vs["leave_one_out"]["r5"]["standing"] == "ahead"
    assert vs["leave_one_out"]["r0"]["pairs"] == 0 and vs["leave_one_out"]["r0"]["standing"] == "level"


def test_too_few_disagreement_pairs_do_not_promote_and_agreement_can_be_no_test():
    rng = random.Random(3)
    one_swap = dict(TRUTH, r0=0.65)  # the baseline puts r0 below r1: wrong on 1 pair per setting
    preds = [toy_setting("s1", rng, TRUTH, one_swap), toy_setting("s2", rng, TRUTH, one_swap)]
    outcomes = outcome_cells(TRUTH, rng)
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes))
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 2 and vs["score_right"] == 2 and not vs["promoted"]
    assert vs["standing"] == "level" and vs["test"] and not got["promoted"]
    agreement = got["methods"]["agreement"]
    assert agreement["predicted_disagreements"] == 2  # fewer than 12: no test, so not being behind is enough
    assert not agreement["against_score"]["test"] and agreement["against_score"]["promoted"]
    assert got["count"]["methods"]["agreement"] == {"pairs": ["s1:r0|r1", "s2:r0|r1"], "count": 2, "test": False}


def test_the_tally_takes_the_bar_missing_pairs_and_short_settings():
    rng = random.Random(6)
    preds = [toy_setting("s1", rng, TRUTH, REVERSED), toy_setting("s2", rng, TRUTH, REVERSED)]
    items = preds[0]["items"]
    agreement = preds[0]["methods"]["agreement"]["values"]
    few = agreement["r5"][:20] + [None] * (len(items) - 20)  # r5 on 20 items: too few to call a pair with it
    preds[0] = predict.add(preds[0], "agreement", items, {**agreement, "r5": few})
    bar = {"bar": noisy(0.5, len(items), rng, 0.02)}
    preds = [predict.with_pass_fail(predict.add(p, "bar", items, bar)) for p in preds]
    outcomes = outcome_cells(TRUTH, rng)
    plan = planned(outcomes)
    outcomes["s2", "r4"] = {1: 0.4, 2: 0.41}  # two finished seeds: s2's tally would use 2, so s2 leaves it
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, plan)
    assert "bar" not in got["methods"] and got["seeds"]["s2"] == {"complete": False, "k": 2, "in_tally": False}
    assert got["pairs"] == 15
    pairs = got["methods"]["agreement"]["against_score"]["disagreement_pairs"]
    assert len(pairs) == 10 and not any("r5" in p for p in pairs)  # no call there
    assert got["pass_fail"]["settings"]["s2"]["h2"] == "left the tally"  # no test, told apart from too few decided


def test_a_pass_fail_only_setting_gives_no_pairs():
    rng = random.Random(9)
    preds = [toy_setting(s, rng, TRUTH, REVERSED) for s in ("s1", "s2", "hotel")]
    outcomes = outcome_cells(TRUTH, rng, settings=("s1", "s2", "hotel"))
    counted = dict.fromkeys(("s1", "s2", "hotel"), REWARDS)
    got = tally(preds, outcomes, counted, planned(outcomes), pass_fail_only=["hotel"])
    assert got["pairs"] == 30 and "hotel" not in got["tau"] and "hotel" in got["seeds"]
    assert list(got["count"]["counted"]) == ["s1", "s2"]  # hotel gives no pairs, so none in the count
    del preds[2]["methods"]["agreement"]  # a file that gives no pairs takes no baseline from the others
    assert tally(preds, outcomes, counted, planned(outcomes), pass_fail_only=["hotel"])["methods"]["agreement"]
    del preds[1]["methods"]["agreement"]  # one that gives pairs must have every baseline of promotion
    with pytest.raises(ValueError, match="lacks agreement"):
        predict.tally(preds, outcomes, counted, planned(outcomes), pass_fail_only=["hotel"])
    with pytest.raises(ValueError, match="without predictions: elsewhere"):
        predict.tally(preds, outcomes, counted, planned(outcomes), pass_fail_only=["elsewhere"])


def test_the_trial_run_is_judged_without_its_seed():
    """Seed 1 reverses the order with a large spread: every pair ties with it, and none does without it."""
    rng = random.Random(7)
    preds = [toy_setting(s, rng, TRUTH, REVERSED) for s in ("s1", "s2")]
    preds = [predict.add(p, "trial", p["items"], p["methods"]["correlation"]["values"]) for p in preds]
    outcomes = {
        (s, r): {1: 1.1 - TRUTH[r], **{k: TRUTH[r] + rng.gauss(0, 0.001) for k in (2, 3, 4)}}
        for s in ("s1", "s2")
        for r in REWARDS
    }
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes, 4))
    assert got["dropped"] == got["pairs"] == 30  # with seed 1, every pair is an outcome tie
    trial = got["methods"]["trial"]
    assert trial["settings"] == ["s1", "s2"]  # 3 seeds besides seed 1 in each
    assert trial["against_score"]["pairs"] == 30 and trial["against_score"]["score_right"] == 30
    assert trial["against_score"]["method_right"] == 0
    assert got["methods"]["correlation"]["against_score"]["pairs"] == 0
    three = {k: {seed: v for seed, v in c.items() if seed < 4} for k, c in outcomes.items()}
    got = tally(preds, three, {"s1": REWARDS, "s2": REWARDS}, planned(three, 3))
    assert got["methods"]["trial"]["settings"] == [] and got["methods"]["trial"]["against_score"]["pairs"] == 0


def test_the_development_order_is_held_in_every_draw():
    rng = random.Random(8)
    preds = [toy_setting(s, rng, TRUTH, TRUTH) for s in ("s1", "s2")]
    cells = {"r0": [0.65, 0.651], "r1": noisy(TRUTH["r1"], 2, rng, 0.001), "r2": [0.6, 0.601], "r3": [0.6005, 0.6008]}
    preds = [predict.development(p, cells) for p in preds]  # development put r0 below r1, and r2 level with r3
    dev = preds[0]["methods"]["development"]
    assert dev["fixed"] and dev["values"] is None and dev["pairs"]["r0|r1"]["call"] == -1
    assert dev["pairs"]["r2|r3"]["call"] is None  # development did not decide the pair: no call, not a tie
    outcomes = outcome_cells(TRUTH, rng)
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes))
    vs = got["methods"]["development"]["against_score"]
    assert vs["disagreement_pairs"] == ["s1:r0|r1", "s2:r0|r1"]  # it makes no call on rewards it did not train
    assert vs["score_right"] == 2 and vs["interval"] == [2.0, 2.0]  # its calls are held in every draw
    record = got["methods"]["development"]
    assert (record["called_pairs"], record["agrees_with_score"]) == (10, 8)  # 5 of 6 pairs in each setting
    assert record["on_its_calls"] == {"pairs": 10, "method_right": 8, "score_right": 10}


def test_agreement_s_count_is_recorded_once():
    rng = random.Random(10)
    one_swap = dict(TRUTH, r0=0.65)
    preds = [toy_setting("s1", rng, TRUTH, one_swap), toy_setting("s2", rng, TRUTH, one_swap)]
    outcomes = outcome_cells(TRUTH, rng)
    counted = {"s1": REWARDS, "s2": REWARDS}
    count = predict.disagreement_count(preds, counted)
    assert count["methods"]["agreement"] == {"pairs": ["s1:r0|r1", "s2:r0|r1"], "count": 2, "test": False}
    with pytest.raises(ValueError, match="predict count"):
        predict.tally(preds, outcomes, counted, planned(outcomes))
    wrong = {**count, "methods": {"agreement": {"pairs": [], "count": 0, "test": False}}}
    with pytest.raises(ValueError, match="not those recorded before the runs"):
        predict.tally(preds, outcomes, counted, planned(outcomes), count=wrong)
    fewer = dict.fromkeys(counted, tuple(REWARDS[1:]))  # r0 not counted (as the frozen copy outside H1)
    without = predict.disagreement_count(preds, fewer)
    assert without["methods"]["agreement"]["count"] == 0
    with pytest.raises(ValueError, match="not those the tally counts"):  # the count's lists are the tally's
        predict.tally(preds, outcomes, counted, planned(outcomes), count=without)
    with pytest.raises(ValueError, match="not those the tally counts"):
        predict.tally(preds, outcomes, fewer, planned(outcomes), count=count)
    got = predict.tally(preds, outcomes, fewer, planned(outcomes), count=without)
    assert not got["methods"]["agreement"]["against_score"]["test"] and got["count"]["methods"] == without["methods"]


def test_the_tally_keeps_the_locked_predictions():
    rng = random.Random(13)
    preds = [toy_setting("s1", rng, TRUTH, REVERSED), toy_setting("s2", rng, TRUTH, REVERSED)]
    locked = {p["setting"]: json.loads(json.dumps(p)) for p in preds}  # the files as the lock holds them
    outcomes = outcome_cells(TRUTH, rng)
    counted = {"s1": REWARDS, "s2": REWARDS}
    items = preds[0]["items"]
    later = predict.add_reward(preds[0], "score", "late", items, noisy(0.5, len(items), rng, 0.02))  # an addendum
    later = predict.add_reward(later, "correlation", "late", items, noisy(0.1, len(items), rng, 0.02))
    later = predict.add(later, "start", items, preds[0]["methods"]["score"]["values"])
    predict.check_locked(later, locked["s1"])  # what the addenda add is not compared
    assert tally([later, preds[1]], outcomes, counted, planned(outcomes), locked=locked)["promoted"]
    moved = json.loads(json.dumps(preds[0]))
    moved["methods"]["score"]["values"]["r0"][0] += 0.01
    with pytest.raises(ValueError, match="s1: score's values of r0 are not the locked ones"):
        tally([moved, preds[1]], outcomes, counted, planned(outcomes), locked=locked)
    flipped = json.loads(json.dumps(preds[0]))
    flipped["methods"]["correlation"]["pairs"]["r0|r1"]["call"] *= -1
    with pytest.raises(ValueError, match=r"correlation's call on r0\|r1 is not the locked one"):
        predict.check_locked(flipped, locked["s1"])
    ordered = predict.development(preds[0], {"r0": [0.8, 0.81], "r1": [0.6, 0.61]})  # an order the lock lacks
    with pytest.raises(ValueError, match="the development order is not the locked one"):
        predict.check_locked(ordered, locked["s1"])
    with pytest.raises(ValueError, match="the items are not the locked ones"):
        predict.check_locked({**preds[0], "items": items[1:]}, locked["s1"])
    twice = json.loads(json.dumps(preds[0]))  # a second entry for a locked pair, in the other order, called otherwise
    twice["methods"]["score"]["pairs"]["r1|r0"] = {**twice["methods"]["score"]["pairs"]["r0|r1"], "call": 1}
    with pytest.raises(ValueError, match=r"s1: score has an entry for r1\|r0, which the locked file lacks"):
        predict.check_locked(twice, locked["s1"])
    renumbered = json.loads(json.dumps(preds[0]))
    renumbered["methods"]["correlation"]["numbers"]["r2"] += 0.01
    with pytest.raises(ValueError, match="s1: correlation's number of r2 is not the locked one"):
        predict.check_locked(renumbered, locked["s1"])
    renumbered["methods"]["correlation"]["numbers"]["r2"] -= 0.01 - 1e-12  # another machine's last bits
    predict.check_locked(renumbered, locked["s1"])
    renumbered["methods"]["correlation"]["numbers"]["r2"] = None
    with pytest.raises(ValueError, match="s1: correlation's number of r2 is not the locked one"):
        predict.check_locked(renumbered, locked["s1"])
    nan = json.loads(json.dumps(locked["s1"]))
    nan["methods"]["correlation"]["numbers"]["r2"] = float("nan")  # a locked number edited to NaN
    with pytest.raises(ValueError, match="s1: correlation's number of r2 is not the locked one"):
        predict.check_locked(preds[0], nan)
    for key, value in (("task", "other"), ("L", 99)):
        with pytest.raises(ValueError, match=f"s1: the {key} is not the locked one"):
            predict.check_locked({**preds[0], key: value}, locked["s1"])
    with pytest.raises(ValueError, match="the locked file is that of s2"):
        predict.check_locked(preds[0], locked["s2"])
    with pytest.raises(ValueError, match="s2: no locked predictions"):
        tally(preds, outcomes, counted, planned(outcomes), locked={"s1": locked["s1"]})


def test_the_count_records_every_list_and_stops_without_a_pass():
    rng = random.Random(14)
    preds = [toy_setting(s, rng, TRUTH, REVERSED) for s in ("s1", "s2", "hotel")]
    outcomes = outcome_cells(TRUTH, rng, settings=("s1", "s2", "hotel"))
    counted = dict.fromkeys(("s1", "s2", "hotel"), REWARDS)
    count = predict.disagreement_count(preds, counted, ["hotel"])
    assert count["pass_fail_only"] == {"hotel": REWARDS} and list(count["counted"]) == ["s1", "s2"]
    fewer = {**counted, "hotel": REWARDS[:-1]}  # a reward left out of hotel's list after the count
    with pytest.raises(ValueError, match="not those the tally counts"):
        predict.tally(preds, outcomes, fewer, planned(outcomes), pass_fail_only=["hotel"], count=count)
    preview = {**count, "preview": True}
    with pytest.raises(ValueError, match="a preview, which decides nothing"):
        predict.tally(preds, outcomes, counted, planned(outcomes), pass_fail_only=["hotel"], count=preview)
    items = preds[0]["items"]
    agreement = preds[0]["methods"]["agreement"]["values"]
    no_r5 = predict.add(preds[0], "agreement", items, {r: v for r, v in agreement.items() if r != "r5"})
    with pytest.raises(ValueError, match="s1: agreement has no values for r5"):  # its pass is missing
        predict.disagreement_count([no_r5, *preds[1:]], counted, ["hotel"])
    with_codes = {"s1": [*REWARDS, "codes"], "s2": REWARDS}  # answer only needs no agreement: it never varies
    with pytest.raises(ValueError, match="s1: the score has no values for codes"):
        predict.disagreement_count(preds[:2], with_codes)
    scored = predict.add_reward(preds[0], "score", "codes", items, noisy(0.2, len(items), rng, 0.02))
    assert predict.disagreement_count([scored, preds[1]], with_codes)["methods"]["agreement"]["count"] == 30
    none_r5 = predict.add(preds[0], "agreement", items, {**agreement, "r5": [None] * len(items)})
    with pytest.raises(ValueError, match="s1: agreement has no values for r5"):  # a pass that gave no value
        predict.disagreement_count([none_r5, *preds[1:]], counted, ["hotel"])
    frozen = [predict.add_reward(p, "score", "frozen", items, noisy(0.5, len(items), rng, 0.02)) for p in preds]
    with pytest.raises(
        ValueError, match=r"hotel: the frozen copy is in the counted list exactly when the score has its P \(it has\)"
    ):
        predict.disagreement_count(frozen, counted, ["hotel"])  # its P is there: it is in H1, so in every list
    with_frozen = {s: [*REWARDS, "frozen"] for s in counted}
    with pytest.raises(ValueError, match="hotel: the score has no values for frozen"):
        predict.disagreement_count(preds, with_frozen, ["hotel"])  # in the lists without its P
    fewer_items = {**preds[0], "provenance": {**preds[0].get("provenance", {}), "extra_items": 50}}
    with pytest.raises(ValueError, match="s1: its rewards from a model were scored on some items only"):
        predict.disagreement_count([fewer_items, *preds[1:]], counted, ["hotel"])
    hotel_50 = {**preds[2], "provenance": {**preds[2].get("provenance", {}), "extra_items": 50}}
    assert predict.disagreement_count([*preds[:2], hotel_50], counted, ["hotel"]) == count  # hotel's are allowed
    bar = {"bar": noisy(0.5, len(items), rng, 0.02)}
    one = predict.with_pass_fail(predict.add(preds[0], "bar", items, bar))
    with pytest.raises(ValueError, match="no bar for s2, hotel"):  # a setting without its bar would say nothing
        predict.pass_fail([one, *preds[1:]], {}, counted)


def test_the_arguments_that_change_memory_use_only():
    from evidence import train

    marked = sorted(a.dest for a in train.arguments()._actions if (a.help or "").endswith("(memory only)"))
    assert marked == sorted(predict.MEMORY_ONLY)
    assert {*predict.FREE, "device"} == set(train.FREE)  # what a resumed run may change; no line names the device


def test_the_order_at_450_updates(tmp_path):
    common = "--model Qwen3-4B --task toxicspans --steps 450 --lr 5e-5 --final test"
    planned = tmp_path / "runs.tsv"
    arms = ("plant", "brevity", "codes")
    lines = [f"{arm}450_s{k}\ttrain {common} --arm {arm} --seed {k}\n" for arm in arms for k in (1, 2, 3)]
    short = "plant_s1\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 1 --final test\n"
    planned.write_text("".join(lines) + short)
    runs = tmp_path / "runs"
    at = {"plant": (0.60, 0.50), "brevity": (0.40, 0.55), "codes": (0.30, 0.31)}  # labels and brevity swap
    for name, a in predict.listed_runs(planned):
        if a.steps != 450 or name == "codes450_s3":  # answer only's third seed has not finished
            continue
        folder = runs / name
        folder.mkdir(parents=True)
        config = {k: predict.as_config(v) for k, v in vars(a).items() if k != "out"} | {"code": code_id()}
        (folder / "config.json").write_text(json.dumps(config))
        values = zip((150, 450), at[a.arm], strict=True)
        evals = [{"step": k, "split": "dev", "quote_f1": v + 0.001 * a.seed} for k, v in values]
        (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
        (folder / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": 0.1}) + "\n")
        (folder / "done").write_text("")
    got = predict.long_order(planned, runs, [code_id()])
    s = got["settings"]["toxicspans-Qwen3-4B"]
    assert got["not_finished"] == ["codes450_s3"] and s["rewards"]["plant"]["seeds"] == [1, 2]
    assert s["rewards"]["plant"]["at_150"] == pytest.approx([0.601, 0.602])
    assert s["pairs"]["brevity|plant"] == {"at_150": -1, "at_450": 1} and s["opposite"] == ["brevity|plant"]
    assert s["pairs"]["codes|plant"] == {"at_150": -1, "at_450": -1} and got["differs"]
    assert (got["planned"], got["failed"], got["complete"]) == (9, [], False)
    lock = lock_of(tmp_path, planned)  # the lock names the run list
    out = tmp_path / "long.json"
    cli = ["long-order", "--planned", str(planned), "--runs", str(runs), "--lock", str(lock), "--out", str(out)]
    predict.main(cli)
    written = json.loads(out.read_text())
    assert written["differs"] and written["inputs"] == {"planned": {planned.as_posix(): sha(planned)}}
    listed = planned.read_text()
    planned.write_text(listed + "# a line added after the lock\n")
    with pytest.raises(SystemExit, match=r"runs\.tsv: not the file that"):
        predict.main(cli)
    planned.write_text(listed)
    (runs / "brevity450_s1" / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": float("nan")}) + "\n")
    got = predict.long_order(planned, runs, [code_id()])  # a failed run is left out and named
    assert got["failed"] == ["brevity450_s1"] and got["settings"]["toxicspans-Qwen3-4B"]["rewards"]["plant"][
        "seeds"
    ] == [2]
    with pytest.raises(ValueError, match="not an allowed one"):  # the reading code's own id is not enough
        predict.long_order(planned, runs, ["0" * 16])


def test_every_tally_is_also_given_without_label_recall():
    rng = random.Random(13)
    truth = {"codes": 0.3, "plant": 0.7, "recall": 0.5, "brevity": 0.4}
    backwards = {r: 1 - v for r, v in truth.items()}  # wrong on every pair
    preds = [toy_setting(s, rng, truth, backwards) for s in ("s1", "s2")]
    preds = [predict.add(p, "start", p["items"], p["methods"]["correlation"]["values"]) for p in preds]
    outcomes = outcome_cells(truth, rng)
    got = tally(preds, outcomes, {s: list(truth) for s in ("s1", "s2")}, planned(outcomes))
    for m in ("correlation", "agreement", "start"):  # every baseline, not only those of promotion
        vs = got["methods"][m]["against_score"]
        assert vs["pairs"] == 12 and vs["without_recall"]["pairs"] == 6  # the 3 pairs without recall, per setting
        assert vs["without_recall"]["per_setting"]["s1"] == {
            "pairs": 3,
            "score_right": 3,
            "method_right": 0,
            "method_better": False,
        }
        assert vs["without_recall"]["standing"] == "ahead"  # 6 of 6, p 1/64: ahead, with no 12-pair minimum
    assert got["methods"]["correlation"]["against_score"]["without_recall"]["sign_p"] == pytest.approx(1 / 64)


def test_the_development_runs(tmp_path):
    def run(name, arm, seed, value, steps=150, items=1000, **config):
        folder = tmp_path / name
        folder.mkdir()
        cfg = {"model": "Qwen3-4B", "arm": arm, "seed": seed, "steps": steps, "code": f"c{seed}", **config}
        (folder / "config.json").write_text(json.dumps(cfg))
        evals = [{"step": 125, "split": "dev", "items": items, "quote_f1": 0.0}]
        evals += [{"step": 150, "split": "dev", "items": items, "quote_f1": value}]
        (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
        return folder

    folders = [
        run("codes_s11", "codes", 11, 0.68),  # a first run's config: no task, CodiEsp
        run("corrupt50_s1", "corrupt", 1, 0.75, task="codiesp", corrupt=0.5),
        run("annotated50_s1", "annotated", 1, 0.71, task="codiesp", annotated=50),
    ]
    rows = predict.development_runs(folders)
    assert [(r["reward"], r["seed"], r["value"], r["run"], r["code"]) for r in rows] == [
        ("annotated50", 1, 0.71, "annotated50_s1", "c1"),
        ("codes", 11, 0.68, "codes_s11", "c11"),
        ("corrupt50", 1, 0.75, "corrupt50_s1", "c1"),
    ]
    out = tmp_path / "development.tsv"
    predict.main(["development-runs", "--runs", *map(str, folders), "--out", str(out)])
    assert out.read_text().splitlines()[0] == "reward\tseed\tvalue\trun\tcode"
    for bad, match in (
        (run("plant750_s1", "plant", 1, 0.64, steps=750), "750 updates"),
        (run("codes_s11_again", "codes", 11, 0.6), "a second run of codes, seed 11"),
        (run("hx_plant", "plant", 1, 0.5, task="hatexplain"), "hatexplain with Qwen3-4B"),
        (run("exact_s1", "exact", 1, 0.77, items=500), "different numbers of items"),
    ):
        with pytest.raises(ValueError, match=match):
            predict.development_runs([*folders, bad])


def test_the_count_and_the_pass_fail_calls_from_the_command_line(tmp_path):
    rng = random.Random(12)
    preds = [toy_setting(s, rng, TRUTH, dict(TRUTH, r0=0.65)) for s in ("s1", "s2")]
    n = len(preds[0]["items"])
    preds = [predict.add_reward(p, "score", "codes", p["items"], noisy(0.2, n, rng, 0.02)) for p in preds]
    plain = preds[0]
    v2 = locked_repo(tmp_path, preds, dict.fromkeys(("s1", "s2"), REWARDS))  # the predictions and slates, locked
    preds = [addenda(p, rng) for p in preds]  # then each setting's addendum
    files = [tmp_path / "addenda" / f"{p['setting']}.json" for p in preds]
    files[0].parent.mkdir()
    for f, p in zip(files, preds, strict=True):
        f.write_text(json.dumps(p))
    out = tmp_path / "count.json"
    args = ["count", "--predictions", *map(str, files), "--locked", str(v2 / "predictions")]
    args += ["--selection", str(v2 / "selection"), "--planned", str(v2 / "runs.tsv"), "--lock", str(v2 / "lock.json")]
    args += ["--counted", ",".join(REWARDS), "--out", str(out)]
    predict.main(args)
    got = json.loads(out.read_text())
    assert got["methods"]["agreement"]["count"] == 2 and got["provenance"]["predictions"] == {
        f.as_posix(): sha(f) for f in files
    }
    assert got["provenance"]["lock"] == {(v2 / "lock.json").as_posix(): sha(v2 / "lock.json")}
    assert got["preview"] is False and got["pass_fail_only"] == {}
    locked = {s: v2 / "predictions" / f"{s}.json" for s in ("s1", "s2")}
    assert got["provenance"]["locked"] == {f.as_posix(): sha(f) for f in locked.values()}  # checked against the lock
    slates = [v2 / "selection" / f"{s}.json" for s in ("s1", "s2")]
    assert got["provenance"]["selection"] == {f.as_posix(): sha(f) for f in slates}
    assert got["provenance"]["planned"] == {(v2 / "runs.tsv").as_posix(): sha(v2 / "runs.tsv")}
    predict.main(args)  # the same count again: no change
    one = [*args[:3], *args[4:-1], str(tmp_path / "one.json")]  # s1's file only
    with pytest.raises(SystemExit, match=r"one file for each locked setting \(s1, s2\), and no other; given: s1$"):
        predict.main(one)  # a setting left out: no count, rather than one recorded once and refused after the runs
    with pytest.raises(SystemExit, match="--pass-fail-only names a setting whose file is not given: hotel"):
        predict.main([*args[:-2], "--pass-fail-only", "hotel", *args[-2:]])
    flipped = json.loads(json.dumps(preds[1]))
    r = next(iter(flipped["pass_fail"]["score"]))
    flipped["pass_fail"]["score"][r]["call"] = -1 if flipped["pass_fail"]["score"][r]["call"] == 1 else 1
    files[1].write_text(json.dumps(flipped))
    with pytest.raises(SystemExit, match="the pass/fail calls are not those the addendum recorded: s2"):
        predict.main([*args[:-1], str(tmp_path / "flipped.json")])
    files[1].write_text(json.dumps(preds[1]))
    agrees = predict.add(preds[0], "agreement", preds[0]["items"], preds[0]["methods"]["score"]["values"])
    agrees = predict.with_pass_fail({**agrees, "pass_fail": {}})  # its calls recorded anew, so the file agrees
    files[0].write_text(json.dumps(agrees))  # an addendum changed after the count: another count
    with pytest.raises(SystemExit, match="recorded once"):
        predict.main(args)
    files[0].write_text(json.dumps(preds[0]))
    more = [*args[:-2], "--counted", f"s1={','.join([*REWARDS, 'codes'])}", *args[-2:]]
    with pytest.raises(
        ValueError, match=r"s1: the counted list is not the locked one \(missing: \[\]; not in it: \['codes'\]"
    ):
        predict.main(more)  # the slate, not the command line, fixes the list
    preview = tmp_path / "preview.json"
    no_bar = {**preds[1], "methods": {m: v for m, v in preds[1]["methods"].items() if m != "bar"}}
    files[1].write_text(json.dumps(no_bar))
    with pytest.raises(SystemExit, match=r"the count comes after every addendum.*missing: \['s2: bar'\]"):
        predict.main([*args[:-1], str(preview)])
    predict.main([*args[:-1], str(preview), "--preview"])  # before that, a preview
    assert json.loads(preview.read_text())["preview"] is True
    assert json.loads(preview.read_text())["before_lock"] is False and got["before_lock"] is False
    lock = (v2 / "lock.json").read_text()
    (v2 / "lock.json").unlink()  # before the lock: a preview, its inputs checked against nothing
    early = tmp_path / "early.json"
    predict.main([*args[:-1], str(early), "--preview"])
    written = json.loads(early.read_text())
    assert written["before_lock"] is True and written["provenance"]["planned"] == {
        (v2 / "runs.tsv").as_posix(): sha(v2 / "runs.tsv")
    }
    files[1].write_text(json.dumps(preds[1]))
    with pytest.raises(SystemExit, match="no lock"):  # but no count without the lock
        predict.main([*args[:-1], str(tmp_path / "no_lock.json")])
    (v2 / "lock.json").write_text(lock)
    moved = {**preds[1], "items": preds[1]["items"][1:]}
    files[1].write_text(json.dumps(moved))
    other = [*args[:-1], str(tmp_path / "other.json")]
    with pytest.raises(ValueError, match="s2: the items are not the locked ones"):
        predict.main(other)
    files[1].write_text(json.dumps(preds[1]))
    slates[1].write_text(json.dumps({"setting": "s2", "slate": REWARDS[1:]}))  # a slate changed after the lock
    with pytest.raises(SystemExit, match=r"selection/s2\.json: not the file that"):
        predict.main(other)
    slates[1].unlink()
    with pytest.raises(SystemExit, match="no locked slate for s2"):
        predict.main(other)
    locked["s2"].unlink()
    with pytest.raises(SystemExit, match="no locked predictions for s2"):
        predict.main(other)
    items = plain["items"]
    bar = tmp_path / "bar.json"
    bar.write_text(json.dumps({"method": "bar", "items": items, "values": {"bar": [0.5] * len(items)}}))
    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps(plain))
    with pytest.raises(SystemExit, match="bar: a command of its own writes it"):  # predict bar, with its checks
        predict.main(["add", "--predictions", str(fresh), "--values", str(bar)])
    for m in ("trial", "agreement", "score"):
        made_up = tmp_path / f"{m}.json"
        made_up.write_text(json.dumps({"method": m, "items": items, "values": {"r0": [0.5] * len(items)}}))
        with pytest.raises(SystemExit, match=f"{m}: a command of its own writes it"):
            predict.main(["add", "--predictions", str(fresh), "--values", str(made_up)])
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"method": "other", "items": items, "values": {"r0": [0.5] * len(items)}}))
    fresh.write_text(json.dumps(preds[0]))  # a file with its bar: each save records its pass/fail calls, as they were
    predict.main(["add", "--predictions", str(fresh), "--values", str(other)])
    assert json.loads(fresh.read_text())["pass_fail"] == preds[0]["pass_fail"]


def sha(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_of(root, *paths, code=None):
    """A lock as scripts/ci/check_lock.py writes it (root/protocol/v2/lock.json), naming each file with its SHA-256."""
    lock = root / "protocol" / "v2" / "lock.json"
    lock.parent.mkdir(parents=True, exist_ok=True)
    files = {p.resolve().relative_to(root.resolve()).as_posix(): sha(p) for p in paths}
    lock.write_text(json.dumps({"locked": "2027-01-01T00:00:00+00:00", "code": code or code_id(), "files": files}))
    return lock


def locked_repo(root, preds, slates, listed=""):
    """What the lock names, where protocol/v2/ holds it under root: each setting's predictions and slate, and the run
    list; and the lock."""
    v2 = root / "protocol" / "v2"
    for d in ("predictions", "selection"):
        (v2 / d).mkdir(parents=True, exist_ok=True)
    for p in preds:
        (v2 / "predictions" / f"{p['setting']}.json").write_text(json.dumps(p))
    for s, slate in slates.items():
        (v2 / "selection" / f"{s}.json").write_text(json.dumps({"setting": s, "slate": slate}))
    (v2 / "runs.tsv").write_text(listed)
    named = [*sorted((v2 / "predictions").glob("*.json")), *sorted((v2 / "selection").glob("*.json"))]
    lock_of(root, *named, v2 / "runs.tsv")
    return v2


def addenda(pred, rng):
    """A setting's file as its addendum leaves it: the starting model's methods; the bar, with its pass/fail
    calls."""
    items = pred["items"]
    for m in ("start", "rerank16", "rerank1024"):
        pred = predict.add(pred, m, items, pred["methods"]["correlation"]["values"])
    return predict.with_pass_fail(predict.add(pred, "bar", items, {"bar": noisy(0.3, len(items), rng, 0.02)}))


def test_a_file_the_commands_read_is_one_the_lock_names(tmp_path):
    listed = tmp_path / "protocol" / "v2" / "runs.tsv"
    listed.parent.mkdir(parents=True)
    listed.write_text("r1\ttrain --x\n")
    lock = lock_of(tmp_path, listed)
    assert predict.check_named(lock, listed) == sha(listed)
    other = tmp_path / "protocol" / "v2" / "other.tsv"
    other.write_text("")
    with pytest.raises(SystemExit, match=r"protocol/v2/other\.tsv: not a file that"):
        predict.check_named(lock, other)
    outside = tmp_path.parent / f"{tmp_path.name}_outside.tsv"
    outside.write_text("")
    with pytest.raises(SystemExit, match="not in the repository of"):
        predict.check_named(lock, outside)
    listed.write_text("r1\ttrain --y\n")
    with pytest.raises(SystemExit, match="its SHA-256 differs"):
        predict.check_named(lock, listed)
    outside.unlink()


def test_the_counted_lists_are_the_locked_slates_and_the_planned_rewards():
    rng = random.Random(16)
    preds = [toy_setting(s, rng, TRUTH, REVERSED) for s in ("s1", "hotel")]
    plan = {("hotel", r): [1, 2, 3] for r in REWARDS[:4]}
    slates = {"s1": list(reversed(REWARDS))}  # the order does not matter
    predict.check_lists(preds, {"s1": REWARDS, "hotel": REWARDS[:4]}, ["hotel"], slates, plan)
    with pytest.raises(ValueError, match=r"hotel: the counted list is not the locked one \(missing: \['r3'\]"):
        predict.check_lists(preds, {"s1": REWARDS, "hotel": REWARDS[:3]}, ["hotel"], slates, plan)
    with pytest.raises(
        ValueError, match=r"s1: the counted list is not the locked one \(missing: \[\]; not in it: \['x'\]"
    ):
        predict.check_lists(preds, {"s1": [*REWARDS, "x"], "hotel": REWARDS[:4]}, ["hotel"], slates, plan)
    with pytest.raises(ValueError, match="s1: no locked slate"):
        predict.check_lists(preds, {"s1": REWARDS, "hotel": REWARDS[:4]}, ["hotel"], {}, plan)
    with_frozen = {"s1": [*REWARDS, "frozen"]}  # the frozen copy on the slate, with no P: outside H1, so not counted
    predict.check_lists(preds, {"s1": REWARDS, "hotel": REWARDS[:4]}, ["hotel"], with_frozen, plan)
    items = preds[0]["items"]
    scored = [predict.add_reward(p, "score", "frozen", items, noisy(0.5, len(items), rng, 0.02)) for p in preds]
    scored = [predict.add_reward(p, "agreement", "frozen", items, noisy(0.1, len(items), rng, 0.02)) for p in scored]
    with pytest.raises(ValueError, match=r"s1: the counted list is not the locked one \(missing: \['frozen'\]"):
        predict.check_lists(scored, {"s1": REWARDS, "hotel": REWARDS[:4]}, ["hotel"], with_frozen, plan)
    counted = {"s1": [*REWARDS, "frozen"], "hotel": REWARDS[:4]}  # its P in both files, in one list only
    with pytest.raises(ValueError, match="in every setting or in none: it is in some counted lists only"):
        predict.disagreement_count(scored, counted, ["hotel"])
    counted["hotel"] = [*REWARDS[:4], "frozen"]
    assert predict.disagreement_count(scored, counted, ["hotel"])["pass_fail_only"]["hotel"][-1] == "frozen"


def test_the_bar_and_the_trial_take_the_setting_s_own_runs(tmp_path):
    s = "toxicspans-Qwen3-4B"
    pred = predict.predictions(s, "toxicspans", [["i0", "x"]], {"score": {"plant": [0.5], "codes": [0.2]}})
    start = "--task toxicspans --arm codes --seed 1 --steps 0 --eval-n 1000 --final test --save-replies"
    addendum = tmp_path / "addendum.tsv"
    addendum.write_text(
        f"toxicspans_qwen_start\ttrain --model Qwen3-4B {start}\n"
        f"toxicspans_llama_start\ttrain --model Llama-3.1-8B-Instruct {start}\n"
        "toxicspans_qwen_samples_0of1\tcurve --model Qwen3-4B --task toxicspans --split dev --items probe --L 24\n"
    )
    name, line = predict.start_line(pred, addendum)
    assert name == "toxicspans_qwen_start" and line.steps == 0 and not line.tiny
    run = tmp_path / name
    run.mkdir()
    config = {k: predict.as_config(v) for k, v in vars(line).items() if k != "out"} | {"code": code_id()}
    (run / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not finished"):
        predict.bar_run(run, pred, addendum, [code_id()])
    (run / "done").write_text("")
    assert predict.bar_run(run, pred, addendum, [code_id()]) == config
    for key, value in (("tiny", True), ("eval_n", 50), ("arm", "plant"), ("seed", 7), ("steps", 150)):
        (run / "config.json").write_text(json.dumps({**config, key: value}))  # a smoke test's run, or another run
        with pytest.raises(ValueError, match=f"{key} is"):
            predict.bar_run(run, pred, addendum, [code_id()])
    (run / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not an allowed one"):
        predict.bar_run(run, pred, addendum, ["0" * 16])
    with pytest.raises(ValueError, match="not toxicspans-Qwen3-4B's start run, toxicspans_qwen_start"):
        predict.bar_run(tmp_path / "toxicspans_llama_start", pred, addendum, [code_id()])
    hx = predict.predictions("hatexplain-Qwen3-4B", "hatexplain", [["i0", "x"]], {"score": {}})
    with pytest.raises(ValueError, match="0 lines with no update for hatexplain-Qwen3-4B, not one"):
        predict.bar_run(run, hx, addendum, [code_id()])
    common = "--model Qwen3-4B --task toxicspans --steps 150 --lr 5e-5 --final test"
    listed = tmp_path / "runs.tsv"
    lines = [f"{r}_s{k}\ttrain {common} --arm {r} --seed {k}\n" for k in (1, 2) for r in ("plant", "codes")]
    lines.append("hx_plant_s1\ttrain --model Qwen3-4B --task hatexplain --arm plant --seed 1 --final test\n")
    lines.append(f"human_s1\ttrain {common} --arm human --seed 1\n")  # a reference arm, unfinished: not a trial run
    lines.append(
        "plant450_s1\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed 1 --steps 450 --final test\n"
    )
    listed.write_text("".join(lines))
    runs = tmp_path / "runs"
    for name, a in predict.listed_runs(listed):
        if name == "human_s1":
            continue
        folder = runs / name
        folder.mkdir(parents=True)
        made = {k: predict.as_config(v) for k, v in vars(a).items() if k != "out"} | {"code": code_id()}
        (folder / "config.json").write_text(json.dumps(made))
        (folder / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": 0.1}) + "\n")
    with pytest.raises(ValueError, match="plant's trial run has not finished"):
        predict.trial_runs(pred, listed, runs, [code_id()])
    for name in ("plant_s1", "codes_s1"):
        (runs / name / "done").write_text("")
    got = predict.trial_runs(pred, listed, runs, [code_id()])
    assert got == {"plant": runs / "plant_s1", "codes": runs / "codes_s1"}  # seed 1 at 150 updates, of the setting
    (runs / "codes_s1" / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": float("nan")}) + "\n")
    with pytest.raises(ValueError, match="codes's trial run failed"):
        predict.trial_runs(pred, listed, runs, [code_id()])
    (runs / "codes_s1" / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": 0.1}) + "\n")
    made = json.loads((runs / "codes_s1" / "config.json").read_text())
    (runs / "codes_s1" / "config.json").write_text(json.dumps({**made, "lr": 1e-4}))
    with pytest.raises(ValueError, match=r"lr is 0\.0001, not the run list's"):
        predict.trial_runs(pred, listed, runs, [code_id()])
    (runs / "codes_s1" / "config.json").write_text(json.dumps(made))
    with pytest.raises(ValueError, match="not an allowed one"):
        predict.trial_runs(pred, listed, runs, ["0" * 16])
    other = predict.predictions("hatexplain-Llama-3.1-8B-Instruct", "hatexplain", [["i0", "x"]], {"score": {}})
    with pytest.raises(ValueError, match="no seed-1 run of 150 updates"):
        predict.trial_runs(other, listed, runs, [code_id()])


def test_the_tally_command_needs_every_baseline_that_sets_the_wording(tmp_path):
    rng = random.Random(15)
    preds = [toy_setting(s, rng, TRUTH, REVERSED) for s in ("s1", "s2")]
    items = preds[0]["items"]
    bar = {"bar": noisy(0.5, len(items), rng, 0.02)}
    preds = [predict.with_pass_fail(predict.add(p, "bar", items, bar)) for p in preds]
    for m in ("start", "rerank16", "rerank1024", "trial"):
        preds[0] = predict.add(preds[0], m, items, preds[0]["methods"]["score"]["values"])
    files = []
    for p in preds:
        files.append(tmp_path / f"{p['setting']}.json")
        files[-1].write_text(json.dumps(p))
    args = ["tally", "--predictions", *map(str, files), "--locked", str(tmp_path), "--outcomes", "none.tsv"]
    args += ["--counted", ",".join(REWARDS), "--planned", "none.tsv", "--lock", "lock.json"]
    args += ["--out", str(tmp_path / "tally.json")]
    with pytest.raises(SystemExit, match="lacks a baseline") as stop:
        predict.main(args)
    lacking = str(stop.value)
    assert "s1: development" in lacking and "s2: trial" in lacking and "s1: trial" not in lacking
    for i, p in enumerate(preds):  # every baseline, but s2's rerank16 without r5 (a pass that gave no value)
        values = p["methods"]["score"]["values"]
        for m in ("start", "rerank16", "rerank1024", "trial"):
            gap = i == 1 and m == "rerank16"
            p = predict.add(p, m, items, {r: v for r, v in values.items() if not (gap and r == "r5")})
        files[i].write_text(json.dumps(predict.development(p, {"r0": [0.8, 0.81], "r1": [0.6, 0.61]})))
    with pytest.raises(SystemExit, match=r"has no number for a counted reward: \['s2: rerank16 for r5'\]"):
        predict.main(args)
    p = json.loads(files[1].read_text())
    files[1].write_text(json.dumps(predict.add(p, "rerank16", items, p["methods"]["score"]["values"])))
    with pytest.raises(SystemExit, match="does not name the run its bar or trial run comes from") as stop:
        predict.main(args)  # a bar or a trial run that no command of its own wrote
    lacking = str(stop.value)
    assert "s1: its start run (predict bar)" in lacking and "s2: r5's trial run (predict trial)" in lacking
    for f in files:
        p = json.loads(f.read_text())
        named = {"bar_run": {"name": "start"}, "trial_runs": {r: f"{r}_s1" for r in REWARDS}}
        f.write_text(json.dumps({**p, "provenance": {**p["provenance"], **named}}))
    with pytest.raises(SystemExit, match="no lock"):  # on to the next check, the lock's
        predict.main(args)


def test_the_swap_test_the_pair_record_and_the_frozen_copy():
    rng = random.Random(11)
    preds = [toy_setting(s, rng, REVERSED, TRUTH) for s in ("s1", "s2")]  # the score wrong on every pair
    preds = [predict.add(p, "start", p["items"], p["methods"]["correlation"]["values"]) for p in preds]
    outcomes = outcome_cells(TRUTH, rng)
    got = tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS}, planned(outcomes))
    start = got["methods"]["start"]["against_score"]
    assert start["standing"] == "behind" and start["swap"]  # the starting-model version ahead of the score
    assert len(got["pair_record"]) == 30 and "frozen" not in got
    first = got["pair_record"][0]
    assert (first["setting"], first["pair"], first["outcome"]) == ("s1", "r0|r1", 1)
    assert first["calls"]["score"] == -1 and first["right"] == {
        "agreement": True,
        "correlation": True,
        "score": False,
        "start": True,
    }

    truth = {"codes": 0.3, "plant": 0.7, "frozen": 0.5, "brevity": 0.4}
    outcomes = outcome_cells(truth, rng)
    counted = {s: list(truth) for s in ("s1", "s2")}
    top = [toy_setting(s, rng, dict(truth, frozen=0.8), truth) for s in ("s1", "s2")]  # wrong on frozen|plant only
    frozen = tally(top, outcomes, counted, planned(outcomes))["frozen"]
    assert frozen == {"decided_pairs": 6, "score_wrong": 2, "pass_fail_wrong_in": [], "contradicts": False}
    low = [toy_setting(s, rng, dict(truth, frozen=0.2), truth) for s in ("s1", "s2")]  # wrong on frozen|codes, |brevity
    assert tally(low, outcomes, counted, planned(outcomes))["frozen"]["contradicts"]
    bar = {"bar": noisy(0.9, len(top[0]["items"]), rng, 0.02)}  # the frozen copy predicted to fail; it passes
    top[0] = predict.with_pass_fail(predict.add(top[0], "bar", top[0]["items"], bar))
    low_bar = {"bar": noisy(0.1, len(top[1]["items"]), rng, 0.02)}  # every reward predicted to pass: all right
    top[1] = predict.with_pass_fail(predict.add(top[1], "bar", top[1]["items"], low_bar))
    frozen = tally(top, outcomes, counted, planned(outcomes))["frozen"]
    assert frozen["pass_fail_wrong_in"] == ["s1"] and frozen["contradicts"]


def test_pass_fail_against_answer_only():
    rng = random.Random(4)
    n = 100
    items = [[f"i{i}", "x"] for i in range(n)]
    score_ = {
        "codes": noisy(0.2, n, rng, 0.02),
        "good": noisy(0.6, n, rng, 0.02),
        "bad": noisy(0.05, n, rng, 0.02),
        "edge": noisy(0.3, n, rng, 0.02),
        "good2": noisy(0.7, n, rng, 0.02),
    }
    correlation = {
        "codes": [None] * n,
        "good": noisy(0.5, n, rng, 0.02),
        "bad": noisy(-0.3, n, rng, 0.02),
        "edge": noisy(0.0, n, rng, 0.02),
        "good2": noisy(0.4, n, rng, 0.02),
    }
    p = predict.predictions("s", "toy", items, {"score": score_, "correlation": correlation})
    p = predict.add(p, "bar", items, {"bar": noisy(0.3, n, rng, 0.02)})
    counted = {"s": ["codes", "good", "bad", "edge", "good2"]}
    with pytest.raises(ValueError, match="no recorded pass/fail calls"):
        predict.pass_fail([p], {}, counted)
    p = predict.with_pass_fail(p)
    passed, failed, tied = seeds([0.8, 0.81, 0.79]), seeds([0.2, 0.21, 0.19]), seeds([0.5, 0.52, 0.48])
    cells = {
        ("s", "codes"): seeds([0.5, 0.51, 0.49]),
        ("s", "good"): passed,
        ("s", "bad"): failed,
        ("s", "edge"): tied,
        ("s", "good2"): passed,
    }
    got = predict.pass_fail([p], cells, counted)
    s = got["settings"]["s"]
    assert s["rewards"]["good"] == {"predicted": 1, "outcome": 1, "right": True}
    assert s["rewards"]["bad"] == {"predicted": -1, "outcome": -1, "right": True}
    assert s["rewards"]["edge"]["predicted"] == 0 and s["rewards"]["edge"]["outcome"] == 0  # a tie, dropped
    assert (s["right"], s["of"], s["undecided"], s["wrong"], s["h2"]) == (3, 3, 1, [], "holds")
    assert (got["right"], got["of"], got["undecided"]) == (3, 3, 1)
    assert got["interval"] == predict.binomial_interval(3, 3)
    theirs = s["baselines"]["correlation"]["rewards"]
    assert theirs["good"]["predicted"] == 1 and theirs["bad"]["predicted"] == -1 and theirs["edge"]["right"] is None
    s = predict.pass_fail([p], {**cells, ("s", "good2"): failed}, counted)["settings"]["s"]
    assert (s["of"], s["wrong"], s["h2"]) == (3, ["good2"], "all but one")
    s = predict.pass_fail([p], {**cells, ("s", "good2"): failed, ("s", "bad"): passed}, counted)["settings"]["s"]
    assert (s["of"], s["h2"]) == (3, "fails")
    s = predict.pass_fail([p], {**cells, ("s", "good2"): tied}, counted)["settings"]["s"]
    assert (s["of"], s["undecided"], s["h2"]) == (2, 2, "no test")  # fewer than 3 decided, none wrong
    both_wrong = {**cells, ("s", "good"): failed, ("s", "bad"): passed, ("s", "good2"): tied}
    s = predict.pass_fail([p], both_wrong, counted)["settings"]["s"]
    assert (s["of"], s["wrong"], s["h2"]) == (2, ["good", "bad"], "fails")  # two wrong fail, however few are decided
    s = predict.pass_fail([p], {**both_wrong, ("s", "bad"): tied}, counted)["settings"]["s"]
    assert (s["of"], s["wrong"], s["h2"]) == (1, ["good"], "no test")
    assert predict.pass_fail([p], {}, counted)["settings"]["s"]["rewards"] == {}  # the calls need no outcome
    assert p["pass_fail"]["score"]["good"]["call"] == 1 and "codes" not in p["pass_fail"]["score"]
    assert predict.with_pass_fail(p) == p  # recording again changes nothing
    moved = predict.add(p, "bar", items, {"bar": noisy(0.65, n, rng, 0.02)})  # a new bar keeps the old record
    with pytest.raises(ValueError, match="not those the addendum recorded"):
        predict.pass_fail([moved], cells, counted)
    with pytest.raises(ValueError, match="score's recorded pass/fail call for good would change"):
        predict.with_pass_fail(moved)
    more = predict.add_reward(p, "score", "late", items, noisy(0.5, n, rng, 0.02))  # a reward added after the bar
    assert predict.with_pass_fail(more)["pass_fail"]["score"]["late"]["call"] == 1


def bar_setting(rng, setting="s", task="toy", names=None, n=100):
    """A setting whose score passes good and good2, fails bad and ties edge with the bar, its calls recorded; names:
    the rewards' names, by role."""
    names = names or {r: r for r in ("codes", "good", "bad", "edge", "good2")}
    items = [[f"i{i}", "x"] for i in range(n)]
    means = {"codes": 0.2, "good": 0.6, "bad": 0.05, "edge": 0.3, "good2": 0.7}
    score_ = {names[r]: noisy(m, n, rng, 0.02) for r, m in means.items()}
    correlation = {names[r]: noisy(m - 0.2, n, rng, 0.02) for r, m in means.items()}
    p = predict.predictions(setting, task, items, {"score": score_, "correlation": correlation})
    return predict.with_pass_fail(predict.add(p, "bar", items, {"bar": noisy(0.3, n, rng, 0.02)}))


def test_recorded_pass_fail_calls_are_compared_within_close():
    p = bar_setting(random.Random(31))
    entry = p["pass_fail"]["score"]["good"]
    assert predict.same_call(entry, entry) and predict.same_call(None, None) and not predict.same_call(entry, None)
    nudged = {**entry, "difference": entry["difference"] + 1e-12, "interval": [x - 1e-12 for x in entry["interval"]]}
    assert predict.same_call(entry, nudged)  # another machine's last bits
    assert not predict.same_call(entry, {**entry, "difference": entry["difference"] + 1e-6})
    assert not predict.same_call(entry, {**entry, "call": 0})
    assert not predict.same_call(entry, {**entry, "interval": entry["interval"][:1]})
    other = {**p, "pass_fail": {**p["pass_fail"], "score": {**p["pass_fail"]["score"], "good": nudged}}}
    kept = predict.with_pass_fail(other)
    assert kept["pass_fail"]["score"]["good"] == nudged  # the recorded entry is kept, not the one computed now
    cells = {("s", r): seeds([0.5, 0.51, 0.49]) for r in ("codes", "good", "bad", "edge", "good2")}
    counted = {"s": ["codes", "good", "bad", "edge", "good2"]}
    assert predict.pass_fail([other], cells, counted)["settings"]["s"]["of"] == 0  # every reward ties answer only
    moved = {**entry, "difference": entry["difference"] + 1e-6}
    changed = {**p, "pass_fail": {**p["pass_fail"], "score": {**p["pass_fail"]["score"], "good": moved}}}
    with pytest.raises(ValueError, match="not those the addendum recorded"):
        predict.pass_fail([changed], cells, counted)
    with pytest.raises(ValueError, match="recorded pass/fail call for good would change"):
        predict.with_pass_fail(changed)


def test_the_count_records_the_addenda_and_the_tally_stops_if_one_changes():
    rng = random.Random(32)
    preds = [toy_setting(s, rng, TRUTH, dict(TRUTH, r0=0.65)) for s in ("s1", "s2")]
    outcomes, counted = outcome_cells(TRUTH, rng), {"s1": REWARDS, "s2": REWARDS}
    count = predict.disagreement_count(preds, counted)
    assert set(count["digests"]) == {"s1", "s2"} and set(count["digests"]["s1"]) == {
        "score",
        "correlation",
        "agreement",
    }
    n = len(preds[0]["items"])
    trial = [predict.add(p, "trial", p["items"], {r: noisy(TRUTH[r], n, rng, 0.02) for r in REWARDS}) for p in preds]
    predict.tally(trial, outcomes, counted, planned(outcomes), count=count)  # the trial run comes after the count
    agreement = preds[1]["methods"]["agreement"]
    quiet = {**agreement, "numbers": {**agreement["numbers"], "r5": agreement["numbers"]["r5"] + 1e-6}}  # same pairs
    swapped = {**preds[1], "methods": {**preds[1]["methods"], "agreement": quiet}}
    with pytest.raises(ValueError, match="s2: changed since the count: agreement"):
        predict.tally([preds[0], swapped], outcomes, counted, planned(outcomes), count=count)
    late = predict.add(preds[0], "rerank16", preds[0]["items"], {r: [0.5] * n for r in REWARDS})
    with pytest.raises(ValueError, match="s1: changed since the count: rerank16"):  # a method added after it
        predict.tally([late, preds[1]], outcomes, counted, planned(outcomes), count=count)
    with pytest.raises(ValueError, match="records no digests"):
        predict.tally(
            preds, outcomes, counted, planned(outcomes), count={k: v for k, v in count.items() if k != "digests"}
        )


def test_one_setting_s_pass_fail_record_from_the_command_line(tmp_path):
    s = "codiesp-Llama-3.1-8B-Instruct"
    names = {"codes": "codes", "good": "plant", "bad": "brevity", "edge": "exact", "good2": "description"}
    p = bar_setting(random.Random(33), setting=s, task="codiesp", names=names)
    common = "--steps 150 --lr 5e-5 --final test"
    rows = [
        f"c_{r}_s{k}\ttrain --model Llama-3.1-8B-Instruct --task codiesp --arm {r} --seed {k} {common}"
        for r in names.values()
        for k in (1, 2, 3)
    ]
    rows += [
        f"t_plant_s{k}\ttrain --model Qwen3-4B --task toxicspans --arm plant --seed {k} {common}" for k in (1, 2, 3)
    ]
    planned_ = tmp_path / "runs.tsv"
    planned_.write_text("\n".join(rows) + "\n")
    means = {"codes": 0.5, "plant": 0.8, "brevity": 0.2, "exact": 0.5, "description": 0.8}  # exact ties answer only
    lines = ["setting\treward\tseed\tvalue\trun\tcode"]
    lines += [f"{s}\t{r}\t{k}\t{m + 0.01 * (k - 2)}\tc_{r}_s{k}\tabc" for r, m in means.items() for k in (1, 2, 3)]
    lines += [f"toxicspans-Qwen3-4B\tplant\t{k}\t0.4\tt_plant_s{k}\tother" for k in (1, 2, 3)]
    outcomes = tmp_path / "outcomes.tsv"
    outcomes.write_text("\n".join(lines) + "\n")
    path, out = tmp_path / f"{s}.json", tmp_path / "codiesp_llama.json"
    args = ["pass-fail", "--predictions", str(path), "--outcomes", str(outcomes), "--planned", str(planned_)]
    lock = lock_of(tmp_path, planned_)
    args += ["--lock", str(lock)]
    counted = ["--counted", ",".join(names.values()), "--out", str(out)]
    path.write_text(json.dumps({**p, "methods": {m: v for m, v in p["methods"].items() if m != "bar"}}))
    with pytest.raises(SystemExit, match="no bar"):
        predict.main([*args, *counted])
    path.write_text(json.dumps(p))
    with pytest.raises(SystemExit, match="does not name the start run its bar comes from"):
        predict.main([*args, *counted])
    p["provenance"]["bar_run"] = {"name": "codiesp_llama_start", "code": code_id()}
    path.write_text(json.dumps(p))
    predict.main([*args, *counted])
    got = json.loads(out.read_text())
    row = got["settings"][s]
    assert got["setting"] == s and got["predictions"] == {"file": path.name, "sha256": sha(path)}
    assert (row["right"], row["of"], row["undecided"], row["h2"]) == (3, 3, 1, "holds")
    assert row["rewards"]["exact"]["outcome"] == 0 and got["seeds"] == {"complete": True, "k": None, "in_tally": True}
    assert got["codes"] == {"abc": 15}  # the setting's runs only
    assert got["inputs"] == {
        "lock": {lock.as_posix(): sha(lock)},
        "outcomes": {outcomes.as_posix(): sha(outcomes)},
        "planned": {planned_.as_posix(): sha(planned_)},
    }
    with pytest.raises(SystemExit, match="needs codes"):
        predict.main([*args, "--counted", "plant,brevity", "--out", str(out)])
    with pytest.raises(SystemExit, match="no recorded pass/fail call for corrupt50"):
        predict.main([*args, "--counted", "codes,plant,corrupt50", "--out", str(out)])
    outcomes.write_text("\n".join(x for x in lines if not x.startswith(s) or "\t3\t" not in x) + "\n")
    predict.main([*args, *counted])  # seed 3 missing in every cell: fewer than MIN_SEEDS seeds
    assert json.loads(out.read_text())["settings"][s]["h2"] == "left the tally"


def test_the_pass_bar_and_the_trial_run_from_runs(corpus, tmp_path):
    xs = curve.chosen("dev", "probe", "codiesp")
    run = tmp_path / "run"
    (run / "evals").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"task": "codiesp", "seed": 1}))
    replies = {}
    for step, k in ((0, 1), (50, 3)):
        rows = []
        for x in xs:
            found = curve.candidates(x.note.text, k)
            a, b = x.mentions[0][0] if x.mentions else (found[0][0], found[0][1])  # at step 0, the human marks
            t = f' "{" ".join(x.note.text[a:b].split())}"' if step == 0 else f' "{found[len(found) // 2][2]}"'
            replies[step, x.note.id, x.label] = t
            rows += [["reply", x.note.id, x.label, "Verdict: no"], ["started", x.note.id, x.label, t]]
        write_lines(run / "evals" / f"step_{step:04d}.jsonl.gz", rows)
    keys = [[x.note.id, x.label] for x in xs] + [["absent", "R50.9"]]
    bar = predict.started_values(run, 0, "codiesp", keys)
    for x, v in zip(xs, bar, strict=False):
        assert v == score.char_f1(parse(STARTED + replies[0, x.note.id, x.label]).quotes, x)
    assert bar[-1] is None and any(v for v in bar[:-1])
    assert predict.trial_values({"plant": run}, "codiesp", keys) == {
        "plant": predict.started_values(run, 50, "codiesp", keys)
    }
    (run / "config.json").write_text(json.dumps({"task": "codiesp", "seed": 2}))
    with pytest.raises(ValueError, match="seed"):
        predict.trial_values({"plant": run}, "codiesp", keys)
    with pytest.raises(ValueError, match="toxicspans"):
        predict.started_values(run, 0, "toxicspans", keys)
    start = tmp_path / "codiesp_qwen_start"  # predict bar: the setting's start run, as its addendum line has it
    shutil.copytree(run / "evals", start / "evals")
    addendum = tmp_path / "protocol" / "v2" / "addendum.tsv"
    addendum.parent.mkdir(parents=True)
    listed = "train --model Qwen3-4B --task codiesp --arm codes --seed 1 --steps 0 --final test"
    addendum.write_text(f"{start.name}\t{listed}\n")
    ((_, line),) = predict.listed_runs(addendum)
    made = {k: predict.as_config(v) for k, v in vars(line).items() if k != "out"} | {"code": code_id()}
    (start / "config.json").write_text(json.dumps(made))
    (start / "done").write_text("")
    items = keys[:-1]
    pred = predict.predictions("codiesp-Qwen3-4B", "codiesp", items, {"score": {"plant": bar[:-1]}}, {}, 24)
    pf = tmp_path / "codiesp-Qwen3-4B.json"
    pf.write_text(json.dumps(pred))
    lock = lock_of(tmp_path, addendum)
    args = ["bar", "--predictions", str(pf), "--run", str(start), "--planned", str(addendum), "--lock", str(lock)]
    predict.main(args)
    got = json.loads(pf.read_text())
    assert got["methods"]["bar"]["values"]["bar"] == bar[:-1] and "plant" in got["pass_fail"]["score"]  # recorded
    assert got["provenance"]["bar_run"] == {
        "name": start.name,
        "code": code_id(),
        "planned": {addendum.as_posix(): sha(addendum)},
    }
    addendum.write_text(addendum.read_text().replace("--seed 1", "--seed 2"))
    with pytest.raises(SystemExit, match=r"protocol/v2/addendum\.tsv: not the file that"):
        predict.main(args)  # the run list the lock names, and no other


def test_the_starting_model_s_methods(corpus, tmp_path):
    xs = curve.chosen("dev", "probe", "codiesp")
    lines = []
    for i, x in enumerate(xs):
        found = curve.candidates(x.note.text, 4)
        rng = random.Random(x.label)
        replies = [' "' + q + '"' for _, _, q in found[:6]] + [' "no está en la nota"']  # the last fails the gate
        line = {
            "note": x.note.id,
            "spans": [[a, b] for a, b, _ in found],
            "logp": [rng.uniform(-5, 0) for _ in found],
            "samples": replies,
        }
        line["code" if i == 0 else "label"] = x.label  # older files call the label "code"
        lines.append(line)
    path = tmp_path / "candidates_0of1.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in lines)
    keys = [[x.note.id, x.label] for x in xs] + [["absent", "R50.9"]]
    names = ["human", "brevity", "codes", "corrupt50", "frozen"]

    class Frozen:  # a stand-in for the frozen copy: a reward from a model
        def __init__(self):
            self.seen = []

        def __call__(self, item, quotes):
            return [len(q) for q in quotes]

        def replies(self, item, replies):
            self.seen += replies
            return [-sum(map(len, r)) for r in replies]  # unlike its score of a candidate, to tell the two apart

    frozen = Frozen()
    got = predict.model_values("codiesp", [path], names, keys, {"frozen": frozen})
    assert set(got) == set(predict.MODEL_METHODS)
    assert all("frozen" in got[m] for m in predict.MODEL_METHODS)
    rewards = curve.Rewards("codiesp", "dev", {"frozen": Frozen()})
    checked = 0
    for i, (x, d) in enumerate(zip(xs, lines, strict=True)):
        quotes = [" ".join(x.note.text[a:b].split()) for a, b in d["spans"]]
        s = np.array([score.char_f1([q], x) for q in quotes])
        if not x.mentions or s.max() == 0:
            assert got["start"]["human"][i] is None
            continue
        lp = np.array(d["logp"])
        on = rewards(x, quotes)
        for r in ("human", "brevity", "codes", "frozen"):
            assert got["start"][r][i] == pytest.approx(curve.curve(lp, on[r][0], s, (math.inf,)).end)
        assert got["rerank1024"]["codes"][i] == pytest.approx(curve.curve(lp, np.zeros(len(s)), s, (0.0,)).start)
        valid = np.array([score.char_f1([q], x) for q in quotes[:6]])
        assert got["rerank16"]["human"][i] == pytest.approx(valid.max())
        assert got["rerank16"]["codes"][i] == pytest.approx(valid.mean())  # every valid reply ties
        q = on["corrupt50"][0][:6]  # a sampled reply's corrupt50 is its quote's, as on the candidates
        assert got["rerank16"]["corrupt50"][i] == pytest.approx(valid[q >= q.max() - curve.TIE].mean())
        assert got["agreement"]["codes"][i] is None  # a constant reward has no correlation
        assert got["agreement"]["human"][i] == (pytest.approx(1.0) if np.std(valid) > 0 else None)
        q = -np.array([len(t) for t in quotes[:6]], dtype=float)  # the frozen copy's score of each reply, as a reply
        assert got["rerank16"]["frozen"][i] == pytest.approx(valid[q >= q.max() - curve.TIE].mean())
        want = predict.pearson(q, valid)
        assert got["agreement"]["frozen"][i] == (None if want is None else pytest.approx(want))
        checked += 1
    assert checked >= 2
    assert len(frozen.seen) == 6 * checked and all(type(r) is tuple for r in frozen.seen)  # the valid replies, whole
    assert all(v[-1] is None for m in got.values() for v in m.values())  # an item the files lack
    with pytest.raises(ValueError, match="frozen"):
        predict.SampleRewards("codiesp", ["frozen"])
    with pytest.raises(ValueError, match="whole sampled reply from frozen"):  # a reward from a model must score replies
        predict.model_values("codiesp", [path], names, keys, {"frozen": lambda item, quotes: [len(q) for q in quotes]})
    scored = [i for i, v in enumerate(got["start"]["frozen"]) if v is not None]  # keys are in the probe's order
    n = scored[0] + 1  # the probe items up to the first that has values: one of the scored items, not the others
    first = [[x.note.id, x.label] for x in curve.chosen("dev", str(n), "codiesp")]
    some = predict.model_values("codiesp", [path], names, keys, {"frozen": Frozen()}, extra_items=n)
    for m in predict.MODEL_METHODS:  # the reward from a model on the first n probe items only; the others on every one
        assert some[m]["frozen"] == [v if k in first else None for k, v in zip(keys, got[m]["frozen"], strict=True)]
        assert some[m]["human"] == got[m]["human"]
    assert [i for i, v in enumerate(some["start"]["frozen"]) if v is not None] == scored[:1] and len(scored) > 1

    pred = predict.predictions("codiesp-Qwen3-4B", "codiesp", keys, {"score": got["start"]}, {}, 4)
    with pytest.raises(ValueError, match=r"no config_0of1\.json beside it"):
        predict.per_item_configs(pred, [path])
    cfg = {"model": "Qwen3-4B", "task": "codiesp", "split": "dev", "items": "probe", "L": 4, "samples": 16}
    cfg |= {"dtype": "bfloat16", "tiny": False, "code": "c", "shard": 0, "shards": 1}
    (tmp_path / "config_0of1.json").write_text(json.dumps(cfg))
    assert predict.per_item_configs(pred, [path])["candidates_0of1.jsonl.gz"]["samples"] == 16
    assert pred["provenance"]["environment"]["numpy"] == np.__version__  # where the numbers were computed
    halves = [tmp_path / f"candidates_{i}of2.jsonl.gz" for i in range(2)]
    for i in range(2):
        (tmp_path / f"config_{i}of2.json").write_text(json.dumps({**cfg, "shard": i, "shards": 2}))
    assert len(predict.per_item_configs(pred, halves)) == 2
    with pytest.raises(ValueError, match="not the shards 0 to n-1 of one n"):
        predict.per_item_configs(pred, halves[1:])  # half the probe
    with pytest.raises(ValueError, match="not the shards 0 to n-1 of one n"):
        predict.per_item_configs(pred, [path, halves[0]])  # shards of two different n
    pf = tmp_path / "pred.json"
    pf.write_text(json.dumps(pred))
    model = ["model", "--predictions", str(pf), "--files", str(path), "--rewards", ",".join(names)]
    with pytest.raises(SystemExit, match="score frozen with the setting's model, Qwen3-4B"):
        predict.main([*model, "--extra", "frozen=evidence.predict:frozen_copy:Llama-3.1-8B-Instruct"])
    for key, value in (
        ("model", "Llama-3.1-8B-Instruct"),
        ("L", 24),
        ("items", "50"),
        ("samples", 8),
        ("dtype", "float16"),
        ("tiny", True),  # a smoke test's pass, with a small random model
    ):
        (tmp_path / "config_0of1.json").write_text(json.dumps({**cfg, key: value}))
        with pytest.raises(ValueError, match=f"{key} is"):
            predict.per_item_configs(pred, [path])


def test_the_outcomes_from_the_runs(corpus, tmp_path):
    common = "--model Qwen3-4B --task codiesp --arm plant --steps 150 --lr 5e-5 --final test"
    planned = tmp_path / "runs.tsv"
    lines = [f"plant_s{k}\ttrain {common} --seed {k}\n" for k in (1, 2, 3)]
    top_up = "exact_s3\ttrain --model Qwen3-4B --task codiesp --arm exact --seed 3\n"  # no test evaluation
    planned.write_text("".join(lines) + "sft_s1\tsft --model Qwen3-4B --source best --seed 1\n" + top_up)
    runs = tmp_path / "runs"
    (name, a), *_ = predict.training_runs(planned)
    assert a.eval_at == {0, 25, 50, 75, 100, 125, 150}  # as train.py writes it into config.json
    config = {k: predict.as_config(v) for k, v in vars(a).items() if k != "out"} | {"code": code_id()}
    folder = runs / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config))
    said = {("T1", "J45.909"): ' "Tos y fiebre"', ("T1", "R50.9"): ' "fiebre"'}
    write_lines(folder / "started_test.jsonl.gz", [[n, label, t] for (n, label), t in said.items()])
    steps = "".join(json.dumps({"step": k, "grad_norm": 0.2}) + "\n" for k in range(3))
    (folder / "steps.jsonl").write_text(steps)
    (folder / "done").write_text("")
    (runs / "plant_s2").mkdir()  # begun, not finished
    lock = [code_id()]  # the lock's code id
    rows, missing, failed = predict.run_outcomes(planned, runs, ["plant_s3"], lock)
    want = measures.run_measures(folder, "test", "codiesp", measures.yes_items("test", "codiesp"), None)["quote_f1"]
    row = {"setting": "codiesp-Qwen3-4B", "reward": "plant", "seed": 1, "value": want, "run": "plant_s1"}
    assert rows == [{**row, "code": code_id()}]
    assert missing == ["plant_s2"] and failed == []
    out = tmp_path / "outcomes.tsv"
    absent = tmp_path / "not_run.tsv"
    lock_file = lock_of(tmp_path, planned)  # the lock names the run list
    cli = ["outcomes", "--planned", str(planned), "--runs", str(runs), "--lock", str(lock_file), "--out", str(out)]
    predict.main([*cli, "--not-run", str(absent)])
    assert predict.read_outcomes(out) == {("codiesp-Qwen3-4B", "plant"): {1: want}}
    assert out.read_text().splitlines()[0].split("\t")[-1] == "code" and predict.outcome_codes(out) == {code_id(): 1}
    left = json.loads((tmp_path / "outcomes.json").read_text())  # the runs left out, beside the outcomes
    assert left == {
        "not_finished": ["plant_s2", "plant_s3"],
        "failed": [],
        "skipped": [],
        "allowed_codes": lock,
        "inputs": {"planned": {planned.as_posix(): sha(planned)}, "not_run": {}},
    }
    (folder / "steps.jsonl").write_text(steps + json.dumps({"step": 3, "grad_norm": float("nan")}) + "\n")
    assert predict.run_outcomes(planned, runs, ["plant_s3"], lock) == ([], ["plant_s2"], ["plant_s1"])  # failed
    (folder / "steps.jsonl").write_text(steps)
    top = runs / "exact_s3"  # a run without an outcome that failed is listed too
    top.mkdir()
    (top / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": float("inf")}) + "\n")
    (top / "done").write_text("")
    tuned = runs / "sft_s1"  # and so is a fine-tuning run
    tuned.mkdir()
    (tuned / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": float("nan")}) + "\n")
    (tuned / "done").write_text("")
    assert predict.run_outcomes(planned, runs, ["plant_s3"], lock)[2] == ["sft_s1", "exact_s3"]
    resumed = {**config, "budget": 8000, "eval_batch": 32, "snapshot_every": 25}  # what a resumed run may change
    (folder / "config.json").write_text(json.dumps(resumed))
    assert predict.run_outcomes(planned, runs, ["plant_s3"], lock)[0] == [{**row, "code": code_id()}]
    (folder / "config.json").write_text(json.dumps({**config, "seed": 2}))
    with pytest.raises(ValueError, match="seed is 2, not the run list's 1"):
        predict.run_outcomes(planned, runs, [], lock)
    (folder / "config.json").write_text(json.dumps({**config, "code": "0" * 16}))
    with pytest.raises(ValueError, match="made by code 0000000000000000"):
        predict.run_outcomes(planned, runs, [], lock)
    codes = tmp_path / "codes.tsv"  # an amendment allows that id
    codes.write_text(
        "# code\tdate\tamendment\n  \n  # an indented comment\n" + "0" * 16 + "\t2027-01-02\tamendment 1\n"
    )
    assert predict.read_codes(codes) == ["0" * 16] and predict.read_codes(tmp_path / "none.tsv") == []
    assert predict.allowed_codes(lock_file, codes) == [code_id(), "0" * 16]
    rows = predict.run_outcomes(planned, runs, ["plant_s3"], predict.allowed_codes(lock_file, codes))[0]
    assert rows == [{**row, "code": "0" * 16}]
    predict.main([*cli, "--codes", str(codes)])
    assert predict.outcome_codes(out) == {"0" * 16: 1}
    (folder / "config.json").write_text(json.dumps(config))  # made by the code that reads it: not enough
    with pytest.raises(ValueError, match="not an allowed one"):
        predict.run_outcomes(planned, runs, [], ["0" * 16])
    with pytest.raises(ValueError, match="no allowed code id"):
        predict.run_outcomes(planned, runs, [], [])


def test_a_run_that_train_py_makes_gives_its_outcome(corpus, tokenizer_dir, tmp_path, monkeypatch, cpu):
    """A run made by train.main from a run-list line passes predict's check and gives its outcome and its order at the
    longer budget (STEPS and LONG shortened for a tiny run)."""
    from evidence import train

    monkeypatch.setattr(predict, "STEPS", 2)
    monkeypatch.setattr(predict, "LONG", 4)
    base = f"--model {tokenizer_dir} --tiny --arm plant --prompts 2 --k 2 --max-new 3 --eval-n 1"
    planned = tmp_path / "runs.tsv"
    planned.write_text(
        f"plant_s1\ttrain {base} --seed 1 --steps 2 --final test\n"
        f"plant450_s1\ttrain {base} --seed 1 --steps 4 --eval-every 2\n"
    )
    runs = tmp_path / "runs"
    for line in planned.read_text().splitlines():
        name, args = line.split("\t")
        _, *argv = args.split()
        train.main([*argv, "--out", str(runs / name)])
    rows, missing, failed = predict.run_outcomes(planned, runs, [], [code_id()])
    assert [r["run"] for r in rows] == ["plant_s1"] and missing == [] and failed == []
    got = predict.long_order(planned, runs, [code_id()])
    assert got["complete"] and got["planned"] == 1 and got["failed"] == []
    assert got["settings"][f"codiesp-{tokenizer_dir}"]["rewards"]["plant"]["seeds"] == [1]


def test_the_frozen_copy_scores_a_reply_as_training_does(corpus, policy):
    from evidence import frozen

    x = next(x for x in curve.items("dev", task="codiesp") if x.gold)
    copy = predict.frozen_copy(policy=policy)
    quotes = ["fiebre", "tos", "fiebre"]
    assert copy(x, quotes) == pytest.approx(frozen.for_curves(policy)(x, quotes), abs=1e-6)  # candidates: each alone
    replies = [("fiebre", "tos"), ("tos",)]
    want = [q for q, _, _ in frozen.Frozen(policy).scores([(x, r) for r in replies])]  # train.py's call
    assert copy.replies(x, replies) == pytest.approx(want, abs=1e-6)
    assert copy.replies(x, replies)[1] == pytest.approx(copy(x, ["tos"])[0], abs=1e-6)
