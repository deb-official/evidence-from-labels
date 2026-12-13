import gzip
import json
import math
import random

import numpy as np
import pytest

from evidence import code_id, curve, predict, score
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
    p = predict.predictions("toy", "codiesp", items, methods, digests, 24)
    assert p["task"] == "codiesp" and p["L"] == 24 and p["provenance"]["code"] == code_id()
    assert p["methods"]["score"]["pairs"]["plant|codes"]["call"] == 1
    assert p["methods"]["correlation"]["pairs"]["plant|codes"]["call"] is None
    out = tmp_path / "pred.json"
    args = ["--setting", "toy", "--task", "codiesp", "--summaries", str(tmp_path), "--L", "24"]
    predict.main(["calls", *args, "--rewards", "plant,codes", "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(json.dumps(p))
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
        "toy", "toy", items, {"score": {"a": noisy(0.5, 60, rng), "b": noisy(0.45, 60, rng)}}, {}, 24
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
    assert "frozen_L24.json" in both["provenance"]["summaries"]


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
    score_ = {r: noisy(truth[r], n, rng, 0.02) for r in REWARDS}
    base = {r: noisy(baseline_order[r], n, rng, 0.02) for r in REWARDS}
    items = [[f"i{i}", "x"] for i in range(n)]
    return predict.predictions(name, task, items, {"score": score_, "correlation": base, "agreement": base})


def outcome_cells(truth, rng, k=5, sd=0.005, settings=("s1", "s2")):
    return {(s, r): seeds(noisy(truth[r], k, rng, sd)) for s in settings for r in REWARDS}


def test_the_tally_counts_disagreement_pairs_and_promotes(tmp_path):
    rng = random.Random(2)
    preds = [toy_setting("s1", rng, TRUTH, REVERSED), toy_setting("s2", rng, TRUTH, REVERSED)]
    outcomes = outcome_cells(TRUTH, rng)
    got = predict.tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS})
    assert got["pairs"] == 30 and got["dropped"] == 0 and got["cells_left_out"] == {}
    assert got["methods"]["score"]["right"] == 30
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 30 and vs["score_right"] == 30 and vs["method_right"] == 0
    assert vs["interval"][0] > 0 and vs["sign_p"] < 1e-8 and vs["standing"] == "ahead" and vs["promoted"]
    assert got["promoted"]
    assert vs["leave_one_out"] == dict.fromkeys(REWARDS, "ahead") and vs["mark_free"]["pairs"] == 30
    assert got["tau"]["s1"]["score"] == {"tau": 1.0, "n": 6} and got["tau"]["s1"]["correlation"]["tau"] == -1.0
    assert got["top1_regret"]["s1"]["score"] == 0.0 and got["top1_regret"]["s1"]["correlation"] > 0.4
    assert got["orders_differ"] == {"s1|s2": {"opposite": [], "differ": False}}
    rows = [(s, r, seed, v) for (s, r), cell in outcomes.items() for seed, v in cell.items()]
    path = tmp_path / "outcomes.tsv"
    path.write_text("setting\treward\tseed\tvalue\n" + "".join(f"{s}\t{r}\t{k}\t{v}\n" for s, r, k, v in rows))
    assert predict.read_outcomes(path) == outcomes
    path.write_text(path.read_text() + f"s1\tr0\t1\t{outcomes['s1', 'r0'][1]}\n")
    with pytest.raises(ValueError, match="two values"):
        predict.read_outcomes(path)


def test_too_few_disagreement_pairs_do_not_promote():
    rng = random.Random(3)
    one_swap = dict(TRUTH, r0=0.65)  # the baseline puts r0 below r1: wrong on 1 pair per setting
    preds = [toy_setting("s1", rng, TRUTH, one_swap), toy_setting("s2", rng, TRUTH, one_swap)]
    got = predict.tally(preds, outcome_cells(TRUTH, rng), {"s1": REWARDS, "s2": REWARDS})
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 2 and vs["score_right"] == 2 and not vs["promoted"]
    assert vs["standing"] == "level" and not got["promoted"]


def test_the_tally_takes_the_bar_missing_pairs_and_short_cells():
    rng = random.Random(6)
    preds = [toy_setting("s1", rng, TRUTH, REVERSED), toy_setting("s2", rng, TRUTH, REVERSED)]
    items = preds[0]["items"]
    preds = [predict.add(p, "bar", items, {"bar": noisy(0.5, len(items), rng, 0.02)}) for p in preds]
    agreement = preds[0]["methods"]["agreement"]["values"]
    preds[0] = predict.add(preds[0], "agreement", items, {r: agreement[r] for r in REWARDS[:-1]})  # no r5
    outcomes = outcome_cells(TRUTH, rng)
    outcomes["s2", "r4"] = {1: 0.4, 2: 0.41}  # two finished seeds: the cell leaves the tally
    got = predict.tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS})
    assert "bar" not in got["methods"] and got["cells_left_out"] == {"s2/r4": 2}
    assert got["pairs"] == 15 + 10  # s2 loses its 5 pairs with r4
    pairs = got["methods"]["agreement"]["against_score"]["disagreement_pairs"]
    assert len(pairs) == 25 - 5 and not any(p.startswith("s1:") and "r5" in p for p in pairs)  # no call there
    assert set(got["pass_fail"]["settings"]) == {"s1", "s2"}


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
    got = predict.tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS})
    assert got["dropped"] == got["pairs"] == 30  # with seed 1, every pair is an outcome tie
    trial = got["methods"]["trial"]["against_score"]
    assert trial["pairs"] == 30 and trial["score_right"] == 30 and trial["method_right"] == 0
    assert got["methods"]["correlation"]["against_score"]["pairs"] == 0


def test_the_development_order_is_held_in_every_draw():
    rng = random.Random(8)
    preds = [toy_setting(s, rng, TRUTH, TRUTH) for s in ("s1", "s2")]
    cells = {r: noisy(TRUTH[r], 2, rng, 0.001) for r in ("r0", "r1", "r2")}
    cells["r0"] = [0.65, 0.651]  # development put r0 below r1
    preds = [predict.development(p, cells) for p in preds]
    dev = preds[0]["methods"]["development"]
    assert dev["fixed"] and dev["values"] is None and dev["pairs"]["r0|r1"]["call"] == -1
    got = predict.tally(preds, outcome_cells(TRUTH, rng), {"s1": REWARDS, "s2": REWARDS})
    vs = got["methods"]["development"]["against_score"]
    assert vs["disagreement_pairs"] == ["s1:r0|r1", "s2:r0|r1"]  # it makes no call on rewards it did not train
    assert vs["score_right"] == 2 and vs["interval"] == [2.0, 2.0]  # its calls are held in every draw


def test_pass_fail_against_answer_only():
    rng = random.Random(4)
    n = 100
    items = [[f"i{i}", "x"] for i in range(n)]
    score_ = {
        "codes": noisy(0.2, n, rng, 0.02),
        "good": noisy(0.6, n, rng, 0.02),
        "bad": noisy(0.05, n, rng, 0.02),
        "edge": noisy(0.3, n, rng, 0.02),
    }
    correlation = {
        "codes": [None] * n,
        "good": noisy(0.5, n, rng, 0.02),
        "bad": noisy(-0.3, n, rng, 0.02),
        "edge": noisy(0.0, n, rng, 0.02),
    }
    p = predict.predictions("s", "toy", items, {"score": score_, "correlation": correlation})
    p = predict.add(p, "bar", items, {"bar": noisy(0.3, n, rng, 0.02)})
    outcomes = {
        ("s", "codes"): seeds([0.5, 0.51, 0.49]),
        ("s", "good"): seeds([0.8, 0.81, 0.79]),
        ("s", "bad"): seeds([0.2, 0.21, 0.19]),
        ("s", "edge"): seeds([0.5, 0.52, 0.48]),
    }
    got = predict.pass_fail([p], outcomes, {"s": ["codes", "good", "bad", "edge"]})
    s = got["settings"]["s"]
    assert s["rewards"]["good"] == {"predicted": 1, "outcome": 1, "right": True}
    assert s["rewards"]["bad"] == {"predicted": -1, "outcome": -1, "right": True}
    assert s["rewards"]["edge"]["predicted"] == 0 and s["rewards"]["edge"]["outcome"] == 0  # a tie, dropped
    assert (s["right"], s["of"], s["undecided"], s["h2"]) == (2, 2, 1, "holds")
    assert (got["right"], got["of"]) == (2, 2) and got["interval"] == predict.binomial_interval(2, 2)
    theirs = s["baselines"]["correlation"]["rewards"]
    assert theirs["good"]["predicted"] == 1 and theirs["bad"]["predicted"] == -1 and theirs["edge"]["right"] is None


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

    def frozen(item, quotes):  # a stand-in for the frozen copy: a reward from a model
        return [len(q) for q in quotes]

    got = predict.model_values("codiesp", [path], names, keys, {"frozen": frozen})
    assert set(got) == set(predict.MODEL_METHODS)
    assert "frozen" in got["start"] and "frozen" not in got["rerank16"] and "frozen" not in got["agreement"]
    rewards = curve.Rewards("codiesp", "dev", {"frozen": frozen})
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
        checked += 1
    assert checked >= 2
    assert all(v[-1] is None for m in got.values() for v in m.values())  # an item the files lack
    with pytest.raises(ValueError, match="frozen"):
        predict.SampleRewards("codiesp", ["frozen"])
