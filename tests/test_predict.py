import gzip
import json
import math
import random

import numpy as np
import pytest

from evidence import curve, predict, score


def noisy(mean: float, n: int, rng: random.Random, sd: float = 0.1) -> list[float]:
    return [mean + rng.gauss(0, sd) for _ in range(n)]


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


def test_the_difference_reads_only_items_with_both_values():
    a = [1.0] * 40 + [None] * 10
    b = [0.5] * 30 + [9.0] * 20  # its last 10 values meet no value of a
    assert predict.difference(a, b) == pytest.approx((30 * 0.5 + 10 * -8.0) / 40)


def summary(reward, rows):
    return {
        "reward": reward,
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
    items, methods = predict.from_summaries(tmp_path, 24, ["plant", "codes"])
    assert items == [[n, "x"] for n in notes[:-1]]  # the items that both have
    assert methods["correlation"]["codes"] == [None] * 59  # it never varies: no correlation
    assert methods["correlation"]["plant"] == [0.5] * 59
    p = predict.predictions("toy", items, methods)
    assert p["methods"]["score"]["pairs"]["plant|codes"]["call"] == 1
    assert p["methods"]["correlation"]["pairs"]["plant|codes"]["call"] is None
    out = tmp_path / "pred.json"
    predict.main(
        [
            "calls",
            "--setting",
            "toy",
            "--summaries",
            str(tmp_path),
            "--L",
            "24",
            "--rewards",
            "plant,codes",
            "--out",
            str(out),
        ]
    )
    assert json.loads(out.read_text()) == json.loads(json.dumps(p))


def test_adding_a_method_needs_the_same_items():
    items = [[f"n{i}", "x"] for i in range(40)]
    p = predict.predictions("toy", items, {"score": {"a": [0.5] * 40, "b": [0.4] * 40}})
    got = predict.add(p, "agreement", items, {"a": [0.1] * 40, "b": [0.3] * 40})
    assert got["methods"]["agreement"]["pairs"]["a|b"]["call"] == -1 and "agreement" not in p["methods"]
    with pytest.raises(ValueError, match="items"):
        predict.add(p, "agreement", items[:-1], {"a": [0.1] * 39, "b": [0.3] * 39})


def test_outcome_ties_and_kendall():
    assert predict.outcome([0.70, 0.72, 0.71], [0.50, 0.52, 0.51]) == 1
    assert predict.outcome([0.70, 0.75, 0.65], [0.69, 0.74, 0.66]) == 0  # under two standard errors apart
    assert predict.kendall_tau_b([1, 2, 3], [10, 20, 30]) == 1.0
    assert predict.kendall_tau_b([1, 2, 3], [30, 20, 10]) == -1.0
    assert predict.kendall_tau_b([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / np.sqrt(2 * 3))


REWARDS = ["r0", "r1", "r2", "r3", "r4", "r5"]


def toy_setting(name, rng, truth, baseline_order, n=80):
    """Predictions where the score's numbers follow the truth and the baseline's follow its own order."""
    score = {r: noisy(truth[r], n, rng, 0.02) for r in REWARDS}
    base = {r: noisy(baseline_order[r], n, rng, 0.02) for r in REWARDS}
    items = [[f"{name}{i}", "x"] for i in range(n)]
    return predict.predictions(name, items, {"score": score, "correlation": base, "agreement": base})


def test_the_tally_counts_disagreement_pairs_and_promotes(tmp_path):
    rng = random.Random(2)
    truth = dict(zip(REWARDS, [0.8, 0.7, 0.6, 0.5, 0.4, 0.3], strict=True))
    reversed_ = dict(zip(REWARDS, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8], strict=True))  # wrong on all 15 pairs
    preds = [toy_setting("s1", rng, truth, reversed_), toy_setting("s2", rng, truth, reversed_)]
    outcomes = {(s, r): noisy(truth[r], 5, rng, 0.005) for s in ("s1", "s2") for r in REWARDS}
    got = predict.tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS})
    assert got["pairs"] == 30 and got["dropped"] == 0
    assert got["methods"]["score"]["right"] == 30
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 30 and vs["score_right"] == 30 and vs["method_right"] == 0
    assert vs["interval"][0] > 0 and vs["promoted"] and got["promoted"]
    assert got["tau"]["s1"]["score"] == 1.0 and got["tau"]["s1"]["correlation"] == -1.0
    rows = [
        {"setting": s, "reward": r, "seed": i, "value": v} for (s, r), vs in outcomes.items() for i, v in enumerate(vs)
    ]
    path = tmp_path / "outcomes.tsv"
    path.write_text(
        "setting\treward\tseed\tvalue\n"
        + "".join(f"{x['setting']}\t{x['reward']}\t{x['seed']}\t{x['value']}\n" for x in rows)
    )
    assert predict.read_outcomes(path) == outcomes


def test_too_few_disagreement_pairs_do_not_promote():
    rng = random.Random(3)
    truth = dict(zip(REWARDS, [0.8, 0.7, 0.6, 0.5, 0.4, 0.3], strict=True))
    one_swap = dict(truth, r0=0.65)  # the baseline puts r0 below r1: wrong on 1 pair per setting
    preds = [toy_setting("s1", rng, truth, one_swap), toy_setting("s2", rng, truth, one_swap)]
    outcomes = {(s, r): noisy(truth[r], 5, rng, 0.005) for s in ("s1", "s2") for r in REWARDS}
    got = predict.tally(preds, outcomes, {"s1": REWARDS, "s2": REWARDS})
    vs = got["methods"]["correlation"]["against_score"]
    assert len(vs["disagreement_pairs"]) == 2 and vs["score_right"] == 2 and not vs["promoted"]
    assert not got["promoted"]


def test_pass_fail_against_answer_only():
    rng = random.Random(4)
    n = 100
    items = [[f"i{i}", "x"] for i in range(n)]
    score = {
        "codes": noisy(0.2, n, rng, 0.02),
        "good": noisy(0.6, n, rng, 0.02),
        "bad": noisy(0.05, n, rng, 0.02),
        "edge": noisy(0.3, n, rng, 0.02),
    }
    p = predict.predictions("s", items, {"score": score})
    p = predict.add(p, "bar", items, {"bar": noisy(0.3, n, rng, 0.02)})
    outcomes = {
        ("s", "codes"): [0.5, 0.51, 0.49],
        ("s", "good"): [0.8, 0.81, 0.79],
        ("s", "bad"): [0.2, 0.21, 0.19],
        ("s", "edge"): [0.5, 0.52, 0.48],
    }
    got = predict.pass_fail([p], outcomes, {"s": ["codes", "good", "bad", "edge"]})["s"]
    assert got["rewards"]["good"] == {"predicted": 1, "outcome": 1, "right": True}
    assert got["rewards"]["bad"] == {"predicted": -1, "outcome": -1, "right": True}
    assert got["rewards"]["edge"]["predicted"] == 0 and got["rewards"]["edge"]["outcome"] == 0  # a tie, dropped
    assert (got["right"], got["of"]) == (2, 2)


def test_best_of_n_in_closed_form():
    p, r, s = np.array([0.5, 0.5]), np.array([0.0, 1.0]), np.array([0.0, 1.0])
    assert predict.best_of(1, p, r, s) == pytest.approx(0.5)
    assert predict.best_of(2, p, r, s) == pytest.approx(0.75)  # at least one draw of the better candidate
    assert predict.best_of(math.inf, p, r, s) == 1.0
    assert predict.best_of(16, p, np.array([1.0, 1.0]), s) == pytest.approx(0.5)  # one level: ties broken by the draw
    rng = np.random.default_rng(0)
    p, r, s = rng.dirichlet(np.ones(6)), rng.integers(0, 3, 6).astype(float), rng.random(6)
    picks = rng.choice(6, size=(200_000, 4), p=p)
    best = r[picks].max(1, keepdims=True)
    chosen = np.where(r[picks] == best, s[picks], np.nan)  # among the draws at the best level, the first drawn
    first = chosen[np.arange(len(chosen)), np.argmax(~np.isnan(chosen), axis=1)]
    assert predict.best_of(4, p, r, s) == pytest.approx(first.mean(), abs=0.005)


def test_the_starting_model_s_methods(corpus, tmp_path):
    xs = curve.chosen("dev", "probe", "codiesp")
    lines = []
    for x in xs:
        found = curve.candidates(x.note.text, 4)
        rng = random.Random(x.label)
        replies = [' "' + q + '"' for _, _, q in found[:6]] + [' "no está en la nota"']  # the last fails the gate
        lines.append(
            {
                "note": x.note.id,
                "label": x.label,
                "spans": [[a, b] for a, b, _ in found],
                "logp": [rng.uniform(-5, 0) for _ in found],
                "samples": replies,
            }
        )
    path = tmp_path / "candidates_0of1.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in lines)
    keys = [[x.note.id, x.label] for x in xs] + [["absent", "R50.9"]]
    got = predict.model_values("codiesp", [path], ["human", "brevity", "codes"], keys)
    assert set(got) == set(predict.MODEL_METHODS)
    rewards = curve.Rewards("codiesp", "dev")
    for i, (x, d) in enumerate(zip(xs, lines, strict=True)):
        quotes = [" ".join(x.note.text[a:b].split()) for a, b in d["spans"]]
        s = np.array([score.char_f1([q], x) for q in quotes])
        if not x.mentions or s.max() == 0:
            assert got["start"]["human"][i] is None
            continue
        lp = np.array(d["logp"])
        for r in ("human", "brevity", "codes"):
            v = rewards(x, quotes)[r][0]
            assert got["start"][r][i] == pytest.approx(curve.curve(lp, v, s, (math.inf,)).end)
        assert got["rerank1024"]["codes"][i] == pytest.approx(curve.curve(lp, np.zeros(len(s)), s, (0.0,)).start)
        valid = [score.char_f1([q], x) for q in quotes[:6]]
        assert got["rerank16"]["human"][i] == pytest.approx(max(valid))
        assert got["rerank16"]["codes"][i] == pytest.approx(np.mean(valid))  # every valid reply ties
        assert got["agreement"]["codes"][i] is None  # a constant reward has no correlation
        assert got["agreement"]["human"][i] == (pytest.approx(1.0) if np.std(valid) > 0 else None)
    assert all(v[-1] is None for m in got.values() for v in m.values())  # an item the files lack
