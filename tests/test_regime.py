import gzip
import json
import math
import random

import numpy as np
import pytest

from evidence import curve, predict, regime, score


def passes(tmp_path, xs, L=4, samples=16):
    """A starting-model pass over the items, with made-up log-probabilities, and its config, as curve --model writes."""
    lines = []
    for x in xs:
        found = curve.candidates(x.note.text, L)
        rng = random.Random(x.label)
        lines.append(
            {
                "note": x.note.id,
                "label": x.label,
                "spans": [[a, b] for a, b, _ in found],
                "logp": [rng.uniform(-9, -1) for _ in found],
                "samples": [],
            }
        )
    path = tmp_path / "candidates_0of1.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in lines)
    config = {"model": "Qwen3-4B", "task": "codiesp", "split": "dev", "items": "probe", "L": L, "samples": samples}
    config |= {"dtype": "bfloat16", "tiny": False, "code": "x", "shard": 0, "shards": 1}
    (tmp_path / "config_0of1.json").write_text(json.dumps(config))
    return path, lines


def test_the_first_order_term_reach_and_variance(corpus, tmp_path):
    xs = curve.chosen("dev", "probe", "codiesp")
    path, lines = passes(tmp_path, xs)
    keys = [[x.note.id, x.label] for x in xs] + [["absent", "R50.9"]]
    names = ["human", "plant", "brevity", "codes", "permuted"]
    got = regime.term_values("codiesp", [path], names, keys)
    assert set(got) == set(regime.METHODS)
    rewards = curve.Rewards("codiesp", "dev")
    checked = 0
    for i, (x, d) in enumerate(zip(xs, lines, strict=True)):
        quotes = [" ".join(x.note.text[a:b].split()) for a, b in d["spans"]]
        s = np.array([score.char_f1([q], x) for q in quotes])
        if not x.mentions or s.max() == 0:
            assert all(got[m]["human"][i] is None for m in regime.METHODS)
            continue
        lp = np.array(d["logp"])
        on = rewards(x, quotes)
        p = np.exp(lp) / np.exp(lp).sum()
        for r in ("human", "plant", "brevity", "codes"):
            v = on[r][0]
            assert got["first_order"][r][i] == pytest.approx(curve.curve(lp, v, s, (0.0,)).slope)
            best = v >= v.max() - curve.TIE
            assert got["reach"][r][i] == pytest.approx(1 - (1 - np.exp(lp)[best].sum()) ** regime.GROUP)
            assert got["variance"][r][i] == pytest.approx(float(p @ (v - p @ v) ** 2))
        assert got["first_order"]["codes"][i] == 0.0  # answer only is constant: no first-order term
        assert got["reach"]["codes"][i] == pytest.approx(1 - (1 - np.exp(lp).sum()) ** regime.GROUP)
        slopes = [curve.curve(lp, v, s, (0.0,)).slope for v in on["permuted"]]
        assert got["first_order"]["permuted"][i] == pytest.approx(np.mean(slopes))  # the mean over its variants
        checked += 1
    assert checked >= 2
    assert all(v[-1] is None for m in got.values() for v in m.values())  # an item the files lack
    with gzip.open(path, "rt", encoding="utf-8") as f:
        twice = tmp_path / "twice.jsonl.gz"
        with gzip.open(twice, "wt", encoding="utf-8") as g:
            text = f.read()
            g.write(text + text)
    with pytest.raises(ValueError, match="second time"):
        regime.term_values("codiesp", [twice], names, keys)


def test_a_setting_s_first_order_file(corpus, tmp_path):
    xs = curve.chosen("dev", "probe", "codiesp")
    path, _ = passes(tmp_path, xs)
    keys = [[x.note.id, x.label] for x in xs]
    pred = {"setting": "codiesp-Qwen3-4B", "task": "codiesp", "L": 4, "items": keys}
    got = regime.first_order(pred, [path], ["plant", "brevity", "codes"])
    assert got["items"] == keys and got["group"] == regime.GROUP and got["L"] == 4
    fo = got["methods"]["first_order"]
    assert set(fo["pairs"]) == {"plant|brevity", "plant|codes", "brevity|codes"}  # in the slate's order
    idx = predict.draws(len(keys), "v3/codiesp")
    assert fo["pairs"]["plant|brevity"] == predict.call(fo["values"]["plant"], fo["values"]["brevity"], idx)
    assert got["provenance"]["passes"]["candidates_0of1.jsonl.gz"]["samples"] == 16
    assert got["provenance"]["analysis"] == regime.analysis_digest()
    with pytest.raises(ValueError, match="no scorer for frozen"):
        regime.first_order(pred, [path], ["plant", "frozen"])
    with pytest.raises(ValueError, match="setting's model"):
        regime.first_order(
            pred, [path], ["plant", "frozen"], ["frozen=evidence.predict:frozen_copy:Llama-3.1-8B-Instruct"]
        )
    other = {**pred, "L": 8}
    with pytest.raises(ValueError, match="L is 4"):
        regime.first_order(other, [path], ["plant"])
    assert math.isfinite(fo["numbers"]["plant"])


def test_the_trajectories_of_the_runs(tmp_path):
    from evidence import code_id

    common = "--model Qwen3-4B --task toxicspans --lr 5e-5 --final test"
    planned = tmp_path / "runs.tsv"
    lines = [f"{arm}_s{k}\ttrain {common} --arm {arm} --seed {k}\n" for arm in ("plant", "brevity") for k in (1, 2)]
    planned.write_text("".join(lines) + "sft_s1\tsft --model Qwen3-4B --task toxicspans --seed 1\n")
    runs = tmp_path / "runs"
    for name, a in predict.listed_runs(planned):
        if name == "brevity_s2":  # not finished
            continue
        folder = runs / name
        folder.mkdir(parents=True)
        config = {k: predict.as_config(v) for k, v in vars(a).items() if k != "out"} | {"code": code_id()}
        (folder / "config.json").write_text(json.dumps(config))
        evals = [{"step": u, "split": "dev", "quote_f1": u / 1000 + a.seed / 100} for u in sorted(a.eval_at)]
        evals.append({"step": 150, "split": "test", "quote_f1": 9.0})  # not a dev evaluation: not read
        (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
        (folder / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": 0.1}) + "\n")
        (folder / "done").write_text("")
    got = regime.trajectories(planned, runs, [code_id()])
    cells = got["cells"]["toxicspans-Qwen3-4B"]
    assert sorted(cells["plant"]) == [1, 2] and sorted(cells["brevity"]) == [1]
    assert sorted(cells["plant"][2]) == [0, 25, 50, 75, 100, 125, 150]
    assert cells["plant"][2][25] == pytest.approx(0.045)
    assert got["not_finished"] == ["brevity_s2"] and got["failed"] == []
    (runs / "plant_s1" / "steps.jsonl").write_text(json.dumps({"step": 0, "grad_norm": float("nan")}) + "\n")
    assert regime.trajectories(planned, runs, [code_id()])["failed"] == ["plant_s1"]
    with pytest.raises(ValueError, match="not an allowed one"):
        regime.trajectories(planned, runs, ["0" * 16])
    folder = runs / "plant_s2"
    kept = (folder / "evals.jsonl").read_text()
    (folder / "evals.jsonl").write_text("".join(x + "\n" for x in kept.splitlines() if '"step": 75,' not in x))
    with pytest.raises(ValueError, match="no dev evaluation after 75 updates"):
        regime.trajectories(planned, runs, [code_id()])
    (folder / "evals.jsonl").write_text(kept + kept.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="two dev evaluations after 25"):
        regime.trajectories(planned, runs, [code_id()])


def test_page_s_exact_null_matches_the_reviewed_critical_values():
    from evidence import regime

    L, p = regime.page_critical(4, 3)
    assert (L, round(p, 4)) == (84.0, 0.0446)
    assert regime.page_critical(3, 3)[0] == 41.0
    best = regime.page([[1, 2, 3, 4]] * 3)
    assert best["L"] == 90 and best["arrangements"] == 13824 and best["p"] == pytest.approx(1 / 13824)
    tied = regime.page([[1, 2, 3, float("inf")], [1, 2, float("inf"), float("inf")], [2, 1, 3, 4]])
    assert 0 < tied["p"] < 0.2
    assert regime.midranks([3, 1, 3, float("inf")]) == [2.5, 1.0, 2.5, 4.0]


def test_the_level_rule_and_its_fallback():
    from evidence import regime

    F = {k: min(k, 64) / 64 for k in regime.GRID}  # rises to its maximum at 64, then flat
    Q = {k: 1 / (1 + k) for k in regime.GRID}
    got = regime.levels(F, Q)
    assert got["levels"] == [1, 4, 16, 64] and got["check"]
    flat = dict.fromkeys(regime.GRID, 1.0)
    bad = regime.levels(flat, Q)
    assert not bad["check"] and bad["levels"] == list(regime.FALLBACK)
    start = {k: 0.001 * k for k in regime.GRID}  # the floor .005 is first met at k = 6
    floored = regime.levels(F, Q, start)
    assert floored["k1_floor"] == 6 and floored["levels"][0] == 6 and floored["levels"][-1] == 64
    assert floored["levels"] == sorted(floored["levels"]) and floored["check"]


def test_first_time_interpolates_and_censors():
    from evidence import regime

    assert regime.first_time([0, 10, 20], [0.1, 0.3, 0.5], 0.4) == pytest.approx(15)
    assert regime.first_time([0, 10, 20], [0.1, 0.2, 0.3], 0.4) == float("inf")


def test_shares_read_the_bonus_and_the_trap(corpus):
    from evidence import regime, score, train
    from evidence.items import items

    xs = [x for x in items("dev") if x.gold and x.mentions]
    gain = regime.curve.Rewards("codiesp", "dev").gain
    w = {(x.note.id, x.label): gain.weights(x.note, x.label, False) for x in xs}
    first = {}
    for x in xs:
        cands = [q for _, _, q in regime.curve.candidates(x.note.text, 4)]
        first[x.note.id, x.label] = max(cands, key=lambda q: score.peak_f1([q], w[x.note.id, x.label] or {}))
    texts = {k: f' "{q}"' for k, q in first.items()}
    cut = {(x.note.id, x.label): train.top_cut(x, w[x.note.id, x.label], 1, 4) for x in xs}
    got = regime.shares(
        texts,
        xs,
        "topk",
        {"top_k": 1, "top_words": 4},
        lambda x: cut[x.note.id, x.label],
        lambda x: w[x.note.id, x.label],
    )
    assert got["share"] == pytest.approx(sum(c is not None for c in cut.values()) / len(xs))
    trap = regime.shares(texts, xs, "trap", {"trap_words": 10**6, "trap_bonus": 1.0}, None, None)
    assert trap["share"] == 0


def test_tau_b_and_the_per_item_test():
    from evidence import regime

    def kendalltau(a, b):  # by its definition, over pairs
        import itertools as it

        sa = [(a[i] > a[j]) - (a[i] < a[j]) for i, j in it.combinations(range(len(a)), 2)]
        sb = [(b[i] > b[j]) - (b[i] < b[j]) for i, j in it.combinations(range(len(b)), 2)]
        num = sum(x * y for x, y in zip(sa, sb, strict=True))
        return num / ((sum(x != 0 for x in sa) * sum(y != 0 for y in sb)) ** 0.5)

    x, y = [1, 2, 2, 4, 5], [2, 1, 3, 3, 9]
    assert regime.tau_b(x, y) == pytest.approx(kendalltau(x, y))
    assert regime.tau_b([1, float("inf"), float("inf")], [1, 2, 3]) == pytest.approx(kendalltau([1, 2, 2], [1, 2, 3]))
    rng = np.random.default_rng(0)
    pred = {i: float(i) for i in range(40)}
    good = {"a": (pred, [{i: i + rng.normal(0, 5) for i in range(40)} for _ in range(3)])}
    bad = {"a": (pred, [{i: rng.normal() for i in range(40)} for _ in range(3)])}
    old, regime.ITEM_DRAWS = regime.ITEM_DRAWS, 500
    try:
        assert regime.per_item(good)["p"] < 0.01 and regime.per_item(bad)["p"] > 0.01
    finally:
        regime.ITEM_DRAWS = old


def test_a_family_stops_at_its_first_failure_and_family_a_reads_runs():
    from evidence import regime

    got = regime.in_order([("a", 0.01), ("b", 0.2), ("c", 0.001)])
    assert [g["rejects"] for g in got] == [True, False, False] and not got[2]["run"]
    evals = (5, 10, 25, 300, 400, 450)
    quote = {
        k: {s: {u: (0.1 * j if u <= 25 else 1 - 0.1 * j) for u in evals} for s in range(5)}
        for j, k in enumerate((1, 4, 16, 64))
    }
    take = {k: dict.fromkeys(range(5), 100.0 / (j + 1)) for j, k in enumerate((1, 4, 16, 64))}
    tests = regime.family_a_tests(quote, take, a4_p=0.01)
    assert all(t["rejects"] for t in tests) and tests[0]["p"] == pytest.approx(1 / 24**5) and len(tests) == 4
    assert regime.family_a_tests(quote, take)[3]["rejects"] is False  # no A4 p: the family stops there
    fallback = regime.family_a_tests(quote, take, a4_p=0.01, a3_test=False)
    assert [t["test"][:2] for t in fallback] == ["A1", "A2", "A3", "A4"] and not fallback[2]["run"]
    assert fallback[3]["run"] and fallback[3]["rejects"]  # A4 follows A2 when A3 is a description


def test_h4_finds_a_designed_reversal_and_not_noise():
    from evidence import regime

    rng = np.random.default_rng(1)
    rewards = [f"r{i}" for i in range(8)]

    def cells(signal: bool) -> dict:
        out = {}
        for s in ("TS-Qwen", "TS-Llama"):
            out[s] = {}
            for i, r in enumerate(rewards):
                early, late = (-i, i) if signal else (0, 0)  # P favours high i late; F favours low i early
                out[s][r] = {
                    seed: {25: early + rng.normal(0, 0.5), 150: late + rng.normal(0, 0.5)} for seed in range(3)
                }
        return out

    designed = [(f"r{i}", f"r{j}") for i in range(8) for j in range(8) if i - j >= 4]
    pairs = dict.fromkeys(("TS-Qwen", "TS-Llama"), designed)
    got = regime.h4(cells(True), pairs, [["TS-Qwen", "TS-Llama"]], draws=2000)
    assert got["T_late"] > 0.9 and got["p_late"] < 0.05 and got["tests"][1]["run"]
    null = regime.h4(cells(False), pairs, [["TS-Qwen", "TS-Llama"]], draws=2000)
    assert null["p_late"] > 0.05


def test_h4_pairs_are_strict_opposite_calls_oriented_by_p():
    from evidence import regime

    def calls(table: dict) -> dict:
        return {"methods": {m: {"pairs": {k: {"call": v} for k, v in table.items()}} for m in ("first_order", "score")}}

    first = {"S": calls({"a|b": 1, "a|c": -1, "b|c": 0})}
    pred = {"S": calls({"a|b": -1, "c|a": -1, "b|c": 1})}  # c|a = -1: P calls a above c
    got = regime.h4_pairs(pred, first, {"S": ["a", "b", "c"]})
    # a|b: F +1, P -1, so b over a; a|c: F -1, P +1 (c|a = -1), so a over c; b|c: F 0, no pair
    assert got == {"S": [("b", "a"), ("a", "c")]}
    pred["S"]["methods"]["score"]["pairs"]["c|a"]["call"] = 1  # now F and P agree on a, c
    assert regime.h4_pairs(pred, first, {"S": ["a", "b", "c"]}) == {"S": [("b", "a")]}


def test_h4_report_floor_leave_one_out_and_the_dominant_reward():
    from evidence import regime

    rng = np.random.default_rng(2)
    rewards = [f"r{i}" for i in range(5)]
    cells = {
        s: {
            r: {seed: {25: -i + rng.normal(0, 0.3), 150: i + rng.normal(0, 0.3)} for seed in range(3)}
            for i, r in enumerate(rewards)
        }
        for s in ("A", "B")
    }
    pairs = {"A": [("r4", "r0"), ("r4", "r1")], "B": [("r3", "r0")]}
    got = regime.h4_report(cells, pairs, [["A"], ["B"]], draws=500)
    assert got["floor"] == pytest.approx(1 / 120**2 if 1 / 120**2 > 1 / 501 else 1 / 501)
    assert set(got["leave_one_out"]) == {"r0", "r1", "r3", "r4"} and got["dominant"] == ["r0", "r4"]
    alone = regime.h4_report(cells, {"A": [("r4", "r0")]}, [["A"]], draws=200)
    assert alone["leave_one_out"]["r0"] is None and alone["floor"] == pytest.approx(1 / 120)
