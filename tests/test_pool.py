import gzip
import hashlib
import json

import numpy as np
import pytest

from evidence import code_id, curve, pool, score

CORE = ["codes", "plant", "brevity", "exact", "corrupt50", "frozen"]
POOL = ["logodds", "ratio", "mix25", "mix50", "lead", "description", "sentence", "recall"]


def rows(n: int, **sets: list) -> list[dict]:
    """Items with n candidates each; sets: for each reward, its preferred set on each item (None: no preference)."""
    items = len(next(iter(sets.values())))
    return [
        {"note": f"N{i}", "label": "L", "n": n, "rewards": {r: {"end": 0.5, "best": b[i]} for r, b in sets.items()}}
        for i in range(items)
    ]


def predictions(score: dict[str, int], correlation: dict[str, int], setting: str = "toy-Qwen3-4B") -> dict:
    """A setting's predictions with the score's and the correlation's calls on the pairs given."""
    methods = {"score": score, "correlation": correlation}
    return {
        "setting": setting,
        "methods": {m: {"pairs": {k: {"call": c} for k, c in v.items()}} for m, v in methods.items()},
    }


NONE = predictions({}, {})


def test_the_statistics():
    got = pool.statistics(rows(3, a=[[0]] * 4, b=[[0], [0], [0], None], c=[None] * 4), ["a", "b", "c"])
    assert got["items"] == 4
    assert {r: got["rewards"][r]["prefers"] for r in "abc"} == {"a": 1.0, "b": 0.75, "c": 0.0}
    assert {r: got["rewards"][r]["set"] for r in "abc"} == {"a": 1.0, "b": 1.0, "c": 3.0}
    assert got["pairs"] == {"a|b": 0.75, "a|c": 0.0, "b|c": 0.25}  # no preference is every candidate
    assert got["rewards"]["a"]["end"] == 0.5 and got["rewards"]["a"]["se"] == 0.0


def test_a_pool_reward_with_a_preference_on_fewer_than_half_the_items_is_dropped():
    sets = {
        "codes": [None] * 10,  # exempt and in the core
        "plant": [[0]] * 10,
        "brevity": [[1]] * 2 + [None] * 8,  # in the core: kept whatever the rule shows
        "description": [[2]] * 4 + [None] * 6,
        "lead": [[3]] * 5 + [None] * 5,  # half the items: kept
    }
    got = pool.select(rows(5, **sets), NONE, ["codes", "plant", "brevity"], ["description", "lead"])
    assert list(got["dropped"]) == ["description"] and "40.0%" in got["dropped"]["description"][0]
    assert got["slate"] == ["codes", "plant", "brevity", "lead"] and not got["fill"] and not got["left_out"]


def test_every_pair_is_checked_on_the_full_pool_and_the_later_listed_is_dropped():
    """mix25 has plant's sets on 91 items in 100, so it is dropped; mix50 has plant's on 87 but mix25's on 96, so it
    is dropped too, although mix25 is. exact has plant's everywhere but is in the core."""
    zero, one = [[0]], [[1]]
    sets = {
        "codes": [None] * 100,
        "plant": zero * 100,
        "exact": zero * 100,
        "mix25": zero * 91 + one * 9,
        "mix50": zero * 87 + one * 4 + one * 9,
        "lead": [[2]] * 100,
    }
    got = pool.select(rows(3, **sets), NONE, ["codes", "plant", "exact"], ["mix25", "mix50", "lead"])
    assert got["dropped"] == {
        "mix25": [
            "the same preferred sets as plant on 91.0% of the items",
            "the same preferred sets as exact on 91.0% of the items",
        ],
        "mix50": ["the same preferred sets as mix25 on 96.0% of the items"],
    }
    assert [x["pair"] for x in got["same"]] == ["plant|exact", "plant|mix25", "exact|mix25", "mix25|mix50"]
    assert got["same"][0]["outcome"] == "nothing dropped: exact is kept whatever the rule shows"
    assert got["statistics"]["pairs"]["plant|mix50"] == 0.87
    assert got["slate"] == ["codes", "plant", "exact", "lead"]


def test_the_fill_keeps_the_core_and_adds_the_reward_adding_the_most_pairs_called_differently():
    """Step 1: p1 and p2 each add a pair with plant (p2's: the score predicts a tie) and p1 is listed first; p3's pair
    with the frozen copy and p4's with answer only (which the correlation cannot call) count for nothing. Step 2: p2
    and p3 (with p1) each add one, and p2 is listed first. The fill stops at the size."""
    sets = {r: [[i]] * 10 for i, r in enumerate(["codes", "plant", "p1", "p2", "p3", "p4"])}
    sets["codes"] = [None] * 10
    pred = predictions(
        {"p1|plant": 1, "plant|p2": 0, "frozen|p3": -1, "p1|p3": -1, "codes|p4": 1},
        {"plant|p1": 1, "plant|p2": 1, "frozen|p3": 1, "p1|p3": 1, "codes|p4": None},
    )
    got = pool.select(rows(6, **sets), pred, ["codes", "plant", "frozen"], ["p1", "p2", "p3", "p4"], size=5)
    assert [(s["added"], s["pairs"]) for s in got["fill"]] == [("p1", 1), ("p2", 1)]
    assert got["fill"][0]["gains"] == {"p1": 1, "p2": 1, "p3": 0, "p4": 0}
    assert got["fill"][1]["gains"] == {"p2": 1, "p3": 1, "p4": 0}
    assert got["slate"] == ["codes", "plant", "frozen", "p1", "p2"] and got["left_out"] == ["p3", "p4"]
    assert got["differ"] == ["plant|p1", "plant|p2"]
    assert got["differ_detail"] == {
        "plant|p1": {"score": -1, "correlation": 1, "marks": False},
        "plant|p2": {"score": 0, "correlation": 1, "marks": False},
    }
    assert got["differ_counts"] == {
        "pairs": 2,
        "score_strict": 1,
        "opposite": 1,
        "without_marks": 2,
        "without_marks_strict": 1,
    }
    assert "frozen" not in got["statistics"]["rewards"]  # its statistics come with the model, in its addendum


def test_each_pair_called_differently_has_both_calls_and_whether_it_needs_marks():
    pred = predictions({"codes|exact": 1, "codes|a": -1, "exact|a": 0}, {"codes|exact": -1, "codes|a": 1, "exact|a": 1})
    got = pool.select(rows(2, codes=[None] * 4, exact=[[0]] * 4, a=[[1]] * 4), pred, ["codes", "exact"], ["a"], size=3)
    assert got["differ_detail"] == {
        "codes|exact": {"score": 1, "correlation": -1, "marks": True},
        "codes|a": {"score": -1, "correlation": 1, "marks": False},
        "exact|a": {"score": 0, "correlation": 1, "marks": True},
    }
    assert got["differ_counts"] == {
        "pairs": 3,
        "score_strict": 2,
        "opposite": 2,
        "without_marks": 1,
        "without_marks_strict": 1,
    }


def test_the_frozen_copy_s_statistics_are_reported_and_change_no_slate():
    sets = {"codes": [None] * 10, "plant": [[0]] * 10, "frozen": [[1]] * 10, "lead": [[1]] * 10}
    got = pool.select(
        rows(3, **sets), predictions({"frozen|lead": 1}, {"frozen|lead": -1}), ["codes", "plant", "frozen"], ["lead"]
    )
    assert got["statistics"]["pairs"]["frozen|lead"] == 1.0 and got["statistics"]["rewards"]["frozen"]["prefers"] == 1.0
    assert got["same"] == [
        {"pair": "frozen|lead", "share": 1.0, "outcome": "nothing dropped: the frozen copy changes no slate"}
    ]
    assert got["slate"] == ["codes", "plant", "frozen", "lead"] and not got["dropped"] and not got["differ"]


def test_what_the_rule_refuses():
    r = rows(3, codes=[None] * 2, plant=[[0]] * 2)
    r[0]["rewards"]["permuted"] = r[1]["rewards"]["permuted"] = {"end": 0.1, "variants": 4}
    with pytest.raises(ValueError, match="listed twice"):
        pool.select(r, NONE, ["codes", "plant"], ["plant"])
    with pytest.raises(ValueError, match="in the core, not the pool"):
        pool.select(r, NONE, ["codes"], ["frozen"])
    with pytest.raises(ValueError, match="does not score: lead"):
        pool.select(r, NONE, ["codes", "frozen"], ["lead"])
    with pytest.raises(ValueError, match="several statistics"):
        pool.select(r, NONE, ["codes"], ["permuted"])
    with pytest.raises(ValueError, match="no items"):
        pool.select([], NONE, ["codes"], [])


def test_the_preferred_sets_on_the_corpus(corpus):
    def longest(item, quotes):
        return [len(q) for q in quotes]

    got = pool.preferred("codiesp", 3, {"length": longest})
    xs = curve.chosen("dev", "probe", "codiesp")
    assert xs and got["items"] == len(got["rows"]) == len(xs) and got["left"] == {}
    assert (got["task"], got["split"], got["L"], got["code"]) == ("codiesp", "dev", 3, code_id())
    for row, x in zip(got["rows"], xs, strict=True):
        quotes = [q for _, _, q in curve.candidates(x.note.text, 3)]
        assert (row["note"], row["label"], row["n"]) == (x.note.id, x.label, len(quotes))
        assert set(row["rewards"]) == {*curve.REWARDS, "length"}
        s = np.array([score.char_f1([q], x) for q in quotes])
        human = row["rewards"]["human"]
        assert human["best"] == np.flatnonzero(s == s.max()).tolist() and human["end"] == pytest.approx(s.max())
        assert row["rewards"]["exact"]["best"] == human["best"]  # each item here has a candidate that is its mark
        assert row["rewards"]["codes"] == {"end": pytest.approx(s.mean()), "best": None}  # no preference
        assert (
            row["rewards"]["permuted"]["variants"] == len(curve.PERMUTATIONS)
            and "best" not in row["rewards"]["permuted"]
        )
        size = [len(q) for q in quotes]
        assert row["rewards"]["length"]["best"] == [i for i, v in enumerate(size) if v == max(size)]


def test_the_command_line(corpus, tmp_path, capsys):
    pref, out = tmp_path / "pref.json.gz", tmp_path / "slate.json"
    pool.main(["preferred", "--task", "codiesp", "--L", "3", "--out", str(pref)])
    made = json.loads(gzip.decompress(pref.read_bytes()))
    assert made["task"] == "codiesp"
    first = pref.read_bytes()
    pool.main(["preferred", "--task", "codiesp", "--L", "3", "--out", str(pref)])
    assert pref.read_bytes() == first  # no time in the gzip header: a rebuild gives the same bytes
    items = [[r["note"], r["label"]] for r in made["rows"]]
    pred = tmp_path / "pred.json"
    same = {"task": "codiesp", "L": 3, "items": items[::-1]}  # predict calls sorts the items: any order is the same
    pred.write_text(json.dumps(predictions({}, {}, setting="codiesp-Qwen3-4B") | same))
    pool.main(
        [
            "select",
            "--preferred",
            str(pref),
            "--predictions",
            str(pred),
            "--core",
            ",".join(CORE),
            "--pool",
            ",".join(POOL),
            "--out",
            str(out),
        ]
    )
    got = json.loads(out.read_text())
    assert (got["setting"], got["task"], got["L"], got["code"]) == ("codiesp-Qwen3-4B", "codiesp", 3, code_id())
    assert got["arguments"] == {"core": CORE, "pool": POOL, "exempt": ["codes"], "report_only": ["frozen"], "size": 10}
    assert got["preferred"]["sha256_json"] == hashlib.sha256(gzip.decompress(first)).hexdigest()
    assert got["slate"][: len(CORE)] == CORE and len(got["slate"]) <= pool.SIZE
    assert not set(got["dropped"]) & set(got["slate"]) and not set(got["dropped"]) & set(CORE)
    assert set(got["slate"]) | set(got["dropped"]) | set(got["left_out"]) == set(CORE + POOL)
    assert "slate (" in capsys.readouterr().out and set(got["differ_detail"]) == set(got["differ"])
    args = ["select", "--preferred", str(pref), "--predictions", str(pred), "--core", "codes", "--pool", "plant"]
    for wrong, match in (
        ({"L": 4}, "at L 4"),
        ({"items": items[1:]}, "not the predictions' items"),
        ({"items": [*items[1:], items[1]]}, "not the predictions' items"),  # as many items, one twice
    ):
        pred.write_text(json.dumps(predictions({}, {}, setting="codiesp-Qwen3-4B") | same | wrong))
        with pytest.raises(SystemExit, match=match):
            pool.main([*args, "--out", str(out)])
    pred.write_text(json.dumps(predictions({}, {}, setting="hatexplain-Qwen3-4B") | same))
    with pytest.raises(ValueError, match="not named codiesp-MODEL"):
        pool.main(
            [
                "select",
                "--preferred",
                str(pref),
                "--predictions",
                str(pred),
                "--core",
                "codes",
                "--pool",
                "plant",
                "--out",
                str(out),
            ]
        )


def test_a_pair_the_score_cannot_call_adds_nothing_to_the_fill():
    pred = predictions({"codes|a": 1, "codes|b": -1}, {"codes|a": -1, "codes|b": 1, "codes|c": 1})  # no score on c
    got = pool.select(
        rows(2, codes=[None] * 4, a=[[0]] * 4, b=[[1]] * 4, c=[[0], [1], [0], [1]]),
        pred,
        ["codes"],
        ["a", "b", "c"],
        size=3,
    )
    assert got["fill"][0]["gains"] == {"a": 1, "b": 1, "c": 0} and "codes|c" not in got["differ"]
