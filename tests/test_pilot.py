import json
import math

import numpy as np
import pytest

from evidence import pilot, push, tally

EVALS = [*range(0, 32, 2), 35, 40, 45, 50, *range(60, 160, 10), 175, 200, 225, 250]


def frozen(n=200, seed=0):
    """push.py's output for a made-up world: prompts that differ, a sixth of them moving back."""
    rng = np.random.default_rng(seed)
    x0 = -rng.uniform(0.5, 8, n)
    x0[:20] = 1.0  # paid at the start
    phi = np.c_[np.exp(0.5 * rng.standard_normal(n)), 0.3 * rng.standard_normal((n, 5))]
    phi[20:50] *= -1
    k, b0 = phi @ phi.T, push.push_of(x0, 0.8, 8)
    v = 3 * k @ b0 / n
    marks = list(push.PATH_AT)
    line = np.outer(v, marks).tolist()
    keys = [f"p{i}" for i in range(n)]
    gram = {"keys": np.array(keys), "start": np.c_[x0, x0], "ql": k, "ll": k, "q_push": v[None], "l_push": v[None]}
    path = {"marks": marks, "lr": 1.0, "items": line, "margins": line}
    return pilot.freeze(gram, {"keys": keys, "lr": 1.0, "share": 1.0, "tokens": 1.0, "path": path, "slopes": path}, 0.8)


def runs(times, rng, late=1.0, spread=0.1):
    """Three seeds' tables of who is paid at each evaluation, from each prompt's true flip."""
    out = []
    for _ in range(3):
        t = {k: (math.inf if v is None else v) * late * math.exp(spread * rng.normal()) for k, v in times.items()}
        out.append({s: {k: s >= v for k, v in t.items()} | {"paid before": True} for s in EVALS})
    return out


def test_the_judge_supports_a_right_forecast_and_no_wrong_one(monkeypatch):
    monkeypatch.setattr(tally, "PROMPT_DRAWS", 60)
    f, rng = frozen(), np.random.default_rng(1)
    assert 60 < sum(v is not None and v <= 250 for v in f["items"].values()) < 175 and len(f["items"]) == 180
    assert f["scores"]["forecast"].keys() == f["items"].keys() == f["gaps"].keys()
    right = pilot.judge(f, {n: runs(f["items"], rng) for n in ("N64", "N256")})
    assert right["supported"] and right["who_flips_met"] and right["clock"]["factor"] == pytest.approx(1, abs=0.15)
    assert right["cells"]["N64"]["times"]["prompts"] == 180  # those paid before the start are not read
    late = pilot.judge(f, {n: runs(f["items"], rng, late=2.5) for n in ("N64", "N256")})
    assert late["supported"] is False and late["clock"]["factor"] == pytest.approx(2.5, rel=0.2)
    mixed = dict(zip(f["items"], rng.permutation(np.array(list(f["items"].values()), dtype=object)), strict=True))
    other = pilot.judge(f, {n: runs(mixed, rng) for n in ("N64", "N256")})
    assert other["supported"] is False and not other["who_flips_met"]
    # one cell alone supports nothing, and a run cut short is refused
    assert pilot.judge(f, {"N64": runs(f["items"], rng)})["supported"] is None
    short = [{s: r[s] for s in EVALS[:-1]} for r in runs(f["items"], rng)]
    with pytest.raises(ValueError, match="evaluations"):
        pilot.judge(f, {"N64": short, "N256": short})


def test_the_forecast_file_is_checked_and_plain_json(tmp_path):
    text = json.dumps(pilot.plain({"a": math.inf, "b": [np.float64(1.5), np.bool_(True)], 2: None}), allow_nan=False)
    assert json.loads(text) == {"a": None, "b": [1.5, True], "2": None}
    (tmp_path / "f.json").write_text(json.dumps(pilot.plain(frozen(60))))
    args = ["read", "--forecast", str(tmp_path / "f.json"), "--sha256", "0", "--out", str(tmp_path / "o.json")]
    with pytest.raises(ValueError, match="not the forecast"):
        pilot.main([*args, "--n64", "a", "b", "c", "--n256", "a", "b", "c"])
    with pytest.raises(ValueError, match="slopes are missing"):
        pilot.freeze({"keys": []}, {"keys": []}, 0.8)


def test_a_rival_that_names_other_prompts_is_told_from_the_judged_forecast(monkeypatch):
    monkeypatch.setattr(tally, "PROMPT_DRAWS", 60)
    f, rng = frozen(), np.random.default_rng(2)
    mixed = dict(zip(f["items"], rng.permutation(np.array(list(f["items"].values()), dtype=object)), strict=True))
    rivals = {"mixed": mixed, "same": dict(f["items"])}
    got = pilot.against(f, rivals, {"N64": runs(f["items"], rng, spread=0.02)})["N64"]
    assert got["mixed"]["disagree"] > 40 and got["mixed"]["judged_right"] > 0.9 and got["mixed"]["interval"][0] > 0.8
    assert got["mixed"]["who_flips"]["over"]["mixed"]["interval"][0] > 0.2
    assert got["same"]["disagree"] == 0 and got["same"]["judged_right"] is None
    assert got["same"]["who_flips"]["over"]["same"]["difference"] == 0
    turned = pilot.against(f, rivals, {"N64": runs(mixed, rng, spread=0.02)})["N64"]  # the rival is right
    assert turned["mixed"]["judged_right"] < 0.1
    with pytest.raises(ValueError, match="not the judged prompts"):
        pilot.against(f, {"few": {"p30": 1.0}}, {"N64": runs(f["items"], rng)})
