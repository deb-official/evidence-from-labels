import math

import numpy as np
import pytest
import torch

from evidence import curve, velocity
from evidence.lm import Policy


def test_kept_candidates_hold_the_mass_up_to_the_cap():
    lp = np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.05]))
    paid = np.array([True, False, False, False, False])
    kp, ku = velocity.kept_candidates(lp, paid, keep=0.1)
    assert kp.tolist() == [0]  # a class of one
    assert ku.tolist() == [1, 2, 3]  # .6, .8, .9 of the class's mass: .9 needs a third
    kp, ku = velocity.kept_candidates(lp, paid, keep=0.3)
    assert ku.tolist() == [1, 2]  # .8 >= .7
    _, ku = velocity.kept_candidates(lp, paid, keep=1e-6, cap=3)
    assert ku.tolist() == [1, 2, 3]  # capped; ties (3, 4) by index
    with pytest.raises(ValueError, match="no candidate"):
        velocity.kept_candidates(lp, np.ones(5, dtype=bool))


def quadratic(q: list[torch.Tensor], curv: float):
    """A read function with known change: q·B − curv/2·|B|^2 (the curvature drags as the noise grows)."""

    def read(shadow):
        return float(sum((a * b).sum() for a, b in zip(q, shadow, strict=True))) - curv / 2 * float(
            sum((b * b).sum() for b in shadow)
        )

    return read


def saved(tmp_path, grads: list[list[torch.Tensor]]):
    (tmp_path / "grads").mkdir()
    for t, g in enumerate(grads):
        torch.save(g, tmp_path / "grads" / f"{t:04d}.pt")
    return velocity.load_grads(tmp_path)


def test_the_sgd_replay_is_the_first_order_velocity_at_a_small_rate_and_drags_with_the_noise(tmp_path):
    torch.manual_seed(0)
    d, T = 400, 64
    m = -torch.ones(d) / d  # the loss's mean gradient: the rewarded log-odds rise along -m
    q = [torch.ones(d)]
    noise = 0.5
    grads = [[m + noise * torch.randn(d)] for _ in range(T)]
    files = saved(tmp_path, grads)
    lr = 1e-3
    got = velocity.rollout(quadratic(q, 0.0), [torch.zeros(d)], files, "sgd", lr, 0.0, q, velocity.marks_of(T))
    mean = sum(g[0] for g in grads) / T
    assert got["change"][-1] / T == pytest.approx(-lr * float(q[0] @ mean), rel=1e-4)  # linear read: exact
    assert got["change"] == pytest.approx(got["linear"], rel=1e-5) and got["steps_taken"] == T
    curved = velocity.rollout(quadratic(q, 50.0), [torch.zeros(d)], files, "sgd", 0.05, 0.0, q)
    assert curved["change"][-1] < curved["linear"][-1]  # the noise's |B|^2 drags it down
    assert velocity.drag(curved["change"][-1], curved["linear"][-1]) > 0
    v1 = velocity.first_order_velocity(q, summed(grads, 8), "sgd", lr)
    assert v1 == pytest.approx(got["change"][-1] / T, rel=1e-4)


def summed(grads: list[list[torch.Tensor]], blocks: int) -> dict:
    per = len(grads) // blocks
    return {
        "keep": [0],
        "updates": len(grads),
        "block_sum": [[sum(g[0] for g in grads[j * per : (j + 1) * per])] for j in range(blocks)],
        "block_sum_sq": [[sum(g[0] ** 2 for g in grads[j * per : (j + 1) * per])] for j in range(blocks)],
    }


def test_the_adamw_replay_steps_by_the_sign_first_and_skips_an_update_with_no_gradient(tmp_path):
    torch.manual_seed(1)
    d = 50
    g0 = torch.randn(d)
    grads = [[g0], [torch.zeros(d)]] + [[torch.randn(d)] for _ in range(6)]
    files = saved(tmp_path, grads)
    q = [torch.randn(d)]
    lr = 1e-3
    got = velocity.rollout(quadratic(q, 0.0), [torch.zeros(d)], files, "adamw", lr, 0.0, q, [1, 2, 8])
    first = float(q[0] @ (-lr * torch.sign(g0)))
    assert got["linear"][0] == pytest.approx(first, rel=1e-3)  # Adam's first step: -lr·sign(g)
    assert got["linear"][1] == pytest.approx(first, rel=1e-6)  # update 1 had no mixed group: no step
    assert got["steps_taken"] == 7
    clipped = velocity.rollout(quadratic(q, 0.0), [torch.zeros(d)], files, "sgd", 1.0, 1.0, q, [1])
    assert clipped["linear"][0] == pytest.approx(-float(q[0] @ (g0 / g0.norm())), rel=1e-5)  # norm clipped to 1


def test_v1_under_adamw_divides_by_the_root_of_the_mean_square():
    q = [torch.tensor([1.0, 2.0])]
    grads = [[torch.tensor([1.0, -2.0])], [torch.tensor([3.0, -2.0])]]
    sums = summed(grads, 2)
    m, v = torch.tensor([2.0, -2.0]), torch.tensor([5.0, 4.0])
    want = -1e-3 * float((q[0] * m / (v.sqrt() + 1e-8)).sum())
    assert velocity.first_order_velocity(q, sums, "adamw", 1e-3) == pytest.approx(want)
    assert velocity.first_order_velocity(q, sums, "adamw", 1e-3, drop=0) == pytest.approx(
        -1e-3 * float((q[0] * grads[1][0] / grads[1][0].abs()).sum())
    )


def cell(L: float, D: float, spread: float = 0.01, q0: float = 0.0, seed: int = 0) -> dict:
    """A replay_cell result with jackknife replicates scattered by `spread` (relative)."""
    rng = np.random.default_rng(seed)
    lj = (L * (1 + spread * rng.standard_normal(8))).tolist()
    dj = (D * (1 + spread * rng.standard_normal(8))).tolist()
    return {"L": L, "D": D, "v_roll": L - D, "L_jack": lj, "D_jack": dj, "q0": q0}


def test_r0_passes_no_drag_fails_a_drag_and_is_unresolved_when_noisy():
    from evidence import clock

    b = 512.0
    curve_ = clock.noise_curve(b)
    adamw = {
        ("adamw", n): cell(1 / curve_.get(f"N{n}", 1.0), 0.05 / curve_.get(f"N{n}", 1.0), seed=n)
        for n in (64, 256, 1024)
    }
    sgd = {("sgd", n): cell(1.0, 0.05, seed=n) for n in (64, 256, 1024)}
    got = velocity.scope_check(sgd | adamw, b)
    assert got["outcome"] == "passed" and got["branch"] == "second-order check passed"
    assert got["sgd"]["ratios"]["N64"]["ratio"] == pytest.approx(1.0)
    assert got["adamw"]["b_curve_premise"]["N64"]["outcome"] == "passed"
    dragged = sgd | {("sgd", 64): cell(1.0, 0.5, seed=64)}  # (1 − .05)/(1 − .5) = 1.9
    got = velocity.scope_check(dragged | adamw, b)
    assert got["sgd"]["ratios"]["N64"]["outcome"] == "failed" and got["outcome"] == "failed"
    assert got["branch"] == "replay form" and got["replay_forms"] == ["sgd"]
    noisy = {("sgd", n): cell(1.0, 0.2, spread=0.6, seed=n) for n in (64, 256, 1024)}
    got = velocity.scope_check(noisy | adamw, b)
    assert got["sgd"]["outcome"] == "unresolved" and not got["sgd"]["replay_form"]
    loose = sgd | {("sgd", 64): cell(1.0, 0.5, spread=1.0, seed=64)}  # a large drag read loosely: still a large drag
    got = velocity.scope_check(loose | adamw, b)
    assert got["sgd"]["outcome"] == "unresolved" and got["replay_forms"] == ["sgd"]
    assert got["adamw"]["n_forecast"]["N64"] == pytest.approx(curve_["N64"])
    stalled = sgd | {("sgd", 64): cell(1.0, 1.1, seed=64)}
    got = velocity.scope_check(stalled | adamw, b)
    assert got["sgd"]["lower_rate"] and got["outcome"] == "lower the SGD rate"
    root = {("adamw", n): cell(1 / clock.noise_curve(math.inf).get(f"N{n}", 1.0), 0.0, seed=n) for n in (64, 256, 1024)}
    assert velocity.scope_check(sgd | root, math.inf)["adamw"]["b_curve_premise"]["N64"]["outcome"] == "passed"
    with pytest.raises(ValueError, match="missing"):
        velocity.scope_check(sgd, b)


def test_classify_reads_the_interval_not_the_point_alone():
    assert velocity.classify(1.1, [1.0, 1.2], 1.0) == "passed"
    assert velocity.classify(1.1, [0.6, 2.0], 1.0) == "unresolved"  # the point near, the interval wide
    assert velocity.classify(1.6, [1.3, 2.0], 1.0) == "failed"
    assert velocity.classify(None, None, 1.0) == "unresolved"


def test_a_256_update_cell_is_four_replays_of_64(tmp_path):
    torch.manual_seed(2)
    d = 30
    q = [torch.randn(d)]
    grads = [[torch.randn(d)] for _ in range(256)]
    read = quadratic(q, 3.0)
    got = velocity.replay_cell(read, [torch.zeros(d)], grads, "sgd", 0.01, 0.0, q)
    parts = [
        velocity.rollout(read, [torch.zeros(d)], grads[i : i + 64], "sgd", 0.01, 0.0, q) for i in range(0, 256, 64)
    ]
    assert got["runs"] == 4 and got["v_roll"] == pytest.approx(np.mean([p["change"][-1] for p in parts]) / 64)
    assert got["L"] == pytest.approx(np.mean([p["linear"][-1] for p in parts]) / 64)
    assert got["D"] == pytest.approx(got["L"] - got["v_roll"]) and len(got["D_jack"]) == 8
    assert set(got["shares"]) == {"16", "32", "64"} and got["q0"] == 0.0


def test_the_replay_keeps_each_item_s_velocity_and_their_mean_is_the_cell_s():
    torch.manual_seed(5)
    d = 20
    qs = [torch.randn(d) for _ in range(3)]  # three items, each linear in B with its own gradient
    q = [sum(qs) / 3]
    grads = [[torch.randn(d)] for _ in range(128)]
    start = np.array([1.0, -2.0, 0.5])
    got = velocity.replay_cell(
        lambda b: start + np.array([float(x @ b[0]) for x in qs]), [torch.zeros(d)], grads, "sgd", 0.01, 0.0, q
    )
    mean = sum(g[0] for g in grads) / 128
    assert got["v_items"] == pytest.approx([-0.01 * float(x @ mean) for x in qs], rel=1e-3)
    assert np.mean(got["v_items"]) == pytest.approx(got["v_roll"])
    assert [np.mean(v) for v in got["v_items_jack"]] == pytest.approx(got["v_roll_jack"])
    assert got["start"] == pytest.approx(-0.5 / 3) and got["start_items"].tolist() == start.tolist()
    assert "items" not in got["replay"][0]


def test_the_per_item_take_off_is_when_half_the_unpaid_items_have_crossed():
    gaps = {"paid": -1.0, "a": 1.0, "b": 4.0, "c": 9.0}
    v = {"a": 0.1, "b": 0.1, "c": 0.3}
    got = velocity.item_take_off(gaps, {"v_items": v, "v_items_jack": [v, v | {"a": -0.1, "c": 0.0}]})
    assert got["updates"] == pytest.approx(30.0)  # 10, 40, 30; the shared form gives 4/(.5/3) = 24
    assert got["jackknife"] == [pytest.approx(30.0), "no take-off"] and got["not_rising"] == 0.0
    down = velocity.item_take_off(gaps, {"v_items": v | {"a": -0.1}})
    assert down["updates"] == pytest.approx(40.0) and down["not_rising"] == pytest.approx(1 / 3)
    assert velocity.item_take_off(gaps, None) is None and velocity.item_take_off(gaps, {"v_roll": 0.1}) is None
    with pytest.raises(ValueError, match="positive gap"):
        velocity.item_take_off(gaps, {"v_items": {"a": 0.1}})


def test_when_s_forecast_is_picked_by_the_jackknife_s_spread(monkeypatch):
    steady = {"updates": 50.0, "jackknife": [45.0, 55.0]}
    cells = {f"N{n}": steady for n in (64, 256, 1024)}
    shared = {f"N{n}": 40.0 for n in (64, 256, 1024)}
    assert velocity.when_rule({"absolute_margin": cells}) == "absolute_feedback"
    for bad in ({"updates": 50.0, "jackknife": [35.0]}, {"updates": 50.0, "jackknife": ["no take-off"]}, None):
        assert velocity.when_rule({"absolute_margin": cells | {"N64": bad}}) == "absolute_feedback_shared"
    stalled = cells | {"N64": steady | {"updates": "no take-off"}}
    assert velocity.when_rule({"absolute_margin": stalled}) == "absolute_feedback_shared"
    monkeypatch.setattr(velocity, "WHEN_FORECAST", "absolute")
    sgd = {"absolute": shared, "absolute_item": cells}
    assert velocity.when_time(sgd, 64) == 40.0 and velocity.when_time(sgd, 64, "absolute_item") == 50.0
    monkeypatch.setattr(velocity, "WHEN_FORECAST", "absolute_item")
    assert velocity.when_time(sgd, 64) == 50.0 and velocity.when_time({}, 64) is None


def test_the_jackknife_needs_every_replicate_positive():
    assert velocity.jackknife([1.0, -0.1, 1.0], 1.0)["all_positive"] is False
    got = velocity.jackknife([1.0, 1.1, 0.9, 1.0], 1.0)
    assert got["all_positive"] and got["interval"][0] < 1 < got["interval"][1]


@pytest.fixture
def adapted(tokenizer_dir):
    torch.manual_seed(0)
    p = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    params = [x.requires_grad_(True) for x in p.add_lora(seed=0)]
    return p, params


def test_the_probe_matches_the_passes_scoring_and_its_gradient_a_finite_difference(adapted):
    policy, params = adapted
    b_params = [x for x in params if not x.detach().any()]
    a_params = [x for x in params if x.detach().any()]
    assert len(b_params) == len(a_params) > 0
    prompt = "Nota: fiebre y tos.\nRespuesta:"
    item = velocity.ProbeItem("n\tc", prompt, ["fiebre", "fiebre y"], ["tos", "Nota", "y tos"], 0.0)
    with torch.no_grad():
        lp = curve.logprobs(policy, prompt, item.paid + item.unpaid, 1e9)
    want = math.log(sum(math.exp(v) for v in lp[:2])) - math.log(sum(math.exp(v) for v in lp[2:]))
    assert velocity.class_logodds(policy, item, rows=2) == pytest.approx(want, abs=1e-4)
    items = [item, velocity.ProbeItem("m\tc", prompt, ["tos"], ["fiebre"], 0.0)]
    value, q = velocity.probe_grad(policy, params, items, rows=2)
    assert value == pytest.approx(velocity.probe_scalar(policy, items, rows=3), abs=1e-5)  # any batch size
    assert all(float(g.abs().sum()) == 0 for g, x in zip(q, params, strict=True) if x.detach().any())  # A: 0
    _, q_b = velocity.probe_grad(policy, b_params, items, rows=2)
    torch.manual_seed(3)
    u = [torch.randn_like(x) for x in b_params]
    eps = 1e-3
    read = velocity.model_reader(policy, b_params, items, rows=4)
    each = (read([eps * x for x in u]) - read([-eps * x for x in u]))[:, 0]
    assert each.shape == (2,)  # one log-odds per item (the margins are column 1); their mean is the probe
    diff = float(np.mean(each))
    assert diff == pytest.approx(2 * eps * float(sum((a * b).sum() for a, b in zip(q_b, u, strict=True))), rel=0.01)
    assert all(float(x.detach().abs().sum()) == 0 for x in b_params)  # B is put back to 0


def test_probe_items_are_the_clocks_items_with_a_positive_gap(corpus, tmp_path):
    import gzip
    import json

    from evidence import clock, regime

    path = tmp_path / "pass.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for x in curve.chosen("dev", "probe", "codiesp"):
            found = curve.candidates(x.note.text, 4)
            logp = [-1.0 - 0.5 * (len(found) - i) for i in range(len(found))]  # later spans likelier
            f.write(
                json.dumps({"note": x.note.id, "label": x.label, "spans": [[a, b] for a, b, _ in found], "logp": logp})
            )
            f.write("\n")
    got = velocity.probe_items("codiesp", [path], [1, 2], lambda x: f"P {x.note.id}")
    cand = curve.Rewards("codiesp", "dev")
    want = {1: 0, 2: 0}
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    for d in rows:
        x = next(x for x in curve.chosen("dev", "probe", "codiesp") if (x.note.id, x.label) == (d["note"], d["label"]))
        r = regime.read_candidates(d, x, cand)
        if r is None:
            continue
        for k, paid in clock.paid_sets(r[1]["plant"][0], (1, 2)).items():
            ins = clock.item_inputs(r[0], paid)
            want[k] += ins is not None and ins["gap"] > 0
    assert {k: len(v) for k, v in got.items()} == want and want[1] > 0
    assert all(x.paid and x.unpaid and x.prompt.startswith("P ") for v in got.values() for x in v)
    velocity.store_items("codiesp", [path], [1, 2], tmp_path / "items.json", full=2)
    kept, full = velocity.load_items(tmp_path / "items.json", "codiesp", [path], 1, lambda x: f"P {x.note.id}")
    assert kept == got[1] and [x.key for x in full] == [x.key for x in kept[:2]]
    whole = velocity.probe_items("codiesp", [path], [1], lambda x: f"P {x.note.id}", keep=0.0, cap=10**9)[1]
    assert full == whole[:2]
    both = velocity.probe_items("codiesp", [path], [1], lambda x: f"P {x.note.id}", paid_too=True)[1]
    assert [x for x in both if x in got[1]] == got[1] and len(both) >= len(got[1])  # push.py's: any gap
    other = tmp_path / "other.jsonl.gz"
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="files"):
        velocity.load_items(tmp_path / "items.json", "codiesp", [other], 1, lambda x: "")


def test_r0_s_lower_rate_trigger_reads_nats_per_update_not_the_log_s_error():
    from evidence import clock

    b = 512.0
    curve_ = clock.noise_curve(b)
    adamw = {("adamw", n): cell(0.14 / curve_.get(f"N{n}", 1.0), 0.0, spread=0.02, seed=n) for n in (64, 256, 1024)}
    # about .14 nats per update (development's scale); both-sign curvature netting to about 0; relative error about .25
    sgd = {("sgd", n): cell(0.14, 0.005, spread=0.1, seed=n) for n in (64, 256, 1024)}
    got = velocity.scope_check(sgd | adamw, b)
    assert not got["sgd"]["lower_rate"] and got["outcome"] != "lower the SGD rate"
    assert got["sgd"]["net_64"][1] > 0 and set(got["sgd"]["cell_L"]) == {"N64", "N256", "N1024"}
    assert got["adamw"]["n_forecast_tight"]
    stalled = sgd | {("sgd", 64): cell(0.14, 0.13, spread=0.1, seed=64)}  # L − D_64 about .01: not clearly above 0
    got = velocity.scope_check(stalled | adamw, b)  # a positive point, its lower end below 0: the doubling first
    assert not got["sgd"]["lower_rate"] and got["sgd"]["lower_rate_pending"] and got["sgd"]["outcome"] == "unresolved"
    got = velocity.scope_check(stalled | adamw, b, after_doubling=True)
    assert got["sgd"]["lower_rate"] and got["branch"].startswith("halve")
    assert "quarter" in velocity.scope_check(stalled | adamw, b, halvings=2, after_doubling=True)["branch"]


def test_path_check_sets_the_trained_change_beside_the_replay_s(tmp_path, monkeypatch):
    import json

    import torch

    marks = velocity.marks_of(velocity.SEGMENT)

    def replayed(v: float) -> dict:  # change(t) = v·t at every mark, in each of two replays
        return {"replay": [{"change": [v * m for m in marks]} for _ in range(2)]}

    cells = {("sgd", 64): replayed(0.1), ("sgd", 256): replayed(0.1), ("adamw", 256): replayed(0.2)}
    cells[("adamw", 64)] = replayed(0.1)
    observed = [
        {"optimizer": o, "n": n, "change": {str(m): v * m for m in velocity.PATH_MARKS}}
        for o, n, v in (("sgd", 64, 0.1), ("sgd", 64, 0.12), ("sgd", 256, 0.1), ("adamw", 256, 0.2), ("adamw", 64, 0.1))
    ]
    got = velocity.path_check(observed, cells)
    assert got["sgd_N64"]["seeds"] == 2 and got["sgd_N64"]["ratio"]["64"] == pytest.approx(1.1)
    assert got["n_ratios"]["adamw"]["N64"]["32"] == {"observed": pytest.approx(2.0), "replay": pytest.approx(2.0)}
    assert got["n_ratios"]["sgd"]["N1024"]["16"] == {"observed": None, "replay": None}

    class Fake:  # the probe reads the sum of B: B = 0 at the start
        def __init__(self):
            self.state = None

        def set_lora(self, state):
            self.state = state

    def margins(policy, items, rows):  # two items, the second moving twice as fast and starting at a gap of 3
        b = float(policy.state["x.B"].sum())
        return np.array([[b, b - 6.0], [b, 2 * b - 3.0]])

    monkeypatch.setattr(velocity, "item_margins", margins)
    run = tmp_path / "run"
    (run / "adapters").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"seed": 3, "optimizer": "sgd", "k": 8, "prompts": 8, "top_k": 16}))
    for m in velocity.PATH_MARKS:
        torch.save({"x.A": torch.ones(2), "x.B": torch.full((2,), m / 2)}, run / "adapters" / f"{m:04d}.pt")
    two = [velocity.ProbeItem(k, "", [], [], 0.0) for k in ("a", "b")]
    got = velocity.observed_path(Fake(), two, run)
    assert got["n"] == 64 and got["start"] == 0.0 and got["change"] == {"16": 16.0, "32": 32.0, "64": 64.0}
    assert got["start_margins"] == {"a": -6.0, "b": -3.0} and got["margins"]["32"] == {"a": 32.0, "b": 64.0}
    early = velocity.early_slope([got], n=64)
    assert early == {"3": {m: pytest.approx((6 + 1.5) / 2) for m in ("16", "32", "64")}}
    assert velocity.early_slope([got]) == {}  # N = 256 only
    torch.save({"x.A": torch.ones(2), "x.B": torch.full((2,), 64.0)}, run / "adapters" / "0128.pt")
    assert velocity.observed_path(Fake(), two, run)["change"]["128"] == 128.0  # past the replay's reach, where kept


def test_a_replay_form_confirms_a_first_order_form_within_1_25_or_is_added():
    forms = {"flat": {"N64": 1.0, "N1024": 1.0}, "root": {"N64": 2.0, "N1024": 0.5}}
    assert velocity.merged(forms, {"N64": 1.1, "N1024": 0.95}) == (forms, "flat")
    got, confirmed = velocity.merged(forms, {"N64": 1.5, "N1024": 0.9})
    assert confirmed is None and got["replay"] == {"N64": 1.5, "N1024": 0.9}
    assert velocity.merged(forms, {"N64": None}) == (forms, None)
    wide = {"N64": [1.2, 2.4], "N1024": [0.5, 1.1]}  # flat inside the interval at N1024 only; root at both
    assert velocity.merged(forms, {"N64": 1.6, "N1024": 0.7}, wide)[1] is None  # round 9: the point decides
    assert velocity.not_excluded(forms, wide) == ["root"]  # reported as "does not exclude", not a confirmation


def test_the_forecasts_read_every_cell_from_the_replays():
    rates = {"sgd": 0.5, "adamw": 5e-5}

    def r(opt, n, g, v, dither=0.0, clip=None, lr=None, noise=0.0, at=16):
        clip = (1.0 if opt == "adamw" else 0.0) if clip is None else clip
        return {
            "level": at,
            "optimizer": opt,
            "n": n,
            "g": g,
            "v_roll": v,
            "dither": dither,
            "reward_noise": noise,
            "clip": clip,
            "lr": rates[opt] if lr is None else lr,
        }

    reps = [r(o, n, 8, v) for o in ("sgd", "adamw") for n, v in ((64, 0.1), (256, 0.1), (1024, 0.1))]
    reps += [r(o, 256, g, 0.05) for o in ("sgd", "adamw") for g in (2, 16)]
    reps += [r("adamw", 256, 8, 0.05, dither=velocity.DITHER), r("sgd", 256, 8, 0.1, dither=velocity.DITHER)]
    reps += [r("adamw", 256, 8, 0.1, at=64), r("adamw", 256, 8, 0.08, noise=velocity.REWARD_NOISE, at=64)]  # BR4
    reps += [r(o, 256, 8, 0.125, noise=velocity.REWARD_NOISE) for o in ("adamw", "sgd")]  # and the ReDit contrast
    reps += [r("sgd", 64, 8, 0.2, clip=0.05, lr=1.0), r("sgd", 256, 8, 0.1, clip=0.05, lr=1.0)]
    gaps = [-1.0, 0.0, 3.0, 4.0, 5.0]  # paid at the start: left out of the take-off's median
    got = velocity.forecasts(reps, 16, rates, {"clip": 0.05, "rate": 1.0 + 1e-7}, deficit=2.0, gaps=gaps, k4=64)

    def points(rows):
        return {k: r["ratio"] for k, r in rows.items()}

    assert points(got["sgd"]["n"]) == {"N64": 1.0, "N1024": 1.0} and points(got["adamw"]["g"]) == {
        "G2": 2.0,
        "G16": 2.0,
    }
    assert got["adamw"]["dither"]["M1"]["ratio"] == 2.0 and got["sgd"]["dither"]["M1"]["ratio"] == 1.0
    assert got["adamw"]["redit_k4"]["M1"]["ratio"] == pytest.approx(1.25)  # at k_4, not k_3's replays
    assert got["adamw"]["redit"]["M1"]["ratio"] == pytest.approx(0.8) == got["sgd"]["redit"]["M1"]["ratio"]
    assert got["adamw"]["n"]["N64"]["ratio"] == 1.0  # the noisy replays are no base
    assert got["sgd"]["clip"]["N64"]["ratio"] == 0.5  # found though the rate differs in the seventh digit
    assert got["sgd"]["absolute"]["N256"] == pytest.approx(40.0)  # the median positive gap, 4, over .1
    assert got["sgd"]["absolute_deficit"]["N256"] == pytest.approx(20.0) and got["median_gap"] == 4.0
    assert velocity.missing_forecasts(got) == []
    stalled = [r if (r["optimizer"], r["n"], r["clip"]) != ("adamw", 64, 1.0) else r | {"v_roll": -0.01} for r in reps]
    got = velocity.forecasts(stalled[:-1], 16, rates, {"clip": 0.05, "rate": 1.0}, deficit=2.0, gaps=gaps, k4=64)
    assert got["adamw"]["n"]["N64"]["why"] == "velocity not positive"  # a forecast of no take-off, kept
    assert got["adamw"]["n"]["N64"]["no_take_off"] == ["adamw N64"] and got["adamw"]["absolute"]["N64"] == "no take-off"
    assert velocity.missing_forecasts(got) == ["sgd N64 at the binding clip"]
    plain = [r for r in reps if not r["reward_noise"]]
    got = velocity.forecasts(plain, 16, rates, {"clip": 0.05, "rate": 1.0}, deficit=2.0, gaps=gaps, k4=64)
    assert len(velocity.missing_forecasts(got)) == 3 and velocity.missing_forecasts(got, reduced=True) == []
    pooled = {"N64": {"ratio": 1.1, "interval": [0.9, 1.3]}, "N1024": {"ratio": 1.0, "interval": [0.8, 1.2]}}
    got = velocity.forecasts(reps, 16, rates, None, deficit=None, sgd_n=pooled)
    assert got["sgd"]["n"]["N64"]["ratio"] == 1.1 and got["sgd"]["n_per_cell"]["N64"]["ratio"] == 1.0
    assert "clip" not in got["sgd"]


def test_the_final_choices_hold_every_form_the_tally_reads_with_tables():
    def row(x, iv=None):
        return {"ratio": x, "interval": iv, "why": None, "label": "x"}

    fc = {
        "sgd": {
            "n": {"N64": row(1.05, [0.9, 1.2]), "N1024": row(1.0, [0.9, 1.1])},
            "g": {"G2": row(3.0), "G16": row(0.7)},
            "dither": {"M1": row(1.02)},
            "clip": {"N64": row(1.1)},
        },
        "adamw": {
            "n": {"N64": row(5.0, [4.0, 6.0]), "N1024": row(0.6)},
            "g": {"G2": row(1.0), "G16": row(1.0)},
            "dither": {"M1": row(1.6, [1.3, 2.0])},
        },
    }
    fc["adamw"]["x"] = {"X1": row(1.5)}
    fc["adamw"]["redit_k4"] = {"M1": row(0.9, [0.8, 1.0])}
    fc["adamw"]["redit"] = {"M1": row(1.02, [0.9, 1.15])}
    fc["sgd"]["redit"] = {"M1": row(0.97)}
    scope = {"forecasts": fc, "adamw": {"n_forecast": {"N64": 1.5, "N1024": 0.8}, "q0": {"N64": 0.65, "N256": 0.18}}}
    fb = {"clock": {"G2": 3.2, "G16": 0.72}, "count": {"G2": 0.3, "G16": 1.84}, "flat": {"G2": 1.0, "G16": 1.0}}
    got = velocity.final_choices(
        scope, fb, {"g_noise": {"G2": 0.8, "G16": 1.3}}, noise_credit_k4={"credited_reply": 0.6}
    )
    names = {"BN", "BN_sgd", "B1", "B1_sgd", "BD", "BD_sgd", "BR", "BR_sgd", "BR4", "BC", "BX", "BX_sgd", "BJ"}
    assert set(got) == names | {"calls", "absolute_sgd"}
    assert got["BR4"]["forms"]["credited_reply"] == {"M1": 0.6} and got["BR4"]["seeds"] == 3
    assert got["BR"]["why"] == "confirms exposure" and got["BR"]["description"]  # the replay confirms 1: described
    assert got["BR_sgd"]["why"] == "confirms mean_step" and got["BR_sgd"]["seeds"] == 5
    assert got["BJ"]["keys"] == ["X1", "X2"] and got["BJ"]["forms"]["exposure"] == {"X1": 4.0, "X2": 1.0}
    joint = velocity.final_choices(scope, fb, None, credited_count=1.5)
    assert joint["BX_sgd"]["forms"]["credited_count"] == {"X1": 4.0, "X2": 1.5}
    fc["adamw"]["dither"]["M1"] = row(1.45, [1.2, 1.8])  # the noise account's replay near the count's credited 1.5
    rival = velocity.final_choices(scope, fb, None, credited_count=1.5)["BD"]
    assert rival["why"] == "coincides with credited_count" and rival["coincides"] == "credited_count"
    assert "replay" in rival["forms"] and rival["confirms"] is None  # round 10: a rival's number is not a confirmation
    fc["adamw"]["dither"]["M1"] = row(1.6, [1.3, 2.0])
    credit = {"credited_reply": 0.5, "credited_count": 0.7}  # the noise credits all-paid groups: a speed-up
    br = velocity.final_choices(scope, fb, None, noise_credit=credit)["BR"]
    assert br["forms"]["credited_reply"] == {"M1": 0.5} and br["why"] == "confirms exposure" and not br["description"]
    second = velocity.final_choices(scope, fb, None, reduced=True)  # 4b: the dither where it is run, at 3 seeds
    assert second["BD"]["seeds"] == second["BJ"]["seeds"] == 3 and got["BD"]["seeds"] == got["BJ"]["seeds"] == 5
    assert second["BD"]["chances"]["0.3"] == got["BD"]["chances"]["0.3_3seeds"] != got["BD"]["chances"]["0.3"]
    fc["adamw"]["dither"]["M1"] = {"ratio": None, "interval": None, "why": "velocity not positive", "label": "x"}
    assert {"BD", "BJ"} <= set(velocity.final_choices(scope, fb, None, reduced=True))  # stalled, but run: kept
    fc["adamw"]["redit_k4"] = {"M1": row(1.0, [0.9, 1.1])}
    k4 = [velocity.final_choices(scope, fb, None, noise_credit_k4={"credited_reply": x})["BR4"] for x in (0.9, 0.6)]
    assert [x["why"] for x in k4] == ["confirms exposure"] * 2 and [x["description"] for x in k4] == [True, False]
    fc["adamw"]["dither"]["M1"] = {"ratio": None, "interval": None, "why": "no forecast", "label": "x"}  # none run
    reduced = velocity.final_choices(scope, fb, None, reduced=True)
    assert reduced["BN"]["keys"] == ["N64", "N1024"]  # 4b: N = 64 and 1024 (round 10)
    assert set(reduced) == {"BN", "BN_sgd", "calls", "absolute_sgd"} and reduced["calls"]["0.3"]["G"] is None
    assert reduced["absolute_sgd"]["cells"] == got["absolute_sgd"]["cells"] == [64, 256, 1024]
    fc["adamw"]["dither"]["M1"] = row(1.6, [1.3, 2.0])
    assert set(got["BX_sgd"]["forms"]) == {"exposure", "credited_reply", "replay"} and got["BX_sgd"]["keys"] == [
        "X1",
        "X2",
    ]
    assert (
        got["BX"]["forms"]["skip"]["X1"] == pytest.approx(math.sqrt(0.82 / 0.35))
        and "0.3_3seeds" in got["BX"]["chances"]
    )
    assert 0.5 < got["absolute_sgd"]["chance_if_right"]["0.3"] < 1
    for stalls, judged in ((1, True), (2, False)):  # a forecast stall has no time to miss; one time alone, no call
        at = [50.0] * (3 - stalls) + ["no take-off"] * stalls
        stuck = scope | {
            "forecasts": fc
            | {"sgd": fc["sgd"] | {"absolute_feedback": dict(zip(("N64", "N256", "N1024"), at, strict=True))}}
        }
        rate = velocity.final_choices(stuck, fb, None, reduced=True)["absolute_sgd"]["chance_if_right"]["0.3"]
        assert (rate is not None and rate > got["absolute_sgd"]["chance_if_right"]["0.3"]) if judged else rate is None
    assert got["BN_sgd"]["why"] == "confirms flat" and "replay" not in got["BN_sgd"]["forms"]
    assert set(got["BN"]["forms"]) == {"flat", "root", "count", "curve", "replay"} and velocity.steep(
        got["BN"]["forms"]["replay"]
    )
    assert got["B1"]["why"] == "confirms flat" and got["B1_sgd"]["why"] == "confirms clock"
    assert set(got["BD"]["forms"]) == {"exposure", "credited_reply", "replay"}
    assert got["BD"]["forms"]["credited_reply"]["M1"] == 4.0 and got["BD"]["not_excluded"] == []
    assert got["BD_sgd"]["why"] == "confirms mean_step" and got["BC"]["description"]  # the clipped replay is flat
    for name in names:
        table = got[name]["chances"]["0.3"]
        if len(got[name]["forms"]) == 1:  # BR and BR-SGD here: the replay merged into the one form, nothing to choose
            assert table is None and name in ("BR", "BR_sgd")
            continue
        assert set(table) == set(got[name]["forms"]) and all(set(v) == set(table) for v in table.values())
    calls = got["calls"]["0.3"]
    assert set(calls["N"]) == {f"adamw_{x}_sgd_{y}" for x in got["BN"]["forms"] for y in got["BN_sgd"]["forms"]}
    flat_flat = calls["N"]["adamw_flat_sgd_flat"]
    bn = got["BN"]["chances"]["0.3"]["flat"]
    want = (1 - bn["count"] - bn["replay"]) * got["BN_sgd"]["chances"]["0.3"]["flat"]["flat"]
    assert flat_flat["supported"] == pytest.approx(want) and flat_flat["reworded"] == 0.0
    forced = velocity.final_choices(scope | {"replay_forms": ["sgd"]}, fb, None, credited_count=1.5)
    assert forced["BN_sgd"]["why"] == "R0's replay form" and "replay" in forced["BN_sgd"]["forms"]  # R0's rule governs
    assert (
        forced["BD_sgd"]["forms"]["credited_count"]["M1"] == 1.5
        and forced["BX"]["forms"]["credited_count"]["X1"] == 4 / 1.5
    )
    fc["adamw"]["dither"]["M1"] = {"ratio": None, "interval": None, "why": "no forecast", "label": "x"}
    assert velocity.final_choices(scope, fb, None)["BD"]["why"] == "no forecast"


def test_scope_writes_the_choices_and_refuses_a_missing_forecast_or_a_wrong_probe(tmp_path):
    import json

    from evidence import clock

    def rep(opt, n, g, v, dither=0.0, clip=None, lr=None, seed=0, noise=0.0, at=16):
        base = cell(v + 0.05, 0.05, seed=seed + n + g)
        jack = [x - y for x, y in zip(base["L_jack"], base["D_jack"], strict=True)]
        return base | {
            "level": at,
            "optimizer": opt,
            "n": n,
            "g": g,
            "dither": dither,
            "reward_noise": noise,
            "clip": (1.0 if opt == "adamw" else 0.0) if clip is None else clip,
            "lr": {"sgd": 0.5, "adamw": 5e-5}[opt] if lr is None else lr,
            "v_roll_jack": jack,
            "task": "toxicspans",
            "model": "qwen3-4b",
        }

    curve_ = clock.noise_curve(512.0)
    reps = [
        rep(o, n, 8, 0.1 / (curve_.get(f"N{n}", 1.0) if o == "adamw" else 1.0))
        for o in ("sgd", "adamw")
        for n in (64, 256, 1024)
    ]
    reps += [rep(o, 256, g, 0.1) for o in ("sgd", "adamw") for g in (2, 16)]
    reps += [rep(o, 256, 8, 0.05, dither=velocity.DITHER) for o in ("sgd", "adamw")]
    reps += [rep("adamw", 256, 8, 0.1, at=64), rep("adamw", 256, 8, 0.09, noise=velocity.REWARD_NOISE, at=64)]
    reps += [rep(o, 256, 8, 0.1, noise=velocity.REWARD_NOISE) for o in ("sgd", "adamw")]
    reps += [rep("sgd", n, 8, 0.1, clip=0.2, lr=1.0) for n in (64, 256)]
    files = []
    for i, r in enumerate(reps):
        files.append(tmp_path / f"r{i}.json")
        files[-1].write_text(json.dumps(r))
    fa = {"family_b": {"level": 16, "clock": {"G2": 3.2, "G16": 0.72}, "count": {"G2": 0.3, "G16": 1.84}}}
    fa["levels"] = [1, 4, 16, 64]  # k_4 = 64: BR4's level
    fa["family_b"]["flat"] = {"G2": 1.0, "G16": 1.0}
    fa["per_level"] = {"16": {"item_gaps": {"a": -1.0, "b": 2.0, "c": 4.0}}}
    paths = {}
    for name, body in (
        ("fa", fa),
        ("noise", {"b": 512.0, "g_noise": {"G2": 0.8, "G16": 1.3}}),
        ("rate", {"rate": 0.5, "clip": 0.2, "clip_rate": 1.0, "factors": []}),
        ("probe", {"level": 16, "seed": 0, "median_deficit": 2.0, "task": "toxicspans", "model": "qwen3-4b"}),
    ):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(body))

    def scope(replays, **swap):
        args = [
            "scope",
            "--replays",
            *map(str, replays),
            "--noise",
            str(paths["noise"]),
            "--family-a",
            str(paths["fa"]),
        ]
        args += ["--sgd-rate", str(paths["rate"]), "--probe", str(swap.get("probe", paths["probe"]))]
        args += ["--reduced"] if swap.get("reduced") else []
        velocity.main([*args, "--out", str(tmp_path / "velocity.json")])
        return json.loads((tmp_path / "velocity.json").read_text())

    got = scope(files)
    assert got["outcome"] == "passed" and set(got["choices"]) >= {"BN", "BD", "BR4", "BR", "BR_sgd", "BC", "calls"}
    assert got["forecasts"]["sgd"]["n"]["N64"]["label"].endswith("(R0's pooled ρ)")
    assert got["forecasts"]["median_gap"] == 3.0 and got["choices"]["BC"]["why"] == "confirms flat"
    with pytest.raises(ValueError, match="sgd dithered"):  # the dithered replay missing: refused, not dropped
        scope([f for f, r in zip(files, reps, strict=True) if not (r["dither"] and r["optimizer"] == "sgd")])
    with pytest.raises(ValueError, match="sgd reward noise"):
        scope([f for f, r in zip(files, reps, strict=True) if not (r["reward_noise"] and r["optimizer"] == "sgd")])
    n_only = [f for f, r in zip(files, reps, strict=True) if r["g"] == 8 and not r["dither"] and not r["reward_noise"]]
    got = scope([f for f, r in zip(files, reps, strict=True) if f in n_only and r["clip"] in (0.0, 1.0)], reduced=True)
    assert set(got["choices"]) == {"BN", "BN_sgd", "calls", "absolute_sgd"} and got["reduced"]  # the second setting
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps(json.loads(paths["probe"].read_text()) | {"level": 4}))
    with pytest.raises(ValueError, match="not k_3's"):
        scope(files, probe=wrong)
    assert velocity.base_cell(reps[0], 16) and not velocity.base_cell(reps[-1], 16)  # the clipped replay is not a base
    assert not velocity.base_cell(reps[-3], 16)  # nor the dithered one


def test_the_absolute_times_chance_counts_the_censoring_and_an_early_forecast():
    free = velocity.absolute_chance()
    assert velocity.absolute_chance(forecasts=(50, 50, 50)) == pytest.approx(free)  # far from every horizon
    late = velocity.absolute_chance(forecasts=(50, 50, 230))  # N = 1024 ends at 250
    assert late < free - 0.1 and velocity.absolute_chance(forecasts=(50, 50, 300)) < 0.35
    assert free > velocity.absolute_chance(late=1.15) > velocity.absolute_chance(late=1.3) > 0.4
    assert velocity.absolute_chance(late=1.5) < 0.2  # a forecast early by the bar itself
    at = (100, 100, 100)
    noisy = velocity.absolute_chance(forecasts=at, sd=0.1, b_q=900)
    assert velocity.absolute_chance(forecasts=at, sd=0.1) > 0.99 > noisy > 0.85
    assert velocity.absolute_chance(forecasts=at, sd=0.1, b_q=17_878) < 0.3 < noisy  # a forecast lost in the noise
    assert velocity.absolute_chance(forecasts=at, sd=0.1, b_q=900, own_sd=0.17) < noisy
    # b_q recovers a known ratio: replies whose gradient along q has mean 1 and variance 50, n of them averaged
    torch.manual_seed(0)
    q = [torch.tensor([2.0, 0.0])]
    grads = [[torch.stack([0.5 + 0.5 * math.sqrt(50 / 64) * torch.randn(()), torch.randn(())])] for _ in range(4000)]
    got = velocity.directional_noise(q, grads, 64)
    assert got["b_q"] == pytest.approx(50, rel=0.1) and got["relative_se"] == pytest.approx(
        math.sqrt(50 / 64 / 4000), rel=0.1
    )
    both = velocity.pooled_direction([(got, 64), (got, 64)])
    assert both["b_q"] == pytest.approx(got["b_q"]) and both["relative_se"] == pytest.approx(
        got["relative_se"] / 2**0.5
    )


def test_the_replay_reads_each_item_s_margin_beside_its_log_odds(adapted):
    policy, params = adapted
    b_params = [x for x in params if not x.detach().any()]
    items = [
        velocity.ProbeItem("a", "Nota: fiebre y tos.\nRespuesta:", ["fiebre", "fiebre y"], ["tos", "Nota"], 0.0),
        velocity.ProbeItem("b", "Nota: dolor.\nRespuesta:", ["dolor"], ["Nota"], 0.0),
    ]
    got = velocity.item_margins(policy, items, rows=3)
    assert got[:, 0] == pytest.approx(velocity.probe_values(policy, items))
    with torch.no_grad():
        s = velocity.sequence_logps(policy, items[0].prompt, items[0].paid + items[0].unpaid)
    assert got[0, 1] == pytest.approx(float(s[:2].max() - s[2:].max()), abs=1e-5)
    assert got[1, 0] == pytest.approx(got[1, 1], abs=1e-5)  # one quote a side: the two are one quantity
    read = velocity.model_reader(policy, b_params, items)
    _, q = velocity.probe_grad(policy, b_params, items)
    grads = [[-x for x in q] for _ in range(64)]
    cell = velocity.replay_cell(read, b_params, grads, "sgd", 1e-3, 0.0, q)
    alone = velocity.replay_cell(lambda b: read(b)[:, 0], b_params, grads, "sgd", 1e-3, 0.0, q)
    for k in ("v_roll", "L", "D", "v_items", "start", "v_roll_jack"):  # the second column changes nothing else
        assert cell[k] == pytest.approx(alone[k], rel=1e-4, abs=1e-7)
    assert cell["v_margins"][1] == pytest.approx(cell["v_items"][1], rel=1e-3) and len(cell["v_margins_jack"]) == 8
    assert cell["start_margins"] == pytest.approx(got[:, 1], abs=1e-5) and "v_margins" not in alone
    assert len(cell["replay"][0]["margin_change"]) == 8 and "margins" not in cell["replay"][0]
    took = velocity.item_take_off({"a": 2.0}, {"v_items": {"a": 0.1}, "v_margins": {"a": 0.4}}, "v_margins")
    assert took["updates"] == pytest.approx(5.0) and took["items"] == {"a": pytest.approx(5.0)}


def test_the_feedback_forecast_integrates_the_push_and_adds_no_constant():
    from evidence import clock

    def closed(
        p0: float, rows: int = 200_000
    ) -> float:  # integral of dx / push(x) from p0 to 1/2, over push(p0)'s rate
        x = np.linspace(math.log(p0 / (1 - p0)), 0, rows)
        p = 1 / (1 + np.exp(-x))
        w = sum(math.comb(8, m) * p**m * (1 - p) ** (8 - m) * math.sqrt(m * (8 - m)) for m in range(9)) / 8
        return float(np.sum((1 / w[1:] + 1 / w[:-1]) / 2 * np.diff(x)) * w[0])

    for p0, late in ((0.011, 3.97), (0.074, 1.89)):  # how late the frozen speed runs, every reply passing
        gap = -math.log(p0 / (1 - p0))
        cell = {"v_items": {"a": 0.1, "b": 0.1}, "start_items": {"a": -gap, "b": -gap}}
        frozen = velocity.item_take_off({"a": gap, "b": gap}, cell)
        got = velocity.feedback_take_off(frozen, cell, 1.0, 8)
        assert got["updates"] == pytest.approx(closed(p0) / 0.1, rel=0.02)
        assert got["gaps"] == frozen["gaps"] and got["start"] == frozen["start"]  # what tally.prompt_times reads
        assert frozen["updates"] / got["updates"] == pytest.approx(late, rel=0.03) and got["speed_up"] > 1
    late = {d: velocity.feedback_take_off(frozen, cell, 1.0, 8, d)["updates"] for d in (0.0, 1 / 70, 1.0, 1e6)}
    assert late[0.0] == got["updates"] and late[0.0] < late[1 / 70] < late[1.0] < late[1e6]
    assert late[1 / 70] == pytest.approx(late[0.0], rel=0.1)  # AdamW in the noise: nearly SGD's growth
    assert late[1e6] == pytest.approx(frozen["updates"], rel=1e-3)  # no noise: the size is divided out
    still = {"v_items": {"a": 0.0, "b": 1e-6}, "start_items": {"a": -2.0, "b": -2.0}}
    frozen = velocity.item_take_off({"a": 1.0, "b": 1e-5}, still)
    got = velocity.feedback_take_off(frozen, still, 1.0, 8)
    assert got["items"]["a"] is None and got["updates"] == "no take-off"
    assert got["items"]["b"] == pytest.approx(10.0, rel=1e-3)  # a push that does not move: the frozen forecast
    assert velocity.feedback_take_off(None, still, 1.0, 8) is None and clock.LOGITS[0] < -10


def test_every_sgd_cell_is_forecast_from_its_own_replay():
    def cell(n: int, g: int, speed: float, lr: float = 1.0, level: int = 16) -> dict:
        v = {"a": speed, "b": speed}
        more = {"v_items": v, "v_margins": v, "start_items": {"a": -4.0, "b": -4.0}, "v_roll": speed, "L": speed}
        return {"level": level, "optimizer": "sgd", "n": n, "g": g, "clip": 0.0, "lr": lr} | more

    replays = [cell(256, 8, 0.1), cell(64, 8, 0.1), cell(64, 8, 0.025, lr=0.25), cell(256, 2, 0.04)]
    replays += [cell(256, 8, 0.05, level=2)]
    gaps = {"a": 4.0, "b": 4.0, "paid": -1.0}
    rates = {"sgd": 1.0, "adamw": 5e-5}
    got = velocity.forecasts(
        replays, 16, rates, None, None, [4.0], None, None, gaps, 0.8, {"b_sgd_m": (2, {"a": 8.0, "b": 8.0})}
    )
    cells = got["sgd_cells"]
    assert set(cells) == {"b_sgd_g8", "b_sgd_n64", "b_sgd_n64_quarter", "b_sgd_g2", "b_sgd_m"}
    frozen = {c: v["frozen"] for c, v in cells.items()}
    assert frozen == pytest.approx(
        {"b_sgd_g8": 40, "b_sgd_n64": 40, "b_sgd_n64_quarter": 160, "b_sgd_g2": 100, "b_sgd_m": 160}
    )
    assert cells["b_sgd_n64_quarter"]["feedback"] == pytest.approx(4 * cells["b_sgd_g8"]["feedback"], rel=1e-3)
    assert got["sgd"]["absolute_feedback"]["N256"]["updates"] == cells["b_sgd_g8"]["feedback"] < 40
    assert got["adamw"]["absolute_feedback"]["N256"] is None  # plain SGD only
    shared = got["sgd"]["absolute_feedback_shared"]["N256"]["updates"]  # equal speeds: the two are one forecast
    assert shared == pytest.approx(cells["b_sgd_g8"]["feedback"])
    two = velocity.one_speed({"v_margins": {"a": 0.1, "b": 0.3}, "v_items": {"a": 1.0, "b": 2.0}})
    assert two["v_margins"] == pytest.approx({"a": 0.2, "b": 0.2}) and velocity.one_speed(None) is None


def test_a_crossing_is_read_off_the_path_and_past_it_at_the_mean_speed():
    marks = [16, 32, 64]
    change = np.array([[4.0, 10.0, 12.0], [4.0, 10.0, 12.0], [-1.0, -2.0, -3.0], [5.0, 2.0, 8.0]])
    got = velocity.crossing(np.array([7.0, 24.0, 1.0, 5.0]), marks, change)
    assert got.tolist() == pytest.approx([24.0, 128.0, math.inf, 16.0])  # inside; 64 * 24/12; never; the first pass
    gaps = {"a": 7.0, "b": 24.0, "c": 1.0}
    path = {"marks": marks, "items": {k: [4.0, 10.0, 12.0] for k in gaps}}
    path["margins"] = dict(zip(gaps, change[:3].tolist(), strict=True))
    speeds = {"v_margins": {"a": 12 / 64, "b": 12 / 64, "c": -3 / 64}, "v_items": dict.fromkeys(gaps, 12 / 64)}
    cell = speeds | {"v_margins_jack": [speeds["v_margins"]], "path": path, "path_jack": [path]}
    cell["start_items"] = dict.fromkeys(gaps, -30.0)
    got = velocity.item_take_off(gaps, cell, "v_margins")
    assert got["items"] == {"a": pytest.approx(24.0), "b": pytest.approx(128.0), "c": None}
    assert got["updates"] == pytest.approx(128.0) and got["jackknife"] == [pytest.approx(128.0)]
    assert velocity.item_take_off(gaps, cell)["items"]["a"] == pytest.approx(7 * 64 / 12)  # the log-odds: as before
    # far below a half the push grows as e^x along the bent path: the integral of e^-x ds
    grown = velocity.feedback_take_off(got, cell, 1.0, 8)["items"]["a"]
    s = np.linspace(0, 24, 20001)
    x = np.interp(s, [0, *marks], [0, 4, 10, 12])
    y = np.exp(-x)
    assert grown == pytest.approx(float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(s))), rel=0.02)
    assert velocity.one_speed(cell)["path"]["margins"]["a"] == pytest.approx([7 / 3, 6.0, 7.0])


def test_refining_adds_a_candidate_that_comes_to_lead(adapted):
    policy, params = adapted
    b_params = [x for x in params if not x.detach().any()]
    prompt = "Nota: fiebre y tos.\nRespuesta:"
    whole = velocity.ProbeItem("n", prompt, ["fiebre", "fiebre y"], ["tos", "Nota", "y tos", "y"], 0.0)
    zero = [torch.zeros_like(x) for x in b_params]
    lp = velocity.sequence_logps(policy, prompt, whole.unpaid).detach()
    first, last = whole.unpaid[int(lp.argmax())], whole.unpaid[int(lp.argmin())]
    kept = velocity.ProbeItem("n", prompt, ["fiebre"], [first], 0.0)
    # a shadow that raises the least likely unpaid quote
    for x in b_params:
        x.grad = None
    up = velocity.sequence_logps(policy, prompt, [last, first])
    (up[0] - up[1]).backward()
    shadow = [5.0 * x.grad.detach().clone() / max(float(x.grad.norm()), 1e-9) for x in b_params]
    policy_read = velocity.model_reader(policy, b_params, [whole])
    before, after = policy_read(zero)[0], policy_read(shadow)[0]
    (got,) = velocity.refine_items(policy, b_params, [kept], [whole], [shadow])
    assert got.paid[0] == "fiebre" and got.unpaid[0] == first and not any(x.detach().any() for x in b_params)
    refined = velocity.model_reader(policy, b_params, [got])(shadow)[0]
    assert refined[1] == pytest.approx(after[1], abs=1e-4)  # the margin there is the one over every candidate
    assert before.shape == (2,)
    with pytest.raises(ValueError, match="all of its candidates"):
        velocity.refine_items(policy, b_params, [kept], [], [shadow])
    q = [torch.ones_like(x) for x in b_params]
    grads = [[torch.ones_like(x) for x in b_params] for _ in range(4)]
    a, b = velocity.shadows_at(b_params, grads, "sgd", 0.1, 0.0, q, (2, 4))
    assert torch.allclose(a[0], torch.full_like(a[0], -0.2)) and torch.allclose(b[0], torch.full_like(b[0], -0.4))
