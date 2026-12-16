import math

import numpy as np
import pytest
import torch

from evidence import clock, push, velocity
from evidence.lm import Policy


@pytest.fixture
def adapted(tokenizer_dir):
    torch.manual_seed(0)
    p = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    params = [x.requires_grad_(True) for x in p.add_lora(seed=0)]
    return p, [x for x in params if not x.detach().any()]


ITEMS = [
    velocity.ProbeItem("a", "Nota: fiebre y tos.\nRespuesta:", ["fiebre", "fiebre y"], ["tos", "Nota"], 0.0),
    velocity.ProbeItem("b", "Nota: dolor.\nRespuesta:", ["dolor"], ["Nota"], 0.0),
]


def test_the_pooled_mean_weighs_runs_by_replies_and_drops_blocks():
    def run(values):
        return {"block_sum": [[torch.tensor([v])] for v in values]}

    # two updates a block of 10 replies, one a block of 40: each block's sum over its updates
    cells = [(run([2.0] * 8), 16, 10), (run([4.0] * 7 + [12.0]), 8, 40)]
    assert float(push.pooled_mean(cells)[0]) == pytest.approx((8 * 2 * 10 + (28 + 12) * 40) / (160 + 320))
    assert float(push.pooled_mean(cells, [7])[0]) == pytest.approx((7 * 2 * 10 + 28 * 40) / (140 + 280))
    with pytest.raises(ValueError, match="blocks"):
        push.pooled_mean([(run([1.0] * 4), 8, 8)])


def test_the_cost_curve_takes_the_first_and_last_batches_of_one_run():
    run = {"block_sum": [[torch.tensor([float(j)])] for j in range(8)]}  # 8 updates a block, each summing to j
    got = push.fewer([(run, 64, 256), (run, 256, 64)])
    assert list(got) == ["8a", "8b", "16a", "16b", "32a", "32b", "64a"]
    want = {"8a": 0.0, "8b": 7.0, "16b": 6.5, "32a": 1.5, "64a": 3.5}
    assert {k: float(got[k][0]) * 8 for k in want} == pytest.approx(want)


def test_the_grams_are_the_gradients_products(adapted):
    policy, params = adapted
    torch.manual_seed(1)
    means = [[torch.randn_like(p) for p in params] for _ in range(2)]
    got = push.grams(policy, params, ITEMS, means, rows=3)
    assert got["start"] == pytest.approx(velocity.item_margins(policy, ITEMS), abs=1e-5)
    each = [velocity.probe_grad(policy, params, [x])[1] for x in ITEMS]

    def dot(a, b):
        return float(sum((x * y).sum() for x, y in zip(a, b, strict=True)))

    size = max(abs(dot(x, x)) for x in each)
    for i in range(2):
        for j in range(2):
            assert got["ll"][i, j] == pytest.approx(dot(each[i], each[j]), abs=2e-3 * size)
        for m in range(2):
            assert got["l_push"][m, i] == pytest.approx(-dot(means[m], each[i]), rel=0.01, abs=1e-3)
    # item b holds one quote a side: its margin is its log-odds
    assert got["ql"][1] == pytest.approx(got["ll"][1], abs=2e-3 * size)
    assert got["q_push"][:, 1] == pytest.approx(got["l_push"][:, 1], rel=1e-3)


def test_the_line_is_the_replay_of_an_unchanging_gradient(adapted):
    policy, params = adapted
    read = velocity.model_reader(policy, params, ITEMS)
    _, q = velocity.probe_grad(policy, params, ITEMS)
    start = read([torch.zeros_like(p) for p in params])
    line = push.read_line(read, [-x for x in q], 0.01, (2, 4), start)
    rolled = velocity.rollout(read, params, [[-x for x in q]] * 4, "sgd", 0.01, 0.0, q, (2, 4), start=start)
    assert np.mean(line["items"], axis=0) == pytest.approx(rolled["change"], rel=1e-4)
    assert np.mean(line["margins"], axis=0) == pytest.approx(rolled["margin_change"], rel=1e-4)


def made(n=40, seed=0, own=0.0, spread=0.3):
    """A world whose kernel is c_i c_j + own on the diagonal, every push from the paid replies; lr = share = tokens = 1.
    The margin is the log-odds."""
    rng = np.random.default_rng(seed)
    x0 = -rng.uniform(1.0, 6.0, n)
    c = np.exp(spread * rng.standard_normal(n))
    k = np.outer(c, c) + own * np.eye(n)
    b0 = push.push_of(x0, 1.0, 8)
    v = (k * (1 - np.eye(n))) @ b0 / (n - 1)
    gram = {"start": np.stack([x0, x0], 1), "ql": k, "ll": k, "q_push": v[None], "l_push": v[None]}
    line = np.outer(v, push.PATH_AT).tolist()
    return gram, {"marks": list(push.PATH_AT), "items": line, "margins": line}, x0, c


def test_take_off_solves_the_coupled_equations():
    gram, path, x0, _ = made()
    n = len(x0)
    k = gram["ql"] * (1 - np.eye(n)) / (n - 1)
    x, t, at = x0.copy(), 0.0, np.full(n, np.inf)
    while t < 400:  # the plain equations dx/dt = K b(x)
        x = x + 0.1 * k @ push.push_of(x, 1.0, 8)
        t += 0.1
        at[np.isinf(at) & (x >= 0)] = t
    got = push.take_off(gram, path, 1.0, 1.0, 1.0, 1.0, 8, "kernel", horizon=400)
    assert math.isfinite(np.median(at)) and got["updates"] == pytest.approx(float(np.median(at)), rel=0.01)
    assert [math.inf if t is None else t for t in got["items"]] == pytest.approx(at, rel=0.02, abs=0.2)
    frozen = push.take_off(gram, path, 1.0, 1.0, 1.0, 1.0, 8, "frozen", horizon=400)
    first = -x0 / gram["q_push"][0]
    assert all(
        t == pytest.approx(f, rel=0.01, abs=0.1) if f < 399 else t is None or t > 390
        for t, f in zip(frozen["items"], first, strict=True)
    )
    assert frozen["updates"] > got["updates"] and frozen["speed_up"] == 1.0 and got["speed_up"] > 1


def world(concave, n=300, spread=0.0, noise=0.0, seed=0, sign=0.0, base=0.0, swallowed=0.0):
    """A world in parameters whose truth is known: log-odds x0 + h(phi_i . theta), h(z) = concave log(1 + z / concave);
    theta follows the pushes' true gradient, sum b_j h'_j phi_j / n, plus a steady base push. Gives take_off's inputs
    and each item's true crossing. lr = share = tokens = 1. swallowed: the model's rounding hides changes near the start
    from every reading, half of them after so many updates of the line, but not from the gradients."""
    rng = np.random.default_rng(seed)
    x0 = -rng.uniform(1.0, 6.0, n)
    phi = np.concatenate([np.exp(spread * rng.standard_normal((n, 1))), noise * rng.standard_normal((n, 6))], axis=1)
    phi[: int(sign * n)] *= -1  # items that the batch pushes back
    still = np.r_[base, np.zeros(6)]

    def h(z):
        return np.where(z > 0, concave * np.log1p(np.maximum(z, 0) / concave), z)

    def dh(z):
        return np.where(z > 0, 1 / (1 + np.maximum(z, 0) / concave), 1.0)

    def seen(theta, ahead):
        along = float(theta @ ahead / (ahead @ ahead)) if swallowed else 1.0
        return h(phi @ theta) * along**2 / (along**2 + swallowed**2 + 1e-30)

    def grad(theta, ahead=None):
        z = phi @ theta
        read = h(z) if ahead is None else seen(theta, ahead)
        return phi.T @ (push.push_of(x0 + read, 1.0, 8) * dh(z)) / n + still

    g0 = grad(np.zeros(7))
    line = np.stack([seen(m * g0, g0) for m in push.PATH_AT], axis=1).tolist()
    exact = np.stack([h(phi @ (m * g0)) for m in push.PATH_AT], axis=1).tolist()
    k, v = phi @ phi.T, phi @ g0
    gram = {"start": np.stack([x0, x0], 1), "ql": k, "ll": k, "q_push": v[None], "l_push": v[None]}
    theta, t, at = np.zeros(7), 0.0, np.full(n, np.inf)
    while t < 600:
        theta, t = theta + 0.1 * grad(theta, g0), t + 0.1
        at[np.isinf(at) & (x0 + seen(theta, g0) >= 0)] = t
    path = {"marks": list(push.PATH_AT), "lr": 1.0, "items": line, "margins": line}
    if swallowed:
        path["slopes"] = {"marks": list(push.PATH_AT), "lr": 1.0, "items": exact}
    return gram, path, at


def ratio(gram, path, at, rule):
    return push.take_off(gram, path, 1.0, 1.0, 1.0, 1.0, 8, rule, 600)["updates"] / float(np.median(at))


def test_one_common_factor_is_exact_when_the_kernel_is_one_even_on_a_bent_line():
    for concave in (1e6, 8.0, 3.0):  # straight, bent, bent hard
        w = world(concave)
        for rule in ("common", "row", "kernel"):
            assert ratio(*w, rule) == pytest.approx(1, abs=0.04), (concave, rule)


def test_the_kernel_rule_finds_the_truth_where_items_differ_and_some_go_back():
    for seed in range(3):
        w = world(8.0, spread=0.3, noise=0.15, sign=0.2, base=0.005, seed=seed)
        assert (w[0]["q_push"][0] < 0).mean() > 0.1
        assert ratio(*w, "kernel") == pytest.approx(1, abs=0.12)


def test_changes_that_the_rounding_hides_still_push():
    for concave, swallowed in ((8.0, 4.0), (8.0, 8.0), (3.0, 4.0)):
        gram, path, at = world(concave, swallowed=swallowed)
        old = {k: v for k, v in path.items() if k != "slopes"}
        print(concave, swallowed, [ratio(gram, p, at, r) for p in (path, old) for r in ("common", "kernel")])
        for rule in ("common", "kernel"):
            assert ratio(gram, path, at, rule) == pytest.approx(1, abs=0.06), (concave, swallowed, rule)
        assert abs(ratio(gram, old, at, "kernel") - 1) > 0.15
        # nor does the forecast depend on how finely the line near the start is read
        thin = [push.PATH_AT.index(m) for m in push.JACK_AT]
        few = {"marks": list(push.JACK_AT), "lr": 1.0} | {
            k: np.array(path[k])[:, thin].tolist() for k in ("items", "margins")
        }
        few["slopes"] = path["slopes"]
        assert ratio(gram, few, at, "kernel") == pytest.approx(ratio(gram, path, at, "kernel"), abs=0.05)


def test_another_rate_rescales_the_line():
    gram, path, _ = world(8.0, n=60)
    one, two = (push.take_off(gram, path, lr, 1.0, 1.0, 1.0, 8, "kernel", 600, 0.02)["updates"] for lr in (1.0, 2.0))
    assert two == pytest.approx(one / 2, rel=0.01)


def test_take_off_reads_paid_items_as_crossed_and_a_still_one_as_never():
    gram, path, _, _ = made(n=6)
    gram["start"] = gram["start"].copy()
    gram["start"][0] = 1.0
    gram["q_push"], path["margins"] = np.zeros((1, 6)) + 1e-12, np.zeros((6, len(push.PATH_AT))).tolist()
    got = push.take_off(gram, path, 1.0, 1.0, 1.0, 1.0, 8, "frozen", horizon=20)
    assert got["items"][0] == 0.0 and got["items"][1:] == [None] * 5 and got["updates"] == "no take-off"


def test_the_line_is_straight_between_marks_and_keeps_its_mean_speed_past_them():
    change = np.array([[2.0, 3.0]])
    assert [float(push.line_at((2, 4), change, s)[0]) for s in (0, 1, 2, 3, 4, 8)] == [0, 1, 2, 2.5, 3, 6]


def test_the_push_is_the_gate_s_share_times_the_paid_replies_advantage():
    x = 0.3
    p = 1 / (1 + math.exp(-x))
    a = clock.class_advantages([0.2, 0.8 * (1 - p), 0.8 * p], [0.0, 1.0, 2.0], 8)
    assert push.push_of(np.array([x]), 0.8, 8)[0] == pytest.approx(0.8 * p * (1 - p) * (a[2] - a[1]), rel=1e-3)


def test_structure_knows_a_rank_one_kernel():
    gram, _, _, _ = made(n=60)
    got = push.structure(gram, 1.0, 1.0, 1.0, 8)
    assert got["modelled"] == pytest.approx(1.0) and got["correlation"] == pytest.approx(1.0)
    assert got["rank_one"] > 0.95 and got["negative"] == 0 and got["mean_diagonal_over_off"] > 1
    assert push.structure(made(n=60, own=50.0)[0], 1.0, 1.0, 1.0, 8)["mean_diagonal_over_off"] > 20


def test_the_command_runs_whole_on_the_tiny_model(tokenizer_dir, tmp_path, monkeypatch):
    import json

    load = Policy.load
    tiny = {"tiny": True, "dtype": torch.float32, "device": torch.device("cpu")}
    monkeypatch.setattr(Policy, "load", lambda *a, **k: load(tokenizer_dir, **tiny))
    monkeypatch.setattr("evidence.models.resolve", lambda name: name)
    monkeypatch.setattr(push, "load_items", lambda *a: (ITEMS, ITEMS))
    torch.manual_seed(0)
    params = load(tokenizer_dir, **tiny).add_lora(seed=0)
    keep = [i for i, p in enumerate(params) if not p.detach().any()]
    cells = []
    for prompts, updates in ((8, 16), (32, 64)):
        cell = tmp_path / f"n{prompts}"
        cell.mkdir()
        config = {"task": "codiesp", "model": "m", "top_k": 16, "lr": 0.0, "k": 8, "prompts": prompts, "seed": 0}
        (cell / "config.json").write_text(json.dumps(config))
        (cell / "noise.json").write_text(json.dumps({"updates": updates}))
        (cell / "steps.jsonl").write_text("\n".join(json.dumps({"tokens": 30.0}) for _ in range(updates)))
        blocks = [[1e-3 * torch.randn_like(params[i]) for i in keep] for _ in range(8)]
        torch.save({"block_sum": blocks, "keep": keep}, cell / "noise_sums.pt")
        cells.append(str(cell))
    (tmp_path / "items.json").write_text(json.dumps({"paid_too": True}))
    args = ["--task", "codiesp", "--files", str(tmp_path / "none*"), "--model", "m", "--level", "16", "--cells", *cells]
    push.main([*args, "--items", str(tmp_path / "items.json"), "--lr", "0.1", "--out", str(tmp_path / "out")])
    got = json.loads((tmp_path / "out" / "push_k16.json").read_text())
    gram = np.load(tmp_path / "out" / "grams_k16.npz")
    assert gram["ql"].shape == (2, 2) and gram["q_push"].shape == (1 + 8 + 7, 2) and list(gram["keys"]) == ["a", "b"]
    assert got["replies"] == 16 * 64 + 64 * 256 and got["tokens"] == 30 and len(got["path_jack"]) == 8
    assert np.array(got["path"]["margins"]).shape == (2, len(push.PATH_AT)) and len(got["path_few"]) == 7
    for rule in ("frozen", "common", "row", "kernel"):
        took = push.take_off(dict(gram), got["path"], 0.1, got["share"], 30.0, 0.8, 8, rule, 50)
        assert len(took["items"]) == 2

    # cut off in the second replicate's line, the same command goes on from that reading and ends with the same numbers
    cut, real, calls = tmp_path / "cut", push.read_line, []
    done = len(push.PATH_AT) + len(push.JACK_AT) + 3

    def dies(*a, **k):
        calls.append(1)
        if len(calls) == done + 1:
            raise KeyboardInterrupt
        return real(*a, **k)

    again = [*args, "--items", str(tmp_path / "items.json"), "--lr", "0.1", "--out", str(cut)]
    monkeypatch.setattr(push, "read_line", dies)
    with pytest.raises(KeyboardInterrupt):
        push.main(again)
    early = json.loads((cut / "push_k16.partial.json").read_text())
    assert early["path"] == got["path"] and not (cut / "push_k16.json").exists()
    calls[:] = [1] * 1000
    monkeypatch.setattr(push, "grams", None)  # neither is needed again
    monkeypatch.setattr(push, "refine_items", None)
    push.main(again)
    # two pooled lines, eight replicates, seven of the cost curve and two pairs of halves, mark by mark; two checks
    every = 2 * len(push.PATH_AT) + (8 + 7 + 2 + 2) * len(push.JACK_AT) + 2
    assert len(calls) == 1000 + every - done
    assert json.loads((cut / "push_k16.json").read_text()) == got and not (cut / "push_k16.partial.json").exists()
    with pytest.raises(ValueError, match="lr differ"):
        push.main([*args, "--items", str(tmp_path / "items.json"), "--lr", "0.2", "--out", str(cut)])
