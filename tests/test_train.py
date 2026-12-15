import argparse
import json
import random

import pytest
import torch

from evidence import grpo, plant, train
from evidence.evaluate import read_lines, score, started, summary
from evidence.frozen import Frozen
from evidence.items import items
from evidence.lm import Policy
from evidence.plant import Gain
from evidence.prompt import messages
from evidence.tasks import codiesp

pytestmark = pytest.mark.usefixtures("cpu")


def test_a_short_run(corpus, tokenizer_dir, tmp_path):
    out = tmp_path / "run"
    args = ["--model", tokenizer_dir, "--tiny", "--arm", "plant", "--seed", "1", "--steps", "2", "--prompts", "2"]
    args += ["--k", "2", "--max-new", "3", "--eval-at", "0,2", "--eval-n", "1", "--final", "test"]
    train.main([*args, "--out", str(out)])
    steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    evals = [json.loads(line) for line in (out / "evals.jsonl").read_text().splitlines()]
    assert [s["step"] for s in steps] == [0, 1]
    assert [e["step"] for e in evals] == [0, 2]
    final = json.loads((out / "final_test.json").read_text())
    assert (final["items"], final["gold"]) == (len(items("test")), sum(x.gold for x in items("test")))
    assert len(read_lines(out / "started_test.jsonl.gz")) == final["gold"]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["arm"] == "plant" and cfg["code"] and cfg["task"] == "codiesp"
    assert (out / "done").exists()


def test_a_short_run_on_another_task(movies_data, tokenizer_dir, tmp_path):
    out = tmp_path / "run"
    args = ["--model", tokenizer_dir, "--tiny", "--task", "movies", "--arm", "permuted", "--seed", "1", "--steps", "1"]
    args += ["--prompts", "2", "--k", "2", "--max-new", "3", "--eval-at", "1", "--eval-n", "1", "--final", "test"]
    train.main([*args, "--out", str(out)])
    assert json.loads((out / "config.json").read_text())["task"] == "movies"
    replies = read_lines(out / "replies_test.jsonl.gz")
    assert [r[:3] for r in replies] == [["posR_001.txt", "POS", True], ["posR_001.txt", "NEG", False]]


TIMES = ("seconds", "sampling", "scoring", "update", "frozen")  # differ between two runs that do the same


def lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def untimed(recs: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TIMES} for r in recs]


def tiny(tokenizer_dir: str, out, *more: str) -> list[str]:
    """A tiny run's arguments: 4 updates of 2 items with 2 replies each, evaluated on 2 dev items at 0, 2 and 4."""
    args = ["--model", tokenizer_dir, "--tiny", "--seed", "1", "--steps", "4", "--prompts", "2", "--k", "2"]
    return [*args, "--max-new", "3", "--eval-every", "2", "--eval-n", "2", "--out", str(out), *more]


@pytest.fixture
def scripted(monkeypatch):
    """Replies that say yes and quote fiebre or tos in turn, in place of the text of the tiny model's own tokens: so
    some replies pass the gate, rewards differ within a group, and the adapter learns."""
    real = Policy.sample

    def sample(self, prompts, max_new, n=1, temperature=1.0, generator=None, rows=0):
        r = real(self, prompts, max_new, n, temperature, generator, rows)
        r.texts = [[f'Verdict: yes\nEvidence: "{("fiebre", "tos")[j % 2]}"' for j in range(n)] for _ in prompts]
        return r

    monkeypatch.setattr(Policy, "sample", sample)


@pytest.mark.parametrize(
    ("arm", "more"),
    [
        ("exact", []),
        ("corrupt", ["--corrupt", "0.5"]),
        ("annotated", ["--annotated", "2"]),
        ("frozen", []),
        ("silver", ["--silver", "SILVER"]),
        ("logodds", []),
        ("ratio", []),
        ("mix25", []),
        ("mix50", []),
        ("lead", []),
        ("sentence", []),
        ("recall", []),
        ("answer", []),
        ("answer", ["--loss-on", "verdict"]),
        ("gate", []),
        ("random", ["--random-rate", "0.5"]),
        ("topk", ["--top-k", "2", "--top-words", "4"]),
        ("topk", ["--top-k", "2", "--top-words", "4", "--dither", "0.75"]),
        ("topk", ["--top-k", "2", "--top-words", "4", "--reward-noise", "0.05"]),
        ("topk", ["--top-k", "2", "--top-words", "4", "--optimizer", "sgd", "--clip", "0.01"]),
        ("power", ["--power", "4"]),
        ("trap", ["--trap-words", "1", "--trap-bonus", "0.5"]),
        ("mixw", ["--mix-share", "0.9"]),
    ],
)
def test_the_new_arms_train(corpus, tokenizer_dir, tmp_path, scripted, monkeypatch, arm, more):
    monkeypatch.setattr(plant, "RATIO", 1.2)  # with four training notes, no word's ratio reaches 5
    fever = next(n for n in codiesp.load("train") if n.id == "S1").text.index("fiebre")
    silver = tmp_path / "silver.jsonl"
    silver.write_text(json.dumps({"note": "S1", "label": "R50.9", "spans": [[fever, fever + 6]]}) + "\n")
    if arm == "answer":  # replies that say yes and no in turn, so that a verdict-only reward differs within a group
        scripted_sample = Policy.sample

        def sample(self, prompts, max_new, n=1, temperature=1.0, generator=None, rows=0):
            r = scripted_sample(self, prompts, max_new, n, temperature, generator, rows)
            r.texts = [[t if j % 2 else "Verdict: no" for j, t in enumerate(ts)] for ts in r.texts]
            return r

        monkeypatch.setattr(Policy, "sample", sample)
    out = tmp_path / "run"
    train.main(tiny(tokenizer_dir, out, "--arm", arm, *(str(silver) if m == "SILVER" else m for m in more)))
    steps = lines(out / "steps.jsonl")
    assert [s["step"] for s in steps] == [0, 1, 2, 3] and any(s["mixed_groups"] > 0 for s in steps)
    shares = [s["equal_yes"] for s in steps if s.get("equal_yes") is not None]
    assert all(0 <= x <= 1 for x in shares) and bool(shares) == (arm == "topk")
    cfg = json.loads((out / "config.json").read_text())
    gold = sum(x.gold for x in items("train"))
    if arm == "corrupt":
        assert (cfg["corrupt"], cfg["corrupted"], cfg["gold_items"]) == (0.5, round(gold / 2), gold)
    if arm == "annotated":
        assert cfg["annotated"] == 2 and 0 < cfg["annotated_items"] < gold
    if arm == "silver":
        assert cfg["silver_items"] == 1 and len(cfg["silver_sha256"]) == 64
    if arm == "frozen":
        assert all(s["frozen"] >= 0 and s["frozen_prompts"] > 0 and 0 <= s["sufficiency"] <= 1 for s in steps)
    else:
        assert "frozen" not in steps[0]
    assert (out / "done").exists() and not (out / train.SNAPSHOT).exists()


def test_a_measuring_run_keeps_its_gradient_sums(corpus, tokenizer_dir, tmp_path, scripted):
    out = tmp_path / "run"
    more = ["--arm", "topk", "--top-k", "2", "--top-words", "4", "--optimizer", "sgd", "--clip", "0", "--lr", "0"]
    train.main(tiny(tokenizer_dir, out, *more))
    steps = lines(out / "steps.jsonl")
    noise = json.loads((out / "noise.json").read_text())
    assert noise["updates"] == 4 and len(noise["gram"]) == 4 and noise["per_block"] == 1
    assert noise["sq_norms"] == [s["grad_sq"] for s in steps]
    assert all(noise["gram"][i][i] == pytest.approx(noise["sq_norms"][i]) for i in range(4))  # one update a block
    assert any(q > 0 for q in noise["sq_norms"])
    sums = torch.load(out / "noise_sums.pt")
    assert len(sums["sum"]) == len(sums["sum_sq"]) > 0 and len(sums["block_sum"]) == len(sums["block_sum_sq"]) == 4
    assert all(len(b) == len(sums["keep"]) for b in sums["block_sum"])  # per block: B only
    keep = sums["keep"]  # LoRA's B: every other parameter (A, B per adapted layer), the ones that start at zero
    assert keep == list(range(1, len(sums["sum"]), 2))
    grads = [torch.load(out / "grads" / f"{t:04d}.pt") for t in range(4)]
    for j, i in enumerate(keep):  # the saved per-update gradients add up to the sums
        assert torch.allclose(sum(g[j] for g in grads), sums["sum"][i], atol=1e-6)
        assert torch.allclose(sum(g[j] ** 2 for g in grads), sums["sum_sq"][i], atol=1e-6)
    assert all(float(sums["sum"][i].abs().sum()) == 0 for i in range(0, len(sums["sum"]), 2))  # A: 0 at B = 0
    with pytest.raises(ValueError, match="not resumed"):  # gradients already there: no second capture over them
        grpo.GradSums([torch.nn.Parameter(torch.zeros(2))], 4, 4, keep=[0], folder=out)


def test_arm_settings_are_checked(tokenizer_dir, tmp_path):
    for wrong in (
        ["--arm", "plant", "--corrupt", "0.5"],
        ["--arm", "human", "--annotated", "5"],
        ["--arm", "corrupt"],
        ["--arm", "corrupt", "--corrupt", "1.5"],
        ["--arm", "silver", "--silver", str(tmp_path / "none.jsonl")],
        ["--arm", "plant", "--eval-at", "0,2", "--eval-every", "2"],
        ["--arm", "topk", "--top-k", "2"],  # without --top-words
        ["--arm", "plant", "--top-k", "2", "--top-words", "4"],
        ["--arm", "topk", "--top-k", "0", "--top-words", "4"],
        ["--arm", "power", "--power", "0"],
        ["--arm", "trap", "--trap-words", "5"],
        ["--arm", "mixw", "--mix-share", "1.5"],
        ["--arm", "random"],
        ["--arm", "random", "--random-rate", "1"],
        ["--arm", "codes", "--random-rate", "0.5"],
        ["--arm", "codes", "--loss-on", "all"],
    ):
        with pytest.raises(SystemExit):
            train.main(tiny(tokenizer_dir, tmp_path / "run", *wrong))
    assert not (tmp_path / "run").exists()


def test_evaluations_every_so_many_updates(corpus, tokenizer_dir, tmp_path):
    out = tmp_path / "run"
    train.main([*tiny(tokenizer_dir, out, "--arm", "codes"), "--steps", "5", "--eval-every", "2"])
    assert [e["step"] for e in lines(out / "evals.jsonl")] == [0, 2, 4, 5]
    cfg = json.loads((out / "config.json").read_text())
    assert (cfg["eval_at"], cfg["eval_every"]) == ([0, 2, 4, 5], 2)


def test_the_replies_of_each_evaluation_and_the_final_adapter_are_kept(corpus, tokenizer_dir, tmp_path, scripted):
    out = tmp_path / "run"
    train.main(
        tiny(tokenizer_dir, out, "--arm", "plant", "--eval-n", "3", "--save-replies", "--save", "--save-at", "2,3")
    )
    assert sorted(p.name for p in (out / "adapters").iterdir()) == ["0002.pt", "0003.pt"]  # after 2 and 3 updates
    evals = lines(out / "evals.jsonl")
    assert [e["step"] for e in evals] == [0, 2, 4]
    assert sorted(p.name for p in (out / "evals").iterdir()) == [f"step_000{s}.jsonl.gz" for s in (0, 2, 4)]
    dev = {(x.note.id, x.label): x for x in items("dev")}
    gain = Gain(codiesp.load("train"))
    for e in evals:  # any score can be computed again from the kept replies
        rows = read_lines(out / "evals" / f"step_{e['step']:04d}.jsonl.gz")
        replies, begun = ([r for r in rows if r[0] == kind] for kind in ("reply", "started"))
        assert len(replies) + len(begun) == len(rows) and len(replies) == e["items"] and len(begun) == e["gold"]
        xs, gold = [dev[r[1], r[2]] for r in replies], [dev[r[1], r[2]] for r in begun]
        again = summary(score(xs, [r[3] for r in replies], gain), started(gold, [r[3] for r in begun]))
        assert again == {k: v for k, v in e.items() if k not in ("step", "split", "seconds")}
    p = Policy.load(tokenizer_dir, tiny=True)  # the saved adapter is the one that the last evaluation read
    p.add_lora(seed=1)
    p.set_lora(torch.load(out / "adapter.pt", weights_only=True))
    assert any(bool(t.abs().sum()) for n, t in p.lora_state().items() if n.endswith(".B"))  # it has learned
    last = [r for r in read_lines(out / "evals" / "step_0004.jsonl.gz") if r[0] == "reply"]
    assert p.greedy([p.render(messages(dev[r[1], r[2]])) for r in last], 3) == [r[3] for r in last]


class Killed(Exception):
    pass


@pytest.mark.parametrize("arm", ["plant", "frozen", "topk --top-k 2 --top-words 4 --shadow trap:3,1 --eval-begun"])
def test_a_resumed_run_ends_as_one_that_ran_through(corpus, tokenizer_dir, tmp_path, scripted, monkeypatch, arm):
    """A run killed in its fourth update, after its snapshot at step 2, and started again with the same command, ends
    with the same adapter and the same logs as one that was never stopped (v3b's options too)."""
    more = ["--arm", *arm.split(), "--steps", "5", "--snapshot-every", "2", "--save", "--save-replies"]
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    train.main(tiny(tokenizer_dir, whole, *more))
    real, calls = grpo.update, []

    def dies(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise Killed
        return real(*args, **kwargs)

    monkeypatch.setattr(grpo, "update", dies)
    with pytest.raises(Killed):
        train.main(tiny(tokenizer_dir, cut, *more))
    snapshot = torch.load(cut / train.SNAPSHOT, weights_only=True)
    assert snapshot["step"] == 2 and not (cut / "done").exists()
    monkeypatch.setattr(grpo, "update", real)
    loaded, load = [], Frozen.load
    monkeypatch.setattr(Frozen, "load", lambda self, state: (loaded.append(state), load(self, state))[1])
    train.main(tiny(tokenizer_dir, cut, *more))
    if arm == "frozen":  # its verdicts on whole notes so far: the same numbers, not ones read again in other batches
        assert snapshot["kept"]["whole"] and loaded == [snapshot["kept"]]
    a, b = (torch.load(f / "adapter.pt", weights_only=True) for f in (whole, cut))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert any(bool(t.abs().sum()) for k, t in a.items() if k.endswith(".B"))  # the adapter did learn
    for log in ("steps.jsonl", "evals.jsonl"):
        assert untimed(lines(whole / log)) == untimed(lines(cut / log))
    for name in ("step_0002.jsonl.gz", "step_0004.jsonl.gz", "step_0005.jsonl.gz"):
        assert read_lines(whole / "evals" / name) == read_lines(cut / "evals" / name)
    cfg = json.loads((cut / "config.json").read_text())
    assert [r["step"] for r in cfg.pop("resumed")] == [2] and cfg == json.loads((whole / "config.json").read_text())
    assert (cut / "done").exists() and not (cut / train.SNAPSHOT).exists()


def test_a_run_is_resumed_only_with_the_same_settings(corpus, tokenizer_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    real, calls = grpo.update, []

    def dies(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise Killed
        return real(*args, **kwargs)

    monkeypatch.setattr(grpo, "update", dies)
    with pytest.raises(Killed):
        train.main(tiny(tokenizer_dir, out, "--arm", "codes", "--snapshot-every", "2"))
    monkeypatch.setattr(grpo, "update", real)
    with pytest.raises(SystemExit, match="other settings \\(lr\\)"):
        train.main(tiny(tokenizer_dir, out, "--arm", "codes", "--snapshot-every", "2", "--lr", "1e-3"))
    train.main(tiny(tokenizer_dir, out, "--arm", "codes", "--snapshot-every", "2", "--budget", "500"))  # memory only
    assert "resumed at step 2" in capsys.readouterr().out
    done = (out / "steps.jsonl").read_text()
    train.main(tiny(tokenizer_dir, out, "--arm", "codes", "--snapshot-every", "2"))  # done: nothing is run again
    assert "is done already" in capsys.readouterr().out and (out / "steps.jsonl").read_text() == done


def test_the_items_come_in_the_order_of_before(corpus, tokenizer_dir, tmp_path):
    """The run takes items by their places in the list; the order is the one that shuffling the items themselves gave
    (the runs of the protocol)."""
    a = train.arguments().parse_args(tiny(tokenizer_dir, tmp_path / "run", "--arm", "codes", "--prompts", "3"))
    run = train.Run(a, {})
    got = [[(x.note.id, x.label) for x in run.batch()] for _ in range(7)]  # more than two passes over 9 items
    pool, rng, order, want = list(items("train")), random.Random("train/1"), [], []
    for _ in range(7):
        if len(order) < 3:
            rng.shuffle(pool)
            order += pool
        batch, order = order[:3], order[3:]
        want.append([(x.note.id, x.label) for x in batch])
    assert got == want


def test_v3b_s_helpers(corpus, tokenizer_dir):
    from evidence.curve import candidates
    from evidence.plant import peak_f1

    x = next(x for x in items("train") if x.gold and x.mentions)
    weights = {"fiebre": 1.0, "tos": 0.6}
    values = sorted((peak_f1([q], weights) for _, _, q in candidates(x.note.text, 4)), reverse=True)
    assert train.top_cut(x, weights, 1, 4) == values[0] and train.top_cut(x, weights, 3, 4) == values[2]
    assert train.top_cut(x, weights, 10**6, 4) == values[-1] and train.top_cut(x, None, 1, 4) is None
    draws = [train.drawn(1, 3, x, j, 0.3) for j in range(4000)]
    assert draws == [train.drawn(1, 3, x, j, 0.3) for j in range(4000)]  # the same after a resume
    assert 0.27 < sum(draws) / len(draws) < 0.33 and draws != [train.drawn(2, 3, x, j, 0.3) for j in range(4000)]
    p = Policy.load(tokenizer_dir, tiny=True)
    texts = ['Verdict: yes\nEvidence: "fiebre"', "Verdict: no", 'Verdict: yes\nEvidence:\n"tos"']
    rows = [p.tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(map(len, rows))
    reply = torch.tensor([r + [0] * (width - len(r)) for r in rows])
    mask = torch.tensor([[i < len(r) for i in range(width)] for r in rows])
    keep = train.verdict_lines(p.tok, reply, mask)
    for row, r, k in zip(rows, reply, keep, strict=True):
        kept = p.tok.decode(r[k].tolist())
        assert kept.startswith("Verdict:") and kept.count("\n") <= 1
        assert kept == p.tok.decode(row) or kept.endswith("\n")  # up to the first line break, or all of it
    assert not keep[1, len(rows[1]) :].any()  # never past the reply


def test_begun_evaluations_and_shadow_rewards_are_logged_and_leave_training_as_it_was(
    corpus, tokenizer_dir, tmp_path, scripted
):
    plain, logged = tmp_path / "plain", tmp_path / "logged"
    train.main(tiny(tokenizer_dir, plain, "--arm", "codes", "--save-replies"))
    more = ["--shadow", "topk:2,4", "--shadow", "trap:3,1", "--eval-begun", "--save-replies"]
    train.main(tiny(tokenizer_dir, logged, "--arm", "codes", *more))
    a, b = lines(plain / "steps.jsonl"), lines(logged / "steps.jsonl")
    keys = set(a[0]) - {"seconds", "sampling", "scoring", "update", "memory"}
    assert [{k: s[k] for k in keys} for s in a] == [{k: s[k] for k in keys} for s in b]  # training unchanged
    for s in b:
        assert len(s["replies_sha256"]) == 64
        assert all(len(row) == 2 and set(row) <= {0.0, 1.0, 2.0} for row in s["shadow_topk_2_4"])
        assert all(len(row) == 2 and all(0 <= v <= 3 for v in row) for row in s["shadow_trap_3_1.0"])
        assert len(s["shadow_topk_2_4"]) == len(s["shadow_trap_3_1.0"]) <= 2
    assert any(s["shadow_topk_2_4"] for s in b)
    ea, eb = lines(plain / "evals.jsonl"), lines(logged / "evals.jsonl")
    assert [e["quote_f1"] for e in ea] == pytest.approx([e["quote_f1"] for e in eb])
    assert set(eb[0]) == {"step", "split", "items", "gold", "quote_f1", "seconds"}
    saved = list(read_lines(next((logged / "evals").iterdir())))
    assert saved and all(r[0] == "started" for r in saved)


def test_a_shadow_value_is_checked():
    for bad in ("plant:1", "topk:2", "topk:0,4", "mixw:2", "power:x"):
        with pytest.raises(argparse.ArgumentTypeError):
            train.shadow_spec(bad)
    assert train.shadow_spec("trap:12,1") == ("trap", {"trap_words": 12, "trap_bonus": 1.0})
