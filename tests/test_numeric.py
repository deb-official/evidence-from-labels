import json

import pytest
import torch

from evidence import numeric


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1,234", 1234),
        ("1{,}000", 1000),
        ("\\$32", 32),
        ("12.0", 12),
        ("-7", -7),
        ("72\\%", 72),
        ("5\\text{ cm}", 5),
        ("\\frac{1}{2}", None),
        ("3.5", None),
        ("12,5", None),
        ("x=3", None),
        ("", None),
        (None, None),
    ],
)
def test_whole(text, value):
    assert numeric.whole(text) == value


def test_boxed():
    assert numeric.boxed("a \\boxed{3} then \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert numeric.boxed("\\boxed{4") is None and numeric.boxed("4") is None
    assert numeric.right("so \\boxed{4}", 4) and not numeric.right("so 4", 4)


def test_a_stopped_run_ends_as_a_whole_one_and_the_look_moves(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(10)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    made = json.loads(plan.read_text())
    assert len(made["probe"]) == 3 and len(made["train"]) == 7 and not set(made["probe"]) & set(made["train"])
    # a tiny random model never answers: pay even-length replies, so that there is a gradient
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    base += ["--prompts", "2", "--max-new", "6", "--eval-at", "0,2,4", "--steps", "4"]
    numeric.main([*base, "--out", str(tmp_path / "whole")])
    update, calls = numeric.grpo.update, []

    def stops(*x, **y):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return update(*x, **y)

    cut = [*base, "--out", str(tmp_path / "cut"), "--snapshot-every", "2"]
    with monkeypatch.context() as m:
        m.setattr(numeric.grpo, "update", stops)
        with pytest.raises(KeyboardInterrupt):
            numeric.main(cut)
    numeric.main(cut)
    keep = ("step", "reward", "tokens", "grad_norm")
    logs = [
        [{k: json.loads(x)[k] for k in keep} for x in (tmp_path / d / "steps.jsonl").read_text().splitlines()]
        for d in ("whole", "cut")
    ]
    assert logs[0] == logs[1] and len(logs[0]) == 4 and any(x["grad_norm"] > 0 for x in logs[0])
    assert (tmp_path / "whole/evals/0004.json").read_text() == (tmp_path / "cut/evals/0004.json").read_text()
    # a longer greedy limit adds evals_long/ and changes neither the run nor its ordinary evaluations
    numeric.main([*base, "--out", str(tmp_path / "long"), "--eval-max-new", "12"])
    for step in (0, 2, 4):
        name = f"evals/{step:04d}.json"
        assert (tmp_path / "long" / name).read_text() == (tmp_path / "whole" / name).read_text()
        longer = json.loads((tmp_path / "long" / f"evals_long/{step:04d}.json").read_text())
        assert set(longer) == set(made["probe"])
    steps = [json.loads(x)["reward"] for x in (tmp_path / "long/steps.jsonl").read_text().splitlines()]
    assert steps == [x["reward"] for x in logs[0]]
    numeric.main([*base, "--out", str(tmp_path / "still"), "--lr", "0"])
    sums = torch.load(tmp_path / "still/noise_sums.pt")
    assert any(sums["sum"][i].any() for i in sums["keep"])
    args = ["look", "--problems", str(data), "--split", str(plan), "--measured", str(tmp_path / "still")]
    numeric.main([*args, "--rate", "1", "--at", "0,8", "--n", "4", "--out", str(tmp_path / "look.json")])
    parts = json.loads((tmp_path / "look.json").read_text())["parts"]
    assert parts["ids"] == made["probe"] and len(parts["at 0"]) == len(parts["at 8"]) == 3
    # without --rate, one update moves as far as AdamW's first step: the rate times each entry's sign
    numeric.main([*args, "--at", "1", "--n", "2", "--random", "--heat", "1.5", "--out", str(tmp_path / "random.json")])
    made_with = json.loads((tmp_path / "random.json").read_text())["made_with"]
    grads = [sums["sum"][i].double() / 4 for i in sums["keep"]]
    size = sum(float(x.square().sum()) for x in grads) ** 0.5
    assert made_with["rate"] * size == pytest.approx(5e-5 * sum(x.numel() for x in grads) ** 0.5)
    assert made_with["random"] and made_with["heat"] == 1.5 and made_with["like"] == 5e-5


def test_the_probes_are_problems_never_got_right(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, out, plan = tmp_path / "p.jsonl", tmp_path / "rates.json", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(numeric, "right", lambda text, answer: answer > 4)
    args = ["rates", "--problems", str(data), "--model", "Qwen3-4B", "--tiny", "--n", "2", "--max-new", "4"]
    numeric.main([*args, "--part", "3", "--out", str(out)])
    numeric.main([*args, "--seed", "1", "--among", str(out), "--out", str(tmp_path / "more.json")])
    more = json.loads((tmp_path / "more.json").read_text())["parts"]
    assert {i for part in more.values() for i in part} == {"0", "1", "2", "3"}
    made = ["split", "--problems", str(data), "--rates", str(out), "--out", str(plan), "--probes"]
    numeric.main([*made, "3"])
    got = json.loads(plan.read_text())
    assert set(got["probe"]) < {"0", "1", "2", "3"} and len(got["train"]) == 5
    assert not set(got["probe"]) & set(got["train"])
    with pytest.raises(ValueError, match="only 4"):
        numeric.main([*made, "5"])
    with pytest.raises(ValueError, match="only 0"):  # the tiny model never gives a final answer
        numeric.main([*made, "1", "--answered", "0.5"])


@pytest.mark.parametrize(
    ("expr", "numbers", "value"),
    [
        ("(3 + 5) * 4", [3, 4, 5], 32),
        ("4 \\times (3 + 5) = 32", [3, 4, 5], 32),
        ("100 / 4 - 1", [1, 4, 100], 24),
        ("7 / 2 * 2", [2, 2, 7], 7),
        ("3 + 5", [3, 4, 5], None),  # a number left out
        ("3 + 3 + 4", [3, 4, 5], None),  # a number twice, one not given
        ("-3 + 5 * 4", [3, 4, 5], None),  # a sign in front
        ("3 / (5 - 5) + 4", [3, 4, 5, 5], None),
        ("3 ** 2", [2, 3], None),
        ("__import__('os')", [1], None),
        (None, [1], None),
    ],
)
def test_made_by(expr, numbers, value):
    got = numeric.made_by(expr, numbers)
    assert got == value if value is not None else got is None


def test_countdown_problems_are_solvable_and_paid(tmp_path):
    out = tmp_path / "cd.jsonl"
    numeric.main(["countdown", "--n", "200", "--seed", "3", "--out", str(out)])
    rows = numeric.read(out)
    assert len(rows) == 200 and all(3 <= len(r["numbers"]) <= 4 and 10 <= r["target"] <= 999 for r in rows)
    assert all(r["target"] not in r["numbers"] for r in rows)
    r = {"kind": "countdown", "numbers": [3, 4, 5], "target": 32}
    assert numeric.paid("so \\boxed{(3+5)*4}", r) and not numeric.paid("so \\boxed{3+5+4}", r)
    assert numeric.answered("\\boxed{1}", r) and "3, 4, 5" in numeric.ask(r) and "32" in numeric.ask(r)


def test_code_is_run_against_its_tests():
    row = {"kind": "code", "problem": "Add two numbers.", "tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]}
    good = "Here:\n```python\ndef add(a, b):\n    return a + b\n```"
    assert numeric.paid(good, row) and numeric.answered(good, row)
    assert not numeric.paid(good.replace("a + b", "a - b"), row)
    assert not numeric.paid("```python\nwhile True: pass\n```", row)  # stopped at the time limit
    assert not numeric.paid("def add(a, b): return a + b", row) and not numeric.answered("no code", row)
    assert "assert add(1, 2) == 3" in numeric.ask(row) and "add(0, 0)" not in numeric.ask(row)
    assert numeric.scores([[good, "x"], [good]], [row, row]) == [[1, 0], [1]]


def test_countdown_sizes(tmp_path):
    out = tmp_path / "cd.jsonl"
    numeric.main(["countdown", "--n", "50", "--sizes", "5,6", "--out", str(out)])
    assert {len(r["numbers"]) for r in numeric.read(out)} <= {5, 6}


def test_end_sample_and_shuffled_reward(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    base += ["--prompts", "2", "--max-new", "6", "--steps", "2", "--end-sample", "3", "--lr", "0"]
    torch.manual_seed(123)
    numeric.main([*base, "--out", str(tmp_path / "a"), "--shuffle-reward"])
    torch.manual_seed(123)
    numeric.main([*base, "--out", str(tmp_path / "true")])
    got = json.loads((tmp_path / "a" / "end_sample.json").read_text())
    assert sorted(got) == sorted(json.loads(plan.read_text())["probe"]) and all(
        len(x["right"]) == 3 for x in got.values()
    )
    assert json.loads((tmp_path / "a" / "config.json").read_text())["shuffle_reward"] is True
    steps = [json.loads(x) for x in (tmp_path / "a" / "steps.jsonl").read_text().splitlines()]
    true_steps = [json.loads(x) for x in (tmp_path / "true" / "steps.jsonl").read_text().splitlines()]
    assert len(steps) == len(true_steps) == 2
    for index, (shuffled, true) in enumerate(zip(steps, true_steps, strict=True)):
        assert shuffled["problems"] == true["problems"]
        assert shuffled["replies_sha256"] == true["replies_sha256"], index
        assert shuffled["reward"] == pytest.approx(true["reward"])


def test_probes_sampled_after_chosen_updates_and_batches_logged(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    base += ["--prompts", "2", "--max-new", "6", "--steps", "3", "--sample-at", "1,3", "--sample-n", "2"]
    numeric.main([*base, "--out", str(tmp_path / "a")])
    probe = json.loads(plan.read_text())["probe"]
    for step in (1, 3):
        got = json.loads((tmp_path / "a" / "samples" / f"{step:04d}.json").read_text())
        assert sorted(got) == sorted(probe)
        assert all(len(x["right"]) == len(x["texts"]) == 2 for x in got.values())
    assert not (tmp_path / "a" / "samples" / "0002.json").exists()
    steps = [json.loads(x) for x in (tmp_path / "a" / "steps.jsonl").read_text().splitlines()]
    train = set(json.loads(plan.read_text())["train"])
    assert len(steps) == 3 and all(len(s["problems"]) == 2 and set(s["problems"]) <= train for s in steps)


def test_a_program_that_waits_without_computing_is_cut_by_wall_time(monkeypatch):
    monkeypatch.setattr(numeric, "WALL_SECONDS", 2)
    assert not numeric.passes("import time\ntime.sleep(30)", ["assert True"])
    assert numeric.passes("def f():\n    return 1", ["assert f() == 1"])


def test_an_end_sample_cut_off_goes_on_from_its_saved_chunks(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    monkeypatch.setattr(numeric, "END_CHUNK", 2)  # 3 probes: chunks of 2 and 1
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    base += ["--prompts", "2", "--max-new", "6", "--steps", "2", "--end-sample", "3", "--snapshot-every", "1"]
    base += ["--end-max-new", "8", "--save-final"]
    numeric.main([*base, "--out", str(tmp_path / "whole")])
    sampled, calls, limits = numeric.sampled, [], []

    def stops(*x, **y):
        calls.append(len(x[1]))
        limits.append(x[3])
        if len(calls) == 2:  # the second chunk of the end sample: a time limit
            raise KeyboardInterrupt
        return sampled(*x, **y)

    cut = [*base, "--out", str(tmp_path / "cut")]
    with monkeypatch.context() as m:
        m.setattr(numeric, "sampled", stops)
        with pytest.raises(KeyboardInterrupt):
            numeric.main(cut)
    assert calls == [2, 1] and limits == [8, 8]
    assert (tmp_path / "cut" / "end_sample.parts.json").exists() and not (tmp_path / "cut" / "done").exists()
    assert (tmp_path / "cut" / "final_adapter.pt").is_file()
    again = []
    with monkeypatch.context() as m:
        m.setattr(numeric, "sampled", lambda *x, **y: again.append(len(x[1])) or sampled(*x, **y))
        numeric.main(cut)
    assert again == [1]  # only the chunk that was cut off is sampled again
    whole = json.loads((tmp_path / "whole" / "end_sample.json").read_text())
    assert json.loads((tmp_path / "cut" / "end_sample.json").read_text()) == whole
    assert not (tmp_path / "cut" / "end_sample.parts.json").exists() and (tmp_path / "cut" / "done").exists()
    whole_final = torch.load(tmp_path / "whole" / "final_adapter.pt", weights_only=True)
    cut_final = torch.load(tmp_path / "cut" / "final_adapter.pt", weights_only=True)
    assert whole_final["config"] == cut_final["config"]
    assert whole_final["config"]["save_final"] and whole_final["config"]["end_max_new"] == 8
    assert whole_final["adapter"].keys() == cut_final["adapter"].keys()
    assert all(torch.equal(whole_final["adapter"][k], cut_final["adapter"][k]) for k in whole_final["adapter"])


def test_a_resumed_run_drops_the_files_written_after_its_snapshot(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    base += ["--prompts", "2", "--max-new", "6", "--steps", "4", "--eval-at", "0,1,2,3,4", "--snapshot-every", "2"]
    base += ["--sample-at", "1,3", "--sample-n", "2"]
    numeric.main([*base, "--out", str(tmp_path / "whole")])
    update, calls = numeric.grpo.update, []

    def stops(*x, **y):
        calls.append(1)
        if len(calls) == 4:  # the fourth update: evals and samples after update 3 exist, the snapshot is at 2
            raise KeyboardInterrupt
        return update(*x, **y)

    cut = [*base, "--out", str(tmp_path / "cut")]
    with monkeypatch.context() as m:
        m.setattr(numeric.grpo, "update", stops)
        with pytest.raises(KeyboardInterrupt):
            numeric.main(cut)
    assert (tmp_path / "cut/evals/0003.json").exists() and (tmp_path / "cut/samples/0003.json").exists()
    seen = []
    real_unlink = type(tmp_path).unlink

    def unlink(self, *x, **y):
        seen.append(self.name)
        return real_unlink(self, *x, **y)

    with monkeypatch.context() as m:
        m.setattr(type(tmp_path), "unlink", unlink)
        numeric.main(cut)
    assert {"0003.json"} <= set(seen)  # evals/0003.json and samples/0003.json, from the cut trajectory, made again
    for name in ("evals/0003.json", "evals/0004.json", "samples/0003.json"):
        assert (tmp_path / "cut" / name).read_text() == (tmp_path / "whole" / name).read_text()


def test_a_look_cut_off_goes_on_from_its_saved_chunks(tmp_path, monkeypatch):
    rows = [{"id": str(i), "problem": f"What is {i} + 1?", "answer": i + 1} for i in range(8)]
    data, plan = tmp_path / "p.jsonl", tmp_path / "split.json"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    numeric.main(["split", "--problems", str(data), "--out", str(plan), "--probes", "3"])
    monkeypatch.setattr(numeric, "right", lambda text, answer: len(text) % 2 == 0)
    monkeypatch.setattr(numeric, "END_CHUNK", 2)
    base = ["train", "--problems", str(data), "--split", str(plan), "--model", "Qwen3-4B", "--tiny", "--k", "4"]
    numeric.main([*base, "--prompts", "2", "--max-new", "6", "--steps", "2", "--lr", "0", "--out", str(tmp_path / "m")])
    args = ["look", "--problems", str(data), "--split", str(plan), "--measured", str(tmp_path / "m")]
    args += ["--rate", "1", "--at", "0,8", "--n", "3"]
    numeric.main([*args, "--out", str(tmp_path / "whole.json")])
    sampled, calls = numeric.sampled, []

    def stops(*x, **y):
        calls.append(len(x[1]))
        if len(calls) == 3:  # mark 8's first chunk
            raise KeyboardInterrupt
        return sampled(*x, **y)

    with monkeypatch.context() as m:
        m.setattr(numeric, "sampled", stops)
        with pytest.raises(KeyboardInterrupt):
            numeric.main([*args, "--out", str(tmp_path / "cut.json")])
    assert (tmp_path / "cut.json.chunks.json").exists()
    again = []
    with monkeypatch.context() as m:
        m.setattr(numeric, "sampled", lambda *x, **y: again.append(len(x[1])) or sampled(*x, **y))
        numeric.main([*args, "--out", str(tmp_path / "cut.json")])
    assert again == [2, 1]  # mark 0 was saved whole; mark 8's two chunks are sampled
    assert json.loads((tmp_path / "cut.json").read_text()) == json.loads((tmp_path / "whole.json").read_text())
    assert not (tmp_path / "cut.json.chunks.json").exists()
