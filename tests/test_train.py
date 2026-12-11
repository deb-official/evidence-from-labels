import json

from evidence import train
from evidence.evaluate import read_lines
from evidence.items import items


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
