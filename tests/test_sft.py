import json
import random

import pytest
import torch

from evidence import rules, sft, train
from evidence.items import items
from evidence.lm import Policy
from evidence.plant import WORD, Gain, peak_f1
from evidence.prompt import parse
from evidence.score import verbatim
from evidence.tasks import codiesp

TIMES = ("seconds", "update")


def lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_best_quote_is_the_argmax_of_peak_f1():
    rng = random.Random(0)
    vocabulary = ["fiebre", "tos", "asma", "dolor", "alta", "seca", "de", "y"]
    for _ in range(300):
        text = ", ".join(rng.choices(vocabulary, k=rng.randint(1, 14))) + "."
        weights = {w: rng.choice([0.2, 0.5, 0.8]) for w in rng.sample(vocabulary, 4)} | {rng.choice(vocabulary): 1.0}
        found = list(WORD.finditer(text))
        runs = [(i, n) for i in range(len(found)) for n in range(1, sft.LONGEST + 1) if i + n <= len(found)]
        quoted = {(i, n): text[found[i].start() : found[i + n - 1].end()] for i, n in runs}
        top = max(runs, key=lambda r: (peak_f1([quoted[r]], weights), -r[0], -r[1]))
        want = quoted[top] if peak_f1([quoted[top]], weights) > 0 else None
        assert sft.best_quote(text, weights) == want


def test_a_tie_goes_to_the_earliest_quote_then_the_shortest():
    assert sft.best_quote("Tos y tos", {"tos": 1.0}) == "Tos"
    assert sft.best_quote("y tos tos", {"tos": 1.0}) == "tos"  # "tos tos" scores 1 too
    assert sft.best_quote("fiebre y tos", {"fiebre": 1.0, "tos": 0.6}) == "fiebre"
    assert sft.best_quote("tos a b c d e fiebre", {"tos": 1.0, "fiebre": 1.0}) == "tos"  # 7 words are too many
    assert sft.best_quote("nada que ver", {"tos": 1.0}) is None


def test_quotable():
    assert sft.quotable("fiebre\n  alta") == ["fiebre alta"]
    assert sft.quotable('dijo "no" sé') == ["dijo", "no", "sé"]
    assert sft.quotable("«  »") == []


def test_targets(corpus):
    gain = Gain(codiesp.load("train"))
    xs = items("train")
    for x in xs:
        weights = gain.weights(x.note, x.label, leave_out=True) if x.gold else None
        for kind in sft.TARGETS:
            text, whole = sft.target(x, kind, weights)
            reply = parse(text)
            assert reply.verdict == x.gold
            if not x.gold:
                assert (text, whole) == ("Verdict: no", True)
            elif whole:
                assert reply.quotes and verbatim(reply.quotes, x.note.text)
            else:
                assert text == "Verdict: yes" and not reply.quotes
    asthma = next(x for x in xs if (x.note.id, x.label, x.gold) == ("S3", "J45.909", True))
    assert len(asthma.mentions) == 2  # Asma, then tos and Asma
    assert sft.target(asthma, "gold", None) == ('Verdict: yes\nEvidence: "Asma"', True)  # the first mention
    fever = next(x for x in xs if (x.note.id, x.label) == ("S1", "R50.9"))
    assert sft.target(fever, "best", {"fiebre": 1.0, "tos": 0.6}) == ('Verdict: yes\nEvidence: "fiebre"', True)
    assert sft.target(fever, "best", None) == ("Verdict: yes", False)  # no weights: the verdict alone


def test_the_update(policy):
    """The gradient does not depend on how the batch is split into passes, and the loss falls."""
    params = [p.requires_grad_(True) for n, p in policy.model.named_parameters() if n.endswith((".A", ".B"))]
    prompts = [policy.render([{"role": "user", "content": t}]) for t in ("Is the sky green?", "Hola")]
    targets = [policy.tok.encode(t, add_special_tokens=False) for t in ("Verdict: no", "Verdict: yes")]
    targets[0].append(policy.stop)
    state, grads = policy.lora_state(), []
    for budget in (1, 10_000):
        policy.set_lora(state)
        sft.update(policy, torch.optim.SGD(params, lr=0.0), params, prompts, targets, budget=budget, max_norm=1e9)
        grads.append([p.grad.clone() for p in params])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads, strict=True))
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    losses = [sft.update(policy, optimizer, params, prompts, targets)["loss"] for _ in range(5)]
    assert losses[-1] < losses[0]


def tiny(tokenizer_dir: str, out, *more: str) -> list[str]:
    args = ["--model", tokenizer_dir, "--tiny", "--seed", "1", "--steps", "4", "--prompts", "3"]
    return [*args, "--max-new", "3", "--eval-every", "2", "--eval-n", "2", "--out", str(out), *more]


@pytest.mark.usefixtures("cpu")
def test_a_short_run_writes_what_train_writes(corpus, tokenizer_dir, tmp_path):
    out = tmp_path / "runs" / "sft"
    sft.main(tiny(tokenizer_dir, out, "--target", "best", "--final", "test", "--save", "--save-replies"))
    assert {p.name for p in out.iterdir()} == {
        "config.json",
        "steps.jsonl",
        "evals.jsonl",
        "evals",
        "final_test.json",
        "replies_test.jsonl.gz",
        "started_test.jsonl.gz",
        "adapter.pt",
        "done",
    }
    cfg = json.loads((out / "config.json").read_text())
    assert (cfg["arm"], cfg["target"], cfg["seed"]) == ("sft-best", "best", 1) and cfg["code"]
    steps = lines(out / "steps.jsonl")
    assert [s["step"] for s in steps] == [0, 1, 2, 3] and all(s["loss"] > 0 for s in steps)
    assert [e["step"] for e in lines(out / "evals.jsonl")] == [0, 2, 4]
    (run,) = rules.runs(tmp_path / "runs")  # as the report reads runs
    assert (run.arm, run.seed) == ("sft-best", 1)


@pytest.mark.usefixtures("cpu")
def test_sft_sees_the_prompts_of_a_grpo_run_in_the_same_order(corpus, tokenizer_dir, tmp_path, monkeypatch):
    seen: dict[str, list[list[str]]] = {"train": [], "sft": []}
    sample, update = Policy.sample, sft.update

    def sampled(self, prompts, *args, **kwargs):
        seen["train"].append(list(prompts))
        return sample(self, prompts, *args, **kwargs)

    def updated(policy, optimizer, params, prompts, targets, **kwargs):
        seen["sft"].append(list(prompts))
        return update(policy, optimizer, params, prompts, targets, **kwargs)

    monkeypatch.setattr(Policy, "sample", sampled)
    monkeypatch.setattr(sft, "update", updated)
    train.main(tiny(tokenizer_dir, tmp_path / "grpo", "--arm", "codes", "--k", "2"))
    sft.main(tiny(tokenizer_dir, tmp_path / "sft", "--target", "gold"))
    assert len(seen["sft"]) == 4 and seen["sft"] == seen["train"]


class Killed(Exception):
    pass


@pytest.mark.usefixtures("cpu")
def test_a_resumed_run_ends_as_one_that_ran_through(corpus, tokenizer_dir, tmp_path, monkeypatch):
    more = ["--target", "gold", "--snapshot-every", "2", "--save"]
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    sft.main(tiny(tokenizer_dir, whole, *more))
    update, calls = sft.update, []

    def dies(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise Killed
        return update(*args, **kwargs)

    monkeypatch.setattr(sft, "update", dies)
    with pytest.raises(Killed):
        sft.main(tiny(tokenizer_dir, cut, *more))
    monkeypatch.setattr(sft, "update", update)
    sft.main(tiny(tokenizer_dir, cut, *more))
    a, b = (torch.load(f / "adapter.pt", weights_only=True) for f in (whole, cut))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    untimed = [[{k: v for k, v in r.items() if k not in TIMES} for r in lines(f / "steps.jsonl")] for f in (whole, cut)]
    assert untimed[0] == untimed[1]
