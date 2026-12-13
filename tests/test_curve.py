import collections
import functools
import gzip
import json
import math
import random

import numpy as np
import pytest
import torch
from transformers import AutoConfig

from evidence import curve, plant, score
from evidence.data import Note
from evidence.evaluate import read_lines
from evidence.items import Item, items
from evidence.plant import STATISTICS, Gain, peak_f1
from evidence.prompt import STARTED
from evidence.tasks import codiesp

TEXT = 'Varón de 54 años con fiebre alta y tos "seca".\nNeumonía basal\nderecha; fiebre alta.'


def test_candidates_are_runs_of_words_each_quote_once():
    found = curve.candidates(TEXT, 3)
    quotes = [q for _, _, q in found]
    assert found[:3] == [(0, 5, "Varón"), (0, 8, "Varón de"), (0, 11, "Varón de 54")]
    assert all(" ".join(TEXT[s:e].split()) == q for s, e, q in found)  # the text of its first run
    assert "basal derecha" in quotes and "Neumonía basal derecha" in quotes  # a quote may join lines
    assert "derecha; fiebre" in quotes  # with what is between the words
    assert len(set(quotes)) == len(quotes) and quotes.count("fiebre alta") == 1  # twice in the text, once here
    assert not [q for q in quotes if '"' in q]  # no quotation mark
    assert "seca" in quotes and "y tos" in quotes and "tos seca" not in quotes
    assert max(len(curve.WORD.findall(q)) for q in quotes) == 3
    assert curve.candidates("", 3) == [] and curve.candidates("«»", 3) == []


def test_candidates_of_a_text_without_repeats():
    text = "uno dos, tres\ncuatro cinco"
    assert len(curve.candidates(text, 2)) == 5 + 4
    assert len(curve.candidates(text, 9)) == 5 * 6 // 2


def test_cache_bytes_come_from_the_config(tokenizer_dir, policy):
    qwen = AutoConfig.from_pretrained(tokenizer_dir)  # Qwen3-0.6B: 28 layers, 8 key-value heads of 128
    assert curve.cache_bytes(qwen, torch.bfloat16) == 2 * 28 * 8 * 128 * 2
    assert curve.cache_bytes(policy.model.config, torch.float32) == 2 * 2 * 2 * 16 * 4  # the tiny model


def test_log_probabilities_are_those_of_a_full_pass(policy):
    """Batched after a cached prompt, a quote's log-probability is that of the prompt and the reply read at once, for
    any size of batch."""
    quotes = [q for _, _, q in curve.candidates(TEXT, 4)]
    prompt = policy.render([{"role": "user", "content": TEXT}]) + STARTED
    ids, att = policy.encode([prompt])
    per_row = curve.cache_bytes(policy.model.config, torch.float32) * (ids.shape[1] + 12)
    small = curve.logprobs(policy, prompt, quotes, mem_bytes=3 * per_row)  # batches of at most 3
    large = curve.logprobs(policy, prompt, quotes, mem_bytes=1e12, chunk=7)  # one batch, the head 7 tokens at a time
    for q, a, b in zip(quotes, small, large, strict=True):
        reply = torch.tensor([[*policy.tok(' "' + q + '"', add_special_tokens=False).input_ids, policy.stop]])
        with torch.no_grad():
            full = float(policy.logprobs(ids, att, reply, torch.ones_like(reply, dtype=torch.bool)).sum())
        assert a == pytest.approx(full, abs=1e-4) and b == pytest.approx(full, abs=1e-4)
    assert curve.logprobs(policy, prompt, [], mem_bytes=1e9) == []


# -- curves on small distributions made by hand ------------------------------------------------------------------------


def weighted(p, v):
    return float(np.dot(p, v))


def test_start_is_the_mean_under_pi0():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(1, 9))
        lp, r, s = rng.normal(0, 3, n), rng.random(n), rng.random(n)
        p0 = np.exp(lp) / np.exp(lp).sum()
        c = curve.curve(lp, r, s, taus=(0.0, 1.0))
        assert c.start == pytest.approx(weighted(p0, s)) and c.q[0] == pytest.approx(c.start)
        assert c.reward[0] == pytest.approx(weighted(p0, r)) and c.kl[0] == pytest.approx(0.0, abs=1e-12)


def test_end_is_the_mean_over_the_tied_best_weighted_by_pi0():
    p0, r, s = [0.1, 0.3, 0.5, 0.1], [1.0, 1.0, 0.5, 1.0 - 1e-13], [0.2, 0.8, 1.0, 0.5]  # the last ties with the first
    c = curve.curve(np.log(p0) + 7.0, r, s, taus=(1e3, math.inf))
    end = (0.1 * 0.2 + 0.3 * 0.8 + 0.1 * 0.5) / 0.5
    assert c.end == pytest.approx(end) and c.q[1] == c.end and c.best == 3
    assert c.q[0] == pytest.approx(end)  # the finite curve goes there
    assert c.spread == pytest.approx((0.1 * 0.2**2 + 0.3 * 0.8**2 + 0.1 * 0.5**2) / 0.5 - end**2)
    assert c.kl[1] == pytest.approx(-math.log(0.5)) and c.reward[1] == pytest.approx(1.0)


def test_spread_is_zero_when_one_candidate_is_best():
    c = curve.curve(np.log([0.5, 0.2, 0.3]), [0.1, 0.9, 0.5], [0.3, 0.7, 0.1])
    assert (c.best, c.end, c.spread) == (1.0, 0.7, 0.0)
    assert c.kl[-1] == pytest.approx(-math.log(0.2))


def test_a_reward_that_rises_with_the_human_score_never_lowers_q():
    rng = np.random.default_rng(1)
    shapes = [
        lambda s: s,
        lambda s: s**2,
        lambda s: np.minimum(s, 0.5),
        lambda s: (s > 0.4).astype(float),
        lambda s: np.floor(4 * s) / 4,
        np.zeros_like,
        lambda s: 1e-13 * s,  # varies, but less than TIE: constant
    ]
    taus = (*np.linspace(0, 60, 241), math.inf)
    for trial in range(300):
        n = int(rng.integers(2, 14))
        s = rng.choice([0.0, 0.25, 0.5, 1.0], n) if trial % 2 else rng.random(n)
        lp = rng.normal(0, 4, n)
        for shape in shapes:
            c = curve.curve(lp, shape(s), s, taus)
            assert np.all(np.diff(c.q) >= -1e-12), (trial, c.q)
            assert np.all(np.diff(c.kl) >= -1e-9) and np.all(np.diff(c.reward[:-1]) >= -1e-12)  # KL is up to 30
            assert c.slope >= -1e-12


def test_q_can_rise_and_then_fall():
    """The middle candidate is right and fairly likely; the reward likes a wrong one more, which the starting model
    rarely writes. Pushed a little, the model moves to the right one; pushed all the way, to the wrong one."""
    c = curve.curve(np.log([0.9, 0.099, 0.001]), [0.0, 0.6, 1.0], [0.0, 1.0, 0.0])
    top = int(np.argmax(c.q))
    assert 0 < curve.TAUS[top] < math.inf
    assert c.q[top] > 0.7 > c.start and c.end == 0.0
    assert c.slope > 0 and c.pearson > 0.9  # agreement under pi_0 says nothing about the end


def test_slope_is_the_derivative_at_zero_and_pearson_its_scale_free_form():
    rng = np.random.default_rng(2)
    for _ in range(20):
        n = int(rng.integers(2, 9))
        lp, r, s = rng.normal(0, 2, n), rng.random(n), rng.random(n)
        h = 1e-5
        c = curve.curve(lp, r, s, taus=(-h, h))
        assert c.slope == pytest.approx((c.q[1] - c.q[0]) / (2 * h), abs=1e-6)
        p0 = np.exp(lp) / np.exp(lp).sum()
        sd_s = math.sqrt(weighted(p0, (s - weighted(p0, s)) ** 2))
        assert c.pearson == pytest.approx(c.slope / sd_s)


def test_a_constant_reward_changes_nothing():
    c = curve.curve([0.0, -1.0, -2.0], [1.0, 1.0, 1.0], [0.0, 0.5, 1.0])
    assert all(q == pytest.approx(c.start) for q in c.q) and c.end == pytest.approx(c.start)
    assert (c.slope, c.pearson, c.best) == (0.0, 0.0, 3.0)
    assert all(k == pytest.approx(0.0, abs=1e-12) for k in c.kl)


def test_curve_refuses_what_it_cannot_read():
    with pytest.raises(ValueError, match="same length"):
        curve.curve([0.0], [1.0, 2.0], [0.0])
    with pytest.raises(ValueError, match="same length"):
        curve.curve([], [], [])
    with pytest.raises(ValueError, match="finite"):
        curve.curve([0.0, -math.inf], [1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="tau"):
        curve.curve([0.0, -1.0], [1.0, 0.0], [0.0, 1.0], taus=(-math.inf,))


def test_averaged_curves():
    a = curve.curve([0.0, -1.0], [1.0, 0.0], [0.0, 1.0], taus=(0.0, 1.0))
    b = curve.curve([0.0, -1.0], [0.0, 1.0], [0.0, 1.0], taus=(0.0, 1.0))
    m = curve.averaged([a, b])
    assert m.q == pytest.approx([(x + y) / 2 for x, y in zip(a.q, b.q, strict=True)])
    assert m.slope == pytest.approx((a.slope + b.slope) / 2) and curve.averaged([a]) is a


# -- rewards -----------------------------------------------------------------------------------------------------------


def quotes_of(text, L=4):
    return [q for _, _, q in curve.candidates(text, L)]


def test_fast_rewards_are_those_of_score_and_plant(corpus, monkeypatch):
    """peak and description score every candidate at once, from its words; they must give what the functions that
    training uses give, to the last bit."""
    monkeypatch.setattr(score, "_common", functools.cache(lambda task: frozenset()))  # here every word is common
    gain = Gain(codiesp.load("train"))
    made = Note("X1", "Fiebre no especificada de origen incierto; fiebre alta y tos.", frozenset(), {})
    checked = 0
    for x in [*(x for part in ("train", "dev", "test") for x in items(part) if x.gold), Item(made, "R50.9", True)]:
        quotes = quotes_of(x.note.text)
        quoted = [curve.words(q) for q in quotes]
        held_out = gain.weights(x.note, x.label, leave_out=True) if x.note.id in gain.index else None
        for w in (gain.weights(x.note, x.label), held_out, {"fiebre": 1.0, "alta": 0.6, "tos": 0.3}):
            want = [peak_f1([q], w) if w else 0.0 for q in quotes]
            assert curve.peak(w, quoted).tolist() == want
            assert curve.recall(w, quoted).tolist() == [plant.peak_recall([q], w) if w else 0.0 for q in quotes]
        want = [score.description_f1([q], x) or 0.0 for q in quotes]
        assert curve.description(x, quoted).tolist() == want
        checked += any(want)
    assert checked >= 3  # the description reward is not 0 everywhere


def test_rewards(corpus):
    gain = Gain(codiesp.load("train"))
    for split in ("train", "dev"):
        rewards = curve.Rewards("codiesp", split)
        assert rewards.names == curve.REWARDS
        for x in (x for x in items(split) if x.gold):
            quotes = quotes_of(x.note.text, 3)
            got = rewards(x, quotes)
            assert set(got) == set(curve.REWARDS) and len(got["permuted"]) == len(curve.PERMUTATIONS)
            s = got["human"][0]
            assert s.tolist() == [score.char_f1([q], x) for q in quotes]
            assert got["exact"][0].tolist() == [float(v == 1.0) for v in s]
            assert got["brevity"][0].tolist() == [score.brevity([q]) for q in quotes]
            assert got["codes"][0].tolist() == [1.0] * len(quotes)
            w = gain.weights(x.note, x.label, leave_out=split == "train")  # as training reads its own notes
            assert got["plant"][0].tolist() == [peak_f1([q], w) if w else 0.0 for q in quotes]


def test_the_training_arms_rewards_are_those_of_score(corpus, monkeypatch):
    """For every candidate, each reward that a training arm has is score.reward of a reply that quotes it, less 1. (Not
    codes: a constant, which prefers every candidate alike whatever it is.)"""
    monkeypatch.setattr(plant, "RATIO", 1.2)  # with four training notes, no word's ratio reaches 5
    notes = codiesp.load("train")
    statistics = {kind: make(notes) for kind, make in STATISTICS.items()}
    arms = ("human", "plant", "brevity", "exact", *score.STATISTIC_OF, "lead")
    assert set(arms) <= set(curve.REWARDS)
    scored = collections.Counter()
    for split in ("train", "dev"):
        rewards = curve.Rewards("codiesp", split)
        for x in (x for x in items(split) if x.gold):
            found = curve.candidates(x.note.text, 4)
            quotes = [q for _, _, q in found]
            got = rewards(x, quotes)
            given = rewards(x, quotes, [s for s, _, _ in found])  # with the first runs' starts, as read_item gives them
            assert all(np.array_equal(a, b) for k in got for a, b in zip(got[k], given[k], strict=True))
            for arm in arms:
                g = statistics[score.STATISTIC_OF.get(arm, "gain")]
                w = g.weights(x.note, x.label, leave_out=split == "train")
                want = [score.reward(arm, x, f'Verdict: yes\nEvidence: "{q}"', w) - 1 for q in quotes]
                assert got[arm][0] == pytest.approx(want, abs=1e-12), arm
                scored[arm] += bool(got[arm][0].any())
    assert min(scored[arm] for arm in arms) >= 2, scored  # no reward is 0 everywhere


def test_a_candidate_s_first_run_is_where_it_first_occurs_as_words():
    """read_item takes where a quote first occurs from its first run in the file; lead in training looks it up."""
    for text in (TEXT, "fiebres y fiebre; tos y fiebre", "a a a. b a a"):
        found = curve.candidates(text, 3)
        assert [s for s, _, _ in found] == [score.first_place(text, q) for _, _, q in found]


def test_the_half_corrupted_reward_is_the_corrupt_arm_s(corpus):
    """corrupt50 follows training's referee rule on the split (score.corrupt_choice at CORRUPT over its items with
    mentions, then score.corrupted), and each candidate gets the corrupt arm's reward, less 1, of a reply quoting it."""
    for split in ("train", "dev"):
        rewards = curve.Rewards("codiesp", split)
        gold = [x for x in items(split) if x.gold]
        chosen = score.corrupt_choice(gold, curve.CORRUPT)
        assert rewards.corrupted == chosen and chosen
        moved = 0
        for x in gold:
            quotes = [q for _, _, q in curve.candidates(x.note.text, 4)]
            target = score.corrupted(x) if (x.note.id, x.label) in chosen else x
            want = [score.reward("corrupt", target, f'{STARTED} "{q}"') - 1 for q in quotes]
            got = rewards(x, quotes)
            assert got["corrupt50"][0] == pytest.approx(want, abs=1e-12)
            moved += not np.array_equal(got["corrupt50"][0], got["human"][0])
        assert moved >= 1  # on some chosen item the reward differs from the human score


def test_a_reward_from_a_model(corpus):
    calls = []

    def length(item, quotes):
        calls.append(len(quotes))
        return [len(q) for q in quotes]

    x = next(x for x in items("dev") if x.gold)
    quotes = quotes_of(x.note.text)
    got = curve.Rewards("codiesp", "dev", {"length": length})(x, quotes)
    assert got["length"][0].tolist() == [len(q) for q in quotes] and calls == [len(quotes)]  # one batch
    with pytest.raises(ValueError, match="shape"):
        curve.Rewards("codiesp", "dev", {"short": lambda item, quotes: [1.0]})(x, quotes)
    with pytest.raises(ValueError, match="may not be called"):
        curve.Rewards("codiesp", "dev", {"plant": length})


# -- items and the command line ----------------------------------------------------------------------------------------


def test_the_items_are_the_yes_items_of_trains_probe(corpus):
    dev = list(items("dev"))
    probe = random.Random("probe").sample(dev, min(1000, len(dev)))  # as train.py draws it
    want = [x for x in probe if x.gold]
    assert len(want) == 2 and curve.chosen("dev", "probe", "codiesp") == want
    assert curve.chosen("dev", "1", "codiesp") == want[:1]


def test_seeds_do_not_depend_on_the_process():
    assert curve.seed_of(0, "S1", "R50.9") == curve.seed_of(0, "S1", "R50.9") == 8890075254454060852
    assert curve.seed_of(0, "S1", "R50.9") != curve.seed_of(1, "S1", "R50.9") < 2**63


def test_main_reads_items_and_draws_their_curves(corpus, tokenizer_dir, tmp_path, capsys):
    out, summary = tmp_path / "scores", tmp_path / "summary"
    args = ["--task", "codiesp", "--split", "dev"]
    model = ["--model", tokenizer_dir, "--tiny", "--L", "3", "--samples", "2", "--max-new", "4"]
    curve.main([*args, *model, "--out", str(out)])
    assert (out / "done").exists() and json.loads((out / "config_0of1.json").read_text())["L"] == 3
    rows = read_lines(out / "candidates_0of1.jsonl.gz")
    gold = curve.chosen("dev", "probe", "codiesp")
    assert [(r["note"], r["label"]) for r in rows] == [(x.note.id, x.label) for x in gold]
    for r, x in zip(rows, gold, strict=True):
        assert r["spans"] == [[s, e] for s, e, _ in curve.candidates(x.note.text, 3)]
        assert len(r["logp"]) == len(r["spans"]) and max(r["logp"]) < 0 and len(r["samples"]) == 2
        assert r["prompt_tokens"] > 50

    curve.main([*args, "--from", str(out / "candidates_*.jsonl.gz"), "--caps", "1,3", "--out", str(summary)])
    for name in curve.REWARDS:
        for cap in (1, 3):
            rec = json.loads((summary / f"{name}_L{cap}.json").read_text())
            assert (rec["reward"], rec["L"], rec["items"], len(rec["per_item"])) == (name, cap, 2, 2)
            assert len(rec["q"]) == len(rec["taus"]) == len(curve.TAUS) and rec["taus"][-1] == "inf"
            assert rec["q"][0] == pytest.approx(rec["start"]) and rec["q"][-1] == pytest.approx(rec["end"])
    human = json.loads((summary / "human_L3.json").read_text())
    assert human["end"] == 1.0  # the evidence of each item is one word, which is a candidate
    assert human["candidates"]["mean"] == len(curve.candidates(gold[0].note.text, 3))
    codes = json.loads((summary / "codes_L3.json").read_text())
    assert codes["q"] == pytest.approx([codes["start"]] * len(codes["q"]))  # nothing to push toward
    assert codes["end"] == pytest.approx(codes["start"]) and codes["peak_tau"] == 0.0
    assert json.loads((summary / "samples.json").read_text())["items"] == 2
    assert "human" in capsys.readouterr().out


def write(path, lines):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)


def test_from_reads_the_older_files(corpus, tmp_path, monkeypatch):
    """Older files call the label a code and keep every run of a quote, so a repeated quote comes twice."""
    x = next(x for x in items("dev") if x.gold)
    spans = [[s, e] for s, e, _ in curve.candidates(x.note.text, 2)]
    line = {"note": x.note.id, "code": x.label, "prompt_tokens": 9, "spans": spans + spans[:1]}
    write(tmp_path / "old.jsonl.gz", [line | {"logp": [-1.0] * (len(spans) + 1), "samples": []}])
    (tmp_path / "judge.py").write_text(
        "def make(scale='1'):\n    return lambda item, quotes: [int(scale) * len(q) for q in quotes]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    args = ["--task", "codiesp", "--split", "dev", "--from", str(tmp_path / "old.jsonl.gz"), "--caps", "2"]
    curve.main([*args, "--extra", "length=judge:make", "--extra", "twice=judge:make:2", "--out", str(tmp_path / "s")])
    rec = json.loads((tmp_path / "s" / "human_L2.json").read_text())
    assert rec["items"] == 1 and rec["per_item"][0]["candidates"] == len(spans)
    assert rec["extra"] == ["length=judge:make", "twice=judge:make:2"]  # the summary says what scored them
    twice = curve.extras(["twice=judge:make:2"])["twice"]  # a factory given an argument
    assert twice(x, ["ab", "abc"]) == [4, 6]
    assert (tmp_path / "s" / "twice_L2.json").exists()
    s = [score.char_f1([" ".join(x.note.text[a:b].split())], x) for a, b in spans]
    assert rec["start"] == pytest.approx(np.mean(s))  # every candidate equally likely
    assert (tmp_path / "s" / "length_L2.json").exists() and not (tmp_path / "s" / "samples.json").exists()


def test_from_refuses_what_it_cannot_read(corpus, tmp_path):
    x = next(x for x in items("dev") if x.gold)
    spans = [[s, e] for s, e, _ in curve.candidates(x.note.text, 2)]
    line = {"note": x.note.id, "label": x.label, "spans": spans, "logp": [-1.0] * len(spans)}
    args = ["--task", "codiesp", "--split", "dev", "--out", str(tmp_path / "s")]
    for name, lines, error in [
        ("twice", [line, line], "a second time"),
        ("unknown", [line | {"label": "A00.0"}], "not an item"),
        ("moved", [line | {"spans": [[a + 1, b] for a, b in spans]}], "not a run"),
    ]:
        write(tmp_path / f"{name}.jsonl.gz", lines)
        with pytest.raises(SystemExit, match=error):
            curve.main([*args, "--from", str(tmp_path / f"{name}.jsonl.gz")])
    with pytest.raises(SystemExit, match="no file"):
        curve.main([*args, "--from", str(tmp_path / "none*.jsonl.gz")])


def test_arguments_that_make_no_sense(corpus, tmp_path, capsys):
    base = ["--task", "codiesp", "--split", "dev", "--out", str(tmp_path)]
    for extra in (
        [],  # no model and no files
        ["--model", "x", "--shard", "2", "--shards", "2"],
        ["--model", "x", "--L", "0"],
        ["--from", "x", "--taus", "0,-inf"],
        ["--model", "x", "--items", "some"],
    ):
        with pytest.raises(SystemExit):
            curve.main([*base, *extra])
    capsys.readouterr()


def test_matching_reads_relative_and_absolute_patterns(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    for name in ("a/x_1.jsonl.gz", "a/x_2.jsonl.gz", "a/y.jsonl.gz"):
        (tmp_path / name).write_text("")
    monkeypatch.chdir(tmp_path)
    assert [p.name for p in curve.matching("a/x_*.jsonl.gz")] == ["x_1.jsonl.gz", "x_2.jsonl.gz"]
    both = [tmp_path / "a" / "x_1.jsonl.gz", tmp_path / "a" / "x_2.jsonl.gz"]
    assert curve.matching(str(tmp_path / "a" / "x_*.jsonl.gz")) == both


def test_uniform_weighs_every_candidate_the_same_without_a_model(corpus, tmp_path):
    """--uniform alone lists the items' candidates and reads no model; with --from it ignores the files' logp; both
    give the same curves, and the start is the plain mean of the human score over the candidates."""
    args = ["--task", "codiesp", "--split", "dev", "--caps", "2", "--taus", "0,1,inf"]
    curve.main([*args, "--uniform", "--L", "2", "--out", str(tmp_path / "alone")])
    gold = curve.chosen("dev", "probe", "codiesp")
    lines = []
    for x in gold:
        spans = [[s, e] for s, e, _ in curve.candidates(x.note.text, 2)]
        lines.append(
            {"note": x.note.id, "label": x.label, "spans": spans, "logp": [-float(i) for i in range(len(spans))]}
        )
    write(tmp_path / "skewed.jsonl.gz", lines)
    curve.main([*args, "--from", str(tmp_path / "skewed.jsonl.gz"), "--uniform", "--out", str(tmp_path / "files")])
    curve.main([*args, "--from", str(tmp_path / "skewed.jsonl.gz"), "--out", str(tmp_path / "pi0")])
    for name in curve.REWARDS:
        alone = json.loads((tmp_path / "alone" / f"{name}_L2.json").read_text())
        files = json.loads((tmp_path / "files" / f"{name}_L2.json").read_text())
        assert alone["weights"] == files["weights"] == "uniform"
        assert alone["q"] == pytest.approx(files["q"]) and alone["items"] == files["items"] == len(gold)
    human = json.loads((tmp_path / "alone" / "human_L2.json").read_text())
    means = [np.mean([score.char_f1([q], x) for _, _, q in curve.candidates(x.note.text, 2)]) for x in gold]
    assert human["start"] == pytest.approx(np.mean(means))
    skewed = json.loads((tmp_path / "pi0" / "human_L2.json").read_text())
    assert skewed["weights"] == "pi0" and skewed["start"] != pytest.approx(human["start"])
