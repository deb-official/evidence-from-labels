import json

import pytest

from evidence import untrained
from evidence.evaluate import read_lines, write_lines
from evidence.items import items


def test_ranks_share_ties():
    assert untrained.ranks([3, 1, 3, 2]).tolist() == [2.5, 0.0, 2.5, 1.0]


def test_spearman():
    assert untrained.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1)
    assert untrained.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert untrained.spearman([1, 1, 1], [1, 2, 3]) is None


class FakeGain:
    """The real labels make the word for fever the evidence for R50.9; shuffled ones, the word for cough."""

    def __init__(self, permute=None):
        self.top = "fiebre" if permute is None else "tos"

    def weights(self, note, code, leave_out=False):
        return {self.top: 1.0, "con": 0.1}


def test_agreement(corpus, tmp_path, monkeypatch):
    from evidence.tasks import codiesp

    monkeypatch.setattr(codiesp, "statistic", FakeGain)
    x = next(x for x in items("train") if (x.note.id, x.label, x.gold) == ("S1", "R50.9", True))
    replies = ['Verdict: yes\nEvidence: "fiebre"', 'Verdict: yes\nEvidence: "tos"', "Verdict: no"]
    write_lines(tmp_path / "samples.jsonl.gz", [[x.note.id, x.label, replies]])
    a = untrained.agreement(tmp_path)
    assert (a.items, a.plant, a.permuted, a.best) == (1, pytest.approx(1), pytest.approx(-1), 1.0)


def test_agreement_needs_replies_that_differ(corpus, tmp_path):
    x = next(x for x in items("train") if x.gold)
    write_lines(tmp_path / "samples.jsonl.gz", [[x.note.id, x.label, ["Verdict: no", "Verdict: no"]]])
    with pytest.raises(ValueError, match="two passing replies"):
        untrained.agreement(tmp_path)


def test_main_with_a_tiny_model(corpus, tokenizer_dir, tmp_path):
    out = tmp_path / "untrained"
    args = ["--model", tokenizer_dir, "--tiny", "--n", "2", "--k", "2", "--prompts", "2", "--max-new", "3"]
    untrained.main([*args, "--split", "dev", "--out", str(out)])
    samples = read_lines(out / "samples.jsonl.gz")
    assert [len(texts) for _, _, texts in samples] == [2, 2]
    assert json.loads((out / "final_dev.json").read_text())["items"] == len(items("dev"))
    assert len(read_lines(out / "replies_dev.jsonl.gz")) == len(items("dev"))
    assert (out / "done").exists()
