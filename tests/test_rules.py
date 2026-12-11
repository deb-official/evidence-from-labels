import json

import pytest

from evidence import rules


def make(root, name, arm, seed, f1, accuracy=0.8, done=True, model="Qwen3-4B", end_to_end=None):
    folder = root / name
    folder.mkdir()
    cfg = {"model": model, "seed": seed} | ({"arm": arm} if arm else {})
    (folder / "config.json").write_text(json.dumps(cfg))
    final = {"quote_f1": f1, "accuracy": accuracy, "evidence_f1": f1 - 0.1 if end_to_end is None else end_to_end}
    (folder / "final_test.json").write_text(json.dumps(final))
    if done:
        (folder / "done").write_text("")


@pytest.mark.parametrize(
    ("a", "b", "want"),
    [
        ([0.50, 0.52, 0.55], [0.40, 0.42, 0.45], "holds"),
        ([0.50, 0.52, 0.55], [0.40, 0.42, 0.51], "undecided"),  # the runs overlap
        ([0.46, 0.47, 0.48], [0.40, 0.42, 0.45], "undecided"),  # apart, but by less than the margin
        ([0.40, 0.42, 0.45], [0.50, 0.52, 0.55], "fails"),
        ([], [0.4], "undecided"),
    ],
)
def test_beats(a, b, want):
    assert rules.beats(a, b) == want


def test_share_of_gain_and_verdicts():
    assert rules.share_of_gain([0.35], [0.2], [0.5]) == "holds"  # half of 0.3
    assert rules.share_of_gain([0.27], [0.2], [0.5]) == "fails"  # under a quarter
    assert rules.share_of_gain([0.3], [0.2], [0.5]) == "undecided"
    assert rules.share_of_gain([0.3], [0.2], [0.2]) == "undecided"  # no gain to share
    assert rules.keeps_verdicts([0.79], [0.80]) == "holds"
    assert rules.keeps_verdicts([0.70], [0.80]) == "fails"
    assert rules.keeps_verdicts([0.77], [0.80]) == "undecided"


def test_verdicts_from_folders(tmp_path):
    for seed, (codes, plant, perm, human) in enumerate(
        [(0.2, 0.40, 0.1, 0.5), (0.22, 0.41, 0.12, 0.52), (0.21, 0.43, 0.1, 0.55)]
    ):
        make(tmp_path, f"codes_s{seed}", "codes", seed, codes)
        make(tmp_path, f"plant_s{seed}", "plant", seed, plant)
        make(tmp_path, f"permuted_s{seed}", "permuted", seed, perm)
        make(tmp_path, f"human_s{seed}", "human", seed, human)
    make(tmp_path, "plant_s9", "plant", 9, 0.0, done=False)  # not finished: not counted
    make(tmp_path, "untrained", None, 0, 0.1)  # the model before training: no arm, not counted
    got = {v.rule.split()[0]: v.verdict for v in rules.verdicts(tmp_path)}
    assert got == {"0": "holds", "1": "holds", "2": "holds", "3": "holds", "4": "holds", "5": "holds"}
    assert len(rules.runs(tmp_path)) == 12


def test_end_to_end_is_judged_on_its_own(tmp_path):
    """Statement 5 reads evidence F1, the others quote F1."""
    for seed in range(3):
        make(tmp_path, f"codes_s{seed}", "codes", seed, 0.2, end_to_end=0.5 + seed / 100)
        make(tmp_path, f"plant_s{seed}", "plant", seed, 0.6, end_to_end=0.4 + seed / 100)
    got = {v.rule.split()[0]: v.verdict for v in rules.verdicts(tmp_path)}
    assert (got["1"], got["5"]) == ("holds", "fails")


def test_overall():
    assert rules.overall({"a": "holds", "b": "holds"}) == "holds"
    assert rules.overall({"a": "holds", "b": "undecided"}) == "undecided"
    assert rules.overall({"a": "holds", "b": "fails"}) == "fails"
