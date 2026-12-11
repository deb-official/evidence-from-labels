import itertools
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from evidence import plant
from evidence.data import Note
from evidence.plant import Gain, entropy, norm, peak_f1, words


def note(i: int, text: str, *codes: str) -> Note:
    return Note(f"N{i}", text, frozenset(codes), {})


NOTES = [
    note(0, "fiebre tos", "R50"),
    note(1, "fiebre dolor", "R50"),
    note(2, "tos dolor", "J45"),
    note(3, "dolor tos", "J45"),
    note(4, "fiebre asma", "R50", "J45"),
    note(5, "dolor", "Z00"),
]


def h(p: float) -> float:
    return 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def test_words():
    assert norm("Neumonía") == "neumonia"
    assert words("Tos_seca, FIEBRE 38,5ºC") == ["tos", "seca", "fiebre", "38", "5ºc"]


def test_gain_is_the_information_gain():
    g = Gain(NOTES)
    assert set(g.vocab) == {"fiebre", "tos", "dolor"}  # asma is in one note only
    fiebre = g.gain("R50")[g.vocab["fiebre"]]
    assert fiebre == pytest.approx(h(3 / 6))  # fiebre is in exactly the notes with R50
    dolor = g.gain("R50")[g.vocab["dolor"]]
    want = h(3 / 6) - (4 / 6 * h(1 / 4) + 2 / 6 * h(2 / 2))
    assert dolor == pytest.approx(-want)  # dolor makes R50 less likely: the gain is negative


def test_leave_one_out_drops_the_note():
    g = Gain(NOTES)
    alone = Gain(NOTES[1:]).gain("R50")
    out = g.gain("R50", leave_out="N0")
    for w, j in Gain(NOTES[1:]).vocab.items():
        assert out[g.vocab[w]] == pytest.approx(alone[j])
    assert g.gain("Z00", leave_out="N5") is None  # no other note has it


def test_weights_and_peak():
    g = Gain(NOTES)
    w = g.weights(NOTES[0], "R50", leave_out=True)
    assert max(w.values()) == 1.0 and all(0 < x <= 1 for x in w.values())
    assert set(w) <= {"fiebre", "tos"}
    assert peak_f1(["fiebre"], w) == 1.0
    assert peak_f1(["nada"], w) == 0.0
    assert peak_f1([], w) == 0.0
    half = peak_f1(["fiebre nada"], w)  # precision 1/2, recall 1
    assert half == pytest.approx(2 * 0.5 / 1.5)


def test_permuted_labels_keep_the_label_sets():
    g = Gain(NOTES, permute=3)
    assert sorted(map(sorted, g.labels)) == sorted(sorted(n.labels) for n in NOTES)
    labels = [n.labels for n in NOTES]
    random.Random(3).shuffle(labels)
    assert g.labels == labels


def test_presence_not_frequency():
    g = Gain([note(0, "tos tos fiebre", "A"), note(1, "tos fiebre", "B")])
    assert [r.tolist() for r in g.rows] == [[0, 1], [0, 1]] and g.n_with.tolist() == [2.0, 2.0]


POSTS = [  # a task with one label, as HateXplain: a post is toxic or has no label at all
    note(0, "you rats", "toxic"),
    note(1, "rats and liars", "toxic"),
    note(2, "lovely rats"),
    note(3, "lovely day"),
    note(4, "a lovely day"),
]


def test_gain_on_a_task_with_one_label():
    g = Gain(POSTS)
    assert set(g.vocab) == {"rats", "lovely", "day"}
    gain = g.gain("toxic")
    assert gain[g.vocab["rats"]] == pytest.approx(h(2 / 5) - 3 / 5 * h(2 / 3))  # in 2 of the 3 posts with rats
    assert gain[g.vocab["lovely"]] == pytest.approx(-h(2 / 5))  # never in a toxic post
    assert g.weights(POSTS[0], "toxic") == {"rats": 1.0}
    alone = g.gain("toxic", leave_out="N0")[g.vocab["rats"]]
    assert alone == pytest.approx(h(1 / 4) - 2 / 4 * h(1 / 2))
    assert g.gain("normal") is None  # no post has it: a post without a label is not labelled normal


def dense(g: Gain, notes: list[Note], label: str, leave_out: int | None) -> np.ndarray | None:
    """The gain as the first version of Gain computed it, from a matrix of notes by words."""
    x = np.zeros((len(notes), len(g.vocab)))
    for i, n in enumerate(notes):
        x[i, [g.vocab[w] for w in set(words(n.text)) if w in g.vocab]] = 1
    y = np.array([label in s for s in g.labels], dtype=float)
    both, has_w, has_c, n = x.T @ y, x.sum(0), y.sum(), len(y)
    if leave_out is not None:
        i = leave_out
        both, has_w, has_c, n = both - x[i] * y[i], has_w - x[i], has_c - y[i], n - 1
    if has_c == 0:
        return None
    p1, p0 = both / np.maximum(has_w, 1), (has_c - both) / np.maximum(n - has_w, 1)
    out = entropy(np.array(has_c / n)) - (has_w * entropy(p1) + (n - has_w) * entropy(p0)) / n
    return np.where(p1 > p0, out, -out)


@pytest.mark.parametrize("permute", [None, 4])
def test_the_counts_are_those_of_a_matrix(permute):
    """Gain keeps each note's words as a list, not a matrix of notes by words; the gain is the same to the last bit."""
    rng = random.Random(0)
    vocabulary = [f"w{i}" for i in range(40)]
    labels = ["A", "B", "C"]
    notes = [
        note(i, " ".join(rng.choices(vocabulary, k=rng.randint(1, 15))), *rng.sample(labels, rng.randint(0, 2)))
        for i in range(60)
    ]
    g = Gain(notes, permute=permute)
    for label in [*labels, "D"]:
        for leave_out in (None, 0, 7):
            got = g.gain(label, None if leave_out is None else f"N{leave_out}")
            want = dense(g, notes, label, leave_out)
            assert (got is None and want is None) or np.array_equal(got, want)


PEAK = dict(zip("abcdefghij", [0.92, 0.88, 0.71, 0.63, 0.76, 0.7, 0.89, 0.65, 0.74, 0.79], strict=True))
QUOTED = "a b c d h i"
IN_A_PROCESS = f"""
from evidence.plant import peak_f1
table = {PEAK!r}
weights = {{w: table[w] for w in set(table)}}  # in the order of a set, which PYTHONHASHSEED decides
print(peak_f1([{QUOTED!r}], weights).hex())
"""


def test_peak_f1_is_the_same_in_every_process():
    """Sets of words hold them in an order that differs between processes, and sums of floats depend on their order.
    Summed in the order of a set, these weights gave 2 different peak F1s in 8 processes; peak_f1 sums in sorted
    order."""
    quoted = [PEAK[w] for w in QUOTED.split()]
    assert len({sum(p) for p in itertools.permutations(quoted)}) > 1  # the order matters
    env = {**os.environ, "PYTHONPATH": str(Path(plant.__file__).parents[1])}
    found = set()
    for seed in range(8):
        run = [sys.executable, "-c", IN_A_PROCESS]
        out = subprocess.run(run, env={**env, "PYTHONHASHSEED": str(seed)}, capture_output=True, text=True, check=True)
        found.add(out.stdout.strip())
    assert found == {peak_f1([QUOTED], PEAK).hex()}


def test_a_note_outside_the_statistic_leaves_nothing_out():
    """A task's statistic may be computed over other documents than its training notes (tasks/toxicspans.py)."""
    g = Gain(NOTES[1:])
    outside = note(0, "fiebre tos", "R50")  # N0, not among the notes counted
    assert np.array_equal(g.gain("R50", leave_out="N0"), g.gain("R50"))
    assert g.weights(outside, "R50", leave_out=True) == g.weights(outside, "R50")


def test_the_counts_kept_change_nothing(monkeypatch):
    """Each label's counts are kept for the last few labels asked for; the gain is the same as counted afresh."""
    monkeypatch.setattr(plant, "KEPT", 2)
    g = Gain(NOTES)
    first = {label: g.gain(label, "N4").copy() for label in ("R50", "J45", "Z00")}  # R50 is dropped from what is kept
    assert list(g.kept) == ["J45", "Z00"]
    again = Gain(NOTES)
    for label, got in first.items():
        assert np.array_equal(got, again.gain(label, "N4")) and np.array_equal(g.gain(label), again.gain(label))
    assert len(g.kept) == 2
