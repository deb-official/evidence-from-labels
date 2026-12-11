import math
import random

import numpy as np
import pytest

from evidence.data import Note
from evidence.plant import Gain, norm, peak_f1, words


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
    assert sorted(map(sorted, g.labels)) == sorted(sorted(n.codes) for n in NOTES)
    labels = [n.codes for n in NOTES]
    random.Random(3).shuffle(labels)
    assert g.labels == labels


def test_x_is_presence():
    g = Gain([note(0, "tos tos fiebre", "A"), note(1, "tos fiebre", "B")])
    assert np.array_equal(g.x, np.ones((2, 2)))
