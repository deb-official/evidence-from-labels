from functools import cache

import pytest

from evidence import score
from evidence.data import Note
from evidence.items import Item

TEXT = "Tos seca y fiebre alta. Asma conocida; fiebre de nuevo."
NOTE = Note(
    "S1",
    TEXT,
    frozenset({"R50.9", "J45.909"}),
    {
        "R50.9": (((11, 17),), ((39, 45),)),  # two mentions: the first and the second "fiebre"
        "J45.909": (((0, 3), (24, 28)),),  # one mention in two pieces: "Tos" and "Asma"
    },
)
FEVER, ASTHMA, WRONG = Item(NOTE, "R50.9", True), Item(NOTE, "J45.909", True), Item(NOTE, "J45.901", False)


def test_char_f1():
    assert score.char_f1(["fiebre"], FEVER) == 1.0  # the best occurrence of the quote, against the best mention
    assert score.char_f1(["fiebre alta"], FEVER) == pytest.approx(2 * 6 / (11 + 6))
    assert score.char_f1(["Tos", "Asma"], ASTHMA) == 1.0
    assert score.char_f1(["Asma"], ASTHMA) == pytest.approx(2 * 4 / (4 + 7))
    assert score.char_f1(["fiebre", "gripe"], FEVER) == 0.0  # a quote that is not in the note spoils the rest
    assert score.char_f1([], FEVER) == 0.0
    assert score.char_f1(["fiebre"], WRONG) == 0.0  # no human evidence


def test_gate():
    from evidence.prompt import Reply

    assert score.gate(Reply(True, ("fiebre",)), FEVER)
    assert not score.gate(Reply(True, ()), FEVER)  # a yes needs quotes
    assert not score.gate(Reply(True, ("fiebres",)), FEVER)  # that are in the note
    assert not score.gate(Reply(False, ()), FEVER)
    assert not score.gate(Reply(None, ()), FEVER)
    assert score.gate(Reply(False, ()), WRONG)
    assert score.gate(Reply(False, ("anything",)), WRONG)  # quotes after a right no are not read


@pytest.mark.parametrize(
    ("arm", "item", "text", "want"),
    [
        ("codes", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0),
        ("human", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 * 6 / 17),
        ("plant", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 / 3),
        ("permuted", FEVER, 'Verdict: yes\nEvidence: "fiebre"', 2.0),
        ("plant", FEVER, 'Verdict: yes\nEvidence: "gripe"', 0.0),
        ("plant", WRONG, "Verdict: no", 1.0),
        ("human", WRONG, 'Verdict: yes\nEvidence: "Asma"', 0.0),
    ],
)
def test_reward(arm, item, text, want):
    weights = {"fiebre": 1.0, "tos": 0.3}  # peak: fiebre
    assert score.reward(arm, item, text, weights) == pytest.approx(want)


def test_no_weights_no_bonus():
    assert score.reward("plant", FEVER, 'Verdict: yes\nEvidence: "fiebre"', None) == 1.0
    with pytest.raises(ValueError, match="unknown arm"):
        score.reward("other", FEVER, 'Verdict: yes\nEvidence: "fiebre"', None)


def test_the_description_arm_reads_the_task_s_label_text(corpus, monkeypatch):
    monkeypatch.setattr(score, "_common", cache(lambda task: frozenset({"the"})))  # a cache, as the fixture clears it
    review = Note("posR_000.txt", "a positive film , the best", frozenset({"POS"}), {})
    x = Item(review, "POS", True, task="movies")  # positive: the reviewer likes the film
    assert score.description_f1(["positive film"], x) == 1.0
    assert score.description_f1(["positive"], x) == pytest.approx(2 / 3)
    assert score.description_f1(["the best"], x) == 0.0
    assert score.reward("description", x, 'Verdict: yes\nEvidence: "positive film"') == 2.0
    case = Note("S9", "Fiebre y asma; fever.", frozenset({"R50.9"}), {})  # CodiEsp: Spanish and English
    assert score.description_f1(["Fiebre", "fever"], Item(case, "R50.9", True)) == 1.0
