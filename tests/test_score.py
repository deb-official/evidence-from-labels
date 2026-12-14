import json
import random
from functools import cache

import pytest

from evidence import plant, score
from evidence.data import Note
from evidence.items import Item, items
from evidence.plant import words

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
        ("exact", FEVER, 'Verdict: yes\nEvidence: "fiebre"', 2.0),
        ("exact", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0),  # close is not exact
        ("exact", ASTHMA, 'Verdict: yes\nEvidence: "Tos" | "Asma"', 2.0),
        ("corrupt", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 * 6 / 17),  # as human, on what it is given
        ("annotated", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 * 6 / 17),
        ("silver", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 * 6 / 17),
        ("frozen", WRONG, "Verdict: no", 1.0),  # a right no has no quotes to score
        ("frozen", FEVER, 'Verdict: yes\nEvidence: "gripe"', 0.0),
        ("logodds", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 / 3),  # plant, with the weights it is given
        ("ratio", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 / 3),
        ("mix25", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 0.75 * 2 / 3 + 0.25 / 2),
        ("mix50", FEVER, 'Verdict: yes\nEvidence: "fiebre"', 2.0),
        ("mix50", FEVER, 'Verdict: yes\nEvidence: "gripe"', 0.0),
        ("lead", FEVER, 'Verdict: yes\nEvidence: "Tos seca"', 2.0),  # at the start of the note
        ("lead", FEVER, 'Verdict: yes\nEvidence: "fiebre"', 2.0 - 11 / len(TEXT)),  # where it first occurs
        ("lead", FEVER, 'Verdict: yes\nEvidence: "Tos" | "fiebre de nuevo"', 1.0 + (1 + 1 - 39 / len(TEXT)) / 2),
        ("lead", WRONG, "Verdict: no", 1.0),
        (
            "sentence",
            FEVER,
            'Verdict: yes\nEvidence: "Tos seca y fiebre alta."',
            2.0,
        ),  # the sentence the weights prefer
        ("sentence", FEVER, 'Verdict: yes\nEvidence: "fiebre alta"', 1.0 + 2 * 11 / (11 + 23)),
        ("sentence", FEVER, 'Verdict: yes\nEvidence: "fiebre de nuevo"', 1.0),  # in the other sentence
        ("recall", FEVER, 'Verdict: yes\nEvidence: "Tos seca y fiebre alta."', 2.0),  # holds the peak: length is free
        ("recall", FEVER, 'Verdict: yes\nEvidence: "Tos seca"', 1.0),  # tos is not in the peak
    ],
)
def test_reward(arm, item, text, want):
    weights = {"fiebre": 1.0, "tos": 0.3}  # peak: fiebre
    assert score.reward(arm, item, text, weights) == pytest.approx(want)


def test_no_weights_no_bonus():
    assert score.reward("plant", FEVER, 'Verdict: yes\nEvidence: "fiebre"', None) == 1.0
    for arm in ("logodds", "ratio", "sentence", "recall"):
        assert score.reward(arm, FEVER, 'Verdict: yes\nEvidence: "fiebre"', None) == 1.0
    assert score.reward("mix25", FEVER, 'Verdict: yes\nEvidence: "fiebre"', None) == 1.25  # brevity alone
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


def test_exact():
    assert score.exact(["fiebre"], FEVER) == 1.0  # either mention of the code
    assert score.exact(["fiebre alta"], FEVER) == 0.0
    assert score.exact(["Tos", "Asma"], ASTHMA) == 1.0
    assert score.exact(["Asma"], ASTHMA) == 0.0  # one piece of a mention in two
    assert score.exact(["fiebre"], WRONG) == 0.0  # no human evidence


def test_the_frozen_arm_takes_its_score_of_the_quotes():
    assert score.reward("frozen", FEVER, 'Verdict: yes\nEvidence: "fiebre"', q=0.25) == 1.25
    with pytest.raises(ValueError, match="give q"):
        score.reward("frozen", FEVER, 'Verdict: yes\nEvidence: "fiebre"')


def test_other_mentions_change_what_the_human_score_reads():
    moved = score.with_mentions(FEVER, [((0, 3),)])  # Tos
    assert score.char_f1(["Tos"], moved) == 1.0 and score.char_f1(["fiebre"], moved) == 0.0
    assert moved.note.text == TEXT and moved.note.evidence["J45.909"] == NOTE.evidence["J45.909"]
    assert FEVER.mentions == NOTE.evidence["R50.9"]  # the item itself is as it was
    gate_only = score.with_mentions(FEVER, ())
    assert score.reward("annotated", gate_only, 'Verdict: yes\nEvidence: "fiebre"') == 1.0  # as the codes arm
    assert score.reward("codes", FEVER, 'Verdict: yes\nEvidence: "fiebre"') == 1.0


def numbered(n: int) -> list[Item]:
    """n items with the same text, each with one mention of one word (dos)."""
    text = "uno dos tres cuatro cinco seis siete ocho"
    return [Item(Note(f"N{i}", text, frozenset({"A"}), {"A": (((4, 7),),)}), "A", True) for i in range(n)]


def test_the_corrupt_arm_chooses_a_fixed_share():
    xs = [*numbered(200), WRONG]  # WRONG has no mention to replace
    half = score.corrupt_choice(xs, 0.5)
    assert len(half) == 100 and ("S1", "J45.901") not in half
    assert score.corrupt_choice(xs[::-1], 0.5) == half  # by the items' hashes, not their order
    assert score.corrupt_choice(xs, 0.25) < half  # a smaller share: some of the same items
    assert score.corrupt_choice(xs, 0) == frozenset() and len(score.corrupt_choice(xs, 1)) == 200


def test_a_corrupted_item_has_random_runs_of_as_many_words():
    x = numbered(1)[0]
    random.seed(1)
    y = score.corrupted(x)
    random.seed(2)  # neither the global seed nor anything of a run's changes the draw
    assert score.corrupted(x).mentions == y.mentions
    assert x.mentions == (((4, 7),),) and y.note.text == x.note.text  # the item itself is as it was
    ((piece,),) = y.mentions
    assert len(words(x.note.text[slice(*piece)])) == 1
    places = {score.corrupted(z).mentions for z in numbered(50)}
    assert len(places) > 3  # each item draws its own place
    two = score.corrupted(ASTHMA)  # a mention in two pieces, Tos and Asma: a run of two words
    ((run,),) = two.mentions
    assert len(words(TEXT[slice(*run)])) == 2 and TEXT[run[0]].isalnum() and TEXT[run[1] - 1].isalnum()
    assert len(score.corrupted(FEVER).mentions) == 2  # every mention is replaced


def test_the_annotated_arm_draws_its_notes_once():
    notes = [Note(f"N{i}", "x", frozenset(), {}) for i in range(30)]
    ten = score.annotated_notes(notes, 10)
    assert len(ten) == 10 and ten <= {n.id for n in notes}
    assert score.annotated_notes(notes[::-1], 10) == ten  # a fixed draw, not the order of the notes
    assert score.annotated_notes(notes, 5) < ten
    assert score.annotated_notes(notes, 100) == {n.id for n in notes}


def test_silver_evidence(tmp_path):
    rows = [
        {"note": "S1", "label": "R50.9", "spans": [[11, 17]]},
        {"note": "S1", "label": "R50.9", "spans": [[0, 3], [24, 28]]},  # a second mention, in two pieces
        {"note": "S1", "label": "J45.909", "spans": []},  # no mention
    ]
    path = tmp_path / "silver.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    silver = score.read_silver(path)
    assert silver == {("S1", "R50.9"): (((11, 17),), ((0, 3), (24, 28)))}
    x = score.silvered(FEVER, silver)
    assert score.char_f1(["fiebre"], x) == 1.0 and score.char_f1(["Tos", "Asma"], x) == 1.0  # the best mention
    assert score.silvered(ASTHMA, silver).mentions == ()  # no silver spans: the gate alone
    assert score.reward("silver", score.silvered(ASTHMA, silver), 'Verdict: yes\nEvidence: "Asma"') == 1.0
    for spans in ([[3, 3]], [[5, 2]], [[0]], "0 3", [[0.5, 3]], [[-1, 3]]):
        path.write_text(json.dumps({"note": "S1", "label": "R50.9", "spans": spans}) + "\n")
        with pytest.raises(ValueError, match="spans must be"):
            score.read_silver(path)
    with pytest.raises(ValueError, match="past the end"):
        score.silvered(FEVER, {("S1", "R50.9"): (((50, 99),),)})


def test_lead_reads_where_a_quote_first_occurs_as_words():
    text = "fiebres y fiebre; tos"
    assert score.first_place(text, "fiebre") == 10  # not inside "fiebres"
    assert score.first_place(text, "iebre") == 1  # no run of words: where it first occurs at all
    assert score.first_place(text, "fiebre;  tos") == 10  # white space matches any white space
    assert score.first_place(text, "gripe") == -1
    assert score.lead(["fiebre"], text) == pytest.approx(1 - 10 / len(text))
    assert score.lead(["fiebres", "tos"], text) == pytest.approx((1 + 1 - 18 / len(text)) / 2)
    assert score.lead(["fiebre", "gripe"], text) == 0.0  # a quote that is not in the note spoils the rest
    assert score.lead([], text) == 0.0


def test_the_sentence_arm_scores_against_one_sentence():
    w = {"fiebre": 1.0, "tos": 0.3}
    assert score.sentence_f1(["Tos seca y fiebre alta."], FEVER, w) == 1.0
    assert score.sentence_f1(["Tos seca", "fiebre alta."], FEVER, w) == pytest.approx(
        2 * 20 / (20 + 23)
    )  # " y " missed
    assert score.sentence_f1(["Asma conocida"], FEVER, w) == 0.0
    assert score.sentence_f1(["Tos seca y fiebre alta."], FEVER, None) == 0.0
    assert score.sentence_f1(["Tos seca y fiebre alta."], WRONG, w) == 1.0  # it reads no annotation


def test_the_arms_that_read_label_weights():
    assert set(score.STATISTIC_OF) <= set(score.ARMS) and set(score.MIX) <= set(score.STATISTIC_OF)
    assert set(score.STATISTIC_OF.values()) <= set(plant.STATISTICS)


def test_v3b_s_arms(corpus):
    x = next(x for x in items("train") if x.gold and x.mentions)
    q = x.note.text[x.mentions[0][0][0] : x.mentions[0][0][1]]
    weights = dict.fromkeys(score.words(q), 1.0)
    right, wrong = f'Verdict: yes\nEvidence: "{q}"', "Verdict: no"
    outside = 'Verdict: yes\nEvidence: "no está en la nota"'
    assert score.reward("answer", x, outside) == 1.0 and score.reward("answer", x, wrong) == 0.0  # no gate
    assert score.reward("gate", x, right) == 1.0 and score.reward("gate", x, outside) == 0.0
    assert score.reward("gate", x, f'Verdict: no\nEvidence: "{q}"') == 1.0  # the verdict is not read
    with pytest.raises(ValueError, match=r"drawn by train\.py"):
        score.reward("random", x, right)
    labels = score.peak_f1([q], weights)
    setting = {"power": 4.0, "trap_words": 1, "trap_bonus": 0.5, "mix_share": 0.9}
    assert score.reward("power", x, right, weights, setting=setting) == pytest.approx(1 + labels**4)
    assert score.reward("trap", x, right, weights, setting=setting) == pytest.approx(1 + labels + 0.5)
    long = {**setting, "trap_words": 10**6}
    assert score.reward("trap", x, right, weights, setting=long) == pytest.approx(1 + labels)
    mixed = 0.1 * labels + 0.9 * score.brevity([q])
    assert score.reward("mixw", x, right, weights, setting=setting) == pytest.approx(1 + mixed)
    assert score.reward("topk", x, right, weights, setting={}, cut=labels) == 2.0
    assert score.reward("topk", x, right, weights, setting={}, cut=labels + 0.01) == 1.0
    assert score.reward("topk", x, right, weights, setting={}) == 1.0  # no cut: no candidate is paid
    assert score.reward("power", x, outside, weights, setting=setting) == 0.0  # the gate, as for every other arm
    assert all(a in score.ARMS for a in ("answer", "gate", "random", *score.DIALS))
