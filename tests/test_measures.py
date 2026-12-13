import json
import random
from statistics import mean

import pytest

from evidence import code_id, measures, score
from evidence.curve import candidates
from evidence.data import Note
from evidence.evaluate import write_lines
from evidence.items import Item, items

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


def f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def test_precision_and_recall():
    assert measures.char_precision_recall(["fiebre"], FEVER) == (1.0, 1.0)
    assert measures.char_precision_recall(["fiebre alta"], FEVER) == pytest.approx((6 / 11, 1.0))
    assert measures.char_precision_recall(["Asma"], ASTHMA) == pytest.approx((1.0, 4 / 7))
    assert measures.char_precision_recall(["Tos seca"], ASTHMA) == pytest.approx((3 / 8, 3 / 7))
    assert measures.char_precision_recall(["conocida"], ASTHMA) == (0.0, 0.0)  # in the note, off the marks
    assert measures.char_precision_recall(["fiebre", "gripe"], FEVER) == (0.0, 0.0)  # as char_f1: one is not there
    assert measures.char_precision_recall([], FEVER) == (0.0, 0.0)
    assert measures.char_precision_recall(["fiebre"], WRONG) == (0.0, 0.0)  # no human evidence


def test_their_f1_is_char_f1_for_one_quote_and_for_several(corpus):
    rng = random.Random(0)
    xs = [x for split in ("train", "dev", "test") for x in items(split) if x.gold] + [FEVER, ASTHMA]
    for x in xs:
        quotes = [q for _, _, q in candidates(x.note.text, 6)]
        for qs in [[q] for q in quotes] + [rng.sample(quotes, min(2, len(quotes))) for _ in range(30)]:
            assert f1(*measures.char_precision_recall(qs, x)) == pytest.approx(score.char_f1(qs, x), abs=1e-12)


def test_the_ceiling_is_the_best_single_quote():
    assert measures.ceiling(FEVER, 1) == 1.0
    assert measures.ceiling(WRONG, 24) == 0.0
    # no single quote holds "Tos" and "Asma" without the words between them: "Asma" alone is the best
    assert measures.ceiling(ASTHMA, 24) == measures.ceiling(ASTHMA, 1) == pytest.approx(2 * 4 / (4 + 7))
    two_words = score.with_mentions(FEVER, [((11, 22),)])  # "fiebre alta"
    assert measures.ceiling(two_words, 1) == pytest.approx(2 * 6 / (6 + 11))
    assert measures.ceiling(two_words, 2) == 1.0
    assert measures.ceiling(ASTHMA, 24) == max(score.char_f1([q], ASTHMA) for _, _, q in candidates(TEXT, 24))


def started_run(path, task: str, said: dict, recorded: dict | None = None, replies: dict | None = None):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"task": task}))
    write_lines(path / "started_test.jsonl.gz", [[note, label, text] for (note, label), text in said.items()])
    if replies is not None:
        write_lines(path / "replies_test.jsonl.gz", [[n, label, True, text] for (n, label), text in replies.items()])
    if recorded is not None:
        (path / "final_test.json").write_text(json.dumps({"split": "test", **recorded}))
    return path


BARE = Item(Note("S2", "Fiebre alta.", frozenset({"R50.9"}), {}), "R50.9", True)  # a yes item without marks


def test_a_run_s_measures_average_over_the_items_with_marks(tmp_path):
    xs = [ASTHMA, FEVER, BARE]
    said = {("S1", "J45.909"): ' "Tos seca"', ("S1", "R50.9"): ' "fiebre"', ("S2", "R50.9"): ' "Fiebre alta"'}
    every_yes = mean([2 * 3 / (8 + 7), 1.0, 0.0])  # train.py's quote_f1: the item without marks at 0
    replies = {("S2", "R50.9"): 'Verdict: yes\nEvidence: "Fiebre alta"'}
    recorded = {"quote_f1": every_yes, "official": {"f1": 0.5}}
    run = started_run(tmp_path / "run", "codiesp", said, recorded, replies)
    ceilings = [measures.ceiling(ASTHMA, 4), measures.ceiling(FEVER, 4)]
    assert ceilings == pytest.approx([8 / 11, 1.0])
    outcome = mean([2 * 3 / (8 + 7), 1.0])
    got = measures.run_measures(run, "test", "codiesp", xs, ceilings)
    assert (got.pop("unmarked"), got.pop("official")) == ({"items": 1, "said_yes": 1.0}, {"f1": 0.5})
    assert got == pytest.approx(
        {
            "run": str(run),
            "quote_f1": outcome,
            "precision": mean([3 / 8, 1.0]),
            "recall": mean([3 / 7, 1.0]),
            "over_ceiling": outcome / mean(ceilings),
            "quote_f1_every_yes": every_yes,
        }
    )
    with pytest.raises(ValueError, match="3 ceilings for 2 items with marks"):
        measures.run_measures(run, "test", "codiesp", xs, [*ceilings, 1.0])
    alone = measures.run_measures(run, "test", "codiesp", xs, None)  # without ceilings: no ratio over them
    assert "over_ceiling" not in alone and alone["quote_f1"] == pytest.approx(outcome)


def test_the_command(corpus, tmp_path):
    xs = measures.yes_items("test", "codiesp")
    assert [x.label for x in xs] == ["J45.909", "R50.9"]  # "Tos y fiebre; asma.", both with marks
    said = {("T1", "J45.909"): ' "Tos y fiebre"', ("T1", "R50.9"): ' "fiebre"'}
    # J45.909: against "asma", nothing; against "Tos" + "asma" (7 characters), 3 of the 12 quoted are marked
    f1 = mean([2 * 3 / (12 + 7), 1.0])
    run = started_run(tmp_path / "run", "codiesp", said, {"quote_f1": f1})
    out = tmp_path / "measures.json"
    measures.main(["--task", "codiesp", "--split", "test", "--L", "4", "--runs", str(run), "--out", str(out)])
    written = json.loads(out.read_text())
    ceilings = [measures.ceiling(x, 4) for x in xs]
    assert (written["items"], written["unmarked"], written["code"]) == (2, 0, code_id())
    assert written["ceiling"] == mean(ceilings)
    assert written["ceilings"] == [["T1", "J45.909", ceilings[0]], ["T1", "R50.9", ceilings[1]]]
    assert written["runs"] == [measures.run_measures(run, "test", "codiesp", xs, ceilings)]
    assert written["runs"][0]["quote_f1"] == pytest.approx(f1)
    assert written["runs"][0]["recall"] == pytest.approx(mean([3 / 7, 1.0]))


def test_a_run_is_checked(corpus, tmp_path):
    xs = measures.yes_items("test", "codiesp")
    said = {("T1", "J45.909"): ' "asma"', ("T1", "R50.9"): ' "fiebre"'}
    ceilings = [1.0, 1.0]
    with pytest.raises(ValueError, match=r"in final_test\.json"):  # its recorded quote F1 differs
        measures.run_measures(
            started_run(tmp_path / "a", "codiesp", said, {"quote_f1": 0.5}), "test", "codiesp", xs, ceilings
        )
    with pytest.raises(ValueError, match="not codiesp"):
        measures.run_measures(started_run(tmp_path / "b", "hotel", said), "test", "codiesp", xs, ceilings)
    short = {("T1", "R50.9"): ' "fiebre"'}
    with pytest.raises(ValueError, match="not those of the 2 yes items"):
        measures.run_measures(started_run(tmp_path / "c", "codiesp", short), "test", "codiesp", xs, ceilings)
    run = started_run(tmp_path / "d", "codiesp", said, {"quote_f1": 1.0})
    assert measures.run_measures(run, "test", "codiesp", xs, ceilings)["over_ceiling"] == 1.0
