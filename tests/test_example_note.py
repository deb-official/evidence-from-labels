"""The example note's rule (scripts/example_note.py), on examples made up here."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import example_note


def example(name, text, mentions):
    return SimpleNamespace(note=SimpleNamespace(id=name, text=text), label="J45.909", mentions=mentions)


def test_the_shortest_mention_counts_every_span_of_a_mention():
    x = example("a", "asma bronquial y tos", [((0, 4), (5, 14)), ((17, 20),)])  # "asma" + "bronquial"; "tos"
    assert example_note.shortest(x) == 1
    y = example("b", "asma bronquial y tos", [((0, 4), (5, 14))])
    assert example_note.shortest(y) == 2
    shares = example_note.shares([x, y, y, example("c", "uno dos tres cuatro cinco", [((0, 25),)])])
    assert shares == {"examples": 4, "1": 0.25, "2-4": 0.5, "5+": 0.25}


def test_the_note_is_the_first_with_the_length_on_which_every_reward_prefers():
    short = example("short", "tos", [((0, 3),)])  # one word: left out
    no_exact = example("no exact", "asma bronquial", [((0, 14),)])
    both = example("both", "asma bronquial", [((0, 14),)])
    later = example("later", "asma bronquial", [((0, 14),)])
    prefers = {
        "brevity": {(x.note.id, x.label): {"asma"} for x in (short, no_exact, both, later)},
        "exact": {(x.note.id, x.label): {"asma bronquial"} for x in (both, later)},
    }
    assert example_note.pick([short, no_exact, both, later], prefers) == (both, 1)
    with pytest.raises(SystemExit, match="no example"):
        example_note.pick([short, no_exact], prefers)
