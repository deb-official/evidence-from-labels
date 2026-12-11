import re

from evidence import baselines
from evidence.plant import WORD

TEXT = "Tos seca, fiebre alta y disnea."


def test_around_moves_inwards_at_the_ends():
    found = list(WORD.finditer(TEXT))
    assert baselines.around(TEXT, found, 2, 1) == ("fiebre",)
    assert baselines.around(TEXT, found, 2, 3) == ("seca, fiebre alta",)
    assert baselines.around(TEXT, found, 0, 3) == ("Tos seca, fiebre",)
    assert baselines.around(TEXT, found, 5, 3) == ("alta y disnea",)
    assert baselines.around(TEXT, found, 1, 9) == (TEXT[:-1],)


def test_window_takes_the_best_word_and_needs_one():
    score = {"fiebre": 0.5, "disnea": 0.9}
    assert baselines.window(TEXT, lambda w: score.get(w, 0.0), 1) == ("disnea",)
    assert baselines.window(TEXT, lambda w: 0.0, 3) == ()
    assert baselines.window("", lambda w: 1.0, 3) == ()


def test_rules(corpus):
    from evidence.data import load
    from evidence.items import items

    rules = baselines.Rules(load("train"))
    fever = next(x for x in items("dev") if x.code == "R50.9")
    assert rules.description(fever, 1) == ("Fiebre",)  # the description's word that the note has
    assert rules.random(fever, 1) == rules.random(fever, 1)  # seeded by the item
    (quote,) = rules.information_gain(fever, 1)
    assert re.fullmatch(r"\w+", quote)
