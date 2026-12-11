from evidence import toy


def test_candidates():
    types, surface = toy.candidates("Fiebre alta; FIEBRE y tos.")
    assert types == ["fiebre", "alta", "y", "tos"]
    assert surface == ["Fiebre", "alta", "y", "tos"]


def test_the_human_arm_learns_the_marked_word(corpus):
    """On the made-up notes, the human evidence for R50.9 is always the word for fever."""
    t = toy.train("human", seed=0, epochs=30)
    assert max(t["R50.9"], key=t["R50.9"].get) == "fiebre"
    assert toy.evaluate(t, "dev") > toy.evaluate({}, "dev")


def test_no_reward_no_learning(corpus):
    assert all(not row for row in toy.train("none", seed=0).values())
