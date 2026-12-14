import pytest

from evidence import curve, dials, score, train
from evidence.items import items

SPECS = {
    "topk": "4,4",
    "power": "16",
    "trap": "3,1",
    "mixw": "0.9",
}
SETTINGS = {
    "topk": {"top_k": 4, "top_words": 4},
    "power": {"power": 16.0},
    "trap": {"trap_words": 3, "trap_bonus": 1.0},
    "mixw": {"mix_share": 0.9},
}


def test_a_dial_scorer_gives_training_s_reward_less_1(corpus):
    """Each candidate's value is score.reward of a reply that quotes it and passes the gate, less 1, with the cut that
    train.py computes for topk: so v3's analysis reads the dial arms as training pays them."""
    scorers = curve.extras([f"{arm}=evidence.dials:{arm}:{arg}" for arm, arg in SPECS.items()])
    stat = curve.Rewards("codiesp", "dev").gain
    paid = dict.fromkeys(SPECS, 0)
    for x in (x for x in items("dev") if x.gold):
        quotes = [q for _, _, q in curve.candidates(x.note.text, 4)]
        w = stat.weights(x.note, x.label, False)
        for arm, f in scorers.items():
            setting = SETTINGS[arm]
            cut = train.top_cut(x, w, 4, 4) if arm == "topk" else None
            want = [
                score.reward(arm, x, f'Verdict: yes\nEvidence: "{q}"', w, setting=setting, cut=cut) - 1 for q in quotes
            ]
            got = f(x, quotes)
            assert got == pytest.approx(want, abs=1e-12), arm
            paid[arm] += bool(got.any())
    assert min(paid.values()) >= 2, paid


def test_the_dial_scorers_refuse_a_note_the_statistic_counted_and_bad_settings(corpus):
    x = next(x for x in items("train") if x.gold)
    with pytest.raises(ValueError, match="counted"):
        dials.power("2")(x, ["a"])
    for make, arg in (
        (dials.topk, "0,4"),
        (dials.topk, "4"),
        (dials.power, "0"),
        (dials.trap, "0,1"),
        (dials.trap, "3,0"),
        (dials.mixw, "1.5"),
    ):
        with pytest.raises(ValueError, match=r"give|at least|above|in \[0, 1\]"):
            make(arg)
