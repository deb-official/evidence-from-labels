import pytest
import torch

from evidence import frozen
from evidence.items import items
from evidence.prompt import messages

TEXT = "Tos seca y fiebre alta. Asma conocida; fiebre de nuevo."


def test_removed():
    assert frozen.removed(TEXT, ["fiebre"]) == "Tos seca y  alta. Asma conocida;  de nuevo."  # every occurrence
    assert frozen.removed(TEXT, ["fiebre alta", "alta. Asma"]) == "Tos seca y  conocida; fiebre de nuevo."  # overlap
    assert frozen.removed("tos y\nfiebre alta", ["y fiebre"]) == "tos  alta"  # white space matches any
    assert frozen.removed(TEXT, []) == TEXT


def test_verdict_tokens(policy):
    yes, no = frozen.verdict_tokens(policy.tok)
    assert policy.tok.decode([yes]) == " yes" and policy.tok.decode([no]) == " no"


def p_yes(policy, x, text: str) -> float:
    """P(yes) of the model without its adapter for the item with the text in place of its note, read alone."""
    prompt = policy.render(messages(frozen.in_place(x, text))) + frozen.BEGUN
    with policy.without_adapter():
        logits = policy.next_logits([prompt], list(frozen.verdict_tokens(policy.tok)))
    return float(torch.softmax(logits, -1)[0, 0])


def test_scores_are_the_starting_model_s(corpus, policy):
    pneumonia, fever = (x for x in items("train") if x.note.id == "S1" and x.gold)
    replies = [(fever, ("fiebre",)), (fever, ("tos", "basal")), (pneumonia, ("fiebre",)), (fever, ("fiebre",))]
    f = frozen.Frozen(policy, budget=300)
    got = f.scores(replies)
    assert got[0] == got[3]  # the same quotes to the same item are scored once
    assert f.calls == 2 + 2 * 3  # two notes whole, and each of three pairs of item and quotes alone and removed
    for (x, quotes), (q, sufficiency, necessity) in zip(replies, got, strict=True):
        alone = p_yes(policy, x, " ... ".join(quotes))
        without = p_yes(policy, x, frozen.removed(x.note.text, quotes))
        assert sufficiency == pytest.approx(alone, abs=1e-5)
        assert necessity == pytest.approx(p_yes(policy, x, x.note.text) - without, abs=1e-5)
        assert q == pytest.approx((sufficiency + max(0.0, necessity)) / 2) and 0 <= q <= 1
    again = f.scores(replies[:1])
    assert f.calls == 2 and again[0] == pytest.approx(got[0], abs=1e-5)  # the note whole was kept from the first call


def test_scores_do_not_depend_on_the_adapter(corpus, policy):
    x = next(x for x in items("train") if x.gold)
    before = frozen.Frozen(policy).scores([(x, ("fiebre",))])
    prompt = [policy.render(messages(x))]
    own = policy.next_logits(prompt, [0, 1])
    with torch.no_grad():
        for n, p in policy.model.named_parameters():
            if n.endswith((".A", ".B")):
                p.add_(0.5 * torch.randn_like(p))
    assert not torch.allclose(own, policy.next_logits(prompt, [0, 1]))  # the policy changed
    assert frozen.Frozen(policy).scores([(x, ("fiebre",))]) == before  # the frozen model did not


def test_kept_numbers_go_into_a_snapshot_and_back(corpus, policy, tmp_path):
    x = next(x for x in items("train") if x.gold)
    f = frozen.Frozen(policy)
    f.scores([(x, ("fiebre",))])
    torch.save(f.state(), tmp_path / "state.pt")
    g = frozen.Frozen(policy)
    g.load(torch.load(tmp_path / "state.pt", weights_only=True))
    assert g.whole == f.whole and len(g.whole) == 1


def test_for_curves_scores_each_quote_alone(corpus, policy):
    """The curve module's reward from the frozen copy is the training arm's score of a reply that quotes only it."""
    x = next(x for x in items("dev") if x.gold)
    quotes = ["fiebre", "tos", "fiebre"]
    got = frozen.for_curves(policy)(x, quotes)
    want = [q for q, _, _ in frozen.Frozen(policy).scores([(x, (quote,)) for quote in quotes])]
    assert got == pytest.approx(want, abs=1e-6) and got[0] == got[2] and len(got) == 3
