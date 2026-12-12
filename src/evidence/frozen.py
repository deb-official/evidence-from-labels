"""The frozen arm's score of quotes: how much the quotes alone, and the note without them, sway the verdict of the model
that training started from.

That model is the policy with its adapter switched off, so it never changes during a run. For a version x of the note,
P(yes | x) is its probability of the verdict yes, normalized over yes and no: the task's own prompt is built with x in
place of the note, the reply is begun as `Verdict:`, and the probabilities that the next token is " yes" or " no" are
compared. For the quotes Q of a reply that passes the gate on an item whose answer is yes:

    sufficiency  P(yes | Q alone, joined by " ... ", in place of the note)
    necessity    P(yes | the note) - P(yes | the note with every occurrence of each quote removed)
    q            (sufficiency + max(0, necessity)) / 2, in [0, 1]

So quotes score high when they make the model say yes on their own, and when the note without them makes it less sure.
The two scores take the form of SelfCite's context ablation: how likely the answer stays with the cited text alone
(sufficiency), and how much less likely it gets when the cited text is removed (necessity). Video-CER (Tao et al.,
arXiv 2612.16076) trains with GRPO on the same two rewards, read from a frozen scorer, for the segments of a video that
a reply cites. Here both are read from the starting model's verdict on the task's own prompt, not from the policy's own
reply.

The calls for all the replies of an update are made in one batch, and the same quotes to the same item are scored
once. P(yes | the note) is kept for the whole run (the model does not change), and saved in a run's snapshots, so that
a resumed run uses the same numbers.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import replace

import torch

from evidence.items import Item, occurrences
from evidence.lm import Policy
from evidence.prompt import messages

BEGUN = "Verdict:"  # the reply as it is begun for the model, which then gives its verdict
JOINED = " ... "  # between the quotes, when they stand alone in place of the note


def verdict_tokens(tok) -> tuple[int, int]:
    """The tokens of the verdicts yes and no right after `Verdict:`, as the reply's format writes them."""
    begun = tok.encode(BEGUN, add_special_tokens=False)
    found = []
    for word in ("yes", "no"):
        ids = tok.encode(f"{BEGUN} {word}", add_special_tokens=False)
        if ids[: len(begun)] != begun or len(ids) == len(begun):
            raise ValueError(f"the tokenizer does not keep {BEGUN!r} apart from the verdict that follows it")
        found.append(ids[len(begun)])
    if found[0] == found[1]:
        raise ValueError("the verdicts yes and no begin with the same token")
    return found[0], found[1]


def removed(text: str, quotes: Sequence[str]) -> str:
    """The text with every occurrence of each quote cut out (runs of white space match any, as in items.occurrences)."""
    kept, at = [], 0
    for start, end in sorted(span for q in quotes for span in occurrences(text, q)):
        if start > at:
            kept.append(text[at:start])
        at = max(at, end)
    kept.append(text[at:])
    return "".join(kept)


def in_place(item: Item, text: str) -> Item:
    """The item with another text in place of its note's."""
    return replace(item, note=replace(item.note, text=text))


class Frozen:
    """The frozen arm's scores of quotes, from the policy with its adapter switched off."""

    def __init__(self, policy: Policy, budget: int = 16000):
        self.policy, self.budget = policy, budget
        self.tokens = list(verdict_tokens(policy.tok))
        self.whole: dict[tuple[str, str], float] = {}  # P(yes | the note), by note id and label
        self.calls = 0  # prompts read by the last call of scores()

    def p_yes(self, versions: Sequence[Item]) -> list[float]:
        """P(yes | x) for each version x of an item, in one batch."""
        prompts = [self.policy.render(messages(x)) + BEGUN for x in versions]
        with self.policy.without_adapter():
            logits = self.policy.next_logits(prompts, self.tokens, self.budget)
        return torch.softmax(logits, -1)[:, 0].tolist()

    def scores(self, replies: Sequence[tuple[Item, Sequence[str]]]) -> list[tuple[float, float, float]]:
        """For each item whose answer is yes and the quotes of a reply to it that passes the gate: q, sufficiency and
        necessity."""
        todo: dict[tuple[str, str, tuple[str, ...]], Item] = {}
        for x, quotes in replies:
            todo.setdefault((x.note.id, x.label, tuple(quotes)), x)
        new: dict[tuple[str, str], Item] = {}
        for (note, label, _), x in todo.items():
            if (note, label) not in self.whole:
                new.setdefault((note, label), x)
        versions = list(new.values())
        for (_, _, quotes), x in todo.items():
            versions += [in_place(x, JOINED.join(quotes)), in_place(x, removed(x.note.text, quotes))]
        p = self.p_yes(versions)
        self.calls = len(versions)
        self.whole |= dict(zip(new, p[: len(new)], strict=True))
        got = {}
        for i, (key, _) in enumerate(todo.items()):
            alone, without = p[len(new) + 2 * i], p[len(new) + 2 * i + 1]
            necessity = self.whole[key[:2]] - without
            got[key] = ((alone + max(0.0, necessity)) / 2, alone, necessity)
        return [got[x.note.id, x.label, tuple(quotes)] for x, quotes in replies]

    def state(self) -> dict:
        """What a resumed run needs: P(yes | the note) of every item scored so far."""
        return {"whole": [[note, label, p] for (note, label), p in self.whole.items()]}

    def load(self, state: dict) -> None:
        self.whole = {(note, label): p for note, label, p in state["whole"]}


def for_curves(policy: Policy | None = None) -> Callable[[Item, list[str]], list[float]]:
    """The frozen arm's score of quotes as a reward from a model for the curve module: `python -m evidence.curve
    --from ... --extra frozen=evidence.frozen:for_curves`. Each candidate quote is scored alone, as a reply that quotes
    only it, by the model that training starts from. Without a policy, that model is EVIDENCE_FROZEN_MODEL (a name from
    models.py or a folder; Qwen3-4B by default), read with EVIDENCE_FROZEN_BUDGET tokens per batch (32000 by
    default)."""
    if policy is None:
        from evidence.models import resolve

        policy = Policy.load(resolve(os.environ.get("EVIDENCE_FROZEN_MODEL", "Qwen3-4B")))
    frozen = Frozen(policy, int(os.environ.get("EVIDENCE_FROZEN_BUDGET", "32000")))

    def score(item: Item, quotes: list[str]) -> list[float]:
        return [q for q, _, _ in frozen.scores([(item, (quote,)) for quote in quotes])]

    return score
