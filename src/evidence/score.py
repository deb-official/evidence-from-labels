"""How a reply is scored: against the human evidence, and as a reward in each training arm."""

from __future__ import annotations

import collections
from collections.abc import Sequence
from functools import cache

from evidence import tasks
from evidence.items import Item, occurrences
from evidence.plant import peak_f1, words
from evidence.prompt import Reply, parse

ARMS = ("codes", "plant", "permuted", "human", "brevity", "description")  # codes: the verdict only, in every task
COMMON = 0.1  # words in at least this share of the training notes are not description words


def brevity(quotes: Sequence[str]) -> float:
    """1 over the number of words quoted: rewards short quotes and reads nothing about the evidence (a control)."""
    n = sum(len(words(q)) for q in quotes)
    return 1.0 / n if n else 0.0


@cache
def _common(task: str) -> frozenset[str]:
    notes = tasks.get(task).load("train")
    df = collections.Counter(w for n in notes for w in set(words(n.text)))
    return frozenset(w for w, k in df.items() if k >= COMMON * len(notes))


def description_f1(quotes: Sequence[str], item: Item) -> float | None:
    """F1 of the quoted words against the words of the label's text that the note contains, common words left out (for
    CodiEsp, the code's Spanish and English description). Reads the label's text, not the labels of other notes. None
    if the note has no such word."""
    described = tasks.get(item.task).described(item.label)
    target = {w for text in described for w in words(text)} & set(words(item.note.text))
    target -= _common(item.task)
    if not target:
        return None
    quoted = [w for q in quotes for w in words(q)]
    if not quoted:
        return 0.0
    precision = sum(w in target for w in quoted) / len(quoted)
    recall = len(target & set(quoted)) / len(target)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def verbatim(quotes: Sequence[str], text: str) -> bool:
    return all(occurrences(text, q) for q in quotes)


def char_f1(quotes: Sequence[str], item: Item) -> float:
    """Character F1 of the quotes against the human evidence for the item's label, for the mention that they match best.
    Each quote in turn is taken at its occurrence that adds most of that mention's characters (the first, on a tie).
    0 if a quote is not in the note."""
    found = [occurrences(item.note.text, q) for q in quotes]
    if not item.mentions or not found or not all(found):
        return 0.0
    best = 0.0
    for mention in item.mentions:
        gold = {c for start, end in mention for c in range(start, end)}
        got: set[int] = set()
        for spans in found:
            got |= max(({*range(s, e)} for s, e in spans), key=lambda x: len((x & gold) - got))
        both = len(got & gold)
        best = max(best, 2 * both / (len(got) + len(gold)))
    return best


def gate(reply: Reply, item: Item) -> bool:
    """The verdict is right, and a yes comes with quotes that are all in the note."""
    if reply.verdict is None or reply.verdict != item.gold:
        return False
    return not item.gold or (bool(reply.quotes) and verbatim(reply.quotes, item.note.text))


def reward(arm: str, item: Item, text: str, weights: dict[str, float] | None = None) -> float:
    """1 for a right verdict whose quotes pass the gate; for a right yes, plus how good the quotes are in the arm's
    terms. weights: the item's evidence weights for the plant and permuted arms (None: the statistic has nothing)."""
    reply = parse(text)
    if not gate(reply, item):
        return 0.0
    if not item.gold or arm == "codes":
        return 1.0
    if arm == "human":
        return 1.0 + char_f1(reply.quotes, item)
    if arm in ("plant", "permuted"):
        return 1.0 + (peak_f1(reply.quotes, weights) if weights else 0.0)
    if arm == "brevity":
        return 1.0 + brevity(reply.quotes)
    if arm == "description":
        return 1.0 + (description_f1(reply.quotes, item) or 0.0)
    raise ValueError(f"unknown arm {arm!r}")
