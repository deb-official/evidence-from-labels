"""Scoring a model's replies on a split: the verdicts, the quotes, and how well the quotes match the human evidence.

Two numbers measure the quotes, both over the items whose label is right and against the human evidence (score.char_f1):
- quote F1, of the quotes alone: the reply is begun for the model as a yes (prompt.STARTED) and it writes the quotes.
  0 if a quote is not in the note.
- evidence F1, end to end: the quotes of its own reply when the reply passes the gate, and 0 when it does not. So a
  model scores only if it says yes, quotes the note exactly, and quotes the part of it that the annotators marked.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from evidence.items import Item
from evidence.plant import Statistic, peak_f1, words
from evidence.prompt import STARTED, parse
from evidence.score import char_f1, gate, verbatim


@dataclass(frozen=True)
class Scored:
    id: str
    label: str
    gold: bool
    verdict: bool | None  # None: no verdict line
    quotes: int
    quoted_words: int
    verbatim: bool  # every quote is in the note (true when there are none)
    passed: bool  # the gate: a right verdict, and a yes with quotes that are all in the note
    human: float | None  # items with a right label: char F1 against the human evidence if passed, else 0
    peak: float | None  # items with a right label and label-only weights: peak F1 if passed, else 0


def score_one(item: Item, text: str, weights: dict[str, float] | None) -> Scored:
    reply = parse(text)
    passed = gate(reply, item)
    human = peak = None
    if item.gold:
        human = char_f1(reply.quotes, item) if passed else 0.0
        if weights:
            peak = peak_f1(reply.quotes, weights) if passed else 0.0
    return Scored(
        item.note.id,
        item.label,
        item.gold,
        reply.verdict,
        len(reply.quotes),
        sum(len(words(q)) for q in reply.quotes),
        verbatim(reply.quotes, item.note.text),
        passed,
        human,
        peak,
    )


def score(items: Sequence[Item], texts: Sequence[str], gain: Statistic) -> list[Scored]:
    """gain: the task's statistic, computed from labels alone (the items' notes must not be among its notes)."""
    return [
        score_one(x, t, gain.weights(x.note, x.label) if x.gold else None) for x, t in zip(items, texts, strict=True)
    ]


def started(items: Sequence[Item], continuations: Sequence[str]) -> list[float]:
    """Quote F1 of each item whose label is right, from what the model wrote after STARTED."""
    return [char_f1(parse(STARTED + t).quotes, x) for x, t in zip(items, continuations, strict=True)]


def summary(scored: Sequence[Scored], quotes: Sequence[float] = ()) -> dict[str, float | int | None]:
    """scored: every item of a split; quotes: the quote F1 of its items whose label is right (started)."""

    def share(xs: Sequence[float]) -> float | None:
        return mean(xs) if xs else None

    gold = [s for s in scored if s.gold]
    wrong = [s for s in scored if not s.gold]
    quoting = [s for s in scored if s.quotes]
    passed_yes = [s for s in gold if s.passed]
    return {
        "items": len(scored),
        "gold": len(gold),  # items whose label is right
        "quote_f1": share(quotes),
        "format": share([s.verdict is not None for s in scored]),
        "accuracy": share([s.verdict == s.gold for s in scored]),
        "recall": share([s.verdict is True for s in gold]),
        "specificity": share([s.verdict is False for s in wrong]),
        "verbatim": share([s.verbatim for s in quoting]),
        "passed": share([s.passed for s in scored]),
        "evidence_f1": share([s.human for s in gold]),  # type: ignore[misc]
        "evidence_f1_passed": share([s.human for s in passed_yes]),  # type: ignore[misc]
        "peak_f1": share([s.peak for s in gold if s.peak is not None]),  # type: ignore[misc]
        "quoted_words": median([s.quoted_words for s in passed_yes]) if passed_yes else None,
    }


def write_lines(path: Path, rows: Iterable[list]) -> None:
    """Replies as JSON lines, gzipped without a time stamp, so that a rerun gives the same bytes."""
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())


def read_lines(path: Path) -> list[list]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
