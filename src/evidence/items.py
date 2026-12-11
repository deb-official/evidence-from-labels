"""Items: a note and one proposed code. Half of them carry a code of the note, half a code that it lacks.

A wrong code is a sibling of a right one: another code of the same 3-character category (A23.0 for A23.9) when the list
of valid codes has one that the note lacks, else a code of the same block (A2x). The model has to read the note to tell
them apart, and can't answer from the code alone.

A gold code that the list of valid codes lacks has no text to show the model. These are categories above the codes in
the list, about 4% of the pairs. They are left out, as positives and as negatives, but they still count as labels when
the information gain is computed.
"""

from __future__ import annotations

import collections
import random
import re
from dataclasses import dataclass
from functools import cache

from evidence.data import Note, Span, descriptions, load


@dataclass(frozen=True)
class Item:
    note: Note
    code: str
    gold: bool  # the code is one of the note's

    @property
    def mentions(self) -> tuple[tuple[Span, ...], ...]:
        return self.note.evidence.get(self.code, ())


@cache
def _family() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Valid codes by 3-character category and by block (letter and first digit)."""
    category, block = collections.defaultdict(list), collections.defaultdict(list)
    for code in sorted(descriptions()):
        category[code[:3]].append(code)
        block[code[:2]].append(code)
    return category, block


def wrong_code(note: Note, code: str, rng: random.Random) -> str | None:
    category, block = _family()
    for pool in (category[code[:3]], block[code[:2]]):
        free = [c for c in pool if c not in note.codes]
        if free:
            return rng.choice(free)
    return None


@cache
def items(split: str, seed: int = 0) -> tuple[Item, ...]:
    """For every gold code with a text: the code, and a wrong sibling drawn for it."""
    out = []
    known = descriptions()
    for note in load(split):
        for code in sorted(note.codes):
            if code not in known:
                continue
            out.append(Item(note, code, True))
            wrong = wrong_code(note, code, random.Random(f"{seed}/{note.id}/{code}"))
            if wrong is not None:
                out.append(Item(note, wrong, False))
    return tuple(out)


def occurrences(text: str, quote: str) -> list[Span]:
    """Where a quote occurs in the text. Runs of white space match any run of white space, so a quote may join lines."""
    words = quote.split()
    if not words:
        return []
    return [m.span() for m in re.finditer(r"\s+".join(map(re.escape, words)), text)]
