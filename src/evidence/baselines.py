"""References that learn nothing: what quoting a few words picked by a fixed rule scores, on the items whose label is
right.

    python -m evidence.baselines --split dev
    python -m evidence.baselines --split dev --task movies

Each rule quotes the run of 1, 3 or 5 words of the note around one word: the word with the largest information gain
about the label (PLANT's statistic, from labels alone: over the training notes, or the larger set of labelled documents
that the task names), the rarest word of the label's text in the notes' language that the note contains (for CodiEsp,
the code's Spanish description), or a word picked at random. The verdict is taken to be right, so these score the
quotes alone.
"""

from __future__ import annotations

import argparse
import collections
import math
import random
import re
from collections.abc import Callable
from statistics import mean

from evidence import tasks
from evidence.data import SPLITS, Note
from evidence.items import Item, items
from evidence.plant import WORD, Gain, Statistic, norm, words
from evidence.score import char_f1

SIZES = (1, 3, 5)


def around(text: str, found: list[re.Match[str]], i: int, size: int) -> tuple[str, ...]:
    """The run of `size` words centred on word i (moved inwards at the ends of the note), as one quote."""
    lo = max(0, min(i - (size - 1) // 2, len(found) - size))
    hi = min(len(found), lo + size)
    return (text[found[lo].start() : found[hi - 1].end()],)


def window(text: str, score: Callable[[str], float], size: int) -> tuple[str, ...]:
    """The run of `size` words around the word that scores highest (the first, on a tie). No quote if no word scores
    above 0."""
    found = list(WORD.finditer(text))
    best = max(range(len(found)), key=lambda i: (score(norm(found[i].group())), -i), default=None)
    if best is None or score(norm(found[best].group())) <= 0:
        return ()
    return around(text, found, best, size)


class Rules:
    """The three rules, with what they need from the training notes. gain: the task's statistic, if it is not computed
    over the training notes."""

    def __init__(self, train: tuple[Note, ...], seed: int = 0, gain: Statistic | None = None):
        self.gain = Gain(train) if gain is None else gain
        df = collections.Counter(w for n in train for w in set(words(n.text)))
        self.idf = {w: math.log((len(train) + 1) / (k + 1)) for w, k in df.items()}
        self.unseen = math.log(len(train) + 1)
        self.seed = seed

    def information_gain(self, x: Item, size: int) -> tuple[str, ...]:
        w = self.gain.weights(x.note, x.label)
        return window(x.note.text, lambda t: w.get(t, 0.0), size) if w else ()

    def description(self, x: Item, size: int) -> tuple[str, ...]:
        mine = set(words(tasks.get(x.task).described(x.label)[0]))
        return window(x.note.text, lambda t: self.idf.get(t, self.unseen) if t in mine else 0.0, size)

    def random(self, x: Item, size: int) -> tuple[str, ...]:
        found = list(WORD.finditer(x.note.text))
        i = random.Random(f"{self.seed}/{x.note.id}/{x.label}/{size}").randrange(len(found))
        return around(x.note.text, found, i, size)


def table(split: str, task: str = tasks.DEFAULT) -> dict[str, dict[int, float]]:
    """Evidence F1 of each rule and window size over the split's items with a right label."""
    source = tasks.get(task)
    rules = Rules(source.load("train"), gain=source.statistic())
    gold = [x for x in items(split, task=task) if x.gold]
    return {
        name: {size: mean(char_f1(getattr(rules, name)(x, size), x) for x in gold) for size in SIZES}
        for name in ("information_gain", "description", "random")
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=SPLITS)
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    a = ap.parse_args(argv)
    print(f"{a.task}: evidence F1 on {a.split}, items with a right label, verdict taken as right")
    print(f"{'rule':20s}" + "".join(f"{f'{s} word' + 's' * (s > 1):>10s}" for s in SIZES))
    for name, row in table(a.split, a.task).items():
        print(f"{name.replace('_', ' '):20s}" + "".join(f"{row[s]:10.3f}" for s in SIZES))


if __name__ == "__main__":
    main()
