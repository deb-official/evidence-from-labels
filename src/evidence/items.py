"""Items: a note and one proposed label, whose answer is yes when the note has the label and no when it lacks it.

Which labels are proposed with each note is the task's (tasks/): which of the note's labels can be shown, and how the
labels that it lacks are drawn. For CodiEsp, each code of the note is followed by a sibling code that the note lacks.

    python -m evidence.items --task movies        how many notes and items each split has, and how long they are
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from functools import cache
from statistics import mean, median

from evidence import plant, tasks
from evidence.data import SPLITS, Note, Span


@dataclass(frozen=True)
class Item:
    note: Note
    label: str
    gold: bool  # the label is one of the note's
    task: str = tasks.DEFAULT  # where the note comes from, which says how the prompt shows the label (tasks/)

    @property
    def mentions(self) -> tuple[tuple[Span, ...], ...]:
        return self.note.evidence.get(self.label, ())


@cache
def items(split: str, seed: int = 0, task: str = tasks.DEFAULT) -> tuple[Item, ...]:
    """Note by note, the labels that the task proposes with it. seed: for the labels that the task draws."""
    source = tasks.get(task)
    return tuple(
        Item(note, label, gold, task) for note in source.load(split) for label, gold in source.proposed(note, seed)
    )


def occurrences(text: str, quote: str) -> list[Span]:
    """Where a quote occurs in the text. Runs of white space match any run of white space, so a quote may join lines."""
    words = quote.split()
    if not words:
        return []
    return [m.span() for m in re.finditer(r"\s+".join(map(re.escape, words)), text)]


def statistics(split: str, task: str = tasks.DEFAULT) -> dict[str, float | int | None]:
    """How many notes a split has and how many items whose answer is yes and no; the mean number of words in a note;
    and the median number of words in the evidence of an item whose answer is yes, which is that of its shortest
    mention, over the items that have evidence. Words as the information gain counts them (plant.words)."""
    notes = tasks.get(task).load(split)
    xs = items(split, task=task)
    gold = [x for x in xs if x.gold]
    size = [min(sum(len(plant.words(x.note.text[a:b])) for a, b in m) for m in x.mentions) for x in gold if x.mentions]
    return {
        "notes": len(notes),
        "yes": len(gold),
        "no": len(xs) - len(gold),
        "words": mean(len(plant.words(n.text)) for n in notes),
        "evidence": median(size) if size else None,
        "without": len(gold) - len(size),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=tasks.DEFAULT, choices=[*tasks.TASKS, "all"])
    a = ap.parse_args(argv)
    head = ["notes", "yes items", "no items", "words per note", "evidence words", "yes items without evidence"]
    print(f"{'task':12s}{'split':7s}" + "".join(f"{h:>{len(h) + 3}s}" for h in head))
    for task in tasks.TASKS if a.task == "all" else [a.task]:
        for split in SPLITS:
            s = statistics(split, task)
            evidence = "–" if s["evidence"] is None else f"{s['evidence']:g}"
            shown = [s["notes"], s["yes"], s["no"], f"{s['words']:.1f}", evidence, s["without"]]
            print(f"{task:12s}{split:7s}" + "".join(f"{x!s:>{len(h) + 3}s}" for x, h in zip(shown, head, strict=True)))


if __name__ == "__main__":
    main()
