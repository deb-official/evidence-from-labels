"""The tasks: each makes one dataset into items of the same verification task, a note and a proposed label to which
the model answers with a verdict and quotes.

A task is a module here that defines what Task lists: how its data is fetched and read into notes, how a label is shown
in the prompt and what it means in words, which labels are proposed with each note (which of its labels can be used,
and how the labels that it lacks are drawn), the system prompt, and which labelled notes the information gain is
computed on (its training notes, or a larger set of labelled documents). Everything else is the same for every task:
the user message's layout and the reply's format (prompt.py), the gate, the scores and the rewards (score.py), and the
information gain (plant.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from evidence.data import Note
from evidence.plant import Statistic
from evidence.tasks import codiesp, hatexplain, hotel, movies, toxicspans

DEFAULT = "codiesp"


class Task(Protocol):
    """What a task module defines."""

    NAME: str  # as --task names it
    SYSTEM: str  # the system prompt: what is checked against what, and that quotes are exact
    DOCUMENT: str  # what the user message calls a note ("Case", before its text)
    NOUN: str  # what it calls a label ("code", in "Proposed code: ...")

    def fetch(self, root: Path | None = None) -> Path:
        """Downloads the data into the data folder unless it is there, checks it, and gives the data folder."""
        ...

    def load(self, split: str, root: Path | None = None) -> tuple[Note, ...]:
        """The notes of a split (train, dev or test), in a fixed order."""
        ...

    def shown(self, label: str) -> str:
        """The label as the prompt shows it."""
        ...

    def described(self, label: str) -> tuple[str, ...]:
        """What the label means, in words: one text, or one in each language with the notes' language first."""
        ...

    def proposed(self, note: Note, seed: int) -> Iterator[tuple[str, bool]]:
        """The labels proposed with the note, in order, each with whether the note has it: one item each."""
        ...

    def statistic(self, permute: int | None = None, kind: str = "gain") -> Statistic:
        """PLANT's statistic (plant.Gain), over the labelled notes that the task names: its training notes, or a larger
        set of labelled documents. permute: a seed, for the control that shuffles the labels among the notes.
        kind: which statistic of plant.STATISTICS (the information gain, the log-odds ratio, Rusert's ratio)."""
        ...


TASKS: dict[str, Task] = {
    "codiesp": codiesp,
    "hatexplain": hatexplain,
    "movies": movies,
    "toxicspans": toxicspans,
    "hotel": hotel,
}


def get(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}: one of {', '.join(TASKS)}")
    return TASKS[name]
