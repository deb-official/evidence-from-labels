"""PLANT's statistic: how much a word's presence in a note tells about a label's presence, from (note, label) pairs
alone.

Nothing here reads the evidence spans. For a word w and a label c over n notes, the information gain is
H(c) - H(c | w), signed: negative when w makes c less likely. A note's evidence weights are its words' positive gains,
divided by the largest one in the note. The peak is the words that weigh at least half as much as the top one.

The notes that the statistic is computed on are the task's (tasks/): its training notes, or a larger set of labelled
documents.
"""

from __future__ import annotations

import collections
import random
import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Protocol

import numpy as np

from evidence.data import Note

WORD = re.compile(r"[^\W_]+")
PEAK = 0.5
KEPT = 64  # labels whose counts a Gain keeps


def norm(word: str) -> str:
    """Lower case, accents stripped."""
    return "".join(c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn")


def words(text: str) -> list[str]:
    return [norm(m.group()) for m in WORD.finditer(text)]


def entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


class Statistic(Protocol):
    """What the rewards and the evaluation read of a task's statistic: a note's evidence weights for a label."""

    def weights(self, note: Note, label: str, leave_out: bool = False) -> dict[str, float] | None: ...


class Gain:
    """Signed information gain of the words of a set of notes about their labels.

    permute: a seed. Then each note is given another note's set of labels (the sets themselves and their frequencies
    are kept), which leaves the statistic no real link between words and labels. The control arm uses it."""

    def __init__(self, notes: Sequence[Note], permute: int | None = None):
        self.index = {n.id: i for i, n in enumerate(notes)}
        present = [set(words(n.text)) for n in notes]
        df = collections.Counter(w for s in present for w in s)
        self.vocab = {w: j for j, w in enumerate(sorted(w for w, k in df.items() if k >= 2))}
        # which words each note has, as their places in the vocabulary (a matrix of notes by words, kept sparse)
        self.rows = [np.array(sorted(self.vocab[w] for w in s if w in self.vocab), dtype=np.int64) for s in present]
        labels = [n.labels for n in notes]
        if permute is not None:
            random.Random(permute).shuffle(labels)
        self.labels = labels
        self.n_with = self.count(range(len(notes)))
        self.kept: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def count(self, notes: Iterable[int]) -> np.ndarray:
        """For each word of the vocabulary, how many of these notes (by place) have it. Exact, in floats."""
        found = [np.zeros(0, dtype=np.int64), *(self.rows[i] for i in notes)]
        return np.bincount(np.concatenate(found), minlength=len(self.vocab)).astype(float)

    def counts(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        """Which notes have the label (1 or 0, by place), and for each word how many of them have it. Kept for the last
        KEPT labels asked for, so that a label's gain for many notes counts its notes once."""
        if label not in self.kept:
            if len(self.kept) >= KEPT:
                del self.kept[next(iter(self.kept))]
            y = np.array([label in s for s in self.labels], dtype=float)
            self.kept[label] = y, self.count(np.flatnonzero(y))
        return self.kept[label]

    def gain(self, label: str, leave_out: str | None = None) -> np.ndarray | None:
        """Over all the notes, or all but one. None if no note left has the label.

        leave_out: a note's id. A note that the statistic was not computed on leaves nothing out."""
        y, both = self.counts(label)
        both, has_w, has_c, n = both.copy(), self.n_with.copy(), y.sum(), len(y)
        if leave_out is not None and leave_out in self.index:
            i = self.index[leave_out]
            both[self.rows[i]] -= y[i]
            has_w[self.rows[i]] -= 1
            has_c, n = has_c - y[i], n - 1
        if has_c == 0:
            return None
        p1, p0 = both / np.maximum(has_w, 1), (has_c - both) / np.maximum(n - has_w, 1)
        g = entropy(np.array(has_c / n)) - (has_w * entropy(p1) + (n - has_w) * entropy(p0)) / n
        return np.where(p1 > p0, g, -g)

    def weights(self, note: Note, label: str, leave_out: bool = False) -> dict[str, float] | None:
        """The note's evidence weights for the label, in (0, 1]. None if no word of the note has a positive gain.

        leave_out: compute the gain without this note, if the statistic was computed on it."""
        g = self.gain(label, note.id if leave_out else None)
        if g is None:
            return None
        mine = {w: g[self.vocab[w]] for w in set(words(note.text)) if w in self.vocab}
        positive = {w: x for w, x in mine.items() if x > 0}
        if not positive:
            return None
        top = max(positive.values())
        return {w: x / top for w, x in positive.items()}


def peak_f1(quotes: Sequence[str], weights: dict[str, float]) -> float:
    """Soft F1 of quotes against the peak of the weights. Precision: the mean weight of the quoted words. Recall: the
    weight of the peak's words that are quoted, over the weight of the whole peak.

    Sums over sets of words run in the words' sorted order, so the result does not depend on the order in which a set
    or a dict happens to hold them, which differs between processes (PYTHONHASHSEED): it is the same to the last bit
    in every process."""
    return soft_f1([w for q in quotes for w in words(q)], weights, peak_of(weights))


def peak_of(weights: dict[str, float]) -> tuple[dict[str, float], float]:
    """The peak's words with their weights, and the peak's total weight."""
    peak = {w: x for w, x in weights.items() if x >= PEAK}
    return peak, sum(peak[w] for w in sorted(peak))


def soft_f1(quoted: Sequence[str], weights: dict[str, float], peak: tuple[dict[str, float], float]) -> float:
    """peak_f1 of the quoted words (plant.words of the quotes, in order), with the peak given as peak_of gives it: for
    scoring many quotes against the same weights."""
    if not quoted:
        return 0.0
    precision = sum(weights.get(w, 0.0) for w in quoted) / len(quoted)
    top, total = peak
    recall = sum(top[w] for w in sorted(set(quoted)) if w in top) / total
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
