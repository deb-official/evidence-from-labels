"""Hotel reviews: TripAdvisor reviews (Wang et al., 2010), each labelled positive or negative on one aspect of the
hotel, its location, its service or its cleanliness, as Bao et al. (2018) processed them for R2A, with 200 reviews per
aspect in which annotators marked the words that justify the label. The authors give the data for research only.

Bao et al.'s archive is downloaded into the data folder's hotel/ and checked by SHA-256. Only the files that are read
are unpacked, into hotel/extracted: for each aspect, the labelled reviews (data/oracle/hotel_<aspect>.train) and the
annotated ones (data/target/hotel_<aspect>.train).

A review's text is the archive's, as it is: lower case, its tokens separated by single spaces (where two spaces meet,
there is an empty token between them). The annotators' rationale flags each of those tokens, and a review's evidence for
its label is one mention: the flagged tokens, each run of consecutive tokens a piece (empty tokens are not counted). A
review with more or fewer flags than tokens would be left out; none has (split at every white space instead, two
reviews would seem to have one flag too many).

Labels: an aspect and a polarity, six in all: location: positive, location: negative, and so on (the archive's label 1
is positive).

Splits: dev has 50 annotated reviews of each aspect, drawn with a fixed seed, and test the other 150. Each annotated
review is among the labelled reviews of its aspect too (6 of them with the other label there; the annotated files' label
is kept), and some among those of another aspect. train has the labelled reviews of each aspect less those whose text
is an annotated review's, of any aspect, and less the repeats of a text, texts compared with case and white space
normalized: all of them for location, and a fixed random 20,000 of them for service and for cleanliness. One row in
eight repeats an earlier one, nearly always a negative review: the files have as many positive reviews as negative ones,
and without the repeats 55% of the reviews are positive.

The information gain is computed for each aspect apart, over the same labelled reviews of the aspect that train draws
from: a label's gain compares the reviews of its aspect that have it with those that have the other label.

Items: every review gives an item whose answer is yes for its label, and one whose answer is no for the other label of
its aspect. Only the annotated reviews, of dev and test, have evidence.
"""

from __future__ import annotations

import random
import re
import zipfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from evidence.data import SPLITS, Note, fetched, folder, pieces, sha256
from evidence.plant import STATISTICS

NAME = "hotel"
SYSTEM = (
    "You check labels about one aspect of a hotel, its location, its service or its cleanliness, against reviews. The "
    "reviews are in lower case, with spaces around punctuation. Read the review and the proposed label. Say whether "
    "the review supports the label. If it does, quote the words of the review that show it, exactly as they are "
    "written."
)
DOCUMENT = "Review"
NOUN = "label"
ASPECTS = ("Location", "Service", "Cleanliness")  # as the archive names them
MEANING = {
    "location: positive": "the reviewer likes the hotel's location",
    "location: negative": "the reviewer dislikes the hotel's location",
    "service: positive": "the reviewer likes the hotel's service and staff",
    "service: negative": "the reviewer dislikes the hotel's service and staff",
    "cleanliness: positive": "the reviewer finds the hotel clean",
    "cleanliness: negative": "the reviewer finds the hotel dirty",
}
SOURCE = (  # url, sha256
    "https://people.csail.mit.edu/yujia/files/r2a/data.zip",
    "23fcb4cac883ec1de86d83a7747294d7fdae10061d3803fd4c34c930e66f25de",
)
NEEDED = re.compile(r"data/(oracle|target)/hotel_(Location|Service|Cleanliness)\.train")
DEV = 50  # annotated reviews of each aspect
TRAIN = 20_000  # labelled reviews of each aspect, at most


def label(aspect: str, positive: bool) -> str:
    return f"{aspect.lower()}: {'positive' if positive else 'negative'}"


OTHER = {label(a, y): label(a, not y) for a in ASPECTS for y in (True, False)}


def needed(member: str) -> bool:
    """The files that are read: the labelled and the annotated reviews of each aspect. Not the other targets' files, nor
    the machine's attention, nor the beer reviews."""
    return NEEDED.fullmatch(member) is not None


def fetch(root: Path | None = None) -> Path:
    """Downloads the archive unless it is there already, checks its SHA-256, and unpacks the files that are read."""
    root = root or folder()
    (root / NAME).mkdir(parents=True, exist_ok=True)
    archive = fetched(root / NAME / "data.zip", *SOURCE, sha256)
    unpacked = root / NAME / "extracted"
    if not unpacked.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked.with_suffix(".part"), [m for m in z.namelist() if needed(m)])
        unpacked.with_suffix(".part").replace(unpacked)
    return root


def rows(path: Path) -> list[list[str]]:
    """A file of tab-separated values, without its header."""
    if not path.exists():
        raise SystemExit(f"no hotel reviews in {path.parent.parent}: run `python -m evidence.data --task hotel` first")
    return [line.split("\t") for line in path.read_text(encoding="utf-8").split("\n")[1:] if line]


def normalized(text: str) -> str:
    """Lower case, and every run of white space one space: how texts are compared."""
    return " ".join(text.lower().split())


def _base(root: Path | None) -> Path:
    return (root or folder()) / NAME / "extracted" / "data"


@cache
def annotated(aspect: str, root: Path | None = None) -> tuple[Note, ...]:
    """The annotated reviews of an aspect, in the file's order, each with its evidence for its label."""
    notes = []
    for i, (_, y, text, rationale, *_) in enumerate(rows(_base(root) / "target" / f"hotel_{aspect}.train")):
        tokens, flags = text.split(" "), rationale.split(" ")
        if len(tokens) != len(flags):
            continue
        spans, marked, at = [], [], 0  # where each non-empty token is, and which of them are flagged
        for token, flag in zip(tokens, flags, strict=True):
            if token:
                if flag == "1":
                    marked.append(len(spans))
                spans.append((at, at + len(token)))
            at += len(token) + 1
        mention, mine = pieces(spans, marked), label(aspect, y == "1")
        evidence = {mine: (mention,) if mention else ()}
        notes.append(Note(f"{aspect.lower()}_annotated_{i:03d}", text, frozenset({mine}), evidence))
    return tuple(notes)


@cache
def labelled(aspect: str, root: Path | None = None) -> tuple[Note, ...]:
    """The labelled reviews of an aspect, in the file's order, less those whose text is an annotated review's (of any
    aspect) and less the repeats of a text, compared normalized. None has evidence."""
    seen = {normalized(n.text) for a in ASPECTS for n in annotated(a, root)}
    notes = []
    for i, (_, y, text) in enumerate(rows(_base(root) / "oracle" / f"hotel_{aspect}.train")):
        key = normalized(text)
        if key not in seen:
            seen.add(key)
            mine = label(aspect, y == "1")
            notes.append(Note(f"{aspect.lower()}_{i:06d}", text, frozenset({mine}), {mine: ()}))
    return tuple(notes)


@cache
def load(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The reviews of a split, aspect by aspect, each in its file's order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    notes: list[Note] = []
    for aspect in ASPECTS:
        if split == "train":
            pool = labelled(aspect, root)
            chosen = random.Random(f"{NAME}/train/{aspect}").sample(range(len(pool)), min(TRAIN, len(pool)))
            notes += [pool[i] for i in sorted(chosen)]
        else:
            pool = annotated(aspect, root)
            dev = set(random.Random(f"{NAME}/dev/{aspect}").sample(range(len(pool)), min(DEV, len(pool))))
            notes += [n for i, n in enumerate(pool) if (i in dev) == (split == "dev")]
    return tuple(notes)


class ByAspect:
    """PLANT's statistic for each aspect apart, over its labelled reviews (labelled): a label's gain compares the
    reviews of its aspect that have it with those that have the other label."""

    def __init__(self, permute: int | None = None, root: Path | None = None, kind: str = "gain"):
        self.gains = {a.lower(): STATISTICS[kind](labelled(a, root), permute) for a in ASPECTS}

    def weights(self, note: Note, label: str, leave_out: bool = False) -> dict[str, float] | None:
        return self.gains[label.split(":")[0]].weights(note, label, leave_out)


def statistic(permute: int | None = None, kind: str = "gain") -> ByAspect:
    return ByAspect(permute, kind=kind)


def shown(label: str) -> str:
    """The label and what it means: location: positive (the reviewer likes the hotel's location)."""
    return f"{label} ({MEANING[label]})"


def described(label: str) -> tuple[str]:
    return (shown(label),)


def proposed(note: Note, seed: int) -> Iterator[tuple[str, bool]]:
    """The review's label, then the other label of its aspect. Nothing is drawn, so the seed changes nothing."""
    for mine in sorted(note.labels):
        yield mine, True
        yield OTHER[mine], False
