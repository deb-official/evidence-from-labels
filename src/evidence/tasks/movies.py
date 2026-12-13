"""Movie reviews: film reviews labelled positive or negative, with the passages that annotators marked as the reason for
the label (Zaidan et al., 2007), as the ERASER benchmark gives them (DeYoung et al., 2020).

ERASER's archive is downloaded into the data folder's movies/ and checked by SHA-256. Only the files that are read are
unpacked, into movies/extracted: the reviews (docs/) and the three splits. val is the dev split here.

A review's text is its lines, each line's tokens joined by single spaces, and the lines joined by newlines. The tokens
are ERASER's (each line's words split at spaces, empty lines dropped), so that its token offsets hold. The evidence for
a review's label is one mention: the union of all its evidence spans, each run of consecutive tokens one piece. One
training review has no evidence span.

Items: every review gives an item whose answer is yes for its label, and one whose answer is no for the other label.
"""

from __future__ import annotations

import json
import re
import tarfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from evidence.data import Note, fetched, folder, joined, pieces, sha256
from evidence.plant import STATISTICS, Gain

NAME = "movies"
SYSTEM = (
    "You check sentiment labels against film reviews. Read the review and the proposed label. Say whether the review "
    "supports the label. If it does, quote the words of the review that show it, exactly as they are written."
)
DOCUMENT = "Review"
NOUN = "label"
TEXTS = {"POS": "positive: the reviewer likes the film", "NEG": "negative: the reviewer dislikes the film"}
OTHER = {"POS": "NEG", "NEG": "POS"}
SOURCE = (  # url, sha256
    "https://www.eraserbenchmark.com/zipped/movies.tar.gz",
    "66e18d4e6c9df9e9f5544572b0bfe92a39673f74ecbfc3859b46cedb2f5b2dee",
)
DIVISIONS = {"train": "train", "dev": "val", "test": "test"}  # our split: ERASER's
NEEDED = re.compile(r"movies/(docs/\w+\.txt|(train|val|test)\.jsonl)")


def needed(member: str) -> bool:
    """The files that are read: the reviews and the three splits. Not the files of human performance, nor a backup."""
    return NEEDED.fullmatch(member) is not None


def fetch(root: Path | None = None) -> Path:
    """Downloads the archive unless it is there already, checks its SHA-256, and unpacks the files that are read."""
    root = root or folder()
    (root / NAME).mkdir(parents=True, exist_ok=True)
    archive = fetched(root / NAME / "movies.tar.gz", *SOURCE, sha256)
    unpacked = root / NAME / "extracted"
    if not unpacked.exists():
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and needed(m.name)]
            tar.extractall(unpacked.with_suffix(".part"), members, filter="data")  # refuses paths outside the folder
        unpacked.with_suffix(".part").replace(unpacked)
    return root


@cache
def load(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The reviews of a split, in the order of their ids."""
    if split not in DIVISIONS:
        raise ValueError(f"unknown split {split!r}")
    base = (root or folder()) / NAME / "extracted" / "movies"
    if not base.exists():
        raise SystemExit(f"no movie reviews in {base}: run `python -m evidence.data --task movies` first")
    found = (base / f"{DIVISIONS[split]}.jsonl").read_text(encoding="utf-8").splitlines()
    notes = []
    for row in sorted((json.loads(x) for x in found if x), key=lambda r: r["annotation_id"]):
        review, label = row["annotation_id"], row["classification"]
        lines = [x.strip() for x in (base / "docs" / review).read_text(encoding="utf-8").split("\n")]
        text, spans = joined([[t for t in x.split(" ") if t] for x in lines if x])
        tokens = {i for group in row["evidences"] for e in group for i in range(e["start_token"], e["end_token"])}
        mention = pieces(spans, tokens)
        notes.append(Note(review, text, frozenset({label}), {label: (mention,) if mention else ()}))
    return tuple(notes)


def shown(label: str) -> str:
    return TEXTS[label]


def described(label: str) -> tuple[str]:
    return (TEXTS[label],)


def proposed(note: Note, seed: int) -> Iterator[tuple[str, bool]]:
    """The review's label, then the other one. Nothing is drawn, so the seed changes nothing."""
    for label in sorted(note.labels):
        yield label, True
        yield OTHER[label], False


def statistic(permute: int | None = None, kind: str = "gain") -> Gain:
    """PLANT's statistic over the training notes (kind: plant.STATISTICS)."""
    return STATISTICS[kind](load("train"), permute)
