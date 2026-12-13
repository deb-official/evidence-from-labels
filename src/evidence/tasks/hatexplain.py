"""HateXplain: English posts from Twitter and Gab, each labelled hate speech, offensive or normal by three annotators,
who also marked the words of the post that made them choose the label (Mathew et al., 2021; CC BY 4.0).

The posts (dataset.json) and the authors' division of them into train, val and test (post_id_divisions.json) are
downloaded from the authors' repository at a fixed commit into the data folder's hatexplain/, and checked by SHA-256.
val is the dev split here.

A post's label is the one that a majority of its annotators gave, and a post without a majority is left out (the
division leaves those out already). Hate speech and offensive both make the post toxic; normal does not. The post's
text is its tokens joined by single spaces. Its evidence for the label toxic is one mention: the tokens that at least
half of the annotators who marked tokens marked (either, when two did), each run of consecutive tokens one piece. When
no token is marked by at least half of them, or no annotator marked any, the post has no evidence. One post has a
rationale with one entry more than it has tokens; the entries past its last token are not read.

Items: every post is proposed the label toxic, so a toxic post gives an item whose answer is yes, and a normal post one
whose answer is no.
"""

from __future__ import annotations

import collections
import json
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path

from evidence.data import Note, fetched, folder, joined, pieces, sha256
from evidence.plant import STATISTICS, Gain

NAME = "hatexplain"
SYSTEM = (
    "You check labels against social media posts. Read the post and the proposed label. Say whether the post "
    "supports the label. If it does, quote the words of the post that show it, exactly as they are written."
)
DOCUMENT = "Post"
NOUN = "label"
TOXIC = "toxic"
TEXTS = {TOXIC: "hateful or offensive"}
IS_TOXIC = {"hatespeech": True, "offensive": True, "normal": False}  # the annotators' labels
COMMIT = "01d742279dac941981f53806154481c0e15ee686"  # the repository's latest commit, of 2022-08-07
# file: (url, sha256)
SOURCES = {
    "dataset.json": (
        f"https://raw.githubusercontent.com/punyajoy/HateXplain/{COMMIT}/Data/dataset.json",
        "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
    ),
    "post_id_divisions.json": (
        f"https://raw.githubusercontent.com/punyajoy/HateXplain/{COMMIT}/Data/post_id_divisions.json",
        "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
    ),
}
DIVISIONS = {"train": "train", "dev": "val", "test": "test"}  # our split: the division's


def fetch(root: Path | None = None) -> Path:
    """Downloads both files unless they are there already, and checks their SHA-256."""
    root = root or folder()
    (root / NAME).mkdir(parents=True, exist_ok=True)
    for name, (url, want) in SOURCES.items():
        fetched(root / NAME / name, url, want, sha256)
    return root


def majority(labels: Sequence[str]) -> str | None:
    """The label that more than half of them are; None if there is none."""
    label, n = collections.Counter(labels).most_common(1)[0]
    return label if 2 * n > len(labels) else None


def marked(rationales: Sequence[Sequence[int]], tokens: int) -> list[int]:
    """The tokens that at least half of the rationales mark; none if there is no rationale."""
    if not rationales:
        return []
    return [i for i in range(tokens) if 2 * sum(r[i] for r in rationales if i < len(r)) >= len(rationales)]


@cache
def load(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The posts of a split that have a majority label, in the order of their ids."""
    if split not in DIVISIONS:
        raise ValueError(f"unknown split {split!r}")
    base = (root or folder()) / NAME
    if not (base / "post_id_divisions.json").exists():
        raise SystemExit(f"no HateXplain data in {base}: run `python -m evidence.data --task hatexplain` first")
    posts = json.loads((base / "dataset.json").read_text(encoding="utf-8"))
    ids = json.loads((base / "post_id_divisions.json").read_text(encoding="utf-8"))[DIVISIONS[split]]
    notes = []
    for post_id in sorted(ids):
        post = posts[post_id]
        label = majority([a["label"] for a in post["annotators"]])
        if label is None:
            continue
        text, spans = joined([post["post_tokens"]])
        if not IS_TOXIC[label]:
            notes.append(Note(post_id, text, frozenset(), {}))
            continue
        mention = pieces(spans, marked(post["rationales"], len(spans)))
        notes.append(Note(post_id, text, frozenset({TOXIC}), {TOXIC: (mention,) if mention else ()}))
    return tuple(notes)


def shown(label: str) -> str:
    return TEXTS[label]


def described(label: str) -> tuple[str]:
    return (TEXTS[label],)


def proposed(note: Note, seed: int) -> Iterator[tuple[str, bool]]:
    """The label toxic, right if the post is toxic. Nothing is drawn, so the seed changes nothing."""
    yield TOXIC, TOXIC in note.labels


def statistic(permute: int | None = None, kind: str = "gain") -> Gain:
    """PLANT's statistic over the training notes (kind: plant.STATISTICS)."""
    return STATISTICS[kind](load("train"), permute)
