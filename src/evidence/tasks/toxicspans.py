"""ToxicSpans: English comments from Civil Comments in which crowd workers marked the characters that make the comment
toxic (SemEval-2021 Task 5; Pavlopoulos et al., 2021; CC0), with Civil Comments itself (Borkan et al., 2019; CC0) for
comments that are not toxic and for the labels that the information gain is computed from.

ToxicSpans' three files are downloaded from the task's repository at a fixed commit, and Civil Comments' four parquet
files from Hugging Face's conversion of google/civil_comments at a fixed commit, into the data folder's toxicspans/, all
checked by SHA-256. Reading parquet needs pyarrow, which the locked environment lacks, so each split of Civil Comments
is converted once, when it is fetched, into gzipped JSON lines ([toxicity, text] per comment, in the files' order),
checked by the SHA-256 of their content. Loading reads them with the standard library. pyarrow is needed for that
conversion alone: the converted files can be copied to a machine that lacks it.

Splits: ToxicSpans' train, trial and test files are train, dev and test. A post with at least one marked character is
toxic, and its evidence is one mention: the marked characters, each run of consecutive ones a piece, without the white
space at its ends. A post with no marked character is left out of the items (unmarked lists them). The task's official
measure (f1) reads the marked characters as they are, and counts every post (posts): official gives it from a model's
replies, the characters of a reply that says yes being those of its quotes (predicted).

Each toxic post is followed by a comment that is not toxic, drawn for it from Civil Comments' split of the same role
(train, validation, test): a comment that no rater found toxic (toxicity 0), of the post's length in characters, or of
the nearest length left. They are drawn without replacement, with a fixed seed. A comment whose text equals a ToxicSpans
post's in any split is not drawn, nor a second comment with the same text (case and white space normalized).

The information gain is computed over Civil Comments' training split, where a comment is toxic when its toxicity is at
least 0.5, less every comment whose text equals a ToxicSpans post's in any split (normalized): a fixed random 300,000 of
its 1.8 million comments (7% toxic, in the sample as in the whole). All of them would take about 2 minutes and 13 GB of
memory to count, and the permuted control counts them again; 300,000 take about 20 seconds and 2 GB.

Items: every note is proposed the label toxic, so a post gives an item whose answer is yes, and a comment one whose
answer is no.
"""

from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import math
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from evidence.data import SPLITS, Note, Span, fetched, folder, sha256
from evidence.plant import STATISTICS, Gain

NAME = "toxicspans"
SYSTEM = (
    "You check online comments for toxic language: insults, threats, obscenity and attacks on people for who they are. "
    "Read the comment and the proposed label. Say whether the comment supports the label, that is, whether it contains "
    "toxic language. If it does, quote the toxic words of the comment, exactly as they are written."
)
DOCUMENT = "Comment"
NOUN = "label"
TOXIC = "toxic"
TEXTS = {TOXIC: "toxic: insults, threats, obscenity or attacks on people for who they are"}
COMMIT = "beaf170538df8275c3447b2e26070f2f82e55272"  # the repository's latest commit, of 2023-03-29
CONVERSION = "29b3493cb776f0582ff4d6b37e40ef20ef0ce96d"  # Hugging Face's parquet conversion (refs/convert/parquet)
POSTS = f"https://raw.githubusercontent.com/ipavlopoulos/toxic_spans/{COMMIT}/SemEval2021/data"
COMMENTS = f"https://huggingface.co/datasets/google/civil_comments/resolve/{CONVERSION}/default"
# file in toxicspans/: (url, sha256)
SOURCES = {
    "tsd_train.csv": (f"{POSTS}/tsd_train.csv", "b538ea2d64ed7c306ff8f010a25a5286bef6ce61d469042482ba64efc1ddd6cd"),
    "tsd_trial.csv": (f"{POSTS}/tsd_trial.csv", "6bb8e9a16470c0269ac8727fd8bb77df68d8fb27955d9f5ff29ad724505622e8"),
    "tsd_test.csv": (f"{POSTS}/tsd_test.csv", "74f4dd086667fdad6198539ff9201d1f25f3a94c5169da1e7643a949974bf6b8"),
    "civil_comments/train/0000.parquet": (
        f"{COMMENTS}/train/0000.parquet",
        "c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe",
    ),
    "civil_comments/train/0001.parquet": (
        f"{COMMENTS}/train/0001.parquet",
        "a76af69d7b24758bc38b196bc422d4767935c1dd7d3c1465554649c546d99ccb",
    ),
    "civil_comments/validation/0000.parquet": (
        f"{COMMENTS}/validation/0000.parquet",
        "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03",
    ),
    "civil_comments/test/0000.parquet": (
        f"{COMMENTS}/test/0000.parquet",
        "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
    ),
}
# Civil Comments' split: the SHA-256 of its JSON lines, unzipped
CONVERTED = {
    "train": "90399fe2282d04d8bf75347633ac4570d33ef38da1de37cb19a72e0e0db3c00b",
    "validation": "a4d118b942b3b01456bdc29184a416ab453a2d45e5dbf2450bf9ffdf0f80e1b1",
    "test": "c24016362b519a36d986333f59ac1e7548a7d198fa919cb752930e94cd8a6714",
}
FILES = {"train": "tsd_train.csv", "dev": "tsd_trial.csv", "test": "tsd_test.csv"}  # our split: ToxicSpans' file
CIVIL = {"train": "train", "dev": "validation", "test": "test"}  # our split: Civil Comments'
THRESHOLD = 0.5  # a comment of the label corpus is toxic when its toxicity is at least this
SAMPLE = 300_000  # comments of the label corpus


def fetch(root: Path | None = None) -> Path:
    """Downloads ToxicSpans' files unless they are there already, and Civil Comments' parquet files unless their
    conversion is there already; checks their SHA-256, and converts the parquet files."""
    root = root or folder()
    base = root / NAME
    base.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        fetched(base / name, *SOURCES[name], sha256)
    for split in CONVERTED:
        path = converted(root, split)
        if path.exists() and content(path) == CONVERTED[split]:
            continue
        parts = sorted(name for name in SOURCES if name.startswith(f"civil_comments/{split}/"))
        for name in parts:
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            fetched(base / name, *SOURCES[name], sha256)
        convert([base / name for name in parts], path)
        if content(path) != CONVERTED[split]:
            raise SystemExit(f"{path}: the conversion does not have the pinned SHA256 of its content")
    return root


def converted(root: Path, split: str) -> Path:
    """Where a split of Civil Comments is kept, converted: gzipped JSON lines."""
    return root / NAME / "civil_comments" / f"{split}.jsonl.gz"


def convert(parts: Sequence[Path], path: Path) -> None:
    """Parquet files of Civil Comments as one file of gzipped JSON lines: [toxicity, text] for each comment, in order.
    Gzipped without a time stamp, so that a rerun gives the same bytes."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit(
            f"converting {parts[0].parent} needs pyarrow, once: `pip install pyarrow`, or copy {path.name} from a "
            "machine that has converted it"
        ) from None
    part = path.with_name(path.name + ".part")
    with gzip.GzipFile(part, "wb", mtime=0) as f:
        for p in parts:
            table = pq.read_table(p, columns=["toxicity", "text"])
            rows = zip(table.column("toxicity").to_pylist(), table.column("text").to_pylist(), strict=True)
            f.write("".join(json.dumps([x, text], ensure_ascii=False) + "\n" for x, text in rows).encode())
    part.replace(path)


def content(path: Path) -> str:
    """The SHA-256 of what a gzipped file holds."""
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def comments(split: str, root: Path | None = None) -> Iterator[tuple[float, str]]:
    """The toxicity and the text of each comment of a split of Civil Comments (train, validation or test), in order."""
    path = converted(root or folder(), split)
    if not path.exists():
        raise SystemExit(f"no Civil Comments in {path.parent}: run `python -m evidence.data --task toxicspans` first")
    with gzip.open(path, "rb") as f:
        for line in f:  # split at newlines alone: JSON writes the newlines of a text as \n
            toxicity, text = json.loads(line)
            yield toxicity, text


def normalized(text: str) -> str:
    """Lower case, and every run of white space one space: how texts are compared."""
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Post:
    id: str
    text: str
    offsets: tuple[int, ...]  # the characters that the annotators marked as toxic


@cache
def posts(split: str, root: Path | None = None) -> tuple[Post, ...]:
    """Every post of a split, those with no marked character too, in the file's order."""
    if split not in FILES:
        raise ValueError(f"unknown split {split!r}")
    path = (root or folder()) / NAME / FILES[split]
    if not path.exists():
        raise SystemExit(f"no ToxicSpans data in {path.parent}: run `python -m evidence.data --task toxicspans` first")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    stem = FILES[split].removesuffix(".csv")
    return tuple(Post(f"{stem}_{i:04d}", r["text"], tuple(json.loads(r["spans"]))) for i, r in enumerate(rows))


@cache
def known(root: Path | None = None) -> frozenset[str]:
    """The normalized texts of the posts of every split."""
    return frozenset(normalized(p.text) for split in FILES for p in posts(split, root))


def mention(text: str, offsets: Iterable[int]) -> tuple[Span, ...]:
    """Marked characters as the pieces of one mention: each run of consecutive characters is a piece, without the white
    space at its ends (a few runs have some). A piece of white space alone is dropped."""
    runs: list[list[int]] = []
    for i in sorted(set(offsets)):
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    out = []
    for start, end in runs:
        piece = text[start:end]
        start, end = start + len(piece) - len(piece.lstrip()), end - (len(piece) - len(piece.rstrip()))
        if start < end:
            out.append((start, end))
    return tuple(out)


def nearest(pool: dict[int, list[tuple[int, str]]], length: int) -> list[tuple[int, str]]:
    """The comments left of the given length, or of the nearest length that has some (the shorter, on a tie)."""
    longest = max(pool, default=-1)
    for d in range(max(length, longest - length) + 1):
        for k in (length - d, length + d):
            if pool.get(k):
                return pool[k]
    raise SystemExit("no comment that is not toxic is left to draw")


@cache
def negatives(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """For each toxic post of the split, in order, a comment that is not toxic, drawn for it (see above)."""
    seen = set(known(root))
    pool: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)  # length: (row, text), in order
    for row, (toxicity, text) in enumerate(comments(CIVIL[split], root)):
        key = normalized(text) if toxicity == 0 else None
        if key is not None and key not in seen:
            seen.add(key)
            pool[len(text)].append((row, text))
    rng = random.Random(f"{NAME}/{split}")
    out = []
    for post in posts(split, root):
        if post.offsets:
            left = nearest(pool, len(post.text))
            i = rng.randrange(len(left))
            left[i], left[-1] = left[-1], left[i]
            row, text = left.pop()
            out.append(Note(f"civil_{CIVIL[split]}_{row:07d}", text, frozenset(), {}))
    return tuple(out)


@cache
def load(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The toxic posts of a split in the file's order, each followed by the comment drawn for it."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    toxic = [p for p in posts(split, root) if p.offsets]
    notes = []
    for post, comment in zip(toxic, negatives(split, root), strict=True):
        found = mention(post.text, post.offsets)
        notes += [Note(post.id, post.text, frozenset({TOXIC}), {TOXIC: (found,) if found else ()}), comment]
    return tuple(notes)


@cache
def corpus(root: Path | None = None) -> tuple[Note, ...]:
    """The comments that the information gain is computed over, in order: a fixed random SAMPLE of Civil Comments'
    training split, less the comments whose text is a ToxicSpans post's; toxic when their toxicity is at least
    THRESHOLD."""
    seen = known(root)
    rows = [(row, x, text) for row, (x, text) in enumerate(comments("train", root)) if normalized(text) not in seen]
    chosen = sorted(random.Random(f"{NAME}/corpus").sample(range(len(rows)), min(SAMPLE, len(rows))))
    return tuple(
        Note(f"civil_train_{row:07d}", text, frozenset({TOXIC}) if x >= THRESHOLD else frozenset(), {})
        for row, x, text in (rows[i] for i in chosen)
    )


def statistic(permute: int | None = None, kind: str = "gain") -> Gain:
    """PLANT's statistic over the label corpus (corpus), not over the training notes (kind: plant.STATISTICS)."""
    return STATISTICS[kind](corpus(), permute)


def shown(label: str) -> str:
    return TEXTS[label]


def described(label: str) -> tuple[str]:
    return (TEXTS[label],)


def proposed(note: Note, seed: int) -> Iterator[tuple[str, bool]]:
    """The label toxic, right if the note is a toxic post. Nothing is drawn, so the seed changes nothing."""
    yield TOXIC, TOXIC in note.labels


@cache
def unmarked(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The toxic posts of a split with no marked character, in the file's order, each labelled toxic without evidence:
    not items (load leaves them out), but the official measure counts them."""
    return tuple(Note(p.id, p.text, frozenset({TOXIC}), {TOXIC: ()}) for p in posts(split, root) if not p.offsets)


def predicted(text: str, reply: str) -> set[int]:
    """The characters of the post that a reply marks as toxic: none unless it says yes; else the characters of each of
    its quotes where the quote first occurs, as a run of whole words if it occurs as one (score.first_place)."""
    from evidence.items import occurrences
    from evidence.prompt import parse
    from evidence.score import first_place

    r = parse(reply)
    out: set[int] = set()
    if r.verdict is not True:
        return out
    for q in r.quotes:
        start = first_place(text, q)
        for a, b in occurrences(text, q):
            if a == start:
                out.update(range(a, b))
                break
    return out


def official(split: str, replies: dict[str, str], root: Path | None = None) -> dict[str, float | int]:
    """The official measure over every post of the split (f1, mean over posts), from a reply to each post by its id; and
    the same over the posts with marks and over those without, with the share of the latter whose reply says yes."""
    from evidence.prompt import parse

    every = posts(split, root)
    if missing := [p.id for p in every if p.id not in replies]:
        raise ValueError(f"no reply to {len(missing)} posts, such as {missing[0]}")
    scores = {p.id: f1(predicted(p.text, replies[p.id]), p.offsets) for p in every}
    bare = [p for p in every if not p.offsets]
    marked = [p for p in every if p.offsets]
    return {
        "posts": len(every),
        "f1": sum(scores.values()) / len(every),
        "f1_marked": sum(scores[p.id] for p in marked) / len(marked) if marked else math.nan,
        "f1_unmarked": sum(scores[p.id] for p in bare) / len(bare) if bare else math.nan,
        "unmarked": len(bare),
        "unmarked_yes": sum(parse(replies[p.id]).verdict is True for p in bare) / len(bare) if bare else math.nan,
    }


def f1(predicted: Iterable[int], gold: Iterable[int]) -> float:
    """SemEval-2021 Task 5's measure for one post, on character offsets: 2|P ∩ G| / (|P| + |G|) for the predicted
    offsets P and the marked ones G. If G is empty, 1 when P is empty too and 0 when it is not; if only P is empty, 0.
    The task's score is its mean over every post of the test file, those with no marked character too (posts)."""
    p, g = set(predicted), set(gold)
    if not g:
        return 1.0 if not p else 0.0
    if not p:
        return 0.0
    return 2 * len(p & g) / (len(p) + len(g))
