"""The notes that items are made from, and how a task's data is fetched.

A task (tasks/) reads its dataset into notes: a text, the labels that it has, and for each label the text that supports
it. Each data file is downloaded once into the data folder from a fixed address, and checked against a pinned digest.

    python -m evidence.data                  fetch CodiEsp, check it, and count its notes
    python -m evidence.data --task movies    the same for another task
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import time
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "dev", "test")
ATTEMPTS = 4
Span = tuple[int, int]  # start and end character of a piece of evidence


@dataclass(frozen=True)
class Note:
    id: str
    text: str
    labels: frozenset[str]
    # label -> its mentions; a mention is one or more pieces of text (it can be discontinuous)
    evidence: dict[str, tuple[tuple[Span, ...], ...]]


def folder() -> Path:
    """Where the data is kept: EVIDENCE_DATA, or a cache folder in the home directory."""
    return Path(os.environ.get("EVIDENCE_DATA", Path.home() / ".cache/evidence-from-labels"))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # CodiEsp's sources publish MD5s


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, want: str, path: Path, digest: Callable[[Path], str] = md5) -> None:
    """One file, checked by its digest. A failed or cut-off transfer and a wrong digest are tried again."""
    part, error = path.with_suffix(".part"), None
    request = urllib.request.Request(url, headers={"User-Agent": "evidence-from-labels"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as r:
                part.write_bytes(r.read())
            if digest(part) == want:
                part.replace(path)
                return
            error = f"the download does not have the pinned {digest.__name__.upper()}"
        except (OSError, http.client.HTTPException) as e:
            error = e
        if attempt < ATTEMPTS:
            time.sleep(10 * attempt)
    raise SystemExit(f"{url}: {error}")


def fetched(path: Path, url: str, want: str, digest: Callable[[Path], str] = md5) -> Path:
    """The file at path, downloaded first unless it is there with the pinned digest."""
    if not path.exists() or digest(path) != want:
        download(url, want, path, digest)
    return path


def joined(lines: Sequence[Sequence[str]]) -> tuple[str, list[Span]]:
    """Tokens joined by single spaces and lines by newlines: the text, and where each token is in it."""
    spans, at = [], 0
    for line in lines:
        for token in line:
            spans.append((at, at + len(token)))
            at += len(token) + 1  # the token, and the space or newline after it
        if not line:
            at += 1  # a line without tokens is a newline alone
    return "\n".join(" ".join(line) for line in lines), spans


def pieces(spans: Sequence[Span], marked: Iterable[int]) -> tuple[Span, ...]:
    """Marked tokens as the pieces of one mention: each run of consecutive tokens is one piece, from the start of its
    first token to the end of its last, with the white space between them. spans: where each token is."""
    runs: list[list[int]] = []
    for i in sorted(set(marked)):
        if runs and runs[-1][-1] == i - 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return tuple((spans[run[0]][0], spans[run[-1]][1]) for run in runs)


def main(argv: list[str] | None = None) -> None:
    from evidence import tasks  # the tasks import this module, so they are imported only here

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS)
    a = ap.parse_args(argv)
    task = tasks.get(a.task)
    where = task.fetch()
    for split in SPLITS:
        notes = task.load(split, where)
        print(f"{split}: {len(notes)} notes, {sum(len(n.labels) for n in notes)} (note, label) pairs")
    print(f"data in {where}")


if __name__ == "__main__":
    main()
