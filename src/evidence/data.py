"""CodiEsp: Spanish clinical case notes coded with ICD-10, with the text that supports each code.

The corpus (Zenodo 3837305, version 1.4) and its list of valid codes with their Spanish and English text (Zenodo
3632523) are CC BY 4.0. They are downloaded once into a cache folder and checked by MD5.

Only the diagnosis codes (CodiEsp-D) are used. A code is written in upper case with its dot, as in the code list: N17.9.
"""

from __future__ import annotations

import collections
import hashlib
import http.client
import os
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

# file: (url, md5)
SOURCES = {
    "codiesp.zip": (
        "https://zenodo.org/api/records/3837305/files/codiesp.zip/content",
        "0642277ab2e7234f7053316b57c5e28c",
    ),
    "codiesp_codes.zip": (
        "https://zenodo.org/api/records/3632523/files/codiesp_codes.zip/content",
        "842c9613233ebd538fa729ec4c971ad5",
    ),
}
SPLITS = ("train", "dev", "test")
ATTEMPTS = 4
Span = tuple[int, int]  # start and end character of a piece of evidence


@dataclass(frozen=True)
class Note:
    id: str
    text: str
    codes: frozenset[str]
    # code -> its mentions; a mention is one or more pieces of text (it can be discontinuous)
    evidence: dict[str, tuple[tuple[Span, ...], ...]]


def folder() -> Path:
    """Where the data is kept: EVIDENCE_DATA, or a cache folder in the home directory."""
    return Path(os.environ.get("EVIDENCE_DATA", Path.home() / ".cache/evidence-from-labels"))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # the sources publish MD5s


def fetch(root: Path | None = None) -> Path:
    """Downloads and unpacks both archives unless they are there already, and checks their MD5."""
    root = root or folder()
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in SOURCES.items():
        path = root / name
        if not path.exists() or md5(path) != want:
            download(url, want, path)
        unpacked = root / name.removesuffix(".zip")
        if not unpacked.exists():
            with zipfile.ZipFile(path) as z:
                z.extractall(unpacked.with_suffix(".part"), [m for m in z.namelist() if needed(m)])
            unpacked.with_suffix(".part").replace(unpacked)
    return root


def download(url: str, want: str, path: Path) -> None:
    """One file, checked by MD5. A failed or cut-off transfer and a wrong MD5 are tried again."""
    part, error = path.with_suffix(".part"), None
    request = urllib.request.Request(url, headers={"User-Agent": "evidence-from-labels"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as r:
                part.write_bytes(r.read())
            if md5(part) == want:
                part.replace(path)
                return
            error = "the download does not have the pinned MD5"
        except (OSError, http.client.HTTPException) as e:
            error = e
        if attempt < ATTEMPTS:
            time.sleep(10 * attempt)
    raise SystemExit(f"{url}: {error}")


def needed(member: str) -> bool:
    """The files that are read: the Spanish notes and the annotations of the three splits, and the list of diagnosis
    codes. Not the unannotated background notes, nor the machine translations into English."""
    parts = member.split("/")
    if len(parts) == 1:
        return member == "codiesp-D_codes.tsv"
    return len(parts) >= 3 and parts[1] in SPLITS and (parts[2].endswith(".tsv") or parts[2] == "text_files")


def _corpus(root: Path) -> Path:
    return root / "codiesp" / "final_dataset_v4_to_publish"


@cache
def load(split: str, root: Path | None = None) -> tuple[Note, ...]:
    """The notes of a split, in the order of their ids."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    base = _corpus(root or folder()) / split
    if not base.exists():
        raise SystemExit(f"no CodiEsp data in {base.parent}: run `python -m evidence.data` first")
    texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted((base / "text_files").glob("*.txt"))}
    mentions: dict[tuple[str, str], list[tuple[Span, ...]]] = collections.defaultdict(list)
    for line in (base / f"{split}X.tsv").read_text(encoding="utf-8").splitlines():
        note, kind, code, _, where = line.split("\t")
        if kind == "DIAGNOSTICO":
            pieces = (trim(texts[note], *map(int, p.split())) for p in where.split(";"))
            mentions[note, code.upper()].append(tuple(p for p in pieces if p[0] < p[1]))
    codes: dict[str, set[str]] = collections.defaultdict(set)
    for line in (base / f"{split}D.tsv").read_text(encoding="utf-8").splitlines():
        note, code = line.split("\t")
        codes[note].add(code.upper())
    notes = []
    for name, text in texts.items():
        found = {c: tuple(mentions[name, c]) for c in sorted(codes[name])}
        notes.append(Note(name, text, frozenset(codes[name]), found))
    return tuple(notes)


def trim(text: str, start: int, end: int) -> Span:
    """A piece of evidence without white space at its ends (a few annotations have it, and some pieces are empty)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


@cache
def descriptions(root: Path | None = None) -> dict[str, tuple[str, str]]:
    """Every valid diagnosis code: its Spanish and English text (English is empty for a few codes)."""
    path = (root or folder()) / "codiesp_codes" / "codiesp-D_codes.tsv"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        code, spanish, english = [*line.split("\t"), "", ""][:3]
        out[code.strip().upper()] = (spanish.strip(), english.strip())
    return out


if __name__ == "__main__":
    where = fetch()
    for split in SPLITS:
        notes = load(split, where)
        pairs = sum(len(n.codes) for n in notes)
        print(f"{split}: {len(notes)} notes, {pairs} (note, diagnosis code) pairs")
    print(f"{len(descriptions(where)):,} valid diagnosis codes; data in {where}")
