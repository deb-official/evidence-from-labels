"""CodiEsp: Spanish clinical case notes coded with ICD-10, with the text that supports each code.

The corpus (Zenodo 3837305, version 1.4) and its list of valid codes with their Spanish and English text (Zenodo
3632523) are CC BY 4.0. They are downloaded once into the data folder itself and checked by MD5.

Only the diagnosis codes (CodiEsp-D) are used. A code is written in upper case with its dot, as in the code list: N17.9.

Items: each code of a note is proposed, and after it a wrong code drawn for it. A wrong code is a sibling of a right
one: another code of the same 3-character category (A23.0 for A23.9) when the list of valid codes has one that the note
lacks, else a code of the same block (A2x). The model has to read the note to tell them apart, and can't answer from
the code alone.

A gold code that the list of valid codes lacks has no text to show the model. These are categories above the codes in
the list, about 4% of the pairs. They are left out, as positives and as negatives, but they still count as labels when
the information gain is computed.
"""

from __future__ import annotations

import collections
import random
import zipfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from evidence.data import SPLITS, Note, Span, fetched, folder, md5
from evidence.plant import STATISTICS, Gain

NAME = "codiesp"
SYSTEM = (
    "You check diagnosis codes against clinical notes. Read the case, written in Spanish, and the proposed ICD-10 "
    "code. Say whether the case supports the code. If it does, quote the words of the case that show it, exactly as "
    "they are written."
)
DOCUMENT = "Case"
NOUN = "code"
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


def fetch(root: Path | None = None) -> Path:
    """Downloads and unpacks both archives unless they are there already, and checks their MD5."""
    root = root or folder()
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in SOURCES.items():
        path = fetched(root / name, url, want, md5)
        unpacked = root / name.removesuffix(".zip")
        if not unpacked.exists():
            with zipfile.ZipFile(path) as z:
                z.extractall(unpacked.with_suffix(".part"), [m for m in z.namelist() if needed(m)])
            unpacked.with_suffix(".part").replace(unpacked)
    return root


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


def shown(code: str) -> str:
    """The code with its Spanish text, and its English text in brackets: N17.9: ... (...)."""
    spanish, english = descriptions()[code]
    return f"{code}: {spanish}" + (f" ({english})" if english else "")


def described(code: str) -> tuple[str, str]:
    """The code's Spanish and English text (English is empty for a few codes)."""
    return descriptions()[code]


def usable(code: str) -> bool:
    """The code has a text to show: it is in the list of valid codes."""
    return code in descriptions()


@cache
def _family() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Valid codes by 3-character category and by block (letter and first digit)."""
    category, block = collections.defaultdict(list), collections.defaultdict(list)
    for code in sorted(descriptions()):
        category[code[:3]].append(code)
        block[code[:2]].append(code)
    return category, block


def wrong_code(note: Note, code: str, rng: random.Random) -> str | None:
    category, block = _family()
    for pool in (category[code[:3]], block[code[:2]]):
        free = [c for c in pool if c not in note.labels]
        if free:
            return rng.choice(free)
    return None


def proposed(note: Note, seed: int) -> Iterator[tuple[str, bool]]:
    """Each usable code of the note, and after it a wrong sibling drawn for it (when there is one)."""
    for code in sorted(note.labels):
        if usable(code):
            yield code, True
            wrong = wrong_code(note, code, random.Random(f"{seed}/{note.id}/{code}"))
            if wrong is not None:
                yield wrong, False


def statistic(permute: int | None = None, kind: str = "gain") -> Gain:
    """PLANT's statistic over the training notes (kind: plant.STATISTICS)."""
    return STATISTICS[kind](load("train"), permute)
