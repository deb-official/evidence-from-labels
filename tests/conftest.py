import json
import os
from pathlib import Path

import pytest
import torch

from evidence.lm import Policy


@pytest.fixture(scope="session")
def tokenizer_dir() -> str:
    """A folder with Qwen3-0.6B's tokenizer and config (no weights). scripts/ci/fetch_tokenizer.py makes one."""
    path = os.environ.get("EVIDENCE_TOKENIZER", str(Path.home() / ".cache/evidence-from-labels/qwen3-tokenizer"))
    if not (Path(path) / "tokenizer.json").exists():
        pytest.fail("no tokenizer: run `python scripts/ci/fetch_tokenizer.py` first")
    return path


@pytest.fixture
def cpu(monkeypatch):
    """A run that loads its own model loads it on the CPU, as CI does, even on a machine with a GPU."""
    from evidence import lm

    monkeypatch.setattr(lm, "best_device", lambda: torch.device("cpu"))


@pytest.fixture
def policy(tokenizer_dir) -> Policy:
    """A two-layer random model with Qwen3's architecture and tokenizer, float32 on the CPU, with an adapter that is
    not zero."""
    torch.manual_seed(0)
    p = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        for x in p.add_lora(seed=0):
            x.add_(0.05 * torch.randn_like(x))
    return p


NOTES = {
    "train": {
        "S1": ("Varón con fiebre y tos. Neumonía basal derecha.\n", ["J18.9", "R50.9"]),
        "S2": ("Mujer con fiebre alta. Sin tos.\n", ["R50.9"]),
        "S3": ("Niño con tos seca. Asma conocida.\n", ["J45.909"]),
        "S4": ("Paciente sin fiebre. Fractura de radio.\n", ["S52.509A"]),
    },
    "dev": {"D1": ("Fiebre de tres días y neumonía.\n", ["R50.9", "J18.9"])},
    "test": {"T1": ("Tos y fiebre; asma.\n", ["J45.909", "R50.9"])},
}
CODES = {
    "J18.9": ("Neumonía, no especificada", "Pneumonia, unspecified organism"),
    "J18.1": ("Neumonía lobar", "Lobar pneumonia, unspecified organism"),
    "J45.909": ("Asma no especificada", "Unspecified asthma, uncomplicated"),
    "J45.901": ("Asma con exacerbación aguda", "Unspecified asthma with (acute) exacerbation"),
    "R50.9": ("Fiebre, no especificada", "Fever, unspecified"),
    "R50.2": ("Fiebre inducida por fármacos", "Drug induced fever"),
    "S52.509A": ("Fractura de radio", ""),
}


def evidence_rows(note: str, text: str, codes: list[str]) -> list[str]:
    """One mention for each code: the first occurrence of a word of its Spanish description (accents and case
    ignored), as CodiEsp writes it. The asthma code gets a second, discontinuous mention when "tos" is there too."""
    rows = []
    for code in codes:
        word = {"J18.9": "neumonía", "R50.9": "fiebre", "J45.909": "asma", "S52.509A": "fractura"}[code]
        start = text.lower().find(word)
        rows.append(
            f"{note}\tDIAGNOSTICO\t{code.lower()}\t{text[start : start + len(word)]}\t{start} {start + len(word)}"
        )
        if code == "J45.909" and "tos" in text.lower():
            t = text.lower().find("tos")
            rows.append(f"{note}\tDIAGNOSTICO\t{code.lower()}\tx\t{t} {t + 3};{start} {start + len(word)}")
    rows.append(f"{note}\tPROCEDIMIENTO\tbn20\tradiografía\t0 5")
    return rows


def caches() -> list:
    """Everything that keeps what it read from the data folder."""
    from evidence import items, score
    from evidence.tasks import codiesp, hatexplain, hotel, movies, toxicspans

    return [
        codiesp.load,
        codiesp.descriptions,
        codiesp._family,
        hatexplain.load,
        movies.load,
        toxicspans.posts,
        toxicspans.known,
        toxicspans.negatives,
        toxicspans.load,
        toxicspans.corpus,
        toxicspans.unmarked,
        hotel.annotated,
        hotel.labelled,
        hotel.load,
        items.items,
        score._common,
    ]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A CodiEsp-shaped folder with a few made-up notes, as EVIDENCE_DATA."""
    base = tmp_path / "codiesp" / "final_dataset_v4_to_publish"
    for split, notes in NOTES.items():
        (base / split / "text_files").mkdir(parents=True)
        x, d = [], []
        for name, (text, codes) in notes.items():
            (base / split / "text_files" / f"{name}.txt").write_text(text, encoding="utf-8")
            x += evidence_rows(name, text, codes)
            d += [f"{name}\t{c.lower()}" for c in codes]
        (base / split / f"{split}X.tsv").write_text("\n".join(x) + "\n", encoding="utf-8")
        (base / split / f"{split}D.tsv").write_text("\n".join(d) + "\n", encoding="utf-8")
    (tmp_path / "codiesp_codes").mkdir()
    lines = [f"{c.lower()}\t{es}\t{en}" for c, (es, en) in CODES.items()]
    (tmp_path / "codiesp_codes" / "codiesp-D_codes.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


# HateXplain's form: post id -> (split, tokens, the annotators' labels, the rationales). Made up.
POSTS = {
    "10_twitter": (
        "train",
        ["you", "are", "all", "rats", "and", "liars"],
        "o o n",
        [[0, 0, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0]],
    ),
    "11_twitter": ("train", ["what", "a", "lovely", "day"], "n n n", []),
    "12_gab": (
        "train",
        ["they", "are", "vermin", "go", "home"],
        "h h h",
        [[0, 0, 1, 1, 1], [0, 0, 1, 0, 0], [1, 0, 1, 1, 1]],
    ),
    "13_gab": ("train", ["mixed", "feelings"], "h o n", [[1, 0], [0, 1]]),  # no majority
    "14_twitter": ("train", ["you", "lot", "again"], "o h o", [[1, 0, 0], [0, 0, 1]]),  # two, on other tokens
    "15_gab": ("train", ["stupid", "idiots", "here"], "o o n", [[1, 1, 0], [0, 1, 0, 1]]),  # an entry too many
    "16_twitter": ("train", ["see", "you", "march 4", "losers"], "o o o", [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]),
    "17_gab": ("train", ["so", "many", "of", "them"], "h o h", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),  # no half
    "20_gab": ("val", ["get", "out", "of", "here", "scum"], "h h o", [[0, 0, 0, 0, 1], [1, 1, 0, 0, 1]]),
    "21_twitter": ("val", ["nice", "work"], "n n o", []),
    "30_gab": ("test", ["shut", "up", "fool"], "o o o", [[1, 1, 1], [0, 0, 1], [0, 0, 1]]),
    "31_twitter": ("test", ["thank", "you", "all"], "n n n", []),
    "99_gab": (None, ["not", "in", "a", "split"], "n n n", []),
}
LABELS = {"h": "hatespeech", "o": "offensive", "n": "normal"}


@pytest.fixture
def hatexplain_data(tmp_path, monkeypatch):
    """HateXplain's two files with a few made-up posts, in EVIDENCE_DATA."""
    base = tmp_path / "hatexplain"
    base.mkdir()
    dataset = {
        post: {
            "post_id": post,
            "annotators": [
                {"label": LABELS[x], "annotator_id": i, "target": ["None"]} for i, x in enumerate(a.split())
            ],
            "rationales": rationales,
            "post_tokens": tokens,
        }
        for post, (_, tokens, a, rationales) in POSTS.items()
    }
    division = {s: [p for p, (split, *_) in POSTS.items() if split == s] for s in ("test", "train", "val")}
    (base / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    (base / "post_id_divisions.json").write_text(json.dumps(division), encoding="utf-8")
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


# ERASER's form: review -> (split, label, the file's text, the evidence groups as token spans). Made up.
REVIEWS = {
    "negR_000.txt": (
        "train",
        "NEG",
        "this film is a mess .\n\nthe plot  makes no sense , and the acting is wooden .\n",
        [[(3, 5)], [(4, 8)], [(15, 17)]],  # the second crosses a line and overlaps the first
    ),
    "posR_000.txt": (
        "train",
        "POS",
        "a joy from start to finish .\ni loved every minute of it .\n",
        [[(0, 2), (8, 9)]],
    ),
    "negR_001.txt": ("val", "NEG", "boring and slow .\n", [[(0, 1)], [(2, 3)]]),
    "posR_001.txt": ("test", "POS", "a delight .\n", []),  # no evidence
    "negR_999.txt": (None, "NEG", "not in a split .\n", []),
}


@pytest.fixture
def movies_data(tmp_path, monkeypatch):
    """ERASER's movie reviews, unpacked, with a few made-up reviews, in EVIDENCE_DATA."""
    base = tmp_path / "movies" / "extracted" / "movies"
    (base / "docs").mkdir(parents=True)
    rows: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for review, (split, label, text, groups) in REVIEWS.items():
        (base / "docs" / review).write_text(text, encoding="utf-8")
        if split is None:
            continue
        tokens = text.split()
        evidences = [
            [{"docid": review, "start_token": a, "end_token": b, "text": " ".join(tokens[a:b])} for a, b in group]
            for group in groups
        ]
        row = {"annotation_id": review, "classification": label, "evidences": evidences, "query_type": None}
        rows[split].append(json.dumps(row | {"query": "What is the sentiment of this review?"}))
    for split, lines in rows.items():
        (base / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()
