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


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A CodiEsp-shaped folder with a few made-up notes, as EVIDENCE_DATA."""
    from evidence import data, items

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
    caches = (data.load, data.descriptions, items.items, items._family)
    for f in caches:
        f.cache_clear()
    yield tmp_path
    for f in caches:
        f.cache_clear()
