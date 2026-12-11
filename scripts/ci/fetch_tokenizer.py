#!/usr/bin/env python3
"""Fetches Qwen3-0.6B's tokenizer and config (no weights) at the pinned revision, and checks the sha256 of every file.

The tests build a small random model with Qwen3's architecture and need the real tokenizer. They look for it in
~/.cache/evidence-from-labels/qwen3-tokenizer, or in the folder that EVIDENCE_TOKENIZER names. A file that is already
there with the right sha256 is not fetched again.

Usage: python scripts/ci/fetch_tokenizer.py [folder]          (standard library only)
"""

import hashlib
import http.client
import sys
import time
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {  # sha256 of each file at REVISION
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
ATTEMPTS = 4


def fetch(name: str, want: str) -> bytes:
    """One file. A failed or cut-off transfer and a wrong sha256 are tried again."""
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    request, error = urllib.request.Request(url, headers={"User-Agent": "evidence-from-labels-tests"}), None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() == want:
                return data
            error = "the sha256 is not the pinned one"
        except (OSError, http.client.HTTPException) as e:
            error = e
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    raise SystemExit(f"{url}: {error}")


def main() -> None:
    if len(sys.argv) > 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else Path.home() / ".cache/evidence-from-labels/qwen3-tokenizer"
    folder.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            path.write_bytes(fetch(name, want))
    print(f"{REPO}@{REVISION[:12]}: {len(FILES)} verified files in {folder}")


if __name__ == "__main__":
    main()
