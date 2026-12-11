#!/usr/bin/env python3
"""What must never be committed here: private files, large files, secrets, and paths or addresses of the machines the
runs were made on.

It reads every tracked file and prints file names and line numbers, never the matching text.

Usage: python scripts/ci/check_hygiene.py            (standard library only; reads `git ls-files`)
"""

import gzip
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
MAX_SIZE = 4 * MIB  # the largest packed run

FORBIDDEN_PATHS = [
    (re.compile(r"^(local|runs|logs)/"), "a working folder"),
    (re.compile(r"(^|/)[^/]*\.local(\.[^/]*)?$"), "a private local file"),
    (re.compile(r"(^|/)\.env(\.[^/]*)?$"), "an environment file"),
    (re.compile(r"\.(pt|bin|safetensors|npy|npz|pkl|pickle|parquet)$"), "weights or arrays"),
]
FORBIDDEN_TEXT = [
    (re.compile("-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?" + "-----"), "a private key"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub" r"_pat_[A-Za-z0-9_]{60,}"), "a GitHub token"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), "a Hugging Face token"),
    (re.compile(r"\bsk-(?:ant|proj)-[A-Za-z0-9_-]{20,}"), "an API key"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "an AWS access key id"),
    (re.compile(r"/(?:Users|home)/(?!runner\b)[A-Za-z][\w.-]*"), "a personal home folder"),
    (re.compile(r"/(?:scratch|projects|work)/[a-z][\w.-]*/"), "a folder of a cluster"),
    (
        re.compile(r"\b[\w.+-]+@(?!users\.noreply\.github\.com\b)[a-z][\w-]*(?:\.[a-z][\w-]*)*\.(?:com|edu|org|net)\b"),
        "an e-mail address",
    ),
]


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p)


def problems(path: str) -> list[tuple[int | None, str]]:
    found = [(None, f"{what} must not be committed") for pattern, what in FORBIDDEN_PATHS if pattern.search(path)]
    full = ROOT / path
    if full.is_symlink() or not full.is_file():
        return [*found, (None, "not a regular file")]
    data = full.read_bytes()
    if len(data) > MAX_SIZE:
        found.append((None, f"{len(data) / MIB:.1f} MiB is over the limit of {MAX_SIZE / MIB:.0f} MiB"))
    if path.endswith(".png"):
        return found
    try:
        text = (gzip.decompress(data) if path.endswith(".gz") else data).decode()
    except (UnicodeDecodeError, gzip.BadGzipFile):
        return [*found, (None, "neither text nor a picture")]
    return found + [
        (text.count("\n", 0, m.start()) + 1, what) for pattern, what in FORBIDDEN_TEXT for m in pattern.finditer(text)
    ]


def main() -> int:
    files, bad = tracked(), 0
    for path in files:
        for line, what in problems(path):
            bad += 1
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::error file={path}{f',line={line}' if line else ''},title=Repository hygiene::{path}: {what}")
            else:
                print(f"{path}{f':{line}' if line else ''}: {what}")
    print(f"hygiene: {bad} problem(s) in {len(files)} tracked files")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
