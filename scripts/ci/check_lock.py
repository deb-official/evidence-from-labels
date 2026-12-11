#!/usr/bin/env python3
"""The protocol was fixed before the runs: checks that nothing it names has changed since.

protocol/lock.json holds the sha256 of every file that decides what a run does or how it is judged, and the time of the
lock. This check fails if one of them differs, if a committed run was made by other code, or if a run on the list has no
result or did not finish.

Usage: python scripts/ci/check_lock.py            check
       python scripts/ci/check_lock.py --write    make the lock (once, before the runs)          (standard library only)
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "protocol/lock.json"
sys.path.insert(0, str(ROOT / "src"))

from evidence import DECIDES, code_id  # noqa: E402

FILES = [
    "protocol/PROTOCOL.md",
    "protocol/runs.tsv",
    *(f"src/evidence/{f}" for f in (*DECIDES, "rules.py")),
]


def sha256(path: str) -> str:
    data = (ROOT / path).read_bytes()
    if path == "protocol/PROTOCOL.md":  # what is added under the last heading does not change the protocol
        data = data.split(b"\n## Changes after the lock\n")[0]
    return hashlib.sha256(data).hexdigest()


def listed() -> list[str]:
    lines = (ROOT / "protocol/runs.tsv").read_text().splitlines()
    return [x.split("\t")[0] for x in lines if x and not x.startswith("#")]


def made_by(folder: Path) -> str:
    """The fingerprint of the code that made a run."""
    return json.loads((folder / "config.json").read_text())["code"]


def main() -> int:
    if sys.argv[1:] == ["--write"]:
        if LOCK.exists():
            raise SystemExit("there is a lock already")
        lock = {
            "locked": datetime.now(UTC).isoformat(timespec="seconds"),
            "code": code_id(),
            "files": {f: sha256(f) for f in FILES},
        }
        LOCK.write_text(json.dumps(lock, indent=1) + "\n")
        print(f"locked {len(FILES)} files")
        return 0
    if sys.argv[1:]:
        raise SystemExit(__doc__)
    lock = json.loads(LOCK.read_text())
    bad = [f"{f} has changed since the lock" for f in FILES if lock["files"].get(f) != sha256(f)]
    runs = [(r, ROOT / "results/runs" / r) for r in listed()]
    if (ROOT / "results/runs").is_dir():
        bad += [f"results/runs/{r} is missing" for r, folder in runs if not folder.is_dir()]
        bad += [
            f"results/runs/{r} did not finish"
            for r, folder in runs
            if folder.is_dir() and not (folder / "done").exists()
        ]
        bad += [
            f"results/runs/{r} was made by other code"
            for r, folder in runs
            if folder.is_dir() and made_by(folder) != lock["code"]
        ]
    print("\n".join(bad) or f"lock of {lock['locked']}: {len(FILES)} files unchanged, {len(runs)} runs on the list")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
