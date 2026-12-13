#!/usr/bin/env python3
"""The protocols were fixed before their runs: checks that nothing a lock names has changed since.

Each protocol's lock (protocol/lock.json for v1, protocol/v2/lock.json for v2) holds the sha256 of every file that
decides what a run does or how it is judged, the code id, and the time of the lock. This check fails if one of them
differs, if a committed run was made by other code, or if a run on the list has no result or did not finish. What is
added under a protocol's heading "Changes after the lock" does not change the protocol.

A later lock may change a file that an earlier lock names (v2 grew the code with tasks and rewards) only by naming it
too. The earlier lock's copy is then checked as it stands in the commit that added that lock, so the check needs the
repository's history (not a shallow clone). v2's lock also names the development order's outcomes
(protocol/v2/development.tsv), from which its fixed calls come, and the selection rule's outcomes
(protocol/v2/selection/), from which its slates come. v2's addenda go into protocol/v2/addenda/, never into
the locked predictions; a v2 run that the order of work dropped is named, with the reason, in protocol/v2/not_run.tsv;
a code id that an amendment allows besides the lock's is named, with the amendment, in the protocol's codes.tsv.

Usage: python scripts/ci/check_lock.py               check every lock
       python scripts/ci/check_lock.py --write v2    make protocol v2's lock (once, before its runs)
(standard library only)
"""

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evidence import DECIDES, code_id  # noqa: E402

PROTOCOLS = {  # version -> its folder, where its runs' results are committed, the files of its folder that its lock
    # names besides PROTOCOL.md (runs.tsv, whose runs are checked, first), the code that judges
    "v1": ("protocol", "results/runs", ("runs.tsv",), ("rules.py",)),
    "v2": (
        "protocol/v2",
        "results/v2/runs",
        ("runs.tsv", "addendum.tsv", "development.tsv"),
        ("predict.py", "measures.py", "audit.py", "curve.py", "pool.py"),
    ),
}
AMENDED = b"\n## Changes after the lock\n"
MADE = ("predictions", "selection")  # folders of a protocol's folder whose JSON files its lock names: the predictions,
# and the selection rule's outcome for each setting (evidence.pool)


def digest(path: str, data: bytes) -> str:
    if path.endswith("PROTOCOL.md"):  # what is added under the last heading does not change the protocol
        data = data.split(AMENDED)[0]
    return hashlib.sha256(data).hexdigest()


def to_lock(version: str, root: Path = ROOT) -> list[str]:
    """The files a new lock of the version names: its protocol, the other files of its folder, its predictions, the
    selection rule's outcomes, and the code."""
    folder, _, lists, judges = PROTOCOLS[version]
    made = [sorted(p.relative_to(root).as_posix() for p in (root / folder / d).glob("*.json")) for d in MADE]
    return [
        f"{folder}/PROTOCOL.md",
        *(f"{folder}/{f}" for f in lists),
        *(f for files in made for f in files),
        *(f"src/evidence/{f}" for f in (*DECIDES, *judges)),
    ]


def write_lock(root: Path, version: str, files: list[str], code: str) -> Path:
    path = root / PROTOCOLS[version][0] / "lock.json"
    if path.exists():
        raise SystemExit(f"{path.relative_to(root)}: there is a lock already")
    lock = {
        "locked": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code,
        "files": {f: digest(f, (root / f).read_bytes()) for f in files},
    }
    path.write_text(json.dumps(lock, indent=1) + "\n")
    return path


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def added_in(root: Path, path: Path) -> str:
    """The commit that added a file."""
    found = git(root, "log", "--diff-filter=A", "--format=%H", "--", path.relative_to(root).as_posix()).split()
    if not found:
        raise SystemExit(f"{path.relative_to(root)}: not in the history (a shallow clone? fetch the whole history)")
    return found[-1].decode()


def listed(path: Path) -> list[str]:
    lines = path.read_text().splitlines() if path.exists() else []
    return [x.split("\t")[0] for x in lines if x and not x.startswith("#")]


def made_by(folder: Path) -> str:
    """The fingerprint of the code that made a run."""
    return json.loads((folder / "config.json").read_text())["code"]


def check(root: Path) -> tuple[list[str], list[str]]:
    """What is wrong, and what holds, for every lock there is."""
    locks = {v: root / p[0] / "lock.json" for v, p in PROTOCOLS.items() if (root / p[0] / "lock.json").exists()}
    if not locks:
        return ["no lock"], []
    named = {v: set(json.loads(path.read_text())["files"]) for v, path in locks.items()}
    bad, good = [], []
    versions = list(locks)
    for i, version in enumerate(versions):
        folder, results, lists, _ = PROTOCOLS[version]
        lock = json.loads(locks[version].read_text())
        later = set().union(*(named[v] for v in versions[i + 1 :]))
        commit, old = None, 0
        for f, want in lock["files"].items():
            here = root / f
            if here.exists() and digest(f, here.read_bytes()) == want:
                continue
            if f not in later:
                bad.append(f"{f} has changed since the {version} lock")
                continue
            commit = commit or added_in(root, locks[version])
            old += 1
            if digest(f, git(root, "show", f"{commit}:{f}")) != want:
                bad.append(f"{f}: the copy in {commit[:7]}, the {version} lock's commit, is not the one it names")
        runs = [r for name in lists if name == "runs.tsv" for r in listed(root / folder / name)]
        skipped = set(listed(root / folder / "not_run.tsv"))
        allowed = {lock["code"], *listed(root / folder / "codes.tsv")}  # ids that amendments allow
        if (root / results).is_dir():
            for r in runs:
                out = root / results / r
                if not out.is_dir():
                    bad += [] if r in skipped else [f"{results}/{r} is missing"]
                elif not (out / "done").exists():
                    bad.append(f"{results}/{r} did not finish")
                elif made_by(out) not in allowed:
                    bad.append(f"{results}/{r} was made by other code")
        good.append(
            f"{version} lock of {lock['locked']}: {len(lock['files'])} files unchanged"
            + (f" ({old} of them as in its commit {commit[:7]}, changed since under a later lock)" if old else "")
            + f", {len(runs)} runs on the list"
        )
    return bad, good


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "--write" and argv[1] in PROTOCOLS:
        path = write_lock(root, argv[1], to_lock(argv[1], root), code_id())
        print(f"locked {len(json.loads(path.read_text())['files'])} files in {path.relative_to(root)}")
        return 0
    if argv:
        raise SystemExit(__doc__)
    bad, good = check(root)
    print("\n".join(bad or good))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
