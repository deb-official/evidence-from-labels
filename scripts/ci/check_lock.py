#!/usr/bin/env python3
"""The protocols were fixed before their runs: checks that nothing a lock names has changed since.

Each protocol's lock (protocol/lock.json for v1, protocol/v2/lock.json for v2, protocol/v3/lock.json for v3) holds the
sha256 of every file that decides what a run does or how it is judged, the code id, and the time of the lock. This check
fails if one of them differs, if a committed run was made by other code, or if a run on the list has no result or did
not finish. What is added under a protocol's heading "Changes after the lock" does not change the protocol.

A later lock may change a file that an earlier lock names (v2 grew the code with tasks and rewards) only by naming it
too. The earlier lock's copy is then checked as it stands in the commit that added that lock, so the check needs the
repository's history (not a shallow clone). v2's lock also names the development order's outcomes
(protocol/v2/development.tsv), from which its fixed calls come, and the selection rule's outcomes
(protocol/v2/selection/), from which its slates come, and the preview of agreement's count if one was made before the
lock (protocol/v2/count_preview.json). A JSON file in predictions/ or selection/ that the lock does not name fails the
check. v2's addenda go into protocol/v2/addenda/, never into the locked predictions; a v2 run that the order of work
dropped is named, with the reason, in protocol/v2/not_run.tsv; a code id that an amendment allows besides the lock's is
named, with the amendment, in the protocol's codes.tsv; and a file that an amendment changed after the lock is named in
the protocol's amended.tsv (its path, its new sha256, the date and the amendment, tab-separated): the check accepts it
as changed by that amendment, names it, and fails on any other change. Only v2 takes amendments (codes.tsv and
amended.tsv), and amended.tsv names code only (src/evidence/): a line that names a protocol file, a list, the
predictions or the slates fails, as do v1's lists of either kind. A selection file, and a count preview, must be made
from the predictions files beside them (pool select and predict count record their sha256): --write refuses a stale one,
and the check names it. In these lists a line that begins with # is a comment and a blank line is skipped.

Usage: python scripts/ci/check_lock.py               check every lock
       python scripts/ci/check_lock.py --write v3    make protocol v3's lock (once, before its runs)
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
        ("predict.py", "measures.py", "audit.py", "curve.py", "pool.py", "__init__.py"),  # and the list of the
        # files behind the code id, with the code that makes it
    ),
    "v3": (  # its predictions are clock.py's from the passes (family_a, family_c, family_d), made before the lock and
        # named by it with runs.tsv filled from them (scripts/v3_runs.py); tally.py and regime.py judge
        "protocol/v3",
        "results/v3/runs",
        ("runs.tsv", "runs_hatexplain.tsv", "runs_llama.tsv"),  # section 4b's replication settings' runs (rounds 9
        # and 10), their predictions in predictions/hatexplain and predictions/llama
        ("clock.py", "regime.py", "tally.py", "dials.py", "curve.py", "predict.py", "__init__.py", "velocity.py"),
    ),
}
AMENDABLE = ("v2",)  # the protocols that take amendments (codes.tsv, amended.tsv)
CODE = "src/evidence/"  # what amended.tsv may name
AMENDED = b"\n## Changes after the lock\n"
MADE = ("predictions", "selection")  # folders of a protocol's folder whose JSON files its lock names: the predictions,
# and the selection rule's outcome for each setting (evidence.pool)
# what v3's predictions record of themselves (clock.provenance)
ANALYSIS = ("clock.py", "regime.py", "tally.py", "dials.py", "curve.py", "predict.py", "__init__.py", "velocity.py")
FILLED = {"v3": "scripts/v3_runs.py"}  # a protocol whose run lists a locked script fills from its predictions
RUN_LISTS = ("runs.tsv", "runs_hatexplain.tsv", "runs_llama.tsv")  # the lists whose runs are checked
PREVIEW = "count_preview.json"  # agreement's count made before the lock, if any: a preview, which the lock names


def digest(path: str, data: bytes) -> str:
    if path.endswith("PROTOCOL.md"):  # what is added under the last heading does not change the protocol
        data = data.split(AMENDED)[0]
    return hashlib.sha256(data).hexdigest()


def to_lock(version: str, root: Path = ROOT) -> list[str]:
    """The files a new lock of the version names: its protocol, the other files of its folder, its predictions, the
    selection rule's outcomes, and the code."""
    folder, _, lists, judges = PROTOCOLS[version]
    made = [sorted(p.relative_to(root).as_posix() for p in (root / folder / d).rglob("*.json")) for d in MADE]
    preview = [f"{folder}/{PREVIEW}"] if (root / folder / PREVIEW).exists() else []
    return [
        f"{folder}/PROTOCOL.md",
        *(f"{folder}/{f}" for f in lists),
        *(f for files in made for f in files),
        *preview,
        *(f"src/evidence/{f}" for f in (*DECIDES, *judges)),
        *([FILLED[version]] if version in FILLED else []),
    ]


def unfilled(root: Path, version: str) -> list[str]:
    """For a protocol in FILLED: each run list (the script's LISTS) unless it is its template filled from the
    predictions beside it, as the script in root fills it."""
    if version not in FILLED:
        return []
    import importlib.util

    spec = importlib.util.spec_from_file_location("filled_runs", root / FILLED[version])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder, out = root / PROTOCOLS[version][0], []
    for name, second in getattr(module, "LISTS", {"runs.tsv": False}).items():
        want = module.resolved_text(folder, second) if second else module.resolved_text(folder)
        here = folder / name
        if want is None:
            out.append(f"{PROTOCOLS[version][0]}/predictions: not complete, so {name} cannot be checked")
        elif not here.exists() or here.read_text() != want:
            out.append(
                f"{PROTOCOLS[version][0]}/{name} is not the template filled from the predictions ({FILLED[version]})"
            )
    return out


def stale(root: Path, folder: str) -> list[str]:
    """The selection files made from a predictions file other than the one beside them now (pool select records the
    sha256 of the file it read), as when predict development is run after pool select; and a count preview made from
    other locked predictions than those beside it (predict count records the sha256 of each)."""
    out = []
    preview = root / folder / PREVIEW
    if preview.exists():
        read = (json.loads(preview.read_text()).get("provenance") or {}).get("locked") or {}
        for made, sha in sorted(read.items()):
            pred = root / folder / "predictions" / Path(made).name
            if not pred.exists() or hashlib.sha256(pred.read_bytes()).hexdigest() != sha:
                out.append(
                    f"{preview.relative_to(root).as_posix()} was made from another"
                    f" {pred.relative_to(root).as_posix()} (before the lock, make the preview again)"
                )
    for path in sorted((root / folder / "selection").glob("*.json")):
        made = json.loads(path.read_text()).get("predictions") or {}
        pred = root / folder / "predictions" / made.get("file", path.name)
        if not pred.exists() or hashlib.sha256(pred.read_bytes()).hexdigest() != made.get("sha256"):
            out.append(
                f"{path.relative_to(root).as_posix()} was made from another"
                f" {pred.relative_to(root).as_posix()} (run pool select again)"
            )
    return out


MADE_BY_CODE = ("v3",)  # protocols whose predictions the locked code computes from passes: the lock checks it


def unmade(root: Path, version: str, files: list[str], code: str) -> list[str]:
    """v3's predictions files that were not made by the code being locked: each records (its provenance) the code id
    and the SHA-256 of each ANALYSIS file, which must be the files the lock names."""
    out = []
    folder = PROTOCOLS[version][0]
    for f in files:
        if not f.startswith(f"{folder}/predictions/"):
            continue
        prov = json.loads((root / f).read_text()).get("provenance") or {}
        analysis = prov.get("analysis") or {}
        want = {n: hashlib.sha256((root / "src/evidence" / n).read_bytes()).hexdigest() for n in ANALYSIS}
        if prov.get("code") != code or analysis != want:
            out.append(f"{f} was not made by the code being locked (make the predictions again)")
    return out


def write_lock(root: Path, version: str, files: list[str], code: str) -> Path:
    path = root / PROTOCOLS[version][0] / "lock.json"
    if path.exists():
        raise SystemExit(f"{path.relative_to(root)}: there is a lock already")
    if old := stale(root, PROTOCOLS[version][0]):
        raise SystemExit("; ".join(old))
    if version in MADE_BY_CODE and (wrong := unmade(root, version, files, code) + unfilled(root, version)):
        raise SystemExit("; ".join(wrong))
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


def rows(path: Path) -> list[list[str]]:
    """A list's lines split at tabs; a line that begins with # is a comment, and a blank one is skipped."""
    lines = path.read_text().splitlines() if path.exists() else []
    return [[f.strip() for f in x.split("\t")] for x in lines if x.strip() and not x.lstrip().startswith("#")]


def listed(path: Path) -> list[str]:
    return [r[0] for r in rows(path)]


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
        lines = {n: rows(root / folder / n) for n in ("amended.tsv", "codes.tsv")}
        if version not in AMENDABLE:
            bad += [f"{folder}/{n}: the {version} protocol takes no amendments" for n, got in lines.items() if got]
            lines = {n: [] for n in lines}
        bad += [
            f"{folder}/amended.tsv names {r[0]}: an amendment changes code ({CODE}) only"
            for r in lines["amended.tsv"]
            if not r[0].startswith(CODE)
        ]
        amended = {
            (r[0], r[1]): r[3] if len(r) > 3 else ""
            for r in lines["amended.tsv"]
            if len(r) > 1 and r[0].startswith(CODE)
        }
        changed = []
        commit, old = None, 0
        for f, want in lock["files"].items():
            here = root / f
            now = digest(f, here.read_bytes()) if here.exists() else None
            if now == want:
                continue
            if (f, now) in amended:
                changed.append(f"{f} ({amended[f, now] or 'an amendment'})")
                continue
            if f not in later:
                bad.append(f"{f} has changed since the {version} lock")
                continue
            commit = commit or added_in(root, locks[version])
            old += 1
            if digest(f, git(root, "show", f"{commit}:{f}")) != want:
                bad.append(f"{f}: the copy in {commit[:7]}, the {version} lock's commit, is not the one it names")
        for d in MADE:
            for path in sorted((root / folder / d).rglob("*.json")):
                if path.relative_to(root).as_posix() not in lock["files"]:
                    bad.append(f"{path.relative_to(root).as_posix()} is not named by the {version} lock")
        if (root / folder / PREVIEW).exists() and f"{folder}/{PREVIEW}" not in lock["files"]:
            bad.append(f"{folder}/{PREVIEW} is not named by the {version} lock (a preview comes before the lock)")
        bad += stale(root, folder)
        bad += unfilled(root, version)
        runs = [r for name in lists if name in RUN_LISTS for r in listed(root / folder / name)]
        skipped = set(listed(root / folder / "not_run.tsv"))
        allowed = {lock["code"], *(r[0] for r in lines["codes.tsv"])}  # ids that amendments allow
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
            f"{version} lock of {lock['locked']}: {len(lock['files']) - len(changed)} files unchanged"
            + (f" ({old} of them as in its commit {commit[:7]}, changed since under a later lock)" if old else "")
            + (f"; changed by amendments: {', '.join(changed)}" if changed else "")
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
