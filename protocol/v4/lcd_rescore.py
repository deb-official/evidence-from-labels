"""lcd_rescore.py: scores every kept reply text of the held-out runs again with numeric.py's own scorer, and reports how
often the rescored score agrees with the score the run recorded (protocol v4, section 7.5; draft 9, FACTS9.md section
4; draft 10). A report only: every reading uses the in-run scores.

usage: python lcd_rescore.py [--done-only] PROBLEMS OUT RUN_FOLDER...

--done-only (draft 10; round 7 K's should-fix: a run that has failed for good must not block rescoring for every other
run): a RUN_FOLDER without the file done, which numeric.py writes when a run finishes, is not read; its name is listed
in the agreement file's "not_done". jobs/rescore_run.sbatch passes it, and the job is submitted after every run's last
job has ended, which lcd_read.py checks, so a run listed there is one that never finished.

What it reads.
- PROBLEMS: the problems file (lcd.jsonl), JSON lines as numeric.read() reads them (an id twice is refused). Each row
  is passed to the scorer as json.loads gives it, the row numeric.py's own runs scored with.
- In each RUN_FOLDER, the files that hold reply texts (FACTS9.md section 4):
  - evals/NNNN.json and evals_long/NNNN.json: {probe id: {"right": 0 or 1, "answered": 0 or 1, "reply": text}}, the
    greedy replies (the outcome's source);
  - samples/NNNN.json: {probe id: {"right": [0 or 1, ...], "answered": [...], "tokens": [...], "texts": [text, ...]}}.
  end_sample.json (and end_sample.parts.json while a run is cut off) and the look's and the reference shift's output
  files hold right, answered and tokens without texts, so they cannot be rescored: the end-sample files found are
  listed in the agreement file as not rescored, with that reason.

How it scores. evidence.numeric.paid(reply, row), the scoring code itself: for code, passes(code_of(reply),
row["tests"], row.get("setup", "")), a fresh isolated interpreter in an empty temporary folder with numeric.py's time
and memory limits. It is the one import beyond the standard library (FACTS9.md section 4), and it imports torch, so this
script runs with the locked interpreter and PYTHONPATH set to the locked code's src (jobs/rescore_run.sbatch, on the
CPU partition). Replies are scored in threads, min(16, the CPUs the job may use) at once. That is not what the runs did
(draft 10; round 7 C's nit): numeric.scores() starts min(16, os.cpu_count()) threads, os.cpu_count() being the node's
CPUs, not the job's, so a run scored with 16 threads on its 8 allocated CPUs, while rescoring uses 16 threads on its 16.
A reply near numeric.py's time limit can pass under one load and time out under the other: such replies are among the
disagreements this report counts, not a fault in either.
Draft 10 (round 7 C's S3): evidence.numeric must be imported from the src folder of the folder this script is run from
(the locked code folder, which the job script's CODE_SHA check covers), or it refuses; the job runs it with python -P,
so the folder of this script (the held-out folder) is not put first on sys.path, where a numeric.py or evidence/ there
would shadow the locked code.

What it writes. For each file, OUT/<run folder's name>/<path in the run>: {"source": the file's path as given,
"source_sha256", "made_with": {"problems", "lcd_rescore", "numeric"} (the three SHA-256 below; draft 10, round 7 K's
should-fix), "records": {probe id: {"in_run": [0 or 1, ...], "rescored": [0 or 1, ...]}}} (an evaluation file has one
reply a probe), written whole or not at all (to a .part file, then renamed). An output already there whose
source_sha256 is the source's SHA-256 and whose made_with is this invocation's (the same problems file, this
lcd_rescore.py and the same numeric.py) is kept and not scored again, so a job cut off at its time limit continues where
it stopped; any other output there (another source, other code, or a file put there before the job) is replaced. Then
OUT/rescore_agreement.json, the file lcd_read.py prints:
  {"replies": n, "agree": k (rescored equal to in-run), "runs": {run name: {"replies", "agree"}},
   "files": {run name/path: {"replies", "agree"}}, "not_rescored": {"files": [run name/end_sample.json, ...],
   "why": text}, "not_done": [run name, ...] (with --done-only; [] otherwise), "made_with": {"problems": its SHA-256,
   "lcd_rescore": this file's, "numeric": numeric.py's}}.

Refused, exit 2, nothing written: fewer than three arguments; a run folder that does not exist; two run folders with
one name (their outputs would share a folder); OUT inside a run folder or holding one (resolved, links followed:
section 7.5 writes the rescored copies apart from the runs, whose files the config names); the problems file unreadable
or an id twice; a text file not in its layout, or naming a probe the problems file lacks; no reply text in any run;
evidence.numeric not importable (PYTHONPATH not set), or imported from outside ./src (draft 10); with --done-only, no
run folder that holds done.
Exit status: 0 written; 2 refused; 1 an error while scoring (Python's message; the outputs written so far are kept, and
the same command continues from them).
Uses the standard library, and evidence.numeric for paid() (FACTS9.md section 4).
"""
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

KINDS = ("evals", "evals_long", "samples")
NUMBERED = re.compile(r"\d{4}\.json")
NO_TEXT = ("end_sample.json", "end_sample.parts.json")
WHY_NOT = ("end_sample.json, end_sample.parts.json and the look's and the reference shift's output files hold right, "
           "answered and tokens without reply texts, so they cannot be rescored (FACTS9.md section 4)")
USAGE = "usage: python lcd_rescore.py [--done-only] PROBLEMS OUT RUN_FOLDER..."


class Refuse(Exception):
    pass


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_path(p):
    with open(p, "rb") as f:
        return sha_bytes(f.read())


def threads():
    """min(16, the CPUs this process may use), on the job's own allocation. Not numeric.scores()'s count, which takes
    the node's CPUs (os.cpu_count()); see the module's docstring (draft 10, round 7 C's nit)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        n = os.cpu_count() or 1
    return max(1, min(16, n))


def read_problems(path):
    """The problems file as numeric.read() reads it: one JSON object a non-blank line; an id twice refused. Returns
    {id: row}."""
    try:
        with open(path) as f:
            rows = [json.loads(x) for x in f.read().splitlines() if x.strip()]
    except (OSError, ValueError, UnicodeDecodeError):
        raise Refuse(f"the problems file {path} cannot be read as JSON lines")
    if not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
        raise Refuse(f"the problems file {path}: a line without a string id")
    by = {r["id"]: r for r in rows}
    if len(by) != len(rows):
        raise Refuse(f"the problems file {path}: an id twice")
    return by


def text_files(run):
    """The run's files that hold reply texts, relative to it, in a fixed order: evals/, evals_long/, samples/, each
    NNNN.json sorted by name."""
    out = []
    for k in KINDS:
        d = os.path.join(run, k)
        if os.path.isdir(d):
            out += [f"{k}/{n}" for n in sorted(os.listdir(d)) if NUMBERED.fullmatch(n)]
    return out


def is_bit(x):
    return type(x) is int and x in (0, 1)


def replies_of(kind, doc, what):
    """[(probe id, the in-run score, the reply text)] for every reply of a file, in the file's order."""
    if not isinstance(doc, dict):
        raise Refuse(f"{what}: not an object of probes")
    out = []
    for i, v in doc.items():
        if not isinstance(v, dict):
            raise Refuse(f"{what}: probe {i} is not an object")
        if kind == "samples":
            r, t = v.get("right"), v.get("texts")
            if not (isinstance(r, list) and isinstance(t, list) and len(r) == len(t) and all(map(is_bit, r))
                    and all(isinstance(x, str) for x in t)):
                raise Refuse(f"{what}: probe {i} has no 0/1 right list and texts list of one length")
            out += list(zip([i] * len(r), r, t))
        else:
            r, t = v.get("right"), v.get("reply")
            if not (is_bit(r) and isinstance(t, str)):
                raise Refuse(f"{what}: probe {i} has no 0/1 right and reply text")
            out.append((i, r, t))
    return out


def write_atomic(path, obj):
    """Written whole or not at all, and synced to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    with open(part, "w") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def kept(path, source_sha, made_with):
    """An output already written for this very source (its SHA-256) by this very code (made_with: the problems file's,
    this file's and numeric.py's SHA-256; draft 10, round 7 K's should-fix and C's S3), else None."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    ok = (isinstance(d, dict) and d.get("source_sha256") == source_sha and d.get("made_with") == made_with
          and isinstance(d.get("records"), dict)
          and all(isinstance(e, dict) and isinstance(e.get("in_run"), list) and isinstance(e.get("rescored"), list)
                  and len(e["in_run"]) == len(e["rescored"]) for e in d["records"].values()))
    return d if ok else None


def inside(a, b):
    """Whether path a is b or lies under it (both resolved)."""
    return a == b or a.startswith(b.rstrip("/") + "/")


def from_src(module_file, cwd):
    """Whether a module file lies under cwd/src, both resolved (draft 10, round 7 C's S3)."""
    return inside(os.path.realpath(module_file), os.path.realpath(os.path.join(cwd, "src")))


def main(argv, paid=None, workers=None):
    """argv: [--done-only] PROBLEMS OUT RUN_FOLDER... (without the program name). paid replaces
    evidence.numeric.paid in test_reader.py only (numeric's SHA-256 is then "replaced in a test"); workers, the thread
    count. Returns the exit status."""
    done_only = bool(argv) and argv[0] == "--done-only"
    if done_only:
        argv = argv[1:]
    if len(argv) < 3:
        print(USAGE, file=sys.stderr)
        return 2
    problems, out, runs = argv[0], argv[1], argv[2:]
    numeric_sha = "replaced in a test"
    not_done = []
    try:
        real = [os.path.realpath(r) for r in runs]
        for r, rr in zip(runs, real):
            if not os.path.isdir(rr):
                raise Refuse(f"the run folder {r} does not exist")
        if done_only:
            not_done = [os.path.basename(rr) for rr in real if not os.path.isfile(os.path.join(rr, "done"))]
            keep = [k for k, rr in enumerate(real) if os.path.isfile(os.path.join(rr, "done"))]
            runs, real = [runs[k] for k in keep], [real[k] for k in keep]
            if not runs:
                raise Refuse("no run folder holds done")
        names = [os.path.basename(rr) for rr in real]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise Refuse(f"two run folders are named {dup[0]}: their rescored copies would share OUT/{dup[0]}")
        ro = os.path.realpath(out)
        for r, rr in zip(runs, real):
            if inside(ro, rr) or inside(rr, ro):
                raise Refuse(f"OUT {out} is inside the run folder {r} or holds it: the rescored copies are written "
                             "apart from the runs, whose files the config names (section 7.5)")
        if paid is None:
            try:
                from evidence import numeric  # the scoring code itself (FACTS9.md section 4); it imports torch
            except ImportError as e:
                raise Refuse(f"evidence.numeric cannot be imported ({e}): run with PYTHONPATH set to the locked "
                             "code's src, as jobs/rescore_run.sbatch does")
            if not from_src(numeric.__file__, os.getcwd()):
                raise Refuse(f"evidence.numeric was imported from {numeric.__file__}, not from {os.getcwd()}/src: run "
                             "from the locked code folder with python -P, as jobs/rescore_run.sbatch does")
            paid, numeric_sha = numeric.paid, sha_path(numeric.__file__)
        rows = read_problems(problems)
        plan, no_text = [], []
        for r, rr, name in zip(runs, real, names):
            no_text += [f"{name}/{n}" for n in NO_TEXT if os.path.isfile(os.path.join(rr, n))]
            for rel in text_files(rr):
                what = os.path.join(r, rel)
                try:
                    with open(os.path.join(rr, rel), "rb") as f:
                        b = f.read()
                    doc = json.loads(b)
                except (OSError, ValueError, UnicodeDecodeError):
                    raise Refuse(f"{what} cannot be read as JSON")
                reps = replies_of(rel.split("/")[0], doc, what)
                lost = sorted({i for i, _, _ in reps if i not in rows})
                if lost:
                    raise Refuse(f"{what}: probe {lost[0]} is not in {problems}")
                plan.append((name, rel, what, sha_bytes(b), reps))
        if not any(reps for *_, reps in plan):
            raise Refuse("no reply text in any run folder (evals/, evals_long/ or samples/)")
    except Refuse as e:
        print(f"REFUSED: {e}. Nothing written.", file=sys.stderr)
        return 2

    made_with = {"problems": sha_path(problems), "lcd_rescore": sha_path(os.path.abspath(__file__)),
                 "numeric": numeric_sha}
    files, by_run = {}, {name: {"replies": 0, "agree": 0} for name in names}
    with ThreadPoolExecutor(workers or threads()) as pool:
        for name, rel, what, src_sha, reps in plan:
            dst = os.path.join(out, name, rel)
            done = kept(dst, src_sha, made_with)
            if done is None:
                got = list(pool.map(lambda x: int(bool(paid(x[2], rows[x[0]]))), reps))
                recs = {}
                for (i, r, _), g in zip(reps, got):
                    e = recs.setdefault(i, {"in_run": [], "rescored": []})
                    e["in_run"].append(r)
                    e["rescored"].append(g)
                done = {"source": what, "source_sha256": src_sha, "made_with": made_with, "records": recs}
                write_atomic(dst, done)
            n = sum(len(e["in_run"]) for e in done["records"].values())
            a = sum(x == y for e in done["records"].values() for x, y in zip(e["in_run"], e["rescored"]))
            files[f"{name}/{rel}"] = {"replies": n, "agree": a}
            by_run[name]["replies"] += n
            by_run[name]["agree"] += a
    total = sum(v["replies"] for v in files.values())
    agree = sum(v["agree"] for v in files.values())
    ag = {"replies": total, "agree": agree, "runs": by_run, "files": files,
          "not_rescored": {"files": no_text, "why": WHY_NOT}, "not_done": not_done, "made_with": made_with}
    write_atomic(os.path.join(out, "rescore_agreement.json"), ag)
    print(f"rescored {total} replies in {len(files)} files of {len(names)} runs: {agree} agree with the in-run scores; "
          + "; ".join(f"{k} {v['agree']} of {v['replies']}" for k, v in by_run.items())
          + f". Not rescored (no texts): {len(no_text)} end-sample files"
          + (f"; not done, not read: {', '.join(not_done)}" if not_done else "")
          + f". Written to {out}/rescore_agreement.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
