"""Protocol v4 draft 12: the watcher of the held-out runs (PROTOCOL.md section 7.4; the final check's S4).

It sees only what blindness allows before step 7.7: each recorded job's state and elapsed time (squeue), each run's
config.json against section 3's settings, and the number of lines in its steps.jsonl. It never opens an evaluation,
sample, scores or hashes file, and never prints a line of a job's log that may carry a result.

  python lcd_watch.py submissions.jsonl H [--cancel]
      one line a recorded job: method, seed, part, job, state, elapsed; for a run part, its update count and whether
      its config.json matches section 3 (H is the locked horizon). With --cancel, a queued or running job whose
      config.json differs is cancelled (scancel), and the line says so.
  python lcd_watch.py --log FILE
      a job's error lines only, each replaced by fixed text that copies no word from the log (clean_line below); the
      last line counts the lines dropped.

It runs outside the study's names and folder (section 7.4), as a login-node command or a job under another name.
"""
import builtins
import getpass
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lcd_c  # noqa: E402
import lcd_read  # noqa: E402

# The parts whose output folder holds config.json and steps.jsonl, and the run_spec kind each must match.
KIND = {("outcome", "run"): "outcome", ("whole", "run"): "whole", ("llama", "run"): "llama", ("short", "run"): "short",
        ("look", "measure"): "measure", ("shuffled", "measure"): "measure_shuffled"}


def records(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def queue(jobs, run=subprocess.run):
    """{job id: (state, elapsed)} from squeue for the jobs still queued; {} when squeue fails."""
    if not jobs:
        return {}
    r = run(["squeue", "-h", "-j", ",".join(jobs), "-o", "%i %T %M"], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return {}
    out = {}
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) == 3:
            out[f[0]] = (f[1], f[2])
    return out


def run_check(rec, H):
    """(update count or None, config note) for a run part; (None, "") for any other part."""
    kind = KIND.get((rec["method"], rec["part"]))
    if kind is None:
        return None, ""
    d = rec["out"].rstrip("/")
    n = None
    try:
        with open(os.path.join(d, "steps.jsonl"), "rb") as f:
            n = sum(1 for x in f if x.strip())
    except OSError:
        pass
    try:
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
    except OSError:
        return n, "config not yet written"
    except ValueError:
        return n, "config differs: not JSON"
    bad = lcd_c.config_diff(cfg, lcd_read.run_spec(kind, int(rec["seed"]), H)) if isinstance(cfg, dict) else ["all"]
    return n, ("config ok" if not bad else "config differs in " + ", ".join(bad))


def watch(path, H, cancel=False, run=subprocess.run):
    recs = [r for r in records(path) if r.get("job")]
    q = queue([r["job"] for r in recs], run)
    lines = []
    for r in recs:
        state, elapsed = q.get(r["job"], ("left the queue", "-"))
        n, note = run_check(r, H)
        line = f"{r['method']} {r['seed']} {r['part']} job {r['job']}: {state} {elapsed}"
        if n is not None:
            line += f"; {n} updates"
        if note:
            line += f"; {note}"
        if cancel and note.startswith("config differs") and r["job"] in q:
            c = run(["scancel", r["job"]], capture_output=True, text=True, timeout=120)
            line += "; cancelled" if c.returncode == 0 else "; scancel failed"
        lines.append(line)
    return lines


# Rounds 10 to 13 K: the log filter shows no line as written and copies no word from the log. Each error line it
# recognizes is replaced by fixed text; the only things taken from the log are a traceback's line number, a process
# exit code, a file path that exists under the locked code folder or the locked environment (both fixed by their
# hashes, so a name there is code, not a printed value), and an exception type that is one of Python's built-in
# exceptions or torch's out-of-memory error.
#   Traceback (most recent call last):        -> the same
#   File "<path>", line N, in <func>         -> "  File <path under its root>, line N" if the file exists there, else
#                                               "  File [outside the code and environment], line N"
#   <Type>: anything / <Type>                -> "<Type>: [message withheld]" for a built-in type, else
#                                               "[exception type withheld]: [message withheld]"
#   the scheduler's time-limit or cancel line -> "scheduler: cancelled (time limit)" / "scheduler: cancelled"
#   the scheduler's out-of-memory line        -> "scheduler: out-of-memory kill"
#   srun's task line                          -> "srun: task exited with code N" / "srun: task out of memory" / "srun: task killed"
#   Killed                                    -> the same
FILE = re.compile(r'^  File "([^"]*)", line (\d+)(, in .*)?$')
EXC = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))(:.*)?$")
KNOWN_EXC = ({n for n in dir(builtins) if isinstance(getattr(builtins, n), type)
              and issubclass(getattr(builtins, n), BaseException)}
             | {"torch.OutOfMemoryError", "torch.cuda.OutOfMemoryError"})
CANCEL = re.compile(r"^slurmstepd: error: \*\*\* (JOB|STEP) [\d.]+ (ON \S+ )?CANCELLED AT \S+( DUE TO TIME LIMIT)?")
OOM = re.compile(r"^slurmstepd: error: Detected \d+ oom_kill event")
SRUN = re.compile(r"^srun: error: \S+: task \d+: (Exited with exit code (\d+)|Out Of Memory|Killed)$")


def roots():
    """The locked code folder and the locked environment, the user's name filled in."""
    env = os.path.dirname(os.path.dirname(lcd_read.PYTHON_PATH))
    return [lcd_read.CODE_DIR.replace("/USER/", "/" + getpass.getuser() + "/", 1), env]


def clean_line(line, rts):
    """The fixed text shown for one log line, or None to drop it."""
    if line in ("Traceback (most recent call last):", "Killed"):
        return line
    m = FILE.match(line)
    if m:
        p = os.path.realpath(m.group(1))
        for r in rts:
            r = os.path.realpath(r)
            if p.startswith(r + os.sep) and os.path.isfile(p):
                return f"  File {os.path.relpath(p, r)}, line {m.group(2)}"
        return f"  File [outside the code and environment], line {m.group(2)}"
    m = EXC.match(line)
    if m:
        return (m.group(1) if m.group(1) in KNOWN_EXC else "[exception type withheld]") + (
            ": [message withheld]" if m.group(2) else "")
    m = CANCEL.match(line)
    if m:
        return "scheduler: cancelled (time limit)" if m.group(3) else "scheduler: cancelled"
    if OOM.match(line):
        return "scheduler: out-of-memory kill"
    m = SRUN.match(line)
    if m:
        return (f"srun: task exited with code {m.group(2)}" if m.group(2) else
                "srun: task out of memory" if m.group(1) == "Out Of Memory" else "srun: task killed")
    return None


def clean_log(path, rts=None):
    rts = roots() if rts is None else rts
    kept, dropped = [], 0
    with open(path, errors="replace") as f:
        for line in f:
            c = clean_line(line.rstrip("\n"), rts)
            if c is None:
                dropped += 1
            else:
                kept.append(c)
    return kept + [f"[{dropped} other line(s) dropped: only error lines are shown, as fixed text]"]


def main(argv):
    if len(argv) == 2 and argv[0] == "--log":
        print("\n".join(clean_log(argv[1])))
        return 0
    if len(argv) in (2, 3) and (len(argv) == 2 or argv[2] == "--cancel") and argv[1].isdigit():
        print("\n".join(watch(argv[0], int(argv[1]), cancel=len(argv) == 3)))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
