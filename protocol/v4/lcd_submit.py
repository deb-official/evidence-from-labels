"""lcd_submit.py: submits one held-out job and appends its record to the submission record (protocol v4, section 6).

usage: python lcd_submit.py [--rehearse] RECORD.jsonl METHOD SEED PART OUT -- SBATCH_ARGS... SCRIPT
       python lcd_submit.py [--rehearse] --hand RECORD.jsonl JOB METHOD SEED PART OUT WHY -- SBATCH_ARGS... SCRIPT

Why it exists. sacct keeps a job's state, submit time and elapsed time, but not its GPU type (AllocTRES says only
"gres/gpu=1"), and not the method, seed, part or output path (FACTS section 1; sacct_sample.txt). scontrol shows the
GPU type (TresPerNode=gres/gpu:a100:1) and the node features asked for (Features=a100@80g) only while the job exists.
So every held-out job is submitted through this script, which records them at submit time, and lcd_read.py reconciles
the record with the sacct export after the runs.

What it does.
1. Checks METHOD, SEED and PART against section 3 (lcd_read.SEEDS and PARTS; "rescore" and, draft 10, "hashes", the
   full content hashes job, take SEED "-" and PART run). OUT must be an absolute path without commas or whitespace
   (it is passed to the job in --export; draft 8, FACTS8.md 1.5). SBATCH_ARGS may not set the job's name (-J,
   --job-name), --parsable, requeueing (--requeue, --no-requeue), arrays (-a, --array), the environment (--export), a
   command in place of a script (--wrap) or the working folder (-D, --chdir; draft 9, round 6 C's M1: the job runs in
   the folder this script is run from).
   - Draft 10 (round 7 C's MF5): beyond that, SBATCH_ARGS are exactly -p PARTITION --time=LIMIT, then
     --constraint=a100@80g for a GPU method, then the script, in that order and spelling, and nothing else: the job's
     resources (--gres, -c, --mem, --gpu-freq, ...) come from the locked script's #SBATCH lines only.
   - The environment (draft 9; FACTS9.md section 2; round 6 C's S5 and N2): PYTHON must be the locked interpreter
     (lcd_read.PYTHON_PATH; every job script checks the SHA-256 of the file it resolves to and of its environment's
     list of distributions); no SBATCH_* variable may be set (sbatch would take it over the #SBATCH lines); no PYTHON*
     variable but PYTHON and PYTHONPATH (each script sets PYTHONPATH to its code folder's src).
   - The partition and time limit (draft 9; draft 10, FACTS10.md section 4, round 7 C's S2): a GPU method's
     SBATCH_ARGS give the partition once, gpu (lcd_read.GPU_PARTITION); rescoring and the hashes job give short
     (CPU_PARTITION). The time limit is given once, exactly as --time=LIMIT, LIMIT being the part's lcd_read.LIMITS
     entry (measuring runs 02:00:00, the reference shift 01:00:00, outcome runs 05:00:00, every other GPU part
     08:00:00, the CPU jobs 1-00:00:00); with --rehearse a GPU part may also give lcd_read.REH_TIME (00:10:00, the
     continuation rehearsal's; FACTS10.md section 5), and only then. The -t form is refused, so the recorded line
     shows the limit in one spelling.
   - The GPU (draft 8; FACTS8.md section 2): every method but rescore and hashes runs on an A100 80 GB, so
     SBATCH_ARGS carry the constraint exactly once, as --constraint=a100@80g (lcd_read.GPU_CONSTRAINT); another value,
     the -C form, or a second constraint is refused. The CPU jobs carry none.
   - The batch script (draft 9, round 6 C's M1) is the last of SBATCH_ARGS and is exactly jobs/<METHOD>_<PART>.sbatch
     (with --rehearse, jobs/reh_<METHOD>_<PART>.sbatch), relative to the folder this script is run from, which must be
     the locked code folder (lcd_read.CODE_DIR, once filled; with --rehearse lcd_read.REH_CODE_DIR, draft 10). Its
     SHA-256 is recorded, and must be lcd_read.SCRIPTS' for its method and part once filled; with --rehearse it must
     be lcd_read.REH_SCRIPTS', and a rehearsal submission is refused while that reads PENDING (draft 10, round 7 C's
     S7: section 7.1 fills it before the rehearsal's first submission). Its #SBATCH lines may not set --array,
     --requeue, --constraint, --export, --chdir, the partition or the time (the command line sets those), and its last
     non-blank line must be section 6's written_by line for its kind of output, exactly as written_line() gives it: a
     one-file output (a step) gets WRITTEN_STEP, a folder (a run or a measuring run) WRITTEN_FOLDER. Both read the
     output from LCD_OUT, which this script exports to the job as OUT, so the list a job writes is the list for the
     output it was given.
2. Lists this user's queue (squeue -h -u USER -o '%i|%j|%T|%Z': id, name, state, WorkDir). It refuses, listing them,
   when the queue holds a job of the study (lcd_read.study_job(): named evidence-..., or with a WorkDir in
   /scratch/<user>/evid, or with none) other than the jobs of this mode's name (evidence-lcd-held, or with --rehearse
   evidence-reh-sub) and the two held arrays (lcd_read.HELD_ARRAYS, 12631583 evidence-w2s and 12631591 evidence-chq,
   which are listed in jobs_prelock.json and never run; FACTS8.md 1.3). Such a job would be a study job after the
   opening that is not in the record, which lcd_read.py fails. It refuses too when squeue fails or prints a line it
   cannot read. The ids of the queued jobs of this mode's name are kept, so that a job submitted by an sbatch that times
   out can be found afterwards.
   Draft 10 (round 7 C's MF3): it refuses too while a job that RECORD.jsonl records for the same method, seed and part
   is still in the queue (pending or running), so the jobs of one part never run at once; lcd_read.py fails a run
   whose jobs did (from the export's Start and End). For the hashes job (seed "-", part run) that is any recorded
   hashes job, before or after. A record that cannot be read is refused.
3. Runs sbatch --parsable --no-requeue --job-name=NAME --export=LCD_SEED=SEED,LCD_OUT=OUT,PYTHON=<the locked interpreter> SBATCH_ARGS... in the
   folder it is run from, and reads the job id (the text before any ";"). If sbatch fails, nothing is recorded and it
   exits 1. If sbatch times out, squeue is asked again: exactly one new job of that name is taken as this submission;
   none, or several, or squeue failing, leaves nothing recorded, and it exits 3 with the --hand line to run once the
   job is found in squeue or sacct.
4. Runs scontrol show job ID and takes TresPerNode and Features from it ("" for either when absent or "(null)").
5. Appends one JSON line to RECORD.jsonl and syncs it to disk: {"job", "method", "seed", "part", "out", "tres",
   "features", "sbatch", "script_sha256", "recorded"}, recorded being the time now in US Eastern with its offset.
   lcd_read.py requires it within 10 minutes of the job's Submit in the export, takes the constraint from the sbatch
   line, and requires Features to be that constraint (or "").
   - If scontrol fails or times out, the job exists and must be recorded, so the line is still written, with tres and
     features "" (lcd_read.py then counts the job toward validity but not toward costs, since its GPU type is not the
     named one); it exits 1 and says so, and the operator notes the job in the run log.
   - If the line cannot be written (an OSError), the job exists unrecorded: it prints the --hand line and exits 3.
   The record is committed after each submission (section 7.4); lcd_read.py requires its committed history to only
   append.

A part cut off by its time limit (TIMEOUT) is submitted again with the same arguments once the cut job has left the
queue: the job continues in the same folder (section 6; draft 9, FACTS9.md section 3; draft 10, FACTS10.md section 4).
Its record is one more line, like any rerun.

Run it on the login node, from the code folder named at the lock (or in a job outside the study: not named
evidence-..., WorkDir outside /scratch/<user>/evid): it calls squeue, sbatch and scontrol only.

--hand writes a dated hand entry for a job that was submitted and not recorded (round 5 A's M2): the same line with
tres and features "", the sbatch line as SBATCH_ARGS give it, the script's SHA-256, recorded the time now, and "hand":
WHY. It submits nothing and asks squeue nothing. The same arguments, environment and script are checked as for a
submission. lcd_read.py lists every hand entry, counts its job as an attempt like any other, does not hold it to the
10 minutes, and takes no GPU type from it, so its seed leaves the costs.

--rehearse (round 5 A's M3; FACTS7.md section 3) is the submission path's rehearsal before the lock: SEED is one of the
rehearsal's seeds, 900 to 999 (never section 3's; "-" for rescore and hashes, which drafts 9 and 10 rehearse too),
METHOD one of section 3's, rescore or hashes, the script jobs/reh_<METHOD>_<PART>.sbatch, and the job is named
evidence-reh-sub. Its record is the rehearsal's own, which lcd_read.py --rehearse reconciles with a real export.

Exit status: 0 recorded with its GPU type (a hand entry: written); 1 sbatch failed (nothing submitted, nothing
recorded), scontrol failed (recorded with tres and features ""), or a hand entry could not be written; 2 refused (bad
arguments, environment or script, a study job in the queue, a job of the same part still queued, the record or squeue
unreadable; nothing submitted or written); 3 a job was, or may have been, submitted and nothing was recorded: find it
with squeue or sacct and run the --hand line printed.
Uses the standard library and lcd_read.py's fixed values (lcd_read.py imports numpy).
"""
import getpass
import glob
import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lcd_c  # noqa: E402
import lcd_read  # noqa: E402

FORBIDDEN = ("-J", "--job-name", "--parsable", "-a", "--array", "--requeue", "--no-requeue", "--export", "--wrap",
             "-D", "--chdir", "--time-min")  # --time-min would let the scheduler shorten the fixed limit
# In a script's #SBATCH lines (the command line's name wins there, so -J is allowed; the command line sets the rest).
SCRIPT_FORBIDDEN = ("-a", "--array", "--requeue", "-C", "--constraint", "--export", "-D", "--chdir", "-p",
                    "--partition", "-t", "--time")
TIMEOUT = 120  # seconds for each sbatch, squeue or scontrol call
SQUEUE_FORMAT = "%i|%j|%T|%Z"  # job id, name, state, WorkDir
# Section 6's list of written files, the last line of every held-out script (draft 8; FACTS8.md 1.6). Run in the
# output's folder; lcd_read.written_list() reads sha256sum's layout and normalizes find's "./" away.
WRITTEN_STEP = ('cd "$(dirname "$LCD_OUT")" && sha256sum "$(basename "$LCD_OUT")" '
                '> "$(basename "$LCD_OUT").written_by_${SLURM_JOB_ID}.sha256"')
WRITTEN_FOLDER = ('cd "$LCD_OUT" && find . -type f ! -name \'written_by_*\' -print0 | sort -z '
                  '| xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"')
USAGE = ("usage: python lcd_submit.py [--rehearse] RECORD.jsonl METHOD SEED PART OUT -- SBATCH_ARGS... SCRIPT\n"
         "       python lcd_submit.py [--rehearse] --hand RECORD.jsonl JOB METHOD SEED PART OUT WHY -- "
         "SBATCH_ARGS... SCRIPT")


def written_line(part):
    """The written_by line a script for this part must end with: a step writes one file, a run or a measuring run a
    folder (lcd_read.written_path())."""
    return WRITTEN_STEP if part == "step" else WRITTEN_FOLDER


def scontrol_field(text, key):
    """A field of scontrol show job's output ("" if absent, empty or "(null)")."""
    m = re.search(rf"(?:^|\s){key}=(\S*)", text or "")
    v = m.group(1) if m else ""
    return "" if v == "(null)" else v


def tres_of(text):
    """TresPerNode in scontrol's output (gres/gpu:a100:1)."""
    return scontrol_field(text, "TresPerNode")


def features_of(text):
    """Features in scontrol's output (a100@80g; draft 8, FACTS8.md section 2)."""
    return scontrol_field(text, "Features")


def forbidden(a, names=FORBIDDEN):
    """Whether one sbatch option sets something this script fixes (names: the options refused). A short option is
    refused alone or with its value attached (-Jx, -a0-3, -Cx); a long one alone or with =value."""
    if a.split("=")[0] in names:
        return True
    return not a.startswith("--") and any(a.startswith(n) for n in names if len(n) == 2)


def constraint_opts(args):
    """The arguments that give a constraint: --constraint..., or -C... (-C alone takes the next argument)."""
    return [a for a in args if a.startswith("--constraint") or (a.startswith("-C") and not a.startswith("--"))]


def option_values(args, short, long):
    """The values an option takes in args, in every spelling sbatch reads: --long=V, --long V, -s V and -sV (draft 9)."""
    vals = []
    for k, a in enumerate(args):
        if a.startswith(long + "="):
            vals.append(a.split("=", 1)[1])
        elif a in (long, short) and k + 1 < len(args):
            vals.append(args[k + 1])
        elif a.startswith(short) and len(a) > 2 and not a.startswith("--"):
            vals.append(a[2:])
    return vals


def script_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        raise ValueError(f"the script {path} cannot be read")


def script_sha(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        raise ValueError(f"the script {path} cannot be read")


def script_options(text):
    """The options in a batch script's #SBATCH lines."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#SBATCH"):
            out += s[len("#SBATCH"):].split()
    return out


def check_script(path, part):
    """The batch script: no #SBATCH line that splits, requeues, constrains, re-exports, moves or times the job, and
    its last non-blank line section 6's written_by line for this part's output (FACTS8.md 1.6). Raises ValueError."""
    text = script_text(path)
    bad = [o for o in script_options(text) if forbidden(o, SCRIPT_FORBIDDEN)]
    if bad:
        raise ValueError(f"the script {path} sets {', '.join(bad)} in an #SBATCH line: one job, never requeued, its "
                         "constraint, environment, folder, partition and time given on the command line")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    want = written_line(part)
    if not lines or lines[-1] != want:
        kind = "one-file (step)" if part == "step" else "folder (run or measuring run)"
        raise ValueError(f"the script {path} does not end with section 6's written_by line for a {kind} output; its "
                         f"last line must be:\n  {want}")


def script_name(method, part, rehearse=False):
    """The one script a method's part may be submitted with (draft 9, round 6 C's M1)."""
    return f"jobs/{'reh_' if rehearse else ''}{method}_{part}.sbatch"


def check_env(env):
    """The environment sbatch sees (draft 9, round 6 C's S5 and N2). Draft 11 (round 8 K's must-fix): the job is given only LCD_SEED, LCD_OUT and PYTHON (no ALL), so nothing else of the submitting shell reaches it; each script also sets PATH and LC_ALL itself. Raises ValueError."""
    if env.get("PYTHON") != lcd_read.PYTHON_PATH:
        raise ValueError(f"PYTHON is {env.get('PYTHON')!r}, not the locked interpreter {lcd_read.PYTHON_PATH} (section "
                         "7.4; every job script also checks its SHA-256 and its environment's)")
    sb = sorted(k for k in env if k.startswith("SBATCH_"))
    if sb:
        raise ValueError(f"{', '.join(sb)} set: sbatch would take it over the script's #SBATCH lines; unset it")
    run = sorted(k for k in ("BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT") if env.get(k))
    if run:  # draft 11 (round 8 K's must-fix): the job is not given them, and the submitting shell may not hold them
        raise ValueError(f"{', '.join(run)} set: a variable that runs or loads code in a shell or process may not be "
                         "set where lcd_submit.py runs (draft 11; the job is given only LCD_SEED, LCD_OUT and PYTHON)")
    py = sorted(k for k in env if k.startswith("PYTHON") and k not in ("PYTHON", "PYTHONPATH"))
    if py:
        raise ValueError(f"{', '.join(py)} set: the job would pass it to the locked interpreter; unset it")


def check_args(method, seed, part, out, sbatch_args, rehearse=False, cwd=None, env=None, locked=None):
    """Section 3's method, seed and part (a rehearsal seed with rehearse); an absolute output path; the environment;
    no option, on the command line or in the script's #SBATCH lines, that names, requeues, splits, re-exports, moves or
    reformats the job; the fixed partition and time; the GPU's constraint; the script last, jobs/<method>_<part>.sbatch
    in the folder cwd (the locked code folder, once filled), its SHA-256 the locked one (once filled; not in a
    rehearsal: REH_SCRIPTS', draft 10), ending with its written_by line; draft 10: SBATCH_ARGS exactly the partition,
    the part's time limit, the constraint for a GPU method, and the script (round 7 C's MF5). locked: {"scripts",
    "code_dir", "reh_scripts", "reh_code_dir"} (lcd_read's by default; a key left out reads as PENDING, or {} for the
    scripts). Returns (the seed as recorded: an int, or None for rescoring and the hashes job; the script's SHA-256).
    Raises ValueError."""
    cwd = cwd or os.getcwd()
    env = os.environ if env is None else env
    locked = locked or {"scripts": lcd_read.SCRIPTS, "code_dir": lcd_read.CODE_DIR,
                        "reh_scripts": lcd_read.REH_SCRIPTS, "reh_code_dir": lcd_read.REH_CODE_DIR}
    if method in lcd_read.CPU_METHODS:
        if seed != "-" or part != "run":
            raise ValueError(f'{method} takes SEED "-" and PART run')
        s = None
    else:
        if method not in lcd_read.PARTS:
            raise ValueError(f"unknown method {method!r}; section 3's are {', '.join(lcd_read.PARTS)}, and rescore and "
                             "hashes")
        if not re.fullmatch(r"\d+", seed or ""):
            raise ValueError(f"seed {seed!r} is not a whole number")
        s = int(seed)
        lo, hi = lcd_read.REH_SEED_RANGE
        if rehearse:
            if not lo <= s <= hi:
                raise ValueError(f"seed {seed!r} is not a rehearsal seed ({lo} to {hi}; section 3's seeds are never "
                                 "rehearsed)")
        elif s not in lcd_read.SEEDS[method]:
            raise ValueError(f"seed {seed!r} is not one of {method}'s seeds "
                             f"{', '.join(map(str, lcd_read.SEEDS[method]))}")
        if part not in lcd_read.PARTS[method]:
            raise ValueError(f"part {part!r} is not one of {method}'s parts {', '.join(lcd_read.PARTS[method])}")
    if not out:
        raise ValueError("no output path")
    if not posixpath.isabs(out):
        raise ValueError(f"the output path {out!r} is not absolute (the job is given it in --export, and lcd_read.py "
                         "resolves the config's paths against the config's folder)")
    if re.search(r"[,\s]", out):
        raise ValueError(f"the output path {out!r} holds a comma or whitespace (it is passed in --export)")
    check_env(env)
    if not sbatch_args:
        raise ValueError("no sbatch arguments after --")
    for a in sbatch_args:
        if forbidden(a):
            raise ValueError(f"{a!r}: the job's name, --parsable, requeueing, arrays, --export, --wrap, the working "
                             "folder and --time-min are set here or not at all, not in SBATCH_ARGS")
    gpu = method not in lcd_read.CPU_METHODS
    want_p = lcd_read.GPU_PARTITION if gpu else lcd_read.CPU_PARTITION
    key = f"{method}_{part}"
    allowed_t = [lcd_read.LIMITS[key]] + ([lcd_read.REH_TIME] if rehearse and gpu else [])
    parts = option_values(sbatch_args, "-p", "--partition")
    if parts != [want_p]:
        raise ValueError(f"the partition is fixed (section 6): SBATCH_ARGS give it once, as {want_p}"
                         + (f"; they give {', '.join(parts)}" if parts else "; they give none"))
    times = option_values(sbatch_args, "-t", "--time")
    if len(times) != 1 or times[0] not in allowed_t or f"--time={times[0]}" not in sbatch_args:
        raise ValueError(f"the time limit is fixed for each part (section 6; draft 10): SBATCH_ARGS give it once, "
                         f"exactly as --time={lcd_read.LIMITS[key]} for {key}"
                         + (f" (or --time={lcd_read.REH_TIME}, the continuation rehearsal's)" if len(allowed_t) > 1
                            else "")
                         + (f"; they give {', '.join(times)}" if times else "; they give none"))
    cons = constraint_opts(sbatch_args)
    if gpu:
        want = f"--constraint={lcd_read.GPU_CONSTRAINT}"
        if cons != [want]:
            raise ValueError(f"the GPU is an A100 80 GB (section 3): SBATCH_ARGS give the constraint once, exactly as "
                             f"{want}" + (f"; they give {' '.join(cons)}" if cons else "; they give none"))
    elif cons:
        raise ValueError(f"{method} is a CPU job and carries no constraint; got {' '.join(cons)}")
    script = sbatch_args[-1]
    name = script_name(method, part, rehearse)
    if script != name:
        raise ValueError(f"the batch script must be the last of SBATCH_ARGS and be exactly {name} (draft 9: each part "
                         f"runs its one locked script, from the code folder); got {script!r}")
    exact = (["-p", want_p, f"--time={times[0]}"] + ([f"--constraint={lcd_read.GPU_CONSTRAINT}"] if gpu else [])
             + [name])
    if list(sbatch_args) != exact:
        extra = [a for a in sbatch_args if a not in exact]
        raise ValueError("SBATCH_ARGS are exactly " + " ".join(exact) + " (draft 10, round 7 C's MF5: the job's "
                         "resources come from the locked script's #SBATCH lines alone); "
                         + (f"they also give {' '.join(extra)}" if extra else "they give these in another spelling or "
                            "order"))
    path = os.path.join(cwd, script)
    if not os.path.isfile(path):
        raise ValueError(f"the batch script {name} does not exist in {cwd}")
    check_script(path, part)
    digest = script_sha(path)
    code = locked.get("reh_code_dir" if rehearse else "code_dir", "PENDING")
    if code != "PENDING" and lcd_read.user_path(cwd) != code:
        raise ValueError(f"this is run from {cwd}, not the {'rehearsal' if rehearse else 'locked'} code folder {code} "
                         "(the job runs where sbatch is run)")
    want_sha = locked.get("reh_scripts" if rehearse else "scripts", {}).get(key, "PENDING")
    if rehearse and want_sha == "PENDING":
        raise ValueError(f"lcd_read.REH_SCRIPTS['{key}'] reads PENDING: section 7.1 fills it with {name}'s SHA-256 "
                         "before the rehearsal's first submission (draft 10, round 7 C's S7)")
    if want_sha != "PENDING" and digest != want_sha:
        raise ValueError(f"{name}'s SHA-256 is {digest}, not the {'rehearsal' if rehearse else 'locked'} {want_sha} "
                         f"({'lcd_read.REH_SCRIPTS' if rehearse else 'section 7.4'})")
    return s, digest


def recorded(path):
    """The submission record's lines ([] when the file does not exist yet), or None when a line is not a JSON object
    (draft 10)."""
    try:
        with open(path) as f:
            lines = [x for x in f.read().splitlines() if x.strip()]
    except FileNotFoundError:
        return []
    except OSError:
        return None
    try:
        recs = [json.loads(x) for x in lines]
    except ValueError:
        return None
    return recs if all(isinstance(r, dict) for r in recs) else None


def queued_same(recs, method, seed, part, q):
    """The queued jobs (squeue's lines) that the record holds for this method, seed and part (draft 10, round 7 C's
    MF3: one job a part at a time)."""
    mine = {str(r.get("job")) for r in recs if r.get("method") == method and r.get("seed") == seed
            and r.get("part") == part}
    return [r for r in q if lcd_read.base_id(r["job"]) in mine]


def record(job, method, seed, part, out, tres, features, sbatch_line, script_sha256, recorded):
    """One line of the submission record, as lcd_read.submissions() reads it."""
    return {"job": job, "method": method, "seed": seed, "part": part, "out": out, "tres": tres, "features": features,
            "sbatch": sbatch_line, "script_sha256": script_sha256, "recorded": recorded}


def append(path, rec):
    """Appends one JSON line and syncs it to disk before returning."""
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sbatch_cmd(name, seed, out, sbatch_args):
    return (["sbatch", "--parsable", "--no-requeue", f"--job-name={name}", f"--export=LCD_SEED={seed},LCD_OUT={out},PYTHON={lcd_read.PYTHON_PATH}"]
            + list(sbatch_args))


def squeue_cmd():
    return ["squeue", "-h", "-u", getpass.getuser(), "-o", SQUEUE_FORMAT]


def queue(run):
    """This user's queue: [{"job", "name", "state", "workdir"}], or None if squeue fails or prints a line that is not
    four fields with a scheduler job id."""
    try:
        r = run(squeue_cmd(), capture_output=True, text=True, timeout=TIMEOUT)
    except (OSError, subprocess.SubprocessError, KeyError):
        return None
    if r.returncode != 0:
        return None
    out = []
    for x in (r.stdout or "").splitlines():
        if not x.strip():
            continue
        f = x.strip().split("|")
        if len(f) != 4 or re.fullmatch(lcd_read.JOB_ID, f[0]) is None:
            return None
        out.append({"job": f[0], "name": f[1], "state": f[2], "workdir": f[3]})
    return out


def blocking(q, name):
    """The queued study jobs that bar a submission: study jobs (lcd_read.study_job()) not of this mode's name and not
    of the held arrays (FACTS8.md 1.3)."""
    return [r for r in q if lcd_read.study_job(r) and r["name"] != name
            and lcd_read.base_id(r["job"]) not in lcd_read.HELD_ARRAYS]


def hand_line(rehearse, path, job, method, seed, part, out, why, sbatch_args):
    """The command that writes the hand entry for a job submitted and not recorded."""
    return shlex.join(["python", "lcd_submit.py"] + (["--rehearse"] if rehearse else [])
                      + ["--hand", path, job, method, seed, part, out, why, "--"] + list(sbatch_args))


def completed_lists(out, part):
    """Draft 12 (the final check's M3): the lists of written files already in (a run or measuring run) or beside (a
    step) the part's output. Only a job that reached its script's last line writes one, so a part that has one has
    completed: another job of it would void the run (one completed job a part, the last; section 6)."""
    # round 10 K: the path normalized first (a trailing slash, "//" or "/./" names the same output to the reader) and
    # taken literally in the pattern
    base = glob.escape(posixpath.normpath(out))
    pat = base + ".written_by_*.sha256" if part == "step" else posixpath.join(base, "written_by_*.sha256")
    return sorted(glob.glob(pat))


def main(argv, run=subprocess.run, now=lcd_c.now_et, env=None, cwd=None, locked=None):
    """argv: [--rehearse] [--hand] RECORD ... -- SBATCH_ARGS... SCRIPT (without the program name). run, now, env (the
    environment), cwd (the folder sbatch runs in) and locked ({"scripts", "code_dir", "reh_scripts", "reh_code_dir"})
    are replaced in test_reader.py. Returns the exit status."""
    flags = set()
    while argv and argv[0] in ("--rehearse", "--hand"):
        flags.add(argv[0])
        argv = argv[1:]
    hand, rehearse = "--hand" in flags, "--rehearse" in flags
    npos = 7 if hand else 5
    if "--" not in argv or argv.index("--") != npos:
        print(USAGE, file=sys.stderr)
        return 2
    if hand:
        path, job, method, seed, part, out, why = argv[:7]
    else:
        path, method, seed, part, out = argv[:5]
        job, why = None, None
    sb = argv[npos + 1:]
    name = lcd_read.REH_SUB_NAME if rehearse else lcd_read.HELD_NAME
    cwd = cwd or os.getcwd()
    try:
        s, digest = check_args(method, seed, part, out, sb, rehearse, cwd, env, locked)
        if hand:
            if not re.fullmatch(r"\d+", job):
                raise ValueError(f"job id {job!r} is not a number")
            if not why.strip():
                raise ValueError("a hand entry says why it is written by hand")
    except ValueError as e:
        print(f"refused: {e}. Nothing submitted or written.", file=sys.stderr)
        return 2
    cmd = sbatch_cmd(name, seed, out, sb)
    line = shlex.join(cmd)
    if hand:
        rec = record(job, method, s, part, out, "", "", line, digest, now())
        rec["hand"] = why
        try:
            append(path, rec)
        except OSError as e:
            print(f"the hand entry could not be written to {path} ({e}); its line: {json.dumps(rec)}", file=sys.stderr)
            return 1
        print(f"hand entry for job {job} written to {path}: {method} seed {seed} part {part} -> {out}. It counts as an "
              "attempt; its GPU type is not taken from it, so its seed leaves the costs. Commit the record now.")
        return 0

    def unrecorded(job_id, what):
        print(f"{what}. Nothing was recorded. Find the job with squeue or sacct (job name {name}); if it exists, "
              f"record it with:\n  {hand_line(rehearse, path, job_id, method, seed, part, out, what, sb)}",
              file=sys.stderr)
        return 3

    q = queue(run)
    if q is None:
        print("refused: squeue failed or printed a line that is not id|name|state|WorkDir, so the queue cannot be "
              "checked for study jobs. Nothing submitted or written.", file=sys.stderr)
        return 2
    bar = blocking(q, name)
    if bar:
        print("refused: the queue holds study jobs other than this mode's (" + name + ") and the held arrays ("
              + ", ".join(lcd_read.HELD_ARRAYS) + "); each would be a study job after the opening that is not in the "
              "record (section 7.1: every pre-lock study job is in a final state before the first submission; run "
              "readings under a name outside evidence- and outside /scratch/<user>/evid):\n"
              + "\n".join(f"  {r['job']} {r['name']} {r['state']} {r['workdir'] or '(no WorkDir)'}" for r in bar)
              + "\nNothing submitted or written.", file=sys.stderr)
        return 2
    recs = recorded(path)
    if recs is None:
        print(f"refused: the submission record {path} cannot be read as one JSON object a line, so it cannot be "
              "checked for a queued job of this part. Nothing submitted or written.", file=sys.stderr)
        return 2
    same = queued_same(recs, method, s, part, q)
    if same:
        print(f"refused: the record's job(s) for {method} seed {seed} part {part} are still in the queue: "
              + ", ".join(f"{r['job']} {r['state']}" for r in same) + ". One job a part at a time (section 6; draft "
              "10): submit the next only after it has left the queue (a TIMEOUT continues then). Nothing submitted "
              "or written.", file=sys.stderr)
        return 2
    done_lists = completed_lists(out, part)
    if done_lists:
        print(f"refused: {method} seed {seed} part {part} has completed: its output already holds the list of written "
              f"files {', '.join(done_lists)}, which only a job that reached its last line writes. Another job would "
              "void the run (one completed job a part, the last; section 6). Nothing submitted or written.",
              file=sys.stderr)
        return 2
    before = {r["job"] for r in q if r["name"] == name}
    try:
        r = run(cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=cwd)
    except subprocess.TimeoutExpired:
        r = None
    except OSError as e:
        print(f"sbatch could not be run ({e}). Nothing submitted, nothing recorded.", file=sys.stderr)
        return 1
    if r is None:
        q2 = queue(run)
        if q2 is None:
            return unrecorded("JOB", f"sbatch timed out after {TIMEOUT} s, and squeue could not list the queue")
        new = sorted({x["job"] for x in q2 if x["name"] == name} - before)
        if len(new) != 1:
            return unrecorded("JOB", f"sbatch timed out after {TIMEOUT} s, and squeue shows {len(new)} new jobs "
                                     f"named {name}" + (f" ({', '.join(new)})" if new else ""))
        job = new[0]
        print(f"sbatch timed out after {TIMEOUT} s; squeue shows one new job named {name}, {job}, taken as this "
              "submission.", file=sys.stderr)
    else:
        job = (r.stdout or "").strip().split(";")[0]
        if r.returncode != 0 or not re.fullmatch(r"\d+", job):
            print(f"sbatch failed (exit {r.returncode}): {(r.stderr or r.stdout or '').strip()}. Nothing recorded.",
                  file=sys.stderr)
            return 1
    try:
        sc = run(["scontrol", "show", "job", job], capture_output=True, text=True, timeout=TIMEOUT)
        ok = sc.returncode == 0
        tres = tres_of(sc.stdout) if ok else ""
        feats = features_of(sc.stdout) if ok else ""
        why_not = f"exit {sc.returncode}"
    except (OSError, subprocess.SubprocessError) as e:
        ok, tres, feats, why_not = False, "", "", type(e).__name__
    rec = record(job, method, s, part, out, tres, feats, line, digest, now())
    try:
        append(path, rec)
    except OSError as e:
        return unrecorded(job, f"job {job} was submitted, but its record could not be written to {path} ({e})")
    if not ok:
        print(f"job {job} submitted and recorded, but scontrol failed ({why_not}): its GPU type is recorded as \"\", so "
              "its minutes leave the costs. Note it in the run log.", file=sys.stderr)
        return 1
    print(f"job {job} recorded in {path}: {method} seed {seed} part {part} -> {out}; TresPerNode {tres or '(none)'}, "
          f"Features {feats or '(none)'}; script {sb[-1]} sha256 {digest}. Commit the record now.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
