"""make_synthetic.py: synthetic input sets for lcd_read.py in the real layouts (FORMATS.txt; FACTS section 1), with
answers known by construction; a synthetic format rehearsal (write_rehearsal); and base-rate files in numeric.py's
rates layout for lcd_dedup.py (write_rates). test_reader.py builds every case with these. Run alone, it writes one set
with a planted signal, for trying the reader by hand.

usage: python make_synthetic.py OUTDIR

The real layouts written here:
- look-layout files (the look, the shuffled look, the random direction, 64 more replies, T = .5, T = .7) carry
  numeric.py's made_with at code 30d4394: measured, rate, like, split, random, heat, n, seed, max_new. "split" is the
  SHA-256 of the split the runs read (here split_lcd_held_kept.json); the --at 0 files carry the same keys, with
  measured null here (the reader checks only their keys there);
- each measuring run holds noise_sums.pt (here a few synthetic bytes), whose SHA-256 the look records as measured;
- reference-shift files are refshift_v4.py's: {"ids", "made_with": {measured, rate, like, reference}, "at 0", ...,
  "at 16"}, reference being lcd_ref.json's SHA-256;
- greedy evaluation files carry, for each probe, right, answered and reply (the outcome's answered share at H is
  reported from answered; draft 8, FACTS8.md section 3);
- jobs: the submission record lcd_submit.py appends to (one JSON line a job: job, method, seed, part, out, tres,
  features, sbatch, script_sha256, recorded; a hand entry adds hand) and a scheduler export in sacct's layout as
  section 7.6's command takes it in draft 10 (JobID|JobName|State|Submit|Start|End|Elapsed|AllocTRES|WorkDir|NodeList|
  ExitCode|Timelimit, with .batch and .extern rows, whose Timelimit is empty; times in US Eastern local time; WorkDir
  anonymized to /scratch/USER/...; NodeList "None assigned" for a job that has not run; Start is Submit, so a job runs
  from its submit time for its minutes). Held-out jobs are named evidence-lcd-held, have numeric ids from 12720001,
  run in the locked code folder (WORKDIR, which the sets lock as CODE_DIR) on synnode1 (NODES stands in for d1028 and
  d1029); a CPU rescoring job (method rescore, writing to rescored/, on syncpu1) follows them, submitted at RESCORE_AT
  or an hour after the last run job ends, whichever is later. A GPU job's record is draft 10's: TresPerNode
  gres/gpu:syngpu:1, Features syngpu@80g, an sbatch line as lcd_submit.py builds it, with
  --export=ALL,LCD_SEED=...,LCD_OUT=..., -p gpu --time=<its part's limit, LIMITS> and --constraint=syngpu@80g before
  the job script jobs/<method>_<part>.sbatch (CONSTRAINT stands in for a100@80g as GPU stands in for a100), and the
  script's SHA-256 (SCRIPT_SHA, a stand-in for each locked script, which the sets lock as SCRIPTS). The CPU jobs'
  lines have -p short --time=1-00:00:00 and no constraint. Each job's Timelimit in the export is its part's limit.
  Draft 10 (FACTS10.md section 3): the two full content hashes jobs (method hashes, CPU, on syncpu1): 12720000, ended
  an hour before the first other recorded job is submitted, writing hashes_before/hashes.txt, and one submitted half
  an hour after every other recorded job has ended, writing hashes_after/hashes.txt; each file holds SYN_HASHES, which
  the sets lock as HASHES. The rescoring job's rescore_agreement.json lies in its own folder (rescored/), with
  made_with (its lcd_rescore SYN_RESCORE, which the sets lock as RESCORE_SHA) and not_done [].
  The export also holds what a real one would (round 5; FACTS7.md section 2): the base-rate job and both checks, in
  their jobs_prelock.json states; this study's two jobs held on purpose, the arrays evidence-chq (12631591_[0-49]) and
  evidence-w2s (12631583_[0-9]), PENDING since 12-10 and listed in jobs_prelock.json; and another project's job after
  the lock (12720900, mistill-eval, run outside the study's folder), which the reader lists and does not read;
- each completed job's list of the files it wrote (written_by_<job>.sha256 in a folder output, <file>.written_by_<job>
  .sha256 beside a one-file output; sha256sum's layout), written after every run file and before the manifest; the
  rescoring and hashes jobs' lists too (draft 10: the reader checks the agreement file and hashes.txt against them).
A set also holds the held split and its kept restriction, dedup_lcd.json, lcd_ref.json, the development checks and
the addendum (lcd_c.build), the export taken at the lock (sacct_lock.txt), the spec --prelock reads
(prelock_spec.json) and jobs_prelock.json in build_prelock()'s form, written here by hand (draft 9: the reader
rebuilds it and requires equality), the lock bundle (lcd_lock.json) and the timestamp record, three seeds of every
method, a rescoring record, the two hashes files, the config and the manifest.
Scores are set by "levels": for each analysed probe, how many of its 64 replies pass (a look's 64 are spread over
marks 2, 4, 8 and 16; the end-only short run's are its 16 at update 16 plus 48 more). Analysed probes come
positives first, then negatives. Excluded probes (passed at update 0 in two outcome seeds) precede them; removed
probes (deduplication) come first and appear in no run.
Minutes are synthetic, not estimates. Every loop over the tamper set is order-free or sorted, so outputs repeat byte
for byte.
"""
import datetime
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lcd_c  # noqa: E402

MARKS = (2, 4, 8, 16)
SEEDS = {"outcome": (41, 42, 43), "look": (21, 22, 23), "shuffled": (21, 22, 23), "short": (51, 52, 53),
         "random": (31, 32, 33), "more64": (61, 62, 63), "heat05": (64, 65, 66), "heat07": (67, 68, 69),
         "llama": (44, 45, 46), "whole": (71, 72, 73), "refshift": (21, 22, 23)}
GPU = "syngpu"  # the synthetic GPU type, as TresPerNode would name it (gres/gpu:syngpu:1)
CONSTRAINT = "syngpu@80g"  # the synthetic --constraint (draft 8; the real one is a100@80g), as Features shows it too
LOCK, POSTED, RUN_AT = "2026-12-19T12:00:00-05:00", "2026-12-19T18:00:00-05:00", "2026-12-20T09:00:00-05:00"
EARLIER, LATER = "2026-12-20T08:00:00-05:00", "2026-12-20T12:00:00-05:00"  # around RUN_AT, after the timestamp
HAND_AT = "2026-12-20T15:00:00-05:00"  # when a synthetic hand entry is written
RESCORE_AT = "2026-12-20T15:00:00-05:00"  # draft 10: the rescoring job's earliest submit (the last default run job,
#                                           a Llama run, ends at 14:00)
WRITTEN = "2026-12-19T13:00:00-05:00"  # the addendum's time, fixed so that outputs repeat byte for byte
MINUTES = {"outcome": {"run": 120.0}, "whole": {"run": 270.0}, "llama": {"run": 300.0}, "short": {"run": 280.0},
           "look": {"measure": 20.0, "step": 150.0}, "shuffled": {"measure": 20.0, "step": 150.0},
           "random": {"step": 150.0}, "more64": {"step": 150.0}, "heat05": {"step": 150.0},
           "heat07": {"step": 150.0}, "refshift": {"step": 7.0}}
# Draft 10 (FACTS10.md section 4): each part's time limit, as lcd_read.LIMITS gives it (an independent copy, so the
# tests compare the two), and the continuation rehearsal's limit
LIMITS = {"outcome_run": "05:00:00", "whole_run": "08:00:00", "llama_run": "08:00:00", "short_run": "08:00:00",
          "look_measure": "02:00:00", "look_step": "08:00:00", "shuffled_measure": "02:00:00",
          "shuffled_step": "08:00:00", "random_step": "08:00:00", "more64_step": "08:00:00", "heat05_step": "08:00:00",
          "heat07_step": "08:00:00", "refshift_step": "01:00:00", "rescore_run": "1-00:00:00",
          "hashes_run": "1-00:00:00"}
REH_TIME = "00:10:00"
QWEN, LLAMA, LIKE = lcd_c.QWEN, lcd_c.LLAMA, 5e-5
RATE = 6.165332536265254  # a made_with rate (FORMATS.txt's example)
MEASURED_FILE = "noise_sums.pt"
COVERAGE = 0.930  # a synthetic value for the printed flag; the real one is fixed at the lock from section 7.1
BASE_JOB = "12711767"
CHECK_JOBS = {"100": ("12714432", 118.0), "200": ("12716272", 236.0)}
REH_JOBS = ("12719041", "12719042", "12719043")  # the rehearsal's jobs submitted by hand (FACTS7.md section 3)
REH_SUB_JOB = "12719050"  # the rehearsal's whole run, its first job (cut off at REH_TIME in draft 10's rehearsal)
REH_CONT_JOB = "12719051"  # draft 10: its continuation, submitted once the first job has left the queue
REH_RESCORE_JOB = "12719052"  # the rehearsal's rescoring job (draft 9; its id moves up one in draft 10)
REH_HASHES_JOB = "12719053"  # draft 10: the rehearsal's full content hashes job
HELD_ARRAYS = (("12631591", "12631591_[0-49]", "evidence-chq", "2026-12-10T09:00:00-05:00"),
               ("12631583", "12631583_[0-9]", "evidence-w2s", "2026-12-10T08:55:00-05:00"))  # held, never run
JOB0 = 12720001
# Amendment 4.1 (Sun 2026-12-20): a second record and export for the rival parts run on the Lambda box
LAMBDA_MOVED = ("more64", "heat05", "heat07", "short")
LAM_NODE = "lamnode1"   # stands in for lam1, as synnode1 stands in for d1028
LAM_JOB0 = 90000001     # the box's first job id (FirstJobId)
AMEND_AT = "2026-12-20T07:00:00-05:00"  # when the synthetic amendment 4.1 is fixed
# Amendment 4.2 (Mon 2026-12-21): Llama's and the whole run's parts move to the box too
LAMBDA42_MOVED = ("llama", "whole")
AMEND42_AT = "2026-12-20T09:15:00-05:00"   # when the synthetic amendment 4.2 is fixed
LAM42_RUN_AT = "2026-12-20T10:00:00-05:00"  # the moved Llama and whole jobs' Submit on the box
AMEND43_AT = "2026-12-20T12:00:00-05:00"   # when the synthetic amendment 4.3 is fixed
REFUSED_AT = "2026-12-20T09:10:00-05:00"    # a box hashes job the locked script refused (its OUT), FAILED at once
HASHES_BEFORE_JOB = "12720000"  # draft 10: the hashes job before the runs (submitted first, so its id is the lowest)
HELD_NAME = "evidence-lcd-held"
REH_SUB_NAME = "evidence-reh-sub"
WORKDIR = "/scratch/USER/evid/code/math-30d4394"  # the study's folder, anonymized as the export may be; the code
#                                                   folder the synthetic sets lock as CODE_DIR (draft 9)
OTHER_WORKDIR = "/scratch/USER/mistill/eval"      # another project's folder
# Draft 9: NodeList between WorkDir and ExitCode (section 7.6's command; round 6 C's S1); draft 10: Timelimit last
# (FACTS10.md section 4)
SACCT_HEADER = "JobID|JobName|State|Submit|Start|End|Elapsed|AllocTRES|WorkDir|NodeList|ExitCode|Timelimit"
NODES = ("synnode1", "synnode2")  # the synthetic nodes with the 80 GB feature (the real ones are d1028 and d1029)
NODE, CPU_NODE = "synnode1", "syncpu1"
# Draft 9 (round 6 C's M1): a stand-in SHA-256 for each locked job script, which the synthetic records carry and the
# synthetic sets lock as SCRIPTS; draft 10 adds jobs/hashes_run.sbatch
SCRIPT_NAMES = ("outcome_run", "whole_run", "llama_run", "short_run", "look_measure", "look_step", "shuffled_measure",
                "shuffled_step", "random_step", "more64_step", "heat05_step", "heat07_step", "refshift_step",
                "rescore_run", "hashes_run")
SCRIPT_SHA = {k: hashlib.sha256(f"synthetic script {k}".encode()).hexdigest() for k in SCRIPT_NAMES}
REH_SCRIPT_SHA = {k: hashlib.sha256(f"synthetic rehearsal script reh_{k}".encode()).hexdigest()
                  for k in ("whole_run", "rescore_run", "hashes_run")}
# Draft 10 (FACTS10.md section 3): what a full content hashes job records, in lcd_read.HASHES' order. SYN_HASHES are
# the synthetic sets' locked values; MEASURED are the three trees as measured on Explorer (the rehearsal's hashes job
# must find them; an independent copy of lcd_read.HASHES' first three)
HASH_NAMES = ("environment", "qwen", "llama", "code", "qwen_listing", "llama_listing")
SYN_HASHES = {k: hashlib.sha256(f"synthetic content hash {k}".encode()).hexdigest() for k in HASH_NAMES}
MEASURED = {"environment": "1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12",
            "qwen": "3ac04e184ae7b4d74d6c98718ca61d93563394474761c27f1de1760df085ac54",
            "llama": "c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f"}
# Amendment 4.3 (section 7.10): a synthetic environment's listing, sha256sum's lines; with ("lambda43",) the sets'
# locked environment value is its hash, and the box's hashes job after its runs lists two networkx bytecode caches more
SYN_ENV_FILES = ("./bin/python3.11", "./lib/python3.11/site-packages/networkx/__init__.py",
                 "./lib/python3.11/site-packages/networkx/convert.py",
                 "./lib/python3.11/site-packages/numpy/__pycache__/version.cpython-311.pyc",
                 "./lib/python3.11/site-packages/numpy/version.py", "./share/a name with spaces.txt")
SYN_ENV_EXTRA = ("./lib/python3.11/site-packages/networkx/__pycache__/__init__.cpython-311.pyc",
                 "./lib/python3.11/site-packages/networkx/__pycache__/convert.cpython-311.pyc")


def env_listing(paths, edit=None):
    """sha256sum's lines for paths, sorted (each file's synthetic content hash from its path; edit: {path: hash})."""
    return "".join(f"{(edit or {}).get(q) or hashlib.sha256(q.encode()).hexdigest()}  {q}\n"
                   for q in sorted(paths)).encode()


SYN_ENV43 = hashlib.sha256(env_listing(SYN_ENV_FILES)).hexdigest()
SYN_RESCORE = hashlib.sha256(b"synthetic lcd_rescore.py").hexdigest()  # the sets lock it as RESCORE_SHA (draft 10)
FIRST_SYN = "12631583"  # the first job of a synthetic set's jobs_prelock.json (evidence-w2s, 12-10 08:55)
FIRST_REAL = "12569521"  # lcd_read.FIRST_JOB, the study's first job: the synthetic rehearsal holds it (zero, 12-10)
ALLOC = "billing=116,cpu=16,gres/gpu=1,mem=96G,node=1"
N_TRAIN = 1758
ONE_FILE = ("random", "more64", "heat05", "heat07", "refshift")
REH_SEEDS = {"look": 901, "shuffled": 901, "random": 931, "more64": 961, "heat05": 964, "heat07": 967,
             "refshift": 901, "short": 951, "whole": 969, "llama": 944}


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def quarters(level):
    """level passing replies of 64, spread over four marks of 16."""
    return [level // 4 + (1 if k < level % 4 else 0) for k in range(4)]


def rec(c, n, answered=None):
    a = n if answered is None else answered
    return {"right": [1] * c + [0] * (n - c), "answered": [1] * a + [0] * (n - a), "tokens": [250] * n}


def greedy(d, unanswered=(), answered=True):
    """A greedy evaluation file: {id: {"right", "answered", "reply"}}. unanswered: ids whose reply is unanswered
    (answered 0); answered False leaves the key out (a file that cannot give the answered share)."""
    un = set(unanswered)
    if not answered:
        return {i: {"right": v, "reply": ""} for i, v in d.items()}
    return {i: {"right": v, "answered": 0 if i in un else 1, "reply": ""} for i, v in d.items()}


def train_cfg(model, s, steps, end=None):
    d = {"model": model, "seed": s, "lr": 5e-05, "steps": steps, "prompts": 16, "k": 8, "max_new": 1024,
         "shuffle_reward": False, "eval_at": list(range(0, steps + 1, 25))}
    if end:
        d["end_sample"] = end
    return d


def check_cfg(last):
    """Section 5's training check, as lcd_c.check_spec() requires it."""
    return {"model": QWEN, "seed": 1, "lr": 5e-05, "steps": last, "prompts": 16, "k": 8, "max_new": 1024,
            "shuffle_reward": False, "eval_at": list(range(0, last + 1, 25))}


def measure_cfg(s, shuffle, steps=16):
    return {"model": QWEN, "seed": s, "lr": 0.0, "steps": steps, "prompts": 16, "k": 8, "max_new": 1024,
            "shuffle_reward": shuffle}


def short_cfg(s, steps=16):
    return {"model": QWEN, "seed": s, "lr": 5e-05, "steps": steps, "prompts": 16, "k": 8, "max_new": 1024,
            "shuffle_reward": False, "sample_at": list(MARKS), "sample_n": 16, "end_sample": 48}


def steps_doc(train, s, n_up, extra=None):
    """steps.jsonl: n_up updates of 16 training problems each."""
    return [{"update": u, "problems": train[(16 * (u - 1) + s) % 1700:][:16], **(extra(u) if extra else {})}
            for u in range(1, n_up + 1)]


def made_with_doc(measured, split_sha, random, heat, n, s):
    """numeric.py's made_with at 30d4394 (FACTS section 1), in its key order."""
    return {"measured": measured, "rate": RATE, "like": LIKE, "split": split_sha, "random": random, "heat": heat,
            "n": n, "seed": s, "max_new": 1024}


def out_of(meth, s, part):
    """The output path a held-out job writes, as the config names it."""
    if meth in ("look", "shuffled"):
        if part == "measure":
            return f"measure_{s}" if meth == "look" else f"measure_shuf_{s}"
        return f"{meth}_{s}.json"
    if meth in ONE_FILE:
        return f"{meth}_{s}.json"
    return f"{meth}_{s}"


def elapsed(minutes):
    """sacct's Elapsed, HH:MM:SS."""
    sec = int(round(minutes * 60))
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def limit_minutes(x):
    """A time limit, [D-]HH:MM:SS, in minutes (draft 10)."""
    d, _, hms = x.rpartition("-")
    h, m, s = (int(v) for v in hms.split(":"))
    return (int(d) if d else 0) * 1440 + h * 60 + m + s / 60


def at(t):
    """A time with its -05:00 offset, as the record and this file write it."""
    return t.isoformat(timespec="seconds")


def end_of(j):
    """When a synthetic job ends: its submit time (its start; sacct_lines()) plus its minutes."""
    return datetime.datetime.fromisoformat(j["submitted"]) + datetime.timedelta(minutes=j["minutes"])


def sacct_lines(job, name, state, submitted, minutes, workdir=WORKDIR, node=NODE, timelimit="08:00:00"):
    """One job's rows in sacct's layout (a job row, then .batch and .extern once it has started). submitted carries
    a -05:00 offset; the export prints the local time without it. A job that has not started has Start Unknown and
    NodeList "None assigned" (draft 9). The job row ends with its Timelimit, the step rows with an empty one (draft
    10)."""
    sub = submitted[:19]
    ran = state != "PENDING"
    start = sub if ran else "Unknown"
    end = ((datetime.datetime.fromisoformat(submitted) + datetime.timedelta(minutes=minutes))
           .isoformat(timespec="seconds")[:19] if state not in ("PENDING", "RUNNING") else "Unknown")
    el = elapsed(minutes if ran else 0)
    alloc = ALLOC if ran else ""
    nodes = node if ran else "None assigned"
    code = "1:0" if state == "FAILED" else "0:0"
    rows = [f"{job}|{name}|{state}|{sub}|{start}|{end}|{el}|{alloc}|{workdir}|{nodes}|{code}|{timelimit}"]
    if ran:
        rows.append(f"{job}.batch|batch|{state}|{start}|{start}|{end}|{el}|cpu=16,gres/gpu=1,mem=96G,node=1||{nodes}|"
                    f"{code}|")
        rows.append(f"{job}.extern|extern|{state}|{start}|{start}|{end}|{el}|{alloc}||{nodes}|{code}|")
    return rows


def submission(j):
    """lcd_submit.py's record of one job, as draft 10 writes it: a GPU job of type g has tres gres/gpu:g:1, features
    g@80g and -p gpu --time=<its part's limit> --constraint=g@80g in its sbatch line; a CPU job (gpu "": rescoring,
    the hashes jobs) has tres and features "", -p short --time=1-00:00:00 and no constraint; each carries its
    script's SHA-256 (SCRIPT_SHA). The sbatch line's limit is LIMITS', whatever the export's Timelimit says (a limit
    lowered afterwards shows only there)."""
    gpu = j["gpu"]
    seed = "-" if j["seed"] is None else j["seed"]
    cons = f"{gpu}@80g" if gpu else ""
    key = f"{j['method']}_{j['part']}"
    return {"job": j["job"], "method": j["method"], "seed": j["seed"], "part": j["part"], "out": j["out"],
            "tres": f"gres/gpu:{gpu}:1" if gpu else "", "features": cons,
            "sbatch": f"sbatch --parsable --no-requeue --job-name={HELD_NAME} "
                      f"--export=ALL,LCD_SEED={seed},LCD_OUT={j['out']} "
                      + (f"-p gpu --time={LIMITS[key]} --constraint={cons} " if gpu else
                         f"-p short --time={LIMITS[key]} ")
                      + f"jobs/{key}.sbatch",
            "script_sha256": SCRIPT_SHA[key], "recorded": j["submitted"]}


def write_lists(W, out, jobs, skip=()):
    """Each completed job's list of the files it wrote, in sha256sum's layout, as the job script writes it at its end
    (section 6): written_by_<job>.sha256 inside a folder output, <file>.written_by_<job>.sha256 beside a one-file
    output (a step). Draft 10: the rescoring and hashes jobs' lists too. skip: job ids whose list is not written (a
    rescoring job that wrote into a run's folder)."""
    for j in jobs:
        if j["state"] != "COMPLETED" or j["job"] in skip:
            continue
        o = j["out"]
        if j["part"] == "step":
            p = os.path.join(out, o)
            lines = [f"{sha_file(p)}  {os.path.basename(o)}"] if os.path.isfile(p) else []
            rel = f"{o}.written_by_{j['job']}.sha256"
        else:
            top = o.rstrip("/") + "/"
            lines = [f"{sha_file(os.path.join(out, w))}  {w[len(top):]}" for w in list(W.files)
                     if w.startswith(top) and os.path.isfile(os.path.join(out, w))]
            rel = f"{top}written_by_{j['job']}.sha256"
        W.put_bytes(rel, "".join(x + "\n" for x in lines).encode())


def hashes_bytes(vals):
    """A hashes job's hashes.txt (jobs/hashes_run.sbatch's printf): one line "<name> <SHA-256>" in HASH_NAMES' order."""
    return "".join(f"{k} {vals[k]}\n" for k in HASH_NAMES).encode()


def write_rates(path, records, problems_sha, part_size=100, layout="rates"):
    """A base-rate file. records: [(id, right count of 8, answered count of 8)]. layout "rates" is numeric.py's rates
    layout (DEV_RESULTS.md section 5): {"made_with": {...}, "parts": {"from 0": {id: record}, "from 100": ...}}.
    layout "look" is the look layout draft 4's lcd_dedup.py assumed, which draft 5 refuses."""
    recs = [(i, {"right": [1] * r + [0] * (8 - r), "answered": [1] * a + [0] * (8 - a), "tokens": [250] * 8})
            for i, r, a in records]
    mw = {"problems": problems_sha, "model": QWEN, "seed": 0, "n": 8, "max_new": 1024, "first": 0}
    if layout == "look":
        d = {"made_with": mw, "parts": {"ids": [i for i, _ in recs], "at 0": [x for _, x in recs]}}
    else:
        d = {"made_with": mw, "parts": {f"from {k}": {i: x for i, x in recs[k:k + part_size]}
                                        for k in range(0, len(recs), part_size)}}
    with open(path, "w") as f:
        json.dump(d, f)


class Writer:
    def __init__(self, out):
        self.out, self.files, self.by_run, self.run = out, [], {}, None

    def _note(self, rel):
        if rel not in self.files:
            self.files.append(rel)
        if self.run:
            self.by_run.setdefault(self.run, []).append(rel)

    def put(self, rel, obj, lines=False):
        p = os.path.join(self.out, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("".join(json.dumps(o) + "\n" for o in obj) if lines else json.dumps(obj))
        self._note(rel)

    def put_bytes(self, rel, b):
        p = os.path.join(self.out, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b)
        self._note(rel)


def lam43_envcheck(W, tamper):
    """Amendment 4.3: writes the box's envcheck folder (lambda_envcheck_after) and returns the environment line its
    hashes job after its runs records. Faults: ("lambda43_nonpyc",) a .py file among the extra paths;
    ("lambda43_nosource",) a cache whose source is not listed; ("lambda43_other_listing",) a listing that is not the one
    the job hashed; ("lambda43_changed",) an original file changed as well; ("lambda43_dup",) an extra path twice;
    ("lambda43_qwen",) the qwen line wrong as well (written by the caller's check, here only the folder)."""
    files, extra = list(SYN_ENV_FILES), list(SYN_ENV_EXTRA)
    edit = {}
    if ("lambda43_nonpyc",) in tamper:
        extra.append("./lib/python3.11/site-packages/networkx/added.py")
    if ("lambda43_nosource",) in tamper:
        extra.append("./lib/python3.11/site-packages/networkx/__pycache__/gone.cpython-311.pyc")
    if ("lambda43_changed",) in tamper:
        edit["./lib/python3.11/site-packages/numpy/version.py"] = "0" * 64
    body = env_listing(files + extra, edit)
    line = hashlib.sha256(body).hexdigest()
    if ("lambda43_other_listing",) in tamper:
        body = env_listing(files + extra, {SYN_ENV_EXTRA[0]: "1" * 64})
    listed = extra + ([extra[0]] if ("lambda43_dup",) in tamper else [])
    W.put_bytes("lambda_envcheck_after/env_now.sha256", body)
    W.put_bytes("lambda_envcheck_after/extra_files.txt", "".join(f"{x}\n" for x in listed).encode())
    return line


def write_set(out, n_pos, n_neg, levels=None, *, n_excl=2, n_removed=4, pairs=(), c=20, c200=None, n_v=150,
              refshift_scale=1, tamper=()):
    """Writes one set into out and returns {"config": path, "consts": what the test passes to lcd_read.main, "H": H,
    "dir": out}.
    levels: {name: array over the analysed probes, or {seed: array}}. Names: look, shuffled, random, short,
    short_end, more64, more64_answered, heat05, heat07, llama, llama_greedy, whole, whole_greedy, refshift,
    refshift_at0. Default 32 (refshift_at0: 0; greedy: level >= 32).
    pairs: (a, b) indices of analysed probes that share a family cluster.
    refshift_scale: the reference shift's score is refshift_scale x level / 64 (an integer keeps it exact).
    tamper: tuples naming a fault.
      runs: ("bad_value", meth, s), ("nan", "refshift", s), ("inf", "refshift", s), ("heat", meth, s),
        ("like", meth, s), ("split_other", meth, s), ("old_made_with", meth, s), ("model_base", meth, s),
        ("foreign_problem", meth, s), ("unreadable", meth, s), ("absent", meth, s), ("left_out", meth, s) (draft 12), ("unpaired", "shuffled", s),
        ("swap_scores", s), ("refshift_other", s), ("refshift_ref", s), ("swap_end_sample",) (whole 71's and Llama
        44's end_sample.json exchanged after their jobs wrote their lists), ("unanswered", "outcome", s) (draft 8:
        the first 98 negatives' greedy replies at H unanswered in that outcome seed; with the default 2 excluded and
        390 analysed probes, 294 of 392 answered, .750);
      jobs: ("two_completed", meth, s), ("four_attempts", meth, s), ("after_completed", meth, s),
        ("wrong_out", meth, s), ("mixed_gpu", meth, s), ("failed_rerun", meth, s), ("hand_entry", meth, s) (the
        run's first job recorded by a hand entry), ("no_constraint", meth, s) (draft 8: the run's first job's sbatch
        line without --constraint, its Features ""), ("dup_job_id",), ("unrecorded_job",), ("unexported_job",),
        ("prelock_unlisted",), ("recorded_late",) (outcome 43's record written 30 minutes after its Submit),
        ("renamed_job",) (an unrecorded job named misc in the study's folder after the lock),
        ("evidence_name_elsewhere",) (an unrecorded job named evidence-w2s outside the folder after the lock),
        ("held_unlisted",) (evidence-chq left out of jobs_prelock.json), ("rescore_into_run",) (the rescoring job
        writes to outcome_41), ("held_released",) (draft 8: a row of the held array evidence-chq, 12631591_0, that
        ran: COMPLETED on 12-10 after 10 minutes);
      draft 9's jobs (FACTS9.md; round 6): ("script_other", meth, s) (the run's first job recorded with another
        script's SHA-256), ("workdir_other", meth, s) (its WorkDir in the export another code folder,
        /scratch/USER/evid/code/math-other), ("features_contradict", meth, s) (its record's Features syngpu@40g, its
        sbatch line's constraint syngpu@80g), ("node_other", meth, s) (it ran on synnode9, a node without the
        feature), ("timeouts", meth, s) (two TIMEOUTs at the part's limit, each as long as the limit, from 12-19
        19:00 end to end, before its completed job, which is submitted when the second ends: continuations; for
        Llama, 480 minutes each, 19:00 and 03:00, the completed job at 12-20 11:00), ("cut_timeouts", meth, s)
        (three TIMEOUTs of 100 minutes under a Timelimit of 01:40:00, 12-19 19:00, 21:00 and 23:00: a lowered limit,
        so attempts), ("chain7", meth, s) (six TIMEOUTs at the part's limit end to end from 12-19 18:30, its
        completed job when the sixth ends: seven jobs in all; for Llama the completed job at 12-21 18:30),
        ("requeue_check",) (the 100-update check job run again after the lock: a second -D row, COMPLETED,
        submitted 12-20 07:00, 118 minutes), ("export_narrow",) (the reading's export without the array 12631583, a
        job of jobs_prelock.json), ("prelock_narrow",) (the export taken at the lock, and so jobs_prelock.json and
        its rebuild, without 12631583, the set's first job), ("prelock_edited",) (jobs_prelock.json says 12631583
        read development probes; the spec and the export say none);
      draft 10's jobs (round 7; FACTS10.md sections 3 and 4): ("overlap", meth, s) (a FAILED job of the run's first
        part, 12-20 08:30, 60 minutes, still running when the completed job starts at 09:00), ("timeout_wrong_out",
        meth, s) (a TIMEOUT at the part's limit, from 12-19 19:00 for the limit's length, given the run's path with
        ".other" appended), ("hashes_differ",) (the after job's hashes.txt has qwen 0...0), ("hashes_late",) (the
        before job submitted 5 minutes before the first other job, so it ends a minute after that Submit),
        ("rescore_other_code",) (the agreement file's made_with lcd_rescore is 1...1, not SYN_RESCORE);
      shared: ("mismatch",), ("prelock_touch",), ("held_before_lock",), ("late",), ("no_timestamp",),
        ("ts_other_addendum",), ("ts_other_bundle",), ("bundle_mismatch",), ("addendum_wrong",),
        ("addendum_other_lcd_c",), ("check_job_wrong",), ("check_config_wrong",), ("check_out_wrong",),
        ("check200_running",), ("check200_failed",), ("no_base_rate_role",), ("base_rate_other",), ("ref_changed",);
      config: ("config_horizon",), ("config_order",), ("config_bar_a",), ("config_seeds",), ("real_commit",)."""
    levels, tamper = levels or {}, set(tamper)
    W = Writer(out)
    # amendment 4.3: any ("lambda43...",) tamper implies ("lambda42",); its sets' locked environment is SYN_ENV43
    lam43_on = any(t[0].startswith("lambda43") for t in tamper)
    if lam43_on:
        tamper = tuple(tamper) + (("lambda42",),)
    syn = dict(SYN_HASHES, environment=SYN_ENV43) if lam43_on else dict(SYN_HASHES)
    n_an = n_pos + n_neg
    probes = [f"lc-{k:04d}" for k in range(1, n_removed + n_excl + n_an + 1)]
    removed, excl, an = probes[:n_removed], probes[n_removed:n_removed + n_excl], probes[n_removed + n_excl:]
    kept = excl + an
    train = [f"tr-{k:04d}" for k in range(1, N_TRAIN + 1)]
    dev = [f"dv-{k:03d}" for k in range(1, n_v + 1)]
    cluster = {i: i for i in kept}
    for a, b in pairs:
        cluster[an[b]] = an[a]
    n_h = len(kept)

    def lv(name, s, default=32):
        v = levels.get(name)
        if isinstance(v, dict):
            v = v.get(s)
        v = [default] * n_an if v is None else [int(x) for x in v]
        if len(v) != n_an:
            raise ValueError(f"levels of {name}: {len(v)}, not {n_an}")
        return [0] * n_excl + v  # over the kept probes

    def run_cfg(meth, s, cfg):
        return {**cfg, "model": cfg["model"] + "-Base"} if ("model_base", meth, s) in tamper else cfg

    def run_steps(meth, s, n_up, extra=None):
        st = steps_doc(train, s, n_up, extra)
        if ("foreign_problem", meth, s) in tamper:
            st[2] = {**st[2], "problems": [probes[0]] + st[2]["problems"][1:]}  # a held-out probe in a training update
        return st

    W.put("split_lcd_held.json", {"problems": "synthetic", "seed": "lcd-split/0", "probe": probes, "train": train})
    W.put("split_lcd_held_kept.json", {"problems": "synthetic", "probe": kept, "train": train})
    split_sha = sha_file(os.path.join(out, "split_lcd_held_kept.json"))
    W.put("dedup_lcd.json", {
        "rule": "synthetic", "n_h": n_h, "n_v": n_v,
        "held": {"kept": kept, "removed": [{"id": i, "why": ["family synthetic"]} for i in removed],
                 "cluster": cluster, "near_top_decile": kept[::10], "dev_linked": kept[3::20],
                 "difficulty": {i: ("Easy", "Medium", "Hard")[k % 3] for k, i in enumerate(kept)},
                 "date": {i: f"2024-{1 + k % 12:02d}-{1 + k % 28:02d}" for k, i in enumerate(kept)}},
        "dev": {"kept": dev, "removed": [], "cluster": {i: i for i in dev}}})
    W.put("lcd_ref.json", {"synthetic": "reference completions"})
    ref_sha = sha_file(os.path.join(out, "lcd_ref.json"))  # the hash fixed at the lock
    if ("ref_changed",) in tamper:
        W.put("lcd_ref.json", {"synthetic": "changed after the lock"})

    # development checks: cnt probes fail at 0 and pass at the end; probe number cnt passes throughout
    for name, last, cnt in (("check100", 100, c), ("check200", 200, c200)):
        if cnt is None:
            continue
        W.put(f"{name}/config.json", check_cfg(last))
        for u in range(0, last + 1, 25):
            W.put(f"{name}/evals/{u:04d}.json",
                  greedy({d: int(k == cnt or k < cnt * u // last) for k, d in enumerate(dev)}))
    jobs_c = {k: {"job": CHECK_JOBS[k][0], "minutes": CHECK_JOBS[k][1]}
              for k in (("100", "200") if c200 is not None else ("100",))}
    dec = lcd_c.decide(c, c200, n_h, n_v)
    H = dec["H"] or 100
    add = lcd_c.build(os.path.join(out, "dedup_lcd.json"), os.path.join(out, "check100"),
                      os.path.join(out, "check200") if c200 is not None else None, jobs=jobs_c, written=WRITTEN)
    if ("addendum_wrong",) in tamper:
        add["decision"]["H"] = 200 if H == 100 else 100
    if ("addendum_other_lcd_c",) in tamper:
        add["lcd_c_sha256"] = "0" * 64
    if ("check_job_wrong",) in tamper:
        add["reported"]["jobs"]["100"]["job"] = "12799999"
    if ("check_config_wrong",) in tamper:  # the check's config changed after the addendum, its hash updated to match
        p = os.path.join(out, "check100", "config.json")
        with open(p, "w") as f:
            json.dump({**check_cfg(100), "seed": 2}, f)
        add["inputs"]["check100"]["config.json"] = sha_file(p)
    W.put("lcd_addendum.json", add)

    # outcome runs: excluded probes pass at 0 in seeds 41 and 42; positives pass at H in two or three seeds;
    # every fifth negative passes at H in seed 41 only
    for k, s in enumerate(SEEDS["outcome"]):
        W.run = ("outcome", s)
        f = f"outcome_{s}"
        W.put(f"{f}/config.json", run_cfg("outcome", s, train_cfg(QWEN, s, H)))
        W.put(f"{f}/steps.jsonl", run_steps("outcome", s, H), lines=True)
        g0 = {i: int(k < 2) for i in excl}
        g0.update({i: 0 for i in an})
        gH = {i: 1 for i in excl}
        for j, i in enumerate(an):
            gH[i] = int(k < 2 or j % 2 == 0) if j < n_pos else int(k == 0 and (j - n_pos) % 5 == 0)
        if ("bad_value", "outcome", s) in tamper:
            g0[kept[0]] = 2
        un = an[n_pos:n_pos + 98] if ("unanswered", "outcome", s) in tamper else ()
        W.put(f"{f}/evals/0000.json", greedy(g0))
        W.put(f"{f}/evals/{H:04d}.json", greedy(gH, unanswered=un))

    def look_file(rel, name, s, marks, n, heat=1.0, random=False, measured=None):
        L = lv(name, s)
        A = lv(name + "_answered", s, default=n) if n == 64 else [n] * len(L)
        order = list(reversed(kept))  # not the split's order: the reader must match probes by id
        parts = {"ids": order}
        for q, u in enumerate(marks):
            byid = {i: rec(quarters(x)[q] if n == 16 else x, n, a) for i, x, a in zip(kept, L, A)}
            parts[f"at {u}"] = [byid[i] for i in order]
        mw = made_with_doc(measured, split_sha, random, heat, n, s)
        if ("like", name, s) in tamper:
            mw["like"] = 1e-4
        if ("heat", name, s) in tamper:
            mw["heat"] = .7
        if ("split_other", name, s) in tamper:
            mw["split"] = "0" * 64
        if ("old_made_with", name, s) in tamper:  # numeric.py before 30d4394 wrote no like
            del mw["like"]
        if ("bad_value", name, s) in tamper:
            parts[f"at {marks[0]}"][0]["right"][0] = 2
        W.put(rel, {"made_with": mw, "parts": parts})

    look_measured, shuf_measured = {}, {}
    for s in SEEDS["look"]:
        meas = {}
        for name, folder, shuffle in (("look", f"measure_{s}", False), ("shuffled", f"measure_shuf_{s}", True)):
            W.run = (name, s)
            W.put(f"{folder}/config.json", run_cfg(name, s, measure_cfg(s, shuffle)))
            W.put_bytes(f"{folder}/{MEASURED_FILE}", f"synthetic noise sums of {folder}".encode())
            meas[name] = sha_file(os.path.join(out, folder, MEASURED_FILE))
            steps = run_steps(name, s, 16, extra=lambda u, s=s: {"replies_sha256": f"r{s}-{u}"})
            if name == "shuffled" and ("unpaired", "shuffled", s) in tamper:
                steps[4] = {**steps[4], "problems": train[1700:1716]}
            W.put(f"{folder}/steps.jsonl", steps, lines=True)
        for name in ("look", "shuffled"):
            W.run = (name, s)
            other = "shuffled" if name == "look" else "look"
            rel = f"{other if ('swap_scores', s) in tamper else name}_{s}.json"  # swapped: each in the other's file
            look_file(rel, name, s, MARKS, 16, measured=meas[name])
        look_measured[s], shuf_measured[s] = meas["look"], meas["shuffled"]
    for k, s in enumerate(SEEDS["random"]):
        W.run = ("random", s)
        look_file(f"random_{s}.json", "random", s, MARKS, 16, random=True, measured=look_measured[SEEDS["look"][k]])
    for name, heat in (("more64", 1.0), ("heat05", .5), ("heat07", .7)):
        for s in SEEDS[name]:
            W.run = (name, s)
            look_file(f"{name}_{s}.json", name, s, (0,), 64, heat=heat)

    for s in SEEDS["short"]:
        W.run = ("short", s)
        f = f"short_{s}"
        W.put(f"{f}/config.json", run_cfg("short", s, short_cfg(s)))
        W.put(f"{f}/steps.jsonl", run_steps("short", s, 16), lines=True)
        L = lv("short", s)
        E = lv("short_end", s, default=-1)
        for q, u in enumerate(MARKS):
            smp = {i: {**rec(quarters(x)[q], 16), "texts": [""] * 16} for i, x in zip(kept, L)}
            if q == 0 and ("bad_value", "short", s) in tamper:
                smp[kept[0]]["right"][0] = 2
            W.put(f"{f}/samples/{u:04d}.json", smp)
        ends = {}
        for i, x, e in zip(kept, L, E):
            c16 = quarters(x)[3]
            more = 3 * c16 if e < 0 else e - c16
            if not 0 <= more <= 48:
                raise ValueError("short_end level outside what 16 + 48 replies allow")
            ends[i] = {**rec(more, 48), "texts": [""] * 48}
        W.put(f"{f}/end_sample.json", ends)

    for name in ("llama", "whole"):
        for s in SEEDS[name]:
            W.run = (name, s)
            f = f"{name}_{s}"
            W.put(f"{f}/config.json", run_cfg(name, s, train_cfg(LLAMA if name == "llama" else QWEN, s, H, end=64)))
            W.put(f"{f}/steps.jsonl", run_steps(name, s, H), lines=True)
            L = lv(name, s)
            G = lv(name + "_greedy", s, default=-1)
            g = [int(x >= 32) if gg < 0 else gg for x, gg in zip(L, G)]
            W.put(f"{f}/evals/0000.json", greedy({i: 0 for i in kept}))
            W.put(f"{f}/evals/{H:04d}.json", greedy(dict(zip(kept, g))))
            W.put(f"{f}/end_sample.json", {i: {**rec(x, 64), "texts": [""] * 64} for i, x in zip(kept, L)})

    for k, s in enumerate(SEEDS["refshift"]):
        W.run = ("refshift", s)
        L, K0 = lv("refshift", s), lv("refshift_at0", s, default=0)
        ls = SEEDS["look"][k]
        measured = shuf_measured[ls] if ("refshift_other", s) in tamper else look_measured[ls]
        d = {"ids": kept, "made_with": {"measured": measured, "rate": RATE, "like": LIKE,
                                         "reference": "0" * 64 if ("refshift_ref", s) in tamper else ref_sha},
             "at 0": [-q / 64 for q in K0]}
        for u in MARKS:
            d[f"at {u}"] = [(refshift_scale * x - q) / 64 for x, q in zip(L, K0)]  # the shift is scale x level / 64
        if ("nan", "refshift", s) in tamper:
            d["at 2"][0] = float("nan")  # json.dumps writes the literal NaN, which the parser rejects
        if ("inf", "refshift", s) in tamper:
            d["at 4"][0] = "INF_MARK"
        W.put(f"refshift_{s}.json", d)
        if ("inf", "refshift", s) in tamper:  # 1e999 parses as infinity: finite() must catch it
            p = os.path.join(out, f"refshift_{s}.json")
            with open(p) as fh:
                txt = fh.read()
            with open(p, "w") as fh:
                fh.write(txt.replace('"INF_MARK"', "1e999"))
    W.run = None

    # jobs before the lock (draft 9, round 6 C's S4 and M3): the export taken at the lock with section 7.6's command
    # (sacct_lock.txt), the spec --prelock read (prelock_spec.json), and jobs_prelock.json in build_prelock()'s form,
    # written here by hand so that the reader's rebuild is checked against an independent construction: every study job
    # of that export once by its job number, in job-number order, with its name, first Submit (US Eastern, with its
    # offset), state and probes (base-rate for the base-rate role, development for a check, else the spec's, else none),
    # a role's job also its role and output path; then "lock" and "export_sha256" (the export's SHA-256). The study's
    # jobs before the lock are the two held arrays (FACTS7.md section 2), the base-rate job and both checks; the
    # rehearsal's jobs are not among them here (write_rehearsal() holds those).
    c200_state = ("RUNNING" if ("check200_running",) in tamper else "FAILED" if ("check200_failed",) in tamper
                  else "COMPLETED")
    roles_at = {BASE_JOB: ("base-rate", "rates_lcd_4b_1024.json"), CHECK_JOBS["100"][0]: ("check100", "check100"),
                CHECK_JOBS["200"][0]: ("check200", "check200")}
    # (job number, scheduler id, name, state, submitted, minutes, WorkDir, probes)
    pre_rows = [(base, jid, name, "PENDING", t, 0.0, f"/scratch/USER/evid/{name[9:]}", "none")
                for base, jid, name, t in HELD_ARRAYS
                if not (base == "12631591" and ("held_unlisted",) in tamper)
                and not (base == FIRST_SYN and ("prelock_narrow",) in tamper)]
    pre_rows += [(BASE_JOB, BASE_JOB, "evidence-lcd-rates", "COMPLETED", "2026-12-18T15:17:21-05:00", 149.0, WORKDIR,
                  "base-rate"),
                 (CHECK_JOBS["100"][0], CHECK_JOBS["100"][0], "evidence-lcd-train", "COMPLETED",
                  "2026-12-18T18:13:20-05:00", CHECK_JOBS["100"][1], WORKDIR, "development"),
                 (CHECK_JOBS["200"][0], CHECK_JOBS["200"][0], "evidence-lcd-train200", c200_state,
                  "2026-12-18T20:41:34-05:00", CHECK_JOBS["200"][1], WORKDIR, "development")]
    if ("prelock_touch",) in tamper:  # a job before the lock that read held-out probes, listed as such
        pre_rows.append(("99999", "99999", "evidence-lcd-peek", "COMPLETED", "2026-12-19T10:00:00-05:00", 30.0,
                         WORKDIR, "held-out"))
    lock_export = [SACCT_HEADER]
    for _, jid, name, state, t, mins, wd, _ in sorted(pre_rows, key=lambda r: r[1]):
        lock_export += sacct_lines(jid, name, state, t, mins, workdir=wd)
    W.put_bytes("sacct_lock.txt", ("\n".join(lock_export) + "\n").encode())
    W.put("prelock_spec.json", {
        "sacct": "sacct_lock.txt", "lock": LOCK,
        "roles": {role: {"job": j, "out": o} for j, (role, o) in roles_at.items()},
        "probes": {b: p for b, _, _, _, _, _, _, p in pre_rows if b not in roles_at},
        "note": "synthetic: the spec --prelock reads at the lock"})
    pre_jobs = []
    for b, _, name, state, t, _, _, p in sorted(pre_rows, key=lambda r: int(r[0])):
        e = {"job": b, "name": name, "submitted": t, "state": state, "probes": p}
        if b in roles_at:
            e.update(role=roles_at[b][0], out=roles_at[b][1])
        pre_jobs.append(e)
    pre = {"lock": LOCK, "export_sha256": sha_file(os.path.join(out, "sacct_lock.txt")), "jobs": pre_jobs}
    pj = {e["job"]: e for e in pre_jobs}
    if ("no_base_rate_role",) in tamper:
        del pj[BASE_JOB]["role"]
    if ("base_rate_other",) in tamper:
        pj[BASE_JOB]["job"] = "12799990"
    if ("check_out_wrong",) in tamper:
        pj[CHECK_JOBS["100"][0]]["out"] = "check100_elsewhere"
    if ("prelock_edited",) in tamper:  # edited after --prelock wrote it: the rebuild differs
        pj[FIRST_SYN]["probes"] = "development"
    W.put("jobs_prelock.json", pre)

    # held-out jobs: the submission record and the scheduler export
    jobs, nxt = [], [JOB0]

    def new_id():
        nxt[0] += 1
        return str(nxt[0] - 1)
    for meth, seeds in SEEDS.items():
        for s in seeds:
            for part, mins in MINUTES[meth].items():
                jobs.append({"job": new_id(), "method": meth, "seed": s, "part": part, "out": out_of(meth, s, part),
                             "submitted": RUN_AT, "state": "FAILED" if ("absent", meth, s) in tamper else "COMPLETED",
                             "minutes": mins, "gpu": GPU, "timelimit": LIMITS[f"{meth}_{part}"]})
    if ("late",) in tamper:
        jobs[0]["submitted"] = "2026-12-19T15:00:00-05:00"  # after the lock, before the timestamp
    if ("held_before_lock",) in tamper:
        jobs[0]["submitted"] = "2026-12-19T11:00:00-05:00"
    base_job = {(j["method"], j["seed"], j["part"]): j for j in jobs}
    for t in sorted(tamper, key=repr):
        if t[0] not in ("two_completed", "four_attempts", "after_completed", "wrong_out", "mixed_gpu",
                        "failed_rerun"):
            continue
        meth, s = t[1], t[2]
        j0 = base_job[(meth, s, next(iter(MINUTES[meth])))]  # the run's first part
        if t[0] == "two_completed":
            jobs.append({**j0, "job": new_id(), "submitted": LATER})
        elif t[0] == "four_attempts":
            jobs.extend({**j0, "job": new_id(), "submitted": f"2026-12-20T08:{10 * k:02d}:00-05:00",
                         "state": "FAILED"} for k in range(3))
        elif t[0] == "after_completed":
            jobs.append({**j0, "job": new_id(), "submitted": LATER, "state": "FAILED"})
        elif t[0] == "wrong_out":
            j0["out"] = j0["out"] + ".other"
        elif t[0] == "mixed_gpu":
            jobs.append({**j0, "job": new_id(), "submitted": EARLIER, "state": "FAILED", "gpu": "othergpu",
                         "minutes": 5.0})
        else:  # failed_rerun: a failed attempt on the named GPU type before the completed job
            jobs.append({**j0, "job": new_id(), "submitted": EARLIER, "state": "FAILED", "minutes": 40.0})
    # draft 9 (FACTS9.md section 3; draft 10, FACTS10.md section 4): jobs of a part continued across its time limit,
    # and the WorkDir and node the export shows
    for t in sorted(tamper, key=repr):
        if t[0] not in ("timeouts", "cut_timeouts", "chain7", "workdir_other", "node_other"):
            continue
        j0 = base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))]
        lim = limit_minutes(j0["timelimit"])
        if t[0] == "timeouts":  # two continuations end to end; the completed job continues when the second ends
            t0 = datetime.datetime.fromisoformat("2026-12-19T19:00:00-05:00")
            jobs.extend({**j0, "job": new_id(), "submitted": at(t0 + datetime.timedelta(minutes=k * lim)),
                         "state": "TIMEOUT", "minutes": lim} for k in range(2))
            j0["submitted"] = at(t0 + datetime.timedelta(minutes=2 * lim))
        elif t[0] == "cut_timeouts":  # cut at 100 minutes under a lowered limit: attempts, not continuations
            jobs.extend({**j0, "job": new_id(), "submitted": f"2026-12-19T{h}:00:00-05:00", "state": "TIMEOUT",
                         "minutes": 100.0, "timelimit": "01:40:00"} for h in (19, 21, 23))
        elif t[0] == "chain7":  # six continuations end to end from 12-19 18:30; the completed job when the sixth ends
            t0 = datetime.datetime.fromisoformat("2026-12-19T18:30:00-05:00")
            jobs.extend({**j0, "job": new_id(), "submitted": at(t0 + datetime.timedelta(minutes=k * lim)),
                         "state": "TIMEOUT", "minutes": lim} for k in range(6))
            j0["submitted"] = at(t0 + datetime.timedelta(minutes=6 * lim))
        elif t[0] == "workdir_other":  # run from another code folder than the locked one
            j0["workdir"] = "/scratch/USER/evid/code/math-other"
        else:  # node_other: run on a node without the 80 GB feature
            j0["node"] = "synnode9"
    # draft 10 (round 7 C's MF3 and K's must-fix): two jobs of a part at once; a continuation given another path
    for t in sorted(tamper, key=repr):
        if t[0] not in ("overlap", "timeout_wrong_out"):
            continue
        j0 = base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))]
        if t[0] == "overlap":  # a failed attempt still running when the completed job starts at 09:00
            jobs.append({**j0, "job": new_id(), "submitted": "2026-12-20T08:30:00-05:00", "state": "FAILED",
                         "minutes": 60.0})
        else:  # timeout_wrong_out: cut off at the part's limit, but given another output path
            lim = limit_minutes(j0["timelimit"])
            jobs.append({**j0, "job": new_id(), "submitted": "2026-12-19T19:00:00-05:00", "state": "TIMEOUT",
                         "minutes": lim, "out": j0["out"] + ".other"})
    # amendment 4.2: ("lambda42",) moves Llama's and the whole run's parts to the box as well, submitted there at
    # LAM42_RUN_AT, each with an Explorer job cancelled while queued at RUN_AT (one attempt); the box's hashes job
    # after its runs then holds the Llama folder's real lines. Faults and cases (each implies ("lambda42",)):
    # ("lambda42_early",) llama 44's box job submitted 09:10, before 4.2 was fixed; ("lambda42_after_llama",) and
    # ("lambda42_after_listing",) the box's hashes job after its runs with a wrong llama or llama_listing line;
    # ("lambda42_started",) llama 44's Explorer job ran 20 minutes (FAILED) instead of being cancelled;
    # ("lambda42_refused",) a box hashes job recorded at hashes_before42, which the locked script refuses: FAILED at
    # once, 0 minutes (not a fault). ("lambda_refused",) is the same job under amendment 4.1 alone.
    lam42_on = any(t[0].startswith("lambda42") for t in tamper)
    if lam42_on:
        for j in jobs:
            if j["method"] in LAMBDA42_MOVED:
                j["submitted"] = LAM42_RUN_AT
                if ("lambda42_early",) in tamper and (j["method"], j["seed"]) == ("llama", 44):
                    j["submitted"] = "2026-12-20T09:10:00-05:00"
    # the rescoring job (section 7.5): one CPU job, after every run, writing its copies outside the runs' paths; draft
    # 10: submitted at RESCORE_AT or an hour after the last run job ends, whichever is later
    rs_t = max(datetime.datetime.fromisoformat(RESCORE_AT), max(end_of(j) for j in jobs) + datetime.timedelta(hours=1))
    rescore = {"job": new_id(), "method": "rescore", "seed": None, "part": "run",
               "out": "outcome_41" if ("rescore_into_run",) in tamper else "rescored", "submitted": at(rs_t),
               "state": "COMPLETED", "minutes": 30.0, "gpu": "", "node": CPU_NODE, "timelimit": LIMITS["rescore_run"]}
    jobs.append(rescore)
    # draft 10 (FACTS10.md section 3): the full content hashes before the first other job and after the last
    first_t = min(datetime.datetime.fromisoformat(j["submitted"]) for j in jobs)
    hb_t = first_t - datetime.timedelta(minutes=5 if ("hashes_late",) in tamper else 60)
    hashes_before = {"job": HASHES_BEFORE_JOB, "method": "hashes", "seed": None, "part": "run", "out": "hashes_before",
                     "submitted": at(hb_t), "state": "COMPLETED", "minutes": 6.0, "gpu": "", "node": CPU_NODE,
                     "timelimit": LIMITS["hashes_run"]}
    ha_t = max(end_of(j) for j in jobs) + datetime.timedelta(minutes=30)
    hashes_after = {"job": new_id(), "method": "hashes", "seed": None, "part": "run", "out": "hashes_after",
                    "submitted": at(ha_t), "state": "COMPLETED", "minutes": 6.0, "gpu": "", "node": CPU_NODE,
                    "timelimit": LIMITS["hashes_run"]}
    jobs = [hashes_before] + jobs + [hashes_after]  # the record in submission order: the hashes job before first
    off = 1  # the run jobs' places in the record, one later for the hashes job before them
    for key in ("before", "after"):
        vals = dict(syn)
        if key == "after" and ("lambda43_explorer",) in tamper:  # Explorer's after job lists the two caches too
            vals["environment"] = hashlib.sha256(env_listing(SYN_ENV_FILES + SYN_ENV_EXTRA)).hexdigest()
            W.put_bytes("envcheck_after/env_now.sha256", env_listing(SYN_ENV_FILES + SYN_ENV_EXTRA))
            W.put_bytes("envcheck_after/extra_files.txt", "".join(f"{x}\n" for x in SYN_ENV_EXTRA).encode())
        if key == "after" and ("hashes_differ",) in tamper:
            vals["qwen"] = "0" * 64
        W.put_bytes(f"hashes_{key}/hashes.txt", hashes_bytes(vals))
    # amendment 4.1: ("lambda",) moves the rival parts (LAMBDA_MOVED) to a second record and export, run on LAM_NODE,
    # with the box's own pair of hashes jobs (recorded at hashes_before and hashes_after, copied to
    # lambda_hashes_before and lambda_hashes_after, their llama lines those of an empty folder). Faults:
    # ("lambda_disallowed",) random 31 moved too; ("lambda_four_attempts",) three Explorer jobs of more64 61 cancelled
    # while queued (08:30, 08:40, 08:50) before its Lambda job; ("lambda_no_hashes_before",) the box's before job
    # missing; ("lambda_unexported",) more64 62's Lambda job left out of the box's export; ("lambda_started",) a FAILED
    # Explorer job of more64 61 that ran 20 minutes at 08:30; ("lambda_early",) more64 63's Lambda job submitted
    # 06:30, before the amendment (each fault implies ("lambda",)).
    lam_on = any(t[0] == "lambda" or t[0].startswith("lambda_") or t[0].startswith("lambda42") for t in tamper)
    ljobs, lam_files = [], []
    if lam_on:
        lnext = [LAM_JOB0]

        def lam_id():
            lnext[0] += 1
            return str(lnext[0] - 1)
        hb_id = lam_id()
        keep = []
        for j in jobs:
            if j["method"] in LAMBDA_MOVED or (("lambda_disallowed",) in tamper and (j["method"], j["seed"]) ==
                                                ("random", 31)) or (lam42_on and j["method"] in LAMBDA42_MOVED):
                ljobs.append({**j, "job": lam_id(), "node": LAM_NODE})
            else:
                keep.append(j)
        jobs = keep
        if ("lambda_early",) in tamper:
            for j in ljobs:
                if (j["method"], j["seed"]) == ("more64", 63):
                    j["submitted"] = "2026-12-20T06:30:00-05:00"
        if ("lambda_four_attempts",) in tamper or ("lambda_started",) in tamper:
            j0 = next(j for j in ljobs if (j["method"], j["seed"]) == ("more64", 61))
            extra = ([{**j0, "job": new_id(), "node": NODE, "submitted": f"2026-12-20T08:{m}:00-05:00",
                       "state": "CANCELLED", "minutes": 0.0, "queued_only": True} for m in (30, 40, 50)]
                     if ("lambda_four_attempts",) in tamper else
                     [{**j0, "job": new_id(), "node": NODE, "submitted": "2026-12-20T08:30:00-05:00",
                       "state": "FAILED", "minutes": 20.0}])
            jobs = jobs[:-1] + extra + jobs[-1:]
        if lam42_on:  # each moved Llama and whole part's Explorer job, cancelled while queued (or run, as a fault)
            extra = []
            for j0 in [j for j in ljobs if j["method"] in LAMBDA42_MOVED]:
                if ("lambda42_started",) in tamper and (j0["method"], j0["seed"]) == ("llama", 44):
                    extra.append({**j0, "job": new_id(), "node": NODE, "submitted": RUN_AT, "state": "FAILED",
                                  "minutes": 20.0})
                else:
                    extra.append({**j0, "job": new_id(), "node": NODE, "submitted": RUN_AT, "state": "CANCELLED",
                                  "minutes": 0.0, "queued_only": True})
            jobs = jobs[:-1] + extra + jobs[-1:]
        lrun = list(ljobs)
        lhb_t = min(datetime.datetime.fromisoformat(j["submitted"]) for j in lrun) - datetime.timedelta(minutes=60)
        lha_t = max(end_of(j) for j in lrun) + datetime.timedelta(minutes=30)
        lhb = {"job": hb_id, "method": "hashes", "seed": None, "part": "run", "out": "hashes_before",
               "submitted": at(lhb_t), "state": "COMPLETED", "minutes": 6.0, "gpu": "", "node": LAM_NODE,
               "timelimit": LIMITS["hashes_run"]}
        lha = {**lhb, "job": lam_id(), "out": "hashes_after", "submitted": at(lha_t)}
        ljobs = ([] if ("lambda_no_hashes_before",) in tamper else [lhb]) + lrun + [lha]
        lvals = dict(syn, llama=hashlib.sha256(b"").hexdigest(), llama_listing=hashlib.sha256(b"").hexdigest())
        pairs = [("before", lhb), ("after", lha)]
        if ("lambda42_refused",) in tamper or ("lambda_refused",) in tamper:
            ljobs.append({**lhb, "job": lam_id(), "out": "hashes_before42", "submitted": REFUSED_AT,
                          "state": "FAILED", "minutes": 0.0})
        if lam42_on or ("lambda_refused",) in tamper:
            # the box's ids in submission order, as its scheduler gives them
            ljobs.sort(key=lambda j: datetime.datetime.fromisoformat(j["submitted"]))
            for k, j in enumerate(ljobs):
                j["job"] = str(LAM_JOB0 + k)
        for key, hj in pairs:
            if hj not in ljobs:
                continue
            vals = lvals
            if lam42_on and key == "after":  # the box now holds the Llama folder
                vals = dict(syn)
                if lam43_on and ("lambda43_unneeded",) not in tamper:  # amendment 4.3: the box's caches
                    vals["environment"] = lam43_envcheck(W, tamper)
                if ("lambda42_after_llama",) in tamper:
                    vals["llama"] = "0" * 64
                if ("lambda42_after_listing",) in tamper:
                    vals["llama_listing"] = "0" * 64
                if ("lambda43_qwen",) in tamper:
                    vals["qwen"] = "0" * 64
            body = hashes_bytes(vals)
            W.put_bytes(f"lambda_hashes_{key}/hashes.txt", body)
            W.put_bytes(f"lambda_hashes_{key}/written_by_{hj['job']}.sha256",
                        f"{hashlib.sha256(body).hexdigest()}  hashes.txt\n".encode())
        lexport = [SACCT_HEADER]
        for j in ljobs:
            if ("lambda_unexported",) in tamper and (j["method"], j["seed"]) == ("more64", 62):
                continue
            lexport += sacct_lines(j["job"], HELD_NAME, j["state"], j["submitted"], j["minutes"],
                                   workdir=j.get("workdir", WORKDIR), node=j["node"], timelimit=j["timelimit"])
        W.put_bytes("sacct_lambda.txt", ("\n".join(lexport) + "\n").encode())
        W.put("submissions_lambda.jsonl", [submission(j) for j in ljobs], lines=True)
        W.put("lcd_amend41.json", {"locked": AMEND_AT, "commit": "synthetic"})
        if lam42_on:
            W.put("lcd_amend42.json", {"locked": AMEND42_AT, "commit": "synthetic"})
        if lam43_on:
            W.put("lcd_amend43.json", {"locked": "2026-12-20T09:00:00-05:00" if ("lambda43_early",) in tamper
                                       else AMEND43_AT, "commit": "synthetic"})
    records = [submission(j) for j in jobs]
    for t in sorted(tamper, key=repr):
        if t[0] == "hand_entry":  # lcd_submit.py could not record it; a hand entry, written later, stands for it
            k = jobs.index(base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))])
            records[k] = {**records[k], "tres": "", "features": "", "recorded": HAND_AT,
                          "hand": "sbatch timed out; the job was found in squeue and entered by hand (synthetic)"}
        elif t[0] == "no_constraint":  # submitted without the constraint (draft 8): its node's memory is not known
            k = jobs.index(base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))])
            records[k] = {**records[k], "features": "",
                          "sbatch": records[k]["sbatch"].replace(f" --constraint={CONSTRAINT}", "")}
        elif t[0] == "script_other":  # recorded with another locked script's SHA-256 (round 6 C's M1)
            k = jobs.index(base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))])
            records[k] = {**records[k], "script_sha256": SCRIPT_SHA["whole_run"]}
        elif t[0] == "features_contradict":  # Features not the constraint its sbatch line asked for (round 6 K's M2)
            k = jobs.index(base_job[(t[1], t[2], next(iter(MINUTES[t[1]])))])
            records[k] = {**records[k], "features": "syngpu@40g"}
    if ("recorded_late",) in tamper:  # outcome 43
        records[2 + off] = {**records[2 + off], "recorded": "2026-12-20T09:30:00-05:00"}
    if ("dup_job_id",) in tamper:  # outcome 42's line twice
        records.append(dict(records[1 + off]))
    export = [SACCT_HEADER]
    if ("prelock_touch",) in tamper:  # the reading's export holds every job of jobs_prelock.json (section 7.6)
        export += sacct_lines("99999", "evidence-lcd-peek", "COMPLETED", "2026-12-19T10:00:00-05:00", 30.0)
    for base, jid, name, t in HELD_ARRAYS:  # held on purpose, never run: PENDING array rows
        if base == FIRST_SYN and ("export_narrow",) in tamper:  # an export whose window starts too late
            continue
        export += sacct_lines(jid, name, "PENDING", t, 0.0, workdir=f"/scratch/USER/evid/{name[9:]}")
    if ("held_released",) in tamper:  # a task of the held array evidence-chq that ran (section 6 forbids it)
        export += sacct_lines("12631591_0", "evidence-chq", "COMPLETED", "2026-12-10T09:00:00-05:00", 10.0,
                              workdir="/scratch/USER/evid/chq")
    export += sacct_lines(BASE_JOB, "evidence-lcd-rates", "COMPLETED", "2026-12-18T15:17:21-05:00", 149.0)
    export += sacct_lines(CHECK_JOBS["100"][0], "evidence-lcd-train", "COMPLETED", "2026-12-18T18:13:20-05:00",
                          CHECK_JOBS["100"][1])
    export += sacct_lines(CHECK_JOBS["200"][0], "evidence-lcd-train200", c200_state,
                          "2026-12-18T20:41:34-05:00", CHECK_JOBS["200"][1])  # running across the lock
    if ("requeue_check",) in tamper:  # sacct -D: the 100-update check run again after the lock, under its job id
        export += sacct_lines(CHECK_JOBS["100"][0], "evidence-lcd-train", "COMPLETED", "2026-12-20T07:00:00-05:00",
                              CHECK_JOBS["100"][1])
    export += sacct_lines("12720900", "mistill-eval", "COMPLETED", "2026-12-20T10:00:00-05:00", 15.0,
                          workdir=OTHER_WORKDIR)  # another project's job: listed, not read
    for k, j in enumerate(jobs):
        if ("unexported_job",) in tamper and k == 1 + off:  # outcome 42
            continue
        if j.get("queued_only"):  # amendment 4.1: cancelled while queued, as sacct prints it (never started)
            export.append(f"{j['job']}|{HELD_NAME}|CANCELLED by 1001|{j['submitted'][:19]}|None|"
                          f"{j['submitted'][:19]}|00:00:00||{j.get('workdir', WORKDIR)}|None assigned|0:0|"
                          f"{j['timelimit']}")
            continue
        export += sacct_lines(j["job"], HELD_NAME, j["state"], j["submitted"], j["minutes"],
                              workdir=j.get("workdir", WORKDIR), node=j.get("node", NODE), timelimit=j["timelimit"])
    if ("unrecorded_job",) in tamper:  # a rerun submitted without the wrapper
        export += sacct_lines("12729999", HELD_NAME, "FAILED", RUN_AT, 30.0)
    if ("renamed_job",) in tamper:  # an unrecorded rerun under another name, in the study's folder
        export += sacct_lines("12729998", "misc", "FAILED", RUN_AT, 30.0)
    if ("evidence_name_elsewhere",) in tamper:  # an unrecorded job under the study's name, outside its folder
        export += sacct_lines("12729997", "evidence-w2s", "COMPLETED", RUN_AT, 5.0, workdir="/home/USER/elsewhere")
    if ("prelock_unlisted",) in tamper:  # a LeetCode job before the lock that jobs_prelock.json omits
        export += sacct_lines("12718000", "evidence-lcd-train", "COMPLETED", "2026-12-18T23:30:00-05:00", 60.0)
    W.put_bytes("sacct_held.txt", ("\n".join(export) + "\n").encode())
    W.put("submissions.jsonl", records, lines=True)

    # the lock bundle and the public timestamp
    bundle = {"files": {"split_lcd_held.json": sha_file(os.path.join(out, "split_lcd_held.json")),
                        "dedup_lcd.json": sha_file(os.path.join(out, "dedup_lcd.json")),
                        "jobs_prelock.json": sha_file(os.path.join(out, "jobs_prelock.json")),
                        "lcd_ref.json": ref_sha, "lcd_c.py": sha_file(lcd_c.__file__)}}
    if ("bundle_mismatch",) in tamper:
        bundle["files"]["dedup_lcd.json"] = "0" * 64
    W.put("lcd_lock.json", bundle)
    if ("no_timestamp",) not in tamper:
        W.put("lcd_timestamp.json", {
            "posted": POSTED, "url": "https://example.invalid/synthetic", "lock_commit": "synthetic",
            "addendum_sha256": "0" * 64 if ("ts_other_addendum",) in tamper else
            sha_file(os.path.join(out, "lcd_addendum.json")),
            "lock_bundle_sha256": "0" * 64 if ("ts_other_bundle",) in tamper else
            sha_file(os.path.join(out, "lcd_lock.json"))})
    # the rescoring report (draft 10: in its job's folder, with made_with and not_done; FORMATS.txt)
    W.put("rescored/rescore_agreement.json", {
        "replies": 1000, "agree": 999, "not_done": [],
        "made_with": {"problems": hashlib.sha256(b"synthetic problems").hexdigest(),
                      "lcd_rescore": "1" * 64 if ("rescore_other_code",) in tamper else SYN_RESCORE,
                      "numeric": hashlib.sha256(b"synthetic numeric.py").hexdigest()}})

    def by_seed(fmt, meth):
        return {str(s): fmt.format(s=s) for s in SEEDS[meth]}
    cfg = {"manifest": "lcd_manifest.json", "manifest_commit": "synthetic", "held_split": "split_lcd_held.json",
           "kept_split": "split_lcd_held_kept.json", "dedup": "dedup_lcd.json", "addendum": "lcd_addendum.json",
           "jobs_prelock": "jobs_prelock.json", "prelock_spec": "prelock_spec.json", "prelock_sacct": "sacct_lock.txt",
           "submissions": "submissions.jsonl", "sacct": "sacct_held.txt",
           "ref": "lcd_ref.json", "lock_bundle": "lcd_lock.json",
           "timestamp": None if ("no_timestamp",) in tamper else "lcd_timestamp.json",
           "rescore": "rescored/rescore_agreement.json",
           "hashes": {"before": "hashes_before/hashes.txt", "after": "hashes_after/hashes.txt"},
           "check100": "check100", "check200": "check200" if c200 is not None else None,
           "outcome": by_seed("outcome_{s}", "outcome"),
           "look": {str(s): {"measure": f"measure_{s}", "scores": f"look_{s}.json"} for s in SEEDS["look"]},
           "shuffled": {str(s): {"measure": f"measure_shuf_{s}", "scores": f"shuffled_{s}.json"}
                        for s in SEEDS["shuffled"]},
           "short": by_seed("short_{s}", "short"), "random": by_seed("random_{s}.json", "random"),
           "more64": by_seed("more64_{s}.json", "more64"), "heat05": by_seed("heat05_{s}.json", "heat05"),
           "heat07": by_seed("heat07_{s}.json", "heat07"), "llama": by_seed("llama_{s}", "llama"),
           "whole": by_seed("whole_{s}", "whole"), "refshift": by_seed("refshift_{s}.json", "refshift")}
    if ("config_horizon",) in tamper:
        cfg["horizon"] = 200 if H == 100 else 100
    if ("config_order",) in tamper:
        cfg["order"] = ["H1", "H2"] if dec["order"] != ["H1", "H2"] else ["H1", "H3", "H2"]
    if ("config_bar_a",) in tamper:
        cfg["bar_a"] = 0.5
    if ("config_seeds",) in tamper:
        cfg["llama"] = {"41": "llama_44", "45": "llama_45", "46": "llama_46"}
    if ("real_commit",) in tamper:
        cfg["manifest_commit"] = "command line"  # draft 12: a real config's value, with the test's constants
    if lam_on:  # amendment 4.1
        cfg["lambda"] = {"submissions": "submissions_lambda.jsonl", "sacct": "sacct_lambda.txt",
                         "hashes": {"before": "lambda_hashes_before/hashes.txt",
                                    "after": "lambda_hashes_after/hashes.txt"},
                         "amendment": "lcd_amend41.json"}
        if lam42_on:  # amendment 4.2
            cfg["lambda"]["amendment42"] = "lcd_amend42.json"
    if lam43_on:  # amendment 4.3
        ec = {} if ("lambda43_noenvcheck",) in tamper else {"lambda_after": "lambda_envcheck_after"}
        if ("lambda43_explorer",) in tamper:
            ec["after"] = "envcheck_after"
        cfg["amendment43"] = {"record": "lcd_amend43.json", "envcheck": ec}
    W.put("lcd_config.json", cfg)

    for t in tamper:
        if t[0] == "unreadable":  # a run's last file, garbled before the manifest is made
            with open(os.path.join(out, W.by_run[(t[1], t[2])][-1]), "w") as f:
                f.write("{not json")
    absent = set()
    for t in tamper:
        if t[0] == "absent":  # a failed run: its last file never written, its files not in the manifest
            absent |= set(W.by_run[(t[1], t[2])])
        if t[0] == "left_out":  # draft 12: a completed run whose files are left out of the manifest
            absent |= set(W.by_run[(t[1], t[2])])
            os.remove(os.path.join(out, W.by_run[(t[1], t[2])][-1]))
    # each completed job's list, at its end: after its files, before the manifest (a rescoring job that wrote into a
    # run's folder writes none here)
    write_lists(W, out, jobs, skip=(rescore["job"],) if ("rescore_into_run",) in tamper else ())
    write_lists(W, out, [j for j in ljobs if j["method"] != "hashes"])  # amendment 4.1: the box's run jobs
    if ("swap_end_sample",) in tamper:  # files moved between two runs after their jobs wrote their lists
        pa, pb = os.path.join(out, "whole_71", "end_sample.json"), os.path.join(out, "llama_44", "end_sample.json")
        with open(pa, "rb") as f:
            ba = f.read()
        with open(pb, "rb") as f:
            bb = f.read()
        with open(pa, "wb") as f:
            f.write(bb)
        with open(pb, "wb") as f:
            f.write(ba)
    man = {"files": {w: sha_file(os.path.join(out, w)) for w in W.files if w not in absent}}
    with open(os.path.join(out, "lcd_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    if ("mismatch",) in tamper:
        with open(os.path.join(out, "look_22.json"), "a") as f:
            f.write(" ")
    return {"config": os.path.join(out, "lcd_config.json"), "H": H, "dir": out,
            "consts": {"locked": {"held_split": sha_file(os.path.join(out, "split_lcd_held.json")),
                                  "dedup": sha_file(os.path.join(out, "dedup_lcd.json")),
                                  "jobs_prelock": sha_file(os.path.join(out, "jobs_prelock.json")),
                                  "lcd_c": sha_file(lcd_c.__file__), "lcd_ref": ref_sha},
                       "gpu": GPU, "constraint": CONSTRAINT, "measured_file": MEASURED_FILE, "coverage": COVERAGE,
                       "base_rate_job": BASE_JOB, "scripts": dict(SCRIPT_SHA), "code_dir": WORKDIR, "nodes": NODES,
                       "first_job": FIRST_SYN, "hashes": dict(syn), "rescore_sha": SYN_RESCORE,
                       "lambda_node": LAM_NODE}}


def write_rehearsal(out, tamper=()):
    """A synthetic format rehearsal for lcd_read.py --rehearse (section 7.1), shaped as FACTS section 1's, FACTS7.md
    section 3's and FACTS10.md section 5's: 8 kept development probes; one seed per method at the rehearsal's seeds
    (REH_SEEDS, 9xx); 16-update measuring and short runs; a 2-update Llama run and, draft 10, a 4-update Qwen (whole)
    run of seed 969, both with --end-sample 64, evaluated every 25 updates from 0, so that they write evals/0000.json
    only.
    The job path: the three jobs submitted by hand before lcd_submit.py existed (12719041-3, read for formats only) and
    the jobs submitted through lcd_submit.py --rehearse, named evidence-reh-sub. Draft 10's continuation rehearsal: the
    whole run's first job (12719050, 12-19 09:00) is cut off at REH_TIME (TIMEOUT after 10.0 minutes, Timelimit
    00:10:00) and its continuation (12719051, 09:11, 6.0 minutes) completes it in the same folder and writes the run's
    list of written files. Their records carry the output path absolute, as lcd_submit.py records it, where the config
    names it relative to its folder (FACTS8.md 1.5); TresPerNode gres/gpu:syngpu:1, Features syngpu@80g, and the
    sbatch line with --export, -p gpu --time=00:10:00 and --constraint=syngpu@80g; and REH_SCRIPT_SHA["whole_run"],
    which the rehearsal's consts lock as REH_SCRIPTS (draft 10, round 7 C's S7), with WORKDIR as REH_CODE_DIR.
    The rescoring job (12719052, 12-19 09:20, 3 minutes, CPU, on syncpu1) is recorded with -p short --time=1-00:00:00,
    no constraint, LCD_SEED=- and the absolute path of reh/sub/rescored; it wrote reh/sub/rescored/
    rescore_agreement.json (528 of 528 replies agree: short 512, whole 8, Llama 8; made_with and not_done [], draft
    10), which the config names as "rescore". The full content hashes job (12719053, 09:25, 6.0 minutes, CPU) wrote
    reh/sub/hashes_after/hashes.txt: the environment's and both model folders' hashes as measured (MEASURED), the
    code's and the listings' synthetic (SYN_HASHES'), which the config names as "hashes" (draft 10).
    The draft jobs_prelock.json lists the study's first job, the base-rate job, both checks (COMPLETED), the hand jobs
    and every recorded job; the export holds those twelve jobs but another project's (12719060, mistill-train, 09:30,
    outside the study's folder), twelve in all; the submission record holds the four lcd_submit.py jobs.
    tamper: ("old_made_with",) the look's made_with without like (numeric.py before 30d4394); ("llama_hf_id",) Llama's
    config names the model by its hub id; ("ref_other",) the reference shift records another lcd_ref.json;
    ("extra_job",) an unrecorded rehearsal job (12719044) in the export, absent from jobs_prelock.json; ("held_probe",)
    a held-out probe in the split; ("drop_method", meth) the config leaves meth out; ("no_sacct",), ("no_submissions",)
    the config leaves that key out; ("no_sub_job",) the submission record is empty; ("sub_unlisted",) the whole run's
    end_sample.json changed after its job wrote its list; draft 8 (FACTS8.md): ("no_constraint",) the recorded sbatch
    lines of the whole run without --constraint and Features ""; ("sub_not_prelisted",) jobs_prelock.json without the
    recorded job 12719050 (FACTS8.md 1.4); ("no_answered",) Llama's evals/0000.json without answered; draft 9:
    ("no_rescore",) no rescoring job (no record, no export row, not in jobs_prelock.json, no agreement file);
    ("rescore_into_run",) the rescoring job writes into the whole run's folder; draft 10: ("no_continuation",) the whole
    run completes in its first job (9.0 minutes), so no continuation is rehearsed; ("no_hashes",) no hashes job (no
    record, no export row, not in jobs_prelock.json, no hashes.txt); ("hashes_wrong",) hashes.txt's environment is
    0...0; ("reh_script_other",) the continuation's record carries jobs/reh_rescore_run.sbatch's SHA-256.
    The export holds the study's first job, 12569521 (zero, 12-10 12:37:57, run in /scratch/USER/evid/zero;
    lcd_read.FIRST_JOB), which jobs_prelock.json lists (draft 9). Every job runs in WORKDIR; the GPU jobs on synnode1.
    Returns {"config": path, "dir": out, "consts": {"ref_prefix": the first 16 hex digits of this lcd_ref.json's
    SHA-256, "gpu": GPU, "constraint": CONSTRAINT, "nodes": NODES, "first_job": FIRST_REAL, "reh_scripts":
    REH_SCRIPT_SHA, "reh_code_dir": WORKDIR}}."""
    tamper = set(tamper)
    W = Writer(out)
    S = REH_SEEDS
    dev = [f"dv-{k:03d}" for k in range(1, 151)]
    held = [f"lc-{k:04d}" for k in range(1, 21)]
    train = [f"tr-{k:04d}" for k in range(1, N_TRAIN + 1)]
    ids = dev[:8] + (held[:1] if ("held_probe",) in tamper else [])
    W.put("dedup_lcd.json", {"rule": "synthetic", "n_h": len(held), "n_v": len(dev), "held": {"kept": held},
                             "dev": {"kept": dev}})
    W.put("split_reh.json", {"problems": "synthetic", "seed": "rehearsal", "probe": ids, "train": train})
    W.put("lcd_ref.json", {"synthetic": "reference completions"})
    split_sha = sha_file(os.path.join(out, "split_reh.json"))
    ref_sha = sha_file(os.path.join(out, "lcd_ref.json"))
    order = list(reversed(ids))

    def look_doc(meth, marks, n, heat=1.0, random=False, measured=None):
        mw = made_with_doc(measured, split_sha, random, heat, n, S[meth])
        if meth == "look" and ("old_made_with",) in tamper:
            del mw["like"]
        parts = {"ids": order}
        for u in marks:
            parts[f"at {u}"] = [rec(n // 2, n) for _ in order]
        return {"made_with": mw, "parts": parts}
    meas, folders = {}, {}
    for meth, shuffle in (("look", False), ("shuffled", True)):
        folder = f"reh/measure_{'shuf_' if shuffle else ''}{S[meth]}"
        folders[meth] = folder
        W.put(f"{folder}/config.json", measure_cfg(S[meth], shuffle))
        W.put_bytes(f"{folder}/{MEASURED_FILE}", f"synthetic noise sums of {folder}".encode())
        meas[meth] = sha_file(os.path.join(out, folder, MEASURED_FILE))
        W.put(f"{folder}/steps.jsonl", steps_doc(train, S[meth], 16), lines=True)
        W.put(f"reh/{meth}_{S[meth]}.json", look_doc(meth, MARKS, 16, measured=meas[meth]))
    W.put(f"reh/random_{S['random']}.json", look_doc("random", MARKS, 16, random=True, measured=meas["look"]))
    for meth, heat in (("more64", 1.0), ("heat05", .5), ("heat07", .7)):
        W.put(f"reh/{meth}_{S[meth]}.json", look_doc(meth, (0,), 64, heat=heat))
    W.put(f"reh/refshift_{S['refshift']}.json", {
        "ids": ids, "made_with": {"measured": meas["look"], "rate": RATE, "like": LIKE,
                                  "reference": "0" * 64 if ("ref_other",) in tamper else ref_sha},
        **{f"at {u}": [-.5 + u / 100] * len(ids) for u in (0,) + MARKS}})
    f = f"reh/short_{S['short']}"
    W.put(f"{f}/config.json", short_cfg(S["short"]))
    W.put(f"{f}/steps.jsonl", steps_doc(train, S["short"], 16), lines=True)
    for u in MARKS:
        W.put(f"{f}/samples/{u:04d}.json", {i: {**rec(8, 16), "texts": [""] * 16} for i in ids})
    W.put(f"{f}/end_sample.json", {i: {**rec(24, 48), "texts": [""] * 48} for i in ids})
    for meth, n_up in (("whole", 4), ("llama", 2)):
        f = f"reh/{meth}_{S[meth]}"
        model = QWEN if meth == "whole" else (
            "meta-llama/Llama-3.1-8B-Instruct" if ("llama_hf_id",) in tamper else LLAMA)
        W.put(f"{f}/config.json", train_cfg(model, S[meth], n_up, end=64))
        W.put(f"{f}/steps.jsonl", steps_doc(train, S[meth], n_up), lines=True)
        W.put(f"{f}/evals/0000.json",
              greedy({i: 0 for i in ids}, answered=not (meth == "llama" and ("no_answered",) in tamper)))
        W.put(f"{f}/end_sample.json", {i: {**rec(32, 64), "texts": [""] * 64} for i in ids})
    # the whole run's jobs (draft 10, FACTS10.md section 5): cut off at REH_TIME, then continued to completion
    sub_out = f"reh/whole_{S['whole']}"
    sub_abs = os.path.join(os.path.abspath(out), sub_out)  # as lcd_submit.py records it: absolute (FACTS8.md 1.5)
    one = ("no_continuation",) in tamper
    whole_jobs = [{"job": REH_SUB_JOB, "at": "2026-12-19T09:00:00-05:00", "state": "COMPLETED" if one else "TIMEOUT",
                   "minutes": 9.0 if one else 10.0, "recorded": "2026-12-19T09:00:30-05:00"}]
    if not one:
        whole_jobs.append({"job": REH_CONT_JOB, "at": "2026-12-19T09:11:00-05:00", "state": "COMPLETED",
                           "minutes": 6.0, "recorded": "2026-12-19T09:11:30-05:00"})
    write_lists(W, out, [{"job": j["job"], "part": "run", "out": sub_out, "state": j["state"]} for j in whole_jobs])
    if ("sub_unlisted",) in tamper:  # changed after its job wrote its list
        W.put(f"{sub_out}/end_sample.json", {i: {**rec(31, 64), "texts": [""] * 64} for i in ids})
    # the rescoring job (draft 9; FACTS9.md section 4): lcd_rescore.py through jobs/reh_rescore_run.sbatch, a CPU job
    # after the whole run, writing reh/sub/rescored/ outside every rehearsed run's path
    rs_at, rs_out = "2026-12-19T09:20:00-05:00", "reh/sub/rescored"
    rs_rel = sub_out if ("rescore_into_run",) in tamper else rs_out  # tampered: into the run
    rs_abs = os.path.join(os.path.abspath(out), rs_rel)  # absolute, as lcd_submit.py records it
    with_rs = ("no_rescore",) not in tamper
    if with_rs:
        W.put(f"{rs_out}/rescore_agreement.json", {
            "replies": 528, "agree": 528,
            "runs": {f"short_{S['short']}": {"replies": 512, "agree": 512},
                     f"whole_{S['whole']}": {"replies": 8, "agree": 8},
                     f"llama_{S['llama']}": {"replies": 8, "agree": 8}},
            "not_done": [],
            "made_with": {"problems": hashlib.sha256(b"synthetic problems").hexdigest(),
                          "lcd_rescore": hashlib.sha256(b"synthetic rehearsal lcd_rescore.py").hexdigest(),
                          "numeric": hashlib.sha256(b"synthetic numeric.py").hexdigest()},
            "note": "synthetic"})
    # the full content hashes job (draft 10; FACTS10.md sections 3 and 5)
    hs_at, hs_out = "2026-12-19T09:25:00-05:00", "reh/sub/hashes_after"
    hs_abs = os.path.join(os.path.abspath(out), hs_out)
    with_hs = ("no_hashes",) not in tamper
    if with_hs:
        vals = {**SYN_HASHES, **MEASURED}
        if ("hashes_wrong",) in tamper:
            vals["environment"] = "0" * 64
        W.put_bytes(f"{hs_out}/hashes.txt", hashes_bytes(vals))
        write_lists(W, out, [{"job": REH_HASHES_JOB, "part": "run", "out": hs_out, "state": "COMPLETED"}])
    hand = [(REH_JOBS[0], "evidence-reh-look"), (REH_JOBS[1], "evidence-reh-train"), (REH_JOBS[2], "evidence-reh-llama")]
    export = [SACCT_HEADER]
    # the study's first job (lcd_read.FIRST_JOB): section 7.6's window reaches back to it (draft 9, round 6 C's M3)
    export += sacct_lines(FIRST_REAL, "zero", "COMPLETED", "2026-12-10T12:37:57-05:00", 25.0,
                          workdir="/scratch/USER/evid/zero")
    export += sacct_lines(BASE_JOB, "evidence-lcd-rates", "COMPLETED", "2026-12-18T15:17:21-05:00", 149.0)
    export += sacct_lines(CHECK_JOBS["100"][0], "evidence-lcd-train", "COMPLETED", "2026-12-18T18:13:20-05:00", 134.0)
    export += sacct_lines(CHECK_JOBS["200"][0], "evidence-lcd-train200", "COMPLETED", "2026-12-18T20:41:34-05:00",
                          236.0)
    for job, name in hand:
        export += sacct_lines(job, name, "COMPLETED", "2026-12-18T22:58:25-05:00", 45.0)
    if ("extra_job",) in tamper:
        export += sacct_lines("12719044", "evidence-reh-more", "COMPLETED", "2026-12-18T23:05:00-05:00", 10.0)
    for j in whole_jobs:
        export += sacct_lines(j["job"], REH_SUB_NAME, j["state"], j["at"], j["minutes"], timelimit=REH_TIME)
    if with_rs:
        export += sacct_lines(REH_RESCORE_JOB, REH_SUB_NAME, "COMPLETED", rs_at, 3.0, node=CPU_NODE,
                              timelimit=LIMITS["rescore_run"])
    if with_hs:
        export += sacct_lines(REH_HASHES_JOB, REH_SUB_NAME, "COMPLETED", hs_at, 6.0, node=CPU_NODE,
                              timelimit=LIMITS["hashes_run"])
    export += sacct_lines("12719060", "mistill-train", "COMPLETED", "2026-12-19T09:30:00-05:00", 20.0,
                          workdir=OTHER_WORKDIR)
    W.put_bytes("sacct_reh.txt", ("\n".join(export) + "\n").encode())
    bare = ("no_constraint",) in tamper
    recs = [] if ("no_sub_job",) in tamper else [
        {"job": j["job"], "method": "whole", "seed": S["whole"], "part": "run", "out": sub_abs,
         "tres": f"gres/gpu:{GPU}:1", "features": "" if bare else CONSTRAINT,
         "sbatch": f"sbatch --parsable --no-requeue --job-name={REH_SUB_NAME} "
                   f"--export=ALL,LCD_SEED={S['whole']},LCD_OUT={sub_abs} -p gpu --time={REH_TIME} "
                   + ("" if bare else f"--constraint={CONSTRAINT} ") + "jobs/reh_whole_run.sbatch",
         "script_sha256": (REH_SCRIPT_SHA["rescore_run"] if j["job"] == REH_CONT_JOB and ("reh_script_other",) in tamper
                           else REH_SCRIPT_SHA["whole_run"]),
         "recorded": j["recorded"]} for j in whole_jobs]
    if with_rs and recs:
        recs.append({"job": REH_RESCORE_JOB, "method": "rescore", "seed": None, "part": "run", "out": rs_abs,
                     "tres": "", "features": "",
                     "sbatch": f"sbatch --parsable --no-requeue --job-name={REH_SUB_NAME} "
                               f"--export=ALL,LCD_SEED=-,LCD_OUT={rs_abs} -p short --time=1-00:00:00 "
                               "jobs/reh_rescore_run.sbatch",
                     "script_sha256": REH_SCRIPT_SHA["rescore_run"], "recorded": "2026-12-19T09:20:20-05:00"})
    if with_hs and recs:
        recs.append({"job": REH_HASHES_JOB, "method": "hashes", "seed": None, "part": "run", "out": hs_abs,
                     "tres": "", "features": "",
                     "sbatch": f"sbatch --parsable --no-requeue --job-name={REH_SUB_NAME} "
                               f"--export=ALL,LCD_SEED=-,LCD_OUT={hs_abs} -p short --time=1-00:00:00 "
                               "jobs/reh_hashes_run.sbatch",
                     "script_sha256": REH_SCRIPT_SHA["hashes_run"], "recorded": "2026-12-19T09:25:20-05:00"})
    W.put("submissions_reh.jsonl", recs, lines=True)
    W.put("jobs_prelock.json", {"lock": LOCK, "jobs": [
        {"job": FIRST_REAL, "submitted": "2026-12-10T12:37:57-05:00", "probes": "none"},
        {"job": BASE_JOB, "submitted": "2026-12-18T15:17:21-05:00", "probes": "base-rate", "role": "base-rate",
         "state": "COMPLETED", "out": "rates_lcd_4b_1024.json"},
        {"job": CHECK_JOBS["100"][0], "submitted": "2026-12-18T18:13:20-05:00", "probes": "development",
         "role": "check100", "state": "COMPLETED", "out": "check100"},
        {"job": CHECK_JOBS["200"][0], "submitted": "2026-12-18T20:41:34-05:00", "probes": "development",
         "role": "check200", "state": "COMPLETED", "out": "check200"}]
        + [{"job": j, "submitted": "2026-12-18T22:58:25-05:00", "probes": "development"} for j in REH_JOBS]
        + [{"job": j["job"], "submitted": j["at"], "probes": "development"} for j in whole_jobs
           if not (j["job"] == REH_SUB_JOB and ("sub_not_prelisted",) in tamper)]
        + ([{"job": REH_RESCORE_JOB, "submitted": rs_at, "probes": "development"}] if with_rs else [])
        + ([{"job": REH_HASHES_JOB, "submitted": hs_at, "probes": "none"}] if with_hs else [])})
    runs = {"look": {"seed": S["look"], "measure": folders["look"], "scores": f"reh/look_{S['look']}.json"},
            "shuffled": {"seed": S["shuffled"], "measure": folders["shuffled"],
                         "scores": f"reh/shuffled_{S['shuffled']}.json"}}
    for meth in ("random", "more64", "heat05", "heat07", "refshift"):
        runs[meth] = {"seed": S[meth], "path": f"reh/{meth}_{S[meth]}.json"}
    for meth in ("short", "whole", "llama"):
        runs[meth] = {"seed": S[meth], "path": f"reh/{meth}_{S[meth]}"}
    for t in sorted(tamper, key=repr):
        if t[0] == "drop_method":
            del runs[t[1]]
    cfg = {"note": "synthetic rehearsal", "split": "split_reh.json", "dedup": "dedup_lcd.json", "ref": "lcd_ref.json",
           "runs": runs, "jobs_prelock": "jobs_prelock.json", "sacct": "sacct_reh.txt",
           "submissions": "submissions_reh.jsonl", "rescore": f"{rs_out}/rescore_agreement.json",
           "hashes": f"{hs_out}/hashes.txt"}
    if ("no_sacct",) in tamper:
        del cfg["sacct"]
    if ("no_submissions",) in tamper:
        del cfg["submissions"]
    W.put("rehearsal.json", cfg)
    return {"config": os.path.join(out, "rehearsal.json"), "dir": out,
            "consts": {"ref_prefix": ref_sha[:16], "gpu": GPU, "constraint": CONSTRAINT, "nodes": NODES,
                       "first_job": FIRST_REAL, "reh_scripts": dict(REH_SCRIPT_SHA), "reh_code_dir": WORKDIR,
                       # the lock's fill: this set's own lcd_ref.json, the rest as before the lock (rehearse() reads
                       # only lcd_ref of LOCKED)
                       "locked": {"held_split": "PENDING", "dedup": "PENDING", "jobs_prelock": "PENDING",
                                  "lcd_c": "PENDING", "lcd_ref": ref_sha}}}


def planted(n_pos=20, n_neg=370, seed=4):
    """Levels with a planted signal: higher pass rates on the probes training fixes, the look strongest."""
    rng = np.random.default_rng(seed)

    def draw(p_pos, p_neg):
        return np.concatenate([rng.binomial(64, p_pos, n_pos), rng.binomial(64, p_neg, n_neg)])
    strength = {"look": (.30, .06), "shuffled": (.22, .06), "short": (.15, .06), "random": (.08, .05),
                "more64": (.05, .03), "heat05": (.03, .02), "heat07": (.04, .03), "llama": (.20, .08),
                "whole": (.20, .07), "refshift": (.10, .08)}
    return {name: {s: draw(*p) for s in SEEDS[name]} for name, p in strength.items()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python make_synthetic.py OUTDIR")
    made = write_set(sys.argv[1], 20, 370, planted())
    print(f"wrote a synthetic set to {sys.argv[1]} (H = {made['H']}). Its fixed hashes, GPU type and constraint are in "
          "consts; run it through test_reader.py, or call lcd_read.main(config, consts=...)")
    print(json.dumps(made["consts"], indent=1))
