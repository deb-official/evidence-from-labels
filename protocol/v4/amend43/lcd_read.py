"""lcd_read.py: the reader named by protocol v4 (PROTOCOL.md, the look on held-out LeetCode probes). It covers
sections 2 to 7 and the exploratory reads of section 9, section 7.1's format rehearsal on development probes, and the
building of jobs_prelock.json from the scheduler export (section 7.1).

usage: python lcd_read.py CONFIG.json COMMIT   (COMMIT: the manifest commit's full 40-character id; draft 12)
       python lcd_read.py --rehearse REHEARSAL.json
       python lcd_read.py --prelock SPEC.json OUT.json

What is fixed where.
- Fixed in this file at the lock:
  - every method's seeds;
  - the permutation test (seed, permutations, level, and RANKED, the rivals that enter as mid-ranks), Holm's
    step-down for the tests after H1, the bootstrap (seed, draws, family clusters) and the margin;
  - bar (a);
  - the hashes of the files fixed at the lock (held split, dedup_lcd.json, jobs_prelock.json, lcd_c.py, lcd_ref.json);
  - the GPU of the held-out jobs, A100 80 GB (draft 8; FACTS8.md section 2): GPU, the type scontrol's TresPerNode
    names (gres/gpu:a100:1), and GPU_CONSTRAINT, the --constraint that selects the 80 GB nodes (a100@80g), which only
    the sbatch line shows; the base-rate job's id; the held arrays (HELD_ARRAYS); and COVERAGE, the bootstrap
    interval's coverage of 0 under section 7.1's null at the planned design (n = 760, m = 53, 1,000 sets, so about
    +-.016), not at the design the runs realize.
  - Filled from numeric.py at code 30d4394 (FACTS section 1): MEASURED_FILE, the measuring run's file whose SHA-256 a
    look file records as made_with "measured", and MADE_WITH, the keys of a look file's made_with; from refshift_v4.py:
    REF_MADE_WITH.
  - Draft 9 (round 6 C's M1 and S1; FACTS9.md section 2): SCRIPTS, the SHA-256 of each held-out job script
    jobs/<method>_<part>.sbatch and of jobs/rescore_run.sbatch; CODE_DIR, the code folder every held-out job runs in
    (its WorkDir, the user's name replaced by USER); GPU_NODES, the nodes that carry the a100@80g feature (d1028,
    d1029); the fixed partitions (GPU_PARTITION, CPU_PARTITION); PYTHON_PATH, PYTHON_SHA and ENV_SHA, the locked
    interpreter, its file's SHA-256 and the SHA-256 of its environment's list of distributions (lcd_submit.py checks
    the first, every job script the other two); FIRST_JOB, the study's first job, which jobs_prelock.json must list
    (so the export it was built from reaches back to the study's start).
  - Draft 10 (FACTS10.md sections 3-5; round 7): CODE_SHA, the SHA-256 of the code folder's Python files, which every
    job script checks (C's MF1, K's must-fix); HASHES, what the two full content hashes jobs must record (the
    environment's and both model folders' contents, measured; CODE_SHA; the quick listings of the model folders, which
    every GPU job checks); SCRIPTS' entry for jobs/hashes_run.sbatch; LIMITS, each part's time limit (C's S2), and
    REH_TIME, the continuation rehearsal's; RESCORE_SHA, lcd_rescore.py's SHA-256 (C's S3); and, for the rehearsal
    only, REH_SCRIPTS and REH_CODE_DIR (C's S7).
  While any of these reads PENDING (REH_SCRIPTS aside), the reader refuses to run (pending()).
- From the addendum written by lcd_c.py: H and the order. The reader rebuilds the addendum with lcd_c.build() from the
  checks' files and requires it to be identical, so section 5's rule, the counts, the input hashes and the checks'
  configurations are all checked again. The checks' job ids, states and output paths must be jobs_prelock.json's. An
  addendum that differs voids the test.
- In the config: paths only. A config that gives seeds, a horizon, an order or bar (a) that disagree is refused.

Which statistic decides which reading (section 4).
- "Beats" and "Loses": the one-sided paired permutation test (perm_swaps, perm_test). The first test of the order, H1,
  is a gate at one-sided .025. The tests after it (H3 and H2; H2 alone under section 5's step 3) are read by Holm's
  step-down at .025 for their family, in each direction (holm_levels). Every other comparison uses .025.
- "Matches", "Not worse by more than .05" and the "(worse, by less than .05)" qualifier: the bootstrap interval
  (boot_weights, interval), which is also reported with every comparison. Beside these readings the output prints
  COVERAGE.

Jobs (section 6).
- Every held-out job is submitted by lcd_submit.py, which runs sbatch with --no-requeue and appends a record (job id,
  method, seed, part, output path, scontrol's TresPerNode and Features, the sbatch line, the script's SHA-256, the
  time) to the submission record at submit time. A job that lcd_submit.py submitted but could not record gets a dated
  hand entry (lcd_submit.py --hand): the output lists it, it counts as an attempt, and its GPU type is not taken from
  it.
- After the runs, a committed sacct export (section 7.6's command: -D, so each run of a requeued job is a row, from
  EXPORT_START to now, with NodeList and, draft 10, Timelimit) gives each job's state, submit, start, end and elapsed
  times, time limit, WorkDir and node. An export that lacks a job of jobs_prelock.json does not cover the study's
  window: the reader refuses it (draft 9, round 6 C's M3). held_jobs() reconciles the two by job id:
  - every recorded job is in the export under the held-out name and, unless it is a hand entry, was recorded within
    RECORD_WINDOW minutes of its Submit;
  - every recorded job ran the locked script (its recorded SHA-256 is SCRIPTS' for its method and part) in the locked
    code folder (every run's WorkDir is CODE_DIR) (draft 9, round 6 C's M1);
  - a recorded GPU job's Features, scontrol's echo of the constraint, is its sbatch line's constraint, or "" when
    scontrol showed none (draft 9, round 6 K's M2: a record that contradicts itself);
  - every job of the study in the export (named evidence-..., run in the study's folder /scratch/USER/evid, or with no
    WorkDir) is in the record if it was submitted at or after the lock, and in jobs_prelock.json if before; every
    other job submitted after the lock is another project's, listed and counted, not read;
  - a job of jobs_prelock.json has no run submitted or started at or after the lock (draft 9, round 6 K's M3: a requeue
    after the lock), the held arrays excepted, whose rows are checked as below;
  - the held arrays (HELD_ARRAYS) never ran: each of their rows is PENDING, or CANCELLED after 0 minutes;
  - each role of jobs_prelock.json has its state there in the export too.
  Any failure voids the test. In a reading (not a test call) the record must also have only grown by appending in its
  committed history (record_history, append_only).
- jobs_prelock.json is rebuilt by build_prelock() from the spec and the export taken at the lock (the config's
  prelock_spec and prelock_sacct), and must equal the rebuild; its export_sha256 must be that export's (draft 9, round
  6 C's S4). Otherwise the test is void.
- A job ran on the named GPU (draft 9) when its TresPerNode is exactly gres/gpu:GPU:1, its recorded sbatch line
  carries --constraint=GPU_CONSTRAINT (constraint_of), its Features is GPU_CONSTRAINT, and it ran on a node of
  GPU_NODES (a run cancelled before it started, 0 minutes, has no node and is not held to it). A hand entry has none
  of these. A seed enters the cost figures only if every job counted in its cost (its completed jobs and their
  continuations; draft 10) ran on the named GPU.
- Parts that run longer than one job (draft 9; draft 10, FACTS10.md section 4): every job has its part's limit
  (LIMITS: measuring runs 2 hours, the reference shift 1 hour, outcome runs 5 hours, every other GPU part 8 hours,
  the CPU jobs 1 day), and a job cut off by it ends TIMEOUT; the next job of the part continues in the same folder
  (numeric.py resumes from its saved parts and refuses other settings). Such a TIMEOUT, its Timelimit in the export
  the part's limit and its Elapsed at least that limit less one minute, is a continuation (continued()). A part is
  valid with one COMPLETED job, the last of the part, at most ATTEMPTS jobs of the part that are not continuations
  (the completed one included), at most CHAIN jobs in all, every job given the configured path (draft 10, round 7
  K's must-fix), and no two of its jobs running at once (draft 10, C's MF3: from the export's Start and End). A
  seed's cost is its completed jobs' and their continuations' minutes; failed attempts are listed apart (draft 10,
  C's S1).
- Output paths are compared after resolving both against the config's folder (resolve(); draft 8, FACTS8.md 1.5), so
  an absolute and a relative spelling of one path match.
- Each completed job writes the list of the files it wrote (sha256sum, written_by_<job id>.sha256), and every file read
  from a run must be in the list of its part's completed job, with its SHA-256 (check_written).
- The full content hashes (draft 10; FACTS10.md section 3): two CPU jobs of jobs/hashes_run.sbatch, one ended before
  any other recorded job was submitted, one submitted after every other recorded job ended, each recording the
  environment's, both model folders' and the code's content and the models' quick listings in hashes.txt; each must
  equal HASHES, or the test is void (hashes_check).
- Rescoring (section 7.5; lcd_rescore.py, draft 9) is reported only: the config names the in-run files, and a
  rescoring job that writes into a configured run path voids the test (rescore_apart). Draft 10 (round 7 C's S3, K's
  should-fix): the report is marked not counted unless its one completed job started after every run's job ended,
  its agreement file is in that job's list, and it was made by RESCORE_SHA's lcd_rescore.py (rescore_notes); the
  runs it found not done are listed.
- jobs_prelock.json is built by this file's --prelock mode (build_prelock(), draft 8; FACTS8.md 1.1) from the export
  taken at the lock, with study_job(), the rule held_jobs() applies, so no second copy of the rule exists. Each listed
  id is a bare job number (prelock() refuses another; FACTS8.md 1.2).

Order of work.
- Every input is opened, checked against its hash in the manifest, and validated before anything is printed. The
  output is then written at once.
- A run counts as failed if any of its files is absent from the manifest (none of its files is then opened), or if it
  fails validation: keys, ids, reply counts, 0/1 values, finite numbers, made_with (numeric.py's keys, section 3's
  values, the split the runs read, and the scores file tied to its measuring run), the reference shift's made_with
  (its look run, and lcd_ref.json fixed at the lock), run configuration, training problems, or its job record (one
  completed job a part, written to the configured path, at most ATTEMPTS jobs a part that are not continuations and
  CHAIN in all, none after the completed one, and every file read in its completed jobs' lists of written files).
  Every test or bar that needs a failed run does not beat.
- The answered share at H of each outcome seed's greedy replies, over the kept probes, is printed as a report (section
  2; draft 8, FACTS8.md section 3): the outcome is read at 1,024 tokens. Draft 9 (round 6 K's nit) prints it again on
  each primary test's line.
- Beside the addendum's E[m] (at the 100-update check's c), the output prints E[m] at the length check's c = 16, the
  locked training regime's (LENGTH_C; section 2; round 6 K's M1).
- Each invocation appends a start line and an end line to lcd_read.log beside the config. The lines carry the
  SHA-256 of this file, lcd_c.py, the config, the manifest, the addendum and the output. The output itself carries no
  hash of this file or of lcd_c.py, so that a fix that changes nothing else leaves it byte-identical (section 7.7);
  the command line prints the two hashes after it.

Config. A path is relative to the config's folder unless it is absolute. Every file opened must be in the manifest,
the config included under its file name.
{
  "manifest": "lcd_manifest.json", "manifest_commit": "command line" (draft 12: the commit that holds the manifest is
  the reading's second argument, a full 40-character id, since the config is itself in the manifest; "synthetic" for
  test sets),
  "held_split": "split_lcd_held.json", "kept_split": "split_lcd_held_kept.json" (lcd_dedup.py's KEPT_SPLIT, the
  split the held-out runs read), "dedup": "dedup_lcd.json", "addendum": "lcd_addendum.json",
  "jobs_prelock": "jobs_prelock.json", "prelock_spec": the spec --prelock read at the lock, "prelock_sacct": the
  export taken at the lock (draft 9), "submissions": "submissions.jsonl", "sacct": "sacct_held.txt",
  "ref": "lcd_ref.json", "lock_bundle": "lcd_lock.json",
  "timestamp": "lcd_timestamp.json" or null, "rescore": "rescored/rescore_agreement.json" or null (a report, in the
  rescoring job's output folder; draft 10),
  "hashes": {"before": "hashes_before/hashes.txt", "after": "hashes_after/hashes.txt"} (draft 10, each in its hashes
  job's output folder),
  "check100": run folder, "check200": run folder or null,
  "outcome": {"41": run folder, "42": ..., "43": ...},
  "look": {"21": {"measure": measuring-run folder, "scores": look file}, ...}, "shuffled": as "look",
  "short": {"51": run folder, ...}, "random": {"31": look file, ...}, "more64": {"61": look file, ...},
  "heat05": {"64": ...}, "heat07": {"67": ...}, "llama": {"44": run folder, ...},
  "whole": {"71": run folder, ...}, "refshift": {"21": refshift file, ...}
}
Every run path names the in-run files, never rescored copies. The rehearsal's config is described in rehearse(), the
builder's spec in build_prelock().
Exit status: 0 read; 1 void (every test counts as "does not beat"); 2 refused (nothing read); 3 reader error
(nothing read). The rehearsal: 0 every check passes under its own settings; 1 some fail; 2 refused (among others: a
method, the draft jobs_prelock.json, the export or the submission record not given); 3 reader error. The builder: 0
written; 2 refused (nothing written).
"""
import datetime
import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lcd_c  # noqa: E402

# ---------------------------------------------------------------- fixed at the lock
BOOT_SEED, DRAWS, MARGIN = 0, 4000, 0.05
PERM_SEED, PERMS, ALPHA = 1, 4000, 0.025  # section 4's permutation test, which decides Beats and Loses
# Rivals whose scores enter the swap as within-seed mid-ranks: the reference shift (a log-probability). Section 7.1's
# scale null chose raw scores for the Llama group (llama, whole, whole_greedy) and the bar (b) group in draft 5's run;
# test_reader.py checks this tuple against its selection. The rule was declared before that run and is kept.
RANKED = ("refshift",)
MARKS = (2, 4, 8, 16)
BAR_A = 0.70  # the author's value, Sun 2026-12-20 00:31 EST, before the lock and before any held-out data (PLAN_v7 had .75)
SEEDS = {"outcome": (41, 42, 43), "look": (21, 22, 23), "shuffled": (21, 22, 23), "short": (51, 52, 53),
         "random": (31, 32, 33), "more64": (61, 62, 63), "heat05": (64, 65, 66), "heat07": (67, 68, 69),
         "llama": (44, 45, 46), "whole": (71, 72, 73), "refshift": (21, 22, 23)}
LOCKED = {"held_split": "4f9a30f563d3e64681cdf46bdf6744b8e862ea8e4af02e64086d24b0dfa349e0",
          "dedup": "32a24e42105c9a83777a4b0d9eb9fdc0c4964cb41ba6fac9cd22a1b016aae495", "jobs_prelock": "5fa9dac87ce49ac42239f9aae8621d6b00e0f8fb211b8424f9f084b99c9d472b",
          "lcd_c": "1310c7eb4f9033b8ea97c681739a98679c8e04d11d9b70cdc96e4eb4efbfd31a",
          "lcd_ref": "6eb9ed3a21ff0aef42ed46185fa8f8005cf030da022da873f0fc0dcca221f2b8"}
# The GPU every held-out GPU job requests (section 3; FACTS8.md section 2): A100 80 GB. Explorer's A100 nodes are 40 GB
# (d1026) and 80 GB (d1028, d1029); TresPerNode reads gres/gpu:a100:1 on both, so the type alone does not name the
# memory. The 80 GB nodes are selected by --constraint=a100@80g, which the recorded sbatch line carries.
GPU = "a100"                  # the type in scontrol's TresPerNode (gres/gpu:a100:1)
GPU_CONSTRAINT = "a100@80g"   # the --constraint in the recorded sbatch line (scontrol's Features shows it too)
# Draft 9 (FACTS9.md section 2): the nodes whose AvailableFeatures carry a100@80g (d1026, the 40 GB node, has no such
# feature), as the export's NodeList names them; round 6 C's S1.
GPU_NODES = ("d1028", "d1029")
# Draft 9 (FACTS9.md sections 2 and 3; round 6 C's S7): the fixed partitions, as lcd_submit.py requires them on its
# command line. gpu's maximum is 8:00:00; short (CPU) allows 2 days.
GPU_PARTITION, CPU_PARTITION = "gpu", "short"
# Draft 10 (FACTS10.md section 4; round 7 C's S2): each part's time limit, its --time on lcd_submit.py's command line
# (it refuses another) and its Timelimit in the export: the measuring runs 2 hours, the reference shift 1 hour, the
# outcome runs 5 hours, every other GPU part 8 hours (the partition's maximum), rescoring and the full content hashes 1
# day on short. A part that overruns its limit continues in its next job (continued()).
LIMITS = {"outcome_run": "05:00:00", "whole_run": "08:00:00", "llama_run": "08:00:00", "short_run": "08:00:00",
          "look_measure": "02:00:00", "look_step": "08:00:00", "shuffled_measure": "02:00:00",
          "shuffled_step": "08:00:00", "random_step": "08:00:00", "more64_step": "08:00:00", "heat05_step": "08:00:00",
          "heat07_step": "08:00:00", "refshift_step": "01:00:00", "rescore_run": "1-00:00:00",
          "hashes_run": "1-00:00:00"}
# Draft 10 (FACTS10.md section 5; round 7 C's MF4): the continuation rehearsal's limit, which lcd_submit.py accepts only
# with --rehearse, for a GPU part: a rehearsal job cut off at it (Elapsed at least 9 minutes) is a continuation.
REH_TIME = "00:10:00"
ATTEMPTS = 3   # jobs of one part that are not continuations: the first and two reruns (section 6)
CHAIN = 6      # jobs of one part in all, continuations included: 48 GPU-hours at the 8-hour limit, three times the two
#                jobs the longest part (Llama, about 8.5 to 9 hours; FACTS9.md section 3) needs
# Draft 9 (round 6 C's M1): the SHA-256 of every held-out job script, and the code folder (WorkDir) every held-out job
# runs in, the user's name replaced by USER (draft 12: math-56f735b, since the lock commit, which holds this file, cannot
# be named in it; FACTS10.md section 2). Draft 10 adds jobs/hashes_run.sbatch. Filled at the lock (section 7.6).
SCRIPTS = {"outcome_run": "e6d6313414b11687f5c95f04f64b0c3443b1293fbb9cfd620a417ea10bba30f0", "whole_run": "197d3ce4210f503459290ab3fe40e207dd09d339bb266b9e1a37eef9f0a0837b", "llama_run": "d0a248c006b10311ebf60720ebeb502635c89f2915acb91fef62f519a2fae9b9", "short_run": "bcd2f7255864f30c2d25ab49894f83217d2da575791cda9ca0de1adfc81c5df7",
           "look_measure": "50ff685490ad5455b8a5a9a63dd5ecd00da880be5d33bf26b6baf9d9069d1c68", "look_step": "7fdeb0904fcfd52ac2660731aa68f92e5b5248bf9ed9b58f3a29c4537c0ea796", "shuffled_measure": "67ebabf9bd4d94e4a41bf6ac67ba1cc3d0701c7c80e7b28c74278cd481664406",
           "shuffled_step": "209521e3b82d1e3c90ab4665fc507a937065e69ccc7a9b7890722cb71f140869", "random_step": "9d2f4772782767bc80ee85b8d38712e757a84dc98b4456bea7ec8d3641409202", "more64_step": "43e737afd992225c9664e0c55f31b52a4549819681d024123284626f6937a847", "heat05_step": "04c228ef97421eb0022d6147d9268d11d46e41aeb3588e266a0a2826f1b148e9",
           "heat07_step": "e0b9ba5180f0ec0b5c3e3f2f837bd6d95f2129ff7b352a42e864ad1cf14cba8a", "refshift_step": "ce238702c5ecb51540ce4bf8e8ad8dfda9d0541ed5518fc5bd298d365b9e202f", "rescore_run": "049cbe02878b9868ef0ecfc432b83f338b2d7cda3687d3e64a56111b4019f42f", "hashes_run": "893ab86d854291bd45efcdaa4fa442d8f3180d9ac9dae17b8d88d26ce58002ca"}
CODE_DIR = "/scratch/USER/evid/code/math-56f735b"  # draft 12 (the final check's S6): fixed, not the lock commit's id
CODE_DIR_FORM = r"/scratch/USER/evid/code/[^/]+"  # what a code folder looks like (the rehearsal checks the form)
# Draft 10 (FACTS10.md section 3; round 7 C's MF1 and K's must-fix): the content of the code every job imports.
# CODE_SHA is the SHA-256 of
#   cd $CODE_DIR && find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum
# which every job script checks at its start (continuations included) and the full content hashes job records.
# HASHES: what the two full content hashes jobs (jobs/hashes_run.sbatch, before the first held-out GPU job and after
# the last held-out job) must record, line by line in hashes.txt. The three trees were measured on 2026-12-19
# (FACTS10.md section 3): the environment by
#   cd -P /projects/MLIRLab/mistill/envs/mistill && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum
# (28,484 files, 207 s) and each model folder by the same with find -L (links followed): Qwen3-4B 42 files, 7.6 GB,
# 53 s; Llama-3.1-8B-Instruct 14 files, 15 GB, 94 s. The code and the two quick listings, which every GPU job checks
# for the model folders it loads (find -L DIR -type f -printf '%P %s %T@\n' | sort | sha256sum), are filled at the
# lock.
CODE_SHA = "bee502ff8c1b5b7d3b404a22a515b87649ee4ac5c3ad9e9d74e62963af6b5fd9"
HASHES = {"environment": "1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12",
          "qwen": "3ac04e184ae7b4d74d6c98718ca61d93563394474761c27f1de1760df085ac54",
          "llama": "c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f",
          "code": CODE_SHA, "qwen_listing": "c1a7892ca9ca1c9fc38378f8551370736a26ae9a9309c1dd619b75838ddf3609",
          "llama_listing": "d9c4ef4864247fa3b2d1facfa12e04ae99be21b2d78cf24b01c9cc26edb5ded3"}
# Draft 10 (round 7 C's S3): lcd_rescore.py's SHA-256, as jobs/rescore_run.sbatch checks it (RESCORE_SHA there); the
# rescoring report counts only an agreement file whose made_with names it. Filled at the lock.
RESCORE_SHA = "6ffbcdd406185dc437cdc736c6a9e4cdd5298c120780596162e7e7bf62d48e98"
# Draft 10 (FACTS10.md section 5; round 7 C's S7): the continuation rehearsal's own scripts and code folder. REH_SCRIPTS
# is filled on Explorer before the rehearsal's first submission (section 7.1, rehearsal step 3), from the scripts as
# they are then (their CODE_SHA and QWEN_LIST filled for the rehearsal's code folder); lcd_submit.py --rehearse refuses
# while one reads PENDING, and the rehearsal reader checks each recorded job against it. REH_CODE_DIR is the deployed
# code (FACTS10.md section 2: commit 56f735b, deployed as math-56f735b). Neither is a held-out value.
REH_SCRIPTS = {"whole_run": "PENDING", "rescore_run": "PENDING", "hashes_run": "PENDING"}
REH_CODE_DIR = "/scratch/USER/evid/code/math-56f735b"
# Draft 9 (FACTS9.md section 2; round 6 C's S5): the locked interpreter, which lcd_submit.py requires as PYTHON; the
# SHA-256 of the file it resolves to (Python 3.11.16); and the SHA-256 of its environment's 76 distributions as sorted
# name==version lines (env_freeze.txt), which every job script checks at its start.
PYTHON_PATH = "/projects/MLIRLab/mistill/envs/mistill/bin/python"
PYTHON_SHA = "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94"
ENV_SHA = "6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99"
# Draft 9 (FACTS9.md section 2; round 6 C's M3): the study's first job (zero, submitted 2026-12-10 12:37:57) and the
# start of section 7.6's export window. jobs_prelock.json must list FIRST_JOB.
FIRST_JOB = "12569521"
EXPORT_START = "2026-12-10T00:00:00"
LENGTH_C = 16  # the length check's c, the locked training regime's (section 2; FACTS8.md section 3; round 6 K's M1)
# numeric.py at 30d4394: a look file's made_with "measured" is the SHA-256 of the measuring run's noise_sums.pt, and
# its made_with has exactly these keys (the --at 0 files too). refshift_v4.py writes REF_MADE_WITH.
MEASURED_FILE = "noise_sums.pt"
MADE_WITH = ("measured", "rate", "like", "split", "random", "heat", "n", "seed", "max_new")
REF_MADE_WITH = ("measured", "rate", "like", "reference")
REF_PREFIX = "6eb9ed3a21ff0aef"  # lcd_ref.json's SHA-256 begins so (FACTS section 1); LOCKED["lcd_ref"] must too
COVERAGE = 0.924  # the interval's coverage of 0 under section 7.1's null at the planned design, three places
BASE_RATE_JOB = "12711767"
# This study's two arrays held on purpose since 12-10 (evidence-w2s and evidence-chq; FACTS7.md section 2, FACTS8.md
# 1.3): listed in jobs_prelock.json with probes "none", never released. Each of their rows in the export must be
# PENDING, or CANCELLED after 0 minutes (held_jobs); lcd_submit.py does not count them as running study jobs.
HELD_ARRAYS = ("12631583", "12631591")
QWEN, LLAMA, LR, CFG = lcd_c.QWEN, lcd_c.LLAMA, lcd_c.LR, lcd_c.CFG
LIKE = 5e-5        # the look's --like, recorded in made_with
PARTS = {"outcome": ("run",), "whole": ("run",), "llama": ("run",), "short": ("run",), "look": ("measure", "step"),
         "shuffled": ("measure", "step"), "random": ("step",), "more64": ("step",), "heat05": ("step",),
         "heat07": ("step",), "refshift": ("step",)}
ONE_FILE = ("random", "more64", "heat05", "heat07", "refshift")
CPU_METHODS = ("rescore", "hashes")  # CPU jobs on the short partition, seed "-" and part run (draft 9; draft 10)
RIVAL = {"H1": "short", "H3": "shuffled", "H2": "llama"}
BAR_B = ("more64", "heat05", "heat07", "random", "refshift", "short_end")
REPORTED = ("whole", "whole_greedy")
NAME = {"look": "look", "shuffled": "shuffled-reward look", "short": "matched short run",
        "short_end": "end-only short run (64 replies at update 16)", "random": "random direction",
        "more64": "64 more starting replies", "heat05": "T = .5", "heat07": "T = .7", "llama": "Llama end share",
        "whole": "whole Qwen run, 64 replies at H", "whole_greedy": "whole Qwen run, greedy pass at H",
        "refshift": "reference shift", "outcome": "Qwen outcome run", "look_m16": "look, mark 16 alone",
        "short_m16": "short run, update 16 alone (16 replies)", "llama_greedy": "Llama greedy pass at H",
        "more64_answered": "answered share of 64 starting replies", "refshift_at0": "reference log-prob at mark 0"}
AREA_ROWS = ("look", "short", "shuffled", "llama", "more64", "heat05", "heat07", "random", "refshift", "short_end",
             "whole", "whole_greedy")
EXPL_ROWS = ("look_m16", "short_m16", "llama_greedy", "more64_answered", "refshift_at0")
WORDS = {
    "H1": {"Beats": "Abstract: before any weight update, the look ranks held-out never-right problems "
                    "(deduplicated; failed by the starting greedy reply) by whether GRPO training on the problems "
                    "the model sometimes solves (1,754, plus 4 never solved and mostly unanswered) fixes them (a "
                    "greedy reply passing within 1,024 tokens), better than a short training run of the same model "
                    "that spends the same replies.",
           "Matches": '"Matches an equal-reply short run (within +-.05)."',
           "Not worse by more than .05": '"Not shown to beat an equal-reply short run; not worse by more than .05."',
           "Not shown to differ": '"Not shown to differ from an equal-reply short run."',
           "Loses": "The paper leads with the failure."},
    "H3": {"Beats": "The ranking depends on which replies the reward pays: more than sharpening.",
           "Matches": '"A sharpening forecast: the reward\'s assignment adds less than .05."',
           "Not worse by more than .05": "Unresolved.",
           "Not shown to differ": "Unresolved: may read sharpening; title and claim say nothing about the reward.",
           "Loses": "Not reward-specific, and the paper says so."}}
REQUIRED = ("manifest", "manifest_commit", "held_split", "kept_split", "dedup", "addendum", "jobs_prelock",
            "prelock_spec", "prelock_sacct", "submissions", "sacct", "ref", "lock_bundle", "check100")
CONFIG_KEYS = set(REQUIRED) | {"timestamp", "rescore", "check200", "hashes", "lambda", "amendment43"} | set(SEEDS)
# Amendment 4.1 (Sun 2026-12-20; PROTOCOL.md section 7.8): the rival parts that may run on the Lambda box, its node,
# the hashes its pair of full content hashes jobs is held to (the box holds no Llama folder), and the config's
# optional "lambda" entry. Without that entry the reader is draft 12's, output for output.
LAMBDA_METHODS = ("more64", "heat05", "heat07", "short")
LAMBDA_NODE = "lam1"
LAMBDA_HASHES = ("environment", "qwen", "code", "qwen_listing")
LAMBDA_KEYS = ("submissions", "sacct", "hashes", "amendment")
# Amendment 4.2 (Mon 2026-12-21; PROTOCOL.md section 7.9): Llama's and the whole run's parts may run on the box too,
# once the box holds the Llama folder. The "lambda" entry then has "amendment42" (lcd_amend42.json). With it the box's
# hashes job after its runs is held to all of HASHES (llama lines included); its job before them (it ran when the box
# held no Llama folder) stays held to LAMBDA_HASHES. Without "amendment42" the reader is 4.1's, output for output.
LAMBDA42_METHODS = ("llama", "whole")
# Amendment 4.3 (Tue 2026-12-22; PROTOCOL.md section 7.10): a hashes job's environment line may differ from
# HASHES["environment"] only by Python bytecode caches written after the lock. The config's optional "amendment43"
# ({"record": lcd_amend43.json, "envcheck": {name: folder}}) names, per hashes job (ENVCHECK_KEYS), a folder holding
# that environment's listing as the job's command printed it (ENV_LISTING, sha256sum's lines) and the paths beyond the
# lock's listing (ENV_EXTRA). The line passes only if the listing hashes to the job's line, every extra path is a
# listed .pyc in a __pycache__ folder whose source .py is listed and not extra, no path is listed twice, and the
# listing without the extra lines hashes to HASHES["environment"]. No other line has any allowance. Without
# "amendment43" the reader is 4.2's, output for output.
ENVCHECK_KEYS = ("before", "after", "lambda_before", "lambda_after")
ENV_LISTING = "env_now.sha256"
ENV_EXTRA = "extra_files.txt"
PYC = re.compile(r"(?P<dir>\./(?:[^/\n]+/)*)__pycache__/(?P<mod>[^/.\n]+)\.cpython-311(?:\.opt-[12])?\.pyc")
HASH_JOBS = ("before", "after")  # the config's "hashes": {"before": hashes.txt path, "after": ...} (draft 10)
DECISION_KEYS = {"horizon", "order", "bar_a", "seeds"}
ROLES = ("base-rate", "check100", "check200")
PROBES = ("base-rate", "development", "none", "held-out")
# The scheduler export (section 7.6's command; draft 9 adds NodeList, round 6 C's S1, and fixes the window, C's M3;
# draft 10 adds Timelimit, FACTS10.md section 4):
#   sacct -P -D -S 2026-12-10T00:00:00 -E now
#         --format=JobID,JobName,State,Submit,Start,End,Elapsed,AllocTRES,WorkDir,NodeList,ExitCode,Timelimit
# (FACTS section 1; sacct_sample.txt, whose ten fields lack NodeList and Timelimit). Its times are the cluster's local
# time, US Eastern. A step row's Timelimit is empty.
SACCT_FIELDS = ("JobID", "JobName", "State", "Submit", "Start", "End", "Elapsed", "AllocTRES", "WorkDir", "NodeList",
                "ExitCode", "Timelimit")
SACCT_COMMAND = ("sacct -P -D -S " + EXPORT_START + " -E now --format=" + ",".join(SACCT_FIELDS))
# A job id: 12631591, an array task 12631591_3, a pending array 12631591_[0-49], a heterogeneous part 12631591+1.
JOB_ID = r"\d+(?:_(?:\d+|\[[^\]]*\]))?(?:\+\d+)?"
FINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
                "DEADLINE")
HELD_NAME = "evidence-lcd-held"       # lcd_submit.py names every held-out job so
REH_SUB_NAME = "evidence-reh-sub"     # lcd_submit.py --rehearse names the rehearsal's submission-path job so
# A job of this study (FACTS7.md section 2): its name begins STUDY_PREFIX, or its WorkDir lies in the study's folder
# on Explorer, /scratch/$USER/evid (the export may replace the user name by USER and changes nothing else).
STUDY_PREFIX = "evidence-"
STUDY_DIR = r"/scratch/[^/]+/evid(?:/|$)"
RECORD_WINDOW = 10            # minutes: lcd_submit.py records a job within this after its Submit in the export
REH_SEED_RANGE = (900, 999)   # the rehearsal's seeds, first and last; never section 3's
TZ_NAME = "America/New_York"
REH_METHODS = ("look", "shuffled", "random", "more64", "heat05", "heat07", "refshift", "short", "whole", "llama")


class Refuse(Exception):
    """Nothing is read: the setup is wrong; fix it and rerun."""


class Bad(Exception):
    """An input fails validation."""


class Unlisted(Exception):
    """A file absent from the manifest."""


def constants():
    """The values fixed in this file, as read() takes them. test_reader.py replaces them for synthetic sets only."""
    return {"locked": dict(LOCKED), "gpu": GPU, "constraint": GPU_CONSTRAINT, "bar_a": BAR_A,
            "base_rate_job": BASE_RATE_JOB, "measured_file": MEASURED_FILE, "coverage": COVERAGE,
            "ref_prefix": REF_PREFIX, "scripts": dict(SCRIPTS), "code_dir": CODE_DIR, "nodes": GPU_NODES,
            "first_job": FIRST_JOB, "hashes": dict(HASHES), "rescore_sha": RESCORE_SHA,
            "reh_scripts": dict(REH_SCRIPTS), "reh_code_dir": REH_CODE_DIR, "lambda_node": LAMBDA_NODE}


def pending(K):
    """The fixed values that still read PENDING. The reader refuses while any does; test_reader.py --locked requires
    none in this file's own values. REH_SCRIPTS (the rehearsal's) is not among them."""
    out = [f"LOCKED['{k}']" for k, v in K["locked"].items() if v == "PENDING"]
    out += [f"SCRIPTS['{k}']" for k, v in K["scripts"].items() if v == "PENDING"]
    out += [("CODE_SHA" if k == "code" else f"HASHES['{k}']") for k, v in K.get("hashes", {}).items()
            if v == "PENDING"]
    return out + [name for name, key in (("GPU", "gpu"), ("GPU_CONSTRAINT", "constraint"),
                                         ("MEASURED_FILE", "measured_file"), ("COVERAGE", "coverage"),
                                         ("CODE_DIR", "code_dir"), ("RESCORE_SHA", "rescore_sha"))
                  if K.get(key) == "PENDING"]


def user_path(p, user=None):
    """A path as the export may print it, the user's name in /scratch/<user>/ replaced by USER and normalized (draft
    9): /scratch/someone.x/evid/code/math-92c4a57 and /scratch/USER/evid/code/math-92c4a57/ give the second without
    its slash. Draft 10 (round 7 C's nit): with user, only that name (or USER) is replaced, so a folder of another user
    keeps its name and does not match the study's."""
    if not p:
        return p
    q = posixpath.normpath(p)
    if user is None:
        return re.sub(r"^/scratch/[^/]+(?=/|$)", "/scratch/USER", q)
    return re.sub(rf"^/scratch/(?:{re.escape(user)}|USER)(?=/|$)", "/scratch/USER", q)


def scratch_user(p):
    """The user name in a /scratch/<user>/... path ("" for USER or another path)."""
    m = re.match(r"^/scratch/([^/]+)(?=/|$)", posixpath.normpath(p or "/"))
    return "" if not m or m.group(1) == "USER" else m.group(1)


def gpu_name(K):
    """The named GPU as the output prints it: its TresPerNode type and its constraint (A100 80 GB at the lock)."""
    return f"{K['gpu']} by constraint {K['constraint']}"


# ---------------------------------------------------------------- small helpers
def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    try:
        with open(p, "rb") as f:
            return sha(f.read())
    except OSError:
        return None


def _no_constant(x):
    raise ValueError(f"non-finite number {x}")


def parse(b, name):
    """A file's contents: text for .txt (the scheduler export) and .sha256 (a job's list of written files), a list of
    objects for .jsonl, else JSON."""
    text = name.endswith((".txt", ".sha256"))
    try:
        if text:
            return b.decode("utf-8")
        if name.endswith(".jsonl"):
            return [json.loads(x, parse_constant=_no_constant) for x in b.splitlines() if x.strip()]
        return json.loads(b, parse_constant=_no_constant)
    except (ValueError, UnicodeDecodeError) as e:
        raise Bad(f"{name}: not valid {'text' if text else 'JSON'} ({type(e).__name__})")


def need(cond, msg):
    if not cond:
        raise Bad(msg)


def when(x, what):
    need(isinstance(x, str), f"{what}: not a time")
    try:
        t = datetime.datetime.fromisoformat(x)
    except ValueError:
        raise Bad(f"{what}: not an ISO 8601 time")
    need(t.tzinfo is not None, f"{what}: no UTC offset")
    return t


def eastern():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(TZ_NAME)
    except Exception:
        raise Refuse("the time-zone data for US Eastern is absent, so the scheduler export's times cannot be read")


def sacct_time(x, what):
    """A scheduler time (2026-12-18T15:17:21, local), read as US Eastern."""
    need(isinstance(x, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", x) is not None,
         f"{what}: {x!r} is not a scheduler time")
    return datetime.datetime.fromisoformat(x).replace(tzinfo=eastern())


def elapsed_minutes(x, what):
    """sacct's Elapsed, [D-][HH:]MM:SS, in minutes."""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", x if isinstance(x, str) else "")
    need(m is not None, f"{what}: elapsed time {x!r} is not [D-][HH:]MM:SS")
    d, h, mi, s = (int(g) if g else 0 for g in m.groups())
    return d * 1440 + h * 60 + mi + s / 60


def id_list(x, what, unique=True):
    need(isinstance(x, list) and all(isinstance(i, str) for i in x), f"{what}: not a list of ids")
    need(not unique or len(set(x)) == len(x), f"{what}: an id repeats")
    return x


def bits(x, n, what):
    """n replies' 0/1 values; returns how many are 1."""
    need(isinstance(x, list) and len(x) == n and all(lcd_c.is01(v) for v in x), f"{what}: not {n} values of 0/1")
    return sum(int(v) for v in x)


def finite(x, what):
    need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x), f"{what}: not a finite number")
    return float(x)


def is_sha(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def norm(p):
    return os.path.normpath(p)


def resolve(p, root):
    """A path as a job or the config gives it, resolved against the config's folder root (an absolute path stays as
    it is) and normalized (draft 8; FACTS8.md 1.5: lcd_submit.py may record /scratch/.../sub/x.json where the config
    says sub/x.json)."""
    return posixpath.normpath(posixpath.join(root, p))


# ---------------------------------------------------------------- statistics
def reading(L, U, p_better, p_worse, a_better=ALPHA, a_worse=ALPHA):
    """Section 4's readings, in order; the first that holds applies. Beats and Loses come from the permutation test's
    one-sided p values (p_better: the look better; p_worse: the rival better), each against its level (.025, or the
    level Holm's step-down gives a test after H1); the other readings come from the bootstrap interval's ends L and U."""
    if p_better < a_better:
        return "Beats"
    if p_worse < a_worse:
        return "Loses"
    if -MARGIN < L and U < MARGIN:
        return "Matches"
    if L > -MARGIN:
        return "Not worse by more than .05"
    return "Not shown to differ"


def holm_levels(ps, alpha=ALPHA):
    """Holm's step-down over one family (section 4). ps: [(test, one-sided p)], in the addendum's order. The k-th
    smallest p (k = 0, 1, ...; ties in that order) faces alpha / (size - k) as long as every smaller one was below its
    level; after the first that is not, the rest face 0 (not reached). A test is rejected exactly when its p is below
    its level. Returns {test: level}."""
    order = sorted(range(len(ps)), key=lambda k: (ps[k][1], k))
    out, going = {}, True
    for k, i in enumerate(order):
        t, p = ps[i]
        lvl = alpha / (len(ps) - k) if going else 0.0
        out[t] = lvl
        going = going and p < lvl
    return out


def pair_table(s, y):
    p, q = s[y == 1][:, None], s[y == 0][None, :]
    return (p > q) + .5 * (p == q)


def auc(s, y):
    """ROC area with ties counted half, and the share of solved-unsolved pairs tied."""
    p, q = s[y == 1][:, None], s[y == 0][None, :]
    return float(((p > q) + .5 * (p == q)).mean()), float((p == q).mean())


def boot_weights(y, fam, draws=DRAWS, seed=BOOT_SEED):
    """Stratified family-cluster bootstrap (section 4). Families holding a solved probe and families holding none are
    each resampled with replacement to their own count. Every probe carries its family's draw count. With every
    family a single probe this is the stratified probe bootstrap. Returns the weights, draws x probes."""
    labels = list(dict.fromkeys(fam))  # families in probe order
    index = {f: k for k, f in enumerate(labels)}
    fi = np.array([index[f] for f in fam], dtype=int)
    has_pos = np.zeros(len(labels), bool)
    has_pos[fi[np.asarray(y) == 1]] = True
    rng = np.random.default_rng(seed)
    Wf = np.zeros((draws, len(labels)))
    for stratum in (np.flatnonzero(has_pos), np.flatnonzero(~has_pos)):
        k = len(stratum)
        if k == 0:
            continue
        pick = rng.integers(0, k, (draws, k))
        flat = (pick + k * np.arange(draws)[:, None]).ravel()
        Wf[:, stratum] = np.bincount(flat, minlength=draws * k).reshape(draws, k)
    return Wf[:, fi]


def draw_areas(s, y, W):
    """A score's ROC area in every draw: the pair table weighted by the drawn counts."""
    T = pair_table(s, y)
    Wp, Wn = W[:, y == 1], W[:, y == 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((Wp @ T) * Wn).sum(1) / (Wp.sum(1) * Wn.sum(1))


def mean_area(vectors, y):
    return float(np.mean([auc(v, y)[0] for v in vectors]))


def interval(look, rival, y, W):
    """look, rival: per-seed score vectors. The difference of mean areas, its 2.5th and 97.5th percentiles over the
    draws, and the number of draws left out because they lack a class (possible only when every family holds a solved
    probe); the output prints that number when it is not 0."""
    dl = np.mean([draw_areas(v, y, W) for v in look], 0)
    dr = np.mean([draw_areas(v, y, W) for v in rival], 0)
    ok = np.isfinite(dl) & np.isfinite(dr)
    L, U = np.percentile((dl - dr)[ok], [2.5, 97.5])
    return mean_area(look, y) - mean_area(rival, y), float(L), float(U), int((~ok).sum())


def midranks(v):
    """Within-seed mid-ranks divided by the count: tied scores share their mean rank. The order within the vector,
    and so its ROC area, is unchanged, and a strictly increasing transform of v leaves them unchanged."""
    v = np.asarray(v, float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return (top - (cnt - 1) / 2)[inv.ravel()] / len(v)


def perm_swaps(fam, perms=PERMS, seed=PERM_SEED):
    """Section 4's permutations. In each, every family is swapped (1) or not (0) with probability 1/2, independently,
    and every probe carries its family's value. With every family a single probe, probes are swapped alone. Returns
    perms x probes."""
    labels = list(dict.fromkeys(fam))  # families in probe order
    index = {f: k for k, f in enumerate(labels)}
    fi = np.array([index[f] for f in fam], dtype=int)
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, (perms, len(labels))).astype(float)[:, fi]


def swap_coef(a, b, y):
    """One seed pair: the look's scores a and the rival's scores b. Returns (d, g) such that, after a_i and b_i are
    swapped on every probe i with s_i = 1, the look's area less the rival's is d - s.g.
    Derivation. Write c(x, z) = 1[x > z] + 1[x = z]/2 and K = (solved count) x (unsolved count). A solved i and an
    unsolved j add to the difference, times 1/K:
      s_i = 0, s_j = 0: c(a_i, a_j) - c(b_i, b_j) = D_ij        s_i = 1, s_j = 1: c(b_i, b_j) - c(a_i, a_j) = -D_ij
      s_i = 0, s_j = 1: c(a_i, b_j) - c(b_i, a_j) = E_ij        s_i = 1, s_j = 0: c(b_i, a_j) - c(a_i, b_j) = -E_ij
    that is (1 - s_i - s_j) D_ij + (s_j - s_i) E_ij, with no term in s_i s_j. Summing over the pairs:
      d = sum D / K;  g_i = sum over j of (D_ij + E_ij) / K for a solved i;  g_j = sum over i of (D_ij - E_ij) / K for
      an unsolved j.
    Exchanging a and b negates D, E, d and g, so the test is antisymmetric: p (look better) for (a, b) is p (rival
    better) for (b, a), with the same permutations."""
    pos, neg = y == 1, y == 0
    K = int(pos.sum()) * int(neg.sum())

    def c(x, z):
        return (x[:, None] > z[None, :]) + .5 * (x[:, None] == z[None, :])
    D = c(a[pos], a[neg]) - c(b[pos], b[neg])
    E = c(a[pos], b[neg]) - c(b[pos], a[neg])
    g = np.zeros(len(y))
    g[pos] = (D + E).sum(1) / K
    g[neg] = (D - E).sum(0) / K
    return float(D.sum() / K), g


def perm_stats(look, rival, y, P, ranked=False):
    """The observed difference of seed-mean areas (the look's less the rival's), and its value under each
    permutation (each row of P). The k-th seed of the look is paired with the k-th seed of the rival, in section 3's
    order, and a swapped probe exchanges all its seeds at once. ranked: both methods enter as within-seed mid-ranks."""
    if len(look) != len(rival):
        raise ValueError("the look and the rival have different numbers of seeds")
    y = np.asarray(y)
    d, g = 0.0, np.zeros(len(y))
    for a, b in zip(look, rival):
        a, b = (midranks(a), midranks(b)) if ranked else (np.asarray(a, float), np.asarray(b, float))
        dk, gk = swap_coef(a, b, y)
        d, g = d + dk / len(look), g + gk / len(look)
    return d, d - P @ g


def perm_test(look, rival, y, P, ranked=False, tol=1e-12):
    """Section 4's one-sided paired permutation test. Returns the observed difference, p (the look better) and
    p (the rival better). Each p is (1 + the permutations at least as extreme as the observed difference) /
    (permutations + 1), so neither is 0. tol only absorbs rounding: distinct values of the statistic differ by at
    least 1/(2K x seeds)."""
    d, st = perm_stats(look, rival, y, P, ranked)
    k = len(st)
    return d, (1 + int(np.sum(st >= d - tol))) / (k + 1), (1 + int(np.sum(st <= d + tol))) / (k + 1)


def logit_fit(X, y, iters=100):
    """L2-penalised logistic regression (penalty |w|^2 / 2 on the slopes, intercept free), by Newton's method."""
    w = np.zeros(X.shape[1])
    pen = np.ones(X.shape[1])
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + pen * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return w


def logit_cv(features, y, folds=5, repeats=20, seed=1):
    """Cross-validated ROC area: 5 folds x 20 repeats; each repeat's area pools its out-of-fold predictions."""
    X = np.column_stack([np.ones(len(y))] + list(features))
    rng = np.random.default_rng(seed)
    areas = []
    for _ in range(repeats):
        order = rng.permutation(len(y))
        pred = np.zeros(len(y))
        for f in np.array_split(order, folds):
            tr = np.setdiff1d(order, f)
            if y[tr].min() == y[tr].max():
                continue  # a training fold with one class predicts a constant (0)
            pred[f] = X[f] @ logit_fit(X[tr], y[tr])
        areas.append(auc(pred, y)[0])
    return float(np.mean(areas))


# ---------------------------------------------------------------- what each run must be
def run_spec(kind, s, H):
    base = {"seed": s, "prompts": 16, "k": 8, "max_new": 1024, "shuffle": False}
    if kind in ("outcome", "whole", "llama"):
        d = {**base, "model": LLAMA if kind == "llama" else QWEN, "lr": LR, "steps": H,
             "eval_at": list(range(0, H + 1, 25))}
        if kind != "outcome":
            d["end_sample"] = 64
        return d
    if kind == "short":
        return {**base, "model": QWEN, "lr": LR, "steps": 16, "sample_at": list(MARKS), "sample_n": 16,
                "end_sample": 48}
    if kind == "measure":
        return {**base, "model": QWEN, "lr": 0, "steps": 16}
    if kind == "measure_shuffled":
        return {**base, "model": QWEN, "lr": 0, "steps": 16, "shuffle": True}
    raise ValueError(kind)


def files_of(meth, e, H):
    """A run's files, in the order score_run reads them."""
    if meth in ("look", "shuffled"):
        f = e["measure"].rstrip("/")
        return [f"{f}/config.json", f"{f}/steps.jsonl", e["scores"]]
    if meth in ONE_FILE:
        return [e]
    f = e.rstrip("/")
    ev = [f"{f}/evals/{u:04d}.json" for u in (0, H)]
    if meth == "outcome":
        return [f"{f}/config.json", f"{f}/steps.jsonl"] + ev
    if meth in ("llama", "whole"):
        return [f"{f}/config.json", f"{f}/steps.jsonl"] + ev + [f"{f}/end_sample.json"]
    if meth == "short":
        return ([f"{f}/config.json", f"{f}/steps.jsonl"] + [f"{f}/samples/{u:04d}.json" for u in MARKS]
                + [f"{f}/end_sample.json"])
    raise ValueError(meth)


def measured_path(e, measured_file):
    """The measuring run's file whose SHA-256 its scores file must record as made_with "measured"."""
    return f"{e['measure'].rstrip('/')}/{measured_file}"


def outs_of(meth, e):
    """Each part's configured output path, which its completed job must have written."""
    if meth in ("look", "shuffled"):
        return {"measure": e["measure"], "step": e["scores"]}
    if meth in ONE_FILE:
        return {"step": e}
    return {"run": e}


def run_config(d, spec, what):
    need(isinstance(d, dict), f"{what}: config.json is not an object")
    bad = lcd_c.config_diff(d, spec)
    need(not bad, f"{what}: configuration differs from section 3 in {', '.join(bad)}")


def made_with(d, want, keys, what):
    """A file's made_with: exactly the keys numeric.py (or refshift_v4.py) writes, and section 3's values."""
    need(isinstance(d, dict), f"{what}: not an object")
    mw = d.get("made_with")
    need(isinstance(mw, dict), f"{what}: no made_with")
    odd = sorted(set(mw) ^ set(keys))
    need(not odd, f"{what}: made_with keys are not numeric.py's ({', '.join(keys)}): "
         + ", ".join(f"{'lacks' if k in keys else 'has'} {k}" for k in odd))
    bad = [k for k, v in want.items() if not lcd_c.same(mw[k], v)]
    need(not bad, f"{what}: made_with differs from section 3 in {', '.join(bad)}")
    return mw


def look_want(meth, s):
    """The made_with values section 3 requires of a look-layout file (its keys are MADE_WITH)."""
    if meth in ("look", "shuffled", "random"):
        return {"seed": s, "heat": 1.0, "n": 16, "max_new": 1024, "random": meth == "random", "like": LIKE}
    heat = {"more64": 1.0, "heat05": .5, "heat07": .7}[meth]
    return {"seed": s, "heat": heat, "n": 64, "max_new": 1024, "random": False}


def look_mw(d, meth, s, ctx, what):
    """A look-layout file's made_with: numeric.py's keys, section 3's values, the split the runs read, and for the
    look, the shuffled look and the random direction a positive rate and a SHA-256 as measured."""
    mw = made_with(d, look_want(meth, s), MADE_WITH, what)
    need(mw["split"] == ctx["split"], f"{what}: made_with split is not the SHA-256 of {ctx['split_name']}, the split "
                                      "the runs read")
    if meth in ("look", "shuffled", "random"):
        need(finite(mw["rate"], f"{what}: made_with rate") > 0, f"{what}: made_with rate is not positive")
        need(is_sha(mw["measured"]), f"{what}: made_with measured is not a SHA-256")
    return mw


def greedy_vec(d, ids, what):
    need(isinstance(d, dict), f"{what}: not an object")
    out = []
    for i in ids:
        r = d.get(i)
        need(isinstance(r, dict) and lcd_c.is01(r.get("right")), f"{what}: probe {i} absent or its right not 0/1")
        out.append(int(r["right"]))
    return np.array(out)


def answered_share(d, ids):
    """The share of ids whose greedy reply is answered (an evaluation file's "answered", 0/1; FORMATS.txt), or None if
    a record lacks a 0/1 answered. A report (section 2; FACTS8.md section 3): it never fails a run."""
    if not isinstance(d, dict) or not ids:
        return None
    got = [d[i].get("answered") if isinstance(d.get(i), dict) else None for i in ids]
    if not all(lcd_c.is01(v) for v in got):
        return None
    return sum(int(v) for v in got) / len(ids)


def count_vec(d, ids, n, what):
    need(isinstance(d, dict), f"{what}: not an object")
    out = []
    for i in ids:
        r = d.get(i)
        need(isinstance(r, dict), f"{what}: probe {i} absent")
        out.append(bits(r.get("right"), n, f"{what}, probe {i}"))
    return np.array(out)


def look_counts(d, ids, marks, n, what, field="right"):
    need(isinstance(d.get("parts"), dict), f"{what}: no parts")
    P = d["parts"]
    own = id_list(P.get("ids"), f"{what}: ids")
    need(set(P) == {"ids"} | {f"at {u}" for u in marks}, f"{what}: marks are not {', '.join(map(str, marks))}")
    j = {i: k for k, i in enumerate(own)}
    need(all(i in j for i in ids), f"{what}: a kept probe is absent")
    out = {}
    for u in marks:
        recs = P[f"at {u}"]
        need(isinstance(recs, list) and len(recs) == len(own), f"{what}: at {u} does not match its ids")
        row = []
        for i in ids:
            r = recs[j[i]]
            need(isinstance(r, dict), f"{what}: at {u}, probe {i}: not an object")
            row.append(bits(r.get(field), n, f"{what}: at {u}, probe {i}, {field}"))
        out[u] = np.array(row)
    return out


def steps_problems(recs, n, train, what):
    """steps.jsonl: n updates of 16 problems each, every one in the split's training list (section 2)."""
    need(isinstance(recs, list) and len(recs) == n, f"{what}: not {n} updates")
    out = []
    for r in recs:
        need(isinstance(r, dict), f"{what}: an update is not an object")
        p = id_list(r.get("problems"), f"{what}: problems", unique=False)
        need(len(p) == 16, f"{what}: an update without 16 problems")
        need(all(i in train for i in p), f"{what}: an update uses a problem outside the split's training list")
        out.append(p)
    return out


def score_run(meth, s, data, ids, H, train, ctx, reh=None):
    """Validates one run's loaded files and returns its scores over ids (names starting with "_" are records, not
    scores). ctx: {"split": SHA-256 of the split the runs read, "split_name", "ref": lcd_ref.json's SHA-256 fixed at
    the lock}. reh (the rehearsal only): {"steps": the run's own update count, "eval_at": None, or the evaluations it
    lists when its length cannot show section 3's rule}; the count replaces section 3's 16 updates (measuring and
    short runs; the rehearsal passes a training run's count as H)."""
    w = f"{NAME.get(meth, meth)} seed {s}"

    def spec(kind):
        d = run_spec(kind, s, H)
        if reh:
            d["steps"] = reh["steps"]
            if "eval_at" in d and reh.get("eval_at") is not None:
                d["eval_at"] = reh["eval_at"]
        return d
    n16 = reh["steps"] if reh else 16
    if meth == "outcome":
        cfg, steps, g0, gH = data
        run_config(cfg, spec("outcome"), w)
        steps_problems(steps, H, train, f"{w}, steps.jsonl")
        return {"_g0": greedy_vec(g0, ids, f"{w}, evals 0"), "_gH": greedy_vec(gH, ids, f"{w}, evals {H}"),
                "_aH": answered_share(gH, ids)}
    if meth in ("llama", "whole"):
        cfg, steps, g0, gH, end = data
        run_config(cfg, spec(meth), w)
        steps_problems(steps, H, train, f"{w}, steps.jsonl")
        return {meth: count_vec(end, ids, 64, f"{w}, end_sample") / 64,
                meth + "_greedy": greedy_vec(gH, ids, f"{w}, evals {H}"),
                "_g0": greedy_vec(g0, ids, f"{w}, evals 0")}
    if meth == "short":
        cfg, steps, *samples, end = data
        run_config(cfg, spec("short"), w)
        steps_problems(steps, n16, train, f"{w}, steps.jsonl")
        c = [count_vec(x, ids, 16, f"{w}, samples {u}") for u, x in zip(MARKS, samples)]
        e48 = count_vec(end, ids, 48, f"{w}, end_sample")
        return {"short": sum(c) / 64, "short_end": (c[-1] + e48) / 64, "short_m16": c[-1] / 16}
    if meth in ("look", "shuffled"):
        cfg, steps, look = data
        run_config(cfg, spec("measure_shuffled" if meth == "shuffled" else "measure"), f"{w}, measuring run")
        prob = steps_problems(steps, n16, train, f"{w}, steps.jsonl")
        mw = look_mw(look, meth, s, ctx, w)
        c = look_counts(look, ids, MARKS, 16, w)
        r = {meth: sum(c.values()) / 64, "_problems": prob, "_measured": mw["measured"],
             "_reply_sha": [x.get("replies_sha256") for x in steps]}
        if meth == "look":
            r["look_m16"] = c[16] / 16
        return r
    if meth == "random":
        (look,) = data
        mw = look_mw(look, meth, s, ctx, w)
        c = look_counts(look, ids, MARKS, 16, w)
        return {"random": sum(c.values()) / 64, "_measured": mw["measured"]}
    if meth in ("more64", "heat05", "heat07"):
        (look,) = data
        look_mw(look, meth, s, ctx, w)
        r = {meth: look_counts(look, ids, (0,), 64, w)[0] / 64}
        if meth == "more64":
            r["more64_answered"] = look_counts(look, ids, (0,), 64, w, "answered")[0] / 64
        return r
    if meth == "refshift":
        (d,) = data
        need(isinstance(d, dict), f"{w}: not an object")
        need(set(d) == {"ids", "made_with"} | {f"at {u}" for u in (0,) + MARKS},
             f"{w}: keys are not ids, made_with and at 0, 2, 4, 8, 16 (refshift_v4.py's layout)")
        mw = made_with(d, {"like": LIKE}, REF_MADE_WITH, w)
        need(is_sha(mw["measured"]), f"{w}: made_with measured is not a SHA-256 (the look run it read)")
        need(finite(mw["rate"], f"{w}: made_with rate") > 0, f"{w}: made_with rate is not positive")
        need(mw["reference"] == ctx["ref"], f"{w}: made_with reference is not the SHA-256 of lcd_ref.json fixed at "
                                            "the lock")
        own = id_list(d.get("ids"), f"{w}: ids")
        j = {i: k for k, i in enumerate(own)}
        need(all(i in j for i in ids), f"{w}: a kept probe is absent")
        a = {}
        for u in (0,) + MARKS:
            v = d[f"at {u}"]
            need(isinstance(v, list) and len(v) == len(own), f"{w}: at {u} does not match its ids")
            a[u] = np.array([finite(v[j[i]], f"{w}: at {u}, probe {i}") for i in ids])
        return {"refshift": np.mean([a[u] - a[0] for u in MARKS], 0), "refshift_at0": a[0],
                "_measured": mw["measured"]}
    raise ValueError(meth)


# ---------------------------------------------------------------- jobs
def base_id(jid):
    """A scheduler id's job number: 12631591_[0-49], 12631591_3 and 12631591+1 all give 12631591."""
    return re.match(r"\d+", jid).group(0)


def sacct_rows(text, what):
    """The scheduler export (SACCT_FIELDS; one row a job, then its .batch and .extern rows; with -D, one row for each
    run of a requeued job). Returns {job id: {"job", "name", "workdir", "alloc", "runs": [{"state" (its first word:
    "CANCELLED by 123" is CANCELLED), "_t" (submit time, US Eastern), "start" (start time, or None when it never
    started: Unknown or None), "end" (end time, or None: draft 10), "minutes" (elapsed), "node" (NodeList, "" when
    none was assigned), "workdir", "timelimit" (Timelimit in minutes, or None when it is not a time, e.g. UNLIMITED;
    draft 10)}, in submit order], and the job's "state" and "minutes" (its last run's) and "_t" (its first run's)}} for
    the jobs' own rows. A job id may be an array task's or a pending array's (12631591_3, 12631591_[0-49]). A step row
    needs its job's row."""
    need(isinstance(text, str), f"{what}: not text")
    lines = [x for x in text.splitlines() if x.strip()]
    need(bool(lines) and tuple(lines[0].split("|")) == SACCT_FIELDS,
         f"{what}: the header is not {'|'.join(SACCT_FIELDS)}")
    rows, steps = {}, []
    for k, x in enumerate(lines[1:], 2):
        f = x.split("|")
        need(len(f) == len(SACCT_FIELDS), f"{what}, line {k}: not {len(SACCT_FIELDS)} fields")
        r = dict(zip(SACCT_FIELDS, f))
        jid = r["JobID"]
        if "." in jid:
            steps.append(jid.split(".")[0])
            continue
        need(re.fullmatch(JOB_ID, jid) is not None, f"{what}, line {k}: job id {jid!r} is not a scheduler job id")
        state = r["State"].split()
        need(bool(state), f"{what}: job {jid} has no state")
        st, en = r["Start"].strip(), r["End"].strip()
        node = r["NodeList"].strip()
        tl = r["Timelimit"].strip()
        run = {"state": state[0], "_t": sacct_time(r["Submit"], f"{what}, job {jid}, Submit"),
               "start": None if st in ("Unknown", "None", "") else sacct_time(st, f"{what}, job {jid}, Start"),
               "end": None if en in ("Unknown", "None", "") else sacct_time(en, f"{what}, job {jid}, End"),
               "minutes": elapsed_minutes(r["Elapsed"], f"{what}, job {jid}"),
               "node": "" if node in ("None assigned", "(null)", "None") else node, "workdir": r["WorkDir"].strip(),
               "timelimit": (elapsed_minutes(tl, f"{what}, job {jid}, Timelimit")
                             if re.fullmatch(r"(?:\d+-)?(?:\d+:)?\d+:\d+", tl) else None)}
        if jid in rows:  # sacct -D: another run of a requeued job, kept as an attempt
            need(rows[jid]["name"] == r["JobName"], f"{what}: job {jid}'s rows carry two names")
            rows[jid]["runs"].append(run)
        else:
            rows[jid] = {"job": jid, "name": r["JobName"], "workdir": r["WorkDir"], "alloc": r["AllocTRES"],
                         "runs": [run]}
    for r in rows.values():
        r["runs"].sort(key=lambda u: u["_t"])
        r.update(state=r["runs"][-1]["state"], minutes=r["runs"][-1]["minutes"], _t=r["runs"][0]["_t"])
    lost = sorted(set(steps) - set(rows))
    need(not lost, f"{what}: step rows without their job's row: {', '.join(lost)}")
    return rows


def submissions(recs, what, rehearsal=False):
    """The submission record lcd_submit.py appends to, one JSON object a job: job (numeric id), method, seed, part,
    out (the output path as lcd_submit.py was given it), tres (scontrol's TresPerNode; "" for a CPU job or when
    scontrol showed none), features (scontrol's Features, draft 8; "" likewise), sbatch (the line it ran),
    script_sha256 (the SHA-256 of the script it submitted, draft 9), recorded (when), and, for a hand entry
    (lcd_submit.py --hand), hand: why it was written by hand. In a rehearsal the seeds are the rehearsal's own, 900 to
    999, never section 3's (rescoring, draft 9, and the full content hashes, draft 10, take none), and features and
    script_sha256 may be absent (draft 7's and draft 8's lcd_submit.py did not record them). Returns {job id: record},
    in the record's order."""
    need(isinstance(recs, list), f"{what}: not one JSON object a line")
    lo, hi = REH_SEED_RANGE
    out = {}
    for k, j in enumerate(recs):
        w = f"{what}, record {k + 1}"
        need(isinstance(j, dict) and isinstance(j.get("job"), str) and re.fullmatch(r"\d+", j["job"]) is not None,
             f"{w}: no numeric job id")
        need(j["job"] not in out, f"{what}: job id {j['job']} repeats")
        m = j.get("method")
        need(m in PARTS or m in CPU_METHODS, f"{w}: unknown method")
        if m in CPU_METHODS:
            need(j.get("seed") is None and j.get("part") == "run", f"{w}: {m} takes no seed and part run")
        elif rehearsal:
            need(type(j.get("seed")) is int and lo <= j["seed"] <= hi and j.get("part") in PARTS[m],
                 f"{w}: seed not a rehearsal seed ({lo} to {hi}) or part not in section 3")
        else:
            need(type(j.get("seed")) is int and j["seed"] in SEEDS[m] and j.get("part") in PARTS[m],
                 f"{w}: seed or part not in section 3")
        need(isinstance(j.get("out"), str) and j["out"], f"{w}: no output path")
        need(isinstance(j.get("tres"), str), f"{w}: no TresPerNode (\"\" for a CPU job)")
        need(isinstance(j.get("features"), str) or (rehearsal and "features" not in j),
             f"{w}: no Features (scontrol's; \"\" when it showed none)")
        need(isinstance(j.get("sbatch"), str) and j["sbatch"], f"{w}: no sbatch line")
        need(is_sha(j.get("script_sha256")) or (rehearsal and "script_sha256" not in j),
             f"{w}: no script_sha256 (the SHA-256 of the script lcd_submit.py submitted, draft 9)")
        when(j.get("recorded"), f"{w}: recorded")
        h = j.get("hand")
        need(h is None or (isinstance(h, str) and bool(h.strip())),
             f"{w}: hand is not a reason (a hand entry says why it was written by hand)")
        out[j["job"]] = j
    return out


def gpu_type(tres):
    """The GPU type in scontrol's TresPerNode when it asks for exactly one GPU ("gres/gpu:a100:1" -> "a100"); "" when
    it names none, or asks for another count (draft 9, round 6 C's N2: "gres/gpu:a100:2" -> "")."""
    m = re.fullmatch(r"gres/gpu:([^:,=]+):1", tres)
    return m.group(1) if m else ""


def constraint_of(line):
    """The --constraint an sbatch line carries (--constraint=X, --constraint X, -C X or -CX), or "" when it carries
    none or more than one (draft 8; FACTS8.md section 2: the 80 GB A100 nodes are a100@80g)."""
    try:
        toks = shlex.split(line)
    except ValueError:
        return ""
    vals = []
    for k, t in enumerate(toks):
        if t.startswith("--constraint="):
            vals.append(t.split("=", 1)[1])
        elif t in ("--constraint", "-C") and k + 1 < len(toks):
            vals.append(toks[k + 1])
        elif t.startswith("-C") and len(t) > 2 and not t.startswith("--"):
            vals.append(t[2:])
    return vals[0] if len(vals) == 1 else ""


def study_job(r):
    """A job of this study (FACTS7.md section 2): named evidence-..., or run in the study's folder (its WorkDir,
    normalized, under /scratch/<user>/evid), or with no WorkDir, since nothing then shows that another project ran it."""
    wd = r["workdir"].strip()
    return r["name"].startswith(STUDY_PREFIX) or not wd or re.match(STUDY_DIR, posixpath.normpath(wd)) is not None


def export_covers(rows, pre_jobs, what):
    """Draft 9 (round 6 C's M3): the export holds every job of jobs_prelock.json (by job number), so it covers the
    study's window. Refuses otherwise: the export is taken again with section 7.6's command (SACCT_COMMAND)."""
    have = {base_id(j) for j in rows}
    lost = [j["job"] for j in pre_jobs if j["job"] not in have]
    if lost:
        raise Refuse(f"the scheduler export {what} lacks {len(lost)} job(s) of jobs_prelock.json ("
                     + ", ".join(lost[:5]) + (", ..." if len(lost) > 5 else "") + "), so it does not cover the "
                     f"study's window: take it with section 7.6's command, {SACCT_COMMAND}")


def held_jobs(subs, rows, lock, prelock_ids, roles=None, name=HELD_NAME, bind=None):
    """Section 6: the submission record reconciled with the scheduler export by job id.
    - The held arrays (HELD_ARRAYS) never ran: each of their rows is PENDING, or CANCELLED after 0 minutes (draft 8;
      FACTS8.md 1.3).
    - Every recorded job is in the export, named name (HELD_NAME; the rehearsal passes REH_SUB_NAME), and, unless it
      is a hand entry, was recorded within RECORD_WINDOW minutes after its first Submit (one minute before it is
      allowed for the clocks).
    - With bind ({"scripts": SCRIPTS, "code_dir": CODE_DIR}; draft 9, round 6 C's M1): every recorded job's
      script_sha256 is bind's for its method and part, and every run's WorkDir is the code folder, the user's name
      replaced by USER. Where bind has no value for it (a rehearsal script) or the value is PENDING (the rehearsal,
      before the lock), only the form is checked: a SHA-256, and a folder /scratch/<user>/evid/code/<name>.
    - A recorded job that is not a hand entry and carries Features carries its sbatch line's constraint there: scontrol
      echoes the constraint asked for, so another value is a record that contradicts itself (draft 9, round 6 K's M2).
    - Every job of the study in the export (study_job()) is in the record if it was submitted at or after the lock, and
      in jobs_prelock.json if before (by its job number, so an array's rows count as the array). There is no name
      prefix that escapes this: a job inside the study's folder or under an evidence- name is in scope whatever else
      it is called.
    - A job of jobs_prelock.json (the held arrays excepted, whose rows are checked above) has no run submitted or
      started at or after the lock: sacct -D shows a requeue as another run of the same job id, whose first Submit
      stays before the lock (draft 9, round 6 K's M3).
    - Every other job submitted at or after the lock is another project's: listed and counted, never read.
    - With roles (jobs_prelock.json's), each role's job is in the export, in the state jobs_prelock.json gives it.
    Returns (jobs, others): jobs, one entry for each run of each recorded job (each run of a requeued job is an
    attempt), with the record's method, seed, part, output path, GPU type ("" for a hand entry, whose GPU type is not
    taken from it), constraint (constraint_of() of its sbatch line; "" for a hand entry) and Features ("" for a hand
    entry), and the run's state, submit, start and end times, minutes, Timelimit (draft 10), node and WorkDir; others,
    [(job id, name)], in id order.
    Draft 10 (round 7 C's nit): the recorded output paths and the recorded jobs' WorkDirs name at most one user under
    /scratch (USER aside), and only that name is read as USER when a WorkDir is compared with the code folder."""
    for jid, r in sorted(rows.items()):
        if base_id(jid) in HELD_ARRAYS:
            ran = [u for u in r["runs"] if not (u["state"] == "PENDING"
                                                or (u["state"] == "CANCELLED" and u["minutes"] == 0))]
            need(not ran, f"the held array {base_id(jid)} ({r['name']}) has a row that ran: {jid} {ran[0]['state']}, "
                          f"{ran[0]['minutes']:.1f} minutes (section 6: the held arrays never run; cancelling them "
                          "is allowed)" if ran else "")
    out = []
    # draft 10 (round 7 C's nit): the one user name the recorded output paths and the WorkDirs show, if any; only it
    # (or USER) is read as the study's user when a WorkDir is compared with the code folder
    users = sorted({scratch_user(j["out"]) for j in subs.values()}
                   | {scratch_user(u["workdir"]) for jid in subs if jid in rows for u in rows[jid]["runs"]})
    users = [x for x in users if x]
    need(len(users) <= 1, "the recorded output paths and WorkDirs name more than one user under /scratch ("
                          + ", ".join(users) + "): every held-out job is this user's (section 7.4)")
    user = users[0] if users else "USER"
    for jid, j in subs.items():
        r = rows.get(jid)
        need(r is not None, f"held-out job {jid} is in the submission record and not in the scheduler export")
        need(r["name"] == name, f"held-out job {jid} is named {r['name']} in the scheduler export, not {name}")
        if not j.get("hand"):
            gap = (when(j["recorded"], f"job {jid}: recorded") - r["_t"]).total_seconds() / 60
            need(-1 <= gap <= RECORD_WINDOW,
                 f"held-out job {jid} was recorded {gap:.1f} minutes after its Submit in the scheduler export; "
                 f"lcd_submit.py records a job within {RECORD_WINDOW} (a record written later is a hand entry, marked "
                 "as one)")
        gpu = "" if j.get("hand") else gpu_type(j["tres"])
        cons = "" if j.get("hand") else constraint_of(j["sbatch"])
        feats = "" if j.get("hand") else (j.get("features") or "")
        need(not feats or feats == cons,
             f"held-out job {jid}'s record contradicts itself: Features {feats} (scontrol's echo of the constraint "
             f"asked for) but its sbatch line's constraint is {cons or 'none'} (section 6)")
        if bind is not None:
            key = f"{j['method']}_{j['part']}"
            want, got = bind["scripts"].get(key), j.get("script_sha256")
            if want in (None, "PENDING"):
                need(is_sha(got), f"held-out job {jid}'s record has no script_sha256 (draft 9's lcd_submit.py records "
                                  "the SHA-256 of the script it submitted)")
            else:
                need(got == want, f"held-out job {jid} ran a script whose SHA-256 ({got or 'none'}) is not the locked "
                                  f"jobs/{key}.sbatch's ({want}) (section 7.4)")
            for u in r["runs"]:
                wd = user_path(u["workdir"], user)
                if bind["code_dir"] in (None, "PENDING"):
                    need(re.fullmatch(CODE_DIR_FORM, wd or "") is not None,
                         f"held-out job {jid} ran in {u['workdir'] or 'no WorkDir'}, which is not a code folder "
                         "/scratch/<user>/evid/code/<name> (section 7.4)")
                else:
                    need(wd == bind["code_dir"], f"held-out job {jid} ran in {u['workdir'] or 'no WorkDir'}, not in the "
                                                 f"locked code folder {bind['code_dir']} (section 7.4)")
        for u in r["runs"]:
            out.append({**j, "state": u["state"], "minutes": u["minutes"], "_t": u["_t"], "start": u.get("start"),
                        "end": u.get("end"), "timelimit": u.get("timelimit"), "node": u.get("node", ""),
                        "workdir": u.get("workdir", ""), "gpu": gpu, "constraint": cons, "features": feats})
    others = []
    for jid, r in sorted(rows.items()):
        if jid in subs:
            continue
        if not study_job(r):
            if r["_t"] >= lock:
                others.append((jid, r["name"]))
            continue
        need(r["_t"] < lock, f"job {jid} ({r['name']}) in the scheduler export is not in the submission record, and it "
                             f"is a study job submitted after the lock (named {STUDY_PREFIX}..., or WorkDir in the "
                             f"study's folder: {r['workdir'] or 'none'})")
        need(base_id(jid) in prelock_ids, f"study job {jid} ({r['name']}), submitted before the lock, is not in "
                                          "jobs_prelock.json")
        if base_id(jid) not in HELD_ARRAYS:
            late = [u for u in r["runs"] if u["_t"] >= lock or (u.get("start") is not None and u["start"] >= lock)]
            need(not late, f"job {jid} ({r['name']}) of jobs_prelock.json has a run submitted or started at or after "
                           f"the lock ({late[0]['state']}, submitted {late[0]['_t'].isoformat()}"
                           + (f", started {late[0]['start'].isoformat()}" if late and late[0].get("start") else "")
                           + "): a requeue after the lock, not in the submission record (section 6)" if late else "")
    for role, j in sorted((roles or {}).items()):
        r = rows.get(j["job"])
        need(r is not None, f"the {role} job {j['job']} of jobs_prelock.json is not in the scheduler export")
        need(r["state"] == j["state"], f"the {role} job {j['job']} is {j['state']} in jobs_prelock.json and "
                                       f"{r['state']} in the scheduler export")
    return out, others


def limit_of(key, rehearsal=False):
    """The time limits, in minutes, a job of this part (method_part) may have (draft 10; FACTS10.md section 4): its
    LIMITS entry, and in a rehearsal REH_TIME too for a GPU part (FACTS10.md section 5)."""
    out = [elapsed_minutes(LIMITS[key], key)]
    if rehearsal and not key.startswith(CPU_METHODS):
        out.append(elapsed_minutes(REH_TIME, "REH_TIME"))
    return out


def continued(j, limits):
    """A job cut off at its part's time limit (draft 9; draft 10, FACTS10.md section 4): TIMEOUT, its Timelimit in the
    export one of limits (minutes; limit_of()), and its Elapsed at least that limit less one minute (the scheduler's
    clock). The next job of its part continues in the same folder, so it is a continuation, not an attempt. A TIMEOUT
    under another limit (one lowered with scontrol, say) or cut short is an attempt."""
    tl = j.get("timelimit")
    return (j["state"] == "TIMEOUT" and tl is not None and any(abs(tl - x) < 1e-9 for x in limits)
            and float(j["minutes"]) >= tl - 1)


def limit_note(j, key, rehearsal=False):
    """Draft 11 (round 8 K's must-fix; round 9 K: every job, the rescoring and hashes jobs included): why job j's
    exported Timelimit breaks section 6's rule, or None. It must be in the export and at most the part's limit
    (limit_of()); a lowered limit is allowed (the job is then an attempt), a raised one never."""
    tl, lim = j.get("timelimit"), limit_of(key, rehearsal)
    if tl is not None and tl <= max(lim) + 1e-9:
        return None
    return (f"job {j['job']} ({j['state']}) has "
            + ("no Timelimit in the export" if tl is None else f"a Timelimit of {tl:g} minutes")
            + f", above its part's limit of {max(lim):g} (section 6): a job's limit may be lowered (it is then an "
            "attempt), never raised")


def run_jobs(jobs, meth, s, outs, root=".", rehearsal=False):
    """Section 6's job record of one run: for each part, exactly one COMPLETED job, which wrote the configured path and
    is the last job of that part; at most ATTEMPTS jobs of the part that are not continuations (continued(): a
    TIMEOUT at the part's limit, LIMITS; REH_TIME too in a rehearsal), the completed one included; and at most CHAIN
    jobs of the part in all (draft 9; FACTS9.md section 3). The path the job was given and the config's are compared
    after resolving both against root, the config's folder (draft 8; FACTS8.md 1.5). Draft 10: every job of the part
    was given that path, not only the completed one (round 7 K's must-fix: a continuation or failed attempt that wrote
    elsewhere fails the run), and no two jobs of a part ran at once, one starting before the other ended (C's MF3; a job
    that started with no End in the export counts as still running). Returns ({part: completed job}, None), or (None,
    why the run fails)."""
    got = {}
    for part in PARTS[meth]:
        mine = sorted((j for j in jobs if j["method"] == meth and j["seed"] == s and j["part"] == part),
                      key=lambda j: j["_t"])
        lim = limit_of(f"{meth}_{part}", rehearsal)
        done = [j for j in mine if j["state"] == "COMPLETED"]
        if not done:
            return None, f"no completed job is recorded for its {part}"
        if len(done) > 1:
            return None, f"{len(done)} completed jobs for its {part} (one is allowed)"
        for j in mine:  # draft 11 (round 8 K's must-fix): a limit raised with scontrol escapes the chain rules
            note = limit_note(j, f"{meth}_{part}", rehearsal)
            if note:
                return None, f"its {part} {note}"
        tries = [j for j in mine if not continued(j, lim)]
        if len(tries) > ATTEMPTS:
            return None, (f"{len(tries)} jobs for its {part} that are not continuations (the first and two reruns "
                          "are allowed; a TIMEOUT at the part's time limit is a continuation)")
        if len(mine) > CHAIN:
            return None, f"{len(mine)} jobs for its {part} (at most {CHAIN} in all, continuations included)"
        if mine[-1] is not done[0]:
            return None, f"a job for its {part} was submitted after its completed job {done[0]['job']}"
        if resolve(done[0]["out"], root) != resolve(outs[part], root):
            return None, f"its completed {part} job {done[0]['job']} wrote {done[0]['out']}, not {outs[part]}"
        for j in mine:
            if resolve(j["out"], root) != resolve(outs[part], root):
                return None, (f"its {part} job {j['job']} ({j['state']}, before the completed one) was given "
                              f"{j['out']}, not {outs[part]}: every job of a part writes its one path (section 6)")
        ran = sorted((j for j in mine if j.get("start") is not None), key=lambda j: j["start"])
        for a, b in zip(ran, ran[1:]):
            if a.get("end") is None or b["start"] < a["end"]:
                return None, (f"its {part} jobs {a['job']} and {b['job']} ran at once ({b['job']} started "
                              f"{b['start'].isoformat()}, before {a['job']} ended"
                              + (f" {a['end'].isoformat()}" if a.get("end") else "") + "): one job a part at a time "
                              "(section 6)")
        got[part] = done[0]
    return got, None


def rescore_apart(jobs, C, root=".", paths=None):
    """Section 7.5: rescoring is reported only, and the config names the in-run files. So a rescoring job's output path
    must lie outside every configured run path, and hold none of them. Both are resolved against root, the config's
    folder (draft 8). paths: the run paths (the rehearsal passes its own; draft 9); by default the config's."""
    if paths is None:
        paths = [p for meth in SEEDS for e in C[meth].values() for p in outs_of(meth, e).values()]
    for j in jobs:
        if j["method"] != "rescore":
            continue
        a = resolve(j["out"], root)
        for p in paths:
            b = resolve(p, root)
            need(a not in (".", "/") and a != b and not a.startswith(b + "/") and not b.startswith(a + "/"),
                 f"rescoring job {j['job']} writes into {j['out']}, which holds or is a configured run path ({p}): the "
                 "config names the in-run files, and the rescored copies are written elsewhere (section 7.5)")


def hashes_text(text, what):
    """A full content hashes job's hashes.txt (jobs/hashes_run.sbatch; draft 10): one line "<name> <SHA-256>" for each
    of HASHES' names, in its order, nothing else. Returns {name: SHA-256}."""
    need(isinstance(text, str), f"{what}: not text")
    lines = [x for x in text.splitlines() if x.strip()]
    got = {}
    for k, x in enumerate(lines, 1):
        m = re.fullmatch(r"([a-z_]+) ([0-9a-f]{64})", x.strip())
        need(m is not None, f"{what}, line {k}: not a name and a SHA-256")
        got[m.group(1)] = m.group(2)
    need(list(got) == list(HASHES) and len(lines) == len(HASHES),
         f"{what}: its lines are not {', '.join(HASHES)}, in that order")
    return got


def env_allow(folder, line, locked, load):
    """Amendment 4.3 (section 7.10): whether a hashes job's environment line, which differs from the locked value,
    differs only by bytecode caches written after the lock. folder holds ENV_LISTING (the job's own listing,
    sha256sum's "<SHA-256>  <path>" lines, which the line hashes) and ENV_EXTRA (one path a line, those beyond the
    lock's listing). Raises Bad unless all of section 7.10's conditions hold; returns the number of extra paths."""
    lp, ep = posixpath.join(folder, ENV_LISTING), posixpath.join(folder, ENV_EXTRA)
    text, xt = load(lp), load(ep)
    need(isinstance(text, str) and isinstance(xt, str), f"{folder}: its listing or list of extra paths is not text")
    need(sha(text.encode("utf-8")) == line, f"{lp} does not hash to the job's environment line {line} (amendment 4.3)")
    need(text.endswith("\n") and xt.endswith("\n"), f"{folder}: a file that does not end in a newline (amendment 4.3)")
    lines = text[:-1].split("\n")
    paths = []
    for k, x in enumerate(lines, 1):
        m = re.fullmatch(r"[0-9a-f]{64}  (\./.+)", x)
        need(m is not None, f"{lp}, line {k}: not a SHA-256 and a path (amendment 4.3)")
        paths.append(m.group(1))
    need(len(set(paths)) == len(paths), f"{lp}: a path listed twice (amendment 4.3)")
    extra = xt[:-1].split("\n")
    need(len(set(extra)) == len(extra), f"{ep}: a path listed twice (amendment 4.3)")
    have, xs = set(paths), set(extra)
    for x in extra:
        m = PYC.fullmatch(x)
        need(m is not None, f"{ep}: {x} is not a bytecode cache (*/__pycache__/*.cpython-311.pyc; amendment 4.3)")
        need(x in have, f"{ep}: {x} is not in {lp} (amendment 4.3)")
        src = m.group("dir") + m.group("mod") + ".py"
        need(src in have and src not in xs, f"{ep}: {x}'s source {src} is not in the lock's listing (amendment 4.3)")
    kept = "".join(f"{a}\n" for a, b in zip(lines, paths) if b not in xs)
    need(sha(kept.encode("utf-8")) == locked, f"{lp} without the {len(extra)} paths of {ep} does not hash to the locked "
                                              f"environment {locked} (amendment 4.3)")
    return len(extra)


def hashes_check(jobs, C, K, load, MAN, root=".", lam=None, extra=(), a42=None, env=None, env_notes=None):
    """Section 7.4's full content hashes (draft 10; FACTS10.md section 3): two jobs of jobs/hashes_run.sbatch, each
    with one COMPLETED job, the last for its output folder (the folder of the config's hashes path), at most ATTEMPTS
    jobs there (draft 11: the earlier docstring also claimed an overlap check, which this function does not make; round 8 K's nit). The "before" one ended before the first Submit of any other recorded
    job; the "after" one was submitted after every other recorded job had ended. Each one's hashes.txt holds K's hashes
    (HASHES: the environment, both model folders, CODE_SHA and the two quick listings) and is in that job's list of
    written files with its SHA-256. Returns [why the test is void, ...] ([] when all holds).
    Amendment 4.1: extra, the Lambda box's run jobs, which the "after" job must also follow (the reading needs every
    run ended). With lam (the config's "lambda" entry), the Lambda box's own pair instead: jobs are its record's;
    each is taken by its recorded folder's name (hashes_before, hashes_after: on the box both lie at the study's
    usual paths), its files are read from lam's copies, and only LAMBDA_HASHES are held to K's (the box holds no
    Llama folder, so its llama lines are not read).
    Amendment 4.2: a42, its "locked" time, with lam: the box's "after" job is then held to all of K's hashes (the box
    holds the Llama folder from 4.2 on); its "before" job stays held to LAMBDA_HASHES.
    Amendment 4.3: env, {key: folder} for this pair's jobs (the config's "envcheck" entries, "lambda_" dropped for the
    box's pair). A job whose environment line alone of its held lines differs passes if env_allow holds for its folder;
    each use is added to env_notes."""
    voids = []
    others = [j for j in jobs if j["method"] != "hashes"] + list(extra)
    paths = C["hashes"] if lam is None else lam["hashes"]
    want = K["hashes"] if lam is None else {k: K["hashes"][k] for k in LAMBDA_HASHES}
    first = min((j["_t"] for j in others), default=None)
    ends = [j.get("end") for j in others]
    last = None if not others or None in ends else max(ends)
    for key in HASH_JOBS:
        p = paths[key]
        folder = posixpath.dirname(p) or "."
        if lam is None:
            w = f"the full content hashes {key} the runs ({p}; section 7.4)"
            at = resolve(folder, root)
            mine = sorted((j for j in jobs if j["method"] == "hashes" and resolve(j["out"], root) == at),
                          key=lambda j: j["_t"])
        else:
            w = (f"the Lambda box's full content hashes {key} its runs ({p}; amendment "
                 + ("4.1" if a42 is None or key == "before" else "4.1, held to all of HASHES under amendment 4.2")
                 + ")")
            mine = sorted((j for j in jobs if j["method"] == "hashes"
                           and posixpath.basename(posixpath.normpath(j["out"])) == f"hashes_{key}"),
                          key=lambda j: j["_t"])
        done = [j for j in mine if j["state"] == "COMPLETED"]
        notes = [n for n in (limit_note(j, "hashes_run") for j in mine) if n]
        if notes:
            voids.append(f"{w}: " + "; ".join(notes))
            continue
        if len(done) != 1 or mine[-1] is not done[0] or len(mine) > ATTEMPTS:
            voids.append(f"{w}: its jobs are not one COMPLETED job, the last of at most {ATTEMPTS} ("
                         + (", ".join(f"{j['job']} {j['state']}" for j in mine) or "none recorded") + ")")
            continue
        j = done[0]
        if key == "before" and first is not None and (j.get("end") is None or j["end"] > first):
            voids.append(f"{w}: job {j['job']} did not end before the first other held-out job was submitted "
                         f"({first.isoformat()})")
        if key == "after" and (last is None or j["_t"] < last):
            voids.append(f"{w}: job {j['job']} was submitted {j['_t'].isoformat()}, before every other held-out job "
                         "had ended" + (f" (the last ended {last.isoformat()})" if last else " (one has no End)"))
        try:
            got = hashes_text(load(p), p)
            lp = written_path(folder, j["job"], "run")
            listed = written_list(load(lp), lp)
            need(listed.get(posixpath.basename(p)) == MAN.get(p),
                 f"{p} is not in the list of files job {j['job']} wrote ({lp}), or has another SHA-256 there")
            full = a42 is not None and key == "after"
            ref = K["hashes"] if full else want
            bad = [k for k, v in ref.items() if got.get(k) != v]
            if env is not None and key in env and "environment" in bad:  # amendment 4.3
                n = env_allow(env[key], got["environment"], ref["environment"], load)
                bad.remove("environment")
                env_notes.append(f"{p} (job {j['job']}): its environment line {got['environment']} is the locked "
                             f"environment plus {n} bytecode caches, each of a source in the lock's listing "
                             f"({env[key]})")
            elif env is not None and key in env:
                env_notes.append(f"{p} (job {j['job']}): its environment line is the locked value; {env[key]} not used")
            need(not bad, f"{p} differs from the locked values: "
                 + "; ".join(f"{k} {got[k]}, locked {ref[k]}" for k in bad))
        except (Bad, Unlisted) as e:
            voids.append(f"{w}: {e}")
    return voids


def written_path(out, job, part):
    """Where a job's list of the files it wrote lies (section 6): written_by_<job>.sha256 inside a folder output (a
    run, or a measuring run), <file>.written_by_<job>.sha256 beside a one-file output (a step)."""
    return f"{out}.written_by_{job}.sha256" if part == "step" else f"{out.rstrip('/')}/written_by_{job}.sha256"


def written_list(text, what):
    """A job's list of written files: sha256sum's output, run in the output's folder at the job's end. Returns {path
    relative to the output's folder: SHA-256}."""
    need(isinstance(text, str), f"{what}: not text")
    out = {}
    for k, x in enumerate(text.splitlines(), 1):
        if not x.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", x)
        need(m is not None, f"{what}, line {k}: not sha256sum's layout (a SHA-256, two spaces, a path)")
        p = norm(m.group(2))
        need(p not in out, f"{what}: {p} is listed twice")
        out[p] = m.group(1)
    return out


def part_files(meth, ent, part, files):
    """The files of one part of a run, among the files read from it."""
    if meth in ("look", "shuffled"):
        if part == "step":
            return [ent["scores"]]
        top = ent["measure"].rstrip("/") + "/"
        return [p for p in files if p.startswith(top)]
    return list(files)


def check_written(meth, ent, jobs, files, load, digest):
    """Section 6 (round 5 A's S2): every file read from a run is in the list of written files of its part's completed
    job, with its SHA-256 (digest). So a file moved between runs after they were written (a swapped end_sample.json or
    evaluation file) fails both runs. jobs: {part: completed job}. A part continued across jobs (draft 9) keeps one
    folder, and its completed job's list covers every file in it, whichever job of the part wrote it."""
    outs = outs_of(meth, ent)
    for part, j in jobs.items():
        lp = written_path(outs[part], j["job"], part)
        got = written_list(load(lp), lp)
        top = outs[part].rstrip("/")
        for p in dict.fromkeys(part_files(meth, ent, part, files)):
            key = os.path.basename(p) if part == "step" else norm(os.path.relpath(p, top))
            need(got.get(key) == digest(p), f"{p} is not in the list of files its {part} job {j['job']} wrote ({lp}), "
                                            "or has another SHA-256 there")


def append_only(versions, final_sha):
    """versions: a file's committed versions, oldest first (None where a commit deleted it). Returns None if each
    version only appends to the one before it and the last is the file read (final_sha); else why not."""
    if not versions:
        return "it is in no commit"
    if None in versions:
        return f"commit {versions.index(None) + 1} of {len(versions)} deletes it"
    for k in range(1, len(versions)):
        if not versions[k].startswith(versions[k - 1]):
            return f"commit {k + 1} of {len(versions)} changes or removes what an earlier commit holds"
    if sha(versions[-1]) != final_sha:
        return "its last committed version is not the file read"
    return None


def record_history(path, commit):
    """The committed versions of the file at path in the history that leads to commit, oldest first (git log, then git
    show for each commit that touched it; None where a commit deleted it)."""
    d, name = os.path.split(os.path.abspath(path))
    try:
        r = subprocess.run(["git", "-C", d, "log", "--format=%H", commit, "--", name], capture_output=True, timeout=60)
        if r.returncode != 0:
            raise Refuse(f"git cannot list the commits of {name} up to {commit}")
        out = []
        for h in reversed(r.stdout.decode("ascii", "replace").split()):
            s = subprocess.run(["git", "-C", d, "show", f"{h}:./{name}"], capture_output=True, timeout=60)
            out.append(s.stdout if s.returncode == 0 else None)
        return out
    except (OSError, subprocess.SubprocessError):
        raise Refuse(f"git could not be run to read the committed history of {name}")


def prelock(d, base_job, first_job=None):
    """jobs_prelock.json: the lock time and every job of the study before it (id, submit time, probes read; for a job
    with a role, also its state at the lock and its output path). Each id is a bare job number: an array and its tasks
    are listed once, by their job number (draft 8; FACTS8.md 1.2). Required: the base-rate role, on the base-rate job,
    COMPLETED; the check100 role, a COMPLETED job on development probes; with first_job (draft 9, round 6 C's M3), that
    job listed, so the export the list was built from reaches back to the study's start. A check200 role is optional;
    when given, it read development probes and its state is final (FINAL_STATES: the lock waits for it, section 7.1).
    addendum_check() reads the 200-update check only if that state is COMPLETED (section 7.2). build_prelock() writes
    this file from the export."""
    need(isinstance(d, dict) and isinstance(d.get("jobs"), list), "jobs_prelock: no job list")
    lock = when(d.get("lock"), "jobs_prelock: lock")
    roles, seen = {}, set()
    for k, j in enumerate(d["jobs"]):
        w = f"jobs_prelock entry {k}"
        need(isinstance(j, dict) and isinstance(j.get("job"), str) and j["job"], f"{w}: no job id")
        num = re.match(r"\d+", j["job"])
        need(re.fullmatch(r"\d+", j["job"]) is not None,
             f"{w}: job id {j['job']!r} is not a bare job number: an array and its tasks are listed by their job "
             "number" + (f" ({num.group(0)} for {j['job']})" if num else "")
             + ", which the reader matches to every row of the array in the export")
        need(j["job"] not in seen, f"jobs_prelock: job id {j['job']} repeats")
        seen.add(j["job"])
        need(j.get("probes") in PROBES, f"{w}: probes is not base-rate, development, none or held-out")
        when(j.get("submitted"), f"{w}: submitted")
        role = j.get("role")
        need(role is None or role in ROLES, f"{w}: role is not one of {', '.join(ROLES)}")
        if role:
            need(role not in roles, f"jobs_prelock: two jobs have the role {role}")
            need(isinstance(j.get("state"), str) and j["state"], f"jobs_prelock: the {role} job has no state")
            need(isinstance(j.get("out"), str) and j["out"], f"jobs_prelock: the {role} job has no output path")
            roles[role] = j
    b = roles.get("base-rate")
    need(b is not None, "jobs_prelock: no job has the role base-rate")
    need(b["job"] == base_job and b["probes"] == "base-rate" and b["state"] == "COMPLETED",
         f"jobs_prelock: the base-rate role is job {b['job']} ({b['probes']}, {b['state']}), not the base-rate job "
         f"{base_job} (base-rate, COMPLETED)")
    c = roles.get("check100")
    need(c is not None, "jobs_prelock: no job has the role check100 (the 100-update check)")
    need(c["probes"] == "development" and c["state"] == "COMPLETED",
         f"jobs_prelock: the 100-update check job {c['job']} is {c['state']} on {c['probes']} probes, not COMPLETED "
         "on development probes")
    c2 = roles.get("check200")
    if c2 is not None:
        need(c2["probes"] == "development", "jobs_prelock: the 200-update check did not read development probes")
        need(c2["state"] in FINAL_STATES, f"jobs_prelock: the 200-update check job {c2['job']} is {c2['state']} at the "
                                          "lock, not a final state (the lock waits until it has finished or failed for "
                                          "good, section 7.1)")
    need(first_job is None or first_job in seen,
         f"jobs_prelock: the study's first job {first_job} is not listed, so the export it was built from does not reach "
         f"back to the study's start (section 7.6's window begins {EXPORT_START})")
    return lock, d["jobs"], roles


def build_prelock(rows, spec, base_job, export_sha=None, first_job=None):
    """jobs_prelock.json built from the scheduler export taken at the lock (rows, from sacct_rows()) with study_job(),
    the rule held_jobs() applies, so that no second copy of the rule exists (draft 8; FACTS8.md 1.1). spec, the
    author's: {"lock": the lock time with its offset, "roles": {role: {"job": a job number, "out": its output path}},
    "probes": {job number: base-rate, development, none or held-out}, "sacct": the export's path, "note": text}.
    Every study job of the export is listed once by its job number (an array once, however many rows), in job-number
    order, with its name, its first Submit, its state (an array's distinct states joined by commas) and what it read:
    base-rate for the base-rate role, development for a check, else the spec's probes, else none. Refused: a study job
    submitted at or after the lock (the export is taken at the lock); a study job not in a final state, the held arrays
    (HELD_ARRAYS) excepted (section 7.1: every pre-lock study job has finished or failed for good before the first
    submission); a role or probes entry whose job is not a study job of the export; a probes entry that disagrees with
    its job's role. The result passes prelock() (with first_job, draft 9: the study's first job is among them). The
    reader rebuilds the locked list with this function from the locked spec and export and requires it to be equal
    (draft 9, round 6 C's S4)."""
    need(isinstance(spec, dict), "the spec is not an object")
    lock = when(spec.get("lock"), "the spec's lock")
    roles = spec.get("roles")
    need(isinstance(roles, dict) and set(roles) <= set(ROLES)
         and all(isinstance(v, dict) and set(v) == {"job", "out"} and isinstance(v["job"], str)
                 and re.fullmatch(r"\d+", v["job"]) is not None and isinstance(v["out"], str) and bool(v["out"])
                 for v in roles.values()),
         'the spec\'s roles are not {role: {"job": a job number, "out": its output path}}')
    probes = spec.get("probes", {})
    need(isinstance(probes, dict) and all(isinstance(k, str) and re.fullmatch(r"\d+", k) is not None and v in PROBES
                                          for k, v in probes.items()),
         "the spec's probes are not {job number: base-rate, development, none or held-out}")
    groups = {}
    for jid, r in sorted(rows.items()):
        if study_job(r):
            groups.setdefault(base_id(jid), []).append(r)
    late = [f"{r['job']} ({r['name']})" for g in groups.values() for r in g if r["_t"] >= lock]
    need(not late, f"study jobs in the export were submitted at or after the lock: {', '.join(late)} (the export is "
                   "taken at the lock, and jobs_prelock.json lists the study jobs before it)")
    busy = [f"{r['job']} ({r['name']}, {r['state']})" for b, g in groups.items() if b not in HELD_ARRAYS
            for r in g if r["state"] not in FINAL_STATES]
    need(not busy, f"study jobs not in a final state at the lock: {', '.join(busy)} (section 7.1: every study job "
                   f"before the lock but the held arrays {' and '.join(HELD_ARRAYS)} has finished or failed for good "
                   "before the first submission)")
    by_role = {v["job"]: k for k, v in roles.items()}
    lost = sorted(set(by_role) - set(groups), key=int)
    need(not lost, f"the roles' jobs are not study jobs in the export: {', '.join(lost)}")
    lost = sorted(set(probes) - set(groups), key=int)
    need(not lost, f"the spec gives probes for jobs that are not study jobs in the export: {', '.join(lost)}")
    jobs = []
    for b in sorted(groups, key=int):
        g = groups[b]
        role = by_role.get(b)
        fixed = {"base-rate": "base-rate", "check100": "development", "check200": "development"}.get(role)
        need(fixed is None or probes.get(b, fixed) == fixed,
             f"the spec's probes for job {b} ({probes.get(b)}) disagree with its role {role} ({fixed})")
        e = {"job": b, "name": g[0]["name"], "submitted": min(r["_t"] for r in g).isoformat(),
             "state": ",".join(dict.fromkeys(r["state"] for r in g)), "probes": fixed or probes.get(b, "none")}
        if role:
            e.update(role=role, out=roles[role]["out"])
        jobs.append(e)
    d = {"lock": lock.isoformat(), "export_sha256": export_sha, "jobs": jobs}
    prelock(d, base_job, first_job)
    return d


def make_prelock(spec_path, out_path, base_job=BASE_RATE_JOB, first_job=FIRST_JOB):
    """python lcd_read.py --prelock SPEC.json OUT.json (section 7.1): reads the spec and the export it names (relative
    to the spec's folder unless absolute), builds jobs_prelock.json with build_prelock() and writes it to OUT.json, a
    new file. Returns (text, exit status: 0 written; 2 refused, nothing written)."""
    try:
        root = os.path.dirname(os.path.abspath(spec_path))
        try:
            with open(spec_path, "rb") as f:
                spec = json.loads(f.read(), parse_constant=_no_constant)
        except (OSError, ValueError):
            raise Refuse(f"the spec {spec_path} cannot be read as JSON")
        if not isinstance(spec, dict) or not isinstance(spec.get("sacct"), str) or not spec["sacct"]:
            raise Refuse('the spec needs "sacct", the scheduler export taken at the lock (section 7.6\'s command)')
        extra = set(spec) - {"sacct", "lock", "roles", "probes", "note"}
        if extra:
            raise Refuse(f"the spec has keys the builder does not know: {', '.join(sorted(extra))}")
        p = spec["sacct"] if os.path.isabs(spec["sacct"]) else os.path.join(root, spec["sacct"])
        try:
            with open(p, "rb") as f:
                b = f.read()
            text = b.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            raise Refuse(f"the export {spec['sacct']} cannot be read as text")
        try:
            d = build_prelock(sacct_rows(text, spec["sacct"]), spec, base_job, sha(b), first_job)
        except Bad as e:
            raise Refuse(str(e))
        if os.path.exists(out_path):
            raise Refuse(f"{out_path} exists; the builder writes a new file only")
        try:
            with open(out_path, "w") as f:
                f.write(json.dumps(d, indent=1) + "\n")
        except OSError as e:
            raise Refuse(f"{out_path} cannot be written ({e})")
    except Refuse as e:
        return f"REFUSED: {e}. Nothing was written.\n", 2
    unnamed = [f"{j['job']} {j['name']}" for j in d["jobs"] if not j["name"].startswith(STUDY_PREFIX)]
    kinds = {k: sum(j["probes"] == k for j in d["jobs"]) for k in PROBES}
    return (f"jobs_prelock.json written to {out_path}: lock {d['lock']}; {len(d['jobs'])} study jobs before it, by "
            f"study_job() (named {STUDY_PREFIX}..., or WorkDir in /scratch/<user>/evid, or no WorkDir); export sha256 "
            f"{d['export_sha256']}\n"
            f"roles: " + "; ".join(f"{j['role']} {j['job']} {j['state']} -> {j['out']}" for j in d["jobs"]
                                   if j.get("role")) + "\n"
            f"probes: " + ", ".join(f"{k} {v}" for k, v in kinds.items()) + "\n"
            f"in scope by WorkDir alone (not named {STUDY_PREFIX}...): {len(unnamed)}"
            + (": " + ", ".join(unnamed) if unnamed else "") + "\n"), 0


def check_config(C):
    if not isinstance(C, dict):
        raise Refuse("the config is not a JSON object")
    extra = set(C) - CONFIG_KEYS - DECISION_KEYS
    if extra:
        raise Refuse(f"the config has keys the reader does not know: {', '.join(sorted(extra))}")
    for k in REQUIRED:
        if not isinstance(C.get(k), str) or not C[k]:
            raise Refuse(f"the config lacks {k}")
    for k in ("timestamp", "rescore", "check200"):
        if C.get(k) is not None and (not isinstance(C[k], str) or not C[k]):
            raise Refuse(f"the config's {k} is neither a path nor null")
    h = C.get("hashes")
    if not isinstance(h, dict) or set(h) != set(HASH_JOBS) or not all(isinstance(v, str) and v for v in h.values()):
        raise Refuse('the config lacks "hashes": {"before": path, "after": path}, the two full content hashes jobs\' '
                     "hashes.txt (section 7.4; draft 10)")
    for meth, seeds in SEEDS.items():
        e = C.get(meth)
        if not isinstance(e, dict) or set(e) != {str(s) for s in seeds}:
            raise Refuse(f"the config's {meth} seeds are not {', '.join(map(str, seeds))}, fixed in lcd_read.py")
        for v in e.values():
            if meth in ("look", "shuffled"):
                ok = isinstance(v, dict) and set(v) == {"measure", "scores"} and all(
                    isinstance(x, str) and x for x in v.values())
            else:
                ok = isinstance(v, str) and bool(v)
            if not ok:
                raise Refuse(f"the config's {meth} entries are not paths of the documented form")
    if "seeds" in C and C["seeds"] != {k: list(v) for k, v in SEEDS.items()}:
        raise Refuse("the config's seeds disagree with those fixed in lcd_read.py")
    lam = C.get("lambda")
    if lam is not None:  # amendment 4.1
        if not isinstance(lam, dict) or set(lam) not in (set(LAMBDA_KEYS), set(LAMBDA_KEYS) | {"amendment42"}):
            raise Refuse('the config\'s "lambda" is not {"submissions", "sacct", "hashes", "amendment"} '
                         "(amendment 4.1)" + (', with "amendment42" (amendment 4.2)'
                                              if isinstance(lam, dict) and "amendment42" in lam else ""))
        a42 = "amendment42" in lam
        for k in ("submissions", "sacct", "amendment") + (("amendment42",) if a42 else ()):
            if not isinstance(lam[k], str) or not lam[k]:
                raise Refuse(f"the config's lambda {k} is not a path (amendment {'4.2' if k == 'amendment42' else '4.1'})")
        h = lam["hashes"]
        if not isinstance(h, dict) or set(h) != set(HASH_JOBS) or not all(isinstance(v, str) and v for v in h.values()):
            raise Refuse('the config\'s lambda hashes are not {"before": path, "after": path} (amendment 4.1)')
    a43 = C.get("amendment43")
    if a43 is not None:  # amendment 4.3
        if (not isinstance(a43, dict) or set(a43) != {"record", "envcheck"} or not isinstance(a43["record"], str)
                or not a43["record"] or not isinstance(a43["envcheck"], dict)
                or not set(a43["envcheck"]) <= set(ENVCHECK_KEYS)
                or not all(isinstance(v, str) and v for v in a43["envcheck"].values())):
            raise Refuse('the config\'s "amendment43" is not {"record": path, "envcheck": {name: folder}} with names '
                         "among " + ", ".join(ENVCHECK_KEYS) + " (amendment 4.3)")
        if any(k.startswith("lambda_") for k in a43["envcheck"]) and C.get("lambda") is None:
            raise Refuse('the config\'s "amendment43" names a Lambda envcheck, and the config has no "lambda" entry '
                         "(amendment 4.3)")


def committed(manifest_path, commit):
    d, name = os.path.split(os.path.abspath(manifest_path))
    try:
        r = subprocess.run(["git", "-C", d, "show", f"{commit}:./{name}"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise Refuse(f"git could not be run to compare the manifest with commit {commit}")
    if r.returncode != 0:
        raise Refuse(f"{name} is not in commit {commit}")
    return r.stdout


def addendum_check(add, C, MAN, roles, where):
    """Section 5, checked again. The addendum must come from the locked lcd_c.py, name the manifest's files, bind each
    check read to jobs_prelock.json's job of that role (its id; its state COMPLETED; its output path the config's
    folder), and equal lcd_c.build() rerun on its inputs (which validates both checks' configurations, recounts c and
    c200, and reapplies the rule)."""
    need(isinstance(add, dict) and isinstance(add.get("decision"), dict) and isinstance(add.get("inputs"), dict)
         and isinstance(add.get("reported"), dict), "addendum: not lcd_c.py's layout")
    need(add.get("lcd_c_sha256") == file_sha(lcd_c.__file__), "addendum: written by another lcd_c.py")
    ins = add["inputs"]
    need(ins.get("dedup") == MAN.get(C["dedup"]), "addendum: its dedup_lcd.json is not the manifest's")
    for key, last in (("check100", 100), ("check200", 200)):
        folder = C.get(key)
        if folder is None:
            need(ins.get(key) is None, f"addendum: it has {key}, the config has none")
            continue
        folder = folder.rstrip("/")
        rels = lcd_c.check_files(last)
        got = ins.get(key)
        need(isinstance(got, dict) and set(got) == set(rels), f"addendum: its {key} files are not {rels[0]}, ...")
        for r in rels:
            need(MAN.get(f"{folder}/{r}") == got[r], f"addendum: {folder}/{r} is not the manifest's file")
    jobs = add["reported"].get("jobs")
    need(isinstance(jobs, dict), "addendum: no job record of the checks")
    for key, k in (("check100", "100"), ("check200", "200")):
        if C.get(key) is None:
            continue
        want = roles.get(key)
        need(want is not None, f"addendum: jobs_prelock.json has no {key} job to bind it to")
        need(want["state"] == "COMPLETED", f"addendum: the {key} job {want['job']} is read, but its state in "
                                           f"jobs_prelock.json is {want['state']}, not COMPLETED (section 7.2)")
        need(norm(C[key].rstrip("/")) == norm(want["out"].rstrip("/")),
             f"addendum: the config's {key} folder {C[key]} is not jobs_prelock's {key} output path {want['out']}")
        got = jobs.get(k)
        gid = got.get("job") if isinstance(got, dict) else None
        need(gid == want["job"], f"addendum: its {key} job {gid} is not jobs_prelock's {want['job']}")
    try:
        rebuilt = lcd_c.build(where(C["dedup"]), where(C["check100"].rstrip("/")),
                              where(C["check200"].rstrip("/")) if C.get("check200") else None,
                              jobs=jobs, written=add.get("written"))
    except (ValueError, OSError, KeyError, TypeError) as e:
        raise Bad(f"addendum: lcd_c.py cannot rebuild it from its inputs ({e})")
    rebuilt = json.loads(json.dumps(rebuilt))
    need(rebuilt["decision"] == add["decision"], "addendum: its decision is not section 5's rule applied to its inputs")
    need(rebuilt == add, "addendum: a count, hash or job record differs from lcd_c.py's record of its inputs")
    need(add["decision"]["final"], "addendum: section 5 is not finished (step 2 waits for c200)")
    return add["decision"], add["reported"]


# ---------------------------------------------------------------- the reading
def read(cfg_path, K, git, commit=None):
    miss = pending(K)
    if miss:
        raise Refuse(f"the reader is not locked: {', '.join(miss)} still read PENDING")
    locked = K["locked"]
    root = os.path.dirname(os.path.abspath(cfg_path))
    cfg_name = os.path.basename(cfg_path)

    def where(p):
        return p if os.path.isabs(p) else os.path.join(root, p)

    def raw(p):
        try:
            with open(where(p), "rb") as f:
                return f.read()
        except OSError:
            return None

    cb = raw(cfg_name)
    if cb is None:
        raise Refuse("the config cannot be read")
    try:
        C = json.loads(cb, parse_constant=_no_constant)
    except ValueError:
        raise Refuse("the config is not valid JSON")
    check_config(C)
    mc = C["manifest_commit"]  # draft 12 (the final check's M1): never a value in the hashed config
    if K.get("test") and C["manifest_commit"] != "synthetic":
        raise Refuse('replaced constants, or a skipped commit comparison, are for synthetic sets only (manifest_commit '
                     '"synthetic")')
    if mc != "synthetic":
        if mc != "command line":
            raise Refuse('the config\'s manifest_commit must be "command line": the commit that holds the manifest is '
                         'given after the config, since the config is itself in the manifest (section 7.7)')
        if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
            raise Refuse("the commit that holds the manifest, a full 40-character id, must follow the config on the "
                         "command line (section 7.7)")
        mc = commit
    mb = raw(C["manifest"])
    if mb is None:
        raise Refuse("the manifest cannot be read")
    try:
        MAN = json.loads(mb)["files"]
    except (ValueError, KeyError, TypeError):
        raise Refuse('the manifest is not {"files": {path: sha256}}')
    if not isinstance(MAN, dict) or not all(isinstance(k, str) and isinstance(v, str) and len(v) == 64
                                            for k, v in MAN.items()):
        raise Refuse('the manifest is not {"files": {path: sha256}}')
    if git:
        if committed(where(C["manifest"]), mc) != mb:
            raise Refuse(f"the manifest differs from its copy at commit {mc}")
    if MAN.get(cfg_name) != sha(cb):
        raise Refuse("the config is absent from the manifest or does not match it")

    def load(p):
        if p not in MAN:
            raise Unlisted(f"{p} is absent from the manifest")
        b = raw(p)
        if b is None or sha(b) != MAN[p]:
            raise Bad(f"{p} is missing or changed since the manifest")
        return parse(b, p)

    L = []
    res = {"status": "read", "void": None, "late": [], "failed": {}, "tests": {}, "areas": {}, "bars": {},
           "cost": {}, "reported": {}, "H": None, "order": None}
    L.append("=== protocol v4 reader (its SHA-256 and lcd_c.py's are in lcd_read.log, not in this output: "
             "section 7.7) ===")
    L.append(f"config {cfg_name} sha256 {sha(cb)}; manifest {C['manifest']} sha256 {sha(mb)}, "
             + (f"identical to its copy at commit {mc}" if git else
                "not compared with a commit (a test call)"))

    # integrity: every listed file present and unchanged; the files fixed at the lock unchanged
    voids = []
    for p, h in sorted(MAN.items()):
        b = raw(p)
        if b is None:
            voids.append(f"{p}, listed in the manifest, is missing")
        elif sha(b) != h:
            voids.append(f"{p} does not match its SHA-256 in the manifest")
    for role, key in (("held_split", "held_split"), ("dedup", "dedup"), ("jobs_prelock", "jobs_prelock"),
                      ("ref", "lcd_ref")):
        if MAN.get(C[role]) != locked[key]:
            voids.append(f"{C[role]} ({key}) is absent from the manifest or not the file fixed at the lock")
    if file_sha(lcd_c.__file__) != locked["lcd_c"]:
        voids.append("lcd_c.py is not the file fixed at the lock")

    # shared inputs, then section 5's decision rebuilt
    dec, subs, rows, hjobs, others = None, {}, {}, [], []
    lam_rep = None  # amendment 4.1: what the Lambda box's line prints
    a43, alock43, notes43 = None, None, []  # amendment 4.3
    try:
        split = load(C["held_split"])
        need(isinstance(split, dict), "held split: not an object")
        probes = id_list(split.get("probe"), "held split: probe")
        train = set(id_list(split.get("train"), "held split: train"))
        need(not train & set(probes), "held split: a probe is in the training list")
        dd = load(C["dedup"])
        need(isinstance(dd, dict) and isinstance(dd.get("held"), dict) and isinstance(dd.get("dev"), dict),
             "dedup_lcd.json: no held or dev part")
        kept = id_list(dd["held"].get("kept"), "dedup_lcd.json: held kept")
        dev = id_list(dd["dev"].get("kept"), "dedup_lcd.json: dev kept")
        need(dd.get("n_h") == len(kept) and dd.get("n_v") == len(dev), "dedup_lcd.json: n_h or n_v is not a kept count")
        ks = set(kept)
        need(ks <= set(probes), "dedup_lcd.json: a kept id is not a held-out probe")
        ids = [i for i in probes if i in ks]  # split order
        cl = dd["held"].get("cluster")
        need(isinstance(cl, dict) and all(isinstance(cl.get(i), str) for i in ids),
             "dedup_lcd.json: a kept probe has no family cluster")
        near = set(id_list(dd["held"].get("near_top_decile"), "dedup_lcd.json: near_top_decile"))
        need(near <= ks, "dedup_lcd.json: a near-duplicate id is not kept")
        linked = set(id_list(dd["held"].get("dev_linked"), "dedup_lcd.json: dev_linked"))
        need(linked <= ks, "dedup_lcd.json: a development-linked id is not kept")
        diff = dd["held"].get("difficulty")
        need(isinstance(diff, dict) and all(isinstance(diff.get(i), str) for i in ids),
             "dedup_lcd.json: a kept probe has no difficulty")
        date = dd["held"].get("date")
        need(date is None or (isinstance(date, dict) and all(isinstance(date.get(i), str) for i in ids)),
             "dedup_lcd.json: a kept probe has no date")
        kp = load(C["kept_split"])
        need(isinstance(kp, dict) and kp.get("probe") == ids and kp.get("train") == split.get("train")
             and kp.get("problems") == split.get("problems"),
             f"{C['kept_split']}: not the held split restricted to the kept probes, in split order")
        ctx = {"split": MAN[C["kept_split"]], "split_name": C["kept_split"], "ref": locked["lcd_ref"]}
        bundle = load(C["lock_bundle"])
        need(isinstance(bundle, dict) and isinstance(bundle.get("files"), dict),
             'lock bundle: not {"files": {path: sha256}}')
        for name, key in ((C["held_split"], "held_split"), (C["dedup"], "dedup"), (C["jobs_prelock"], "jobs_prelock"),
                          (C["ref"], "lcd_ref"), ("lcd_c.py", "lcd_c")):
            need(bundle["files"].get(name) == locked[key], f"lock bundle: its {name} is not the file fixed at the lock")
        pre_doc = load(C["jobs_prelock"])
        lock, pre_jobs, roles = prelock(pre_doc, K["base_rate_job"], K.get("first_job"))
        subs = submissions(load(C["submissions"]), C["submissions"])
        if git:
            why = append_only(record_history(where(C["submissions"]), mc), MAN[C["submissions"]])
            need(why is None, f"{C['submissions']} was not only appended to in its committed history ({why}; section "
                              "7.4)")
        rows = sacct_rows(load(C["sacct"]), C["sacct"])
        export_covers(rows, pre_jobs, C["sacct"])  # a setup error: refused, not void (draft 9, round 6 C's M3)
        hjobs, others = held_jobs(subs, rows, lock, {j["job"] for j in pre_jobs}, roles,
                                  bind={"scripts": K["scripts"], "code_dir": K["code_dir"]})
        rescore_apart(hjobs, C, root)
        a43, env43, envl43, notes43 = C.get("amendment43"), None, None, []
        if a43 is not None:  # amendment 4.3
            r43 = load(a43["record"])
            need(isinstance(r43, dict), "amendment 4.3's record is not an object")
            alock43 = when(r43.get("locked"), "amendment 4.3: locked")
            need(alock43 > lock, "amendment 4.3 was fixed before the lock")
            env43 = {k: v for k, v in a43["envcheck"].items() if k in HASH_JOBS}
            envl43 = {k[len("lambda_"):]: v for k, v in a43["envcheck"].items() if k.startswith("lambda_")}
        if C.get("lambda") is None:
            voids += hashes_check(hjobs, C, K, load, MAN, root, env=env43, env_notes=notes43)  # draft 10 (FACTS10.md 3)
        else:  # amendment 4.1: the Lambda box's record and export, reconciled as Explorer's are
            lam = C["lambda"]
            lsubs = submissions(load(lam["submissions"]), lam["submissions"])
            if git:
                why = append_only(record_history(where(lam["submissions"]), mc), MAN[lam["submissions"]])
                need(why is None, f"{lam['submissions']} was not only appended to in its committed history ({why}; "
                                  "amendment 4.1)")
            clash = sorted(set(lsubs) & set(subs))
            need(not clash, "job ids in both submission records: " + ", ".join(clash) + " (amendment 4.1: the box's "
                            "ids start at its FirstJobId, 60000000)")
            lrows = sacct_rows(load(lam["sacct"]), lam["sacct"])
            ljobs, lothers = held_jobs(lsubs, lrows, lock, set(), None,
                                       bind={"scripts": K["scripts"], "code_dir": K["code_dir"]})
            amend = load(lam["amendment"])
            need(isinstance(amend, dict), "the amendment record is not an object")
            alock = when(amend.get("locked"), "amendment: locked")
            alock42 = None
            if "amendment42" in lam:  # amendment 4.2
                amend42 = load(lam["amendment42"])
                need(isinstance(amend42, dict), "amendment 4.2's record is not an object")
                alock42 = when(amend42.get("locked"), "amendment 4.2: locked")
                need(alock42 > alock, "amendment 4.2 was fixed before amendment 4.1")
            node = K.get("lambda_node", LAMBDA_NODE)
            lrun = [j for j in ljobs if j["method"] != "hashes"]
            moved = LAMBDA_METHODS + (LAMBDA42_METHODS if alock42 is not None else ())
            for j in ljobs:
                if j["method"] not in moved + ("hashes",):
                    voids.append(f"Lambda job {j['job']} ran {j['method']} seed {j['seed']}, which amendment "
                                 f"{'4.2' if alock42 is not None else '4.1'} keeps on Explorer")
                if alock42 is not None and j["method"] in LAMBDA42_METHODS and j["_t"] < alock42:
                    voids.append(f"Lambda job {j['job']} ({j['method']} seed {j['seed']}) was submitted "
                                 f"{j['_t'].isoformat()}, before amendment 4.2 was fixed ({alock42.isoformat()})")
                if j["_t"] < alock:
                    voids.append(f"Lambda job {j['job']} was submitted {j['_t'].isoformat()}, before amendment 4.1 "
                                 f"was fixed ({alock.isoformat()})")
                if float(j["minutes"]) > 0 and j.get("node") != node:
                    voids.append(f"Lambda job {j['job']} ran on {j.get('node') or 'no node'}, not the box's node "
                                 f"{node} (amendment 4.1)")
            for key in sorted({(j["method"], j["seed"], j["part"]) for j in lrun}, key=repr):
                ran = [j["job"] for j in hjobs if (j["method"], j["seed"], j["part"]) == key
                       and float(j["minutes"]) > 0]
                if ran:
                    voids.append(f"{key[0]} seed {key[1]}, {key[2]}: run on the Lambda box and on Explorer (job "
                                 + ", ".join(ran) + "); amendment "
                                 + ("4.2" if key[0] in LAMBDA42_METHODS else "4.1")
                                 + " moves a part only if no Explorer job of it started")
            if a43 is not None:
                need(alock43 > (alock42 or alock), "amendment 4.3 was fixed before amendment "
                                                   + ("4.2" if alock42 is not None else "4.1"))
            voids += hashes_check(hjobs, C, K, load, MAN, root, extra=lrun, env=env43, env_notes=notes43)
            voids += hashes_check(ljobs, C, K, load, MAN, root, lam=lam, a42=alock42, env=envl43, env_notes=notes43)
            lz = {k: [j["job"] for j in ljobs if j["method"] == "hashes" and j["state"] == "COMPLETED"
                      and posixpath.basename(posixpath.normpath(j["out"])) == f"hashes_{k}"] for k in HASH_JOBS}
            hz_jobs = [j for j in ljobs if j["method"] == "hashes"
                       and posixpath.basename(posixpath.normpath(j["out"])) in tuple(f"hashes_{k}" for k in HASH_JOBS)]
            if alock42 is None:
                lam_rep = (f"Lambda box (amendment 4.1, fixed {alock.isoformat()}): {len(lsubs)} recorded jobs "
                           f"reconciled by job id with its scheduler export ({len(lrows)} jobs), on node {node}: "
                           + (", ".join(f"{m} {len([j for j in lrun if j['method'] == m])}" for m in LAMBDA_METHODS))
                           + " jobs; its own full content hashes before its runs (job "
                           + (", ".join(lz["before"]) or "none") + ") and after them (job "
                           + (", ".join(lz["after"]) or "none") + ") checked against " + ", ".join(LAMBDA_HASHES)
                           + " (the box holds no Llama folder; its llama lines are not read); its jobs' minutes are "
                           f"never counted in a cost on {gpu_name(K)}: in the costs line below, a moved part's figure "
                           f"over all completed seeds, any GPU type, is its minutes on {node}, an A100 80GB SXM4 on "
                           f"Lambda, and enters no ratio; other jobs on the box (listed, not "
                           f"read): {len(lothers)}"
                           + (": " + ", ".join(f"{j} {n}" for j, n in lothers) if lothers else ""))
            else:
                refused = [j for j in ljobs if j["method"] == "hashes" and j not in hz_jobs]
                lam_rep = (f"Lambda box (amendment 4.1, fixed {alock.isoformat()}; amendment 4.2, fixed "
                           f"{alock42.isoformat()}): {len(lsubs)} recorded jobs reconciled by job id with its "
                           f"scheduler export ({len(lrows)} jobs), on node {node}: "
                           + (", ".join(f"{m} {len([j for j in lrun if j['method'] == m])}"
                                        for m in LAMBDA_METHODS + LAMBDA42_METHODS))
                           + " jobs; its own full content hashes before its runs (job "
                           + (", ".join(lz["before"]) or "none") + ", checked against " + ", ".join(LAMBDA_HASHES)
                           + ": the box then held no Llama folder, so its llama lines are not read) and after them "
                           "(job " + (", ".join(lz["after"]) or "none") + ", checked against all of HASHES: the box "
                           "holds the Llama folder from amendment 4.2 on); hashes jobs refused by the locked script "
                           "(another output folder; no time; neither check): "
                           + (", ".join(f"{j['job']} {j['state']} {float(j['minutes']):.0f} minutes, "
                                        f"{posixpath.basename(posixpath.normpath(j['out']))}" for j in refused)
                              or "none")
                           + f"; its jobs' minutes are never counted in a cost on {gpu_name(K)}: in the costs line "
                           "below, a moved part's figure over all completed seeds, any GPU type, is its minutes on "
                           f"{node}, an A100 80GB SXM4 on Lambda, and enters no ratio, so with Llama's and the whole "
                           "run's parts moved (amendment 4.2) the llama/look and look/whole ratios are not measured; "
                           f"other jobs on the box (listed, not read): {len(lothers)}"
                           + (": " + ", ".join(f"{j} {n}" for j, n in lothers) if lothers else ""))
            hjobs = hjobs + lrun
        dec, rep_c = addendum_check(load(C["addendum"]), C, MAN, roles, where)
    except (Bad, Unlisted) as e:
        voids.append(f"a shared input is unusable: {e}")
    # jobs_prelock.json rebuilt from the spec and the export taken at the lock (draft 9, round 6 C's S4)
    try:
        spec, pre_text = load(C["prelock_spec"]), load(C["prelock_sacct"])
        rebuilt = build_prelock(sacct_rows(pre_text, C["prelock_sacct"]), spec, K["base_rate_job"],
                                MAN[C["prelock_sacct"]], K.get("first_job"))
        need(json.loads(json.dumps(rebuilt)) == load(C["jobs_prelock"]),
             f"it differs from the list --prelock builds from {C['prelock_spec']} and {C['prelock_sacct']}")
    except (Bad, Unlisted) as e:
        voids.append(f"jobs_prelock.json is not --prelock's output for the locked spec and export (section 7.6): {e}")

    if dec is not None:
        if not dec["held_out_runs"]:
            raise Refuse("section 5 step 4 applies: no held-out run, nothing to read")
        H, ORDER = dec["H"], dec["order"]
        for k, v in (("horizon", H), ("order", ORDER), ("bar_a", K["bar_a"])):
            if k in C and C[k] != v:
                raise Refuse(f"the config's {k} ({C[k]}) disagrees with the addendum or the reader ({v})")
        res["H"], res["order"] = H, ORDER
        e16 = lcd_c.expected_m(LENGTH_C, dec["n_h"], dec["n_v"])
        res["E_m_length_check"] = e16
        L.append(f"addendum: section 5 step {dec['step']}; c = {dec['c']}, c200 = {dec['c200']}; n_h = {dec['n_h']}, "
                 f"n_v = {dec['n_v']}; F30 = {dec['F30']}, F16 = {dec['F16']}; E[m] = {dec['E_m']}, and {e16:.1f} at "
                 f"the length check's c = {LENGTH_C}, the locked training regime's (section 2: the two seed-1 checks "
                 f"differ in training set and code; run-to-run spread unknown); H = {H}; "
                 f"order {', '.join(ORDER)} (rebuilt by lcd_c.py from the checks' files: identical)")

        def check_minutes(j):
            r = rows.get(j["job"])
            if r is None:
                return "not in the scheduler export"
            return (f"scheduler export {r['minutes']:.1f}"
                    + ("" if abs(r["minutes"] - float(j["minutes"])) <= 1 else ", DIFFERS by more than a minute"))
        L.append("development checks (configurations validated; job ids, states and folders those of "
                 "jobs_prelock.json): "
                 + "; ".join(f"{k}-update check job {j['job']}, {j['minutes']} minutes ({check_minutes(j)})"
                             for k, j in sorted(rep_c["jobs"].items()))
                 + (f"; the 200-update check's count at update 100, reported only: "
                    f"{rep_c['check200']['c200_at_100']}" if rep_c.get("check200") else "")
                 + ("; under step 1 c200 is reported only" if dec["step"] == 1 and dec["c200"] is not None else ""))
        hand = [f"{jid} ({j['method']} seed {j['seed']}, {j['part']}; recorded {j['recorded']}: {j['hand']})"
                for jid, j in subs.items() if j.get("hand")]
        res["jobs"] = {"recorded": len(subs), "hand": [jid for jid, j in subs.items() if j.get("hand")],
                       "others": others}
        L.append(f"jobs (section 6): {len(subs)} recorded jobs reconciled by job id with the scheduler export "
                 f"({len(rows)} jobs); hand entries (each an attempt; its GPU type not taken from it): "
                 + ("; ".join(hand) if hand else "none")
                 + f"; other projects' jobs submitted after the lock (not named {STUDY_PREFIX}..., run outside the "
                   f"study's folder; listed, not read): {len(others)}"
                 + (": " + ", ".join(f"{j} {n}" for j, n in others) if others else ""))
        if lam_rep:
            L.append(lam_rep)
        if a43 is not None:
            L.append(f"amendment 4.3 (fixed {alock43.isoformat()}; section 7.10): hashes jobs whose environment line "
                     "was read with its envcheck folder: " + ("; ".join(notes43) or "none"))
        hz = {k: [j["job"] for j in hjobs if j["method"] == "hashes" and j["state"] == "COMPLETED"
                  and resolve(j["out"], root) == resolve(posixpath.dirname(C["hashes"][k]) or ".", root)]
              for k in HASH_JOBS}
        L.append(f"code and environment (section 7.4; draft 10): every job script, continuations included, checks "
                 f"CODE_SHA {K['hashes']['code']} (the SHA-256 of `cd CODE_DIR && find src -type f -name '*.py' "
                 "-print0 | sort -z | xargs -0 sha256sum | sha256sum`; the scripts are SCRIPTS', so each carries "
                 "that check), the interpreter, the distribution list and the listings of the model folders it loads; "
                 "the full content hashes before the runs (job " + (", ".join(hz["before"]) or "none") + ") and after "
                 "them (job " + (", ".join(hz["after"]) or "none") + ") are checked against "
                 + ", ".join(f"{k} {v}" for k, v in K["hashes"].items()))
        base = K.get("base_rate_job", BASE_RATE_JOB)
        for j in pre_jobs:
            if j["probes"] == "held-out" or (j["probes"] == "base-rate" and j["job"] != base):
                voids.append(f"job {j['job']}, before the lock, read held-out probes")
        for j in hjobs:
            if j["_t"] < lock:
                voids.append(f"held-out job {j['job']} was submitted before the lock")
        for meth, seeds in SEEDS.items():  # draft 12 (the final check's M2): a completed run cannot be left out
            for s in seeds:
                ent = C[meth][str(s)]
                outs = outs_of(meth, ent)
                jb, _ = run_jobs(hjobs, meth, s, outs, root)
                if jb is None:
                    continue
                listed = (files_of(meth, ent, H) + ([measured_path(ent, K["measured_file"])]
                                                    if meth in ("look", "shuffled") else [])
                          + [written_path(outs[part], j["job"], part) for part, j in jb.items()])
                left = [p for p in listed if p not in MAN]
                if left:
                    voids.append(f"{meth} seed {s}: every part has its one COMPLETED job, but {len(left)} of its files "
                                 f"are left out of the manifest ({', '.join(left[:3])}{', ...' if len(left) > 3 else ''}): "
                                 "a completed run is never dropped from the reading (section 6)")

    if voids:
        return void_out(L, res, "integrity, section 6", voids)

    # the public timestamp: without it, or with a held-out job before it, every result is exploratory
    late = res["late"]
    if C.get("timestamp") is None:
        late.append("no public timestamp record")
    else:
        try:
            ts = load(C["timestamp"])
            need(isinstance(ts, dict), "the timestamp record is not an object")
            posted = when(ts.get("posted"), "timestamp: posted")
            need(isinstance(ts.get("url"), str) and ts["url"], "timestamp: no URL")
            if ts.get("addendum_sha256") != MAN.get(C["addendum"]):
                late.append("the public timestamp does not post this addendum")
            if ts.get("lock_bundle_sha256") != MAN.get(C["lock_bundle"]):
                late.append("the public timestamp does not post this lock bundle")
            early = [j["job"] for j in hjobs if j["_t"] < posted and j["method"] != "hashes"]  # it reads no probe
            if early:
                late.append("held-out jobs submitted before the public timestamp: " + ", ".join(early))
        except (Bad, Unlisted) as e:
            late.append(f"the timestamp record is unusable ({e})")
    tag = " [exploratory]" if late else ""
    if late:
        L.append("EVERY RESULT BELOW IS EXPLORATORY (section 6; no claim is confirmatory): " + "; ".join(late))

    # every run, validated; a failure is recorded, never raised
    status = {m: {} for m in SEEDS}
    jobinfo = {m: {} for m in SEEDS}
    for meth, seeds in SEEDS.items():
        for s in seeds:
            ent = C[meth][str(s)]
            outs = outs_of(meth, ent)
            jb, why = run_jobs(hjobs, meth, s, outs, root)
            jobinfo[meth][s] = jb
            fl = files_of(meth, ent, H)
            listed = fl + ([measured_path(ent, K["measured_file"])] if meth in ("look", "shuffled") else [])
            if not all(p in MAN for p in listed):
                status[meth][s] = "its files are not all in the manifest (failed or unfinished); none opened"
                continue
            if jb is None:
                status[meth][s] = why
                continue
            lost = [p for p in (written_path(outs[part], j["job"], part) for part, j in jb.items()) if p not in MAN]
            if lost:
                status[meth][s] = ("its completed jobs' lists of written files are not all in the manifest: "
                                   + ", ".join(lost))
                continue
            try:
                r = score_run(meth, s, [load(p) for p in fl], ids, H, train, ctx)
                if meth in ("look", "shuffled"):
                    mp = measured_path(ent, K["measured_file"])
                    need(r["_measured"] == MAN[mp],
                         f"its made_with measured is not the SHA-256 of {mp}: the scores are not its measuring run's")
                check_written(meth, ent, jb, listed, load, lambda p: MAN[p])
                r["_jobs"] = jb
                status[meth][s] = r
            except (Bad, Unlisted) as e:
                status[meth][s] = str(e)
    reply_agree = []
    for k, s in enumerate(SEEDS["look"]):
        lk, sh = status["look"][s], status["shuffled"][s]
        if isinstance(sh, dict):
            if not isinstance(lk, dict):
                status["shuffled"][s] = f"its paired look run (seed {s}) failed, so the pairing cannot be checked"
            elif lk["_problems"] != sh["_problems"]:
                status["shuffled"][s] = f"its per-update problem ids differ from look seed {s}'s"
            elif None not in lk["_reply_sha"] + sh["_reply_sha"]:
                reply_agree.append(np.mean([a == b for a, b in zip(lk["_reply_sha"], sh["_reply_sha"])]))
        for meth in ("random", "refshift"):
            ps = SEEDS[meth][k]
            rd = status[meth][ps]
            if isinstance(rd, dict) and (not isinstance(lk, dict) or rd["_measured"] != lk["_measured"]):
                status[meth][ps] = f"its made_with measured is not look seed {s}'s: it was not made from that look run"
    for meth, d in status.items():
        for s, r in d.items():
            if not isinstance(r, dict):
                res["failed"].setdefault(meth, {})[s] = r
    if res["failed"]:
        L.append("failed runs (each counts as failed; every test or bar needing it does not beat):")
        for meth, d in res["failed"].items():
            for s, why in d.items():
                L.append(f"  {NAME[meth]} seed {s}: {why}")
    if "outcome" in res["failed"]:
        return void_out(L, res, "outcome", ["an outcome seed failed; without all three, every test does not beat"])

    S = {}
    for meth, seeds in SEEDS.items():
        for s in seeds:
            r = status[meth][s]
            if meth != "outcome" and isinstance(r, dict):
                for name, v in r.items():
                    if not name.startswith("_"):
                        S.setdefault(name, {})[s] = v
    G0 = np.array([status["outcome"][s]["_g0"] for s in SEEDS["outcome"]])
    GH = np.array([status["outcome"][s]["_gH"] for s in SEEDS["outcome"]])

    def greedy_line(meth):
        ok = [r for r in status[meth].values() if isinstance(r, dict)]
        if not ok:
            return f"{NAME[meth]}: no finished run"
        gH = "_gH" if meth == "outcome" else meth + "_greedy"
        return (f"{NAME[meth]} ({len(ok)} seeds) {np.mean([r['_g0'] for r in ok]):.3f} -> "
                f"{np.mean([r[gH] for r in ok]):.3f}")
    L.append(f"aggregate training effects (mean greedy pass over the n_h kept probes, update 0 -> H = {H}): "
             + "; ".join(greedy_line(m) for m in ("outcome", "llama", "whole")))
    aH = {s: status["outcome"][s]["_aH"] for s in SEEDS["outcome"]}
    res["answered_H"] = aH
    ans_words = "; ".join(f"seed {s} " + ("not readable (a probe's answered is not 0/1)" if a is None else f"{a:.3f}")
                          for s, a in aH.items())
    L.append(f"answered share at H = {H} of the outcome's greedy replies over the n_h = {len(ids)} kept probes, by seed "
             "(a report, not a test; section 2: the outcome is read at 1,024 tokens, so on LeetCode \"fixed\" partly "
             "means \"fits in 1,024 tokens\"): " + ans_words)

    excl = G0.sum(0) >= 2
    y_all = (GH.sum(0) >= 2).astype(int)
    keep = ~excl
    y = y_all[keep]
    n, m, e = len(y), int(y.sum()), int(excl.sum())
    ids_an = [i for i, k in zip(ids, keep) if k]
    fam = [cl[i] for i in ids_an]
    fpos = {f for f, t in zip(fam, y) if t}
    res.update(n_h=len(ids), e=e, n=n, m=m, families=len(set(fam)), families_pos=len(fpos))
    L.append(f"held-out probes {len(probes)}; kept by deduplication n_h = {len(ids)}")
    L.append("analysis population: kept probes less those whose update-0 greedy reply passes in two or more outcome "
             "seeds")
    L.append(f"excluded e = {e}; n = {n}; solved m = {m}; family clusters {len(set(fam))} "
             f"({len(fpos)} holding a solved probe)")
    if m in (0, n):
        return void_out(L, res, "outcome", ["m = 0 or m = n: areas are undefined; every test counts as does not beat"])

    A = {name: {s: v[keep] for s, v in d.items()} for name, d in S.items()}
    complete = {name for name, d in A.items() if len(d) == 3}

    L.append("ROC areas (ties half; tie share of solved-unsolved pairs) per seed; the mean over seeds; the seed spread:")
    for name in AREA_ROWS + EXPL_ROWS:
        cells, seeds = [], A.get(name, {})
        res["areas"][name] = {"seeds": {}, "mean": None}
        for s, v in seeds.items():
            a, t = auc(v, y)
            res["areas"][name]["seeds"][s] = (a, t)
            cells.append(f"{s}: {a:.3f} (ties {t:.3f})")
        if name in complete:
            vals = [x[0] for x in res["areas"][name]["seeds"].values()]
            res["areas"][name]["mean"] = float(np.mean(vals))
            cells.append(f"mean {np.mean(vals):.3f}; spread {max(vals) - min(vals):.3f}")
        else:
            cells.append("incomplete")
        L.append(f"  {NAME[name]}{' [exploratory]' if name in EXPL_ROWS else ''}: " + " | ".join(cells))

    W = boot_weights(y, fam)
    P = perm_swaps(fam)

    def compare(k, y_=y, W_=W, sel=None, P_=P):
        """Section 4: Beats and Loses from the permutation test (P_) at .025, the other readings from the interval
        (W_). The tests after H1 are read again below with Holm's levels."""
        if "look" not in complete or k not in complete:
            miss = [NAME[x] for x in ("look", k) if x not in complete]
            return {"reading": None, "why": " and ".join(miss) + " incomplete (a run failed)"}
        look = [v if sel is None else v[sel] for v in A["look"].values()]
        rival = [v if sel is None else v[sel] for v in A[k].values()]
        d, lo, hi, dropped = interval(look, rival, y_, W_)
        _, pb, pw = perm_test(look, rival, y_, P_, ranked=k in RANKED)
        return {"reading": reading(lo, hi, pb, pw), "diff": d, "L": lo, "U": hi, "p_better": pb, "p_worse": pw,
                "dropped": dropped, "why": ""}

    def level(x):
        return "not reached" if x == 0 else f"{x:.4f}"

    def cell(r):
        if r["reading"] is None:
            return f"does not beat ({r['why']})"
        qual = r["reading"] == "Loses" and r["L"] > -MARGIN
        lab = r["reading"] + (" (worse, by less than .05)" if qual else "")
        drop = f" ({r['dropped']} draws lacking a class left out)" if r["dropped"] else ""
        holm = (f"; Holm's levels {level(r['levels']['better'])} (look better), {level(r['levels']['worse'])} "
                "(rival better)" if "levels" in r else "")
        cov = (f" [this reading rests on the interval, whose coverage of 0 under section 7.1's null at the planned "
               f"design (1,000 sets, about +-.016) was {K['coverage']:.3f}, nominal .95]"
               if qual or r["reading"] in ("Matches", "Not worse by more than .05") else "")
        return (f"{lab}; difference {r['diff']:+.3f}, interval {r['L']:+.3f} to {r['U']:+.3f}{drop}; permutation p "
                f"{r['p_better']:.4f} (look better), {r['p_worse']:.4f} (rival better){holm}{cov}")

    L.append(f"test (decides Beats and Loses): one-sided paired permutation test, {PERMS} permutations, seed "
             f"{PERM_SEED}; each family's look and rival scores, all seeds together, swapped with probability 1/2; "
             f"statistic the difference of seed-mean areas; Beats if p (look better) is below its level, Loses if p "
             f"(rival better) is; the level is {ALPHA}, except for the tests after H1 in the order (Holm's step-down "
             f"at {ALPHA} for their family); scores enter as within-seed mid-ranks against: "
             + ", ".join(NAME[k] for k in RANKED) + "; every other rival on raw scores")
    L.append(f"interval (reported; decides Matches and Not worse by more than .05): stratified family-cluster "
             f"percentile bootstrap, {DRAWS} draws, seed {BOOT_SEED}; 95% = the 2.5th to 97.5th percentile; "
             f"m = {m}, n = {n}; its coverage of 0 under section 7.1's null at the planned design (n = 760, m = 53; "
             f"1,000 sets, about +-.016), not at this m and n: {K['coverage']:.3f} (nominal .95)")
    if "look" in complete:
        dl = np.mean([draw_areas(v, y, W) for v in A["look"].values()], 0)
        okd = np.isfinite(dl)
        lo, hi = np.percentile(dl[okd], [2.5, 97.5])
        L.append(f"  look mean area {res['areas']['look']['mean']:.3f}, interval {lo:.3f} to {hi:.3f}, "
                 f"width {hi - lo:.3f}" + (f" ({int((~okd).sum())} draws lacking a class left out)"
                                           if (~okd).any() else ""))

    # costs, from the reconciled jobs (draft 10; round 7 C's S1): a seed's cost is the summed minutes of the jobs that
    # did its work, each part's completed job and the continuations before it (continued()), since a part continued
    # across jobs uses the work of each; a seed counts if it has its completed jobs and every one of those counted jobs
    # ran on the named GPU (named()). Beside it: how much of that the continuations took, and, where the seeds differ,
    # the mean over every seed with its completed jobs, of any GPU type (round 5 A's N4). Failed attempts (every other
    # job: a rerun's failed predecessor, a TIMEOUT cut short) are listed on a line of their own, not in the figures.
    def named(j):
        return (j["gpu"] == K["gpu"] and j["constraint"] == K["constraint"] and j.get("features") == K["constraint"]
                and (float(j["minutes"]) == 0 or j.get("node") in K["nodes"]))
    mins, conts, anyg, failed_jobs = {}, {}, {}, []
    for meth in PARTS:
        got, cont, every_type = [], [], []
        for s in SEEDS[meth]:
            every = [j for j in hjobs if j["method"] == meth and j["seed"] == s]
            jb = jobinfo[meth][s]
            work = [j for j in every if jb is not None and (j is jb.get(j["part"])
                                                            or continued(j, limit_of(f"{meth}_{j['part']}")))]
            failed_jobs += [(meth, s, j) for j in every if not any(j is w for w in work)]
            if jb is None:
                continue
            cost = sum(float(j["minutes"]) for j in work)
            every_type.append(cost)
            if all(named(j) for j in work):
                got.append(cost)
                cont.append(sum(float(j["minutes"]) for j in work if j["state"] == "TIMEOUT"))
        mins[meth] = (float(np.mean(got)), len(got)) if got else (None, 0)
        anyg[meth] = (float(np.mean(every_type)), len(every_type)) if every_type else (None, 0)
        conts[meth] = float(np.mean(cont)) if cont else 0.0
    fails = {}
    for meth, _, j in failed_jobs:
        fails[meth] = fails.get(meth, 0.0) + float(j["minutes"])

    def ratio(a, b):
        x, z = mins[a][0], mins[b][0]
        return x / z if x is not None and z else None
    res["cost"] = {"minutes": {k: v[0] for k, v in mins.items()}, "seeds": {k: v[1] for k, v in mins.items()},
                   "llama/look": ratio("llama", "look"), "look/whole": ratio("look", "whole"),
                   "look/outcome": ratio("look", "outcome")}
    res["failed_minutes"] = fails            # summed over seeds, by method (draft 10: outside the figures)
    res["continued_minutes"] = conts         # the mean over counted seeds of the continuations' minutes
    res["failed_jobs"] = [j["job"] for _, _, j in failed_jobs]
    res["cost_any_gpu"] = anyg
    llr = res["cost"]["llama/look"]
    # amendment 4.2: Llama's and the whole run's parts on the box, whose minutes enter no ratio
    moved42 = isinstance(C.get("lambda"), dict) and "amendment42" in C["lambda"]
    costword = (f", at a measured cost ratio of {llr:.2f} (Llama's whole run over the whole look, {gpu_name(K)})"
                if llr is not None else
                "; no cost ratio is stated (Llama's runs were on the Lambda box, whose minutes enter no ratio; "
                "amendment 4.2)" if moved42 else "; no cost ratio is stated (not measured on one GPU type)")

    def minutes(k):
        return "not measured" if mins[k][0] is None else f"{mins[k][0]:.1f}"

    def h2_words(rd):
        if rd == "Matches":
            return f'"About as well as a finished run of another family"{costword}.'
        if rd == "Not worse by more than .05":
            return f'"Not shown to beat a finished run of another family; not worse by more than .05"{costword}.'
        if rd == "Beats":
            return f"Better than a finished Llama-3.1-8B-Instruct run with Qwen's settings{costword}."
        if rd == "Not shown to differ":
            return '"Not shown to match a finished run of another family."'
        if llr is None:
            return ('"Worse"; no cost claim (Llama\'s runs were on the Lambda box, whose minutes enter no ratio; '
                    'amendment 4.2).' if moved42 else '"Worse"; no cost claim (not measured on one GPU type).')
        return '"Cheaper but worse."' if llr > 1 else f'"Worse, and not cheaper" (measured cost ratio {llr:.2f}).'

    # primary tests: H1 a gate; the tests after it in the order by Holm's step-down, in each direction
    tests = {t: compare(k) for t, k in RIVAL.items()}
    gate, family = ORDER[0], list(ORDER[1:])
    for side, key in (("better", "p_better"), ("worse", "p_worse")):
        lev = holm_levels([(t, tests[t][key] if tests[t]["reading"] is not None else 1.0) for t in family])
        for t in family:
            tests[t].setdefault("levels", {})[side] = lev[t]
    for t in family:
        r = tests[t]
        if r["reading"] is not None:
            r["reading"] = reading(r["L"], r["U"], r["p_better"], r["p_worse"], r["levels"]["better"],
                                   r["levels"]["worse"])
    gate_beats = tests[gate]["reading"] == "Beats"
    for t in RIVAL:
        tests[t]["confirmatory"] = not late and t in ORDER and (t == gate or gate_beats)
    res["tests"] = tests

    # secondary bars, outside the order (computed before the tests are printed, so H1's sentence can be marked)
    bar_a = K["bar_a"]
    look_ok = "look" in complete
    look_area = res["areas"]["look"]["mean"]
    if not look_ok:
        a_state = "no reading"
    elif bar_a is None:
        a_state = "not applied"
    else:
        a_state = "holds" if look_area >= bar_a else "fails"
    bb = {k: compare(k) for k in BAR_B}
    beaten = {k: bb[k]["reading"] == "Beats" for k in BAR_B}
    missed = [NAME[k] for k in BAR_B if not beaten[k]]
    raw_missed = [NAME[k] for k in BAR_B if not beaten[k] and k != "refshift" and k not in RANKED]
    override = look_ok and (a_state == "fails" or bool(missed))
    res["bars"] = {"a": a_state, "b": beaten, "override": override, "detail": bb}

    fam_words = (f"; if it beats, {' and '.join(family)} by Holm's step-down at {ALPHA} for the family, in each "
                 "direction" if len(family) > 1 else (f"; if it beats, {family[0]} at {ALPHA}" if family else ""))
    L.append(f"primary tests ({gate} a gate, one-sided at {ALPHA} in each direction{fam_words}; a test after {gate} "
             f"is confirmatory only if {gate} beats)" + (f"; EVERY RESULT EXPLORATORY: {'; '.join(late)}" if late else ""))
    for t in ORDER + [t for t in ("H1", "H3", "H2") if t not in ORDER]:
        r = tests[t]
        tg = "" if r["confirmatory"] else " [exploratory]"
        L.append(f"{t} (look less {NAME[RIVAL[t]]}){tg}: {cell(r)} [the outcome read at 1,024 tokens (section 2); "
                 f"its answered share at H by seed: {ans_words}]")
        if r["reading"] is None:
            L.append('   wording: none; counts as "does not beat"')
            continue
        words = h2_words(r["reading"]) if t == "H2" else WORDS[t][r["reading"]]
        if t == "H1" and r["reading"] == "Beats" and override:
            words += " [overridden: bars (a) and (b) do not both hold; see the bars below]"
        L.append(f"   wording{tg}: {words}")
        if t == "H2" and RIVAL[t] not in RANKED and r["reading"] not in ("Beats", "Loses"):
            L.append(f"   note{tg}: Llama's end share is tested on raw scores, which section 7.1's scale null found "
                     "conservative (a size near 0), so not beating it is weaker evidence than its p values suggest")

    L.append(f"secondary bars (outside the order; all must hold){tag}:")
    if not look_ok:
        L.append(f"bar (a){tag}: look failed: no reading")
        L.append(f"bar (b){tag}: look failed: no reading")
        L.append(f"   no override: with the look failed there is no reading to override{tag}")
    else:
        L.append(f"bar (a){tag}: " + ("not applied (not confirmed before the lock)" if bar_a is None else
                                       f"look mean area {look_area:.3f} >= {bar_a}: {a_state}"))
        for k in BAR_B:
            L.append(f"bar (b){tag}: look less {NAME[k]}: {cell(bb[k])} -> {'beaten' if beaten[k] else 'not beaten'}")
        if not override:
            L.append(f"   bars (a) and (b) hold: no override{tag}")
        else:
            L.append('   Abstract: the look is called "a difficulty score"'
                     + (f"; rivals not beaten: {', '.join(missed)}" if missed else "")
                     + ("; bar (a) fails" if a_state == "fails" else "")
                     + (f" ({', '.join(raw_missed)} tested on raw scores, which section 7.1's scale null found "
                        "conservative)" if raw_missed else "")
                     + (". This overrides H1's \"Beats\" sentence, which follows it"
                        if tests["H1"]["reading"] == "Beats" else "") + f".{tag}")

    # the reported rival: an independent whole Qwen run
    rep = {k: compare(k) for k in REPORTED}
    res["reported"] = rep
    L.append(f"reported rival, outside the order (section 4){tag}:")
    for k in REPORTED:
        L.append(f"  look less {NAME[k]}: {cell(rep[k])}")
    if rep["whole"]["reading"] == "Beats":
        L.append(f"   wording{tag}: the look also ranks better than an independent whole training run read at H by 64 "
                 "replies a probe.")
    elif moved42 and mins["whole"][0] is None:  # amendment 4.2: the whole run's minutes are on the box
        L.append(f"   wording{tag}: the abstract states that the look is not shown to beat an independent whole "
                 f"training run read at H by 64 replies a probe, beside the look's measured cost, {minutes('look')} "
                 f"minutes a seed on {gpu_name(K)}; the whole run's minutes are on the Lambda box and enter no "
                 "cost (amendment 4.2).")
    else:
        L.append(f"   wording{tag}: the abstract states that the look is not shown to beat an independent whole "
                 f"training run read at H by 64 replies a probe, beside both measured costs: look {minutes('look')}, "
                 f"whole run {minutes('whole')} (minutes a seed on {gpu_name(K)}).")
    L.append(f"costs (measured minutes a seed on {gpu_name(K)} on nodes {', '.join(K['nodes'])}, each part's "
             f"completed job and its continuations summed; seeds counted){tag}: "
             + "; ".join(f"{NAME[k]} {minutes(k)} ({v[1]} seeds"
                         + (f"; {anyg[k][0]:.1f} over all {anyg[k][1]} completed seeds, any GPU type"
                            if anyg[k][1] != v[1] else "")
                         + (f"; of which {conts[k]:.1f} in continuations" if conts[k] else "") + ")"
                         for k, v in mins.items()))
    L.append("  a part cut off at its time limit continues in its next job, so its completed job and those "
             "continuations are its cost (section 3; draft 10, round 7 C's S1); failed attempts are listed apart: "
             + ("; ".join(f"{NAME[m]} seed {s} {j['part']} job {j['job']} {j['state']} {float(j['minutes']):.1f} "
                          "minutes" for m, s, j in failed_jobs) if failed_jobs else "none"))
    L.append("  ratios: " + "; ".join(f"{k} {'not measured' if v is None else f'{v:.2f}'}"
                                      for k, v in res["cost"].items() if k not in ("minutes", "seeds")))

    L.extend(exploratory(S, A, complete, y, y_all, keep, G0, GH, fam, ids_an, near, linked, diff, date, compare,
                         cell, reply_agree, C, load, rescore_notes(hjobs, C, K, root, load, MAN)))
    return "\n".join(L) + "\n", res, 0


def exploratory(S, A, complete, y, y_all, keep, G0, GH, fam, ids_an, near, linked, diff, date, compare, cell,
                reply_agree, C, load, rnotes=()):
    """Section 9's reads. No claim rests on them; every line is marked. S holds the scores over every kept probe,
    A over the analysed probes (update-0 passes excluded). rnotes: why the rescoring report is not counted
    (rescore_notes(); draft 10)."""
    X = []

    def area_of(name, y_, sel=None, src=None):
        src = A if src is None else src
        if name not in complete or y_.min() == y_.max():
            return None
        return mean_area([v if sel is None else v[sel] for v in src[name].values()], y_)

    def fmt(a):
        return "n/a" if a is None else f"{a:.3f}"

    X.append("exploratory (section 9; no claim rests on these):")
    X.append(f"  look mark 16 alone {fmt(area_of('look_m16', y))}; short run update 16 alone (16 replies) "
             f"{fmt(area_of('short_m16', y))}; end-only short run (64 at update 16) {fmt(area_of('short_end', y))}")
    X.append(f"  Llama greedy pass at H as a score {fmt(area_of('llama_greedy', y))}; answered share of 64 starting "
             f"replies {fmt(area_of('more64_answered', y))}; reference log-prob at mark 0 "
             f"{fmt(area_of('refshift_at0', y))}")
    for k, s in enumerate(SEEDS["outcome"]):
        X.append(f"  outcome seed {s} alone (greedy pass at H, analysed probes): look {fmt(area_of('look', GH[k][keep]))}")
    t = (((G0 == 0) & (GH == 1)).sum(0) >= 2).astype(int)
    X.append(f"  per-seed transfer outcome (fails at 0 and passes at H in the same seed, in two seeds), all kept "
             f"probes: {int(t.sum())} of {len(t)}; look {fmt(area_of('look', t, src=S))}")
    X.append(f"  outcome including update-0 passes, all kept probes: {int(y_all.sum())} of {len(y_all)} solved; look "
             f"{fmt(area_of('look', y_all, src=S))}")
    for g in sorted(set(diff[i] for i in ids_an)):
        sel = np.array([diff[i] == g for i in ids_an])
        X.append(f"  difficulty {g}: n {int(sel.sum())}, m {int(y[sel].sum())}; look {fmt(area_of('look', y[sel], sel))}")
    if date is not None:
        order = np.argsort(np.array([date[i] for i in ids_an]), kind="stable")
        half = np.zeros(len(ids_an), bool)
        half[order[: len(ids_an) // 2]] = True
        for lab, sel in (("earlier half by date", half), ("later half by date", ~half)):
            X.append(f"  {lab}: n {int(sel.sum())}, m {int(y[sel].sum())}; look {fmt(area_of('look', y[sel], sel))}")
    if "refshift_at0" in complete:
        at0 = np.mean(list(A["refshift_at0"].values()), 0)
        for q, idx in enumerate(np.array_split(np.argsort(at0, kind="stable"), 5), 1):
            sel = np.zeros(len(y), bool)
            sel[idx] = True
            X.append(f"  fifth {q} of reference log-prob at mark 0: n {int(sel.sum())}, m {int(y[sel].sum())}; look "
                     f"{fmt(area_of('look', y[sel], sel))}")
    single = [str(k) for k in range(len(y))]
    Wp, Pp = boot_weights(y, single), perm_swaps(single)
    for t_, k in RIVAL.items():
        X.append(f"  {t_}, probe level (families ignored in the test and the interval): "
                 f"{cell(compare(k, y, Wp, P_=Pp))}")
    for label, drop in (("statement-similarity top decile dropped", near),
                        ("held-out probes linked to a development probe (family key or token sequence) dropped",
                         linked)):
        sel = np.array([i not in drop for i in ids_an])
        ys = y[sel]
        if len(ys) and ys.min() != ys.max():
            fs = [f for f, k in zip(fam, sel) if k]
            Ws, Ps = boot_weights(ys, fs), perm_swaps(fs)
            for t_, k in RIVAL.items():
                X.append(f"  {t_}, {label} (n {int(sel.sum())}, m {int(ys.sum())}): "
                         f"{cell(compare(k, ys, Ws, sel, Ps))}")
        else:
            X.append(f"  {label}: n/a (one class left)")
    for label, feats in (("64 starting replies + Llama", ("more64", "llama")),
                         ("64 starting replies + reference shift", ("more64", "refshift"))):
        if all(f in complete for f in feats + ("look",)):
            base = [np.mean(list(A[f].values()), 0) for f in feats]
            look = np.mean(list(A["look"].values()), 0)
            X.append(f"  cross-validated logistic area (5 folds x 20), {label}: {logit_cv(base, y):.3f}; with the look "
                     f"{logit_cv(base + [look], y):.3f}")
        else:
            X.append(f"  cross-validated logistic area, {label}: n/a (a run failed)")
    if reply_agree:
        X.append("  shuffled pairs: share of updates whose sampled replies' hashes agree with the look's, by seed: "
                 + ", ".join(f"{a:.3f}" for a in reply_agree))
    if C.get("rescore"):
        try:
            r = load(C["rescore"])
            need(isinstance(r, dict) and type(r.get("replies")) is int and type(r.get("agree")) is int
                 and 0 <= r["agree"] <= r["replies"] and r["replies"] > 0, "rescore: layout")
            nd = r.get("not_done")
            nd = [x for x in nd if isinstance(x, str)] if isinstance(nd, list) else []
            X.append(f"  rescoring (section 7.5; reported only, the readings use the in-run scores)"
                     + (f" NOT COUNTED ({'; '.join(rnotes)}); its file says it" if rnotes else "")
                     + f" agrees with the in-run scores on {r['agree']} of {r['replies']} replies "
                     f"({r['agree'] / r['replies']:.4f})" + rescore_runs(r)
                     + "; runs not done when it ran, so not rescored (draft 10): " + (", ".join(nd) or "none"))
        except (Bad, Unlisted) as e:
            X.append(f"  rescoring record unusable: {e}")
    X.append("  not run: mean token entropy and error types (numeric.py's files record neither); mark 1; Llama "
             "forecasting its own outcome; MBPP split 1; the mechanism reads; any use in training")
    return X


def rescore_notes(jobs, C, K, root, load, MAN):
    """Why the rescoring report is not counted (draft 10; round 7 C's S3 and K's should-fix), [] when it is: one
    COMPLETED rescoring job, the last of its jobs; started after every run's job had ended (so a run it found without
    done had failed for good); its agreement file in that job's output folder and in its list of written files with its
    SHA-256; and made by the locked lcd_rescore.py (made_with lcd_rescore is RESCORE_SHA)."""
    if not C.get("rescore"):
        return []
    rj = sorted((j for j in jobs if j["method"] == "rescore"), key=lambda j: j["_t"])
    notes = [n for n in (limit_note(j, "rescore_run") for j in rj) if n]
    if notes:
        return notes
    done = [j for j in rj if j["state"] == "COMPLETED"]
    if len(done) != 1 or rj[-1] is not done[0]:
        return ["its jobs are not one COMPLETED job, the last: " + (", ".join(f"{j['job']} {j['state']}" for j in rj)
                                                                    or "none recorded")]
    j, out = done[0], []
    runs = [x for x in jobs if x["method"] in PARTS]
    early = [x for x in runs if x.get("end") is None or j.get("start") is None or x["end"] > j["start"]]
    if early:
        out.append(f"job {j['job']} started before run job {early[0]['job']} ended")
    folder = posixpath.dirname(C["rescore"]) or "."
    try:
        if resolve(folder, root) != resolve(j["out"], root):
            out.append(f"{C['rescore']} is not in job {j['job']}'s output folder {user_path(j['out'])}")
        else:
            lp = written_path(folder, j["job"], "run")
            if written_list(load(lp), lp).get(posixpath.basename(C["rescore"])) != MAN.get(C["rescore"]):
                out.append(f"{C['rescore']} is not in the list of files job {j['job']} wrote ({lp}), or has another "
                           "SHA-256 there")
        ag = load(C["rescore"])
        mw = ag.get("made_with") if isinstance(ag, dict) else None
        got = mw.get("lcd_rescore") if isinstance(mw, dict) else None
        if got != K.get("rescore_sha"):
            out.append(f"made by an lcd_rescore.py whose SHA-256 ({got or 'none'}) is not RESCORE_SHA "
                       f"({K.get('rescore_sha')})")
    except (Bad, Unlisted) as e:
        out.append(str(e))
    return out


def rescore_runs(r):
    """lcd_rescore.py's agreement by run (draft 9), as text: "; by run: outcome_41 779 of 779, ..." ("" when the record
    has no valid "runs")."""
    runs = r.get("runs")
    if not isinstance(runs, dict) or not all(isinstance(v, dict) and type(v.get("replies")) is int
                                             and type(v.get("agree")) is int for v in runs.values()):
        return ""
    return "; by run: " + ", ".join(f"{k} {v['agree']} of {v['replies']}" for k, v in sorted(runs.items()))


def void_out(L, res, kind, why):
    res["status"], res["void"] = "void", f"{kind}: {'; '.join(why)}"
    L.append(f"VOID ({kind}): " + "; ".join(why))
    L.append('every test counts as "does not beat"; nothing below is a result')
    for t in ("H1", "H3", "H2"):
        res["tests"][t] = {"reading": None, "why": "void", "confirmatory": False}
        L.append(f"{t} (look less {NAME[RIVAL[t]]}): void, does not beat")
    res["bars"] = {"a": "void", "b": {k: False for k in BAR_B}, "override": False}
    L.append("bar (a): void")
    L.append("bar (b): void")
    return "\n".join(L) + "\n", res, 1


# ---------------------------------------------------------------- the format rehearsal (section 7.1)
def rehearse(path, consts=None):
    """Section 7.1's format rehearsal: files that numeric.py and refshift_v4.py wrote on a few kept development
    probes, one seed per method, at the rehearsal's own seeds and lengths, and the job path of the runs submitted
    through lcd_submit.py --rehearse. Every format, made_with and pairing check of a reading is applied with the
    rehearsal's seed and update count, and the settings checks are applied again with section 3's: a check that fails
    only with section 3's values is a settings check, expected; one that fails with the rehearsal's own values must be
    resolved before the lock. Then the job path: the draft jobs_prelock.json (prelock()), the scheduler export and the
    submission record, reconciled by held_jobs() from the first recorded job on, with the record's jobs named
    REH_SUB_NAME; and for every rehearsed run whose jobs are in the record, run_jobs() (paths resolved against the
    config's folder), check_written(), the GPU type from TresPerNode (equal to GPU once GPU is filled), the
    constraint from the recorded sbatch line and Features (each equal to GPU_CONSTRAINT once filled; draft 9, round 6
    C's S1 and K's M2), the node (one of GPU_NODES), the recorded script's SHA-256 and the WorkDir (their form while
    SCRIPTS and CODE_DIR are PENDING; draft 9, C's M1). At least one rehearsed run must have its jobs in the record.
    The export must hold every job of the draft jobs_prelock.json (else refused; draft 9, C's M3), and no job of it may
    have a run after the window opens (K's M3). The training runs' evaluation files must carry a 0/1 "answered" for
    every probe (the outcome's answered share at H is read from it, section 2).
    Rescoring (draft 9; FACTS9.md section 4): the rescoring job, submitted through lcd_submit.py --rehearse with
    jobs/reh_rescore_run.sbatch, must be in the record, COMPLETED, writing outside every rehearsed run's path
    (rescore_apart), and its agreement file ("rescore") is read and printed: a report, as in a reading.
    Draft 10 (FACTS10.md section 5; round 7 C's MF4 and S7): the recorded jobs are bound to the rehearsal's own scripts
    and code folder (REH_SCRIPTS, REH_CODE_DIR); a job cut off at REH_TIME (10 minutes; Elapsed at least 9) or at its
    part's limit is a continuation (run_jobs(rehearsal=True)); the whole run must have at least one continuation
    before its completed job, whose list of written files covers the files of both; and the full content hashes job
    (jobs/reh_hashes_run.sbatch) must be in the record, COMPLETED, its hashes.txt ("hashes") in its list, the
    environment's and both model folders' hashes those of HASHES (measured), the code and the listings reported.
    The jobs submitted by hand before lcd_submit.py existed (12719041-3) are read for their files' formats only; they
    are in jobs_prelock.json like every earlier study job. No manifest, no score, no held-out probe.
    The config (paths relative to its folder), every key required except "commit" and "note":
      {"split": the rehearsal's split (numeric.py's layout; its probes kept development probes),
       "dedup": dedup_lcd.json, "ref": lcd_ref.json,
       "runs": {"look": {"seed": s, "measure": folder, "scores": file}, "shuffled": as "look",
                "random" | "more64" | "heat05" | "heat07" | "refshift": {"seed": s, "path": file},
                "short" | "whole" | "llama": {"seed": s, "path": run folder}},   (every method of REH_METHODS)
       "jobs_prelock": the jobs_prelock.json to be locked, "sacct": an export in sacct's layout, "submissions": the
       rehearsal's submission record, "rescore": the rescoring job's rescore_agreement.json (draft 9), "hashes": the
       hashes job's hashes.txt (draft 10), "commit": a commit id (optional: the record's committed history up to it
       must only append), "note": text (optional)}
    "whole" is a Qwen training run with --end-sample 64 (the outcome run's files are a subset of it), "llama" the same
    with Llama. Draft 11's rehearsal reads "whole" from jobs/reh_whole_run.sbatch's folder (seed 966, 8 updates, cut at
    10 minutes and continued; draft 10's 4-update run 969 finished inside the limit), a folder output end to end (round 6 C's M2). Returns (text, result, exit status: 0 every
    check passes under the rehearsal's own settings; 1 some do not; 2 refused; 3 reader error)."""
    K = constants()
    if consts:
        K.update(consts)
    try:
        return _rehearse(path, K)
    except Refuse as e:
        return f"REFUSED: {e}. Nothing was read.\n", {"status": "refused", "why": str(e)}, 2
    except Exception as e:
        return (f"READER ERROR: {type(e).__name__}: {e}. Nothing was read.\n",
                {"status": "error", "why": f"{type(e).__name__}: {e}"}, 3)


def rehearse_run(meth, e, load, raw, ids, train, ctx):
    """One rehearsed run: its failure under its own seed and length (None if it passes), the settings checks that fail
    only under section 3's seed and length, its record for the pairings, and the files it read (for the lists of
    written files)."""
    w = f"{NAME[meth]} (rehearsal)"
    two = meth in ("look", "shuffled")
    keys = ("measure", "scores") if two else ("path",)
    need(isinstance(e, dict) and type(e.get("seed")) is int and set(e) == {"seed", *keys}
         and all(isinstance(e[k], str) and e[k] for k in keys), f"{w}: the entry is not {{seed, {', '.join(keys)}}}")
    s, s0 = e["seed"], SEEDS[meth][0]
    ent = {"measure": e["measure"], "scores": e["scores"]} if two else e["path"]
    settings, fail, rec, paths = [], None, None, []

    def mw_settings(d):
        mw = d.get("made_with") if isinstance(d, dict) else None
        if not isinstance(mw, dict):
            return []
        want0, want = look_want(meth, s0), look_want(meth, s)
        return [f"made_with {k} ({mw[k]}, section 3: {want0[k]})" for k in want0
                if k in mw and not lcd_c.same(mw[k], want0[k]) and lcd_c.same(mw[k], want[k])]
    try:
        if meth in ONE_FILE:
            paths.append(ent)
            d = load(ent)
            if meth != "refshift":
                settings += mw_settings(d)
            rec = score_run(meth, s, [d], ids, None, train, ctx)
        else:
            folder = (ent["measure"] if two else ent).rstrip("/")
            cfg = load(f"{folder}/config.json")
            need(isinstance(cfg, dict) and type(cfg.get(CFG["steps"])) is int and cfg[CFG["steps"]] > 0,
                 f"{w}: config.json has no positive whole number of steps")
            n = cfg[CFG["steps"]]
            kind = {"look": "measure", "shuffled": "measure_shuffled"}.get(meth, meth)
            trains = meth in ("whole", "llama")
            H = n if trains else 100
            reh = {"steps": n, "eval_at": None}
            if trains and n % 25:
                reh["eval_at"] = cfg.get(CFG["eval_at"])
                settings.append(f"eval_at not judged at {n} updates (evaluations every 25 from 0; the held-out runs' "
                                "own configs show it at H)")
            spec0 = run_spec(kind, s0, 100)
            spec1 = run_spec(kind, s, H)
            spec1["steps"] = n
            if reh["eval_at"] is not None:
                spec1["eval_at"] = reh["eval_at"]
            bad1 = lcd_c.config_diff(cfg, spec1)
            settings += [f"config.json {k} ({cfg.get(CFG[k])}, section 3: {spec0[k]})"
                         for k in lcd_c.config_diff(cfg, spec0) if k not in bad1]
            data = []
            for p in files_of(meth, ent, H):
                if trains and p.endswith(f"/evals/{H:04d}.json") and H % 25 and raw(p) is None:
                    settings.append(f"evals/{H:04d}.json absent (evaluations every 25 updates); evals/0000.json stands "
                                    "in")
                    p = f"{folder}/evals/0000.json"
                paths.append(p)
                data.append(load(p))
            if trains and raw(f"{folder}/evals/0100.json") is None:
                settings.append("evals/0100.json absent (section 3's H = 100)")
            n0 = 100 if trains else 16
            if isinstance(data[1], list) and len(data[1]) == n != n0:
                settings.append(f"steps.jsonl: {n} updates, not {n0}")
            if two:
                settings += mw_settings(data[2])
            rec = score_run(meth, s, data, ids, H, train, ctx, reh)
            if trains:
                need(answered_share(data[2], ids) is not None and answered_share(data[3], ids) is not None,
                     f"{w}: an evaluation file's answered is not 0/1 for every probe (section 2 reports the outcome's "
                     "answered share at H from it)")
            if two:
                paths.append(f"{folder}/{MEASURED_FILE}")
                mb = raw(f"{folder}/{MEASURED_FILE}")
                need(mb is not None, f"{w}: the measuring run has no {MEASURED_FILE}")
                need(rec["_measured"] == sha(mb), f"{w}: made_with measured is not the SHA-256 of its measuring run's "
                                                  f"{MEASURED_FILE}")
    except (Bad, Unlisted) as x:
        fail, rec = str(x), None
    return {"seed": s, "fail": fail, "settings": settings, "rec": rec, "paths": paths}


def _rehearse(path, K):
    root = os.path.dirname(os.path.abspath(path))

    def where(p):
        return p if os.path.isabs(p) else os.path.join(root, p)

    def raw(p):
        try:
            with open(where(p), "rb") as f:
                return f.read()
        except OSError:
            return None

    def load(p):
        b = raw(p)
        if b is None:
            raise Bad(f"{p} is missing")
        return parse(b, p)

    b = raw(os.path.basename(path))
    if b is None:
        raise Refuse("the rehearsal config cannot be read")
    try:
        R = json.loads(b, parse_constant=_no_constant)
    except ValueError:
        raise Refuse("the rehearsal config is not valid JSON")
    paths_needed = ("split", "dedup", "ref", "jobs_prelock", "sacct", "submissions", "rescore", "hashes")
    if (not isinstance(R, dict) or not all(isinstance(R.get(k), str) and R[k] for k in paths_needed)
            or not isinstance(R.get("runs"), dict)):
        raise Refuse('the rehearsal config needs "split", "dedup", "ref", "jobs_prelock" (the draft to be locked), '
                     '"sacct", "submissions", "rescore" and "hashes" (paths) and "runs" (section 7.1 rehearses the job '
                     'path, a continuation, rescoring and the full content hashes too)')
    extra = set(R) - {"split", "dedup", "ref", "runs", "jobs_prelock", "sacct", "submissions", "rescore", "hashes",
                      "commit", "note"}
    if extra:
        raise Refuse(f"the rehearsal config has keys the reader does not know: {', '.join(sorted(extra))}")
    if R.get("commit") is not None and (not isinstance(R["commit"], str) or not R["commit"]):
        raise Refuse("the rehearsal config's commit is neither a commit id nor absent")
    odd = set(R["runs"]) - set(REH_METHODS)
    if odd:
        raise Refuse(f"the rehearsal config names methods it cannot rehearse: {', '.join(sorted(odd))}")
    lack = [m for m in REH_METHODS if m not in R["runs"]]
    if lack:
        raise Refuse(f"the rehearsal config lacks methods: {', '.join(lack)} (section 7.1 rehearses every one)")
    try:
        split, dd = load(R["split"]), load(R["dedup"])
        need(isinstance(split, dict) and isinstance(dd, dict) and isinstance(dd.get("dev"), dict)
             and isinstance(dd.get("held"), dict), "the split or dedup_lcd.json is not in its layout")
        ids = id_list(split.get("probe"), "rehearsal split: probe")
        train = set(id_list(split.get("train"), "rehearsal split: train"))
        dev = set(id_list(dd["dev"].get("kept"), "dedup_lcd.json: dev kept"))
        held = set(id_list(dd["held"].get("kept"), "dedup_lcd.json: held kept"))
    except Bad as x:
        raise Refuse(f"the rehearsal's split or dedup file is unusable ({x})")
    if not ids or not set(ids) <= dev or set(ids) & held or set(ids) & train:
        raise Refuse("the rehearsal reads kept development probes only (none held out, none in its training list)")
    ref_b = raw(R["ref"])
    if ref_b is None:
        raise Refuse("lcd_ref.json cannot be read")
    split_sha, ref_sha = sha(raw(R["split"])), sha(ref_b)
    ctx = {"split": split_sha, "split_name": R["split"], "ref": ref_sha}
    fails = []
    L = ["=== protocol v4 reader: FORMAT REHEARSAL (section 7.1) on kept development probes; no held-out probe and no "
         "score is read; nothing below is a result ==="]
    L.append(f"split {R['split']} sha256 {split_sha}: {len(ids)} probes, all kept development probes; training list "
             f"{len(train)}")
    lk = K["locked"]["lcd_ref"]
    pre = ref_sha.startswith(K["ref_prefix"])
    L.append(f"lcd_ref.json {R['ref']} sha256 {ref_sha}: "
             + ("LOCKED['lcd_ref'] still PENDING" if lk == "PENDING" else
                "the file fixed at the lock" if lk == ref_sha else "NOT the file fixed at the lock")
             + f"; begins with {K['ref_prefix']}: {'yes' if pre else 'NO'}")
    if not pre:
        fails.append(f"lcd_ref.json's SHA-256 does not begin with {K['ref_prefix']}")
    if lk not in ("PENDING", ref_sha):
        fails.append("lcd_ref.json is not the file fixed at the lock")
    res = {"status": "rehearsed", "runs": {}, "fails": fails, "jobs": None}
    out = {}
    for meth in REH_METHODS:
        e = R["runs"][meth]
        try:
            r = rehearse_run(meth, e, load, raw, ids, train, ctx)
        except Bad as x:
            r = {"seed": e.get("seed") if isinstance(e, dict) else None, "fail": str(x), "settings": [], "rec": None,
                 "paths": []}
        out[meth] = r
        res["runs"][meth] = {"seed": r["seed"], "fail": r["fail"], "settings": r["settings"]}
        if r["fail"]:
            fails.append(f"{NAME[meth]} seed {r['seed']}: {r['fail']}")
            L.append(f"{NAME[meth]} seed {r['seed']}: FAILS under the rehearsal's own seed and length: {r['fail']}")
        else:
            L.append(f"{NAME[meth]} seed {r['seed']}: every format and made_with check passes under the rehearsal's own "
                     "seed and length")
        if r["settings"]:
            L.append("   settings checks failing only because of the rehearsal's seed and length: "
                     + "; ".join(r["settings"]))
    lkr = out["look"]["rec"]
    if lkr is None:
        L.append("pairings: not checked (the look failed)")
    else:
        for m in ("shuffled", "random", "refshift"):
            r = out[m]["rec"]
            if r is None:
                continue
            if m == "shuffled":
                ok = out[m]["seed"] == out["look"]["seed"] and r["_problems"] == lkr["_problems"]
                why = "its seed and per-update problem ids are the look's"
            else:
                ok = r["_measured"] == lkr["_measured"]
                why = "its made_with measured is the look's"
            L.append(f"pairing, {NAME[m]}: {why}: {'yes' if ok else 'NO'}")
            if not ok:
                fails.append(f"{NAME[m]} seed {out[m]['seed']}: the pairing with the look fails ({why}: no)")

    # the job path: the draft jobs_prelock.json, the scheduler export and the submission record (all required)
    hj = None
    try:
        lock, pre_jobs, roles = prelock(load(R["jobs_prelock"]), K["base_rate_job"], K.get("first_job"))
        rows = sacct_rows(load(R["sacct"]), R["sacct"])
        export_covers(rows, pre_jobs, R["sacct"])  # refused, as in a reading (draft 9, round 6 C's M3)
        subs = submissions(load(R["submissions"]), R["submissions"], rehearsal=True)
        if R.get("commit"):
            why = append_only(record_history(where(R["submissions"]), R["commit"]), sha(raw(R["submissions"])))
            need(why is None, f"{R['submissions']} was not only appended to in its committed history ({why})")
        pre_ids = {j["job"] for j in pre_jobs}
        firsts = [rows[j]["_t"] for j in subs if j in rows]
        opens = min(firsts) if firsts else lock
        # draft 10 (round 7 C's S7): the rehearsal's own scripts and code folder, REH_SCRIPTS and REH_CODE_DIR, so
        # the equality checks run on real data (a value still PENDING is checked for its form only, as in draft 9)
        hj, others = held_jobs(subs, rows, opens, pre_ids, roles, name=REH_SUB_NAME,
                               bind={"scripts": K["reh_scripts"], "code_dir": K["reh_code_dir"]})
        absent = [j for j in subs if j not in pre_ids]
        need(not absent, "jobs_prelock.json must also list the rehearsal's recorded jobs, which run before the real "
                         f"lock; missing: {', '.join(absent)}")
        L.append(f"jobs_prelock.json {R['jobs_prelock']} (the draft to be locked): {len(pre_jobs)} jobs before the "
                 "lock; its roles' states are their states in the export")
        L.append(f"scheduler export {R['sacct']}: {len(rows)} jobs, every row parsed; submission record "
                 f"{R['submissions']}: {len(subs)} jobs, each in the export named {REH_SUB_NAME} and recorded within "
                 f"{RECORD_WINDOW} minutes of its Submit; every other study job in the export precedes the first "
                 "recorded one and is in jobs_prelock.json")
        L.append(f"other projects' jobs from the first recorded job on (listed, not read): {len(others)}"
                 + (": " + ", ".join(f"{j} {n}" for j, n in others) if others else ""))
        res["jobs"] = {"rows": len(rows), "recorded": len(subs), "others": len(others), "runs": []}
    except Bad as x:
        hj = None
        fails.append(f"jobs: {x}")
        L.append(f"jobs: FAILS: {x}")
    if hj is not None:
        tried, done = 0, []
        for meth in REH_METHODS:
            r = out[meth]
            if not any(j["method"] == meth and j["seed"] == r["seed"] for j in hj):
                continue
            tried += 1
            if r["rec"] is None:
                L.append(f"submission path, {NAME[meth]} seed {r['seed']}: not checked (its files failed above)")
                continue
            e = R["runs"][meth]
            ent = {"measure": e["measure"], "scores": e["scores"]} if meth in ("look", "shuffled") else e["path"]
            jb, why = run_jobs(hj, meth, r["seed"], outs_of(meth, ent), root, rehearsal=True)
            try:
                need(jb is not None, f"its job record fails: {why}")
                check_written(meth, ent, jb, r["paths"], load, lambda p: sha(raw(p)))
                mine = [j for j in hj if j["method"] == meth and j["seed"] == r["seed"]]
                conts = [j for j in mine if continued(j, limit_of(f"{meth}_{j['part']}", True))]
                if meth == "whole":  # draft 10 (FACTS10.md section 5; round 7 C's MF4): the continuation rehearsed
                    need(conts, "no job of it is a continuation (TIMEOUT at REH_TIME, "
                                f"{elapsed_minutes(REH_TIME, 'REH_TIME'):.0f} minutes, Elapsed at least a minute "
                                "less): the continuation is not rehearsed")
                    lp = written_path(outs_of(meth, ent)["run"], jb["run"]["job"], "run")
                    res["jobs"]["continuation"] = {"jobs": [j["job"] for j in mine], "continued": len(conts),
                                                   "listed": len(written_list(load(lp), lp))}
                    L.append(f"continuation (draft 10): {NAME[meth]} seed {r['seed']}'s jobs "
                             + ", ".join(f"{j['job']} {j['state']} {j['minutes']:.1f} minutes (limit "
                                         + ("none" if j.get("timelimit") is None else f"{j['timelimit']:.0f}")
                                         + ")" for j in mine)
                             + f": {len(conts)} continuation(s), then the completed job, in one folder; its list "
                               f"{lp} covers the {res['jobs']['continuation']['listed']} files there, the "
                               "continuations' included")
                for j in jb.values():
                    need(j["gpu"], f"its job {j['job']}'s TresPerNode ({j['tres'] or 'empty'}) names no GPU type, or "
                                   "not exactly one GPU")
                    need(K["gpu"] in ("PENDING", j["gpu"]), f"its job {j['job']} requested {j['gpu']}, not GPU "
                                                            f"{K['gpu']}")
                    need(K["constraint"] in ("PENDING", j["constraint"]),
                         f"its job {j['job']}'s sbatch line does not carry --constraint={K['constraint']} (GPU "
                         f"{gpu_name(K)}, section 3)")
                    need(K["constraint"] in ("PENDING", j.get("features")),
                         f"its job {j['job']}'s Features ({j.get('features') or 'none'}) is not {K['constraint']} "
                         "(draft 9, round 6 K's M2)")
                    need(j.get("node") in K["nodes"], f"its job {j['job']} ran on {j.get('node') or 'no node'}, not on "
                                                      f"{' or '.join(K['nodes'])} (draft 9, round 6 C's S1)")
                done.append(meth)
                L.append(f"submission path, {NAME[meth]} seed {r['seed']}: "
                         + "; ".join(f"{part} job {j['job']} {j['gpu']} by constraint {j['constraint'] or 'none'}, "
                                     f"Features {j.get('features') or 'none'}, node {j.get('node') or 'none'}, WorkDir "
                                     f"{user_path(j.get('workdir', '')) or 'none'}, script sha256 "
                                     f"{j.get('script_sha256', 'none')} ({j['state']}, {j['minutes']:.1f} minutes)"
                                     for part, j in jb.items())
                         + "; one completed job a part, written to the configured path; every file read is in its "
                           "list of written files; the GPU type from a real TresPerNode, the constraint from the "
                           "recorded sbatch line, Features and the node from the scheduler")
            except Bad as x:
                fails.append(f"{NAME[meth]} seed {r['seed']}, its jobs: {x}")
                L.append(f"submission path, {NAME[meth]} seed {r['seed']}: FAILS: {x}")
        # rescoring rehearsed (draft 9; FACTS9.md section 4): its job in the record, COMPLETED, writing outside every
        # rehearsed run's path; its agreement read and printed
        try:
            rj = [j for j in hj if j["method"] == "rescore"]
            need(rj, "the rescoring job (jobs/reh_rescore_run.sbatch through lcd_submit.py --rehearse) is not in the "
                     "submission record")
            need([j["state"] for j in rj].count("COMPLETED") == 1 and rj[-1]["state"] == "COMPLETED",
                 "the rescoring job did not end with one COMPLETED job: " + ", ".join(f"{j['job']} {j['state']}"
                                                                                      for j in rj))
            paths = []
            for m in REH_METHODS:
                e = R["runs"][m] if isinstance(R["runs"][m], dict) else {}
                paths += [e[k] for k in ("measure", "scores", "path") if isinstance(e.get(k), str) and e[k]]
            rescore_apart(rj, None, root, paths)
            ag = load(R["rescore"])
            need(isinstance(ag, dict) and type(ag.get("replies")) is int and type(ag.get("agree")) is int
                 and 0 <= ag["agree"] <= ag["replies"] and ag["replies"] > 0,
                 f"{R['rescore']}: not lcd_rescore.py's layout (replies, agree)")
            res["jobs"]["rescore"] = {"replies": ag["replies"], "agree": ag["agree"]}
            mw = ag.get("made_with") if isinstance(ag.get("made_with"), dict) else {}
            L.append(f"rescoring: job {rj[-1]['job']} (COMPLETED, {rj[-1]['minutes']:.1f} minutes, node "
                     f"{rj[-1].get('node') or 'none'}) wrote {user_path(rj[-1]['out'])}, outside every rehearsed run's "
                     f"path; {R['rescore']}: the rescored scores agree with the in-run scores on {ag['agree']} of "
                     f"{ag['replies']} replies" + rescore_runs(ag) + "; made with lcd_rescore.py "
                     + str(mw.get("lcd_rescore", "(not recorded)")) + "; not done: "
                     + (", ".join(ag["not_done"]) if isinstance(ag.get("not_done"), list) and ag["not_done"]
                        else "none") + " (a report)")
        except Bad as x:
            fails.append(f"rescoring: {x}")
            L.append(f"rescoring: FAILS: {x}")
        # the full content hashes rehearsed (draft 10; FACTS10.md sections 3 and 5): one COMPLETED job, the last of
        # its folder, its hashes.txt in its list, the environment's and both model folders' hashes the measured ones
        try:
            hz = sorted((j for j in hj if j["method"] == "hashes"), key=lambda j: j["_t"])
            need(hz and hz[-1]["state"] == "COMPLETED", "the hashes job (jobs/reh_hashes_run.sbatch through "
                                                        "lcd_submit.py --rehearse) did not end COMPLETED: "
                 + (", ".join(f"{j['job']} {j['state']}" for j in hz) or "none recorded"))
            j = hz[-1]
            folder = posixpath.dirname(R["hashes"]) or "."
            need(resolve(folder, root) == resolve(j["out"], root),
                 f"{R['hashes']} is not in the hashes job {j['job']}'s output folder {user_path(j['out'])}")
            got = hashes_text(load(R["hashes"]), R["hashes"])
            lp = written_path(folder, j["job"], "run")
            need(written_list(load(lp), lp).get(posixpath.basename(R["hashes"])) == sha(raw(R["hashes"])),
                 f"{R['hashes']} is not in the list of files job {j['job']} wrote ({lp})")
            bad = [k for k in ("environment", "qwen", "llama") if got[k] != HASHES[k]]
            need(not bad, f"{R['hashes']}: " + "; ".join(f"{k} {got[k]}, measured {HASHES[k]}" for k in bad))
            res["jobs"]["hashes"] = got
            L.append(f"full content hashes: job {j['job']} (COMPLETED, {j['minutes']:.1f} minutes, node "
                     f"{j.get('node') or 'none'}); environment, Qwen3-4B and Llama-3.1-8B-Instruct as measured "
                     f"(FACTS10.md section 3); code {got['code']}, Qwen listing {got['qwen_listing']}, Llama listing "
                     f"{got['llama_listing']} (the rehearsal's code folder; reported)")
        except Bad as x:
            fails.append(f"full content hashes: {x}")
            L.append(f"full content hashes: FAILS: {x}")
        res["jobs"]["runs"] = done
        if not any(j["method"] == "whole" for j in hj):
            fails.append("the continuation is not rehearsed: no job of the whole run is in the submission record "
                         "(draft 10, section 7.1)")
            L.append("continuation: FAILS: no job of the whole run is in the submission record")
        if not tried:
            fails.append(f"no rehearsed run was submitted through lcd_submit.py's rehearsal mode ({REH_SUB_NAME}): the "
                         "submission path is not rehearsed")
            L.append("submission path: FAILS: no rehearsed run's jobs are in the submission record")
    if fails:
        L.append(f"REHEARSAL: {len(fails)} check(s) fail under the rehearsal's own seeds and lengths; each is resolved "
                 "before the lock:")
        L.extend(f"  {x}" for x in fails)
        return "\n".join(L) + "\n", res, 1
    L.append("REHEARSAL: every check passes under the rehearsal's own seeds and lengths; the settings checks listed fail "
             "only because of them")
    return "\n".join(L) + "\n", res, 0


# ---------------------------------------------------------------- the invocation
def main(cfg_path, consts=None, git=True, log_path=None, commit=None):
    """Reads one config. consts replaces fixed values for synthetic sets only (test_reader.py): with consts, or with
    git False, read() refuses any config whose manifest_commit is not "synthetic". The command line passes neither.
    Returns (output text, result, exit status)."""
    K = constants()
    if consts:
        K.update(consts)
    K["test"] = consts is not None or not git
    root = os.path.dirname(os.path.abspath(cfg_path))
    log_path = log_path or os.path.join(root, "lcd_read.log")
    entry = {"time": lcd_c.now_et(), "event": "start", "argv": list(sys.argv), "config": os.path.basename(cfg_path),
             "reader_sha256": file_sha(os.path.abspath(__file__)), "lcd_c_sha256": file_sha(lcd_c.__file__),
             "config_sha256": file_sha(cfg_path), "manifest_sha256": None, "addendum_sha256": None,
             "test_call": K["test"]}
    try:
        with open(cfg_path, "rb") as f:
            C = json.loads(f.read())
        entry["manifest_sha256"] = file_sha(os.path.join(root, C["manifest"]))
        entry["addendum_sha256"] = file_sha(os.path.join(root, C["addendum"]))
    except Exception:
        pass  # an unreadable config is refused below; the log still records the attempt

    def log(x):
        with open(log_path, "a") as f:
            f.write(json.dumps(x) + "\n")
    try:
        log(entry)
    except OSError:
        return "REFUSED: the invocation log cannot be written. Nothing was read.\n", {"status": "refused"}, 2
    try:
        text, res, code = read(cfg_path, K, git, commit)
    except Refuse as e:
        text, res, code = f"REFUSED: {e}. Nothing was read.\n", {"status": "refused", "why": str(e)}, 2
    except Exception as e:  # section 7.7: a reader error prints nothing but this
        text, res, code = (f"READER ERROR: {type(e).__name__}: {e}. Nothing was read.\n",
                           {"status": "error", "why": f"{type(e).__name__}: {e}"}, 3)
    try:
        log({"time": lcd_c.now_et(), "event": "end", "config": entry["config"],
             "reader_sha256": entry["reader_sha256"], "lcd_c_sha256": entry["lcd_c_sha256"],
             "config_sha256": entry["config_sha256"], "manifest_sha256": entry["manifest_sha256"],
             "addendum_sha256": entry["addendum_sha256"], "output_sha256": sha(text.encode()), "exit": code,
             "status": res.get("status")})
    except OSError:
        text += "WARNING: the end line could not be written to lcd_read.log (section 7.7); record this run by hand.\n"
    return text, res, code


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--rehearse":
        out, _, status_code = rehearse(sys.argv[2])
        sys.stdout.write(out)
        sys.exit(status_code)
    if len(sys.argv) == 4 and sys.argv[1] == "--prelock":
        out, status_code = make_prelock(sys.argv[2], sys.argv[3])
        sys.stdout.write(out)
        sys.exit(status_code)
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python lcd_read.py CONFIG.json [MANIFEST_COMMIT] | python lcd_read.py --rehearse "
                 "REHEARSAL.json | python lcd_read.py --prelock SPEC.json OUT.json")
    out, _, status_code = main(sys.argv[1], commit=sys.argv[2] if len(sys.argv) == 3 else None)
    sys.stdout.write(out)
    sys.stdout.write(f"(outside the compared output) lcd_read.py sha256 {file_sha(os.path.abspath(__file__))}; lcd_c.py "
                     f"sha256 {file_sha(lcd_c.__file__)}; both are also in lcd_read.log\n")
    sys.exit(status_code)
