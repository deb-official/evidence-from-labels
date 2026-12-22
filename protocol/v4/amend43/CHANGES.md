# Changes: protocol v4, drafts 10 to 12 and the lock

## Amendment 4.3 (Tue 2026-12-22; after the lock and the box's runs, before any held-out outcome was read)

The box's hashes job after its runs (60000032) found 285 networkx bytecode caches added to the box's environment.
Every other file is unchanged, and every other line equals the locked values (PROTOCOL.md section 7.10). 4.3 lets an
environment line pass when it differs by such caches alone, shown by an envcheck folder bound to the job's line by its
SHA-256.

- **lcd_read.py.** An optional config entry "amendment43" ({"record", "envcheck": {name: folder}}), refused if it has
  another shape or names a Lambda envcheck without a "lambda" entry. env_allow holds section 7.10's five conditions,
  and hashes_check uses it for the environment line only, for a job with an envcheck folder. The test is void if 4.3
  was fixed before the lock or before 4.2 (or 4.1). One report line lists each use. New constants ENVCHECK_KEYS,
  ENV_LISTING, ENV_EXTRA and PYC. Without "amendment43" the reader is 4.2's, output for output.
- **make_synthetic.py.** A synthetic environment listing (SYN_ENV_FILES, with two networkx caches in SYN_ENV_EXTRA).
  Under any ("lambda43...",) tamper (which implies ("lambda42",)), the locked environment value is its hash and the
  box's hashes job after its runs lists the two caches. There is one clean set, an Explorer variant (lambda43_explorer),
  a case where the envcheck is not needed (lambda43_unneeded), and the faults lambda43_noenvcheck, _nonpyc, _nosource,
  _other_listing, _changed, _dup, _qwen and _early. Sets without such a tamper are byte-identical to 4.2's.
- **test_reader.py.** t_amend43: 16 checks.
  - It reads the clean set, the Explorer variant and the unneeded-envcheck case; the clean set gives the same tests
    and bars as 4.2 alone.
  - Each of the eight faults voids.
  - It refuses two malformed entries and a Lambda envcheck without "lambda".
  - It has a unit check of PYC.
  Its outputs are kept apart (TEXTS43).
- **lcd_submit.py and the 15 job scripts:** unchanged.

## Amendment 4.2 (Mon 2026-12-21; after the lock, before any held-out outcome was read)

The six parts 4.1 kept on Explorer (llama 44-46, whole 71-73) stayed queued with no start time while the box's GPUs
fell idle. With the author's go they move to the box (PROTOCOL.md section 7.9); their Explorer jobs 12761999-12762001
and 12762569-71, cancelled while queued, are attempts. The cost: the llama/look and look/whole ratios are not measured,
so H2 carries no cost claim.

- **lcd_read.py.** The "lambda" entry may carry "amendment42" (lcd_amend42.json); without it the reader is 4.1's,
  output for output. With it: box jobs of llama and whole allowed, void if submitted before 4.2's "locked"; the box's
  "after" hashes job held to all of HASHES (its "before" job, run while the box held no Llama folder, to LAMBDA_HASHES
  only); a box hashes job recorded at another folder, which the locked script refuses (job 60000016), listed on the
  Lambda line and read as neither check; the Lambda line names both amendments and counts llama and whole; H2's
  no-ratio wording and the reported whole-run line say why no cost is stated (the "not measured on one GPU type" and
  "both measured costs" sentences would be untrue). New constant LAMBDA42_METHODS. The void for ids in both records
  now gives the box's actual FirstJobId, 60000000.
- **make_synthetic.py.** A ("lambda42",) tamper moves Llama and whole as well, with an Explorer job of each cancelled
  while queued and the box's "after" hashes job holding the Llama folder's lines; faults lambda42_early,
  lambda42_after_llama, lambda42_after_listing, lambda42_started; cases lambda42_refused and lambda_refused (a refused
  hashes job, FAILED in 0 minutes, under 4.2 and under 4.1 alone).
- **test_reader.py.** t_amend42: 12 checks (a clean set and the default set read, with the same tests and bars as 4.1
  alone, the two ratios not measured and no printed cost claim for the moved parts; the four faults; the refused hashes
  job read and listed under 4.2, read under 4.1 alone; a lambda hashes entry with a third path refused). Its outputs
  are kept apart (TEXTS42).
- **lcd_submit.py and the 15 job scripts:** unchanged.

## Amendment 4.1 (Sun 2026-12-20, written Mon 2026-12-21; after the lock, before any held-out outcome was read)

Explorer's fair-share left the remaining held-out jobs queued (earliest start Mon 12-21 14:53, priority near 5,290
against 8,000 to 11,000), and Research Computing takes no reservations. With the author's go, four rival parts (more64
61-63, heat05 64-66, heat07 67-69, short 51-53) may run on one Lambda machine of the same GPU type, set up as a copy of
Explorer (PROTOCOL.md section 7.8). Explorer jobs 12761097-99, cancelled while queued, are attempts.

- **lcd_read.py.** An optional config entry "lambda" ({"submissions", "sacct", "hashes": {"before", "after"},
  "amendment"}); without it the reader is draft 12's, output for output. With it: the box's record reconciled with its
  own export; no job id in both records; attempts, continuations and lists of written files over the union of both;
  voids for a Lambda job of another method, one submitted before the amendment, one on another node, and a part run on
  both machines; the box's own hashes pair (environment, qwen, code, qwen_listing; no Llama folder there); Explorer's
  "after" hashes job must follow every Lambda job; one report line after the jobs line, naming the box's GPU; Lambda
  minutes never counted on the named GPU nor in a ratio. New constants LAMBDA_METHODS, LAMBDA_NODE ("lam1"),
  LAMBDA_HASHES, LAMBDA_KEYS; constants() gains "lambda_node".
- **make_synthetic.py.** A ("lambda",) tamper moves those parts to a second record and export on a synthetic node,
  with the box's hashes pair, and six faults: lambda_disallowed, lambda_four_attempts, lambda_started,
  lambda_no_hashes_before, lambda_unexported, lambda_early. A job cancelled while queued is exported as sacct prints
  one ("CANCELLED by 1001", no start, "None assigned").
- **test_reader.py.** t_amend41: nine checks (clean set read; the same set with and without the move gives the same
  tests and bars; each of the six faults; a malformed "lambda" entry refused). Its outputs are kept apart (TEXTS41), so
  the 85 compared outputs are the lock's.
- **lcd_submit.py and the 15 job scripts:** unchanged; the box is set up so that they run as they are.

## Draft 12 (Sat 2026-12-19, made on the Mac from draft 11; the final check before the lock)

The final check said: lock after three must-fixes. All three are made, each with a failing-case test, and five of its
six should-fixes are taken.

- **M1, the manifest's commit** (lcd_read.py read and main; PROTOCOL.md sections 7.6 and 7.7). The config is one of
  the files the manifest hashes, so it cannot name the commit that holds the manifest. Its manifest_commit now reads
  "command line" ("synthetic" for test sets), and the commit's full 40-character id is the reading's second argument;
  the reader compares the manifest with that commit's copy and reads the record's history up to it. Tests: the path no
  earlier case ran (git on, constants not replaced) on a synthetic set committed to a temporary repository, read; no
  commit, a commit without the manifest, a short id, and a commit id written into the config, each refused.
- **M2, a completed run left out of the manifest** (lcd_read.py; PROTOCOL.md section 6). Draft 11 read such a run as
  "failed or unfinished", so leaving a run's files out of the manifest dropped it from the reading. Now a run whose
  every part has its one COMPLETED job and any of whose files, measured file or lists of written files is not in the
  manifest is an integrity void. Tests: Llama 44 left out (make_synthetic.py's new "left_out" tamper), void; a run
  whose job FAILED and whose files are absent, still a failed run, read.
- **M3, a completed part submitted again** (lcd_submit.py completed_lists and main; PROTOCOL.md section 6). A second
  completed job of a part voids the run, so lcd_submit.py now refuses a part whose output already holds a list of
  written files (in a run's folder, or beside a step's file). Tests: completed_lists on a folder and a step file; the
  refusal, nothing submitted.
- **Should-fixes taken:** S1, a dry reading of the real locked files before the lock commit (section 7.1); S2, a second
  reading only after a refusal or an early integrity void (section 7.7); S3, `test_reader.py --compare` in the
  reading's own job and interpreter, before it (section 7.7); S4, the watcher lcd_watch.py, committed with the lock:
  job states, update counts and the config check only, and a log filter that drops every line that may carry a
  result (tests: no evaluation, sample or scores file opened; only the differing running job cancelled; the filter on
  numeric.py's three result lines); S5, the lock bundle also hashes lcd_read.py, lcd_submit.py, lcd_watch.py,
  lcd_rescore.py, PROTOCOL.md and the 15 job scripts (lcd_timestamp.json already records the lock commit; section 7.1 now says so); S6, `CODE_DIR`
  fixed as math-56f735b in lcd_read.py, and the base-rate seed (0) said to raise no seed. Bar (a) still awaits the
  author's confirmation, or is set to "not applied" at the lock.
- **Nits taken:** p's four places explained beside the exact reading (section 4); the mirror case of "Matches"
  (section 4); the override touches H1's sentence only, H3 and H2 staying confirmatory (section 4); "no held-out probe
  evaluated as a probe" (section 2); the stale rehearsal and test-history text. Not taken: printing the count beside
  each p (it would change every expected output for a fact section 4 now states).
- **Unchanged:** the job scripts (they still say "Protocol v4 draft 11"; reh_whole_run.sbatch keeps its "4 updates"
  comment, as it ran, so its SHA-256 stays `REH_SCRIPTS`' value).
- **An order kept:** replaced constants are refused ("synthetic sets only") before the commit is looked at, so a test
  config can never reach the commit path; make_synthetic.py's "real_commit" tamper now writes "command line", a real
  config's value.
- **The suite:** 586 of 586 checks passed before round 10 (Sat 2026-12-19 22:33 EST); after round 10's fixes, 588 of 588 (22:49 EST); after round 11's, 588 of 588 (22:59 EST); after round 12's, 588 of 588 (23:06 EST); after round 13's, 588 of 588 (TEST_OUTPUT_draft12.txt, 23:13 EST). Rounds 10 to 13 changed lcd_read.py's usage docstring only, so the re-read below stands. `REH_SCRIPTS` stays PENDING
  in this file, as in draft 11: it is filled in the deployed copy at the rehearsal (section 7.1, step 3).
- **The rehearsal:** draft 11's passed. Draft 12 changes the reader and lcd_submit.py after it, so draft 12's reader
  (with `REH_SCRIPTS` filled as at the rehearsal) read the same files again on Explorer (`lcd_read.py --rehearse
  rehearsal11.json`, Sat 2026-12-19 22:35 EST): exit 0, its output identical to REHEARSAL_draft11.txt but for srun's
  two allocation lines (REHEARSAL_draft12_reread.txt). lcd_submit.py's new refusal (M3) is tested in the suite only.

### Round 10 (review K of the draft 11 to 12 diff): lock after three must-fixes (the watcher and M2's text finished in round 11)

- **M3 not closed: another spelling of the same output.** completed_lists() globbed the path as given, so a step path
  with a trailing slash (or "//", "/./") found no list, though the reader normalizes it to the same output. The path
  is now normalized (posixpath.normpath) and escaped (glob.escape) before the pattern is built. Tests: four spellings
  find the same lists; a path holding glob characters matches only itself.
- **The watcher's log filter leaked.** A phrase list let "12 of 20 held-out replies succeeded" and "gave 0.91" through.
  `--log` now keeps lines by kind (a traceback's lines and source line, an exception, scheduler, srun and memory lines)
  and drops every other line; a kept line that names a share, a count ("N of M") or a share-like number is dropped
  too. Test: the three leaking lines, and an exception that names a count, dropped; the traceback and the scheduler's
  line kept.
- **M2's second safeguard was missing.** The manifest commit is now pushed to the private paper repository
  (code-backup/v4-manifest, its push time kept by GitHub) before the reading (section 7.6), and "a second manifest" is
  named under residual trust (section 6). Section 6's "Failed runs" now says the absent-file rule applies only to a
  run with a part that has no COMPLETED job.
- **Nit:** lcd_read.py's usage line names the commit argument.

### Round 11 (review K, closure of round 10): M3 and the usage line closed; two taken (the watcher finished in round 12)

- **The watcher still leaked:** an admitted exception message or source line could carry any text ("RuntimeError:
  eval at 50 gave 0.91"). `--log` now shows only fixed forms that cannot carry a printed value: a traceback's header
  and File lines, an exception's type with its message withheld, the scheduler's own time-limit, cancel, kill and
  memory messages (whole-line forms), and "Killed". The phrase list RESULT is gone. Test: round 10's and round 11's
  leaking lines, a source line and a scheduler-like line with text after it, all dropped.
- **"Failed runs" was inexact:** a run with two COMPLETED jobs has no part without one, yet fails on the job rules. The
  text now separates a run whose jobs form one valid completed run (files left out: an integrity void) from every
  other run (a failed run), as the code does.

### Round 12 (review K, closure of round 11): "Failed runs" closed; the watcher narrowed (finished in round 13)

- **The watcher still showed two lines verbatim:** the scheduler's out-of-memory form ended in ".*", and a File line
  admitted any path, so "... StepId=1.batch eval at 50 gave 0.91" and a File path holding "0.91" came through. `--log`
  now shows no line as written: each recognized error line becomes fixed text built only from names without digits
  (a code file's base name, a function, an exception type), a traceback's line number and an exit code, with set
  phrases for the scheduler's and srun's messages; every other line is dropped. Test: both of round 12's lines, a file
  name with a digit, and all earlier leaking lines (round 13 found words still copied).

### The lock (Sun 2026-12-20; lock time 2026-12-20T00:40:38-05:00, the export's)

- **Stage A, the inputs reproduced** (Sat 2026-12-19 23:18 EST, Explorer job 12738355, outside the study's names and
  folder): lcd_split.py gives draft 5's split files byte for byte (held 4f9a30f5…, development c00c81d1…); lcd_dedup.py
  `--same-as` dedup5.json and `--draft4-held`: the kept lists identical, all 359 of draft 4's kept held-out probes
  kept, n_h = 779 and n_v = 137, dedup_lcd.json 32a24e42…, the kept split cc8233d3…; `lcd_c.py --check-only` on both
  checks: section 5's check, c = 12, c200 = 0, step 1 (H = 100; order H1, H3, H2).
- **The fill**, in section 7.1's order, every value recomputed on Explorer and equal to the rehearsal's: `KEPT_SHA`
  cc8233d3…, `REFSHIFT_SHA` 6c064a33…, `RESCORE_SHA` 6ffbcdd4…, `CODE_SHA` bee502ff…, `QWEN_LIST` c1a7892c…,
  `LLAMA_LIST` d9c4ef48… in the 13 held-out scripts and the rescoring script; `SCRIPTS` (their 15 SHA-256s);
  `HASHES`' code and listings; `LOCKED` (held split 4f9a30f5…, dedup 32a24e42…, lcd_c.py 1310c7eb…, lcd_ref.json
  6eb9ed3a…, jobs_prelock.json 5fa9dac8…); `COVERAGE` 0.924 (the planned-design run, as drafts 6 to 11); `BAR_A` .70
  (above). `REH_SCRIPTS` stays PENDING here, as the reader allows; the rehearsal scripts are committed as they ran
  (their SHA-256s 02f1e8a8…, 199299b2…, e9f59410… are the rehearsal's `REH_SCRIPTS`).
- **jobs_prelock.json** (`lcd_read.py --prelock`, job 12739491): 219 study jobs before the lock; roles base-rate
  12711767, check100 12714432 and check200 12716272, all COMPLETED; probes: base-rate 1, development 27, none 191,
  held-out 0; 29 in scope by WorkDir alone (the early pilot jobs of Dec 10-11 and the two environment tests 12733939 and
  12733940 of Dec 19), listed for the author before the commit, who had authorized the lock. Export bb481b1e…, spec 0fb7ce87….
- **`test_reader.py --locked`**: 592 of 592; `--save` and `--compare` in two processes: 592 of 592 and 677 of 677.
- **The dry reading** (section 7.1; the final check's S1; job 12739779): the locked reader on the real locked files in
  the reading's layout, in a git repository, an empty record, the lock's export, the commit on the command line:
  exit 1, an integrity void naming the two hashes jobs and nothing else, as expected (DRY_READING.txt).
- **A test-only fix the comparison exposed:** the synthetic rehearsal's output names its temporary folder (the
  rescoring line prints the path written), so `--compare` in a second process differed; test_reader.py now writes that
  folder as `<tmp>` in the two rehearsal texts it saves. No saved output holds a machine path.

### Bar (a) set by the author (Sun 2026-12-20, before the lock)

- Bar (a), the look's mean area as a point estimate, is .70, not PLAN_v7's .75 (lcd_read.py `BAR_A`; PROTOCOL.md
  section 4). The author chose it before the lock and before any held-out data. The reason is in section 4: the
  development areas on MBPP (look .914, end-only short runs .756, weakest rivals about .61) and LeetCode's greater
  difficulty. Nothing else changes: the bar stays outside the order, and its override touches H1's sentence only.

### The lock's fill (Sat 2026-12-19, 23:20-23:36 EST): two test-only fixes it exposed

Filling the locked values (section 7.1) made three groups of checks fail that only assumed the values unfilled; no
check of a reading changed.
- The synthetic rehearsal's constants named its own REF_PREFIX but not its lcd_ref.json, so once `LOCKED["lcd_ref"]`
  held the real reference every synthetic rehearsal failed on it. make_synthetic.py's rehearsal now passes its own
  reference in `locked` (the other four keys as before the lock), as the reading sets already do; the two tests that
  run the reader's own constants expect the extra line "lcd_ref.json is not the file fixed at the lock" once it is
  filled.
- `--locked` looked for the word PENDING anywhere in a job script, and the scripts' comments say what PENDING does;
  it now looks for an unfilled value (`NAME=PENDING`).

### Round 13 (review K, closure of round 12): the watcher copies no word from the log

- **Words still came through:** a File line's base name and function ("passed.py", "solved") and an invented exception
  type ("EvaluationPassedError") were copied. Names are now allowed by origin, not by form: a File line shows only the
  path of a file that exists under the locked code folder or the locked environment, relative to it, and the line
  number (function names are dropped); an exception is named only if it is one of Python's built-in exceptions or
  torch's out-of-memory error, else "[exception type withheld]". Test: all of rounds 10 to 13's leaking lines.

## Draft 11 (Sat 2026-12-19, made on the Mac from draft 10 and ERRATA_draft10.md; round 8, review K)

Round 8's review (one reviewer, kept lean) said: lock after two must-fixes. Both are made, with failing-case tests.

- **Must-fix 1, a raised time limit** (lcd_read.py run_jobs; PROTOCOL.md section 6). Draft 10 read a job's exported
  Timelimit only to decide whether a TIMEOUT was a continuation, so a COMPLETED job whose limit had been raised with
  scontrol escaped the fixed limits and the chain rules. Now every job of a part must have a Timelimit in the export,
  at most the part's limit (limit_of(), REH_TIME too in a rehearsal), whatever its state; otherwise the run fails. A
  lowered limit stays allowed and counts as an attempt, as in draft 10: it only shortens a job. Tests: a COMPLETED job
  under a raised limit of 600 against 480, refused; a job with no Timelimit, refused. Two older fixtures that built job
  entries by hand gained the Timelimit a real export gives them (480).
- **Must-fix 2, the submitting shell's environment** (lcd_submit.py sbatch_cmd; every jobs/*.sbatch; PROTOCOL.md
  sections 3, 6 and 7.4). sbatch now gets `--export=LCD_SEED=<seed>,LCD_OUT=<out>,PYTHON=<the locked interpreter>`,
  without ALL, so BASH_ENV, LD_PRELOAD, PATH or any other variable of the submitting shell does not reach the job.
  Checked on Explorer (Sat 2026-12-19, two CPU jobs): with an explicit list, a shell's FOO and BASH_ENV were not
  passed; the scheduler still set USER, HOME and a default PATH that holds two folders of the home directory. So
  every script now begins `set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C` (sha256sum, find,
  xargs, readlink and id are in /usr/bin there). LC_ALL=C does not move any hash: the login shell's locale is
  C.UTF-8, and CODE_SHA and the Qwen listing came out the same under both. test_reader.py checks the line in every
  held-out script, the rehearsal's, the rescoring and the hashes scripts, and the exact export option in
  lcd_submit.py's sbatch command (the submission tests compare it whole).
- **Should-fixes taken:** the errata folded into PROTOCOL.md section 7.1 and FORMATS.txt (the rehearsal's whole run:
  8 updates, seed 966, a fresh record submissions_reh11.jsonl, rehearsal11.json); the cost wording narrowed (whether
  to cancel a running job or let it reach its limit is a blind, capped choice, not removed); hashes_check's docstring
  no longer claims an overlap check.
- **The rehearsal** (section 7.1): draft 10's two rehearsal jobs stay as they are, outside the new record: 12733050
  (whole 969, COMPLETED in 9.4 minutes, no continuation) in submissions_reh10.jsonl, and 12733541 (whole 968,
  cancelled before it ran, when round 8 asked for code changes the rehearsal must exercise). Both precede the new
  record's first job, so the draft jobs_prelock.json lists them as development jobs.
- **Round 9 (one reviewer, the draft 10 to 11 change only): not closed exactly; all of it now taken.**
  - The limit rule covers every recorded job: limit_note() is shared by run_jobs(), hashes_check() and rescore_notes(),
    so a rescoring or hashes job with a raised or missing Timelimit voids its report or hash check too. Tests: the
    after-hashes job under 2,000 minutes against 1,440, void; the rescoring job with no Timelimit, not counted.
  - The environment: a test that the sbatch command's export is exactly LCD_SEED, LCD_OUT and the locked PYTHON; a
    test that in all 19 scripts of jobs/ the first command is the PATH and LC_ALL line, before every check (the
    rehearsal's more64 and hashes scripts included); and lcd_submit.py now also refuses BASH_ENV, ENV, LD_PRELOAD and
    LD_AUDIT in the submitting shell, with a test. That Slurm does not pass an unlisted variable is the scheduler's
    behaviour, checked on Explorer, not something an offline test can show.
  - Stale text corrected: PROTOCOL.md section 7.1 and the banner of the rehearsal (draft 11's code and reader; step 9
    marks 12733050 and 12733541 development), the locale text (PROTOCOL.md, FORMATS.txt, jobs/hashes_run.sbatch,
    jobs/reh_hashes_run.sbatch), FORMATS.txt's account of submissions_reh10.jsonl, the rehearsal scripts' submission
    lines (submissions_reh11.jsonl) and lcd_read.rehearse()'s docstring.
  - Left on purpose: jobs/reh_whole_run.sbatch's header comment still says 4 updates. Its command line says
    `--steps 8` (the tests check it), and the script was submitted as job 12734133 before round 9; editing a comment
    would change its SHA-256 and void that submission. Its comment is corrected after the rehearsal, for the lock.
- Tests: 577 of 577 (TEST_OUTPUT_draft11.txt, unlocked).
- **Not taken:** comparing the rescoring script's run list with the config's (draft 10's known defect 3; report only).


This file holds draft 10's section only. Drafts 1 to 9's sections are unchanged and stay in ../CHANGES.md (its
"## Draft 9" section ends at its line 1835). At the lock, this section is appended after them, so the locked CHANGES.md
holds every draft's section in order. Files could be written whole but not edited here, and copying the earlier 1,835
lines into out/ was not possible, which is why this file starts at draft 10.

## Draft 10

Sat 2026-12-19 (EST). Inputs: R7_review_C.md (C), R7_review_K.md (K), FACTS10.md (sections 1 to 5), TASK.md. Every
file below was written whole into out/ (job scripts into out/jobs/); no file was edited after it was written. No
Python was run: every expected test value was worked out by hand, and the derivations are below and in
test_reader.py's docstring ("Draft 10's cases").

Files written: PROTOCOL.md, CHANGES.md (this section), FORMATS.txt, lcd_read.py, lcd_submit.py, lcd_rescore.py,
make_synthetic.py, test_reader.py, and in jobs/: the 13 held-out scripts (outcome_run, look_measure, look_step,
shuffled_measure, shuffled_step, random_step, more64_step, heat05_step, heat07_step, refshift_step, short_run,
llama_run, whole_run), rescore_run, hashes_run (new), reh_whole_run, reh_rescore_run and reh_hashes_run (new): 18
files. jobs/reh_more64_step.sbatch is draft 9's file, copied unchanged (19 files in out/jobs/). lcd_split.py,
lcd_dedup.py, lcd_c.py and refshift_v4.py are unchanged and not in out/.

### 1. Must-fixes of both round 7 reviews (FACTS10.md section 1)

Each has a failing case in test_reader.py where a test is possible.

- **C's MF1 and K's must-fix: the code's content.**
  - Made: every job script that runs Python checks `CODE_SHA`, the SHA-256 of
    `find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum` run in the code folder, at its
    start, beside `PYTHON_SHA` and `ENV_SHA` (jobs/*.sbatch, the `CODE_SHA=` line and its `test`); a continuation is a
    new job and checks it again. lcd_read.py holds it as `HASHES["code"]`, prints it on the code line, and the two full
    content hashes jobs record it (jobs/hashes_run.sbatch; section 2 below). PROTOCOL.md sections 2 ("The code's
    content"), 6 (the voids), 7.1 (fill order, step 1 and 3) and 7.4 ("What each script checks").
  - Tests: t_job_scripts asserts that every held-out GPU script and rescore_run carry the `CODE_SHA` check with the
    same find pipeline that hashes_run records; t_pending names a PENDING `CODE_SHA` alone and checks that
    `HASHES["code"]` is `CODE_SHA`. A code change between a part's jobs stops the next job in bash before Python runs;
    that is a property of the script line, which t_job_scripts checks, not of the reader, so it has no reading case.
  - K's request to also put the digest in numeric.py's snapshot and parts metadata: not taken (section 4 below).
- **C's MF2: the short run's final weights.** Made: jobs/short_run.sbatch passes `--snapshot-every 8`, one of
  numeric.py's free settings (`free` = out, run, snapshot_every, not compared on resume), so a job cut off in the 48-reply
  end sample resumes from update 16. PROTOCOL.md section 2 (Code), section 8 ("short runs fit easily" removed) and the
  "byte-identical" sentence limited to what was tested (section 2). Test: t_job_scripts asserts the option in
  short_run and test_reader's REH_OF lets short_run differ from the rehearsal's command in `--snapshot-every` only.
- **C's MF3: one job a part at a time.**
  - Made in lcd_submit.py: `queued_same()` refuses, after one squeue call and before sbatch, while the queue holds a
    job that the record lists for the same method, seed and part ("refused: the record's job(s) for {method} seed
    {seed} part {part} are still in the queue: ... One job a part at a time"). For hashes, whose seed is "-", any queued
    hashes job blocks the next (known behaviour, section 6 below).
  - Made in lcd_read.py: the export carries Start and End per run; `run_jobs()` sorts a part's jobs by Start and fails
    the run when one starts before the previous one's End, or when a started job has no End ("its {part} jobs A and B
    ran at once (B started ..., before A ended ...): one job a part at a time (section 6)").
  - PROTOCOL.md sections 3 ("Measured minutes"), 6 ("The job record", "Why one job at a time", "Reruns and
    continuations").
  - Tests: t_submit (the same part still queued: refused, the record keeps one line; another part of the same run:
    submitted; a hashes job queued: the next hashes job refused); t_sacct run_jobs (a FAILED job 08:30 to 09:30 and the
    COMPLETED one at 09:00: refused; touching at 09:00: accepted; a RUNNING job with no End: refused); the reading
    case "overlap" (short 52 fails; H1 does not beat).
- **C's MF4: a continuation rehearsed on Explorer.** Made: jobs/reh_whole_run.sbatch (seed 969, `--steps 4`,
  `--snapshot-every 1`), `REH_TIME` = 00:10:00, accepted by lcd_submit.py only with `--rehearse` and only for a GPU part,
  and read by `limit_of(key, rehearsal=True)`; `lcd_read.py --rehearse` requires the whole run to have at least one
  continuation before its completed job, whose list covers the folder. PROTOCOL.md section 7.1 gives the twelve
  commands. Tests: t_rehearsal (the clean rehearsal: first job 12719050 TIMEOUT at 10.0 minutes under Timelimit
  00:10:00, continuation 12719051 COMPLETED, 4 files listed; "no_continuation", the first job completing in 9.0
  minutes: one fail, "no job of it is a continuation"); t_submit (--rehearse records whole 969 at 00:10:00, refuses the
  second while the first is queued, records it once it has left). The rehearsal itself runs after this draft
  (FACTS10.md section 5); its result is not known here.
- **C's MF5: SBATCH_ARGS on a fixed list.** Made: lcd_submit.py's `check_args()` accepts exactly
  `-p gpu --time=<LIMITS[part]> --constraint=a100@80g <script>` for a GPU part and `-p short --time=1-00:00:00 <script>`
  for rescore and hashes; an extra argument gives "they also give X", the right arguments in another order or spelling
  "they give these in another spelling or order". PROTOCOL.md sections 3 and 7.4. Tests: t_submit (`--gres=gpu:a100:2`,
  `-c 1`, `--gpu-freq=low`: refused; the right arguments reordered: refused; 08:00:00 for a measuring run: refused; a
  hashes job with a constraint or a seed: refused).
- **K's must-fix: every job's output path.** Made: `run_jobs()` checks each job of a part, not only the completed one,
  against the part's path after resolving both ("its {part} job X ({state}, before the completed one) was given ...,
  not ...: every job of a part writes its one path (section 6)"). PROTOCOL.md section 6. Tests: t_sacct (a TIMEOUT at
  the limit given llama_44.other; a FAILED attempt likewise: both refused); the reading case "timeout_wrong_out"
  (Llama 45 fails).
- **K's must-fix: "submitted again at once".** Deleted. PROTOCOL.md section 6 now says a cut-off part is submitted
  again "once its job has left the queue", which lcd_submit.py enforces (MF3) and the reader checks (overlap); no gap
  is required and none decides anything. Tests: as MF3.
- **Known defect 1 of draft 9 (both reviews; K's must-fix): H1's printed sentence.** Made: lcd_read.py's
  `WORDS["H1"]["Beats"]` now reads "... fixes them (a greedy reply passing within 1,024 tokens), better than a short
  training run of the same model that spends the same replies." Test: "beats" asserts the phrase in the sentence on the
  line after H1's result line (`after(text, "H1 (")`), so `--save` writes it. PROTOCOL.md section 4 and section 7.1
  (`--save` only after this assertion).

### 2. Should-fixes and nits of both reviews

C's should-fixes:
- **S1 (cost): taken.** lcd_read.py: a seed's cost is each part's completed job plus its `continued()` jobs; every
  other job (and every job of a failed run) is a failed attempt, listed on its own line in PARTS order, then by seed,
  outside the figures; res carries failed_minutes, continued_minutes, failed_jobs and cost_any_gpu. PROTOCOL.md section
  3. Tests: the reading cases "costs", "timeouts" and "beats" (derivations in section 5 below).
- **S2 (limits by part, Timelimit in the export): taken** (FACTS10.md section 4 decides it against K's section 5).
  lcd_read.py `LIMITS` (15 parts), `limit_of()`, `continued()`; `SACCT_COMMAND` ends ",Timelimit"; the export parser
  reads Timelimit (`(?:\d+-)?(?:\d+:)?\d+:\d+`; UNLIMITED or empty reads as no limit). lcd_submit.py takes the part's
  limit from `LIMITS`. PROTOCOL.md sections 3, 6, 7.4 (the table's Limit column), 7.6 and 8. `TIMEOUT_MINUTES` (479)
  is removed. Tests: t_pending (LIMITS equal make_synthetic's independent copy), t_sacct (limit_of and continued()),
  t_submit, the reading cases "timeouts" and "chains".
- **S3 (rescoring): taken.** jobs/rescore_run.sbatch runs `"$PYTHON" -s -P` and lcd_rescore.py refuses unless
  evidence.numeric comes from ./src of the folder it runs in; each output file and the agreement carry made_with
  {problems, lcd_rescore, numeric}; `kept()` requires source SHA-256 and made_with; the reader's `rescore_notes()`
  counts the report only when the rescoring jobs are one COMPLETED job, the last, started after every run job ended, its
  agreement file in its folder and list with the manifest's SHA-256, made by `RESCORE_SHA`, and prints "NOT COUNTED
  (...); its file says it ..." otherwise. PROTOCOL.md section 7.5. Tests: t_rescore, rescore_notes unit checks, the
  reading case "rescore_other_code".
- **S4 (delete files above the snapshot on resume): taken in code** (numeric.py 56f735b; FACTS10.md section 2).
  PROTOCOL.md section 2 and FORMATS.txt state exactly what was tested. No test here: numeric.py's own tests (36 of 36).
- **S5 (residual trust; a study-owned environment copy): taken in part.** The residual-trust list (PROTOCOL.md section
  6) now names the shared environment edited in place, the weights and HF_HOME, and what the full hashes leave open;
  every job sets the caches under /scratch/$USER/evid/cache; the full content of the environment and both model folders
  is hashed before and after the runs (FACTS10.md section 3). The study-owned copy is not taken (section 4 below).
- **S6 (hash `scontrol write batch_script`): not taken** (section 4 below).
- **S7 (the rehearsal's own SCRIPTS and CODE_DIR): taken.** lcd_read.py `REH_SCRIPTS` (whole_run, rescore_run,
  hashes_run; PENDING until the rehearsal's step 3, and not among `pending()`) and `REH_CODE_DIR`
  (/scratch/USER/evid/code/math-56f735b); lcd_submit.py `--rehearse` refuses while an entry reads PENDING, another
  SHA-256 and another folder; the reader's rehearsal binds each recorded job to them. PROTOCOL.md section 7.1. Tests:
  t_submit (--rehearse refusals), t_rehearsal ("reh_script_other"; the reader's own constants failing on the
  rehearsal's draft 7 folder math-30d4394).
- **S8 (chunk the samplers' marks): taken in code** (numeric.py 56f735b). PROTOCOL.md section 2 and 8, FORMATS.txt (the
  chunk file).

C's nits:
- R 317 (any user's folder mapped to USER): taken. `user_path(p, user)` replaces only the one user the recorded paths
  and WorkDirs show, and `held_jobs()` fails when they name more than one ("the recorded output paths and WorkDirs name
  more than one user under /scratch (...)"). PROTOCOL.md section 6. Test: t_sacct held_jobs (someone.x alone accepted;
  other.y beside it refused).
- REHEARSAL 32 prints the real user name: taken for draft 10's outputs. The reader prints paths through `user_path()`,
  and PROTOCOL.md section 7.1's export step allows USER in WorkDir. REHEARSAL_draft9.txt itself is a record and is not
  rewritten.
- Q 22 ("as numeric.scores() does"): taken. lcd_rescore.py's docstring and PROTOCOL.md section 7.5 say the runs scored
  with min(16, os.cpu_count()) threads on 8 allocated CPUs, the rescoring with 16 on 16, and that replies near the time
  limit can differ.
- The reh-reader jobs 12730166, 12730312 and 12730341: explained. They were readings stopped by srun reading the script
  on stdin (FACTS10.md section 1); they ran outside the study's names and folder, so they are other projects' jobs by
  section 6's rule. Every srun in PROTOCOL.md now takes `</dev/null`. PROTOCOL.md State, sections 6, 7.1 and 11.

K's should-fixes and nits:
- Rescoring reuse keyed on the source hash alone: taken (C's S3 above). Test: t_rescore, an output put in a fresh OUT
  with made_with {"problems": "x"} is replaced.
- "15 runs" against the script's 18: corrected to 18 (PROTOCOL.md section 7.5; t_job_scripts counts 3 + 6 + 3 + 3 + 3).
- A failed run blocking the report: taken with `--done-only` (lcd_rescore.py; jobs/rescore_run.sbatch); the agreement
  lists "not_done". Test: t_rescore (done in run_x only: run_y listed, 7 replies, 5 agree, 7 calls; no done anywhere:
  refused).
- Reconcile the locked run list with the agreement: taken in part. The agreement now names the runs not done; the
  reader still does not compare the script's list with the config's (draft 9's known defect 5, kept as a report-only
  defect, section 6 below).
- "Folder rehearsal is still to run": corrected (PROTOCOL.md State and section 7.1: it passed; the continuation
  rehearsal is still to run).
- The draft-8 one-hour claim: qualified as not verified (PROTOCOL.md section 7.1 and 11). submissions_reh8.jsonl,
  which holds the job's sbatch line, is not in this folder, and sacct_reh9.txt has no Timelimit field; it shows
  12726784 COMPLETED, Submit 10:18:48, Elapsed 00:03:35.
- "Short runs fit easily": corrected (PROTOCOL.md sections 3, 6 and 8).
- Pending hashes as lock gates: kept as gates. `test_reader.py --locked` fails on any PENDING in lcd_read.py's fixed
  values and in jobs/ (PROTOCOL.md section 7.1).
- Comment and docstring section references (K's nits): not all fixed; see section 6 below.

### 3. FACTS10.md sections 2 to 5

- **Section 2 (code 56f735b):** PROTOCOL.md State, section 2 (Code: the deletion on resume, the chunked marks, the
  corrected "byte-identical" sentence, 36 of 36 and 519 passing), section 6 ("Reruns and continuations"), section 7.1
  (the lock list names numeric_56f735b.diff); FORMATS.txt (deletion on resume, exactly what was tested; the look's
  `<out>.chunks.json`, a push.Parts keyed with the made fields plus n, seed, max_new and "chunk": 64, parts named "at
  {at:g} probes {c}"). `REH_CODE_DIR` and the rehearsal's commands use math-56f735b.
- **Section 3 (code content, environment, weights):**
  - `CODE_SHA` in every Python job script (section 1 above).
  - The two full content hashes jobs: jobs/hashes_run.sbatch (CPU, 4 CPUs, 8 GB, no Python), writing hashes.txt, six
    lines in `HASHES`' order (environment, qwen, llama, code, qwen_listing, llama_listing); `hashes_check()` in
    lcd_read.py: one COMPLETED job, the last of at most three, for each folder; the before job ended before the first
    other Submit; the after job submitted after every other job's End; hashes.txt in the job's list with the manifest's
    SHA-256 and equal to `HASHES`. The config's "hashes" {"before", "after"} is required (refused otherwise). A held-out
    job other than a hashes job before the posting time makes the results exploratory; a hashes job does not (it reads
    no probe). PROTOCOL.md sections 2, 6, 7.4 and 7.6. Tests: hashes_text and hashes_check unit checks; the reading cases
    "hashes_differ" and "hashes_late"; a config without "hashes", or with "before" only: refused.
  - The measured values in `HASHES`: environment 1fc35d39...dc12, Qwen 3ac04e18...ac54, Llama c4666171...1f6f (full
    digests in PROTOCOL.md section 2 and lcd_read.py); make_synthetic.MEASURED holds the same three and t_pending
    compares them.
  - The per-job listing hashes: `QWEN_LIST` in every GPU script but jobs/llama_run.sbatch, `LLAMA_LIST` there, each
    checked with `find -L DIR -type f -printf '%P %s %T@\n' | sort | sha256sum`; lcd_read.py holds them as
    `HASHES["qwen_listing"]` and `HASHES["llama_listing"]`. Test: t_job_scripts.
  - The caches: every job script but hashes_run, reh_hashes_run and reh_more64_step sets HF_HOME, XDG_CACHE_HOME,
    TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR under /scratch/$USER/evid/cache (the `CACHES` line; t_job_scripts).
    PROTOCOL.md section 2 ("Caches") and 7.4.
- **Section 4 (per-part limits):** section 2 above (C's S2). The limits: look_measure and shuffled_measure 02:00:00,
  refshift_step 01:00:00, outcome_run 05:00:00, every other GPU part 08:00:00, rescore_run and hashes_run 1-00:00:00.
  `ATTEMPTS` = 3 and `CHAIN` = 6 are kept. The continuation rule: state TIMEOUT, Timelimit within 1e-9 of a value of
  `limit_of(key, rehearsal)`, and Elapsed at least that limit less one minute; `limit_of` adds `REH_TIME` only with the
  rehearsal and only for a key that does not start with "rescore" or "hashes".
- **Section 5 (the continuation rehearsal):** PROTOCOL.md section 7.1's twelve steps, with C =
  /scratch/$USER/evid/code/math-56f735b and R = /scratch/$USER/evid/reh, the rehearsal's own `REH_SCRIPTS` and
  `REH_CODE_DIR`; jobs/reh_whole_run.sbatch, jobs/reh_rescore_run.sbatch (output $R/sub/rescored10, runs meas_921,
  meas_921_shuf, short_951, whole_971_2updates, llama_944_2updates, sub/whole_970 and sub/whole_969, with $R/lcd_rescore.py
  and `--done-only`), jobs/reh_hashes_run.sbatch (output $R/sub/hashes_after); the record submissions_reh10.jsonl; the
  export sacct_reh10.txt; prelock_spec10.json, jobs_prelock_reh10.json, rehearsal10.json, REHEARSAL_draft10.txt. The
  scripts' comments say that "section 7.1, rehearsal step 3" fills `CODE_SHA`, `QWEN_LIST` and `REH_SCRIPTS` before the
  first submission.
  - **The choice of run:** 4 updates with a 64-reply end sample, not 2 updates with `--end-sample 192`. Chunks are 64
    probes, not 64 replies, so on 8 probes a 192-reply end sample is still one chunk, sampled again in full by every
    continuation, and might never finish within 10 minutes.
  - **One change from FACTS10.md's order** (whole run, hashes job, reader): the rescoring job runs between the whole run
    and the hashes job. It rehearses `-P`, `--done-only`, made_with and `rescore_notes()` on real files, which draft 10
    changed (C's S3), at about 2 CPU-minutes. If the author prefers FACTS10.md's order, step 6 is skipped and
    rehearsal10.json keeps draft 9's "rescore"; the reader's rehearsal then requires a rescoring job in the record, so
    that requirement would have to be dropped first.
  - **How the continuation is read:** the first job TIMEOUT under Timelimit 00:10:00 after at least 9.0 minutes, the
    second COMPLETED, started at or after the first's End, given the same path, with its list covering the run's files.

### 4. Items declined, with reasons

- **C's S6, hashing `scontrol write batch_script`.** lcd_submit.py would read it at submit time, as it already hashes
  the script, so it closes only the moment between that hash and sbatch reading the file; the job runs in the locked
  code folder, checks `CODE_SHA`, and its own checks run whatever its hash. Stated as residual trust (PROTOCOL.md
  sections 6 and 10).
- **C's S5's "better, a study-owned copy of the environment".** FACTS10.md section 3 decided instead to hash the shared
  environment's full content, and both model folders, before and after the runs. A copy would also need its own full
  hash, and moving the interpreter would change `PYTHON_PATH` and `PYTHON_SHA` after the rehearsals ran.
- **K's code digest in numeric.py's snapshot and parts metadata.** Every job checks `CODE_SHA` at its start,
  continuations included, so a code change between a part's jobs stops the next job before numeric.py runs; writing
  the digest into numeric.py's files would need another code change for no further case.
- **K's fixed 8 hours for every part.** FACTS10.md section 4 chose per-part limits (C's S2). K's own condition, "a
  locked per-method table and matching continuation thresholds", is what draft 10 adds.
- **A full content hash in every GPU job.** About 6 GPU-minutes a job, roughly 4 GPU-hours over the study; the two CPU
  hashes plus the per-job listing were chosen instead (FACTS10.md section 3).

### 5. Derivations of the new expected values

All values follow the code's own rounding: minutes print with one decimal (`:.1f`), ratios with two (`:.2f`), shares
with four (`:.4f`) where the reader prints four.

- **continued() at the 8-hour limit.** limit 480.0; threshold 480 - 1 = 479. TIMEOUT 479.0 under Timelimit 480: 479 >=
  479, a continuation. 478.5: no. FAILED at 480: no (not TIMEOUT). TIMEOUT 480 under Timelimit 100: 100 is not in
  `limit_of` = [480.0], no. TIMEOUT 600 under 600: no part has 600, no. No Timelimit: no. The rehearsal: TIMEOUT 10.0
  under 10 with [480.0, 10.0]: 10 >= 9, yes; with [480.0]: no.
- **limit_of.** 02:00:00 = 2 x 60 = 120.0; 01:00:00 = 60.0; 05:00:00 = 300.0; 08:00:00 = 480.0; 1-00:00:00 = 24 x 60 =
  1,440.0; 00:10:00 = 10.0. limit_of("look_measure", True) = [120.0, 10.0]; limit_of("rescore_run", True) = [1440.0]
  (CPU keys get no `REH_TIME`).
- **"costs".** Look: each seed 20 (measure) + 150 (step) = 170; seed 22's FAILED 5-minute attempt is outside: (170 +
  170 + 170)/3 = 170.0 over 3 seeds. Llama: 300 each, seed 45's FAILED 40 minutes outside: 900/3 = 300.0. Ratio
  Llama/look 300/170 = 1.76470..., printed 1.76. failed_minutes {"llama": 40.0, "look": 5.0}. The failed-attempts line
  lists Llama first (PARTS order: outcome, whole, llama, short, look, shuffled, ...); its job id is 12720040 and the
  look's 12720041, because the tampers add jobs in sorted order of their names (failed_rerun before mixed_gpu). Draft 9
  printed (170 + 170 + 175)/3 = 171.7 and (300 + 340 + 300)/3 = 313.3.
- **"timeouts".** Llama seed 44: two TIMEOUTs of 480 minutes, 12-19 19:00 to 12-20 03:00 and 03:00 to 11:00 (end to end;
  draft 9's second started at 23:00, inside the first, which the overlap rule would now fail), then the completed job
  11:00 to 16:00, 300 minutes: 480 + 480 + 300 = 1,260. Mean (1,260 + 300 + 300)/3 = 1,860/3 = 620.0; in continuations
  960/3 = 320.0. Ratio 620/170 = 3.6470..., printed 3.65.
- **"chains".** Llama 45: three TIMEOUTs under Timelimit 01:40:00 = 100 minutes, not 480, so not continuations: 3 + 1
  completed = 4 attempts > `ATTEMPTS` = 3. Llama 46: six TIMEOUTs of 480 then the completed job: 7 jobs > `CHAIN` = 6.
- **Synthetic timeline.** The runs start at 09:00; the before hashes job 12720000 is submitted an hour earlier, 08:00,
  and ends at 08:06 (6.0 minutes), before 09:00. The last run job by default is Llama's, 09:00 + 300 = 14:00; rescoring
  is submitted at max(15:00, 14:00 + 60 minutes) = 15:00 and ends at 15:30; hashes_after half an hour later, 16:00. With
  no tamper: run jobs 12720001-39, rescoring 12720040, hashes_after 12720041; 42 recorded jobs; the export adds 6
  others (two held arrays, the base-rate job, two checks, 12720900): 48.
- **"hashes_late".** The before job at 08:55 for 6.0 minutes ends 09:01, after the first other Submit, 09:00: void.
- **hashes_check on hand-made jobs.** before 07:00-07:06, a run 09:00-11:00, after submitted 11:30: []. After at
  10:30: 10:30 < 11:00, "... before every other held-out job had ended (the last ended ...11:00:00-05:00)".
- **rescore_notes.** Started 10:00 while a run job ends 11:00: 11:00 > 10:00, "job 12720040 started before run job 2
  ended"; started 12:00: [].
- **t_rescore.** Draft 9's figures, then draft 10's two cases. A pre-seeded run_x/evals/0000.json claiming 3 of 3, with
  made_with {"problems": "x"}: replaced, so 3 + 4 + 1 = 8 calls; with run_y's reply D: agree 1 (evals) + 4 (samples) + 0
  (run_y) = 5 of 8, where a kept copy would give 3 + 4 + 0 = 7. `--done-only` with done in run_x only: run_x's 3 + 4 = 7
  replies, 1 + 4 = 5 agree, 7 calls, not_done ["run_y"].
- **t_rehearsal.** The export holds 12 jobs: 12569521, 12711767, 12714432, 12716272, 12719041-3 (3), 12719050-3 (4),
  12719060: 1 + 3 + 3 + 4 + 1 = 12. The record holds 4 (12719050-3); "others" 1 (12719060). The continuation 12719051
  starts 09:11, at or after the first job's End (09:00 + 10.0 minutes = 09:10), for 6.0 minutes, and lists config.json,
  steps.jsonl, evals/0000.json and end_sample.json: 4.
- **E[m] figures** are unchanged from drafts 8 and 9 (70.434, printed 70.4; 32.37, printed 32.4).

### 6. Known defects in out/, left as written

1. **The rehearsal run may finish inside 10 minutes.** Draft 9's 2-update run took 8.1 minutes; the 4-update run with a
   snapshot after each update is estimated at 10 to 12, which is close to the 10-minute limit. If it COMPLETES within
   10 minutes, the continuation is not rehearsed and the reader fails the rehearsal ("no job of it is a continuation");
   draft 11 then lengthens it (more updates). No held-out data is involved either way.
2. **lcd_rescore.py's docstring overclaims slightly.** It says "a file put there before the job" is replaced; a file
   put there with the right source SHA-256 and made_with would be kept (that is how a cut-off job continues).
   PROTOCOL.md section 6's residual trust says so. Report-only: the agreement decides nothing.
3. **The rescoring script's run list is not compared with the config's runs** (draft 9's defect 5). The agreement
   names the runs not done; a list wrong in the locked script would show only as a run missing from the report.
4. **REH_SCRIPTS has no entry for more64_step,** so jobs/reh_more64_step.sbatch can no longer be submitted with
   `--rehearse`. It is draft 8's record and is not run again; the file is draft 9's, unchanged (it does not say "draft
   10" and has no cache line; no test requires either).
5. **queued_same() for hashes** refuses while any hashes job is queued, since hashes jobs have seed "-" and part run.
   There are two hashes jobs and the second follows every other job, so this only stops the after job while the before
   one is still queued, which section 7.4 forbids anyway.
6. **"held_before_lock"** moves outcome 41 to 11:00, which also moves the before hashes job to 10:00, so both 12720000
   and 12720001 are named; the test checks that 12720001 is found. The case cannot name one job alone.
7. **Section references in comments and docstrings** (draft 9's defects 6 and 7, K's nits): lcd_read.py's comment above
   `SCRIPTS` still says "Filled at the lock (section 7.6)" (the fill order is section 7.1), and some messages cite
   section 7.6 for the rebuilt jobs_prelock.json (rule in section 6, command in 7.1 and 7.6); test_reader.py's
   docstring still says committed() is "false" for a commit that does not exist, while the check rightly expects a
   refusal ("is not in commit"). Wording only.
8. **test_reader.py's docstring** condenses some of drafts 7's and 9's paragraphs; every check is kept, and each
   draft's section gives its newest values.
9. **The hashes in the scripts** (`KEPT_SHA`, `REFSHIFT_SHA`, `RESCORE_SHA`, `CODE_SHA`, `QWEN_LIST`, `LLAMA_LIST`)
   read PENDING, as section 7.1's order intends; they are filled at the lock, and `--locked` refuses any left. The
   rehearsal's `CODE_SHA`, `QWEN_LIST` and `REH_SCRIPTS` are filled at its step 3.
10. **Timelimit's layout** in a real export has not been seen: the parser follows sacct's documented formats
    ([D-]HH:MM:SS, MM:SS, UNLIMITED). The continuation rehearsal's export is the first real one with it.

### 7. Assumptions to confirm (draft 10)

These add to draft 9's list where they differ.
- sacct prints Timelimit as 08:00:00, 02:00:00, 1-00:00:00 and 00:10:00 for the requested limits, on the job row, and
  empty or the same on step rows; a job cut off at its limit reads TIMEOUT with Elapsed at or a little past the limit.
- The `gpu` partition accepts 00:10:00, 01:00:00, 02:00:00 and 05:00:00 requests with the constraint; `short` accepts
  `-c 4 --mem=8G` and `-c 16 --mem=32G` for a day.
- `find -L ... -printf '%P %s %T@\n'` gives the same listing on the GPU nodes as on the login node (the same file
  system, the same mtimes), and the full hashes measured on 2026-12-19 still hold at the lock.
- The default login locale is the one the hashes were measured in, and lcd_submit.py's shell is that environment.
- /scratch/$USER/evid/cache can be created and written by the jobs.
- The rehearsal's folders (meas_921, meas_921_shuf, short_951, whole_971_2updates, llama_944_2updates, sub/whole_970)
  still exist with their done files.
- The author confirms the rescoring step in the continuation rehearsal (section 3 above), bar (a)'s .75, and, as
  before, the hashes and `COVERAGE` filled at the lock.
- The paper's statement on the use of LLMs: the author's wording, not drafted here.

### 8. Status

- No script was run while drafting draft 10: running Python was not permitted here. Every expected value was worked
  out by hand from the code's own rounding; the derivations are in section 5 above and in test_reader.py's docstring.
- test_reader.py's output for draft 10 is in TEST_OUTPUT_draft10.txt, written after this draft.
- The interfaces between the reader, the submitter, the rescoring script, the synthetic writer and the job scripts were
  matched by reading the files, not by running them. A first run may surface mismatches of wording or of a field name;
  any fix is made before the lock, and the expected outputs are saved after it.
- Conditions of the lock (PROTOCOL.md section 7.1): the continuation rehearsal's exit 0 with draft 10's reader; a
  passing `test_reader.py --locked`; jobs_prelock.json built by `--prelock` from an export taken with section 7.6's
  command once every pre-lock study job is final; the fixed values filled in section 7.1's order.
- out/P10.jsonl, out/P10.launcher.log and out/P10.pid were in out/ before this draft and are not part of it.
