"""test_reader.py: known-answer tests of lcd_read.py (the reading, the format rehearsal and the jobs_prelock.json builder),
lcd_c.py, lcd_submit.py, lcd_rescore.py, the held-out job scripts (jobs/) and lcd_dedup.py's base-rate reader; then the
null calibration, the scale null and the planned-design coverage run (PROTOCOL.md section 7.1).

usage: python test_reader.py [--sets 2000] [--cov-sets 1000] [--cov-n 760] [--cov-m 53] [--save DIR | --compare DIR]
                             [--locked]

How the cases run.
- Each case writes a synthetic set with make_synthetic.write_set() into a temporary folder, in the real layouts
  (FACTS section 1; FORMATS.txt): numeric.py's nine-key made_with with noise_sums.pt as the measured file,
  refshift_v4.py's files, a submission record, each completed job's list of written files, and a scheduler export in
  sacct's layout with numeric job ids, the base-rate and check jobs, two held arrays of this study and another
  project's job.
- It then runs lcd_read.main() on the set with the set's own fixed values (consts) and without comparing the
  manifest with a git commit; the reader allows both only because the set's manifest_commit is "synthetic".
- It checks answers fixed by construction.
- --save writes every case's output text to DIR: the expected outputs committed at the lock. It also writes the
  first four permutations the reader would draw for twelve single-probe families (seed 1), which pins PERM_SEED's
  stream: those values cannot be worked out by hand, so they are pinned by saving them.
- --compare checks that every output is byte-identical to DIR's copy (section 7.7). The outputs carry no hash of
  lcd_read.py or lcd_c.py, so a reader whose bytes change and whose behaviour does not still compares equal; t_compare
  checks that with a copy of the reader that differs by one comment line. At the lock, --save and --compare are run
  in two separate processes, and both outputs are committed (round 4's review A, S7): a comparison inside one process
  (t_compare's last two checks) is a unit check of save_dir and compare_dir only, and cannot catch output that changes
  between runs.
- --locked adds the lock's own checks: none of lcd_read.py's own fixed values reads PENDING; COVERAGE equals the
  planned-design coverage run's value; LOCKED["lcd_ref"] begins with REF_PREFIX (FACTS section 1). Without --locked
  the production values are reported, not checked, so the suite passes both before and after the lock.

Then three calibrations run.
- The null calibration (the size gate, unchanged since draft 5): 2,000 synthetic sets, data seed 20261219, n = 390,
  m = 20, 30 two-probe families, where the look and its rival share one distribution. The lock needs both tails at or
  below .039 under the reader's rule (the permutation test, family rule): the share read "Beats" and the share read
  "Loses". It prints counts and four decimals, the pooled per-tail share, and two reports on the record (draft 7;
  FACTS7.md section 1): whether the counts agree with draft 5's printed three-decimal shares (family rule .032 and
  .021; probe rule .033 and .021), and whether they reproduce draft 6's counts (family rule 64 and 41 of 2,000; probe
  rule 65 and 41). Draft 6's FACTS.md had turned draft 5's shares into counts of 42 and 66 by mistake; draft 6's run
  reproduced draft 5's, and the record was wrong. A printed share s of 2,000 sets stands for a count within one of
  2,000 s (.032 x 2,000 = 64, so 63 to 65; .021: 41 to 43; .033: 65 to 67); 64, 41 and 65 all lie inside. Reported
  only: the probe rule, and the bootstrap interval's shares with L > 0 and U < 0 and its coverage of 0, under both rules.
- The scale null (unchanged): 2,000 sets, seed 20261220, where the rival ranks probes exactly as a draw of the look's
  distribution would but reports its share x on another scale: 1 - (1 - x)^4 (Llama's level) or x^4 (T = .5's
  level). Both maps are strictly increasing on [0, 1], so ties and areas have the look's law. The permutation test
  runs on raw scores and on within-seed mid-ranks. For each level its group of rivals uses raw scores if the raw test
  holds both tails at or below .039, else mid-ranks if those do; if neither does, the lock is not made. The groups:
  Llama's level decides llama, whole and whole_greedy; T = .5's level decides more64, heat05, heat07, random and
  short_end. The reference shift always uses mid-ranks. A check requires lcd_read.RANKED to equal the selection. The
  rule was declared before draft 5's run and is kept (FACTS section 3): draft 5's run chose raw for both groups, with
  tails near 0, so those rivals are tested conservatively, which the reader prints beside H2 and bar (b). whole_greedy
  is a 0/1 score; the scale null's continuous maps do not model it, and it is a reported rival only.
- The planned-design coverage run (a report that fills COVERAGE; called "realized-design" in draft 6, renamed in
  draft 7 after round 5 A's S6): 1,000 sets, data seed 20261221, family rule, at the design the protocol plans, not
  the one the runs will realize: n = 760, m = 53 and round(30 x 760/390) = 58 two-probe families, the same generator
  otherwise. It reports the interval's shares with L > 0 and U < 0 and its coverage of 0. Its Monte Carlo error at a
  coverage near .924 (draft 6's value) is 1.96 x sqrt(.924 x .076/1000) = 1.96 x .00838 = .0164, about +-.016, which
  the reader prints. COVERAGE is set to that coverage, three places, at the lock; the m = 20 run stays the size gate.

Uses numpy and the standard library only. The run time is printed at the end.

Why the readings are certain. In the reading cases every family is one probe, m = 20 and n = 390, so there are
K = 20 x 370 = 7,400 solved-unsolved pairs. "Beats" and "Loses" come from the permutation test, at .025 for H1 and the
rivals outside the order, and at Holm's levels for the tests after H1; "Matches", "Not worse by more than .05" and
"Not shown to differ" come from the bootstrap interval (section 4).

The permutation test. lcd_read.swap_coef writes the difference after the swaps s as d - s.g, with
D_ij = c(a_i, a_j) - c(b_i, b_j) and E_ij = c(a_i, b_j) - c(b_i, a_j) over solved i and unsolved j, a the look, b the
rival, c(x, z) = 1[x > z] + 1[x = z]/2; then d = sum D/K, g_i = sum_j (D_ij + E_ij)/K for solved i and
g_j = sum_i (D_ij - E_ij)/K for unsolved j (derivation in its docstring). Every seed is alike in these cases, so the
seed mean equals each seed's value. p+ = p (look better) = (1 + #{statistic >= d})/4,001 and p- = p (rival better)
= (1 + #{statistic <= d})/4,001. Levels below are passing replies of 64.
- "beats": the look 48 on solved and 16 on unsolved probes; the rival 32 everywhere. On every pair
  D = c(48, 16) - c(32, 32) = 1/2 and E = c(48, 32) - c(32, 16) = 0. So d = 1/2, g = 370 x (1/2)/7,400 = 1/40 on
  solved probes and 20 x (1/2)/7,400 = 1/740 on unsolved ones. Every g > 0, so a permutation reaches d only if it
  swaps nothing (chance 2^-390): p+ = 1/4,001 exactly, and every permutation is at most d, so p- = 4,001/4,001 = 1.
- "loses" is the mirror: p+ = 1, p- = 1/4,001.
- "matches": the look equals the rival, so D = E = 0, g = 0, and every permutation gives d: p+ = p- = 1.
- "notworse": the rival differs from the look only on solved probe p, scored 0. On p's 370 pairs D = c(48, 16) -
  c(0, 16) = 1 and E = c(48, 16) - c(0, 16) = 1; elsewhere D = E = 0. So d = 370/7,400 = .05, g_p = 740/7,400 = .1
  and every other g is 0: a permutation gives .05 (p not swapped) or -.05 (p swapped). p+ = (1 + the number of
  permutations leaving p unswapped)/4,001; that number is Binomial(4,000, 1/2), so .4 < p+ < .6 fails only beyond
  12 standard deviations. p- = 1.
- "notshown" is the mirror: p+ = 1 and .4 < p- < .6.
- "loses_small": both methods score 32 on solved probes and 0 on unsolved ones, except 8 unsolved probes: 40 for
  the look, 24 for the rival. On those 8 columns D = -1 and E = +1; elsewhere 0. So every solved g = 0, each of the 8
  has g = 20 x (-2)/7,400 = -1/185, and d = -160/7,400 = -8/370. With k of the 8 swapped the statistic is
  -8/370 + 2k/370, at most d only when k = 0 (chance 1/256). So p- is about (1 + 15.6)/4,001 = .004; p- reaches .025
  only if the count is 99 or more (sd 3.9). p+ = 1. Loses.

The bootstrap interval. Each draw resamples the 20 solved probes to 20 and the 370 unsolved to 370.
- A score that puts every solved probe above every unsolved one has area 1 in every draw; a constant score has
  area .5. So "beats" has L = U = .5, "loses" L = U = -.5, "matches" L = U = 0.
- "notworse": the look less the rival is w/20 in each draw, where w ~ Binomial(20, 1/20) is p's draw count. The 2.5th
  percentile is 0 (P(w = 0) = .358); the 97.5th is 3/20 = .15 (P(w <= 2) = .925, P(w <= 3) = .984). So L = 0, U = .15:
  "Not worse by more than .05", printed with COVERAGE's flag (the set's value, .930), which now names the planned
  design and its Monte Carlo error (draft 7).
- "notshown" is the mirror: L = -.15, U = 0, "Not shown to differ" (no flag: it claims no bound).
- "loses_small": -(the 8 probes' draw count)/370, the count near Poisson(8), percentiles near 3 and 14: -.05 < L <
  U < 0, printed "Loses (worse, by less than .05)", with the flag.

Holm's step-down after H1 (draft 6; FACTS section 3). The tests after H1 in the order (H3 and H2; H2 alone under
step 3) form one family, read in each direction separately: the smaller p faces .025/2 = .0125, and the other faces
.025 only if the first was rejected, else nothing ("not reached"); ties go by the order. A test that does not run
counts as p = 1. Unit checks (t_holm) at given p values:
  (H3 .02, H2 .02): .0125 and not reached: neither is rejected, though each is below .025 (the unadjusted rule's
    failing case);
  (H3 .001, H2 .02): .0125 and .025: both rejected;    (H3 .03, H2 .01): H2 .0125 rejected, then H3 .025: not;
  (H3 .01, H2 .01): H3 .0125 (first in the order), H2 .025;    (H2 .02) alone: .025;    (H3 1, H2 .001): H2 .0125,
    H3 .025;    no test: nothing.
  Any rejection happens exactly when the smaller p is below .0125, checked on a grid; under the global null with two
  independent uniform p values its chance is 1 - (1 - .0125)^2 = .02484375 <= .025.
The cases (m = 20, n = 390; "flat" is 32 everywhere; the look is 48/16):
- "beats": H3's and H2's rivals are flat, so p+ = 1/4,001 for both (as above). Look better: tie, H3 first: .0125,
  1/4,001 < .0125, rejected; H2: .025, rejected. Rival better: p- = 1 for both: H3 .0125, not rejected; H2 not reached.
  Printed: H3 "Holm's levels 0.0125 (look better), 0.0125 (rival better)"; H2 "0.0250 (look better), not reached
  (rival better)". Both Beats and confirmatory.
- "holm_h2": the shuffled look equals the look (48/16), so H3 has p+ = p- = 1 and L = U = 0; Llama is flat, so H2 has
  p+ = 1/4,001, p- = 1, L = U = .5. Look better: H2 first, .0125, rejected; then H3 at .025, p 1, not. Rival better:
  tie at 1, H3 first, .0125, not; H2 not reached. H2: Beats at level .0125, confirmatory; its wording carries the cost
  ratio 300/170 = 1.7647, printed 1.76. H3: Matches (L = U = 0), confirmatory: "A sharpening forecast".
- "h2_notworse": Llama's end share is the "notworse" rival (48/16, solved probe 0 at 0), the shuffled look flat. H3:
  p+ = 1/4,001, rejected at .0125; H2 then faces .025 with p+ between .4 and .6: not. L = 0 and U = .15 (the same
  draws as "notworse": one bootstrap seed, the same y): "Not worse by more than .05". Wording: "Not shown to beat a
  finished run of another family; not worse by more than .05", at the cost ratio 1.76, and the note that Llama's end
  share is tested on raw scores, which section 7.1's scale null found conservative.
- "invalid": H3's and H2's rivals both fail (shuffled 22 and 23; Llama 44 and 45), so each counts as p = 1 and does
  not beat. A test after H1 is confirmatory whenever H1 beats, so both are confirmatory "does not beat".

Draft 5's cases, kept (m = 20, n = 390 unless stated). Counts and messages below are as each draft wrote them; where
a later draft changed one, its own section gives the new value, and the checks use the newest.
- whole_greedy in "beats": the whole run's level is 32, so its greedy pass is 1 everywhere. Raw scores: D = 1/2,
  E = -1, g = -1/40 on solved and 3/740 on unsolved probes; the statistic reaches 1/2 only if S- <= (740/120) S+ <=
  123.3, 6.4 standard deviations below S-'s mean of 185: p+ = 1/4,001 except with a chance near 1e-10 a permutation.
- Costs: the look's 20 + 150 = 170 minutes a seed, the whole run's 270, the outcome run's 120, Llama's 300.
- "refshift_like": the reference shift equals the look's levels on a 10 times larger scale; its mid-ranks equal the
  look's, so D = E = 0, g = 0, p+ = p- = 1 and L = U = 0: Matches, not beaten, and the override names it.
- "jobs": short 52 has a second COMPLETED job; T = .7 seed 67 has three FAILED attempts before its COMPLETED one;
  64-more seed 62 has a FAILED job after its COMPLETED one; random seed 33's COMPLETED job wrote another path. Each run
  fails; H1 does not beat; bar (b) keeps only T = .5 and the reference shift.
- "dup_job": the submission record lists job 12720002 twice: a shared input is unusable, so the test is void.
- "costs": look seed 22 has a FAILED 5-minute measuring attempt on another GPU type before its COMPLETED one; Llama
  seed 45 a FAILED 40-minute attempt on the named type. Both runs stay valid. Drafts 5 to 8 printed 170 and 300; draft 9
  summed every job (171.7 and 313.3); draft 10 counts the completed jobs and their continuations and lists failed
  attempts apart: see "Draft 10's cases".
- "swap": look_21.json and shuffled_21.json hold each other's contents; each records the SHA-256 of its own measuring
  run's noise_sums.pt, not the paired folder's: both fail, every test does not beat, and the bars print "look failed".
- "refshift_tie": reference shift seed 22 records the shuffled look's measuring run: it alone fails.

Draft 6's cases on formats, jobs and the lock (the message is checked; draft 7's wording where it changed).
- "made_with_binding": 64-more seed 61's made_with lacks like (numeric.py before 30d4394); T = .7 seed 68's split is
  not the kept split's SHA-256; reference shift 23's reference is not lcd_ref.json's. Exactly those three fail; H1
  Beats; bar (b) misses the three, and the override says that 64 more and T = .7 were tested on raw scores.
- Pre-lock roles and states: check200 RUNNING at the lock now voids in jobs_prelock.json itself (draft 7, round 5 A's
  S5: the lock waits for a final state); check200 FAILED while the addendum reads it (c = 20, c200 = 3) voids in the
  addendum; no base-rate role; the base-rate role on job 12799990; check100's output path not the config's folder.
  Each voids.
- Jobs: a held-out job in the export the record lacks (12729999); a recorded job the export lacks (12720002); a study
  job before the lock that jobs_prelock.json lacks (12718000; draft 7's message says "study job"). Each voids.
- The lock bundle: a bundle whose dedup_lcd.json hash is not the locked one voids; a timestamp that posts another
  bundle makes every result exploratory.

Draft 7's cases (round 5; FACTS7.md). Job ids: held-out jobs are numbered from 12720001 in section 3's method order
and part order: outcome 41-43 = 12720001-3; look 21 measure 4, step 5; 22: 6, 7; 23: 8, 9; shuffled 10-15; short
16-18; random 19-21; 64 more 22-24; T = .5 25-27; T = .7 28-30; Llama 44-46 = 31-33; whole 71-73 = 34-36; reference
shift 37-39; then the extra jobs a tamper adds; then the rescoring job (12720040 when no tamper adds a job). Draft 10
adds the two hashes jobs (12720000, and the next id after the rescoring job): 42 recorded jobs, and the export holds
them and 6 more: the arrays 12631591_[0-49] (evidence-chq) and 12631583_[0-9] (evidence-w2s), PENDING since 12-10 and
in jobs_prelock.json; the base-rate job 12711767; the checks 12714432 and 12716272; and 12720900 (mistill-eval,
WorkDir /scratch/USER/mistill/eval, after the lock). So 48 jobs (draft 7 to 9: 40 and 46).
- "beats", read again: "jobs (section 6): 42 recorded jobs reconciled by job id with the scheduler export (48 jobs);
  hand entries ...: none; other projects' jobs submitted after the lock ...: 1: 12720900 mistill-eval". The
  development-check line: "100-update check job 12714432, 118.0 minutes (scheduler export 118.0)" (round 5 A's N2).
  Not void, so the two held arrays (named evidence-..., before the lock, in jobs_prelock.json by job number) and the
  rescoring job (writing to rescored/, outside every run path) are accepted.
- "rescore_into_run" (A's M1): the rescoring job 12720040 writes to outcome_41, a configured run path: void, "rescoring
  job 12720040 writes into outcome_41, which holds or is a configured run path (outcome_41)".
- "swap_end_sample" (A's S2): whole 71's and Llama 44's end_sample.json exchanged after their jobs (12720034 and
  12720031) wrote their lists. Llama's levels are set to 40 on solved and 8 on unsolved probes so that the two files
  differ (with equal levels their bytes would be equal and the swap invisible). Both files still pass every format
  check (64 replies a probe), so only the lists catch it: exactly whole 71 and Llama 44 fail, each "... is not in the
  list of files its run job ... wrote". H1 Beats (its rival, the short run, is intact).
- "hand_entry" (A's M2): look seed 23's measuring job 12720008 is recorded by a hand entry at 15:00, six hours after
  its Submit (09:00), with tres "". A hand entry is not held to the ten minutes, so the set is read; the jobs line
  lists "12720008 (look seed 23, measure; recorded 2026-12-20T15:00:00-05:00: ...". Its GPU type is not taken, so
  look seed 23 leaves the cost on the fixed type: look 20 + 150 = 170 over 2 seeds, and 170.0 over all 3 completed
  seeds, any GPU type. No run fails.
- "recorded_late" (A's S7): outcome 43's record (job 12720003, Submit 09:00:00) says 09:30:00: 30.0 minutes, more than
  10: void, "held-out job 12720003 was recorded 30.0 minutes after its Submit".
- "renamed_job" (B's must-fix 2): an unrecorded job 12729998 named misc, FAILED, submitted 12-20 09:00 (after the lock)
  with WorkDir /scratch/USER/evid/code/math-30d4394: no name filter lets it pass; void, "job 12729998 (misc) in the
  scheduler export is not in the submission record, and it is a study job submitted after the lock".
- "evidence_name_elsewhere" (FACTS7.md section 2): an unrecorded job 12729997 named evidence-w2s, run in
  /home/USER/elsewhere after the lock: in scope by its name; void.
- "held_unlisted" (FACTS7.md section 2): jobs_prelock.json without 12631591: the PENDING array evidence-chq, submitted
  12-10, is a study job before the lock that jobs_prelock.json lacks; void, "study job 12631591_[0-49] (evidence-chq),
  submitted before the lock, is not in jobs_prelock.json". (Rows are read in job-id order; 12631583_[0-9] comes first
  and is listed.)
- t_sacct (A's S5; B's must-fix 2; FACTS7.md section 2): array ids parse and count by job number; sacct -D's repeated
  rows of a requeued job (12720050: NODE_FAIL at 09:00 for 3.0 minutes, then COMPLETED at 09:05 for 20.0) are two
  attempts, the job's state COMPLETED and its first Submit 09:00; run_jobs accepts one completed job of two attempts;
  two names under one id are refused; study_job: misc in /scratch/USER/evid/x is a study job, mistill-eval in
  /scratch/USER/mistill/eval is not, an empty WorkDir is, /scratch/USER/evidence2 is not (evid must end the folder
  name), /scratch/USER/mistill/../evid/x is (normalized); a role whose state in jobs_prelock.json differs from the
  export is refused; append_only's five outcomes.
- t_rehearsal (A's M3; B's must-fix 1; FACTS7.md section 3): an incomplete rehearsal config is refused, exit 2; an
  empty record fails; the tampered rehearsal's jobs fail is the unlisted job 12719044 (12-18 23:05, before the window).
  Draft 10's counts are in its section.

Draft 8's cases (FACTS8.md; each change to a script has a failing case here).
- t_pending (FACTS8.md section 2): GPU is "a100" (TresPerNode's gres/gpu:a100:1) and GPU_CONSTRAINT "a100@80g";
  gpu_name gives "a100 by constraint a100@80g"; GPU_CONSTRAINT PENDING alone is named alone; HELD_ARRAYS is
  ("12631583", "12631591").
- t_section5 (FACTS8.md section 3): the length check's c = 16 is the locked-regime check. E[m] at 16 = 16 x 779 x 48 /
  (137 x 62) = 598,272/8,494 = 70.434 (8,494 x 70 = 594,580; 3,692/8,494 = .4347), printed 70.4 beside 52.8; 16 >=
  F30 = 7 >= F16 = 4, so step 1 and H = 100 stand.
- t_prelock (FACTS8.md 1.2): an entry "12581580_0" is refused, "job id '12581580_0' is not a bare job number: an array
  and its tasks are listed by their job number (12581580 for 12581580_0), ...".
- t_prelock_build (FACTS8.md 1.1): an export, lock 12-19 12:00, holding 12569521 zero (COMPLETED 12-10, WorkDir
  /scratch/USER/evid/zero), the array 12581580 named evidence (task 0 COMPLETED, task 1 FAILED, 12-11 10:00, the
  study's folder), 12620900 mistill-old (12-01, another project's folder), the held array 12631591_[0-49] (PENDING),
  the base-rate job, both checks (12716272 COMPLETED after 335 minutes, 5 h 35 min) and 12722391 evidence-lcd-len
  (12-19 03:00). study_job() keeps every job but 12620900, so build_prelock lists, in job-number order, 12569521,
  12581580, 12631591, 12711767, 12714432, 12716272, 12722391; 12581580 once, named evidence, submitted
  2026-12-11T10:00:00-05:00, state "COMPLETED,FAILED", probes none; 12722391 development (the spec's); the roles'
  probes base-rate and development. The result passes prelock() and held_jobs() (([], [])). A list of the
  evidence-... names alone (the first draft's) lacks 12569521 and 12581580, and held_jobs refuses the first in id
  order: "study job 12569521 (zero), submitted before the lock, is not in jobs_prelock.json". The builder refuses: a
  study job at 12-19 13:00 (12730000 evid-bench, after the lock); a study job RUNNING (12722500 evid-greedy, 12-19
  08:00); a role on 12799999 (not in the export); probes for 12620900 (not a study job); probes none for the check100
  job. make_prelock writes the file (its export_sha256 the export's SHA-256), prints "probes: base-rate 1,
  development 3, none 3, held-out 0" (12714432, 12716272, 12722391 development; 12569521, 12581580, 12631591 none) and
  "in scope by WorkDir alone (not named evidence-...): 2: 12569521 zero, 12581580 evidence", and refuses to overwrite
  it, exit 2.
- t_sacct (FACTS8.md 1.3, 1.5 and section 2): a record without features is refused in a reading and accepted in a
  rehearsal (draft 7's record); constraint_of reads --constraint=X, --constraint X, -C X and -CX, and gives "" for
  none or two; held_jobs carries the constraint of the recorded sbatch line ("" for a hand entry); a row of a held
  array that ran (12631591_0 COMPLETED, 10.0 minutes) is refused, a CANCELLED row of 0 minutes accepted. Paths, root
  /scratch/USER/evid/reh: a job that wrote /scratch/USER/evid/reh/sub/more64_960.json matches the config's
  sub/more64_960.json and sub/./more64_960.json; against sub/more64_961.json it fails, "its completed step job
  12723889 wrote /scratch/USER/evid/reh/sub/more64_960.json, not sub/more64_961.json"; with no root (draft 7's
  comparison) the absolute and relative spellings of one path fail, as the rehearsal did. A rescoring job writing to
  /scratch/USER/evid/held/outcome_41/rescored, inside outcome_41 resolved against /scratch/USER/evid/held, is refused;
  /scratch/USER/evid/held/rescored is accepted.
- t_submit (FACTS8.md 1.3, 1.6 and section 2): lcd_submit.py runs squeue -h -u USER -o '%i|%j|%T|%Z', then sbatch
  --parsable --no-requeue --job-name=evidence-lcd-held --export=LCD_SEED=21,LCD_OUT=/scratch/USER/evid/held/
  measure_21 -p gpu --time=<the part's limit> --constraint=a100@80g <script>, then scontrol; the record holds tres
  gres/gpu:a100:1, features a100@80g and that line, which the reader reads back with constraint a100@80g. Refused,
  exit 2, nothing submitted or written: no constraint; a100@40g; the -C form; two constraints; #SBATCH --constraint
  or --array in the script; a script without the written_by line; the step line on a measuring run and the folder
  line on a step; the script not last or absent; a relative OUT; an OUT with a comma; --export or --wrap; and, after
  one squeue call and no sbatch, a queued study job (evid-greedy RUNNING in the study's folder; evidence-x in
  /home/USER; a job with no WorkDir; a pending rehearsal job), squeue failing, or a line squeue printed that is not
  four fields. Accepted: a queue holding only the held arrays, another project's job, a reading job named reh-reader
  in /home/USER and a held-out job pending. A rescoring job without a constraint is recorded with tres and features ""
  (scontrol's "(null)").
- t_job_scripts (FACTS8.md 1.6): jobs/<method>_<part>.sbatch exists for each of section 3's 13 method parts, passes
  check_script for its part (the folder line for run and measure, the step line for step) and holds the settings of
  section 3 (the kept split checked for 779 probes; H = 100 with evaluations every 25 for the training runs; 1,024
  tokens; no --eval-max-new); jobs/reh_more64_step.sbatch passes check_script for a step. Where bash and sha256sum
  exist, both written_by lines are run on a temporary folder and file: the folder line lists config.json and
  evals/0000.json with their SHA-256 and leaves out an earlier written_by list; the step line lists the file. The
  lists read back with lcd_read.written_list at lcd_read.written_path.
- Reading cases: "beats" prints the answered share at H by seed, 1.000 for each (every greedy reply answered).
  "answered" (FACTS8.md section 3): outcome seed 42's first 98 negatives unanswered at H: 294/392 = .750, so "seed 41
  1.000; seed 42 0.750; seed 43 1.000"; the outcome is unchanged, so H1 still Beats. "no_constraint" (FACTS8.md
  section 2): look 22's measuring job 12720006 submitted without the constraint: not on the named GPU, so look 170
  over 2 seeds, 170.0 over all 3 completed seeds; no run fails. "held_released" (FACTS8.md 1.3): the held array
  12631591 has a row that ran: integrity void. The costs read "syngpu by constraint syngpu@80g".
- t_rehearsal (FACTS8.md 1.4, 1.5 and section 2): the clean rehearsal's record names its output by absolute path and
  the config by a relative one, and passes. "no_constraint": one fail, the constraint. "sub_not_prelisted": one fail,
  "jobs: jobs_prelock.json must also list the rehearsal's recorded jobs, which run before the real lock; missing:
  12719050". "no_answered": one fail, Llama's evaluation file without answered.

Draft 9's cases (round 6's reviews, C and K; FACTS9.md sections 1-4). Each change to a script has a failing case.
- The export's layout (C's S1): NodeList between WorkDir and ExitCode; nodes() writes draft 8's sample
  (SACCT_SAMPLE_D8, 10 fields) in the current layout (draft 10 adds Timelimit: see below). A seed's cost counts only if
  each of its counted jobs requested the named GPU by the constraint, its Features equal that constraint, and it ran on
  one of the named nodes (synthetic: synnode1 and synnode2; real: d1028 and d1029).
- t_pending: SCRIPTS, CODE_DIR, GPU_NODES, the partitions, ATTEMPTS 3, CHAIN 6, PYTHON_PATH and PYTHON_SHA, ENV_SHA,
  FIRST_JOB 12569521, EXPORT_START 2026-12-10T00:00:00 and SACCT_COMMAND; a PENDING CODE_DIR or SCRIPTS entry is named
  alone. user_path turns /scratch/someone.x/evid/code/math-92c4a57 into /scratch/USER/evid/code/math-92c4a57.
- t_prelock and t_prelock_build (C's M3 and S4): prelock() with first_job refuses a list without it and accepts one
  with it (12569521 zero, 12-10 12:37:57; 4 jobs); build_prelock(first_job) gives the list prelock() accepts, and
  without zero in the export it is refused. export_covers is None when the export holds every job of the list, else
  refused: "the scheduler export x lacks 1 job(s) of jobs_prelock.json (12569521), so it does not cover the study's
  window: take it with section 7.6's command, sacct -P -D -S 2026-12-10T00:00:00 ...".
- t_sacct, the job's binding (C's M1, K's M2): with bind {"scripts": ..., "code_dir":
  /scratch/someone.x/evid/code/math-92c4a57 written as USER}, a record whose script_sha256 is the locked one and whose
  WorkDir is the code folder is accepted; another SHA-256 is refused; another WorkDir is refused; while both are
  PENDING, a record without a SHA-256 and a WorkDir /home/someone.x/code are refused (form only); Features a100@40g
  against an sbatch line's a100@80g is refused ("contradicts itself"). TresPerNode gres/gpu:h200:2 gives no GPU type.
- t_sacct, requeues (K's M3): the check job 12714432 with a second -D row COMPLETED at 12-20 07:00, after the lock, is
  refused ("a requeue after the lock"); a job submitted at 11:00 before a lock at 12:00 but started at 12:30 is refused;
  a job with one run, before the lock, is accepted.
- t_sacct, parts continued across jobs (FACTS9.md section 3; draft 10's limits below): two TIMEOUTs of 480 then
  COMPLETED: accepted; three TIMEOUTs of 100 then COMPLETED: 4 attempts > ATTEMPTS = 3, refused; two of 100 then
  COMPLETED: accepted; NODE_FAIL, PREEMPTED, FAILED then COMPLETED: refused; six TIMEOUTs of 480 then COMPLETED: 7 jobs >
  CHAIN = 6, refused; a TIMEOUT after the completed job: refused.
- t_history (K's should-fix): a real git repository in a temporary folder: record_history() and append_only() on
  commits of a, a + b, a rewrite and a deletion; committed() true for the commit ids and false for "0" * 40. Skipped,
  with a line saying so, where git is absent.
- t_rescore (FACTS9.md section 4): lcd_rescore.main with a stand-in scorer paid(reply, row) = (reply == row["want"])
  and problems p1 A, p2 B, p3 C. run_x/evals/0000.json: p1 A in-run 1 (rescored 1, agree), p2 X in-run 1 (rescored 0),
  p3 C in-run 0 (rescored 1): 3 replies, 1 agrees. run_x/samples/0002.json: p1 [1, 0] for A and Z (1 and 0, both
  agree), p2 [1, 1] for B and B (both agree): 4 of 4. run_y/evals_long/0100.json: p3 C in-run 1: 1 of 1. Totals 3 + 4
  + 1 = 8 replies, 1 + 4 + 1 = 6 agree; run_x 7 and 5; 8 scorer calls; run_x/end_sample.json listed as not rescored.
  The same command again: every output kept, 0 calls. run_y's reply changed to D: 1 call, rescored 0 against 1, so 5
  of 8, run_y 0 of 1. Refused, exit 2, nothing written: OUT inside run_x; OUT the folder holding the runs; a probe p9
  the problems file lacks; two run folders named run_x; a run folder that does not exist; two arguments.
- Reading cases: "beats": E[m] at the length check's c = 16 on the synthetic sizes, 16 x 392 x 48 / (150 x 62) =
  301,056/9,300 = 32.37 (9,300 x 32 = 297,600; 3,456/9,300 = .372), printed 32.4 on the addendum line; H1, H3 and H2's
  lines end with the outcome's answered share at H by seed (K's nit), 1.000 for each. "script_other", "workdir_other",
  "features_contradict", "requeue_check", "prelock_narrow", "prelock_edited": each an integrity void.
  "export_narrow": refused, exit 2, naming section 7.6's command. "node_other": look 22's measuring job on synnode9:
  the seed leaves the named cost (170 over 2 seeds; 170.0 over all 3); no run fails.

Draft 10's cases (round 7's reviews, C and K; FACTS10.md sections 2-5). Each must-fix has a failing case.
- Known defect 1 (both reviews; K's must-fix): "beats" asserts that H1's Abstract sentence itself carries "(a greedy
  reply passing within 1,024 tokens)", not only the test line's bracket.
- Job ids and times in the synthetic sets. make_synthetic adds the two full content hashes jobs (CPU, syncpu1, 6.0
  minutes): 12720000 (hashes_before), submitted an hour before the first other recorded job (08:00 when the runs start
  at 09:00, so it ends at 08:06), and, after the rescoring job, one more id (hashes_after), submitted half an hour after
  every other job has ended. The rescoring job is submitted at 15:00 or an hour after the last run job ends, whichever
  is later: by default the last run job is Llama's, 09:00 + 300 minutes = 14:00, so 15:00, ending 15:30, and
  hashes_after at 16:00. With no tamper: run jobs 12720001-39, rescoring 12720040, hashes_after 12720041.
- The export (FACTS10.md section 4): Timelimit is the twelfth field; a step row's is empty. nodes() now inserts
  NodeList and appends Timelimit ("08:00:00" on a job row, "" on a step row). A row of 11 fields: "not 12 fields";
  draft 9's 11-field export is refused at its header. 12711767's run: Timelimit 08:00:00 = 480.0 minutes, End
  17:51:26; 12716272 (RUNNING, End Unknown): no End; UNLIMITED: no Timelimit; 1-00:00:00: 1,440.0.
- limit_of and continued(): limit_of("look_measure") = [120.0] (02:00:00); with the rehearsal [120.0, 10.0] (REH_TIME
  00:10:00 for a GPU part only); limit_of("rescore_run", True) = [1440.0]; outcome_run [300.0]; refshift_step [60.0].
  continued(j, [480.0]): TIMEOUT 479.0 under Timelimit 480 yes (479 >= 480 - 1); 478.5 no; FAILED 480 no; TIMEOUT 480
  under Timelimit 100 (a lowered limit) no; TIMEOUT 600 under 600 (a limit no part has) no; no Timelimit no. The
  rehearsal's TIMEOUT 10.0 under 10: yes with limit_of("whole_run", True) = [480.0, 10.0], no with [480.0].
- run_jobs (C's MF3, K's must-fix). Each part entry has start, end and Timelimit. Draft 9's chain started its second
  TIMEOUT at 12-19 23:00, inside the first (19:00 to 03:00): it now starts at 03:00, as make_synthetic's "timeouts".
  A FAILED job 08:30 for 60 minutes (ends 09:30) and the COMPLETED one at 09:00: refused, "its run jobs 1 and 2 ran at
  once (2 started 2026-12-20T09:00:00-05:00, before 1 ended 2026-12-20T09:30:00-05:00): one job a part at a time
  (section 6)"; ending at 09:00 exactly (touching): accepted; a RUNNING job with no End: "... before 1 ended): ...";
  a TIMEOUT at the limit given llama_44.other: "its run job 1 (TIMEOUT, before the completed one) was given
  llama_44.other, not llama_44: every job of a part writes its one path (section 6)"; a FAILED attempt likewise.
- held_jobs (C's nit): the entry carries Timelimit 480.0 and End; an output path under /scratch/someone.x and a
  WorkDir under /scratch/someone.x: one user, accepted; an output path under /scratch/other.y with that WorkDir:
  refused, "the recorded output paths and WorkDirs name more than one user under /scratch (other.y, someone.x)".
  user_path with user someone.x leaves /scratch/other.y/... as it is.
- hashes_text: six lines "<name> <SHA-256>" in HASHES' order: read; two lines swapped, or a seventh line: refused,
  "its lines are not environment, qwen, llama, code, qwen_listing, llama_listing, in that order"; an upper-case digest:
  "line 1: not a name and a SHA-256". hashes_check on hand-made jobs (before 07:00-07:06, a run 09:00-11:00, after
  11:30): []; after at 10:30: "job 3 was submitted 2026-12-20T10:30:00-05:00, before every other held-out job had
  ended (the last ended 2026-12-20T11:00:00-05:00)"; the run with no End: "... (one has no End)"; no before job: "its
  jobs are not one COMPLETED job, the last of at most 3 (none recorded)".
- rescore_notes (C's S3, K's should-fix): a rescoring job started 10:00 while a run job ends 11:00: "job 12720040
  started before run job 2 ended"; started 12:00: []; made_with lcd_rescore f...f where RESCORE_SHA is e...e: "made by
  an lcd_rescore.py whose SHA-256 (f...f) is not RESCORE_SHA (e...e)"; a COMPLETED then a FAILED job: "its jobs are not
  one COMPLETED job, the last: 1 COMPLETED, 2 FAILED".
- submissions: a hashes record (seed null, part run) accepted; with a seed refused, "hashes takes no seed and part
  run"; the rescoring message now reads "rescore takes no seed and part run".
- t_pending: LIMITS (15 parts) equal make_synthetic's independent copy; REH_TIME 00:10:00; SCRIPTS 15 keys (draft 10
  adds hashes_run); HASHES' first three are FACTS10.md section 3's measured values and equal make_synthetic.MEASURED;
  HASHES["code"] is CODE_SHA; a PENDING CODE_SHA, HASHES listing or RESCORE_SHA is named alone; REH_SCRIPTS is not
  among the pending values; REH_CODE_DIR /scratch/USER/evid/code/math-56f735b; SACCT_COMMAND ends ",Timelimit".
- t_submit (C's MF5, S2, MF3, S7): look_measure's limit is 02:00:00 and look_step's 08:00:00; refused: 08:00:00 for a
  measuring run, the rehearsal's 00:10:00 outside --rehearse, extra arguments (--gres=gpu:a100:2; -c 1; --gpu-freq=low)
  "they also give ...", the right arguments in another order "they give these in another spelling or order"; a hashes
  job with a constraint or a seed. The same part still queued (12720001 RUNNING): refused after one squeue call, and the
  record keeps one line; another part of the same run with that queue: submitted. A hashes job queued (12720060): the
  next hashes job refused. A record that is not JSON lines: refused. --rehearse: REH_SCRIPTS PENDING refused; another
  SHA-256 refused; another code folder refused once REH_CODE_DIR is set; whole seed 969 at --time=00:10:00 recorded
  (12723901), refused while 12723901 is queued, recorded again once it has left (12723902, the continuation); rescoring
  and hashes recorded (12723903, 12723904); rescoring at 00:10:00 refused; 08:00:00 also accepted for whole with
  --rehearse.
- t_job_scripts (C's MF1, S3, S5, nits; K's must-fix): every held-out GPU script says "Protocol v4 draft 11" and checks
  CODE_SHA with the same find pipeline that hashes_run records, the listing of the model folder it loads (QWEN_LIST, or
  LLAMA_LIST for Llama), and puts the caches under $D/cache; refshift_step runs "$PYTHON" -s -P; rescore_run runs
  lcd_rescore.py with -P and --done-only on 18 runs (3 outcome + 6 measuring + 3 short + 3 Llama + 3 whole);
  short_run carries --snapshot-every 8 (C's MF2); hashes_run (CPU, no Python) writes the six lines; reh_whole_run runs
  --steps 4 --snapshot-every 1; reh_rescore_run reads $R/sub/whole_969 and writes $R/sub/rescored10; reh_hashes_run
  writes $R/sub/hashes_after. REH_OF: short_run varies --snapshot-every; reh_whole_run varies --steps and
  --snapshot-every against jobs/whole_run.sbatch.
- t_rescore (C's S3, K's should-fix): the agreement carries made_with {problems: the problems file's SHA-256,
  lcd_rescore: lcd_rescore.py's, numeric: "replaced in a test"} and not_done []. An output put in a fresh OUT before
  the job (run_x/evals/0000.json with its source's SHA-256, made_with {"problems": "x"}, and records claiming 3 of 3)
  is replaced: with run_y's reply D, 8 calls and 1 + 4 + 0 = 5 of 8, not the 3 + 4 + 0 = 7 a kept copy would give.
  --done-only with done in run_x only: run_y listed in not_done, 7 replies, 5 agree, 7 calls; with no run holding done:
  refused, "no run folder holds done".
- Reading cases. Costs (C's S1): a seed's cost is each part's completed job and its continuations; failed attempts
  are listed apart, outside the figures. "costs": look 22's FAILED 5-minute attempt on othergpu and Llama 45's FAILED
  40-minute attempt are failed attempts: look 170.0 over 3 seeds (its counted jobs are on syngpu), Llama (300 + 300 +
  300)/3 = 300.0 over 3 seeds, ratio 300/170 = 1.7647, printed 1.76; the line "failed attempts are listed apart: Llama
  end share seed 45 run job 12720040 FAILED 40.0 minutes; look seed 22 measure job 12720041 FAILED 5.0 minutes"
  (PARTS order puts Llama before the look; the ids follow the tampers' sorted order, failed_rerun before mixed_gpu);
  failed_minutes {"llama": 40.0, "look": 5.0}. "timeouts": Llama's limit 08:00:00 = 480 minutes; two TIMEOUTs of 480
  end to end (12-19 19:00 to 12-20 03:00, 03:00 to 11:00), the completed job 11:00 to 16:00: (1,260 + 300 + 300)/3 =
  620.0, of which 960/3 = 320.0 in continuations; ratio 620/170 = 3.647, printed 3.65. "chains": Llama 45's TIMEOUTs
  are under Timelimit 01:40:00 = 100 minutes, not 480: attempts, 4 > 3; Llama 46: 7 jobs > 6. "beats": the code line
  names the hashes jobs 12720000 and 12720041; the rescoring line ends "runs not done when it ran, so not rescored
  (draft 10): none" and is not NOT COUNTED; no failed attempt ("none").
  "overlap" (short 52, job 12720017, with a FAILED job 12720040 at 08:30 for 60 minutes): short 52 fails, "its run
  jobs 12720040 and 12720017 ran at once (12720017 started 2026-12-20T09:00:00-05:00, before 12720040 ended
  2026-12-20T09:30:00-05:00): one job a part at a time (section 6)"; its jobs are both outside the figures
  (failed_jobs 12720017, 12720040); H1 does not beat. "timeout_wrong_out" (Llama 45, job 12720032, with a TIMEOUT
  12720040 at 12-19 19:00 for 480 minutes given llama_45.other): Llama 45 fails, "its run job 12720040 (TIMEOUT, before
  the completed one) was given llama_45.other, not llama_45: ...". "hashes_differ": void, "the full content hashes
  after the runs (hashes_after/hashes.txt; section 7.4): hashes_after/hashes.txt differs from the locked values: qwen
  0...0, locked <SYN_HASHES qwen>". "hashes_late" (the before job at 08:55, ending 09:01): void, "job 12720000 did not
  end before the first other held-out job was submitted (2026-12-20T09:00:00-05:00)". "rescore_other_code": read; the
  rescoring line "NOT COUNTED (made by an lcd_rescore.py whose SHA-256 (1...1) is not RESCORE_SHA (<SYN_RESCORE>))".
  A config without "hashes", or with "before" only: refused. "held_before_lock": outcome 41 at 11:00 puts the hashes
  job at 10:00, so both 12720000 and 12720001 are named; the check finds 12720001.
- t_rehearsal (C's MF4, S7; FACTS10.md section 5): the whole run is seed 969, 4 updates; its first job 12719050 is cut
  off at REH_TIME (TIMEOUT, 10.0 minutes, Timelimit 00:10:00), its continuation 12719051 (09:11, 6.0 minutes) completes
  it and lists the 4 files of reh/whole_969 (config.json, steps.jsonl, evals/0000.json, end_sample.json). Rescoring is
  12719052, the hashes job 12719053 (hashes.txt with the measured environment, Qwen and Llama hashes). The export holds
  12 jobs (12569521, the base-rate job, both checks, 12719041-3, 12719050-3, 12719060), the record 4: res["jobs"] =
  {"rows": 12, "recorded": 4, "others": 1, "runs": ["whole"], "continuation": {"jobs": ["12719050", "12719051"],
  "continued": 1, "listed": 4}, "rescore": {"replies": 528, "agree": 528}, "hashes": the six values}. The whole run's
  settings checks: eval_at not judged at 4 updates; config seed (969, section 3: 71), steps (4, section 3: 100), eval_at
  ([0], ...); evals/0004.json absent (0000 stands in); evals/0100.json absent; 4 updates, not 100. With the reader's own
  constants: exit 1, two fails: REF_PREFIX, and the jobs fail "held-out job 12719050 ran in
  /scratch/USER/evid/code/math-30d4394, not in the locked code folder /scratch/USER/evid/code/math-56f735b (section
  7.4)" (REH_CODE_DIR is bound since draft 10). With the reader's constants but that code folder: REF_PREFIX and the GPU
  check on the completed job 12719051. An empty record: four fails (rescoring, hashes, the continuation, the submission
  path). "no_continuation" (the first job completes in 9.0 minutes): one fail, "no job of it is a continuation".
  "no_hashes", "hashes_wrong", "reh_script_other" (the continuation recorded with reh_rescore_run's SHA-256): one fail
  each.
"""
import argparse
import builtins
import contextlib
import datetime
import getpass
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lcd_c  # noqa: E402
import lcd_dedup  # noqa: E402
import lcd_read  # noqa: E402
import lcd_rescore  # noqa: E402
import lcd_submit  # noqa: E402
import make_synthetic as ms  # noqa: E402

N_POS, N_NEG = 20, 370
DATA_SEED, SCALE_SEED, COV_SEED = 20261219, 20261220, 20261221  # fixed before each run was made
BOUND = .039  # each tail's share, at most (section 7.1)
# The record of the null calibration (FACTS7.md section 1): draft 5 printed three-decimal shares; draft 6 printed counts.
DRAFT5_SHARES = {"families": (.032, .021), "probes": (.033, .021)}  # Beats and Loses, of 2,000
DRAFT6 = {"families": (64, 41), "probes": (65, 41)}                  # Beats and Loses, of 2,000
RESULTS, TEXTS, SETS = [], {}, {}

# The real scheduler export (sacct_sample.txt, FACTS section 1), its WorkDir anonymized: draft 8's ten fields, without
# NodeList and Timelimit.
SACCT_SAMPLE_D8 = """JobID|JobName|State|Submit|Start|End|Elapsed|AllocTRES|WorkDir|ExitCode
12711767|evidence-lcd-rates|COMPLETED|2026-12-18T15:17:21|2026-12-18T15:21:58|2026-12-18T17:51:26|02:29:28|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1|/scratch/USER/evid/code/math-5744c5a|0:0
12711767.batch|batch|COMPLETED|2026-12-18T15:21:58|2026-12-18T15:21:58|2026-12-18T17:51:26|02:29:28|cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12711767.extern|extern|COMPLETED|2026-12-18T15:21:58|2026-12-18T15:21:58|2026-12-18T17:51:26|02:29:28|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12714432|evidence-lcd-train|COMPLETED|2026-12-18T18:13:20|2026-12-18T18:24:35|2026-12-18T20:38:45|02:14:10|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1|/scratch/USER/evid/code/math-5744c5a|0:0
12714432.batch|batch|COMPLETED|2026-12-18T18:24:35|2026-12-18T18:24:35|2026-12-18T20:38:45|02:14:10|cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12714432.extern|extern|COMPLETED|2026-12-18T18:24:35|2026-12-18T18:24:35|2026-12-18T20:38:45|02:14:10|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12716272|evidence-lcd-train200|RUNNING|2026-12-18T20:41:34|2026-12-18T20:45:06|Unknown|02:14:19|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1|/scratch/USER/evid/code/math-0ca3ef6|0:0
12716272.batch|batch|RUNNING|2026-12-18T20:45:06|2026-12-18T20:45:06|Unknown|02:14:19|cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12716272.extern|extern|RUNNING|2026-12-18T20:45:06|2026-12-18T20:45:06|Unknown|02:14:19|billing=116,cpu=16,gres/gpu=1,mem=96G,node=1||0:0
12719041|evidence-reh-look|PENDING|2026-12-18T22:58:25|Unknown|Unknown|00:00:00||/scratch/USER/evid/code/math-30d4394|0:0
"""
HEADER8 = SACCT_SAMPLE_D8.splitlines()[0]


def nodes(text, node=ms.NODE, timelimit="08:00:00"):
    """A draft 8 export (ten fields) in draft 10's layout: section 7.6 adds NodeList before ExitCode (draft 9, round 6
    C's S1) and Timelimit after it (draft 10, FACTS10.md section 4). Each row gains NodeList, "None assigned" where the
    job never started (Start Unknown), else node, and Timelimit, timelimit on a job's row and empty on a step row (.batch,
    .extern), as sacct prints them. The sample's real nodes and limits were not exported, so stand-ins are inserted: the
    rows' other fields stay the real ones."""
    out = []
    for x in text.splitlines():
        if not x.strip():
            continue
        f = x.split("|")
        if f[0] == "JobID":
            v, t = "NodeList", "Timelimit"
        else:
            v = "None assigned" if f[4] in ("Unknown", "None", "") else node
            t = "" if "." in f[0] else timelimit
        out.append("|".join(f[:-1] + [v, f[-1], t]))
    return "\n".join(out) + "\n"


SACCT_SAMPLE = nodes(SACCT_SAMPLE_D8)  # the sample in draft 10's layout, its NodeList and Timelimit stand-ins
HEADER = SACCT_SAMPLE.splitlines()[0]
WD = "/scratch/USER/evid/code/math-30d4394"  # the study's folder, where held-out jobs run


def check(case, what, ok):
    RESULTS.append((case, what, bool(ok)))
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")


def near(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def lv(pos, neg, n_pos=N_POS, n_neg=N_NEG):
    return np.array([pos] * n_pos + [neg] * n_neg)


PERFECT, FLAT = lv(48, 16), lv(32, 32)


def with_at(base, k, value):
    a = base.copy()
    a[k] = value
    return a


def case(name, **kw):
    extra = kw.pop("consts", {})
    d = tempfile.mkdtemp(prefix=f"lcd_{name}_")
    s = ms.write_set(d, **kw)
    consts = {**s["consts"], **extra}
    t0 = time.time()
    text, res, code = lcd_read.main(s["config"], consts=consts, git=False)
    TEXTS[name] = text
    SETS[name] = (s, consts)
    print(f"case {name} ({time.time() - t0:.1f} s): {res['status']}, exit {code}")
    return text, res, code, s


def line_with(text, start):
    return next((x for x in text.splitlines() if x.startswith(start)), "")


def line_at(text, start):
    return next((k for k, x in enumerate(text.splitlines()) if x.startswith(start)), -1)


def after(text, start):
    """The line after the first line that starts with start."""
    lines = text.splitlines()
    k = line_at(text, start)
    return lines[k + 1] if 0 <= k < len(lines) - 1 else ""


def stops(f):
    try:
        f()
    except SystemExit:
        return True
    return False


def raises(f, exc=lcd_read.Bad, words=""):
    """True if f raises exc and its message contains words."""
    try:
        f()
    except exc as e:
        return words in str(e)
    return False


def stops_value(f):
    try:
        f()
    except ValueError:
        return True
    return False


def sha_of(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_json(p):
    with open(p) as f:
        return json.load(f)


def at(x):
    """A time with its offset, as lcd_read.when reads it."""
    return lcd_read.when(x, "t")


# ---------------------------------------------------------------- units
def t_readings():
    print("readings from given p values and interval ends (section 4): Beats and Loses from p, the rest from L and U")
    for (pb, pw, L, U), want in [((.001, 1.0, .01, .2), "Beats"), ((1.0, .001, -.2, -.01), "Loses"),
                                 ((.5, .5, -.04, .04), "Matches"),
                                 ((.2, .9, -.04, .2), "Not worse by more than .05"),
                                 ((.5, .5, -.2, .2), "Not shown to differ"),
                                 ((.5, 1.0, 0.0, .15), "Not worse by more than .05"),
                                 ((1.0, .5, -.15, 0.0), "Not shown to differ"),
                                 ((1.0, 1.0, 0.0, 0.0), "Matches"), ((1.0, .004, -.06, -.01), "Loses"),
                                 ((.03, .98, .01, .2), "Not worse by more than .05"),
                                 ((.98, .03, -.04, -.01), "Matches"),
                                 ((.02, .99, -.01, .2), "Beats"),
                                 ((.99, .02, -.2, .01), "Loses"),
                                 ((.025, .98, .01, .2), "Not worse by more than .05")]:
        check("readings", f"p+ {pb:.3f}, p- {pw:.3f}, L {L:+.2f}, U {U:+.2f} -> {want}",
              lcd_read.reading(L, U, pb, pw) == want)
    print("readings at Holm's levels (a test after H1)")
    check("readings", "p+ .02 Beats at .025, but at Holm's .0125 it reads from the interval: Not worse by more than .05",
          lcd_read.reading(.01, .2, .02, 1.0) == "Beats"
          and lcd_read.reading(.01, .2, .02, 1.0, .0125, .0125) == "Not worse by more than .05")
    check("readings", "p- .02 at a level not reached (0): never Loses; L -.2, U -.01 read Not shown to differ",
          lcd_read.reading(-.2, -.01, 1.0, .02, .025, 0.0) == "Not shown to differ")
    check("readings", "both levels 0: the interval alone decides (-.04 to .04: Matches)",
          lcd_read.reading(-.04, .04, .001, .001, 0.0, 0.0) == "Matches")


def t_holm():
    print("Holm's step-down for the tests after H1 (the module docstring's table)")
    H = lcd_read.holm_levels
    cases = [([("H3", .02), ("H2", .02)], {"H3": .0125, "H2": 0.0}, "neither rejected, though each is below .025"),
             ([("H3", .001), ("H2", .02)], {"H3": .0125, "H2": .025}, "both rejected"),
             ([("H3", .03), ("H2", .01)], {"H2": .0125, "H3": .025}, "H2 rejected at .0125, H3 not at .025"),
             ([("H3", .01), ("H2", .01)], {"H3": .0125, "H2": .025}, "a tie goes by the order: H3 first"),
             ([("H2", .02)], {"H2": .025}, "one test (step 3's H1, H2): .025"),
             ([("H3", 1.0), ("H2", .001)], {"H2": .0125, "H3": .025}, "a test that did not run counts as p = 1"),
             ([], {}, "no test: nothing")]
    for ps, want, what in cases:
        got = H(ps)
        check("holm", f"{ps}: {want} ({what})", set(got) == set(want) and all(near(got[t], want[t]) for t in want))
    grid = [.001, .005, .0124, .0125, .013, .02, .0249, .025, .03, .5, 1.0]
    ok = True
    for p3 in grid:
        for p2 in grid:
            lev = H([("H3", p3), ("H2", p2)])
            any_rej = p3 < lev["H3"] or p2 < lev["H2"]
            ok = ok and any_rej == (min(p3, p2) < .0125)
    check("holm", "on a grid of p values: some test is rejected exactly when the smaller p is below .0125", ok)
    check("holm", "so under the global null with two independent uniform p values the family-wise error is "
          "1 - (1 - .0125)^2 = .02484375 <= .025", near(1 - (1 - .0125) ** 2, .02484375, 1e-12)
          and 1 - (1 - .0125) ** 2 <= .025)


def t_section5():
    print("section 5 (lcd_c.py) at draft 5's counts, n_h = 779 and n_v = 137")
    check("s5", "F30 = ceil(38.75 x 137/779) = ceil(5308.75/779 = 6.81) = 7; F16 = ceil(62 x 137/(3 x 779)) = "
          "ceil(8494/2337 = 3.63) = 4", lcd_c.floor_for(30, 779, 137) == 7 and lcd_c.floor_for(16, 779, 137) == 4)
    check("s5", "E[m] at c = 12 = 12 x 779 x 48 / (137 x 62) = 448704/8494 = 52.826",
          near(lcd_c.expected_m(12, 779, 137), 448704 / 8494, 1e-6))
    check("s5", "draft 8 (FACTS8.md section 3): E[m] at the length check's c = 16 = 16 x 779 x 48 / (137 x 62) = "
          "598272/8494 = 70.434, printed 70.4 beside 52.8",
          near(lcd_c.expected_m(16, 779, 137), 598272 / 8494, 1e-6) and round(598272 / 8494, 1) == 70.4)
    check("s5", "c = 16 >= F16 = 4 (and >= F30 = 7): step 1, H stays 100",
          (lcd_c.decide(16, None, 779, 137)["step"], lcd_c.decide(16, None, 779, 137)["H"]) == (1, 100))
    check("s5", "draft 4's counts (359, 133): F30 = 15, F16 = 8; nothing removed (400, 150): 15 and 8",
          (lcd_c.floor_for(30, 359, 133), lcd_c.floor_for(16, 359, 133), lcd_c.floor_for(30, 400, 150),
           lcd_c.floor_for(16, 400, 150)) == (15, 8, 15, 8))
    cases = [((12, None), (1, 100, ["H1", "H3", "H2"], True)), ((12, 3), (1, 100, ["H1", "H3", "H2"], True)),
             ((6, None), (2, None, None, None)), ((6, 7), (2, 200, ["H1", "H3", "H2"], True)),
             ((6, 5), (3, 100, ["H1", "H2"], True)), ((5, 6), (3, 200, ["H1", "H2"], True)),
             ((4, 4), (3, 100, ["H1", "H2"], True)), ((3, 3), (4, None, None, False))]
    for (c, c200), (step, H, order, runs) in cases:
        d = lcd_c.decide(c, c200, 779, 137)
        check("s5", f"c = {c}, c200 = {c200}: step {step}, H = {H}, order {order}",
              (d["step"], d["H"], d["order"], d["held_out_runs"]) == (step, H, order, runs))
    check("s5", "now: c = 12 >= F30 = 7, step 1, E[m] 52.825995 (c200, if given, changes nothing)",
          lcd_c.decide(12, None, 779, 137)["E_m"] == 52.825995 and lcd_c.decide(12, 30, 779, 137)["H"] == 100)
    check("s5", "the checks' job records: missing minutes, a 200 record without the 200-update check, refused",
          stops_value(lambda: lcd_c.job_records({"100": {"job": "1"}}, False))
          and stops_value(lambda: lcd_c.job_records({"100": {"job": "1", "minutes": 1.0},
                                                     "200": {"job": "2", "minutes": 1.0}}, False))
          and lcd_c.job_records({"100": {"job": "1", "minutes": 118.0}}, False) == {"100": {"job": "1",
                                                                                           "minutes": 118.0}})


def t_pending():
    print("fixed values: PENDING ones are injected in tests; FACTS section 1's, FACTS8.md section 2's and FACTS10.md's "
          "are filled")
    K = lcd_read.constants()
    filled = {**K, "locked": {k: "f" * 64 for k in K["locked"]}, "gpu": "G", "constraint": "G@80g",
              "measured_file": "m", "coverage": .93, "scripts": {k: "f" * 64 for k in K["scripts"]},
              "code_dir": "/scratch/USER/evid/code/math-92c4a57", "hashes": {k: "f" * 64 for k in K["hashes"]},
              "rescore_sha": "f" * 64}
    check("pending", "every fixed value filled: nothing pending", lcd_read.pending(filled) == [])
    one = all(lcd_read.pending({**filled, "locked": {**filled["locked"], k: "PENDING"}}) == [f"LOCKED['{k}']"]
              for k in K["locked"])
    one = one and all(lcd_read.pending({**filled, key: "PENDING"}) == [name]
                      for name, key in (("GPU", "gpu"), ("GPU_CONSTRAINT", "constraint"),
                                        ("MEASURED_FILE", "measured_file"), ("COVERAGE", "coverage"),
                                        ("CODE_DIR", "code_dir"), ("RESCORE_SHA", "rescore_sha")))
    one = one and all(lcd_read.pending({**filled, "scripts": {**filled["scripts"], k: "PENDING"}})
                      == [f"SCRIPTS['{k}']"] for k in K["scripts"])
    one = one and all(lcd_read.pending({**filled, "hashes": {**filled["hashes"], k: "PENDING"}})
                      == ["CODE_SHA" if k == "code" else f"HASHES['{k}']"] for k in K["hashes"])
    check("pending", "any one value PENDING (GPU_CONSTRAINT, CODE_DIR, each SCRIPTS entry, and draft 10's CODE_SHA, "
          "HASHES listings and RESCORE_SHA included): exactly that one is named", one)
    check("pending", "draft 10 (round 7 C's S7): REH_SCRIPTS PENDING is not among the pending values (the rehearsal's, "
          "filled before its first submission)",
          lcd_read.pending({**filled, "reh_scripts": {k: "PENDING" for k in K["reh_scripts"]}}) == []
          and sorted(K["reh_scripts"]) == ["hashes_run", "rescore_run", "whole_run"]
          and K["reh_code_dir"] == "/scratch/USER/evid/code/math-56f735b")
    check("pending", "SCRIPTS names the 13 held-out scripts, the rescoring script and (draft 10) the hashes script, as "
          "jobs/<key>.sbatch; each is PENDING until the lock fills it (section 7.4)",
          sorted(K["scripts"]) == sorted([f"{m}_{p}" for m in lcd_read.PARTS for p in lcd_read.PARTS[m]]
                                         + ["rescore_run", "hashes_run"]) and len(K["scripts"]) == 15)
    check("pending", "draft 10 (FACTS10.md section 4): LIMITS, one a part, equal make_synthetic's independent copy: "
          "measuring runs 02:00:00, reference shift 01:00:00, outcome 05:00:00, other GPU parts 08:00:00, CPU jobs "
          "1-00:00:00; REH_TIME 00:10:00; the nodes d1028 and d1029; partitions gpu and short; 3 attempts, 6 jobs a part",
          lcd_read.LIMITS == ms.LIMITS and set(lcd_read.LIMITS) == set(K["scripts"])
          and lcd_read.REH_TIME == ms.REH_TIME == "00:10:00"
          and lcd_read.GPU_NODES == ("d1028", "d1029") and K["nodes"] == ("d1028", "d1029")
          and (lcd_read.GPU_PARTITION, lcd_read.CPU_PARTITION) == ("gpu", "short")
          and (lcd_read.ATTEMPTS, lcd_read.CHAIN) == (3, 6))
    check("pending", "draft 10 (FACTS10.md section 3): HASHES' environment, Qwen and Llama values are the measured ones "
          "(and make_synthetic's copy); its code value is CODE_SHA; its order environment, qwen, llama, code, "
          "qwen_listing, llama_listing",
          lcd_read.HASHES["environment"] == "1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12"
          and lcd_read.HASHES["qwen"] == "3ac04e184ae7b4d74d6c98718ca61d93563394474761c27f1de1760df085ac54"
          and lcd_read.HASHES["llama"] == "c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f"
          and all(lcd_read.HASHES[k] == ms.MEASURED[k] for k in ms.MEASURED)
          and lcd_read.HASHES["code"] == lcd_read.CODE_SHA and tuple(lcd_read.HASHES) == ms.HASH_NAMES)
    check("pending", "draft 9 (FACTS9.md section 2): the interpreter, its SHA-256 and the environment's; the study's "
          "first job 12569521 and the export window from 2026-12-10T00:00:00, with NodeList and (draft 10) Timelimit "
          "in the command",
          lcd_read.PYTHON_PATH == "/projects/MLIRLab/mistill/envs/mistill/bin/python"
          and lcd_read.PYTHON_SHA == "bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94"
          and lcd_read.ENV_SHA == "6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99"
          and lcd_read.FIRST_JOB == "12569521" and K["first_job"] == "12569521"
          and lcd_read.EXPORT_START == "2026-12-10T00:00:00"
          and lcd_read.SACCT_COMMAND == "sacct -P -D -S 2026-12-10T00:00:00 -E now --format=JobID,JobName,State,"
                                        "Submit,Start,End,Elapsed,AllocTRES,WorkDir,NodeList,ExitCode,Timelimit")
    check("pending", "user_path writes the user's name as USER and normalizes; draft 10 (round 7 C's nit): with a user, "
          "only that name (or USER) is replaced; scratch_user reads the name",
          lcd_read.user_path("/scratch/someone.x/evid/code/math-92c4a57/") == "/scratch/USER/evid/code/math-92c4a57"
          and lcd_read.user_path("/scratch/USER/evid/code/./math-92c4a57") == "/scratch/USER/evid/code/math-92c4a57"
          and lcd_read.user_path("") == ""
          and lcd_read.user_path("/scratch/someone.x/evid/code/x", "someone.x") == "/scratch/USER/evid/code/x"
          and lcd_read.user_path("/scratch/other.y/evid/code/x", "someone.x") == "/scratch/other.y/evid/code/x"
          and lcd_read.scratch_user("/scratch/someone.x/evid") == "someone.x"
          and lcd_read.scratch_user("/scratch/USER/evid") == "" and lcd_read.scratch_user("/home/x") == "")
    check("pending", "FACTS section 1: MEASURED_FILE noise_sums.pt; made_with's nine keys; refshift_v4.py's four; "
          "REF_PREFIX 6eb9ed3a21ff0aef",
          lcd_read.MEASURED_FILE == "noise_sums.pt"
          and lcd_read.MADE_WITH == ("measured", "rate", "like", "split", "random", "heat", "n", "seed", "max_new")
          and lcd_read.REF_MADE_WITH == ("measured", "rate", "like", "reference")
          and K["ref_prefix"] == "6eb9ed3a21ff0aef")
    check("pending", "FACTS8.md section 2: GPU a100 (TresPerNode gres/gpu:a100:1) by constraint a100@80g; the held "
          "arrays 12631583 and 12631591",
          lcd_read.GPU == "a100" and lcd_read.GPU_CONSTRAINT == "a100@80g" and K["constraint"] == "a100@80g"
          and lcd_read.gpu_name(K) == "a100 by constraint a100@80g"
          and lcd_read.HELD_ARRAYS == ("12631583", "12631591"))
    print(f"  (report) lcd_read.py's own values still PENDING: {lcd_read.pending(K) or 'none'}; --locked checks them")


def t_made_with():
    print("made_with: exactly numeric.py's keys")
    mw = {"measured": "a" * 64, "rate": ms.RATE, "like": 5e-5, "split": "b" * 64, "random": False, "heat": 1.0,
          "n": 16, "seed": 21, "max_new": 1024}
    want = lcd_read.look_want("look", 21)
    check("made_with", "the nine keys with section 3's values: accepted",
          lcd_read.made_with({"made_with": mw}, want, lcd_read.MADE_WITH, "x") == mw)
    old = {k: v for k, v in mw.items() if k != "like"}
    check("made_with", "numeric.py before 30d4394 (no like): refused, 'lacks like'",
          raises(lambda: lcd_read.made_with({"made_with": old}, want, lcd_read.MADE_WITH, "x"), words="lacks like"))
    check("made_with", "an extra key (draft 5's guessed direction): refused, 'has direction'",
          raises(lambda: lcd_read.made_with({"made_with": {**mw, "direction": "d"}}, want, lcd_read.MADE_WITH, "x"),
                 words="has direction"))
    check("made_with", "seed 22 where 21 is required: refused, 'differs from section 3 in seed'",
          raises(lambda: lcd_read.made_with({"made_with": {**mw, "seed": 22}}, want, lcd_read.MADE_WITH, "x"),
                 words="section 3 in seed"))


ROLE_JOBS = [{"job": "12711767", "submitted": "2026-12-18T15:17:21-05:00", "probes": "base-rate", "role": "base-rate",
              "state": "COMPLETED", "out": "rates_lcd_4b_1024.json"},
             {"job": "12714432", "submitted": "2026-12-18T18:13:20-05:00", "probes": "development",
              "role": "check100", "state": "COMPLETED", "out": "check100"},
             {"job": "12716272", "submitted": "2026-12-18T20:41:34-05:00", "probes": "development",
              "role": "check200", "state": "COMPLETED", "out": "check200"}]


def t_prelock():
    print("jobs_prelock.json: roles with states and output paths; check200 in a final state (round 5 A's S5); bare job "
          "numbers (draft 8)")
    base = ROLE_JOBS

    def doc(jobs):
        return {"lock": "2026-12-19T12:00:00-05:00", "jobs": jobs}

    def edit(k, **kw):
        jobs = [dict(j) for j in base]
        jobs[k].update(kw)
        for key in [key for key, v in kw.items() if v is None]:
            del jobs[k][key]
        return doc(jobs)
    lock, jobs, roles = lcd_read.prelock(doc(base), "12711767")
    check("prelock", "the three roles, all COMPLETED: accepted",
          sorted(roles) == ["base-rate", "check100", "check200"] and lock.isoformat() == "2026-12-19T12:00:00-05:00")
    _, _, r2 = lcd_read.prelock(edit(2, state="FAILED"), "12711767")
    check("prelock", "check200 FAILED (a final state): accepted here; the addendum may not read it",
          r2["check200"]["state"] == "FAILED")
    for what, d, words in (
            ("no base-rate role", edit(0, role=None), "no job has the role base-rate"),
            ("the base-rate role on another job", edit(0, job="12799990"),
             "the base-rate role is job 12799990 (base-rate, COMPLETED), not the base-rate job 12711767"),
            ("the base-rate job FAILED", edit(0, state="FAILED"), "(base-rate, FAILED)"),
            ("check100 RUNNING", edit(1, state="RUNNING"),
             "the 100-update check job 12714432 is RUNNING on development probes, not COMPLETED"),
            ("check100 with no output path", edit(1, out=None), "the check100 job has no output path"),
            ("check200 with no state", edit(2, state=None), "the check200 job has no state"),
            ("check200 RUNNING at the lock (draft 6 accepted it)", edit(2, state="RUNNING"),
             "the 200-update check job 12716272 is RUNNING at the lock, not a final state"),
            ("check200 PENDING at the lock", edit(2, state="PENDING"),
             "the 200-update check job 12716272 is PENDING at the lock, not a final state"),
            ("an array task's id, 12581580_0 (FACTS8.md 1.2; draft 7 never matched it)",
             doc(base + [{"job": "12581580_0", "submitted": "2026-12-11T10:00:00-05:00", "probes": "none"}]),
             "job id '12581580_0' is not a bare job number: an array and its tasks are listed by their job number "
             "(12581580 for 12581580_0), which the reader matches to every row of the array in the export")):
        check("prelock", f"{what}: refused ({words})", raises(lambda d=d: lcd_read.prelock(d, "12711767"), words=words))
    zero = {"job": "12569521", "submitted": "2026-12-10T12:37:57-05:00", "probes": "none"}
    check("prelock", "draft 9 (round 6 C's M3): the study's first job required; the list lacks 12569521: refused",
          raises(lambda: lcd_read.prelock(doc(base), "12711767", "12569521"),
                 words="jobs_prelock: the study's first job 12569521 is not listed, so the export it was built from does "
                       "not reach back to the study's start (section 7.6's window begins 2026-12-10T00:00:00)"))
    check("prelock", "the same list with 12569521 (zero, 12-10 12:37:57): accepted",
          len(lcd_read.prelock(doc([zero] + base), "12711767", "12569521")[1]) == 4)


def prelock_export(extra=()):
    """The export of t_prelock_build (module docstring), with extra rows."""
    L = ms.sacct_lines
    rows = [ms.SACCT_HEADER]
    rows += L("12569521", "zero", "COMPLETED", "2026-12-10T10:00:00-05:00", 30.0, workdir="/scratch/USER/evid/zero")
    rows += L("12581580_0", "evidence", "COMPLETED", "2026-12-11T10:00:00-05:00", 5.0)
    rows += L("12581580_1", "evidence", "FAILED", "2026-12-11T10:00:00-05:00", 2.0)
    rows += L("12620900", "mistill-old", "COMPLETED", "2026-12-01T10:00:00-05:00", 15.0, workdir=ms.OTHER_WORKDIR)
    rows += L("12631591_[0-49]", "evidence-chq", "PENDING", "2026-12-10T09:00:00-05:00", 0.0,
              workdir="/scratch/USER/evid/chq")
    rows += L("12711767", "evidence-lcd-rates", "COMPLETED", "2026-12-18T15:17:21-05:00", 149.0)
    rows += L("12714432", "evidence-lcd-train", "COMPLETED", "2026-12-18T18:13:20-05:00", 134.0)
    rows += L("12716272", "evidence-lcd-train200", "COMPLETED", "2026-12-18T20:41:34-05:00", 335.0)
    rows += L("12722391", "evidence-lcd-len", "COMPLETED", "2026-12-19T03:00:00-05:00", 293.0)
    for r in extra:
        rows += L(*r)
    return "\n".join(rows) + "\n"


PRELOCK_SPEC = {"lock": ms.LOCK,
                "roles": {"base-rate": {"job": "12711767", "out": "rates_lcd_4b_1024.json"},
                          "check100": {"job": "12714432", "out": "check100"},
                          "check200": {"job": "12716272", "out": "check200"}},
                "probes": {"12722391": "development"}}


def t_prelock_build():
    print("jobs_prelock.json built from the export with the reader's own rule, study_job() (draft 8; FACTS8.md 1.1)")
    text = prelock_export()
    rows = lcd_read.sacct_rows(text, "x")
    d = lcd_read.build_prelock(rows, PRELOCK_SPEC, "12711767")
    by = {j["job"]: j for j in d["jobs"]}
    check("prelock_build", "every study job of the export, once by its job number, in job-number order; 12620900 "
          "(another project's folder) left out",
          [j["job"] for j in d["jobs"]] == ["12569521", "12581580", "12631591", "12711767", "12714432", "12716272",
                                            "12722391"] and d["lock"] == "2026-12-19T12:00:00-05:00")
    check("prelock_build", "the array 12581580 (named evidence, in scope by its WorkDir): its first Submit, both "
          "states, probes none; zero (12569521) listed by its WorkDir",
          by["12581580"] == {"job": "12581580", "name": "evidence", "submitted": "2026-12-11T10:00:00-05:00",
                             "state": "COMPLETED,FAILED", "probes": "none"}
          and by["12569521"]["name"] == "zero" and by["12569521"]["probes"] == "none")
    check("prelock_build", "the held array PENDING (exempt from the final-state rule), probes none; the roles with "
          "their states, output paths and probes; 12722391 development (the spec's)",
          by["12631591"]["state"] == "PENDING" and by["12631591"]["probes"] == "none"
          and by["12711767"]["role"] == "base-rate" and by["12711767"]["probes"] == "base-rate"
          and by["12711767"]["out"] == "rates_lcd_4b_1024.json" and by["12716272"]["role"] == "check200"
          and by["12716272"]["state"] == "COMPLETED" and by["12716272"]["probes"] == "development"
          and by["12722391"]["probes"] == "development" and "role" not in by["12722391"])
    lock, jobs, roles = lcd_read.prelock(d, "12711767")
    check("prelock_build", "the built list passes prelock() and held_jobs() against its own export",
          lcd_read.held_jobs({}, rows, lock, {j["job"] for j in jobs}, roles) == ([], []))
    check("prelock_build", "draft 9 (round 6 C's M3): with first_job 12569521 the builder passes (zero is in the "
          "export); without zero's row it refuses, naming the window",
          lcd_read.build_prelock(rows, PRELOCK_SPEC, "12711767", first_job="12569521") == d
          and raises(lambda: lcd_read.build_prelock({k: v for k, v in rows.items() if k != "12569521"}, PRELOCK_SPEC,
                                                    "12711767", first_job="12569521"),
                     words="the study's first job 12569521 is not listed"))
    check("prelock_build", "export_covers: the export holds every job of the list (accepted); one without 12569521 is "
          "refused, with section 7.6's command",
          lcd_read.export_covers(rows, jobs, "x") is None
          and raises(lambda: lcd_read.export_covers({k: v for k, v in rows.items() if k != "12569521"}, jobs, "x"),
                     exc=lcd_read.Refuse,
                     words="the scheduler export x lacks 1 job(s) of jobs_prelock.json (12569521), so it does not cover "
                           "the study's window: take it with section 7.6's command, sacct -P -D -S 2026-12-10T00:00:00"))
    names = [j for j in d["jobs"] if j["name"].startswith("evidence-")]
    check("prelock_build", "a list of the evidence-... names alone (the first draft's): held_jobs refuses 12569521 "
          "(zero), the first study job in id order that it lacks",
          raises(lambda: lcd_read.held_jobs({}, rows, lock, {j["job"] for j in names}, roles),
                 words="study job 12569521 (zero), submitted before the lock, is not in jobs_prelock.json"))
    for what, extra, spec, words in (
            ("a study job submitted after the lock (12730000 evid-bench)",
             [("12730000", "evid-bench", "COMPLETED", "2026-12-19T13:00:00-05:00", 5.0)], PRELOCK_SPEC,
             "study jobs in the export were submitted at or after the lock: 12730000 (evid-bench)"),
            ("a study job still RUNNING at the lock (12722500 evid-greedy; FACTS8.md 1.3)",
             [("12722500", "evid-greedy", "RUNNING", "2026-12-19T08:00:00-05:00", 60.0)], PRELOCK_SPEC,
             "study jobs not in a final state at the lock: 12722500 (evid-greedy, RUNNING)"),
            ("a role on a job not in the export",
             [], {**PRELOCK_SPEC, "roles": {**PRELOCK_SPEC["roles"], "check100": {"job": "12799999", "out": "c"}}},
             "the roles' jobs are not study jobs in the export: 12799999"),
            ("probes for another project's job", [], {**PRELOCK_SPEC, "probes": {"12620900": "none"}},
             "the spec gives probes for jobs that are not study jobs in the export: 12620900"),
            ("probes that disagree with a role", [], {**PRELOCK_SPEC, "probes": {"12714432": "none"}},
             "the spec's probes for job 12714432 (none) disagree with its role check100 (development)")):
        r2 = lcd_read.sacct_rows(prelock_export(extra), "x")
        check("prelock_build", f"{what}: refused",
              raises(lambda r2=r2, spec=spec: lcd_read.build_prelock(r2, spec, "12711767"), words=words))
    dd = tempfile.mkdtemp(prefix="lcd_prelock_")
    with open(os.path.join(dd, "sacct_lock.txt"), "w") as f:
        f.write(text)
    sp = os.path.join(dd, "prelock_spec.json")
    with open(sp, "w") as f:
        json.dump({**PRELOCK_SPEC, "sacct": "sacct_lock.txt", "note": "test"}, f)
    outp = os.path.join(dd, "jobs_prelock.json")
    msg, code = lcd_read.make_prelock(sp, outp)
    with open(outp) as f:
        written = json.load(f)
    check("prelock_build", "--prelock writes the list, its export_sha256 the export's SHA-256, exit 0",
          code == 0 and written == {**d, "export_sha256": hashlib.sha256(text.encode()).hexdigest()})
    check("prelock_build", "its summary: 7 study jobs; probes base-rate 1, development 3, none 3, held-out 0; 2 in scope "
          "by WorkDir alone",
          "7 study jobs before it" in msg and "probes: base-rate 1, development 3, none 3, held-out 0" in msg
          and "in scope by WorkDir alone (not named evidence-...): 2: 12569521 zero, 12581580 evidence" in msg)
    msg2, code2 = lcd_read.make_prelock(sp, outp)
    check("prelock_build", "run again onto the written file: refused, exit 2, nothing written",
          code2 == 2 and "exists; the builder writes a new file only" in msg2)
    with open(sp, "w") as f:
        json.dump({**PRELOCK_SPEC, "sacct": "sacct_lock.txt", "extra": 1}, f)
    msg3, code3 = lcd_read.make_prelock(sp, os.path.join(dd, "other.json"))
    check("prelock_build", "a spec key the builder does not know: refused, exit 2, nothing written",
          code3 == 2 and "keys the builder does not know: extra" in msg3
          and not os.path.exists(os.path.join(dd, "other.json")))


def t_sacct():
    print("the scheduler export: the real sacct sample (FACTS section 1), anonymized")
    rows = lcd_read.sacct_rows(SACCT_SAMPLE, "sample")
    check("sacct", "4 jobs; the .batch and .extern rows are steps, not jobs",
          sorted(rows) == ["12711767", "12714432", "12716272", "12719041"])
    r = rows["12711767"]
    check("sacct", "12711767: COMPLETED, submitted 2026-12-18T15:17:21-05:00, 149 + 28/60 minutes, its AllocTRES, "
          "one run", r["state"] == "COMPLETED" and r["_t"].isoformat() == "2026-12-18T15:17:21-05:00"
          and near(r["minutes"], 149 + 28 / 60) and r["alloc"] == "billing=116,cpu=16,gres/gpu=1,mem=96G,node=1"
          and len(r["runs"]) == 1 and r["workdir"] == "/scratch/USER/evid/code/math-5744c5a")
    check("sacct", "12714432: 134 + 10/60 minutes; 12716272 RUNNING, 134 + 19/60; 12719041 PENDING, 0, nothing "
          "allocated", near(rows["12714432"]["minutes"], 134 + 10 / 60) and rows["12716272"]["state"] == "RUNNING"
          and near(rows["12716272"]["minutes"], 134 + 19 / 60) and rows["12719041"]["state"] == "PENDING"
          and rows["12719041"]["minutes"] == 0 and rows["12719041"]["alloc"] == "")
    check("sacct", "US Eastern: a July time reads -04:00",
          lcd_read.sacct_time("2026-07-01T12:00:00", "x").isoformat() == "2026-07-01T12:00:00-04:00")
    check("sacct", "elapsed: 02:29:28 = 149.4667; 1-02:03:04 = 1563.0667; 05:30 = 5.5; 00:00:00 = 0",
          near(lcd_read.elapsed_minutes("02:29:28", "x"), 149 + 28 / 60)
          and near(lcd_read.elapsed_minutes("1-02:03:04", "x"), 1440 + 123 + 4 / 60)
          and near(lcd_read.elapsed_minutes("05:30", "x"), 5.5) and lcd_read.elapsed_minutes("00:00:00", "x") == 0)
    lines = SACCT_SAMPLE.splitlines()
    check("sacct", "a header with another field: refused",
          raises(lambda: lcd_read.sacct_rows(lines[0] + "|Comment\n" + "\n".join(lines[1:]), "x"), words="the header"))
    check("sacct", "a step row without its job's row: refused, naming 12711767",
          raises(lambda: lcd_read.sacct_rows("\n".join([lines[0]] + lines[2:]), "x"), words="12711767"))
    check("sacct", "draft 10: a row with eleven fields (no Timelimit): refused, 'not 12 fields'",
          raises(lambda: lcd_read.sacct_rows("\n".join(lines[:1] + [lines[1].rsplit("|", 1)[0]]), "x"),
                 words="not 12 fields"))
    check("sacct", "draft 9 (round 6 C's S1): draft 8's ten-field export, without NodeList, is refused at its header",
          raises(lambda: lcd_read.sacct_rows(SACCT_SAMPLE_D8, "x"), words="the header is not JobID|JobName|State|"
                                                                          "Submit|Start|End|Elapsed|AllocTRES|WorkDir|"
                                                                          "NodeList|ExitCode|Timelimit"))
    d9 = "\n".join(x.rsplit("|", 1)[0] for x in lines) + "\n"
    check("sacct", "draft 10 (FACTS10.md section 4): draft 9's eleven-field export, without Timelimit, is refused at its "
          "header", raises(lambda: lcd_read.sacct_rows(d9, "x"), words="|NodeList|ExitCode|Timelimit"))
    check("sacct", "draft 9: each run carries its start and node: 12711767 started 15:21:58 on the stand-in node; "
          "12719041 (PENDING, Start Unknown, NodeList None assigned) has neither",
          rows["12711767"]["runs"][0]["start"].isoformat() == "2026-12-18T15:21:58-05:00"
          and rows["12711767"]["runs"][0]["node"] == ms.NODE
          and rows["12719041"]["runs"][0]["start"] is None and rows["12719041"]["runs"][0]["node"] == ""
          and rows["12711767"]["runs"][0]["workdir"] == "/scratch/USER/evid/code/math-5744c5a")
    check("sacct", "draft 10: each run carries its End and Timelimit: 12711767 ended 17:51:26, Timelimit 08:00:00 = 480.0 "
          "minutes; 12716272 (RUNNING, End Unknown) has no End",
          rows["12711767"]["runs"][0]["end"].isoformat() == "2026-12-18T17:51:26-05:00"
          and rows["12711767"]["runs"][0]["timelimit"] == 480.0 and rows["12716272"]["runs"][0]["end"] is None)
    unl = nodes(HEADER8 + "\n12720070|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|2026-12-20T09:00:00|"
                          "2026-12-20T09:20:00|00:20:00|cpu=16|" + WD + "|0:0\n", timelimit="UNLIMITED")
    day = nodes(HEADER8 + "\n12720071|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|2026-12-20T09:00:00|"
                          "2026-12-20T09:20:00|00:20:00|cpu=16|" + WD + "|0:0\n", timelimit="1-00:00:00")
    check("sacct", "Timelimit UNLIMITED: none (not a time); 1-00:00:00: 1,440.0 minutes",
          lcd_read.sacct_rows(unl, "x")["12720070"]["runs"][0]["timelimit"] is None
          and lcd_read.sacct_rows(day, "x")["12720071"]["runs"][0]["timelimit"] == 1440.0)
    check("sacct", "a Submit of Unknown: refused",
          raises(lambda: lcd_read.sacct_rows("\n".join(lines[:1] + [lines[1].replace("2026-12-18T15:17:21", "Unknown",
                                                                                     1)]), "x"),
                 words="not a scheduler time"))
    cancelled = nodes(HEADER8 + "\n12720050|evidence-lcd-held|CANCELLED by 123|2026-12-20T09:00:00|Unknown|Unknown|"
                                "00:00:00||/scratch/USER|0:0\n")
    check("sacct", "'CANCELLED by 123' reads CANCELLED", lcd_read.sacct_rows(cancelled, "x")["12720050"]["state"]
          == "CANCELLED")
    lock = lcd_read.when("2026-12-19T12:00:00-05:00", "lock")
    every = {"12711767", "12714432", "12716272", "12719041"}
    check("sacct", "held_jobs: the sample before a lock at 12-19 12:00, all four in jobs_prelock.json: accepted, no "
          "held-out job, no other project's job", lcd_read.held_jobs({}, rows, lock, every) == ([], []))
    check("sacct", "12719041 missing from jobs_prelock.json: refused",
          raises(lambda: lcd_read.held_jobs({}, rows, lock, every - {"12719041"}),
                 words="study job 12719041 (evidence-reh-look), submitted before the lock, is not in jobs_prelock"))
    early = lcd_read.when("2026-12-18T22:00:00-05:00", "lock")
    check("sacct", "a lock at 12-18 22:00: 12719041 (22:58:25) is after it and unrecorded: refused",
          raises(lambda: lcd_read.held_jobs({}, rows, early, every),
                 words="job 12719041 (evidence-reh-look) in the scheduler export is not in the submission record"))

    print("array ids, sacct -D's repeated rows, and the study's scope (FACTS7.md section 2; review B)")
    arrays8 = (HEADER8 + "\n12631591_[0-49]|evidence-chq|PENDING|2026-12-10T09:00:00|Unknown|Unknown|00:00:00||"
               "/scratch/USER/evid/chq|0:0\n12631583_[0-9]|evidence-w2s|PENDING|2026-12-10T08:55:00|Unknown|Unknown|"
               "00:00:00||/scratch/USER/evid/w2s|0:0\n12631590_3|evidence-chq|COMPLETED|2026-12-10T08:00:00|"
               "2026-12-10T08:00:00|2026-12-10T08:10:00|00:10:00|cpu=1|/scratch/USER/evid/chq|0:0\n"
               "12631590_3.batch|batch|COMPLETED|2026-12-10T08:00:00|2026-12-10T08:00:00|2026-12-10T08:10:00|"
               "00:10:00|cpu=1||0:0\n")
    arrays = nodes(arrays8)
    ar = lcd_read.sacct_rows(arrays, "x")
    check("sacct", "a pending array (12631591_[0-49]) and an array task with its step row (12631590_3.batch) parse; "
          "base_id gives 12631591 and 12631590", sorted(ar) == ["12631583_[0-9]", "12631590_3", "12631591_[0-49]"]
          and lcd_read.base_id("12631591_[0-49]") == "12631591" and lcd_read.base_id("12631590_3") == "12631590"
          and lcd_read.base_id("12631591+1") == "12631591")
    pre = {"12631591", "12631583", "12631590"}
    check("sacct", "the arrays before the lock, listed in jobs_prelock.json by job number: accepted",
          lcd_read.held_jobs({}, ar, lock, pre) == ([], []))
    check("sacct", "jobs_prelock.json without 12631591: refused, naming the array",
          raises(lambda: lcd_read.held_jobs({}, ar, lock, pre - {"12631591"}),
                 words="study job 12631591_[0-49] (evidence-chq), submitted before the lock, is not in jobs_prelock"))
    print("the held arrays never run (draft 8; FACTS8.md 1.3)")
    ran = nodes(arrays8 + ("12631591_0|evidence-chq|COMPLETED|2026-12-10T09:00:00|2026-12-10T09:00:00|"
                           "2026-12-10T09:10:00|00:10:00|cpu=1|/scratch/USER/evid/chq|0:0\n"))
    check("sacct", "a row of the held array 12631591 that ran (12631591_0 COMPLETED, 10 minutes): refused",
          raises(lambda: lcd_read.held_jobs({}, lcd_read.sacct_rows(ran, "x"), lock, pre),
                 words="the held array 12631591 (evidence-chq) has a row that ran: 12631591_0 COMPLETED, 10.0 minutes"))
    gone = arrays.replace("12631583_[0-9]|evidence-w2s|PENDING", "12631583_[0-9]|evidence-w2s|CANCELLED by 123")
    check("sacct", "the held array 12631583 CANCELLED after 0 minutes (allowed): accepted",
          lcd_read.sacct_rows(gone, "x")["12631583_[0-9]"]["state"] == "CANCELLED"
          and lcd_read.held_jobs({}, lcd_read.sacct_rows(gone, "x"), lock, pre) == ([], []))
    check("sacct", "a job id that is no scheduler id: refused",
          raises(lambda: lcd_read.sacct_rows(nodes(HEADER8 + "\nabc|x|COMPLETED|2026-12-10T08:00:00|Unknown|Unknown|"
                                                             "00:00:00||/x|0:0\n"), "x"),
                 words="job id 'abc' is not a scheduler job id"))
    requeued = nodes(HEADER8 + "\n12720050|evidence-lcd-held|NODE_FAIL|2026-12-20T09:00:00|2026-12-20T09:00:00|"
                     "2026-12-20T09:03:00|00:03:00|cpu=16|/scratch/USER/evid/code/math-30d4394|0:0\n"
                     "12720050|evidence-lcd-held|COMPLETED|2026-12-20T09:05:00|2026-12-20T09:05:00|2026-12-20T09:25:00|"
                     "00:20:00|cpu=16|/scratch/USER/evid/code/math-30d4394|0:0\n", timelimit="02:00:00")
    rq = lcd_read.sacct_rows(requeued, "x")["12720050"]
    check("sacct", "sacct -D: a requeued job's two rows are two runs; its state COMPLETED (the last), minutes 20.0, its "
          "first Submit 09:00",
          [u["state"] for u in rq["runs"]] == ["NODE_FAIL", "COMPLETED"] and rq["state"] == "COMPLETED"
          and near(rq["minutes"], 20.0) and rq["_t"].isoformat() == "2026-12-20T09:00:00-05:00")
    check("sacct", "two names under one job id: refused",
          raises(lambda: lcd_read.sacct_rows(requeued.replace("COMPLETED|2026-12-20T09:05", "COMPLETED|2026-12-20T09:05")
                                             .replace("12720050|evidence-lcd-held|COMPLETED",
                                                      "12720050|other|COMPLETED"), "x"),
                 words="job 12720050's rows carry two names"))
    line80 = ("sbatch --parsable --no-requeue --job-name=evidence-lcd-held --export=LCD_SEED=21,"
              "LCD_OUT=/scratch/USER/evid/held/measure_21,PYTHON=/projects/MLIRLab/mistill/envs/mistill/bin/python -p gpu --time=02:00:00 --constraint=a100@80g "
              "jobs/look_measure.sbatch")
    rec = {"job": "12720050", "method": "look", "seed": 21, "part": "measure", "out": "measure_21",
           "tres": "gres/gpu:a100:1", "features": "a100@80g", "sbatch": line80, "script_sha256": "c" * 64,
           "recorded": "2026-12-20T09:00:20-05:00"}
    jobs, others = lcd_read.held_jobs({"12720050": rec}, lcd_read.sacct_rows(requeued, "x"), lock, set())
    jb, why = lcd_read.run_jobs([j for j in jobs if j["part"] == "measure"] + [
        {**rec, "job": "12720051", "part": "step", "out": "look_21.json", "state": "COMPLETED", "minutes": 150.0,
         "_t": lcd_read.when("2026-12-20T10:00:00-05:00", "t"), "gpu": "a100", "constraint": "a100@80g", "timelimit": 480.0}], "look", 21,
        {"measure": "measure_21", "step": "look_21.json"})
    check("sacct", "each run of the requeued job is an attempt: 2 entries; run_jobs takes the completed one of 2 (the "
          "NODE_FAIL run ends at 09:03, before the COMPLETED one starts at 09:05)",
          len(jobs) == 2 and others == [] and jb is not None and jb["measure"]["state"] == "COMPLETED"
          and near(jb["measure"]["minutes"], 20.0))
    check("sacct", "held_jobs takes the constraint from the recorded sbatch line (draft 8): a100@80g, with GPU a100; "
          "draft 10: each entry carries its Timelimit (02:00:00 = 120.0) and End",
          all(j["constraint"] == "a100@80g" and j["gpu"] == "a100" for j in jobs)
          and all(j["timelimit"] == 120.0 for j in jobs)
          and jobs[1]["end"].isoformat() == "2026-12-20T09:25:00-05:00")
    W = "/scratch/USER/evid/code/math-30d4394"
    check("sacct", "study_job: misc in the study's folder yes; mistill-eval in /scratch/USER/mistill/eval no; an empty "
          "WorkDir yes; /scratch/USER/evidence2 no; /scratch/USER/mistill/../evid/x yes; evidence-x anywhere yes",
          lcd_read.study_job({"name": "misc", "workdir": W})
          and not lcd_read.study_job({"name": "mistill-eval", "workdir": "/scratch/USER/mistill/eval"})
          and lcd_read.study_job({"name": "misc", "workdir": ""})
          and not lcd_read.study_job({"name": "misc", "workdir": "/scratch/USER/evidence2"})
          and lcd_read.study_job({"name": "misc", "workdir": "/scratch/USER/mistill/../evid/x"})
          and lcd_read.study_job({"name": "evidence-x", "workdir": "/home/USER"}))
    after_lock = nodes(HEADER8 + ("\n12729998|misc|FAILED|2026-12-20T09:00:00|2026-12-20T09:00:00|"
                                  f"2026-12-20T09:30:00|00:30:00|cpu=16|{W}|1:0\n"))
    check("sacct", "an unrecorded job after the lock named misc, in the study's folder (review B's renamed rerun): "
          "refused", raises(lambda: lcd_read.held_jobs({}, lcd_read.sacct_rows(after_lock, "x"), lock, set()),
                            words="job 12729998 (misc) in the scheduler export is not in the submission record"))
    other = nodes(HEADER8 + ("\n12720900|mistill-eval|COMPLETED|2026-12-20T10:00:00|2026-12-20T10:00:00|"
                             "2026-12-20T10:15:00|00:15:00|cpu=16|/scratch/USER/mistill/eval|0:0\n12620900|mistill-old|"
                             "COMPLETED|2026-12-01T10:00:00|2026-12-01T10:00:00|2026-12-01T10:15:00|00:15:00|cpu=16|"
                             "/scratch/USER/mistill/eval|0:0\n"))
    check("sacct", "another project's jobs: the one after the lock listed, the one before it not",
          lcd_read.held_jobs({}, lcd_read.sacct_rows(other, "x"), lock, set()) == ([], [("12720900", "mistill-eval")]))
    roles = {"check200": {"job": "12716272", "state": "COMPLETED"}}
    check("sacct", "a role whose state differs: COMPLETED in jobs_prelock.json, RUNNING in the export: refused",
          raises(lambda: lcd_read.held_jobs({}, rows, lock, every, roles),
                 words="the check200 job 12716272 is COMPLETED in jobs_prelock.json and RUNNING in the scheduler "
                       "export"))
    check("sacct", "a role absent from the export: refused",
          raises(lambda: lcd_read.held_jobs({}, rows, lock, every, {"base-rate": {"job": "1", "state": "COMPLETED"}}),
                 words="the base-rate job 1 of jobs_prelock.json is not in the scheduler export"))
    one = lcd_read.sacct_rows(nodes(HEADER8 + "\n12720060|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|"
                                              "2026-12-20T09:00:00|2026-12-20T09:20:00|00:20:00|cpu=16|" + W + "|0:0\n"),
                              "x")
    late = {**rec, "job": "12720060", "recorded": "2026-12-20T09:30:00-05:00"}
    check("sacct", "recorded 30 minutes after its Submit: refused (round 5 A's S7)",
          raises(lambda: lcd_read.held_jobs({"12720060": late}, one, lock, set()),
                 words="held-out job 12720060 was recorded 30.0 minutes after its Submit"))
    hand = {**late, "tres": "", "features": "", "hand": "sbatch timed out"}
    hj, _ = lcd_read.held_jobs({"12720060": hand}, one, lock, set())
    check("sacct", "the same as a hand entry: accepted, its GPU type and constraint '' (not taken from it)",
          len(hj) == 1 and hj[0]["gpu"] == "" and hj[0]["constraint"] == "")
    check("sacct", "the wrong name: refused", raises(
        lambda: lcd_read.held_jobs({"12720060": {**rec, "job": "12720060"}}, one, lock, set(), name="evidence-reh-sub"),
        words="held-out job 12720060 is named evidence-lcd-held in the scheduler export, not evidence-reh-sub"))

    print("output paths resolved against the config's folder (draft 8; FACTS8.md 1.5)")
    root = "/scratch/USER/evid/reh"
    t = lcd_read.when("2026-12-19T09:00:00-05:00", "t")
    sub = [{"job": "12723889", "method": "more64", "seed": 960, "part": "step",
            "out": "/scratch/USER/evid/reh/sub/more64_960.json", "state": "COMPLETED", "minutes": 3.4, "_t": t,
            "gpu": "a100", "constraint": "a100@80g", "timelimit": 480.0}]
    jb1, w1 = lcd_read.run_jobs(sub, "more64", 960, {"step": "sub/more64_960.json"}, root)
    jb2, w2 = lcd_read.run_jobs(sub, "more64", 960, {"step": "sub/./more64_960.json"}, root)
    check("sacct", "the recorded absolute path and the config's relative one (and sub/./...) name one file: accepted",
          jb1 is not None and w1 is None and jb1["step"]["job"] == "12723889" and jb2 is not None and w2 is None)
    jb3, w3 = lcd_read.run_jobs(sub, "more64", 960, {"step": "sub/more64_961.json"}, root)
    check("sacct", "another file: refused, the paths printed as given",
          jb3 is None and w3 == "its completed step job 12723889 wrote /scratch/USER/evid/reh/sub/more64_960.json, not "
                                "sub/more64_961.json")
    jb4, w4 = lcd_read.run_jobs(sub, "more64", 960, {"step": "sub/more64_960.json"})
    check("sacct", "without the config's folder (draft 7's comparison of strings), the same file fails, as the "
          "rehearsal's reading did", jb4 is None and "not sub/more64_960.json" in w4)
    C = {meth: {} for meth in lcd_read.SEEDS}
    C["outcome"] = {"41": "outcome_41"}
    held = "/scratch/USER/evid/held"
    check("sacct", "a rescoring job writing to an absolute path inside outcome_41 (resolved): refused; to "
          "/scratch/USER/evid/held/rescored: accepted",
          raises(lambda: lcd_read.rescore_apart([{"job": "12720040", "method": "rescore",
                                                  "out": held + "/outcome_41/rescored"}], C, held),
                 words="rescoring job 12720040 writes into /scratch/USER/evid/held/outcome_41/rescored, which holds or "
                       "is a configured run path (outcome_41)")
          and lcd_read.rescore_apart([{"job": "12720040", "method": "rescore", "out": held + "/rescored"}], C, held)
          is None)

    print("the submission record, GPU types and constraints")
    rec = {"job": "12720001", "method": "look", "seed": 21, "part": "measure", "out": "/scratch/USER/evid/held/measure_21",
           "tres": "gres/gpu:a100:1", "features": "a100@80g", "sbatch": line80, "script_sha256": "c" * 64,
           "recorded": "2026-12-20T09:00:00-05:00"}
    check("sacct", "a record line: accepted", list(lcd_read.submissions([rec], "x")) == ["12720001"])
    nosha = {k: v for k, v in rec.items() if k != "script_sha256"}
    check("sacct", "draft 9 (round 6 C's M1): a record without script_sha256 is refused in a reading and accepted in a "
          "rehearsal (draft 8's lcd_submit.py did not record it); a script_sha256 that is not a SHA-256 is refused",
          raises(lambda: lcd_read.submissions([nosha], "x"), words="no script_sha256")
          and list(lcd_read.submissions([{**nosha, "seed": 959}], "x", rehearsal=True)) == ["12720001"]
          and raises(lambda: lcd_read.submissions([{**rec, "script_sha256": "C" * 64}], "x"), words="no script_sha256"))
    bare = {k: v for k, v in rec.items() if k != "features"}
    check("sacct", "a record without features (draft 7's lcd_submit.py): refused in a reading, accepted in a rehearsal",
          raises(lambda: lcd_read.submissions([bare], "x"), words="no Features")
          and list(lcd_read.submissions([{**bare, "seed": 959}], "x", rehearsal=True)) == ["12720001"])
    check("sacct", "seed 24 for the look: refused", raises(lambda: lcd_read.submissions([{**rec, "seed": 24}], "x"),
                                                           words="seed or part not in section 3"))
    check("sacct", "the rehearsal's seed 901: accepted with rehearsal=True only; 1000 refused there",
          list(lcd_read.submissions([{**rec, "seed": 901}], "x", rehearsal=True)) == ["12720001"]
          and raises(lambda: lcd_read.submissions([{**rec, "seed": 901}], "x"))
          and raises(lambda: lcd_read.submissions([{**rec, "seed": 1000}], "x", rehearsal=True),
                     words="seed not a rehearsal seed (900 to 999)"))
    resc = {**rec, "job": "12720040", "method": "rescore", "seed": None, "part": "run", "out": "rescored", "tres": "",
            "features": ""}
    check("sacct", "a rescoring record (seed null, part run, tres and features ''): accepted, in a reading and (draft 9, "
          "which rehearses rescoring; FACTS9.md section 4) in a rehearsal; with a seed, refused",
          list(lcd_read.submissions([resc], "x")) == ["12720040"]
          and list(lcd_read.submissions([resc], "x", rehearsal=True)) == ["12720040"]
          and raises(lambda: lcd_read.submissions([{**resc, "seed": 41}], "x"),
                     words="rescore takes no seed and part run"))
    hrec = {**resc, "job": "12720041", "method": "hashes", "out": "hashes_after"}
    check("sacct", "draft 10 (FACTS10.md section 3): a hashes record (seed null, part run): accepted in a reading and a "
          "rehearsal; with a seed or part step, refused",
          list(lcd_read.submissions([hrec], "x")) == ["12720041"]
          and list(lcd_read.submissions([hrec], "x", rehearsal=True)) == ["12720041"]
          and raises(lambda: lcd_read.submissions([{**hrec, "seed": 41}], "x"), words="hashes takes no seed and part run")
          and raises(lambda: lcd_read.submissions([{**hrec, "part": "step"}], "x"),
                     words="hashes takes no seed and part run"))
    check("sacct", "a hand entry with a reason: accepted; with an empty reason: refused",
          list(lcd_read.submissions([{**rec, "hand": "sbatch timed out"}], "x")) == ["12720001"]
          and raises(lambda: lcd_read.submissions([{**rec, "hand": " "}], "x"), words="hand is not a reason"))
    check("sacct", "a job id that is not a number: refused",
          raises(lambda: lcd_read.submissions([{**rec, "job": "outcome-42-run"}], "x"), words="no numeric job id"))
    check("sacct", "a job id twice: refused, 'job id 12720001 repeats'",
          raises(lambda: lcd_read.submissions([rec, rec], "x"), words="job id 12720001 repeats"))
    check("sacct", "gpu_type: gres/gpu:a100:1 -> a100; draft 9 (round 6 C's N2): gres/gpu:h200:2 -> '' (not exactly "
          "one GPU); gres/gpu:1 and '' -> ''",
          (lcd_read.gpu_type("gres/gpu:a100:1"), lcd_read.gpu_type("gres/gpu:h200:2"), lcd_read.gpu_type("gres/gpu:1"),
           lcd_read.gpu_type("")) == ("a100", "", "", ""))
    C_ = lcd_read.constraint_of
    check("sacct", "constraint_of (FACTS8.md section 2): --constraint=X, --constraint X, -C X and -CX give X; none, or "
          "two, give ''",
          (C_(line80), C_("sbatch --constraint a100@80g x"), C_("sbatch -C a100@80g x"), C_("sbatch -Ca100@80g x"),
           C_("sbatch -c 8 x"), C_("sbatch --constraint=a100@80g -C a100@40g x"))
          == ("a100@80g", "a100@80g", "a100@80g", "a100@80g", "", ""))

    print("draft 9: each held-out job bound to its locked script and code folder (round 6 C's M1); Features against the "
          "constraint (K's M2); no requeue of a pre-lock job after the lock (K's M3); draft 10: one user (C's nit)")
    W9 = "/scratch/someone.x/evid/code/math-92c4a57"
    rows9 = lcd_read.sacct_rows(
        ms.SACCT_HEADER + "\n12720070|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|2026-12-20T09:00:00|"
        f"2026-12-20T09:20:00|00:20:00|cpu=16|{W9}|d1028|0:0|02:00:00\n", "x")
    rec9 = {**rec, "job": "12720070", "script_sha256": "a" * 64, "recorded": "2026-12-20T09:00:20-05:00"}
    bind = {"scripts": {"look_measure": "a" * 64}, "code_dir": "/scratch/USER/evid/code/math-92c4a57"}
    j9, _ = lcd_read.held_jobs({"12720070": rec9}, rows9, lock, set(), bind=bind)
    check("sacct", "the locked script's SHA-256 and the locked code folder (the user's name read as USER): accepted; "
          "the entry carries node d1028, the WorkDir and Features a100@80g",
          len(j9) == 1 and j9[0]["node"] == "d1028" and j9[0]["workdir"] == W9 and j9[0]["features"] == "a100@80g"
          and j9[0]["start"].isoformat() == "2026-12-20T09:00:00-05:00")
    check("sacct", "a script whose SHA-256 is not the locked jobs/look_measure.sbatch's: refused",
          raises(lambda: lcd_read.held_jobs({"12720070": rec9}, rows9, lock, set(),
                                            bind={**bind, "scripts": {"look_measure": "b" * 64}}),
                 words=f"held-out job 12720070 ran a script whose SHA-256 ({'a' * 64}) is not the locked "
                       f"jobs/look_measure.sbatch's ({'b' * 64}) (section 7.4)"))
    check("sacct", "run in another code folder than the locked one: refused",
          raises(lambda: lcd_read.held_jobs({"12720070": rec9}, rows9, lock, set(),
                                            bind={**bind, "code_dir": "/scratch/USER/evid/code/math-30d4394"}),
                 words=f"held-out job 12720070 ran in {W9}, not in the locked code folder "
                       "/scratch/USER/evid/code/math-30d4394 (section 7.4)"))
    same_user = {**rec9, "out": "/scratch/someone.x/evid/held/measure_21"}
    two_users = {**rec9, "out": "/scratch/other.y/evid/held/measure_21"}
    check("sacct", "draft 10 (round 7 C's nit): an output path and a WorkDir under one user (someone.x): accepted; an "
          "output path under other.y with that WorkDir: refused, naming both",
          len(lcd_read.held_jobs({"12720070": same_user}, rows9, lock, set(), bind=bind)[0]) == 1
          and raises(lambda: lcd_read.held_jobs({"12720070": two_users}, rows9, lock, set(), bind=bind),
                     words="the recorded output paths and WorkDirs name more than one user under /scratch (other.y, "
                           "someone.x): every held-out job is this user's (section 7.4)"))
    pend = {"scripts": {}, "code_dir": "PENDING"}
    home = lcd_read.sacct_rows(
        ms.SACCT_HEADER + "\n12720070|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|2026-12-20T09:00:00|"
        "2026-12-20T09:20:00|00:20:00|cpu=16|/home/someone.x/code|d1028|0:0|02:00:00\n", "x")
    check("sacct", "while SCRIPTS and CODE_DIR are PENDING (a rehearsal): the form only; a SHA-256 and a code folder "
          "pass; no script_sha256, or a WorkDir outside /scratch/<user>/evid/code/, refused",
          len(lcd_read.held_jobs({"12720070": rec9}, rows9, lock, set(), bind=pend)[0]) == 1
          and raises(lambda: lcd_read.held_jobs({"12720070": {k: v for k, v in rec9.items() if k != "script_sha256"}},
                                                rows9, lock, set(), bind=pend), words="has no script_sha256")
          and raises(lambda: lcd_read.held_jobs({"12720070": rec9}, home, lock, set(), bind=pend),
                     words="held-out job 12720070 ran in /home/someone.x/code, which is not a code folder"))
    check("sacct", "Features a100@40g with the sbatch line's a100@80g: the record contradicts itself, refused (with or "
          "without bind)",
          raises(lambda: lcd_read.held_jobs({"12720070": {**rec9, "features": "a100@40g"}}, rows9, lock, set()),
                 words="held-out job 12720070's record contradicts itself: Features a100@40g (scontrol's echo of the "
                       "constraint asked for) but its sbatch line's constraint is a100@80g (section 6)"))
    rq_lock = lcd_read.sacct_rows("\n".join(
        [ms.SACCT_HEADER] + ms.sacct_lines("12714432", "evidence-lcd-train", "COMPLETED", "2026-12-18T18:13:20-05:00",
                                           118.0)
        + ms.sacct_lines("12714432", "evidence-lcd-train", "COMPLETED", "2026-12-20T07:00:00-05:00", 118.0)) + "\n", "x")
    check("sacct", "a job of jobs_prelock.json run again after the lock (sacct -D's second row, 12-20 07:00): refused, "
          "a requeue after the lock",
          raises(lambda: lcd_read.held_jobs({}, rq_lock, lock, {"12714432"}),
                 words="job 12714432 (evidence-lcd-train) of jobs_prelock.json has a run submitted or started at or "
                       "after the lock (COMPLETED, submitted 2026-12-20T07:00:00-05:00, started "
                       "2026-12-20T07:00:00-05:00): a requeue after the lock, not in the submission record (section 6)"))
    pend_start = lcd_read.sacct_rows(
        ms.SACCT_HEADER + "\n12722600|evidence-lcd-x|COMPLETED|2026-12-19T11:00:00|2026-12-19T12:30:00|"
        f"2026-12-19T12:40:00|00:10:00|cpu=16|{W}|d1028|0:0|08:00:00\n", "x")
    check("sacct", "a job submitted before the lock (11:00) that started after it (12:30): refused likewise; its first "
          "run alone, before the lock, accepted",
          raises(lambda: lcd_read.held_jobs({}, pend_start, lock, {"12722600"}),
                 words="job 12722600 (evidence-lcd-x) of jobs_prelock.json has a run submitted or started at or after "
                       "the lock (COMPLETED, submitted 2026-12-19T11:00:00-05:00, started 2026-12-19T12:30:00-05:00)")
          and lcd_read.held_jobs({}, lcd_read.sacct_rows("\n".join(
              [ms.SACCT_HEADER] + ms.sacct_lines("12714432", "evidence-lcd-train", "COMPLETED",
                                                 "2026-12-18T18:13:20-05:00", 118.0)) + "\n", "x"),
              lock, {"12714432"}) == ([], []))

    print("parts continued across their time limits (FACTS9.md section 3; draft 10: per-part limits, FACTS10.md section "
          "4; one job a part at a time and every job's path, round 7 C's MF3 and K's must-fix)")

    def part(job, state, minutes, t, limit=480.0, out="llama_44", ended=True):
        t0 = at(t)
        return {"job": job, "method": "llama", "seed": 44, "part": "run", "out": out, "state": state,
                "minutes": minutes, "_t": t0, "start": t0,
                "end": t0 + datetime.timedelta(minutes=minutes) if ended else None, "timelimit": limit}
    L480 = lcd_read.limit_of("llama_run")
    check("sacct", "limit_of: look_measure [120.0] (02:00:00), with the rehearsal [120.0, 10.0]; rescore_run with the "
          "rehearsal [1440.0] (REH_TIME is a GPU part's only); outcome_run [300.0]; refshift_step [60.0]; llama_run "
          "[480.0]",
          lcd_read.limit_of("look_measure") == [120.0] and lcd_read.limit_of("look_measure", True) == [120.0, 10.0]
          and lcd_read.limit_of("rescore_run", True) == [1440.0] and lcd_read.limit_of("outcome_run") == [300.0]
          and lcd_read.limit_of("refshift_step") == [60.0] and L480 == [480.0])
    tm = {"state": "TIMEOUT", "timelimit": 480.0}
    check("sacct", "continued(): TIMEOUT 479.0 under Timelimit 480 yes (the limit less a minute); 478.5 no; FAILED 480 "
          "no; TIMEOUT 480 under a lowered Timelimit of 100 no; TIMEOUT 600 under 600 (a limit no part has) no; no "
          "Timelimit no",
          lcd_read.continued({**tm, "minutes": 479.0}, L480)
          and not lcd_read.continued({**tm, "minutes": 478.5}, L480)
          and not lcd_read.continued({**tm, "state": "FAILED", "minutes": 480.0}, L480)
          and not lcd_read.continued({**tm, "minutes": 480.0, "timelimit": 100.0}, L480)
          and not lcd_read.continued({**tm, "minutes": 600.0, "timelimit": 600.0}, L480)
          and not lcd_read.continued({**tm, "minutes": 480.0, "timelimit": None}, L480))
    check("sacct", "draft 10 (FACTS10.md section 5): the rehearsal's TIMEOUT of 10.0 minutes under Timelimit 10 is a "
          "continuation with limit_of('whole_run', True) = [480.0, 10.0], not with [480.0]",
          lcd_read.limit_of("whole_run", True) == [480.0, 10.0]
          and lcd_read.continued({**tm, "minutes": 10.0, "timelimit": 10.0}, lcd_read.limit_of("whole_run", True))
          and not lcd_read.continued({**tm, "minutes": 10.0, "timelimit": 10.0}, lcd_read.limit_of("whole_run")))
    chain = [part("1", "TIMEOUT", 480.0, "2026-12-19T19:00:00-05:00"),
             part("2", "TIMEOUT", 480.0, "2026-12-20T03:00:00-05:00"),
             part("3", "COMPLETED", 300.0, "2026-12-20T11:00:00-05:00")]
    jb, why = lcd_read.run_jobs(chain, "llama", 44, {"run": "llama_44"})
    check("sacct", "two TIMEOUTs of 480 minutes end to end (19:00-03:00, 03:00-11:00), then the completed job at 11:00: "
          "continuations, accepted; the completed job is the part's", jb is not None and why is None
          and jb["run"]["job"] == "3")
    cut = [part(str(k), "TIMEOUT", 100.0, f"2026-12-19T{h}:00:00-05:00", limit=100.0) for k, h in ((1, 13), (2, 15),
                                                                                               (3, 17))]
    jb, why = lcd_read.run_jobs(cut + [chain[-1]], "llama", 44, {"run": "llama_44"})
    check("sacct", "three TIMEOUTs of 100 minutes under a lowered Timelimit of 100, then the completed job: 4 jobs that "
          "are not continuations, refused",
          jb is None and why == "4 jobs for its run that are not continuations (the first and two reruns are allowed; "
                                "a TIMEOUT at the part's time limit is a continuation)")
    jb, why = lcd_read.run_jobs(cut[:2] + [chain[-1]], "llama", 44, {"run": "llama_44"})
    check("sacct", "two of them and the completed job: 3 attempts, accepted", jb is not None and why is None)
    jb, why = lcd_read.run_jobs([part("1", "COMPLETED", 500.0, "2026-12-19T13:00:00-05:00", limit=600.0)], "llama",
                                44, {"run": "llama_44"})
    check("sacct", "draft 11 (round 8 K's must-fix): a COMPLETED job whose Timelimit was raised to 600 above the part's "
          "480: refused", jb is None and "a Timelimit of 600 minutes, above its part's limit of 480" in why)
    jb, why = lcd_read.run_jobs([part("1", "COMPLETED", 300.0, "2026-12-19T13:00:00-05:00", limit=None)], "llama",
                                44, {"run": "llama_44"})
    check("sacct", "draft 11: a job with no Timelimit in the export: refused", jb is None
          and "no Timelimit in the export" in why)
    odd = [part("1", "NODE_FAIL", 3.0, "2026-12-19T13:00:00-05:00"), part("2", "PREEMPTED", 30.0,
                                                                         "2026-12-19T14:00:00-05:00"),
           part("3", "FAILED", 5.0, "2026-12-19T15:00:00-05:00"), chain[-1]]
    jb, why = lcd_read.run_jobs(odd, "llama", 44, {"run": "llama_44"})
    check("sacct", "NODE_FAIL, PREEMPTED and FAILED count as attempts: with the completed job, 4, refused",
          jb is None and why.startswith("4 jobs for its run that are not continuations"))
    seven = [part(str(k), "TIMEOUT", 480.0, f"2026-12-{19 + k // 3}T{(k % 3) * 8:02d}:30:00-05:00")
             for k in range(1, 7)] + [part("7", "COMPLETED", 300.0, "2026-12-22T09:00:00-05:00")]
    jb, why = lcd_read.run_jobs(seven, "llama", 44, {"run": "llama_44"})
    check("sacct", "six TIMEOUTs of 480 minutes end to end from 12-19 08:30 and the completed job: 7 jobs, more than the "
          "6 a part may use, refused",
          jb is None and why == "7 jobs for its run (at most 6 in all, continuations included)")
    jb, why = lcd_read.run_jobs(chain[:1] + chain[2:] + [part("4", "TIMEOUT", 480.0, "2026-12-20T20:00:00-05:00")],
                                "llama", 44, {"run": "llama_44"})
    check("sacct", "a TIMEOUT after the completed job: refused, as any job after it",
          jb is None and why == "a job for its run was submitted after its completed job 3")
    two = [part("1", "FAILED", 60.0, "2026-12-20T08:30:00-05:00"), part("2", "COMPLETED", 300.0,
                                                                       "2026-12-20T09:00:00-05:00")]
    jb, why = lcd_read.run_jobs(two, "llama", 44, {"run": "llama_44"})
    check("sacct", "draft 10 (round 7 C's MF3): a FAILED job 08:30-09:30 and the completed one from 09:00 ran at once: "
          "refused",
          jb is None and why == "its run jobs 1 and 2 ran at once (2 started 2026-12-20T09:00:00-05:00, before 1 ended "
                                "2026-12-20T09:30:00-05:00): one job a part at a time (section 6)")
    jb, why = lcd_read.run_jobs([part("1", "FAILED", 60.0, "2026-12-20T08:00:00-05:00"), two[1]], "llama", 44,
                                {"run": "llama_44"})
    check("sacct", "a FAILED job ending at 09:00 exactly and the completed one from 09:00 (touching): accepted",
          jb is not None and why is None)
    jb, why = lcd_read.run_jobs([part("1", "RUNNING", 10.0, "2026-12-20T08:00:00-05:00", ended=False), two[1]],
                                "llama", 44, {"run": "llama_44"})
    check("sacct", "a job started at 08:00 with no End (still running) and the completed one: refused",
          jb is None and why == "its run jobs 1 and 2 ran at once (2 started 2026-12-20T09:00:00-05:00, before 1 "
                                "ended): one job a part at a time (section 6)")
    jb, why = lcd_read.run_jobs([part("1", "TIMEOUT", 480.0, "2026-12-19T19:00:00-05:00", out="llama_44.other"),
                                 part("2", "COMPLETED", 300.0, "2026-12-20T03:00:00-05:00")], "llama", 44,
                                {"run": "llama_44"})
    check("sacct", "draft 10 (round 7 K's must-fix): a continuation given another path, its completed job the right "
          "one: refused",
          jb is None and why == "its run job 1 (TIMEOUT, before the completed one) was given llama_44.other, not "
                                "llama_44: every job of a part writes its one path (section 6)")
    jb, why = lcd_read.run_jobs([part("1", "FAILED", 30.0, "2026-12-20T07:00:00-05:00", out="llama_44.other"), two[1]],
                                "llama", 44, {"run": "llama_44"})
    check("sacct", "a failed attempt given another path: refused likewise",
          jb is None and why.startswith("its run job 1 (FAILED, before the completed one) was given llama_44.other"))

    print("the full content hashes (draft 10; FACTS10.md section 3): hashes.txt and the two jobs")
    txt = ms.hashes_bytes(ms.SYN_HASHES).decode()
    H_ = lcd_read.hashes_text
    lines_h = txt.splitlines()
    check("sacct", "hashes.txt: six lines '<name> <SHA-256>' in HASHES' order: read",
          H_(txt, "h") == dict(ms.SYN_HASHES))
    check("sacct", "two lines swapped, or a seventh line: refused, 'its lines are not environment, qwen, llama, code, "
          "qwen_listing, llama_listing, in that order'",
          raises(lambda: H_("\n".join([lines_h[1], lines_h[0]] + lines_h[2:]) + "\n", "h"),
                 words="its lines are not environment, qwen, llama, code, qwen_listing, llama_listing, in that order")
          and raises(lambda: H_(txt + "extra " + "a" * 64 + "\n", "h"), words="in that order"))
    check("sacct", "an upper-case digest: refused, 'line 1: not a name and a SHA-256'",
          raises(lambda: H_(txt.replace(ms.SYN_HASHES["environment"], ms.SYN_HASHES["environment"].upper()), "h"),
                 words="h, line 1: not a name and a SHA-256"))
    hsha = lcd_read.sha(txt.encode())
    files = {"hb/hashes.txt": txt, "ha/hashes.txt": txt, "hb/written_by_1.sha256": f"{hsha}  hashes.txt\n",
             "ha/written_by_3.sha256": f"{hsha}  hashes.txt\n"}
    MANh = {"hb/hashes.txt": hsha, "ha/hashes.txt": hsha}
    Ch = {"hashes": {"before": "hb/hashes.txt", "after": "ha/hashes.txt"}}
    Kh = {"hashes": dict(ms.SYN_HASHES)}

    def hj_(job, method, out, sub, end):
        return {"job": job, "method": method, "out": out, "state": "COMPLETED", "_t": at(sub), "start": at(sub),
                "end": None if end is None else at(end), "timelimit": 1440.0}
    hb = hj_("1", "hashes", "hb", "2026-12-20T07:00:00-05:00", "2026-12-20T07:06:00-05:00")
    run2 = hj_("2", "outcome", "outcome_41", "2026-12-20T09:00:00-05:00", "2026-12-20T11:00:00-05:00")
    ha = hj_("3", "hashes", "ha", "2026-12-20T11:30:00-05:00", "2026-12-20T11:36:00-05:00")
    HC = lcd_read.hashes_check
    check("sacct", "hashes_check: before 07:00-07:06, a run 09:00-11:00, after from 11:30, both files the locked values "
          "and in their jobs' lists: no void", HC([hb, run2, ha], Ch, Kh, files.get, MANh, "/r") == [])
    check("sacct", "the after job submitted at 10:30, before the run ended at 11:00: void",
          HC([hb, run2, {**ha, "_t": at("2026-12-20T10:30:00-05:00")}], Ch, Kh, files.get, MANh, "/r")
          == ["the full content hashes after the runs (ha/hashes.txt; section 7.4): job 3 was submitted "
              "2026-12-20T10:30:00-05:00, before every other held-out job had ended (the last ended "
              "2026-12-20T11:00:00-05:00)"])
    check("sacct", "a run job with no End: the after job cannot follow it: void, '(one has no End)'",
          HC([hb, {**run2, "end": None}, ha], Ch, Kh, files.get, MANh, "/r")
          == ["the full content hashes after the runs (ha/hashes.txt; section 7.4): job 3 was submitted "
              "2026-12-20T11:30:00-05:00, before every other held-out job had ended (one has no End)"])
    check("sacct", "draft 11 (round 9 K): the after job under a raised Timelimit of 2,000 minutes (the part's 1,440): "
          "void", HC([hb, run2, {**ha, "timelimit": 2000.0}], Ch, Kh, files.get, MANh, "/r")
          == ["the full content hashes after the runs (ha/hashes.txt; section 7.4): job 3 (COMPLETED) has a Timelimit "
              "of 2000 minutes, above its part's limit of 1440 (section 6): a job's limit may be lowered (it is then "
              "an attempt), never raised"])
    check("sacct", "no before job: void, 'its jobs are not one COMPLETED job, the last of at most 3 (none recorded)'",
          HC([run2, ha], Ch, Kh, files.get, MANh, "/r")
          == ["the full content hashes before the runs (hb/hashes.txt; section 7.4): its jobs are not one COMPLETED "
              "job, the last of at most 3 (none recorded)"])

    print("the rescoring report counted only under its conditions (draft 10; round 7 C's S3, K's should-fix)")
    agr = {"replies": 10, "agree": 9, "not_done": [], "made_with": {"problems": "p" * 64, "lcd_rescore": "e" * 64,
                                                                     "numeric": "n" * 64}}
    asha = "a" * 64
    rfiles = {"rescored/rescore_agreement.json": agr, "rescored/written_by_12720040.sha256":
              f"{asha}  rescore_agreement.json\n"}
    MANr = {"rescored/rescore_agreement.json": asha}
    Cr = {"rescore": "rescored/rescore_agreement.json"}
    Kr = {"rescore_sha": "e" * 64}
    rrun = hj_("2", "outcome", "outcome_41", "2026-12-20T09:00:00-05:00", "2026-12-20T11:00:00-05:00")
    rj = {**hj_("12720040", "rescore", "rescored", "2026-12-20T12:00:00-05:00", "2026-12-20T12:30:00-05:00")}
    RN = lcd_read.rescore_notes
    check("sacct", "one COMPLETED rescoring job from 12:00, after the run's end at 11:00, its file in its folder and "
          "list, made by RESCORE_SHA's lcd_rescore.py: counted ([])",
          RN([rrun, rj], Cr, Kr, "/r", rfiles.get, MANr) == [])
    check("sacct", "started at 10:00, before the run ended: 'job 12720040 started before run job 2 ended'",
          RN([rrun, {**rj, "start": at("2026-12-20T10:00:00-05:00")}], Cr, Kr, "/r", rfiles.get, MANr)
          == ["job 12720040 started before run job 2 ended"])
    other = {**rfiles, "rescored/rescore_agreement.json": {**agr, "made_with": {**agr["made_with"],
                                                                                 "lcd_rescore": "f" * 64}}}
    check("sacct", "made by another lcd_rescore.py (f...f, RESCORE_SHA e...e): not counted, naming both",
          RN([rrun, rj], Cr, Kr, "/r", other.get, MANr)
          == [f"made by an lcd_rescore.py whose SHA-256 ({'f' * 64}) is not RESCORE_SHA ({'e' * 64})"])
    check("sacct", "draft 11 (round 9 K): the rescoring job with no Timelimit in the export: not counted",
          RN([rrun, {**rj, "timelimit": None}], Cr, Kr, "/r", rfiles.get, MANr)
          == ["job 12720040 (COMPLETED) has no Timelimit in the export, above its part's limit of 1440 (section 6): "
              "a job's limit may be lowered (it is then an attempt), never raised"])
    check("sacct", "a COMPLETED rescoring job followed by a FAILED one: 'its jobs are not one COMPLETED job, the last'",
          RN([rrun, {**rj, "job": "1"}, {**rj, "job": "2", "state": "FAILED", "_t": at("2026-12-20T13:00:00-05:00")}],
             Cr, Kr, "/r", rfiles.get, MANr)
          == ["its jobs are not one COMPLETED job, the last: 1 COMPLETED, 2 FAILED"])


def t_draft12():
    print("draft 12 (the final check): the manifest's commit on the command line (M1); a completed run left out of the "
          "manifest (M2); a completed part never submitted again (M3)")
    # M1: the real path, git on and constants not replaced, on a synthetic set in a git repository
    d = tempfile.mkdtemp(prefix="lcd_m1_")
    s = ms.write_set(d, N_POS, N_NEG, {"look": PERFECT})
    cfgp = s["config"]
    C = json.load(open(cfgp)); C["manifest_commit"] = "command line"
    with open(cfgp, "w") as f:
        json.dump(C, f)
    mp = os.path.join(d, C["manifest"])
    M = json.load(open(mp)); M["files"][os.path.basename(cfgp)] = lcd_read.sha(open(cfgp, "rb").read())
    with open(mp, "w") as f:
        json.dump(M, f, indent=1)
    def g(*a):
        return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                              capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "set")
    head = g("rev-parse", "HEAD")
    K = lcd_read.constants(); K.update(s["consts"]); K["test"] = False

    def rd(commit):
        try:
            text, res, code = lcd_read.read(cfgp, K, True, commit)
            return res.get("status"), text
        except lcd_read.Refuse as e:
            return "refused", str(e)
    st, text = rd(head)
    check("draft12", "M1: git on, the config's manifest_commit \"command line\" and the commit as the second argument: "
          "the manifest matches its committed copy and the set is read (the path no earlier case ran)",
          st == "read" and "identical to its copy at commit " + head in text)
    st2, why2 = rd(None)
    st3, why3 = rd("0" * 40)
    st4, why4 = rd(head[:12])
    check("draft12", "M1: no commit, a commit that does not hold the manifest, or a short id: refused",
          st2 == "refused" and "must follow the config on the command line" in why2
          and st3 == "refused" and st4 == "refused" and "full 40-character id" in why4)
    C["manifest_commit"] = head
    with open(cfgp, "w") as f:
        json.dump(C, f)
    st5, why5 = rd(head)
    check("draft12", "M1: a commit id written into the config itself: refused (the config is in the manifest)",
          st5 == "refused" and 'must be "command line"' in why5)
    # M2
    text, res, code, s = case("left_out", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("left_out", "llama", 44)])
    check("draft12", "M2: Llama 44's jobs COMPLETED but its files left out of the manifest: an integrity void naming it "
          "(not 'failed or unfinished'), exit 1",
          res["status"] == "void" and code == 1 and "llama seed 44: every part has its one COMPLETED job" in res["void"]
          and "failed or unfinished" not in text)
    text, res, code, s = case("absent_still_failed", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("absent", "llama", 44)])
    check("draft12", "M2: a run whose job FAILED and whose files are absent stays a failed run, read, not a void",
          res["status"] == "read" and "llama" in res["failed"] and 44 in res["failed"]["llama"])
    # M3
    d = tempfile.mkdtemp(prefix="lcd_m3_")
    run_dir = os.path.join(d, "outcome_41"); os.makedirs(run_dir)
    step = os.path.join(d, "look_21.json")
    empty = (lcd_submit.completed_lists(run_dir, "run"), lcd_submit.completed_lists(step, "step"))
    open(os.path.join(run_dir, "written_by_12720100.sha256"), "w").close()
    open(step + ".written_by_12720101.sha256", "w").close()
    check("draft12", "M3: completed_lists finds a run's written_by list in its folder and a step's beside its file; none "
          "before", empty == ([], []) and lcd_submit.completed_lists(run_dir, "run")
          == [os.path.join(run_dir, "written_by_12720100.sha256")]
          and lcd_submit.completed_lists(step, "step") == [step + ".written_by_12720101.sha256"])
    sp = [step + "/", step.replace("/look_21.json", "//./look_21.json"), run_dir + "/", run_dir + "/."]
    check("draft12", "M3 (round 10 K): other spellings of the same output (a trailing slash, '//', '/./') find the same "
          "lists", [lcd_submit.completed_lists(x, pt) for x, pt in zip(sp, ("step", "step", "run", "run"))]
          == [[step + ".written_by_12720101.sha256"]] * 2 + [[os.path.join(run_dir, "written_by_12720100.sha256")]] * 2)
    odd = os.path.join(d, "look_[2]1.json")
    open(odd + ".written_by_12720102.sha256", "w").close()
    check("draft12", "M3 (round 10 K): the path is taken literally (glob characters in it match only themselves)",
          lcd_submit.completed_lists(odd, "step") == [odd + ".written_by_12720102.sha256"]
          and lcd_submit.completed_lists(os.path.join(d, "look_21.json"), "step") == [step + ".written_by_12720101.sha256"])

    # S4: the watcher, committed with the lock
    import lcd_watch
    d = tempfile.mkdtemp(prefix="lcd_watch_")
    runs = {"outcome_41": ("outcome", 41, "run", "12720201", "outcome"),
            "measure_21": ("look", 21, "measure", "12720202", "measure"),
            "outcome_42": ("outcome", 42, "run", "12720203", "outcome")}
    rec = os.path.join(d, "submissions.jsonl")
    with open(rec, "w") as f:
        for name, (m, sd, part, job, kind) in runs.items():
            os.makedirs(os.path.join(d, name))
            f.write(json.dumps({"job": job, "method": m, "seed": sd, "part": part, "out": os.path.join(d, name)}) + "\n")
        f.write(json.dumps({"job": "12720204", "method": "look", "seed": 21, "part": "step",
                            "out": os.path.join(d, "look_21.json")}) + "\n")
    def as_written(spec):  # config.json in numeric.py's key names
        return {lcd_c.CFG[k]: v for k, v in spec.items()}
    with open(os.path.join(d, "outcome_41", "config.json"), "w") as f:
        json.dump(as_written(lcd_read.run_spec("outcome", 41, 100)), f)
    with open(os.path.join(d, "outcome_41", "steps.jsonl"), "w") as f:
        f.write("{}\n" * 7)
    with open(os.path.join(d, "outcome_42", "config.json"), "w") as f:
        json.dump(as_written({**lcd_read.run_spec("outcome", 42, 100), "lr": 1e-4}), f)
    for name in ("evals", "samples"):
        os.makedirs(os.path.join(d, "outcome_41", name))
    opened = []
    real_open = builtins.open

    def spy(file, *a, **kw):
        opened.append(str(file))
        return real_open(file, *a, **kw)
    calls = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        if cmd[0] == "squeue":
            return types.SimpleNamespace(returncode=0, stdout="12720201 RUNNING 1:02:03\n12720203 RUNNING 0:10:00\n",
                                         stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    builtins.open = spy
    try:
        lines = lcd_watch.watch(rec, 100, cancel=True, run=run)
    finally:
        builtins.open = real_open
    check("draft12", "S4: the watcher prints each job's state, a run's update count and its config check; it cancels "
          "only the running job whose config differs (outcome 42, lr) and opens no evaluation, sample or scores file",
          lines[0] == "outcome 41 run job 12720201: RUNNING 1:02:03; 7 updates; config ok"
          and lines[1] == "look 21 measure job 12720202: left the queue -; config not yet written"
          and lines[2] == "outcome 42 run job 12720203: RUNNING 0:10:00; config differs in lr; cancelled" and lines[3] == "look 21 step job 12720204: left the queue -"
          and [c for c in calls if c[0] == "scancel"] == [["scancel", "12720203"]]
          and not any(("evals" in o or "samples" in o or o.endswith("look_21.json")) for o in opened))
    log = os.path.join(d, "x.out")
    code = os.path.join(d, "code")
    os.makedirs(os.path.join(code, "src"))
    open(os.path.join(code, "src", "numeric.py"), "w").close()
    with open(log, "w") as f:
        f.write("loading model\nstep 25 probes solved 0.060\nat 1: share right 0.0312\nfrom 0: never right .412\n"
                f'Traceback (most recent call last):\n  File "{code}/src/numeric.py", line 364, in train\n'
                '    print(f"evaluation at 50 gave {metric:.2f}")\nValueError: eval at 50 gave 1.0\n'
                "RuntimeError: eval at 50 gave 0.91\nKeyboardInterrupt\nupdate 16 done\n"
                "evaluation: 12 of 20 held-out replies succeeded\neval at 50 gave 0.91\n"
                "slurmstepd: error: *** JOB 1 ON d1029 CANCELLED AT 2026-12-20T01:00:00 DUE TO TIME LIMIT ***\n"
                "slurmstepd: error: *** JOB 1 CANCELLED AT 0.91 ***\nsrun: error: d1029: task 0: Exited with exit code 1\n"
                "srun: 0.91\nKilled\n"
                "slurmstepd: error: Detected 1 oom_kill event in StepId=1.batch eval at 50 gave 0.91\n"
                '  File "/tmp/eval at 50 gave 0.91.py", line 50, in run\n  File "/tmp/passed.py", line 50, in solved\n'
                f'  File "{code}/src/passed.py", line 7, in solved\nEvaluationPassedError: result\n'
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB\n")
    shown = lcd_watch.clean_log(log, [code])
    out_f = "  File [outside the code and environment], line "
    check("draft12", "S4 (rounds 10 to 13 K): --log copies no word from the log: each recognized error line becomes "
          "fixed text, a File line only as a path that exists under the code folder or the environment and its line "
          "number, an exception only by a built-in or torch out-of-memory type; every other line is dropped (round "
          "10's to 13's leaking lines: printed values, an OOM suffix, File paths and function names carrying words, "
          "an invented exception type)",
          shown == ["Traceback (most recent call last):", "  File src/numeric.py, line 364",
                    "ValueError: [message withheld]", "RuntimeError: [message withheld]", "KeyboardInterrupt",
                    "scheduler: cancelled (time limit)", "scheduler: cancelled", "srun: task exited with code 1",
                    "Killed", "scheduler: out-of-memory kill", out_f + "50", out_f + "50", out_f + "7",
                    "[exception type withheld]: [message withheld]", "torch.OutOfMemoryError: [message withheld]",
                    "[9 other line(s) dropped: only error lines are shown, as fixed text]"]
          and not any(v in x for x in shown[:-1] for v in ("0.91", "1.0", "12 of 20", ".2f", "passed", "solved",
                                                          "train", "eval", "Passed")))


def t_history():
    print("the submission record's committed history only appends (review B's should-fix; section 7.4)")
    A = lcd_read.append_only
    h = lcd_read.sha
    check("history", "two commits, the second appending, the last the file read: None",
          A([b"a\n", b"a\nb\n"], h(b"a\nb\n")) is None)
    check("history", "in no commit", A([], h(b"a\n")) == "it is in no commit")
    check("history", "the second of two commits rewrites the first line",
          A([b"a\n", b"c\nb\n"], h(b"c\nb\n")) == "commit 2 of 2 changes or removes what an earlier commit holds")
    check("history", "the second of three commits deletes it", A([b"a\n", None, b"a\n"], h(b"a\n"))
          == "commit 2 of 3 deletes it")
    check("history", "the file read is not the last committed version", A([b"a\n"], h(b"a\nb\n"))
          == "its last committed version is not the file read")
    print("lists of written files (round 5 A's S2)")
    check("history", "written_path: whole_71 run job 12720034 -> whole_71/written_by_12720034.sha256; random_31.json "
          "step job 12720019 -> random_31.json.written_by_12720019.sha256",
          lcd_read.written_path("whole_71", "12720034", "run") == "whole_71/written_by_12720034.sha256"
          and lcd_read.written_path("random_31.json", "12720019", "step") == "random_31.json.written_by_12720019.sha256")
    good = "a" * 64 + "  evals/0000.json\n" + "b" * 64 + " *config.json\n"
    check("history", "written_list reads sha256sum's text and binary markers",
          lcd_read.written_list(good, "x") == {"evals/0000.json": "a" * 64, "config.json": "b" * 64})
    check("history", "find's ./ prefix (draft 8's folder line) is normalized away: ./evals/0000.json -> evals/0000.json",
          lcd_read.written_list("a" * 64 + "  ./evals/0000.json\n", "x") == {"evals/0000.json": "a" * 64})
    check("history", "a line not in sha256sum's layout: refused",
          raises(lambda: lcd_read.written_list("abc  x\n", "x"), words="not sha256sum's layout"))
    check("history", "a path twice: refused",
          raises(lambda: lcd_read.written_list("a" * 64 + "  x\n" + "b" * 64 + "  x\n", "x"), words="listed twice"))

    print("record_history() and committed() against a real temporary git repository (round 6 K's should-fix)")
    if shutil.which("git") is None:
        print("  (report) git is absent here: the real-repository checks are not run")
        return
    d = tempfile.mkdtemp(prefix="lcd_git_")
    p = os.path.join(d, "submissions.jsonl")

    def g(*a):
        r = subprocess.run(["git", "-C", d, "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                            "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *a],
                           capture_output=True, timeout=60)
        return r.returncode, r.stdout.decode("ascii", "replace").strip()

    def commit(text, msg):
        if text is None:
            g("rm", "-q", "submissions.jsonl")
        else:
            with open(p, "w") as f:
                f.write(text)
            g("add", "submissions.jsonl")
        g("commit", "-q", "-m", msg)
        return g("rev-parse", "HEAD")[1]
    if g("init", "-q")[0] != 0:
        print("  (report) git init failed here: the real-repository checks are not run")
        return
    commit("a\n", "one")
    h2 = commit("a\nb\n", "two")
    check("history", "two commits, the second appending: record_history gives both versions, oldest first; "
          "append_only None; committed() gives the second",
          lcd_read.record_history(p, h2) == [b"a\n", b"a\nb\n"]
          and A(lcd_read.record_history(p, h2), h(b"a\nb\n")) is None and lcd_read.committed(p, h2) == b"a\nb\n")
    h3 = commit("c\nb\n", "three")
    check("history", "a third commit rewriting the first line: 'commit 3 of 3 changes or removes what an earlier "
          "commit holds'; the history up to the second commit is still clean",
          A(lcd_read.record_history(p, h3), h(b"c\nb\n")) == "commit 3 of 3 changes or removes what an earlier commit "
                                                             "holds"
          and A(lcd_read.record_history(p, h2), h(b"a\nb\n")) is None)
    h4 = commit(None, "four")
    check("history", "a fourth commit deleting it: its version is None, 'commit 4 of 4 deletes it'; committed() at it "
          "refuses, the file not in that commit",
          lcd_read.record_history(p, h4)[-1] is None
          and A(lcd_read.record_history(p, h4), h(b"c\nb\n")) == "commit 4 of 4 deletes it"
          and raises(lambda: lcd_read.committed(p, h4), exc=lcd_read.Refuse,
                     words="submissions.jsonl is not in commit " + h4))
    check("history", "a commit that does not exist: record_history and committed refuse",
          raises(lambda: lcd_read.record_history(p, "0" * 40), exc=lcd_read.Refuse, words="git cannot list the commits")
          and raises(lambda: lcd_read.committed(p, "0" * 40), exc=lcd_read.Refuse, words="is not in commit"))


SC_OUT = ("JobId=12720001 JobName=evidence-lcd-held\n   Features=a100@80g DelayBoot=00:00:00\n"
          "   TresPerNode=gres/gpu:a100:1 TresPerTask=cpu=16\n")


def sq_line(job, name="evidence-lcd-held", state="PENDING", wd=WD):
    """One line of squeue -h -o '%i|%j|%T|%Z'."""
    return f"{job}|{name}|{state}|{wd}"


def fake_runner(sb="12720001\n", sb_code=0, sc="ok", sq=(), sc_out=SC_OUT):
    """A stand-in for subprocess.run. sb: sbatch's output, or "timeout" (raises TimeoutExpired) or "oserror"; sc:
    "ok", "fail" (exit 1) or "timeout"; sq: what successive squeue calls print (a list of lines, or None for a
    failure; an empty queue once they run out). run.kws keeps each call's keyword arguments (sbatch's cwd, draft 9)."""
    calls, kws, sq = [], [], list(sq)

    def run(cmd, **kw):
        calls.append(list(cmd))
        kws.append(kw)
        if cmd[0] == "squeue":
            lines = sq.pop(0) if sq else []
            if lines is None:
                return types.SimpleNamespace(returncode=1, stdout="", stderr="squeue failed")
            return types.SimpleNamespace(returncode=0, stdout="".join(x + "\n" for x in lines), stderr="")
        if cmd[0] == "sbatch":
            if sb == "timeout":
                raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 120))
            if sb == "oserror":
                raise OSError("sbatch: not found")
            return types.SimpleNamespace(returncode=sb_code, stdout=sb, stderr="")
        if sc == "timeout":
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 120))
        if sc == "fail":
            return types.SimpleNamespace(returncode=1, stdout="", stderr="no job")
        return types.SimpleNamespace(returncode=0, stdout=sc_out, stderr="")
    run.kws = kws
    return run, calls


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


# The environment a submission sees in the tests (draft 9): the locked interpreter as PYTHON, nothing else of note.
ENV = {"PYTHON": lcd_read.PYTHON_PATH, "PATH": "/usr/bin"}
# lcd_read's SCRIPTS, CODE_DIR, REH_SCRIPTS and REH_CODE_DIR as they read before the lock (a key's PENDING)
UNLOCKED = {"scripts": {}, "code_dir": "PENDING", "reh_scripts": {}, "reh_code_dir": "PENDING"}


def submit(argv, run, now, cwd, env=None, locked=None):
    """lcd_submit.main with its error output captured, run from the code folder cwd with the environment env (ENV by
    default) and the locked values locked (UNLOCKED by default): (exit status, what it printed to stderr)."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = lcd_submit.main(argv, run=run, now=now, env=ENV if env is None else env, cwd=cwd,
                               locked=UNLOCKED if locked is None else locked)
    return code, err.getvalue()


def jobs_dir(scripts):
    """A temporary code folder whose jobs/ holds scripts: {file name: (body, last line)}, each after a header of the
    held-out scripts' #SBATCH lines."""
    root = tempfile.mkdtemp(prefix="lcd_submit_")
    os.makedirs(os.path.join(root, "jobs"))
    for name, (body, last) in scripts.items():
        with open(os.path.join(root, "jobs", name), "w") as f:
            f.write("#!/bin/bash\n#SBATCH -N 1 -n 1 -c 8 --mem=64G -o logs/%x-%j.out\n#SBATCH --gres=gpu:a100:1\n"
                    + body + last + "\n\n")
    return root


def t_submit():
    print("lcd_submit.py: the record written at submit time, read back by the reader (FACTS section 1; round 5; "
          "FACTS8.md 1.3, 1.6 and section 2; draft 9: FACTS9.md sections 2-3; draft 10: round 7 C's MF3, MF5, S2, S7)")
    now = lambda: "2026-12-20T09:00:00-05:00"  # noqa: E731
    user = getpass.getuser()
    check("submit", "TresPerNode and Features from scontrol: present, empty, (null), absent",
          (lcd_submit.tres_of(SC_OUT), lcd_submit.tres_of("JobId=1 TresPerNode="),
           lcd_submit.tres_of("JobId=1 TresPerNode=(null)"), lcd_submit.tres_of("JobId=1 NumNodes=1"),
           lcd_submit.features_of(SC_OUT), lcd_submit.features_of("JobId=1 Features=(null)"),
           lcd_submit.features_of("JobId=1"))
          == ("gres/gpu:a100:1", "", "", "", "a100@80g", "", ""))
    check("submit", "the written_by line by part: the step form for step, the folder form for run and measure",
          lcd_submit.written_line("step") == lcd_submit.WRITTEN_STEP
          and lcd_submit.written_line("run") == lcd_submit.written_line("measure") == lcd_submit.WRITTEN_FOLDER)
    check("submit", "draft 9: script_name gives jobs/look_measure.sbatch, jobs/rescore_run.sbatch, and with --rehearse "
          "jobs/reh_more64_step.sbatch; draft 10: jobs/hashes_run.sbatch",
          lcd_submit.script_name("look", "measure") == "jobs/look_measure.sbatch"
          and lcd_submit.script_name("rescore", "run") == "jobs/rescore_run.sbatch"
          and lcd_submit.script_name("more64", "step", True) == "jobs/reh_more64_step.sbatch"
          and lcd_submit.script_name("hashes", "run") == "jobs/hashes_run.sbatch")
    opts = ["--time=1", "--time", "2", "-t", "3", "-t4", "-p", "gpu", "--partition=short"]
    check("submit", "draft 9: option_values reads --x=V, --x V, -s V and -sV: the times 1, 2, 3, 4; the partitions "
          "gpu, short",
          lcd_submit.option_values(opts, "-t", "--time") == ["1", "2", "3", "4"]
          and lcd_submit.option_values(opts, "-p", "--partition") == ["gpu", "short"])
    FOLDER, STEPL = lcd_submit.WRITTEN_FOLDER, lcd_submit.WRITTEN_STEP
    ok = "set -euo pipefail\necho ok\n"
    d = jobs_dir({"look_measure.sbatch": (ok, FOLDER), "look_step.sbatch": (ok, STEPL),
                  "rescore_run.sbatch": (ok, FOLDER), "hashes_run.sbatch": (ok, FOLDER),
                  "reh_more64_step.sbatch": (ok, STEPL), "reh_whole_run.sbatch": (ok, FOLDER),
                  "reh_rescore_run.sbatch": (ok, FOLDER), "reh_hashes_run.sbatch": (ok, FOLDER)})
    RUN, STEP, RESC = "jobs/look_measure.sbatch", "jobs/look_step.sbatch", "jobs/rescore_run.sbatch"
    HASH = "jobs/hashes_run.sbatch"
    sha_run = sha_of(os.path.join(d, RUN))
    OUT = "/scratch/USER/evid/held/measure_21"
    PT = ["-p", "gpu", "--time=02:00:00"]       # look_measure's limit (draft 10)
    G = PT + ["--constraint=a100@80g"]
    GS = ["-p", "gpu", "--time=08:00:00", "--constraint=a100@80g"]  # a step's (look_step, more64_step)
    rp = os.path.join(d, "submissions.jsonl")
    run, calls = fake_runner()
    code, _ = submit([rp, "look", "21", "measure", OUT, "--"] + G + [RUN], run, now, d)
    recs = read_jsonl(rp)
    sb_cmd = (["sbatch", "--parsable", "--no-requeue", "--job-name=evidence-lcd-held",
               f"--export=LCD_SEED=21,LCD_OUT={OUT},PYTHON={lcd_read.PYTHON_PATH}"] + G + [RUN])
    sq_cmd = ["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%Z"]
    want = {"job": "12720001", "method": "look", "seed": 21, "part": "measure", "out": OUT,
            "tres": "gres/gpu:a100:1", "features": "a100@80g", "sbatch": shlex.join(sb_cmd),
            "script_sha256": sha_run, "recorded": "2026-12-20T09:00:00-05:00"}
    check("submit", "exit 0; one record line, exactly as worked out: tres, features, the sbatch line with --no-requeue, "
          "--export=LCD_SEED=21,LCD_OUT=OUT,PYTHON=<locked>, -p gpu --time=02:00:00 (draft 10: a measuring run's limit) "
          "--constraint=a100@80g and jobs/look_measure.sbatch, and (draft 9) the script's SHA-256",
          code == 0 and recs == [want])
    check("submit", "it listed the whole queue (squeue %i|%j|%T|%Z), ran that sbatch in the code folder (draft 9: "
          "the job's WorkDir), then scontrol show job on the returned id",
          calls == [sq_cmd, sb_cmd, ["scontrol", "show", "job", "12720001"]] and run.kws[1].get("cwd") == d)
    ex = lcd_read.sacct_rows(ms.SACCT_HEADER + "\n12720001|evidence-lcd-held|COMPLETED|2026-12-20T09:00:00|"
                             f"2026-12-20T09:00:00|2026-12-20T09:20:00|00:20:00|cpu=16|{WD}|d1028|0:0|02:00:00\n", "x")
    hj, _ = lcd_read.held_jobs(lcd_read.submissions(recs, "x"), ex, lcd_read.when(ms.LOCK, "lock"), set(),
                               bind={"scripts": {"look_measure": sha_run}, "code_dir": WD})
    check("submit", "the reader accepts the line, bound to that script's SHA-256 and the code folder: GPU type a100, "
          "constraint and Features a100@80g, node d1028, Timelimit 120.0",
          len(hj) == 1 and hj[0]["gpu"] == "a100" and hj[0]["constraint"] == "a100@80g"
          and hj[0]["features"] == "a100@80g" and hj[0]["node"] == "d1028" and hj[0]["timelimit"] == 120.0)
    A = ["look", "21", "measure", OUT, "--"]
    RS = ["rescore", "-", "run", "/scratch/USER/evid/held/rescored", "--"]
    HS = ["hashes", "-", "run", "/scratch/USER/evid/held/hashes_before", "--"]
    LIM = "the time limit is fixed for each part (section 6; draft 10): SBATCH_ARGS give it once, exactly as "
    refusals = (
        ("seed 24 for the look", ["look", "24", "measure", OUT, "--"] + G + [RUN], "is not one of look's seeds"),
        ("part step for the outcome run", ["outcome", "41", "step", OUT, "--"] + G + [RUN],
         "is not one of outcome's parts"),
        ("a job name in SBATCH_ARGS", A + ["-J", "x"] + G + [RUN], "are set here or not at all"),
        ("an array", A + ["--array=1-3"] + G + [RUN], "are set here or not at all"),
        ("--requeue", A + ["--requeue"] + G + [RUN], "are set here or not at all"),
        ("--export (draft 8: lcd_submit.py sets it)", A + ["--export=ALL"] + G + [RUN], "are set here or not at all"),
        ("--wrap (draft 8: a script, never a wrapped command)", A + ["--wrap=hostname"] + G + [RUN],
         "are set here or not at all"),
        ("-D (draft 9: the job runs in the code folder)", A + ["-D", "/tmp"] + G + [RUN], "the working folder"),
        ("--chdir (draft 9)", A + ["--chdir=/tmp"] + G + [RUN], "the working folder"),
        ("--time-min (draft 9: the scheduler may not shorten the limit)", A + ["--time-min=04:00:00"] + G + [RUN],
         "--time-min are set here or not at all"),
        ("a relative output path (draft 8)", ["look", "21", "measure", "measure_21", "--"] + G + [RUN],
         "is not absolute"),
        ("an output path with a comma (it goes into --export)",
         ["look", "21", "measure", "/scratch/USER/evid/held/a,b", "--"] + G + [RUN], "holds a comma or whitespace"),
        ("no partition (draft 9)", A + ["--time=02:00:00", "--constraint=a100@80g", RUN],
         "the partition is fixed (section 6): SBATCH_ARGS give it once, as gpu; they give none"),
        ("the short partition for a GPU part", A + ["-p", "short", "--time=02:00:00", "--constraint=a100@80g", RUN],
         "as gpu; they give short"),
        ("two partitions", A + ["-p", "gpu", "--partition=gpu", "--time=02:00:00", "--constraint=a100@80g", RUN],
         "as gpu; they give gpu, gpu"),
        ("no time limit (draft 9; round 6 C's S7)", A + ["-p", "gpu", "--constraint=a100@80g", RUN],
         LIM + "--time=02:00:00 for look_measure; they give none"),
        ("the -t form", A + ["-p", "gpu", "-t", "02:00:00", "--constraint=a100@80g", RUN],
         "exactly as --time=02:00:00 for look_measure; they give 02:00:00"),
        ("12 hours (FACTS9.md section 3: gpu refuses it)",
         A + ["-p", "gpu", "--time=12:00:00", "--constraint=a100@80g", RUN],
         "exactly as --time=02:00:00 for look_measure; they give 12:00:00"),
        ("8 hours for a measuring run (draft 10, FACTS10.md section 4: its limit is 2 hours)",
         A + ["-p", "gpu", "--time=08:00:00", "--constraint=a100@80g", RUN],
         "exactly as --time=02:00:00 for look_measure; they give 08:00:00"),
        ("the rehearsal's 10 minutes outside --rehearse (draft 10)",
         A + ["-p", "gpu", "--time=00:10:00", "--constraint=a100@80g", RUN],
         "exactly as --time=02:00:00 for look_measure; they give 00:10:00"),
        ("no constraint (FACTS8.md section 2)", A + PT + [RUN], "exactly as --constraint=a100@80g; they give none"),
        ("the 40 GB constraint", A + PT + ["--constraint=a100@40g", RUN], "they give --constraint=a100@40g"),
        ("the -C form", A + PT + ["-C", "a100@80g", RUN], "they give -C"),
        ("two constraints", A + G + ["--constraint=a100@80g", RUN],
         "they give --constraint=a100@80g --constraint=a100@80g"),
        ("the script not last", A + G + [RUN, "--mem=8G"],
         "the batch script must be the last of SBATCH_ARGS and be exactly jobs/look_measure.sbatch"),
        ("another part's script (draft 9, round 6 C's M1)", A + G + [STEP],
         "be exactly jobs/look_measure.sbatch (draft 9: each part runs its one locked script, from the code folder); "
         "got 'jobs/look_step.sbatch'"),
        ("the right script by an absolute path", A + G + [os.path.join(d, RUN)], "be exactly jobs/look_measure.sbatch"),
        ("two GPUs (draft 10, round 7 C's MF5: only the whitelisted arguments)",
         A + PT + ["--gres=gpu:a100:2", "--constraint=a100@80g", RUN],
         "SBATCH_ARGS are exactly -p gpu --time=02:00:00 --constraint=a100@80g jobs/look_measure.sbatch (draft 10, "
         "round 7 C's MF5: the job's resources come from the locked script's #SBATCH lines alone); they also give "
         "--gres=gpu:a100:2"),
        ("one CPU (a slowed job; draft 10)", A + PT + ["-c", "1", "--constraint=a100@80g", RUN],
         "they also give -c 1"),
        ("a GPU clock (draft 10)", A + PT + ["--gpu-freq=low", "--constraint=a100@80g", RUN],
         "they also give --gpu-freq=low"),
        ("the right arguments in another order (draft 10)", A + ["--time=02:00:00", "-p", "gpu",
                                                                 "--constraint=a100@80g", RUN],
         "they give these in another spelling or order"),
        ("rescoring with -C", RS + ["-p", "short", "--time=1-00:00:00", "-C", "x", RESC],
         "rescore is a CPU job and carries no constraint; got -C"),
        ("rescoring on the gpu partition", RS + ["-p", "gpu", "--time=1-00:00:00", RESC], "as short; they give gpu"),
        ("rescoring with gpu's limit", RS + ["-p", "short", "--time=08:00:00", RESC],
         "exactly as --time=1-00:00:00 for rescore_run; they give 08:00:00"),
        ("the hashes job with a constraint (draft 10)",
         HS + ["-p", "short", "--time=1-00:00:00", "--constraint=a100@80g", HASH],
         "hashes is a CPU job and carries no constraint; got --constraint=a100@80g"),
        ("the hashes job with a seed (draft 10)", ["hashes", "1", "run", "/scratch/USER/evid/held/hashes_before", "--",
                                                   "-p", "short", "--time=1-00:00:00", HASH],
         'hashes takes SEED "-" and PART run'))
    for k, (what, args, words) in enumerate(refusals):
        p = os.path.join(d, f"refused_{k}.jsonl")
        run2, calls2 = fake_runner()
        c, err = submit([p] + args, run2, now, d)
        check("submit", f"{what}: refused, exit 2, nothing submitted or written ({words})",
              c == 2 and calls2 == [] and not os.path.exists(p) and words in err)
    print("the scripts (draft 9: each case its own code folder)")
    bad = (("no jobs/look_measure.sbatch in the code folder", {}, A + G + [RUN],
            "the batch script jobs/look_measure.sbatch does not exist in"),
           ("#SBATCH --array (round 5 A's N3)", {"look_measure.sbatch": ("#SBATCH --array=0-3\n", FOLDER)},
            A + G + [RUN], "sets --array=0-3 in an #SBATCH line"),
           ("#SBATCH --constraint", {"look_measure.sbatch": ("#SBATCH --constraint=a100@80g\n", FOLDER)},
            A + G + [RUN], "sets --constraint=a100@80g in an #SBATCH line"),
           ("#SBATCH -p and --time (draft 9)",
            {"look_measure.sbatch": ("#SBATCH -p gpu\n#SBATCH --time=08:00:00\n", FOLDER)}, A + G + [RUN],
            "sets -p, --time=08:00:00 in an #SBATCH line"),
           ("#SBATCH --chdir (draft 9)", {"look_measure.sbatch": ("#SBATCH --chdir=/tmp\n", FOLDER)}, A + G + [RUN],
            "sets --chdir=/tmp in an #SBATCH line"),
           ("a script that does not end with the written_by line (FACTS8.md 1.6)",
            {"look_measure.sbatch": (ok, "python run.py")}, A + G + [RUN],
            "does not end with section 6's written_by line for a folder (run or measuring run) output"),
           ("the step's line on a measuring run", {"look_measure.sbatch": (ok, STEPL)}, A + G + [RUN],
            "does not end with section 6's written_by line for a folder (run or measuring run) output"),
           ("the folder's line on a step", {"look_step.sbatch": (ok, FOLDER)},
            ["look", "21", "step", "/scratch/USER/evid/held/look_21.json", "--"] + GS + [STEP],
            "does not end with section 6's written_by line for a one-file (step) output"))
    for k, (what, scripts, args, words) in enumerate(bad):
        root = jobs_dir(scripts)
        p = os.path.join(root, f"bad_{k}.jsonl")
        run2, calls2 = fake_runner()
        c, err = submit([p] + args, run2, now, root)
        check("submit", f"{what}: refused, exit 2, nothing submitted or written ({words})",
              c == 2 and calls2 == [] and not os.path.exists(p) and words in err)
    print("the environment and the locked values (draft 9; FACTS9.md section 2; round 6 C's M1, S5 and N2)")
    for k, (what, env, locked, words) in enumerate((
            ("PYTHON unset", {"PATH": "/usr/bin"}, None,
             f"PYTHON is None, not the locked interpreter {lcd_read.PYTHON_PATH}"),
            ("PYTHON another interpreter", {**ENV, "PYTHON": "/usr/bin/python3"}, None,
             "PYTHON is '/usr/bin/python3', not the locked interpreter"),
            ("SBATCH_TIMELIMIT set", {**ENV, "SBATCH_TIMELIMIT": "12:00:00"}, None,
             "SBATCH_TIMELIMIT set: sbatch would take it over the script's #SBATCH lines"),
            ("PYTHONHOME set", {**ENV, "PYTHONHOME": "/opt/py"}, None,
             "PYTHONHOME set: the job would pass it to the locked interpreter"),
            ("run from another folder than the locked code folder", None,
             {"scripts": {}, "code_dir": "/scratch/USER/evid/code/math-92c4a57"},
             f"this is run from {d}, not the locked code folder /scratch/USER/evid/code/math-92c4a57"),
            ("a script whose SHA-256 is not the locked one", None,
             {"scripts": {"look_measure": "0" * 64}, "code_dir": "PENDING"},
             f"jobs/look_measure.sbatch's SHA-256 is {sha_run}, not the locked {'0' * 64} (section 7.4)"))):
        p = os.path.join(d, f"env_{k}.jsonl")
        run2, calls2 = fake_runner()
        c, err = submit([p] + A + G + [RUN], run2, now, d, env=env, locked=locked)
        check("submit", f"{what}: refused, exit 2, nothing submitted or written ({words})",
              c == 2 and calls2 == [] and not os.path.exists(p) and words in err)
    p = os.path.join(d, "locked_ok.jsonl")
    run2, calls2 = fake_runner()
    c, _ = submit([p] + A + G + [RUN], run2, now, d, env={**ENV, "PYTHONPATH": "/x/src"},
                  locked={"scripts": {"look_measure": sha_run}, "code_dir": lcd_read.user_path(d)})
    check("submit", "the locked SHA-256 and code folder both matching, PYTHONPATH set: submitted and recorded, exit 0",
          c == 0 and len(read_jsonl(p)) == 1 and read_jsonl(p)[0]["script_sha256"] == sha_run)
    print("the queue (FACTS8.md 1.3): no study job but this mode's and the held arrays")
    for k, (what, lines, words) in enumerate((
            ("a study job running in the study's folder (evid-greedy)",
             [sq_line("12722500", "evid-greedy", "RUNNING")], "12722500 evid-greedy RUNNING"),
            ("an evidence- job outside the folder", [sq_line("12722600", "evidence-x", "PENDING", "/home/USER")],
             "12722600 evidence-x PENDING /home/USER"),
            ("a job with no WorkDir", [sq_line("12722700", "bash", "RUNNING", "")], "12722700 bash RUNNING (no WorkDir)"),
            ("a pending rehearsal job (another mode's name)", [sq_line("12722800", "evidence-reh-sub")],
             "12722800 evidence-reh-sub PENDING"),
            ("squeue failing", None, "squeue failed or printed a line"),
            ("a line squeue printed that is not four fields", ["12722900|x"], "squeue failed or printed a line"))):
        p = os.path.join(d, f"queue_{k}.jsonl")
        run2, calls2 = fake_runner(sq=[lines])
        c, err = submit([p] + A + G + [RUN], run2, now, d)
        check("submit", f"{what}: refused after one squeue call, exit 2, no sbatch, nothing written ({words})",
              c == 2 and calls2 == [sq_cmd] and not os.path.exists(p) and words in err)
    p = os.path.join(d, "queue_ok.jsonl")
    run2, calls2 = fake_runner(sq=[[sq_line("12631591_[0-49]", "evidence-chq", "PENDING", "/scratch/USER/evid/chq"),
                                    sq_line("12631583_[0-9]", "evidence-w2s", "PENDING", "/scratch/USER/evid/w2s"),
                                    sq_line("12720900", "mistill-eval", "RUNNING", "/scratch/USER/mistill/eval"),
                                    sq_line("12720950", "reh-reader", "RUNNING", "/home/USER"),
                                    sq_line("12720002")]])
    c, _ = submit([p] + A + G + [RUN], run2, now, d)
    check("submit", "a queue of the held arrays, another project's job, a reading job named reh-reader in /home/USER "
          "and a held-out job pending: submitted and recorded, exit 0",
          c == 0 and [x[0] for x in calls2] == ["squeue", "sbatch", "scontrol"] and len(read_jsonl(p)) == 1)
    print("one job a part at a time (draft 10; round 7 C's MF3)")
    p = os.path.join(d, "same_part.jsonl")
    run2, _ = fake_runner()
    c0, _ = submit([p] + A + G + [RUN], run2, now, d)
    run2, calls2 = fake_runner(sb="12720002\n", sq=[[sq_line("12720001", state="RUNNING")]])
    c, err = submit([p] + A + G + [RUN], run2, now, d)
    check("submit", "the record's look 21 measure job 12720001 still RUNNING in the queue: the next measure job refused "
          "after one squeue call, exit 2; the record keeps its one line",
          c0 == 0 and c == 2 and calls2 == [sq_cmd] and len(read_jsonl(p)) == 1
          and "refused: the record's job(s) for look seed 21 part measure are still in the queue: 12720001 RUNNING. "
              "One job a part at a time" in err)
    run2, calls2 = fake_runner(sb="12720003\n", sq=[[sq_line("12720001", state="RUNNING")]])
    c, _ = submit([p, "look", "21", "step", "/scratch/USER/evid/held/look_21.json", "--"] + GS + [STEP], run2, now, d)
    check("submit", "another part of the same run (look 21 step) with that queue: submitted and recorded, exit 0",
          c == 0 and [x[0] for x in calls2] == ["squeue", "sbatch", "scontrol"] and len(read_jsonl(p)) == 2)
    real_cl = lcd_submit.completed_lists
    lcd_submit.completed_lists = lambda out, part: [out + ".written_by_12720003.sha256"] if part == "step" else []
    try:
        run2, calls2 = fake_runner(sb="12720004\n")
        c, err = submit([p, "look", "21", "step", "/scratch/USER/evid/held/look_21.json", "--"] + GS + [STEP], run2,
                        now, d)
    finally:
        lcd_submit.completed_lists = real_cl
    check("submit", "draft 12 (the final check's M3): look 21 step's output already holds its list of written files (the "
          "part has completed): refused, exit 2, nothing submitted, the record keeps its two lines",
          c == 2 and "sbatch" not in [x[0] for x in calls2] and len(read_jsonl(p)) == 2
          and "refused: look seed 21 part step has completed" in err)
    p = os.path.join(d, "hashes_queue.jsonl")
    run2, _ = fake_runner(sb="12720060\n", sc_out="JobId=12720060 TresPerNode=(null) Features=(null)\n")
    c0, _ = submit([p] + HS + ["-p", "short", "--time=1-00:00:00", HASH], run2, now, d)
    run2, calls2 = fake_runner(sb="12720061\n", sq=[[sq_line("12720060")]])
    c, err = submit([p, "hashes", "-", "run", "/scratch/USER/evid/held/hashes_after", "--", "-p", "short",
                     "--time=1-00:00:00", HASH], run2, now, d)
    check("submit", "a hashes job (12720060) still queued: the next hashes job (hashes_after) refused, exit 2 (the hashes "
          "jobs share seed - and part run)",
          c0 == 0 and c == 2 and calls2 == [sq_cmd] and len(read_jsonl(p)) == 1
          and "the record's job(s) for hashes seed - part run are still in the queue: 12720060 PENDING" in err)
    p = os.path.join(d, "unreadable.jsonl")
    with open(p, "w") as f:
        f.write("{not json\n")
    run2, calls2 = fake_runner()
    c, err = submit([p] + A + G + [RUN], run2, now, d)
    check("submit", "a record that is not one JSON object a line: refused after one squeue call, exit 2, nothing "
          "submitted", c == 2 and calls2 == [sq_cmd] and "cannot be read as one JSON object a line" in err)
    p = os.path.join(d, "sbatch_fails.jsonl")
    run2, calls2 = fake_runner(sb="", sb_code=1)
    check("submit", "sbatch fails: exit 1, nothing written",
          submit([p] + A + G + [RUN], run2, now, d)[0] == 1 and not os.path.exists(p))
    p = os.path.join(d, "sbatch_oserror.jsonl")
    run2, calls2 = fake_runner(sb="oserror")
    check("submit", "sbatch cannot be run (OSError, round 5 A's M2): exit 1, nothing written, no crash",
          submit([p] + A + G + [RUN], run2, now, d)[0] == 1 and not os.path.exists(p))
    p = os.path.join(d, "scontrol_fails.jsonl")
    run2, calls2 = fake_runner(sb="12720005;explorer\n", sc="fail")
    c, _ = submit([p] + A + G + [RUN], run2, now, d)
    r = read_jsonl(p)[0]
    check("submit", "scontrol fails after sbatch: exit 1, the job still recorded (id before ';'), with tres and "
          "features '' and the script's SHA-256",
          c == 1 and r["job"] == "12720005" and r["tres"] == "" and r["features"] == "" and r["script_sha256"] == sha_run)
    p = os.path.join(d, "scontrol_timeout.jsonl")
    run2, calls2 = fake_runner(sb="12720006\n", sc="timeout")
    c, _ = submit([p] + A + G + [RUN], run2, now, d)
    r = read_jsonl(p)[0]
    check("submit", "scontrol times out (round 5 A's M2): exit 1, the job recorded with tres and features ''",
          c == 1 and r["job"] == "12720006" and r["tres"] == "" and r["features"] == "")
    J22 = "/scratch/USER/evid/held/look_22.json"
    p = os.path.join(d, "sbatch_timeout_found.jsonl")
    run2, calls2 = fake_runner(sb="timeout", sq=[[sq_line("12719999")], [sq_line("12719999"), sq_line("12720007")]])
    c, _ = submit([p, "look", "22", "step", J22, "--"] + GS + [STEP], run2, now, d)
    recs = read_jsonl(p)
    check("submit", "sbatch times out; squeue then shows one new job of the name, 12720007: it is recorded, exit 0, "
          "with scontrol's TresPerNode", c == 0 and len(recs) == 1 and recs[0]["job"] == "12720007"
          and recs[0]["tres"] == "gres/gpu:a100:1"
          and [x[0] for x in calls2] == ["squeue", "sbatch", "squeue", "scontrol"])
    p = os.path.join(d, "sbatch_timeout_none.jsonl")
    run2, calls2 = fake_runner(sb="timeout", sq=[[sq_line("12719999")], [sq_line("12719999")]])
    check("submit", "sbatch times out and squeue shows no new job: nothing recorded, exit 3 (the --hand line printed)",
          submit([p, "look", "22", "step", J22, "--"] + GS + [STEP], run2, now, d)[0] == 3 and not os.path.exists(p))
    p = os.path.join(d, "sbatch_timeout_squeue_fails.jsonl")
    run2, calls2 = fake_runner(sb="timeout", sq=[[sq_line("12719999")], None])
    check("submit", "sbatch times out and squeue fails: nothing recorded, exit 3",
          submit([p, "look", "22", "step", J22, "--"] + GS + [STEP], run2, now, d)[0] == 3 and not os.path.exists(p))
    p = os.path.join(d, "no_such_folder", "submissions.jsonl")
    run2, calls2 = fake_runner(sb="12720008\n")
    M23 = "/scratch/USER/evid/held/measure_23"
    check("submit", "the record cannot be written (its folder does not exist): exit 3, the job submitted, the --hand "
          "line printed", submit([p, "look", "23", "measure", M23, "--"] + G + [RUN], run2, now, d)[0] == 3
          and [x[0] for x in calls2] == ["squeue", "sbatch", "scontrol"] and not os.path.exists(p))
    p = os.path.join(d, "rescore.jsonl")
    run2, calls2 = fake_runner(sb="12720040\n", sc_out="JobId=12720040 TresPerNode=(null) Features=(null)\n")
    c, _ = submit([p] + RS + ["-p", "short", "--time=1-00:00:00", RESC], run2, now, d)
    recs = read_jsonl(p)
    check("submit", "a rescoring job (CPU, -p short --time=1-00:00:00, no constraint; draft 9): recorded with seed "
          "null, tres and features '' from scontrol's (null), LCD_SEED '-', its script's SHA-256; the reader accepts it",
          c == 0 and recs[0]["seed"] is None and recs[0]["tres"] == "" and recs[0]["features"] == ""
          and "--export=LCD_SEED=-,LCD_OUT=/scratch/USER/evid/held/rescored" in recs[0]["sbatch"]
          and recs[0]["script_sha256"] == sha_of(os.path.join(d, RESC))
          and list(lcd_read.submissions(recs, "x")) == ["12720040"])
    p = os.path.join(d, "hashes.jsonl")
    run2, calls2 = fake_runner(sb="12720000\n", sc_out="JobId=12720000 TresPerNode=(null) Features=(null)\n")
    c, _ = submit([p] + HS + ["-p", "short", "--time=1-00:00:00", HASH], run2, now, d)
    recs = read_jsonl(p)
    check("submit", "draft 10: the hashes job (CPU, -p short --time=1-00:00:00, jobs/hashes_run.sbatch): recorded with "
          "method hashes, seed null, LCD_SEED '-', its script's SHA-256; the reader accepts it",
          c == 0 and recs[0]["method"] == "hashes" and recs[0]["seed"] is None
          and "--export=LCD_SEED=-,LCD_OUT=/scratch/USER/evid/held/hashes_before,PYTHON=/projects/MLIRLab/mistill/envs/mistill/bin/python -p short --time=1-00:00:00 "
              "jobs/hashes_run.sbatch" in recs[0]["sbatch"]
          and recs[0]["script_sha256"] == sha_of(os.path.join(d, HASH))
          and list(lcd_read.submissions(recs, "x")) == ["12720000"])
    p = os.path.join(d, "hand.jsonl")
    run2, calls2 = fake_runner()
    c, _ = submit(["--hand", p, "12720008", "look", "23", "measure", M23, "sbatch timed out; found in squeue", "--"]
                  + G + [RUN], run2, lambda: "2026-12-20T15:00:00-05:00", d)
    recs = read_jsonl(p)
    check("submit", "--hand: exit 0, no call, one line with tres and features '', the reason, the time written and the "
          "script's SHA-256; the reader accepts it",
          c == 0 and calls2 == [] and len(recs) == 1 and recs[0]["job"] == "12720008"
          and recs[0]["tres"] == "" and recs[0]["features"] == "" and recs[0]["script_sha256"] == sha_run
          and recs[0]["hand"] == "sbatch timed out; found in squeue" and recs[0]["recorded"] == "2026-12-20T15:00:00-05:00"
          and list(lcd_read.submissions(recs, "x")) == ["12720008"])
    p = os.path.join(d, "hand_bad.jsonl")
    check("submit", "--hand with a job id that is not a number: refused, exit 2",
          submit(["--hand", p, "J1", "look", "23", "measure", M23, "why", "--"] + G + [RUN], run2, now, d)[0] == 2
          and not os.path.exists(p))
    print("--rehearse (round 5 A's M3; draft 9: jobs/reh_<method>_<part>.sbatch; draft 10: REH_SCRIPTS and REH_CODE_DIR, "
          "the continuation rehearsal at REH_TIME, round 7 C's MF4 and S7)")
    RL = {"scripts": {}, "code_dir": "PENDING", "reh_code_dir": "PENDING",
          "reh_scripts": {k: sha_of(os.path.join(d, "jobs", f"reh_{k}.sbatch"))
                          for k in ("more64_step", "whole_run", "rescore_run", "hashes_run")}}
    p = os.path.join(d, "submissions_reh10.jsonl")
    R958 = "/scratch/USER/evid/reh/sub/more64_958.json"
    run2, calls2 = fake_runner(sb="12723900\n", sc_out="JobId=12723900 Features=a100@80g TresPerNode=gres/gpu:a100:1\n")
    c, _ = submit(["--rehearse", p, "more64", "958", "step", R958, "--"] + GS + ["jobs/reh_more64_step.sbatch"], run2,
                  lambda: "2026-12-19T13:00:30-05:00", d, locked=RL)
    recs = read_jsonl(p)
    check("submit", "more64 seed 958 with jobs/reh_more64_step.sbatch: submitted as evidence-reh-sub with its seed and "
          "output exported, the script's SHA-256 recorded and compared with the rehearsal's (REH_SCRIPTS), not SCRIPTS; "
          "the record passes submissions(rehearsal=True) and not the held-out reading",
          c == 0 and calls2[1][:5] == ["sbatch", "--parsable", "--no-requeue", "--job-name=evidence-reh-sub",
                                       f"--export=LCD_SEED=958,LCD_OUT={R958},PYTHON={lcd_read.PYTHON_PATH}"]
          and recs[0]["features"] == "a100@80g"
          and recs[0]["script_sha256"] == sha_of(os.path.join(d, "jobs", "reh_more64_step.sbatch"))
          and list(lcd_read.submissions(recs, "x", rehearsal=True)) == ["12723900"]
          and raises(lambda: lcd_read.submissions(recs, "x"), words="seed or part not in section 3"))
    W969 = "/scratch/USER/evid/reh/sub/whole_969"
    WR = ["--rehearse", p, "whole", "969", "run", W969, "--", "-p", "gpu", "--time=00:10:00", "--constraint=a100@80g",
          "jobs/reh_whole_run.sbatch"]
    for k, (what, locked, words) in enumerate((
            ("REH_SCRIPTS still PENDING (draft 10, round 7 C's S7)", UNLOCKED,
             "lcd_read.REH_SCRIPTS['whole_run'] reads PENDING: section 7.1 fills it with jobs/reh_whole_run.sbatch's "
             "SHA-256 before the rehearsal's first submission (draft 10, round 7 C's S7)"),
            ("a rehearsal script whose SHA-256 is not REH_SCRIPTS'",
             {**RL, "reh_scripts": {**RL["reh_scripts"], "whole_run": "0" * 64}},
             f"jobs/reh_whole_run.sbatch's SHA-256 is {RL['reh_scripts']['whole_run']}, not the rehearsal {'0' * 64} "
             "(lcd_read.REH_SCRIPTS)"),
            ("run from another folder than REH_CODE_DIR", {**RL, "reh_code_dir": "/scratch/USER/evid/code/math-56f735b"},
             f"this is run from {d}, not the rehearsal code folder /scratch/USER/evid/code/math-56f735b"))):
        pr = os.path.join(d, f"reh_refused_{k}.jsonl")
        run2, calls2 = fake_runner()
        c, err = submit([WR[0], pr] + WR[2:], run2, now, d, locked=locked)
        check("submit", f"--rehearse, {what}: refused, exit 2, nothing submitted or written",
              c == 2 and calls2 == [] and not os.path.exists(pr) and words in err)
    run2, calls2 = fake_runner(sb="12723901\n", sc_out="JobId=12723901 Features=a100@80g TresPerNode=gres/gpu:a100:1\n")
    c1, _ = submit(WR, run2, lambda: "2026-12-19T13:10:30-05:00", d, locked=RL)
    run2, calls2 = fake_runner(sb="12723999\n", sq=[[sq_line("12723901", "evidence-reh-sub", "RUNNING")]])
    c2, err2 = submit(WR, run2, lambda: "2026-12-19T13:15:30-05:00", d, locked=RL)
    run2, calls3 = fake_runner(sb="12723902\n", sc_out="JobId=12723902 Features=a100@80g TresPerNode=gres/gpu:a100:1\n")
    c3, _ = submit(WR, run2, lambda: "2026-12-19T13:21:30-05:00", d, locked=RL)
    check("submit", "draft 10's continuation rehearsal: whole seed 969 at --time=00:10:00 (REH_TIME) recorded, 12723901; "
          "while 12723901 is queued the next job is refused; once it has left, the continuation is recorded, 12723902",
          c1 == 0 and c2 == 2 and calls2 == [sq_cmd] and "whole seed 969 part run are still in the queue: 12723901 "
                                                         "RUNNING" in err2
          and c3 == 0 and [x["job"] for x in read_jsonl(p)] == ["12723900", "12723901", "12723902"]
          and "--time=00:10:00 --constraint=a100@80g jobs/reh_whole_run.sbatch" in read_jsonl(p)[1]["sbatch"])
    run2, _ = fake_runner(sb="12723903\n", sc_out="JobId=12723903 TresPerNode=(null) Features=(null)\n")
    c4, _ = submit(["--rehearse", p, "rescore", "-", "run", "/scratch/USER/evid/reh/sub/rescored10", "--", "-p", "short",
                    "--time=1-00:00:00", "jobs/reh_rescore_run.sbatch"], run2, lambda: "2026-12-19T13:30:30-05:00", d,
                   locked=RL)
    run2, _ = fake_runner(sb="12723904\n", sc_out="JobId=12723904 TresPerNode=(null) Features=(null)\n")
    c5, _ = submit(["--rehearse", p, "hashes", "-", "run", "/scratch/USER/evid/reh/sub/hashes_after", "--", "-p",
                    "short", "--time=1-00:00:00", "jobs/reh_hashes_run.sbatch"], run2,
                   lambda: "2026-12-19T13:35:30-05:00", d, locked=RL)
    recs = read_jsonl(p)
    check("submit", "rescoring (jobs/reh_rescore_run.sbatch) and the hashes job (jobs/reh_hashes_run.sbatch) recorded "
          "after it; five records, all read by submissions(rehearsal=True)",
          c4 == 0 and c5 == 0 and [x["job"] for x in recs] == ["12723900", "12723901", "12723902", "12723903", "12723904"]
          and recs[3]["method"] == "rescore" and recs[4]["method"] == "hashes" and recs[4]["seed"] is None
          and list(lcd_read.submissions(recs, "x", rehearsal=True)) == ["12723900", "12723901", "12723902", "12723903",
                                                                         "12723904"])
    run2, calls2 = fake_runner()
    c, err = submit(["--rehearse", os.path.join(d, "reh_rs10.jsonl"), "rescore", "-", "run",
                     "/scratch/USER/evid/reh/sub/rescored10", "--", "-p", "short", "--time=00:10:00",
                     "jobs/reh_rescore_run.sbatch"], run2, now, d, locked=RL)
    check("submit", "--rehearse, rescoring at 00:10:00 (REH_TIME is a GPU part's only): refused, exit 2",
          c == 2 and calls2 == [] and "exactly as --time=1-00:00:00 for rescore_run; they give 00:10:00" in err)
    check("submit", "--rehearse: the whole run's own limit, --time=08:00:00, is accepted too (check_args)",
          lcd_submit.check_args("whole", "969", "run", W969, ["-p", "gpu", "--time=08:00:00", "--constraint=a100@80g",
                                                               "jobs/reh_whole_run.sbatch"], True, d, ENV, RL)
          == (969, RL["reh_scripts"]["whole_run"]))
    p = os.path.join(d, "reh_bad.jsonl")
    run2, calls2 = fake_runner()
    check("submit", "--rehearse with section 3's seed 21: refused, exit 2, nothing submitted",
          submit(["--rehearse", p] + A + G + [RUN], run2, now, d, locked=RL)[0] == 2 and calls2 == []
          and not os.path.exists(p))
    c, err = submit(["--rehearse", p, "more64", "958", "step", R958, "--"] + GS + ["jobs/more64_step.sbatch"], run2, now,
                    d, locked=RL)
    check("submit", "--rehearse with a held-out script's name: refused, exit 2 (a rehearsal runs jobs/reh_*.sbatch)",
          c == 2 and calls2 == [] and "be exactly jobs/reh_more64_step.sbatch" in err)


# Round 6 C's N3: every held-out script's numeric.py (or refshift_v4.py) command is compared, option by option, with
# the command the rehearsal ran (reh_scripts/, the rehearsals' own job scripts), except the options that name the run
# (VARY) and, per script, the options section 3 sets otherwise for the rehearsal's shorter runs. Draft 10: short_run
# adds --snapshot-every 8 (round 7 C's MF2); the continuation rehearsal runs 4 updates with a snapshot after each.
VARY = {"--split", "--seed", "--out", "--measured"}
REH_OF = {  # script: (rehearsal file, which numeric.py or refshift_v4.py command in it, options that also differ)
    "outcome_run": ("reh_scripts/reh_runs.sbatch", 1, {"--steps", "--eval-at", "--end-sample"}),
    "whole_run": ("reh_scripts/reh_runs.sbatch", 1, {"--steps", "--eval-at"}),
    "llama_run": ("reh_scripts/reh_runs.sbatch", 2, {"--steps", "--eval-at"}),
    "short_run": ("reh_scripts/reh_runs.sbatch", 0, {"--snapshot-every"}),
    "look_measure": ("reh_scripts/reh_look.sbatch", 0, set()),
    "shuffled_measure": ("reh_scripts/reh_shuf.sbatch", 0, set()),
    "look_step": ("reh_scripts/reh_looks.sbatch", 0, set()),
    "shuffled_step": ("reh_scripts/reh_looks.sbatch", 1, set()),
    "random_step": ("reh_scripts/reh_looks.sbatch", 2, set()),
    "more64_step": ("reh_scripts/reh_looks.sbatch", 3, set()),
    "heat05_step": ("reh_scripts/reh_looks.sbatch", 4, set()),
    "heat07_step": ("reh_scripts/reh_looks.sbatch", 5, set()),
    "refshift_step": ("reh_scripts/reh_looks.sbatch", 6, set()),
    "reh_whole_run": ("jobs/whole_run.sbatch", 0, {"--steps", "--snapshot-every"}),
    "reh_more64_step": ("reh_scripts/reh_looks.sbatch", 3, set())}


def numeric_calls(text):
    """The numeric.py and refshift_v4.py commands of a batch script, in order: [(kind, {option: value or True},
    positional arguments)], kind train or look (the word after $P or evidence.numeric) or refshift. A line C="..."
    is expanded where a later command uses $C. Comments and every other line are skipped."""
    C, out = "", []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.fullmatch(r'C="([^"]*)"', s)
        if m:
            C = m.group(1)
            continue
        toks = [t.strip('"') for t in s.replace("$C", C).split()]
        if toks[0] not in ("$P", "$PYTHON"):
            continue
        if toks[0] == "$P":
            k = 0
        elif "evidence.numeric" in toks:
            k = toks.index("evidence.numeric")
        else:
            k = next((i for i, t in enumerate(toks) if t.endswith("refshift_v4.py")), None)
            if k is not None:
                out.append(("refshift", {}, toks[k + 1:]))
            continue
        kind, rest, opts, pos, i = toks[k + 1], toks[k + 2:], {}, [], 0
        while i < len(rest):
            if rest[i].startswith("--"):
                if i + 1 < len(rest) and not rest[i + 1].startswith("--"):
                    opts[rest[i]] = rest[i + 1]
                    i += 2
                else:
                    opts[rest[i]] = True
                    i += 1
            else:
                pos.append(rest[i])
                i += 1
        out.append((kind, opts, pos))
    return out


def same_call(a, b, vary=()):
    """Two commands alike but for VARY and vary: the same kind and options; a refshift_v4.py command, the same
    problems file and five positional arguments."""
    if a[0] != b[0]:
        return False
    if a[0] == "refshift":
        return len(a[2]) == len(b[2]) == 5 and a[2][0] == b[2][0]
    drop = VARY | set(vary)
    return ({k: v for k, v in a[1].items() if k not in drop} == {k: v for k, v in b[1].items() if k not in drop})


# Draft 10 (FACTS10.md section 3; round 7 C's MF1 and nits): the lines every GPU job script carries
CODE_FIND = "find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1"
CACHES = ("export HF_HOME=$D/cache/hf XDG_CACHE_HOME=$D/cache/xdg TRITON_CACHE_DIR=$D/cache/triton "
          "TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor")


def listing(model, var):
    """The quick listing check of a model folder, as each GPU script carries it (parts of the line)."""
    return [f"{var}=", f"find -L /scratch/$USER/empty-trap-models/{model} -type f -printf",
            f'| sort | sha256sum | cut -d\' \' -f1)" = "${var}" ||']


# A locked value not yet filled: NAME=PENDING (the scripts' comments say what PENDING does, so the word alone is no sign)
UNFILLED = re.compile(r"\b[A-Z_]+=PENDING\b")


def t_job_scripts(locked=False):
    print("the held-out job scripts, jobs/<method>_<part>.sbatch (FACTS8.md 1.6; section 7.4; draft 9: the "
          "interpreter, environment, code-folder and split checks, round 6 C's S5; draft 10: CODE_SHA, the listings, "
          "the caches and the hashes job, round 7 C's MF1, S3, S5 and K's must-fix)")
    J = os.path.join(HERE, "jobs")
    train = "--model Qwen3-4B --max-new 1024 --k 8 --prompts 16 --eval-batch 32 --sample-rows 64 --budget 16000"
    must = {
        ("outcome", "run"): [train + " --lr 5e-5 --steps 100 --eval-at 0,25,50,75,100 --seed $LCD_SEED --out $LCD_OUT"],
        ("whole", "run"): [train + " --lr 5e-5 --steps 100 --eval-at 0,25,50,75,100 --end-sample 64"],
        ("llama", "run"): ["--model Llama-3.1-8B-Instruct --max-new 1024",
                           "--lr 5e-5 --steps 100 --eval-at 0,25,50,75,100 --end-sample 64"],
        ("short", "run"): [train + " --lr 5e-5 --steps 16 --eval-at 0 --sample-at 2,4,8,16 --sample-n 16 "
                                   "--end-sample 48 --snapshot-every 8"],
        ("look", "measure"): [train + " --lr 0 --steps 16 --seed $LCD_SEED"],
        ("shuffled", "measure"): [train + " --lr 0 --steps 16 --shuffle-reward --seed $LCD_SEED"],
        ("look", "step"): ["M=$H/measure_$LCD_SEED", "--like 5e-5 --at 2,4,8,16 --n 16"],
        ("shuffled", "step"): ["M=$H/measure_shuf_$LCD_SEED", "--like 5e-5 --at 2,4,8,16 --n 16"],
        ("random", "step"): ["31) L=21", "--random --like 5e-5 --at 2,4,8,16 --n 16"],
        ("more64", "step"): ["61) L=21", "--at 0 --n 64"],
        ("heat05", "step"): ["64) L=21", "--at 0 --heat 0.5 --n 64"],
        ("heat07", "step"): ["67) L=21", "--at 0 --heat 0.7 --n 64"],
        ("refshift", "step"): ["refshift_v4.py", "export LIKE=5e-5", "^6eb9ed3a21ff0aef", "REFSHIFT_SHA=",
                               "$H/refshift_v4.py\" | sha256sum -c --quiet -"]}
    # draft 9 (FACTS9.md section 2; round 6 C's S5) and draft 10 (FACTS10.md section 3): in every held-out GPU script
    # and the continuation rehearsal's
    checks9 = ["Protocol v4 draft 11", ': "${LCD_SEED:?}" "${LCD_OUT:?}" "${PYTHON:?}"',
               f'echo "{lcd_read.PYTHON_SHA}  $(readlink -f "$PYTHON")" | sha256sum -c --quiet -',
               f"| sha256sum | cut -d' ' -f1)\" = {lcd_read.ENV_SHA} ||",
               "import importlib.metadata as m",
               'export PYTHONPATH="$PWD/src"; test -f "$PYTHONPATH/evidence/numeric.py"',
               "CODE_SHA=", f'test "$({CODE_FIND})" = "$CODE_SHA" ||', CACHES, "export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C"]
    parts = [(m, p) for m in lcd_read.PARTS for p in lcd_read.PARTS[m]]
    check("jobs", "13 method parts in section 3, one script each", len(parts) == 13 and set(parts) == set(must))
    texts = {}
    for m, p in parts:
        path = os.path.join(J, f"{m}_{p}.sbatch")
        try:
            with open(path) as f:
                text = f.read()
            lcd_submit.check_script(path, p)
            ok, why = True, ""
        except (OSError, ValueError) as e:
            text, ok, why = "", False, str(e)
        texts[f"{m}_{p}"] = text
        settings = (ok and "#SBATCH --gres=gpu:a100:1" in text and "SPLIT=$H/split_lcd_held_kept.json" in text
                    and "n == 779" in text and '"${LCD_SEED:?}" "${LCD_OUT:?}"' in text
                    and f'test "$LCD_OUT" = "$H/' in text and "--eval-max-new" not in text
                    and all(x in text for x in must[(m, p)])
                    and ("--end-sample" not in text if m == "outcome" else True)
                    and ("--shuffle-reward" not in text if (m, p) == ("look", "measure") else True))
        check("jobs", f"jobs/{m}_{p}.sbatch: passes check_script for a {p}, and holds section 3's settings"
              + (f" ({why})" if why else ""), settings)
        lst = listing("Llama-3.1-8B-Instruct", "LLAMA_LIST") if m == "llama" else listing("Qwen3-4B", "QWEN_LIST")
        check("jobs", f"jobs/{m}_{p}.sbatch (drafts 9 and 10): the interpreter's and the environment's SHA-256, CODE_SHA "
              "by the hashes job's find pipeline, the listing of the model folder it loads, the caches under "
              "$D/cache, PYTHONPATH the code folder's src, the kept split's SHA-256 (KEPT_SHA), Python run with -s",
              all(x in text for x in checks9) and all(x in text for x in lst) and "KEPT_SHA=" in text
              and 'echo "$KEPT_SHA  $SPLIT" | sha256sum -c --quiet -' in text
              and ('P="$PYTHON -s -W ignore -m evidence.numeric"' in text if m != "refshift"
                   else '"$PYTHON" -s -P -W ignore $H/refshift_v4.py' in text))
    rp = os.path.join(J, "rescore_run.sbatch")
    try:
        lcd_submit.check_script(rp, "run")
        with open(rp) as f:
            rt = f.read()
        loops = (("41 42 43", "$H/outcome_$S"), ("21 22 23", "$H/measure_$S $H/measure_shuf_$S"),
                 ("51 52 53", "$H/short_$S"), ("44 45 46", "$H/llama_$S"), ("71 72 73", "$H/whole_$S"))
        ok = (all(x in rt for x in checks9[2:]) and "RESCORE_SHA=" in rt and "#SBATCH --gres" not in rt
              and "-c 16 --mem=32G" in rt and 'test "$LCD_OUT" = "$H/rescored"' in rt
              and '"$PYTHON" -s -P -W ignore $H/lcd_rescore.py --done-only $D/nat/lcd.jsonl "$LCD_OUT" $RUNS' in rt
              and all(f'for S in {a}; do RUNS="$RUNS {b}' in rt for a, b in loops)
              and sum(len(a.split()) * len(b.split()) for a, b in loops) == 18)
        texts["rescore_run"] = rt
    except (OSError, ValueError):
        ok = False
    check("jobs", "jobs/rescore_run.sbatch (draft 9; draft 10: round 7 C's S3 and K's should-fix): passes check_script "
          "for a run; a CPU job (-c 16 --mem=32G, no GPU), the interpreter, environment and CODE_SHA checked, "
          "lcd_rescore.py's SHA-256 (RESCORE_SHA), python -P and --done-only, LCD_OUT $H/rescored, the 18 runs whose "
          "texts it rescores (3 outcome + 6 measuring + 3 short + 3 Llama + 3 whole)", ok)
    hp = os.path.join(J, "hashes_run.sbatch")
    printf = ("printf 'environment %s\\nqwen %s\\nllama %s\\ncode %s\\nqwen_listing %s\\nllama_listing %s\\n' "
              '"$E" "$Q" "$L" "$C" "$QL" "$LL" > "$LCD_OUT/hashes.txt"')
    try:
        lcd_submit.check_script(hp, "run")
        with open(hp) as f:
            ht = f.read()
        ok = ("Protocol v4 draft 11" in ht and "export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C" in ht and "-c 4 --mem=8G" in ht and "#SBATCH --gres" not in ht
              and "$PYTHON" not in ht and 'test "$LCD_SEED" = "-"' in ht
              and 'case "$LCD_OUT" in "$H/hashes_before"|"$H/hashes_after") ;;' in ht
              and "E=$(cd -P /projects/MLIRLab/mistill/envs/mistill && find . -type f -print0 | sort -z" in ht
              and "Q=$(cd -P /scratch/$USER/empty-trap-models/Qwen3-4B && find -L . -type f -print0" in ht
              and "L=$(cd -P /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct && find -L . -type f -print0" in ht
              and f"C=$({CODE_FIND})" in ht and printf in ht)
        texts["hashes_run"] = ht
    except (OSError, ValueError):
        ok = False
    check("jobs", "jobs/hashes_run.sbatch (draft 10; FACTS10.md section 3): passes check_script for a run; a CPU job "
          "(-c 4 --mem=8G, no GPU, no Python), LCD_SEED -, LCD_OUT hashes_before or hashes_after; the environment hashed "
          "without -L as measured, each model folder with -L, the code by the GPU scripts' CODE_SHA pipeline; the six "
          "lines written in HASHES' order", ok)
    if locked:
        check("locked", "every held-out script, jobs/rescore_run.sbatch and jobs/hashes_run.sbatch: no PENDING left "
              "(KEPT_SHA, REFSHIFT_SHA, RESCORE_SHA, CODE_SHA, QWEN_LIST, LLAMA_LIST filled), and each one's SHA-256 is "
              "lcd_read.SCRIPTS'",
              len(texts) == 15 and all(not UNFILLED.search(t) for t in texts.values())
              and all(lcd_read.SCRIPTS[k] == sha_of(os.path.join(J, f"{k}.sbatch")) for k in texts))
    else:
        left = sorted(k for k, t in texts.items() if UNFILLED.search(t))
        print(f"  (report) scripts still holding PENDING (filled at the lock; --locked checks): {', '.join(left) or 'none'}")
    for name, part, words in (("reh_more64_step", "step", ["split_lcd_reh.json", "9[0-9][0-9])"]),
                              ("reh_whole_run", "run", ["SPLIT=$R/split_lcd_reh.json", "n == 8", "9[0-9][0-9])",
                                                        'test "$LCD_OUT" = "$R/sub/whole_$LCD_SEED"', "--steps 8 ",  # ERRATA_draft10.md item 1
                                                        "--snapshot-every 1 "] + checks9
                               + listing("Qwen3-4B", "QWEN_LIST")),
                              ("reh_rescore_run", "run", ['test "$LCD_OUT" = "$R/sub/rescored10"', "$R/sub/whole_970",
                                                          "$R/sub/whole_969", "$R/sub/whole_966", "-P -W ignore $R/lcd_rescore.py "
                                                          "--done-only"] + checks9[2:]),
                              ("reh_hashes_run", "run", ['test "$LCD_OUT" = "$R/sub/hashes_after"',
                                                         'test "$LCD_SEED" = "-"', printf])):
        rp = os.path.join(J, f"{name}.sbatch")
        try:
            lcd_submit.check_script(rp, part)
            with open(rp) as f:
                rt = f.read()
            ok = all(x in rt for x in words)
            texts[name] = rt
        except (OSError, ValueError):
            ok = False
        check("jobs", f"jobs/{name}.sbatch (a rehearsal script): passes check_script for a {part}, rehearsal seeds and "
              "outputs only" + (", the held-out script's checks (drafts 9 and 10)"
                                if name in ("reh_whole_run", "reh_rescore_run") else ""), ok)
    first_ok = []
    for p in sorted(os.listdir(J)):
        if p.endswith(".sbatch"):
            with open(os.path.join(J, p)) as f:
                body = [x.strip() for x in f.read().splitlines() if x.strip() and not x.startswith("#")]
            first_ok.append((p, bool(body) and body[0].startswith("set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C")))
    check("jobs", "draft 11 (round 9 K): in every one of the " + str(len(first_ok)) + " scripts in jobs/, the first "
          "command is 'set -euo pipefail; export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C', before every check"
          + "".join(f" (not in {p})" for p, ok in first_ok if not ok), len(first_ok) == 19 and all(o for _, o in first_ok))
    cmd = lcd_submit.sbatch_cmd("evidence-lcd-held", 21, "/scratch/USER/evid/held/measure_21", ["-p", "gpu"])
    ex = [x for x in cmd if x.startswith("--export")]
    check("submit", "draft 11 (round 8 K's must-fix): the job's environment is exactly LCD_SEED, LCD_OUT and the "
          "locked PYTHON, with no ALL (so a BASH_ENV, LD_PRELOAD or PATH of the submitting shell is not passed: Slurm "
          "passes only the listed names, checked on Explorer)",
          ex == [f"--export=LCD_SEED=21,LCD_OUT=/scratch/USER/evid/held/measure_21,PYTHON={lcd_read.PYTHON_PATH}"])
    base = {"PYTHON": lcd_read.PYTHON_PATH}
    check("submit", "draft 11: BASH_ENV, ENV, LD_PRELOAD or LD_AUDIT set in the submitting shell: refused, naming it; "
          "unset (or empty): accepted",
          all(raises(lambda k=k: lcd_submit.check_env({**base, k: "/tmp/x"}), ValueError, words=f"{k} set") for k in
              ("BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT"))
          and lcd_submit.check_env({**base, "BASH_ENV": ""}) is None and lcd_submit.check_env(base) is None)
    print("the commands against the rehearsal's (round 6 C's N3)")
    for name, (src, k, vary) in REH_OF.items():
        try:
            with open(os.path.join(HERE, src)) as f:
                ref = numeric_calls(f.read())[k]
            mine = numeric_calls(texts.get(name, ""))
            ok = len(mine) == 1 and same_call(mine[0], ref, vary)
            why = "" if ok else f" (got {mine}, the rehearsal's {ref})"
        except (OSError, IndexError) as e:
            ok, why = False, f" ({src}: {e})"
        check("jobs", f"jobs/{name}.sbatch: its one command is {src}'s command {k + 1}, option for option, but "
              + ", ".join(sorted(VARY | set(vary))) + why, ok)
    if not (shutil.which("bash") and shutil.which("sha256sum")):
        print("  (report) bash or sha256sum is not on this machine: the written_by lines were not run here")
        return
    d = tempfile.mkdtemp(prefix="lcd_written_")
    run = os.path.join(d, "outcome_41")
    os.makedirs(os.path.join(run, "evals"))
    for rel, body in (("config.json", "{}"), ("evals/0000.json", '{"a": 1}'), ("written_by_111.sha256", "old\n")):
        with open(os.path.join(run, rel), "w") as f:
            f.write(body)
    env = {**os.environ, "LCD_OUT": run, "SLURM_JOB_ID": "4242"}
    r = subprocess.run(["bash", "-c", lcd_submit.WRITTEN_FOLDER], env=env, cwd=d, capture_output=True, text=True)
    lp = lcd_read.written_path(run, "4242", "run")
    try:
        with open(lp) as f:
            got = lcd_read.written_list(f.read(), lp)
    except (OSError, lcd_read.Bad):
        got = None
    check("jobs", "the folder line, run by bash: written_by_4242.sha256 lists config.json and evals/0000.json with "
          "their SHA-256, and not the earlier list written_by_111.sha256 (nor itself)",
          r.returncode == 0 and got == {"config.json": sha_of(os.path.join(run, "config.json")),
                                        "evals/0000.json": sha_of(os.path.join(run, "evals", "0000.json"))})
    one = os.path.join(d, "random_31.json")
    with open(one, "w") as f:
        f.write('{"made_with": {}}')
    env = {**os.environ, "LCD_OUT": one, "SLURM_JOB_ID": "4243"}
    r = subprocess.run(["bash", "-c", lcd_submit.WRITTEN_STEP], env=env, cwd="/", capture_output=True, text=True)
    lp = lcd_read.written_path(one, "4243", "step")
    try:
        with open(lp) as f:
            got = lcd_read.written_list(f.read(), lp)
    except (OSError, lcd_read.Bad):
        got = None
    check("jobs", "the step line, run by bash from another folder: random_31.json.written_by_4243.sha256 lists "
          "random_31.json with its SHA-256", r.returncode == 0 and got == {"random_31.json": sha_of(one)})


def t_rates():
    print("lcd_dedup.py reads numeric.py's rates layout (DEV_RESULTS.md section 5), written by make_synthetic.py")
    d = tempfile.mkdtemp(prefix="lcd_rates_")
    records = [(f"lcd-{k}", k % 3, 3 if k % 10 == 0 else 8) for k in range(1, 251)]
    p = os.path.join(d, "rates.json")
    ms.write_rates(p, records, "a" * 64)
    with open(p) as f:
        parts = sorted(json.load(f)["parts"])
    check("rates", "250 problems in 3 parts: from 0, from 100, from 200", parts == ["from 0", "from 100", "from 200"])
    b = lcd_dedup.base_rates(p, "a" * 64)
    check("rates", "counts read back: lcd-3 (0, 8); lcd-10 (1, 3); lcd-101 (2, 8), in the second part; lcd-250 (1, 3)",
          len(b) == 250 and b["lcd-3"] == (0, 8) and b["lcd-10"] == (1, 3) and b["lcd-101"] == (2, 8)
          and b["lcd-250"] == (1, 3))
    ms.write_rates(os.path.join(d, "look.json"), records, "a" * 64, layout="look")
    check("rates", "draft 4's assumed look layout: stops", stops(lambda: lcd_dedup.base_rates(os.path.join(d, "look.json"),
                                                                                             "a" * 64)))
    check("rates", "made_with names another lcd.jsonl: stops", stops(lambda: lcd_dedup.base_rates(p, "b" * 64)))
    ms.write_rates(os.path.join(d, "twice.json"), records + [("lcd-5", 1, 8)], "a" * 64)
    check("rates", "an id in two parts: stops", stops(lambda: lcd_dedup.base_rates(os.path.join(d, "twice.json"),
                                                                                  "a" * 64)))
    ids = [f"p{k}" for k in range(1, 31)]
    base = {f"p{k}": ((1, 8) if k <= 15 else (0, 3) if k == 16 else (0, 8)) for k in range(1, 31)}
    counts = {"problems": 30, "sometimes right": 15, "never right, at least half answered": 14,
              "never right, under half answered": 1, "development": 4, "held-out": 10, "unused never right": 0,
              "training": 16}
    check("rates", "membership at small counts: 30 = 15 + 1 + 0 + 4 + 10, training 16",
          lcd_dedup.membership(ids, base, ids[:16], ids[16:20], ids[20:30], counts) == counts)
    check("rates", "a sometimes-right problem among the held-out probes: stops",
          stops(lambda: lcd_dedup.membership(ids, base, ids[:16], ids[16:20], ids[20:29] + ["p5"], counts)))


def t_bootstrap():
    print("family-cluster bootstrap against a brute-force count")
    y = np.array([1, 1, 0, 0, 0, 0])
    fam = ["a", "b", "c", "c", "d", "e"]
    W = lcd_read.boot_weights(y, fam, draws=300)
    check("boot", "(regression) a family's two probes always carry the same weight", np.all(W[:, 2] == W[:, 3]))
    check("boot", "the 2 families holding a solved probe are drawn 2 times in all", np.all(W[:, [0, 1]].sum(1) == 2))
    check("boot", "the 3 other families are drawn 3 times in all", np.all(W[:, 2] + W[:, 4] + W[:, 5] == 3))
    s = np.array([48, 16, 16, 0, 0, 32]) / 64
    fast = lcd_read.draw_areas(s, y, W)
    brute = []
    for w in W:
        P = [s[i] for i in range(6) if y[i] for _ in range(int(w[i]))]
        N = [s[i] for i in range(6) if not y[i] for _ in range(int(w[i]))]
        brute.append(np.mean([1.0 if p > q else .5 if p == q else 0.0 for p in P for q in N]))
    check("boot", "every draw's area equals the area over the drawn multiset", np.allclose(fast, brute))
    Ws = lcd_read.boot_weights(y, [str(k) for k in range(6)], draws=300)
    check("boot", "single-probe families: solved drawn 2, unsolved 4, in every draw",
          np.all(Ws[:, :2].sum(1) == 2) and np.all(Ws[:, 2:].sum(1) == 4))


def t_permutation():
    print("family permutation test against direct recomputation of the areas")
    y = np.array([1, 1, 0, 0, 0, 0])
    fam = ["a", "b", "c", "c", "d", "e"]
    P = lcd_read.perm_swaps(fam, perms=300)
    check("perm", "(regression) a family's two probes are always swapped together; every entry is 0 or 1",
          np.all(P[:, 2] == P[:, 3]) and set(np.unique(P).tolist()) <= {0.0, 1.0})
    share = P.mean(0)
    check("perm", "each family is swapped in 35% to 65% of 300 permutations (probability 1/2)",
          np.all((share > .35) & (share < .65)))
    check("perm", "another seed draws other permutations (equal by chance 2^-1500): the seed matters",
          not np.array_equal(P, lcd_read.perm_swaps(fam, perms=300, seed=2)))
    check("perm", "the reader's permutations use seed 1 and 4,000 draws", (lcd_read.PERM_SEED, lcd_read.PERMS) == (1, 4000))
    head = lcd_read.perm_swaps([str(k) for k in range(12)])[:4]
    TEXTS["perm_seed1_head"] = "".join(" ".join(str(int(v)) for v in row) + "\n" for row in head)
    look = [np.array(v) / 64 for v in ([48, 16, 16, 0, 0, 32], [32, 32, 32, 16, 0, 0], [16, 0, 0, 0, 16, 0])]
    rival = [np.array(v) / 64 for v in ([16, 32, 0, 16, 48, 0], [0, 48, 16, 16, 32, 0], [32, 16, 16, 0, 0, 16])]
    for ranked, riv, what in ((False, rival, "scores"),
                              (True, [3 - 10 * v for v in rival], "mid-ranks, the rival reversed and rescaled")):
        d, st = lcd_read.perm_stats(look, riv, y, P, ranked=ranked)
        check("perm", f"{what}: the observed statistic is the look's mean area less the rival's (the algebra)",
              near(d, lcd_read.mean_area(look, y) - lcd_read.mean_area(riv, y), 1e-12))
        tr = lcd_read.midranks if ranked else (lambda v: v)
        a0, b0 = [tr(v) for v in look], [tr(v) for v in riv]
        brute = []
        for p in P:
            s = p == 1
            brute.append(lcd_read.mean_area([np.where(s, b, a) for a, b in zip(a0, b0)], y)
                         - lcd_read.mean_area([np.where(s, a, b) for a, b in zip(a0, b0)], y))
        brute = np.array(brute)
        check("perm", f"{what}: every permutation's statistic equals the areas recomputed after its swaps (the algebra)",
              np.allclose(st, brute, rtol=0, atol=1e-12))
        _, pb, pw = lcd_read.perm_test(look, riv, y, P, ranked=ranked)
        check("perm", f"{what}: p = (1 + permutations at least as extreme, counted directly) / 301, each side",
              near(pb, (1 + np.sum(brute >= d - 1e-12)) / 301) and near(pw, (1 + np.sum(brute <= d + 1e-12)) / 301))
        _, pb2, pw2 = lcd_read.perm_test(riv, look, y, P, ranked=ranked)
        check("perm", f"{what}: antisymmetry, p+(look, rival) = p-(rival, look) and p-(look, rival) = p+(rival, look)",
              pb == pw2 and pw == pb2)
    check("perm", "mid-ranks of 0, 0, .5, 1, 1, 1: 1.5, 1.5, 3, 5, 5, 5, over 6",
          np.allclose(lcd_read.midranks([0, 0, .5, 1, 1, 1]), np.array([1.5, 1.5, 3, 5, 5, 5]) / 6))
    v = np.array([0, 0, .5, 1, 1, 1, .25])
    check("perm", "mid-ranks are unchanged by the scale null's maps 1 - (1 - x)^4 and x^4",
          np.array_equal(lcd_read.midranks(v), lcd_read.midranks(1 - (1 - v) ** 4))
          and np.array_equal(lcd_read.midranks(v), lcd_read.midranks(v ** 4)))


# ---------------------------------------------------------------- the 6-probe case, worked by hand
def t_hand6():
    print("""hand case: 6 analysed probes p1-p6, p1 and p2 solved, p3 and p4 one family; 386 kept probes excluded
(update-0 pass in two seeds); 4 removed by deduplication. Look levels (passing replies of 64):
  seed 21: 48 16 | 16 0 0 32   pairs p1: 1+1+1+1 = 4;   p2: .5+1+1+0 = 2.5;  area 6.5/8 = .8125, ties 1/8
  seed 22: 32 32 | 32 16 0 0   pairs p1: .5+1+1+1 = 3.5; p2: 3.5;            area 7/8 = .875,   ties 2/8
  seed 23: 16 0  | 0 0 16 0    pairs p1: 1+1+.5+1 = 3.5; p2: .5+.5+0+.5 = 1.5; area 5/8 = .625, ties 4/8
  mean (.8125 + .875 + .625)/3 = 2.3125/3 = .770833; every other method is flat: area .5, ties 1""")
    look = {21: [48, 16, 16, 0, 0, 32], 22: [32, 32, 32, 16, 0, 0], 23: [16, 0, 0, 0, 16, 0]}
    text, res, code, s = case("hand6", n_pos=2, n_neg=4, n_excl=386, pairs=[(2, 3)], levels={"look": look})
    a = res["areas"]["look"]["seeds"]
    check("hand6", "seed 21: area .8125, ties .125", near(a[21][0], .8125) and near(a[21][1], .125))
    check("hand6", "seed 22: area .875, ties .25", near(a[22][0], .875) and near(a[22][1], .25))
    check("hand6", "seed 23: area .625, ties .5", near(a[23][0], .625) and near(a[23][1], .5))
    check("hand6", "mean 2.3125/3", near(res["areas"]["look"]["mean"], 2.3125 / 3))
    check("hand6", "matched short run flat: .5 with ties 1 in every seed",
          all(near(v[0], .5) and near(v[1], 1.0) for v in res["areas"]["short"]["seeds"].values()))
    check("hand6", "n_h 392, e 386, n 6, m 2", (res["n_h"], res["e"], res["n"], res["m"]) == (392, 386, 6, 2))
    check("hand6", "5 family clusters, 2 holding a solved probe", (res["families"], res["families_pos"]) == (5, 2))
    check("hand6", "read, exit 0", res["status"] == "read" and code == 0)


# ---------------------------------------------------------------- one case per reading (H1), and Holm
def s_design(level):
    a = lv(32, 0)
    a[N_POS:N_POS + 8] = level  # 8 unsolved probes
    return a


VARIED = (np.arange(N_POS + N_NEG) * 7) % 65
ONE, TINY = (1.0, 1.0), (1 / 4001, 1 / 4001)  # p values worked out in the module's docstring


def t_reading_cases():
    designs = [("beats", PERFECT, FLAT, "Beats", (.5, .5, .5), (TINY, ONE, "p+ 1/4001, p- 1")),
               ("loses", FLAT, PERFECT, "Loses", (-.5, -.5, -.5), (ONE, TINY, "p+ 1, p- 1/4001")),
               ("loses_small", s_design(40), s_design(24), "Loses", None,
                (ONE, (0.0, .0249), "p+ 1, p- below .025 (about .004)")),
               ("matches", VARIED, VARIED, "Matches", (0.0, 0.0, 0.0), (ONE, ONE, "p+ 1, p- 1")),
               ("notworse", PERFECT, with_at(PERFECT, 0, 0), "Not worse by more than .05", (.05, 0.0, .15),
                ((.4, .6), ONE, "p+ between .4 and .6, p- 1")),
               ("notshown", with_at(PERFECT, 0, 0), PERFECT, "Not shown to differ", (-.05, -.15, 0.0),
                (ONE, (.4, .6), "p+ 1, p- between .4 and .6"))]
    out = {}
    for name, look, short, want, ends, (pb_in, pw_in, pdesc) in designs:
        lev = {"look": look, "short": short}
        if name == "loses":
            lev["llama"] = PERFECT  # H2 then loses too: its wording depends on the measured cost ratio
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels=lev)
        r = res["tests"]["H1"]
        check(name, f"H1 reads {want}", r["reading"] == want)
        check(name, "H1 is confirmatory (it is first)", r["confirmatory"] is True)
        if ends:
            check(name, f"difference {ends[0]:+.3f}, interval {ends[1]:+.3f} to {ends[2]:+.3f}",
                  near(r["diff"], ends[0], 1e-12) and near(r["L"], ends[1], 1e-12) and near(r["U"], ends[2], 1e-12))
        check(name, f"permutation test: {pdesc}",
              pb_in[0] - 1e-12 <= r["p_better"] <= pb_in[1] + 1e-12
              and pw_in[0] - 1e-12 <= r["p_worse"] <= pw_in[1] + 1e-12)
        if want != "Beats":
            check(name, "the gate fails: H3 and H2 are exploratory",
                  not res["tests"]["H3"]["confirmatory"] and not res["tests"]["H2"]["confirmatory"])
        out[name] = (text, res)
    text, res = out["loses_small"]
    r = res["tests"]["H1"]
    check("loses_small", "difference -8/370; -.05 < L and U < 0",
          near(r["diff"], -8 / 370, 1e-12) and -.05 < r["L"] < r["U"] < 0)
    check("loses_small", 'printed as "Loses (worse, by less than .05)", with the interval\'s coverage flag',
          "Loses (worse, by less than .05)" in line_with(text, "H1 ") and "0.930, nominal .95" in line_with(text, "H1 "))
    text, res = out["notworse"]
    check("notworse", "the reading rests on the interval, so its null coverage (.930 here) is printed beside it, at the "
          "planned design with its Monte Carlo error (round 5 A's S6)",
          "coverage of 0 under section 7.1's null at the planned design (1,000 sets, about +-.016) was 0.930"
          in line_with(text, "H1 "))
    check("notworse", "the interval line names the planned design, not this m and n",
          "at the planned design (n = 760, m = 53; 1,000 sets, about +-.016), not at this m and n: 0.930 (nominal .95)"
          in line_with(text, "interval (reported"))
    text, res = out["notshown"]
    check("notshown", "stopping at H1: H3 still computed and Beats, marked [exploratory]",
          res["tests"]["H3"]["reading"] == "Beats" and "[exploratory]" in line_with(text, "H3 "))
    check("notshown", "Not shown to differ claims no bound: no coverage flag", "coverage" not in line_with(text, "H1 "))
    text, res = out["loses"]
    check("loses", "bar (a) fails (look .5 < .70) and the override is printed without H1's sentence",
          res["bars"]["a"] == "fails" and res["bars"]["override"] and "a difficulty score" in text
          and "overrides H1" not in text)
    check("loses", "measured cost ratio Llama/look = 300/170", near(res["cost"]["llama/look"], 300 / 170))
    check("loses", 'H2 loses with Llama the costlier: "Cheaper but worse."',
          res["tests"]["H2"]["reading"] == "Loses" and '"Cheaper but worse."' in text)
    check("loses", "the whole run not beaten, so the abstract's sentence carries both measured costs, on the named GPU "
          "(draft 8: its type and constraint)",
          "beside both measured costs: look 170.0, whole run 270.0 (minutes a seed on syngpu by constraint syngpu@80g)"
          in text)
    text, res = out["beats"]
    check("beats", "H1, H3, H2 all Beats and confirmatory; bars hold; no override",
          all(res["tests"][t]["reading"] == "Beats" and res["tests"][t]["confirmatory"] for t in ("H1", "H3", "H2"))
          and res["bars"]["a"] == "holds" and not res["bars"]["override"])
    lh3, lh2 = res["tests"]["H3"]["levels"], res["tests"]["H2"]["levels"]
    check("beats", "Holm: H3 at .0125 both ways; H2 at .025 (look better) and not reached (rival better)",
          near(lh3["better"], .0125) and near(lh3["worse"], .0125) and near(lh2["better"], .025) and lh2["worse"] == 0
          and "Holm's levels 0.0125 (look better), 0.0125 (rival better)" in line_with(text, "H3 ")
          and "Holm's levels 0.0250 (look better), not reached (rival better)" in line_with(text, "H2 ")
          and "Holm's levels" not in line_with(text, "H1 "))
    check("beats", "H1's sentence names the training set",
          "the problems the model sometimes solves (1,754, plus 4 never solved and mostly unanswered)"
          in after(text, "H1 ("))
    check("beats", "known defect 1 (both round 7 reviews; K's must-fix): H1's Abstract sentence itself says what fixed "
          "means, a greedy reply passing within 1,024 tokens",
          after(text, "H1 (").startswith("   wording: Abstract: before any weight update, the look ranks held-out "
                                         "never-right problems")
          and "fixes them (a greedy reply passing within 1,024 tokens), better than a short training run of the same "
              "model that spends the same replies." in after(text, "H1 ("))
    check("beats", "the reported whole-run rival (flat) is beaten", res["reported"]["whole"]["reading"] == "Beats")
    check("beats", "whole_greedy (flat at 1) is beaten: p+ = 1/4001 by the docstring's bound",
          res["reported"]["whole_greedy"]["reading"] == "Beats" and near(res["reported"]["whole_greedy"]["p_better"],
                                                                        1 / 4001))
    check("beats", "the look/whole cost ratio is 170/270; look/outcome 170/120",
          near(res["cost"]["look/whole"], 170 / 270) and near(res["cost"]["look/outcome"], 170 / 120))
    check("beats", "the costs line (draft 10; round 7 C's S1): each part's completed job and its continuations summed, "
          "on the named GPU (type, constraint and Features) and its nodes, then the sentence on what is summed, with no "
          "failed attempt",
          "costs (measured minutes a seed on syngpu by constraint syngpu@80g on nodes synnode1, synnode2, each part's "
          "completed job and its continuations summed; seeds counted): Qwen outcome run 120.0 (3 seeds)" in text
          and line_with(text, "  a part cut off at its time limit continues in its next job, so its completed job and "
                              "those continuations are its cost (section 3; draft 10, round 7 C's S1); failed attempts "
                              "are listed apart: ").endswith("listed apart: none")
          and "of which" not in line_with(text, "costs (measured")
          and res["failed_minutes"] == {} and res["failed_jobs"] == [])
    check("beats", "draft 9 (round 6 K's M1): the addendum line prints E[m] at the length check's c = 16 beside the "
          "decision's: 16 x 392 x 48 / (150 x 62) = 301,056/9,300 = 32.37, printed 32.4",
          near(res["E_m_length_check"], round(301056 / 9300, 6))  # lcd_c.expected_m rounds to 6 places (errata 1)
          and "and 32.4 at the length check's c = 16, the locked training regime's (section 2: the two seed-1 checks "
              "differ in training set and code; run-to-run spread unknown)" in line_with(text, "addendum: "))
    h1 = line_with(text, "H1 ")
    check("beats", "draft 9 (round 6 K's nit): each test's line carries the outcome's answered share at H by seed",
          h1.endswith("[the outcome read at 1,024 tokens (section 2); its answered share at H by seed: seed 41 1.000; "
                      "seed 42 1.000; seed 43 1.000]")
          and "its answered share at H by seed: seed 41 1.000" in line_with(text, "H3 ")
          and "its answered share at H by seed: seed 41 1.000" in line_with(text, "H2 "))
    al = line_with(text, "answered share at H = 100")
    check("beats", "the answered share at H, by outcome seed, over the 392 kept probes (draft 8; FACTS8.md section 3): "
          "every greedy reply answered, 1.000 each",
          "of the outcome's greedy replies over the n_h = 392 kept probes, by seed (a report, not a test" in al
          and al.endswith("seed 41 1.000; seed 42 1.000; seed 43 1.000")
          and res["answered_H"] == {41: 1.0, 42: 1.0, 43: 1.0})
    check("beats", "section 9 printed: its header, the probe-level variants, the development-linked variants",
          line_at(text, "exploratory (section 9") >= 0 and line_at(text, "  H1, probe level") >= 0
          and line_at(text, "  H2, held-out probes linked to a development probe") >= 0)
    check("beats", "the output carries no hash of lcd_read.py or lcd_c.py (section 7.7)",
          sha_of(lcd_read.__file__) not in text and sha_of(lcd_c.__file__) not in text)
    jl = line_with(text, "jobs (section 6)")
    check("beats", "jobs line (draft 10): 42 recorded jobs (39 run jobs, rescoring, two hashes jobs), 48 in the export; "
          "no hand entry; one other project's job, 12720900 mistill-eval, listed; the held arrays, the rescoring job "
          "and the hashes jobs accepted",
          jl.startswith("jobs (section 6): 42 recorded jobs reconciled by job id with the scheduler export (48 jobs); ")
          and "hand entries (each an attempt; its GPU type not taken from it): none;" in jl
          and jl.endswith("listed, not read): 1: 12720900 mistill-eval")
          and res["jobs"] == {"recorded": 42, "hand": [], "others": [("12720900", "mistill-eval")]})
    cl = line_with(text, "code and environment (section 7.4; draft 10)")
    check("beats", "draft 10 (FACTS10.md section 3): the code line names CODE_SHA, the hashes jobs before (12720000) and "
          "after (12720041) the runs, and the locked values",
          f"checks CODE_SHA {ms.SYN_HASHES['code']}" in cl
          and "the full content hashes before the runs (job 12720000) and after them (job 12720041) are checked against "
              f"environment {ms.SYN_HASHES['environment']}, qwen {ms.SYN_HASHES['qwen']}" in cl)
    check("beats", "the 100-update check's minutes beside the export's (round 5 A's N2)",
          "100-update check job 12714432, 118.0 minutes (scheduler export 118.0)" in text and "DIFFERS" not in text)
    check("beats", "the rescoring line says it is reported only, and (draft 10) that every run was done when it ran; it "
          "is counted (its job after every run, its file in its list, made by RESCORE_SHA's lcd_rescore.py)",
          "  rescoring (section 7.5; reported only, the readings use the in-run scores) agrees with the in-run scores on "
          "999 of 1000 replies (0.9990); runs not done when it ran, so not rescored (draft 10): none" in text
          and "NOT COUNTED" not in text)


def t_holm_cases():
    text, res, code, s = case("holm_h2", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT, "shuffled": PERFECT})
    h2, h3 = res["tests"]["H2"], res["tests"]["H3"]
    check("holm_h2", "H2 Beats at Holm's .0125 (first in the step-down), confirmatory; not reached the other way",
          h2["reading"] == "Beats" and h2["confirmatory"] and near(h2["levels"]["better"], .0125)
          and h2["levels"]["worse"] == 0)
    check("holm_h2", "H3 (the shuffled look equal to the look): p+ = p- = 1, L = U = 0, Matches at .025 / .0125, "
          "confirmatory", h3["reading"] == "Matches" and h3["confirmatory"] and h3["p_better"] == 1.0
          and h3["p_worse"] == 1.0 and near(h3["levels"]["better"], .025) and near(h3["levels"]["worse"], .0125))
    check("holm_h2", "wordings: H3 'A sharpening forecast'; H2 Better than a finished Llama run, cost ratio 1.76 on the "
          "named GPU",
          '"A sharpening forecast' in after(text, "H3 (")
          and "Better than a finished Llama-3.1-8B-Instruct run with Qwen's settings, at a measured cost ratio of 1.76 "
          "(Llama's whole run over the whole look, syngpu by constraint syngpu@80g)." in after(text, "H2 ("))
    text, res, code, s = case("h2_notworse", n_pos=N_POS, n_neg=N_NEG,
                              levels={"look": PERFECT, "llama": with_at(PERFECT, 0, 0)})
    h2 = res["tests"]["H2"]
    check("h2_notworse", "H3 Beats at .0125; H2 faces .025 with p+ between .4 and .6: not Beats; L = 0, U = .15",
          res["tests"]["H3"]["reading"] == "Beats" and near(h2["levels"]["better"], .025)
          and .4 < h2["p_better"] < .6 and near(h2["L"], 0.0, 1e-12) and near(h2["U"], .15, 1e-12))
    check("h2_notworse", "H2 reads Not worse by more than .05, confirmatory",
          h2["reading"] == "Not worse by more than .05" and h2["confirmatory"])
    check("h2_notworse", "the one-sided wording, with the cost ratio",
          '"Not shown to beat a finished run of another family; not worse by more than .05", at a measured cost '
          "ratio of 1.76" in text and "About as well as" not in text)
    check("h2_notworse", "the note that Llama's end share is tested on raw scores, found conservative",
          "Llama's end share is tested on raw scores, which section 7.1's scale null found conservative" in text)


def t_orders():
    text, res, code, s = case("order_h1h2", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, c=12, c200=10)
    check("order_h1h2", "c 12, c200 10 at n_h 392, n_v 150: step 3, H = 100, order H1, H2",
          res["H"] == 100 and res["order"] == ["H1", "H2"])
    check("order_h1h2", "H2 alone after H1: Holm's family of one, level .025; confirmatory after H1 beats; H3 Beats "
          "but exploratory", res["tests"]["H2"]["confirmatory"] and near(res["tests"]["H2"]["levels"]["better"], .025)
          and not res["tests"]["H3"]["confirmatory"] and "levels" not in res["tests"]["H3"]
          and res["tests"]["H3"]["reading"] == "Beats" and "[exploratory]" in line_with(text, "H3 "))
    text, res, code, s = case("horizon200", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, c=12, c200=16)
    check("horizon200", "c200 16 >= F30 15: H = 200, order H1, H3, H2; the 200-update check bound to its job, its "
          "minutes beside the export's (236.0)",
          res["H"] == 200 and res["order"] == ["H1", "H3", "H2"] and res["tests"]["H1"]["reading"] == "Beats"
          and "200-update check job 12716272, 236.0 minutes (scheduler export 236.0)" in text)


def t_bars_and_voids():
    text, res, code, s = case("m_equals_n", n_pos=N_POS, n_neg=0, n_excl=372, levels={"look": lv(48, 16, N_POS, 0)})
    check("m_equals_n", "m = n: void, exit 1; bars print void; no difficulty-score sentence",
          res["status"] == "void" and code == 1 and res["bars"]["a"] == "void" and "bar (b): void" in text
          and "difficulty score" not in text)
    text, res, code, s = case("m_zero", n_pos=0, n_neg=N_NEG, levels={"look": lv(48, 16, 0, N_NEG)})
    check("m_zero", "m = 0: void, exit 1", res["status"] == "void" and code == 1 and "m = 0 or m = n" in text)
    text, res, code, s = case("barb_fail", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT, "heat05": PERFECT})
    check("barb_fail", "T = .5 matches the look: not beaten; the others beaten",
          not res["bars"]["b"]["heat05"] and all(res["bars"]["b"][k] for k in lcd_read.BAR_B if k != "heat05"))
    check("barb_fail", "override names T = .5, notes its raw-score test, and overrides H1's Beats sentence",
          res["bars"]["override"] and "rivals not beaten: T = .5 (T = .5 tested on raw scores, which section 7.1's "
          "scale null found conservative)" in text and "overrides H1" in text)
    check("barb_fail", "H1's Abstract sentence is itself marked overridden",
          "[overridden: bars (a) and (b) do not both hold" in after(text, "H1 ("))
    text, res, code, s = case("bar_a_null", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              consts={"bar_a": None})
    check("bar_a_null", "bar (a) not applied when unconfirmed", res["bars"]["a"] == "not applied")
    text, res, code, s = case("late", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT, "heat05": PERFECT},
                              tamper=[("late",)])
    check("late", "a held-out job (12720001) before the timestamp: every test exploratory, even H1's Beats (the hashes "
          "job before it, 14:00, reads no probe and is not listed)",
          res["late"] == ["held-out jobs submitted before the public timestamp: 12720001"]
          and not any(res["tests"][t]["confirmatory"] for t in ("H1", "H3", "H2")))
    check("late", "the override sentence is marked exploratory",
          "[exploratory]" in line_with(text, '   Abstract: the look is called "a difficulty score"'))
    banner = line_at(text, "EVERY RESULT BELOW IS EXPLORATORY")
    firsts = [line_at(text, x) for x in ("aggregate training effects", "answered share at H", "held-out probes",
                                         "excluded e =", "ROC areas", "test (decides", "interval (reported",
                                         "primary tests", "secondary bars", "reported rival", "costs (measured",
                                         "exploratory (section 9")]
    check("late", "one banner, before the outcome, the answered share, areas, intervals, tests, bars, costs and "
          "section 9", banner >= 0 and all(k > banner for k in firsts))
    text, res, code, s = case("no_timestamp", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("no_timestamp",)])
    check("no_timestamp", "no timestamp record: every result exploratory, under the banner",
          res["late"] == ["no public timestamp record"] and not res["tests"]["H1"]["confirmatory"]
          and line_at(text, "EVERY RESULT BELOW IS EXPLORATORY") >= 0)
    for name, words in (("ts_other_addendum", "the public timestamp does not post this addendum"),
                        ("ts_other_bundle", "the public timestamp does not post this lock bundle")):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[(name,)])
        check(name, f"{words}: every result exploratory", res["late"] == [words]
              and not res["tests"]["H1"]["confirmatory"] and res["status"] == "read")
    text, res, code, s = case("other_gpu", n_pos=N_POS, n_neg=N_NEG, levels={"look": FLAT, "llama": PERFECT},
                              consts={"gpu": "OTHER-GPU"})
    check("other_gpu", "no job on the fixed GPU type: no cost ratio and no cost claim in H2's wording",
          res["cost"]["llama/look"] is None and "no cost claim" in text and "Cheaper" not in text)
    text, res, code, s = case("refshift_like", n_pos=N_POS, n_neg=N_NEG, refshift_scale=10,
                              levels={"look": PERFECT, "refshift": PERFECT})
    r = res["bars"]["detail"]["refshift"]
    check("refshift_like", "a reference shift ranking like the look on a 10x scale: mid-ranks equal, p+ = p- = 1, "
          "Matches, not beaten", r["p_better"] == 1.0 and r["p_worse"] == 1.0 and r["reading"] == "Matches"
          and not res["bars"]["b"]["refshift"] and "rivals not beaten: reference shift" in text)


def t_invalid():
    text, res, code, s = case("invalid", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("unreadable", "llama", 45), ("nan", "refshift", 22), ("heat", "heat05", 64),
                                      ("unpaired", "shuffled", 22), ("absent", "llama", 44), ("inf", "refshift", 23),
                                      ("foreign_problem", "whole", 72), ("model_base", "whole", 73),
                                      ("like", "shuffled", 23)])
    f = res["failed"]
    check("invalid", "failed: Llama 44 (absent) and 45 (not JSON), reference shift 22 (NaN) and 23 (1e999), T = .5 "
          "seed 64 (heat .7), shuffled 22 (unpaired) and 23 (like), whole 72 and 73",
          set(f.get("llama", {})) == {44, 45} and set(f.get("refshift", {})) == {22, 23}
          and set(f.get("heat05", {})) == {64} and set(f.get("shuffled", {})) == {22, 23}
          and set(f.get("whole", {})) == {72, 73})
    check("invalid", "the reasons: absent from the manifest; not a finite number; a training update outside the "
          "split's training list; model (exact ids); like",
          "not all in the manifest" in f["llama"][44] and "not a finite number" in f["refshift"][23]
          and "outside the split's training list" in f["whole"][72] and "section 3 in model" in f["whole"][73]
          and "section 3 in like" in f["shuffled"][23])
    check("invalid", "no crash: read, exit 0", res["status"] == "read" and code == 0)
    check("invalid", "H1 Beats; H3 and H2 do not beat; both confirmatory (H1 beat), each counted as p = 1 in Holm's "
          "family", res["tests"]["H1"]["reading"] == "Beats" and res["tests"]["H3"]["reading"] is None
          and res["tests"]["H2"]["reading"] is None and res["tests"]["H2"]["confirmatory"]
          and res["tests"]["H3"]["confirmatory"] and near(res["tests"]["H3"]["levels"]["better"], .0125)
          and res["tests"]["H2"]["levels"]["better"] == 0)
    check("invalid", "bar (b): the reference shift and T = .5 not beaten; the reported whole run does not beat",
          not res["bars"]["b"]["refshift"] and not res["bars"]["b"]["heat05"]
          and res["reported"]["whole"]["reading"] is None)
    text, res, code, s = case("invalid_look", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("bad_value", "look", 21)])
    check("invalid_look", "a reply scored 2 in look 21: the look fails, so every test does not beat",
          all(res["tests"][t]["reading"] is None for t in ("H1", "H3", "H2")))
    check("invalid_look", 'the bars print "look failed: no reading", with no override and no difficulty score',
          res["bars"]["a"] == "no reading" and not any(res["bars"]["b"].values()) and not res["bars"]["override"]
          and "look failed: no reading" in text and "difficulty score" not in text)
    for name, tam in (("outcome_absent", ("absent", "outcome", 43)), ("outcome_bad", ("bad_value", "outcome", 42))):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[tam])
        check(name, "an outcome seed failed: void, exit 1", res["status"] == "void" and code == 1)
    text, res, code, s = case("swap", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[("swap_scores", 21)])
    f = res["failed"]
    check("swap", "look_21.json and shuffled_21.json swapped: both fail on made_with measured (noise_sums.pt)",
          "made_with measured is not the SHA-256 of measure_21/noise_sums.pt" in f.get("look", {}).get(21, "")
          and "made_with measured" in f.get("shuffled", {}).get(21, ""))
    check("swap", "so the look is incomplete: every test does not beat, and H3 cannot be flipped",
          all(res["tests"][t]["reading"] is None for t in ("H1", "H3", "H2")) and res["bars"]["a"] == "no reading")
    text, res, code, s = case("refshift_tie", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("refshift_other", 22)])
    f = res["failed"]
    check("refshift_tie", "reference shift 22 made from the shuffled look's run: it alone fails",
          set(f) == {"refshift"} and set(f["refshift"]) == {22} and "not look seed 22's" in f["refshift"][22])
    check("refshift_tie", "H1 Beats; bar (b) misses the reference shift, and the override names it",
          res["tests"]["H1"]["reading"] == "Beats" and not res["bars"]["b"]["refshift"]
          and "rivals not beaten: reference shift" in text)
    text, res, code, s = case("made_with_binding", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("old_made_with", "more64", 61), ("split_other", "heat07", 68),
                                      ("refshift_ref", 23)])
    f = res["failed"]
    check("made_with_binding", "exactly 64 more 61, T = .7 68 and reference shift 23 fail",
          {m: set(v) for m, v in f.items()} == {"more64": {61}, "heat07": {68}, "refshift": {23}})
    check("made_with_binding", "the reasons: lacks like; split not the kept split's; reference not lcd_ref.json's",
          "made_with keys are not numeric.py's (measured, rate, like, split, random, heat, n, seed, max_new): lacks "
          "like" in f["more64"][61]
          and "made_with split is not the SHA-256 of split_lcd_held_kept.json, the split the runs read" in f["heat07"][68]
          and "made_with reference is not the SHA-256 of lcd_ref.json fixed at the lock" in f["refshift"][23])
    check("made_with_binding", "H1 Beats; the override names the three, and notes the two raw-score rivals",
          res["tests"]["H1"]["reading"] == "Beats"
          and "rivals not beaten: 64 more starting replies, T = .7, reference shift (64 more starting replies, T = .7 "
          "tested on raw scores, which section 7.1's scale null found conservative)" in text)
    text, res, code, s = case("swap_end_sample", n_pos=N_POS, n_neg=N_NEG,
                              levels={"look": PERFECT, "llama": lv(40, 8)}, tamper=[("swap_end_sample",)])
    f = res["failed"]
    check("swap_end_sample", "end_sample.json exchanged between whole 71 and Llama 44 after their lists (round 5 A's "
          "S2): exactly those two fail, each on its job's list of written files",
          {m: set(v) for m, v in f.items()} == {"whole": {71}, "llama": {44}}
          and "whole_71/end_sample.json is not in the list of files its run job 12720034 wrote "
              "(whole_71/written_by_12720034.sha256)" in f["whole"][71]
          and "llama_44/end_sample.json is not in the list of files its run job 12720031 wrote" in f["llama"][44])
    check("swap_end_sample", "H1 Beats (its rival intact); H2 does not beat (Llama incomplete); read, exit 0",
          res["tests"]["H1"]["reading"] == "Beats" and res["tests"]["H2"]["reading"] is None
          and res["status"] == "read" and code == 0)


def t_jobs():
    text, res, code, s = case("jobs", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("two_completed", "short", 52), ("four_attempts", "heat07", 67),
                                      ("after_completed", "more64", 62), ("wrong_out", "random", 33)])
    f = res["failed"]
    check("jobs", "two completed jobs, four attempts, a job after the completed one and a completed job that wrote "
          "another path each fail their run (each reason found before the overlap check, draft 10)",
          "2 completed jobs for its run" in f.get("short", {}).get(52, "")
          and "4 jobs for its step" in f.get("heat07", {}).get(67, "")
          and "submitted after its completed job" in f.get("more64", {}).get(62, "")
          and "wrote random_33.json.other, not random_33.json" in f.get("random", {}).get(33, ""))
    check("jobs", "only those four runs fail", {m: set(v) for m, v in f.items()}
          == {"short": {52}, "heat07": {67}, "more64": {62}, "random": {33}})
    check("jobs", "H1's rival incomplete: H1 does not beat; bar (b) keeps only T = .5 and the reference shift",
          res["tests"]["H1"]["reading"] is None and res["status"] == "read" and code == 0
          and {k for k, v in res["bars"]["b"].items() if v} == {"heat05", "refshift"})
    text, res, code, s = case("dup_job", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[("dup_job_id",)])
    check("dup_job", "the submission record lists job 12720002 twice: void", res["status"] == "void" and code == 1
          and "job id 12720002 repeats" in text)
    text, res, code, s = case("costs", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("mixed_gpu", "look", 22), ("failed_rerun", "llama", 45)])
    c = res["cost"]
    check("costs", "draft 10 (round 7 C's S1): a failed attempt is outside the figures, whatever its GPU type: look "
          "170.0 over all 3 seeds (the counted jobs are on syngpu), so no 'over all' figure beside it",
          near(c["minutes"]["look"], 170.0) and c["seeds"]["look"] == 3 and not res["failed"]
          and "; look 170.0 (3 seeds);" in text and res["cost_any_gpu"]["look"] == (170.0, 3))
    check("costs", "Llama (300 + 300 + 300)/3 = 300.0 over 3 seeds, no continuation; ratio 300/170 = 1.7647, printed "
          "1.76",
          near(c["minutes"]["llama"], 300.0) and c["seeds"]["llama"] == 3 and near(c["llama/look"], 300 / 170)
          and "Llama end share 300.0 (3 seeds);" in text and "ratios: llama/look 1.76;" in text)
    check("costs", "the failed attempts listed apart, in PARTS order: Llama 45's 12720040 (40.0 minutes), then look 22's "
          "12720041 (5.0); failed_minutes by method",
          line_with(text, "  a part cut off at its time limit").endswith(
              "failed attempts are listed apart: Llama end share seed 45 run job 12720040 FAILED 40.0 minutes; look "
              "seed 22 measure job 12720041 FAILED 5.0 minutes")
          and res["failed_minutes"] == {"llama": 40.0, "look": 5.0} and res["failed_jobs"] == ["12720040", "12720041"])
    text, res, code, s = case("hand_entry", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("hand_entry", "look", 23)])
    check("hand_entry", "look 23's measuring job 12720008 recorded by a hand entry six hours later (round 5 A's M2): "
          "read, exit 0, no run fails; the hand entry listed",
          res["status"] == "read" and code == 0 and not res["failed"] and res["jobs"]["hand"] == ["12720008"]
          and "12720008 (look seed 23, measure; recorded 2026-12-20T15:00:00-05:00: sbatch timed out" in text)
    check("hand_entry", "its GPU type is not taken from it: look 170 over 2 seeds on syngpu, 170 over all 3 completed "
          "seeds, any GPU type",
          near(res["cost"]["minutes"]["look"], 170.0) and res["cost"]["seeds"]["look"] == 2
          and "; look 170.0 (2 seeds; 170.0 over all 3 completed seeds, any GPU type);" in text)


def t_draft8_cases():
    print("draft 8's reading cases: the answered share at H, and the constraint (FACTS8.md sections 2 and 3)")
    text, res, code, s = case("answered", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("unanswered", "outcome", 42)])
    check("answered", "outcome seed 42's first 98 negatives unanswered at H: 294/392 = .750; seeds 41 and 43 1.000",
          res["answered_H"] == {41: 1.0, 42: 0.75, 43: 1.0}
          and line_with(text, "answered share at H = 100").endswith("seed 41 1.000; seed 42 0.750; seed 43 1.000"))
    check("answered", "a report, not a test: the outcome is unchanged, so H1 still Beats; read, exit 0",
          res["tests"]["H1"]["reading"] == "Beats" and res["status"] == "read" and code == 0)
    text, res, code, s = case("no_constraint", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("no_constraint", "look", 22)])
    c = res["cost"]
    check("no_constraint", "look 22's measuring job 12720006 submitted without --constraint: not on the named GPU, so "
          "look 170 over 2 seeds, 170 over all 3 completed seeds beside it; no run fails",
          near(c["minutes"]["look"], 170.0) and c["seeds"]["look"] == 2 and not res["failed"]
          and "; look 170.0 (2 seeds; 170.0 over all 3 completed seeds, any GPU type);" in text
          and res["cost_any_gpu"]["look"] == (170.0, 3) and res["status"] == "read" and code == 0)


def t_draft9_cases():
    print("draft 9's reading cases: the job's script and folder, Features, requeues, the export window, the rebuilt "
          "jobs_prelock.json, the node and parts continued across jobs (round 6; FACTS9.md sections 2-3)")
    for name, tam, words in (
            ("script_other", ("script_other", "outcome", 41),
             f"held-out job 12720001 ran a script whose SHA-256 ({ms.SCRIPT_SHA['whole_run']}) is not the locked "
             f"jobs/outcome_run.sbatch's ({ms.SCRIPT_SHA['outcome_run']}) (section 7.4)"),
            ("workdir_other", ("workdir_other", "look", 22),
             "held-out job 12720006 ran in /scratch/USER/evid/code/math-other, not in the locked code folder "
             "/scratch/USER/evid/code/math-30d4394 (section 7.4)"),
            ("features_contradict", ("features_contradict", "look", 22),
             "held-out job 12720006's record contradicts itself: Features syngpu@40g (scontrol's echo of the "
             "constraint asked for) but its sbatch line's constraint is syngpu@80g (section 6)"),
            ("requeue_check", ("requeue_check",),
             "job 12714432 (evidence-lcd-train) of jobs_prelock.json has a run submitted or started at or after the "
             "lock (COMPLETED, submitted 2026-12-20T07:00:00-05:00, started 2026-12-20T07:00:00-05:00): a requeue "
             "after the lock, not in the submission record (section 6)"),
            ("prelock_narrow", ("prelock_narrow",),
             "jobs_prelock: the study's first job 12631583 is not listed, so the export it was built from does not "
             "reach back to the study's start (section 7.6's window begins 2026-12-10T00:00:00)"),
            ("prelock_edited", ("prelock_edited",),
             "jobs_prelock.json is not --prelock's output for the locked spec and export (section 7.6): it differs "
             "from the list --prelock builds from prelock_spec.json and sacct_lock.txt")):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[tam])
        check(name, f"integrity void ({words})", res["status"] == "void" and code == 1 and words in text)
    text, res, code, s = case("export_narrow", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("export_narrow",)])
    check("export_narrow", "the reading's export lacks the array 12631583 of jobs_prelock.json (round 6 C's M3): "
          "refused, exit 2, naming section 7.6's command",
          res["status"] == "refused" and code == 2
          and ("the scheduler export sacct_held.txt lacks 1 job(s) of jobs_prelock.json (12631583), so it does not "
               "cover the study's window: take it with section 7.6's command, " + lcd_read.SACCT_COMMAND) in text)
    text, res, code, s = case("node_other", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("node_other", "look", 22)])
    c = res["cost"]
    check("node_other", "look 22's measuring job ran on synnode9, not one of the named nodes (round 6 C's S1): read, "
          "exit 0, no run fails; look 170 over 2 seeds, 170 over all 3 completed seeds beside it",
          res["status"] == "read" and code == 0 and not res["failed"]
          and near(c["minutes"]["look"], 170.0) and c["seeds"]["look"] == 2
          and "; look 170.0 (2 seeds; 170.0 over all 3 completed seeds, any GPU type);" in text)
    text, res, code, s = case("timeouts", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("timeouts", "llama", 44)])
    c = res["cost"]
    check("timeouts", "Llama 44 continued across two TIMEOUTs at its 8-hour limit (draft 10: Llama's LIMITS entry): no "
          "run fails; its cost is its completed job and the continuations, (1260 + 300 + 300)/3 = 620.0, of which "
          "960/3 = 320.0 in continuations; no failed attempt; ratio 620/170 = 3.65",
          res["status"] == "read" and code == 0 and not res["failed"]
          and near(c["minutes"]["llama"], 620.0) and c["seeds"]["llama"] == 3
          and near(res["continued_minutes"]["llama"], 320.0) and res["failed_minutes"] == {}
          and "Llama end share 620.0 (3 seeds; of which 320.0 in continuations)" in text
          and "ratios: llama/look 3.65;" in text
          and ("at a measured cost ratio of 3.65 (Llama's whole run over the whole look, syngpu by constraint "
               "syngpu@80g)") in text)
    text, res, code, s = case("chains", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("cut_timeouts", "llama", 45), ("chain7", "llama", 46)])
    f = res["failed"]
    check("chains", "three TIMEOUTs under a lowered Timelimit of 01:40:00 (100 minutes, not Llama's 480) are attempts "
          "(4 > ATTEMPTS = 3); seven jobs in all fail the chain (7 > CHAIN = 6): Llama 45 and 46 fail, nothing else",
          {m: set(v) for m, v in f.items()} == {"llama": {45, 46}}
          and "4 jobs for its run that are not continuations" in f["llama"][45]
          and "7 jobs for its run (at most 6 in all, continuations included)" in f["llama"][46])
    check("chains", "H2's rival incomplete: H2 does not beat; read, exit 0",
          res["tests"]["H2"]["reading"] is None and res["status"] == "read" and code == 0)


def t_draft10_cases():
    print("draft 10's reading cases: one job a part at a time, every job's path, the full content hashes, the rescoring "
          "report's conditions (round 7; FACTS10.md sections 3 and 4)")
    text, res, code, s = case("overlap", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("overlap", "short", 52)])
    f = res["failed"]
    check("overlap", "short 52's FAILED job 12720040 (08:30, 60 minutes) still running when its completed job 12720017 "
          "starts at 09:00 (round 7 C's MF3): short 52 alone fails",
          {m: set(v) for m, v in f.items()} == {"short": {52}}
          and f["short"][52] == "its run jobs 12720040 and 12720017 ran at once (12720017 started "
                                "2026-12-20T09:00:00-05:00, before 12720040 ended 2026-12-20T09:30:00-05:00): one job a "
                                "part at a time (section 6)")
    check("overlap", "a failed run's jobs are outside the figures (failed_jobs 12720017, 12720040); H1's rival "
          "incomplete: H1 does not beat; read, exit 0",
          res["failed_jobs"] == ["12720017", "12720040"] and res["tests"]["H1"]["reading"] is None
          and res["status"] == "read" and code == 0)
    text, res, code, s = case("timeout_wrong_out", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("timeout_wrong_out", "llama", 45)])
    f = res["failed"]
    check("timeout_wrong_out", "Llama 45's continuation 12720040 (TIMEOUT at 480 minutes) given llama_45.other, its "
          "completed job the right path (round 7 K's must-fix): Llama 45 alone fails; H2 does not beat",
          {m: set(v) for m, v in f.items()} == {"llama": {45}}
          and f["llama"][45] == "its run job 12720040 (TIMEOUT, before the completed one) was given llama_45.other, "
                                "not llama_45: every job of a part writes its one path (section 6)"
          and res["tests"]["H2"]["reading"] is None and res["status"] == "read")
    for name, words in (
            ("hashes_differ",
             "the full content hashes after the runs (hashes_after/hashes.txt; section 7.4): hashes_after/hashes.txt "
             f"differs from the locked values: qwen {'0' * 64}, locked {ms.SYN_HASHES['qwen']}"),
            ("hashes_late",
             "the full content hashes before the runs (hashes_before/hashes.txt; section 7.4): job 12720000 did not end "
             "before the first other held-out job was submitted (2026-12-20T09:00:00-05:00)")):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[(name,)])
        check(name, f"integrity void ({words})", res["status"] == "void" and code == 1 and words in text)
    text, res, code, s = case("rescore_other_code", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT},
                              tamper=[("rescore_other_code",)])
    check("rescore_other_code", "an agreement file made by another lcd_rescore.py (round 7 C's S3): read, H1 still "
          "Beats; the rescoring line says NOT COUNTED and names both SHA-256",
          res["status"] == "read" and code == 0 and res["tests"]["H1"]["reading"] == "Beats"
          and ("  rescoring (section 7.5; reported only, the readings use the in-run scores) NOT COUNTED (made by an "
               f"lcd_rescore.py whose SHA-256 ({'1' * 64}) is not RESCORE_SHA ({ms.SYN_RESCORE})); its file says it "
               "agrees with the in-run scores on 999 of 1000 replies (0.9990)") in text)


# ---------------------------------------------------------------- lcd_rescore.py (section 7.5; FACTS9.md section 4)
def t_rescore():
    print("lcd_rescore.py (FACTS9.md section 4; draft 10: made_with, --done-only): rescoring with a stand-in scorer, "
          "kept and replaced outputs, refusals")
    d = tempfile.mkdtemp(prefix="lcd_rescore_")
    probs = os.path.join(d, "lcd.jsonl")
    with open(probs, "w") as f:
        f.write("".join(json.dumps({"id": i, "want": w}) + "\n" for i, w in (("p1", "A"), ("p2", "B"), ("p3", "C"))))

    def put(rel, obj):
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            json.dump(obj, f)
    put("runs/run_x/evals/0000.json", {"p1": {"right": 1, "answered": 1, "reply": "A"},
                                       "p2": {"right": 1, "answered": 1, "reply": "X"},
                                       "p3": {"right": 0, "answered": 1, "reply": "C"}})
    put("runs/run_x/samples/0002.json", {"p1": {"right": [1, 0], "answered": [1, 1], "tokens": [5, 5],
                                                "texts": ["A", "Z"]},
                                         "p2": {"right": [1, 1], "answered": [1, 1], "tokens": [5, 5],
                                                "texts": ["B", "B"]}})
    put("runs/run_x/end_sample.json", {"p1": {"right": [1], "answered": [1], "tokens": [5]}})
    put("runs/run_y/evals_long/0100.json", {"p3": {"right": 1, "answered": 1, "reply": "C"}})
    calls = []

    def paid(reply, row):
        calls.append(row["id"])
        return reply == row["want"]
    rx, ry, out = os.path.join(d, "runs/run_x"), os.path.join(d, "runs/run_y"), os.path.join(d, "rescored")

    def run(argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = lcd_rescore.main(argv, paid=paid, workers=2)
        return code, err.getvalue()
    code, _ = run([probs, out, rx, ry])
    with open(os.path.join(out, "rescore_agreement.json")) as f:
        ag = json.load(f)
    check("rescore", "8 replies, 6 agree: run_x evals 3 (p1 agrees; p2 X rescored 0 against 1; p3 C rescored 1 "
          "against 0), run_x samples 4 of 4, run_y evals_long 1 of 1; 8 scorer calls; exit 0",
          code == 0 and ag["replies"] == 8 and ag["agree"] == 6 and len(calls) == 8
          and ag["runs"] == {"run_x": {"replies": 7, "agree": 5}, "run_y": {"replies": 1, "agree": 1}}
          and ag["files"] == {"run_x/evals/0000.json": {"replies": 3, "agree": 1},
                              "run_x/samples/0002.json": {"replies": 4, "agree": 4},
                              "run_y/evals_long/0100.json": {"replies": 1, "agree": 1}})
    mw = {"problems": sha_of(probs), "lcd_rescore": sha_of(lcd_rescore.__file__), "numeric": "replaced in a test"}
    check("rescore", "draft 10 (round 7 K's should-fix): the agreement and every per-file copy carry made_with "
          "{problems, lcd_rescore, numeric 'replaced in a test'}; not_done [] without --done-only",
          ag["made_with"] == mw and ag["not_done"] == []
          and read_json(os.path.join(out, "run_x/evals/0000.json"))["made_with"] == mw)
    check("rescore", "end_sample.json listed as not rescored (no texts); the per-file copy holds in-run and rescored "
          "scores; the reader prints the agreement by run",
          ag["not_rescored"]["files"] == ["run_x/end_sample.json"]
          and read_json(os.path.join(out, "run_x/evals/0000.json"))["records"]["p2"]
          == {"in_run": [1], "rescored": [0]}
          and lcd_read.rescore_runs(ag) == "; by run: run_x 5 of 7, run_y 1 of 1")
    del calls[:]
    code, _ = run([probs, out, rx, ry])
    check("rescore", "the same command again: every output kept (its source's SHA-256 and made_with unchanged), 0 scorer "
          "calls", code == 0 and calls == [])
    put("runs/run_y/evals_long/0100.json", {"p3": {"right": 1, "answered": 1, "reply": "D"}})
    code, _ = run([probs, out, rx, ry])
    with open(os.path.join(out, "rescore_agreement.json")) as f:
        ag = json.load(f)
    check("rescore", "run_y's reply changed to D: only that file scored again (1 call); 5 of 8 agree, run_y 0 of 1",
          code == 0 and calls == ["p3"] and ag["agree"] == 5 and ag["replies"] == 8
          and ag["runs"]["run_y"] == {"replies": 1, "agree": 0})
    put("runs/run_z/evals/0000.json", {"p9": {"right": 1, "answered": 1, "reply": "A"}})
    put("other/run_x/evals/0000.json", {"p1": {"right": 1, "answered": 1, "reply": "A"}})
    for what, argv, words in (
            ("OUT inside a run folder", [probs, os.path.join(rx, "rescored"), rx, ry], "is inside the run folder"),
            ("OUT holding the run folders", [probs, os.path.join(d, "runs"), rx, ry], "is inside the run folder"),
            ("a probe the problems file lacks", [probs, os.path.join(d, "o2"), os.path.join(d, "runs/run_z")],
             "probe p9 is not in"),
            ("two run folders with one name", [probs, os.path.join(d, "o3"), rx, os.path.join(d, "other/run_x")],
             "two run folders are named run_x"),
            ("a run folder that does not exist", [probs, os.path.join(d, "o4"), os.path.join(d, "runs/run_w")],
             "does not exist"),
            ("too few arguments", [probs, os.path.join(d, "o5")], "usage:")):
        dst = argv[1]
        code, err = run(argv)
        check("rescore", f"{what}: refused, exit 2, nothing written",
              code == 2 and words in err and not os.path.exists(os.path.join(dst, "rescore_agreement.json")))
    print("draft 10: an output put there before the job is replaced; --done-only (round 7 C's S3, K's should-fix)")
    o6 = os.path.join(d, "o6")
    put("o6/run_x/evals/0000.json", {"source": "x", "source_sha256": sha_of(os.path.join(rx, "evals/0000.json")),
                                     "made_with": {"problems": "x"},
                                     "records": {"p1": {"in_run": [1], "rescored": [1]},
                                                 "p2": {"in_run": [1], "rescored": [1]},
                                                 "p3": {"in_run": [0], "rescored": [0]}}})
    del calls[:]
    code, _ = run([probs, o6, rx, ry])
    ag = read_json(os.path.join(o6, "rescore_agreement.json"))
    check("rescore", "a pre-seeded copy of run_x/evals/0000.json (its source's SHA-256, other made_with, claiming 3 of "
          "3) is scored again and replaced: 8 calls, 1 + 4 + 0 = 5 of 8 (a kept copy would give 3 + 4 + 0 = 7)",
          code == 0 and len(calls) == 8 and ag["agree"] == 5 and ag["replies"] == 8
          and read_json(os.path.join(o6, "run_x/evals/0000.json"))["made_with"] == mw)
    with open(os.path.join(rx, "done"), "w") as f:
        f.write("")
    del calls[:]
    o7 = os.path.join(d, "o7")
    code, _ = run(["--done-only", probs, o7, rx, ry])
    ag = read_json(os.path.join(o7, "rescore_agreement.json"))
    check("rescore", "--done-only with done in run_x only: run_y listed in not_done and not read; 7 replies, 5 agree, 7 "
          "calls",
          code == 0 and ag["not_done"] == ["run_y"] and ag["replies"] == 7 and ag["agree"] == 5 and len(calls) == 7
          and sorted(ag["runs"]) == ["run_x"])
    code, err = run(["--done-only", probs, os.path.join(d, "o8"), ry])
    check("rescore", "--done-only with no run holding done: refused, exit 2, nothing written",
          code == 2 and "no run folder holds done" in err
          and not os.path.exists(os.path.join(d, "o8", "rescore_agreement.json")))


def t_integrity_and_refusal():
    for name, tam, kw, words in (
            ("mismatch", ("mismatch",), {}, "does not match its SHA-256"),
            ("prelock_touch", ("prelock_touch",), {}, "before the lock, read held-out probes"),
            ("held_before_lock", ("held_before_lock",), {}, "held-out job 12720001 was submitted before the lock"),
            ("addendum_wrong", ("addendum_wrong",), {}, "not section 5's rule"),
            ("addendum_other_lcd_c", ("addendum_other_lcd_c",), {}, "written by another lcd_c.py"),
            ("check_job", ("check_job_wrong",), {}, "check100 job 12799999 is not jobs_prelock's 12714432"),
            ("check_config", ("check_config_wrong",), {}, "configuration differs from section 5's check in seed"),
            ("ref_changed", ("ref_changed",), {}, "(lcd_ref) is absent from the manifest or not the file fixed at the "
                                                  "lock"),
            ("check200_running", ("check200_running",), {"c200": 3},
             "jobs_prelock: the 200-update check job 12716272 is RUNNING at the lock, not a final state"),
            ("check200_failed", ("check200_failed",), {"c200": 3},
             "the check200 job 12716272 is read, but its state in jobs_prelock.json is FAILED, not COMPLETED"),
            ("no_base_rate", ("no_base_rate_role",), {}, "jobs_prelock: no job has the role base-rate"),
            ("base_rate_other", ("base_rate_other",), {},
             "the base-rate role is job 12799990 (base-rate, COMPLETED), not the base-rate job 12711767"),
            ("check_out", ("check_out_wrong",), {},
             "the config's check100 folder check100 is not jobs_prelock's check100 output path check100_elsewhere"),
            ("bundle_mismatch", ("bundle_mismatch",), {}, "lock bundle: its dedup_lcd.json is not the file fixed at "
                                                          "the lock"),
            ("unrecorded_job", ("unrecorded_job",), {},
             "job 12729999 (evidence-lcd-held) in the scheduler export is not in the submission record"),
            ("unexported_job", ("unexported_job",), {},
             "held-out job 12720002 is in the submission record and not in the scheduler export"),
            ("prelock_unlisted", ("prelock_unlisted",), {},
             "study job 12718000 (evidence-lcd-train), submitted before the lock, is not in jobs_prelock.json"),
            ("rescore_into_run", ("rescore_into_run",), {},
             "rescoring job 12720040 writes into outcome_41, which holds or is a configured run path (outcome_41)"),
            ("recorded_late", ("recorded_late",), {},
             "held-out job 12720003 was recorded 30.0 minutes after its Submit in the scheduler export"),
            ("renamed_job", ("renamed_job",), {},
             "job 12729998 (misc) in the scheduler export is not in the submission record, and it is a study job "
             "submitted after the lock"),
            ("evidence_name_elsewhere", ("evidence_name_elsewhere",), {},
             "job 12729997 (evidence-w2s) in the scheduler export is not in the submission record"),
            ("held_unlisted", ("held_unlisted",), {},
             "study job 12631591_[0-49] (evidence-chq), submitted before the lock, is not in jobs_prelock.json"),
            ("held_released", ("held_released",), {},
             "the held array 12631591 (evidence-chq) has a row that ran: 12631591_0 COMPLETED, 10.0 minutes")):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[tam], **kw)
        check(name, f"integrity void ({words})", res["status"] == "void" and code == 1 and words in text)
    check("held_before_lock", "draft 10: the hashes job before the runs (12720000, 10:00) is named as well",
          "held-out job 12720000 was submitted before the lock" in TEXTS["held_before_lock"])
    text, res, code, s = case("check200_done", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, c200=3)
    check("check200_done", "the same set with check200 COMPLETED: read; step 1, c200 = 3 reported only",
          res["status"] == "read" and res["H"] == 100 and "under step 1 c200 is reported only" in text)
    for name, tam, words in (("config_horizon", ("config_horizon",), "horizon"),
                             ("config_seeds", ("config_seeds",), "seeds"),
                             ("config_order", ("config_order",), "the config's order"),
                             ("config_bar_a", ("config_bar_a",), "the config's bar_a"),
                             ("real_commit", ("real_commit",), "synthetic sets only")):
        text, res, code, s = case(name, n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, tamper=[tam])
        check(name, f"refused, exit 2, nothing read ({words})", res["status"] == "refused" and code == 2
              and text.startswith("REFUSED") and words in text and line_at(text, "H1 (") < 0)
    C = read_json(SETS["beats"][0]["config"])
    no_h = {k: v for k, v in C.items() if k != "hashes"}
    check("config", "draft 10: a config without \"hashes\", or with its before path only: refused (check_config)",
          raises(lambda: lcd_read.check_config(no_h), exc=lcd_read.Refuse, words='the config lacks "hashes"')
          and raises(lambda: lcd_read.check_config({**C, "hashes": {"before": "hashes_before/hashes.txt"}}),
                     exc=lcd_read.Refuse, words='the config lacks "hashes"')
          and lcd_read.check_config(C) is None)
    pend = {"locked": {k: "PENDING" for k in lcd_read.LOCKED}, "gpu": "PENDING", "constraint": "PENDING",
            "measured_file": "PENDING", "coverage": "PENDING", "rescore_sha": "PENDING",
            "hashes": {**ms.SYN_HASHES, "code": "PENDING"}}
    text, res, code, s = case("unlocked", n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT}, consts=pend)
    check("unlocked", "injected PENDING values: refused, naming them (GPU_CONSTRAINT, and draft 10's CODE_SHA and "
          "RESCORE_SHA among them)",
          res["status"] == "refused" and "still read PENDING" in text and "MEASURED_FILE" in text
          and "GPU_CONSTRAINT" in text and "CODE_SHA" in text and "RESCORE_SHA" in text)
    with open(os.path.join(s["dir"], "lcd_read.log")) as f:
        log = [json.loads(x) for x in f if x.strip()]
    with open(s["config"], "rb") as f:
        cfg_sha = hashlib.sha256(f.read()).hexdigest()
    check("log", "the invocation log holds a start and an end line with the reader's, config's and manifest's hashes",
          [x["event"] for x in log] == ["start", "end"] and log[1]["reader_sha256"] == sha_of(lcd_read.__file__)
          and log[1]["config_sha256"] == cfg_sha and log[1]["manifest_sha256"] and log[1]["exit"] == 2
          and log[1]["output_sha256"] == hashlib.sha256(text.encode()).hexdigest() and log[0]["test_call"] is True)


# ---------------------------------------------------------------- the format rehearsal (section 7.1)
def t_rehearsal():
    print("the format rehearsal (FACTS section 1; FACTS7.md section 3; FACTS8.md; draft 10: FACTS10.md section 5): one "
          "seed per method at 9xx, short training runs, the submission path, a continuation, rescoring and the hashes")
    d = tempfile.mkdtemp(prefix="lcd_reh_")
    r = ms.write_rehearsal(d)
    text, res, code = lcd_read.rehearse(r["config"], r["consts"])
    TEXTS["rehearsal_clean"] = text.replace(d, "<tmp>")  # the lock: no machine path in the saved outputs
    runs = res.get("runs", {})
    check("rehearsal", "clean: exit 0; all ten methods pass under their own seeds and lengths; no fail",
          code == 0 and res["fails"] == [] and sorted(runs) == sorted(lcd_read.REH_METHODS)
          and all(v["fail"] is None for v in runs.values()))
    check("rehearsal", "look: exactly the two settings checks its seed causes",
          runs["look"]["settings"] == ["config.json seed (901, section 3: 21)", "made_with seed (901, section 3: 21)"])
    check("rehearsal", "random, 64 more, T = .5, T = .7: made_with seed only; reference shift: none; short: config seed",
          runs["random"]["settings"] == ["made_with seed (931, section 3: 31)"]
          and runs["more64"]["settings"] == ["made_with seed (961, section 3: 61)"]
          and runs["heat05"]["settings"] == ["made_with seed (964, section 3: 64)"]
          and runs["heat07"]["settings"] == ["made_with seed (967, section 3: 67)"]
          and runs["refshift"]["settings"] == [] and runs["short"]["settings"] == ["config.json seed (951, section 3: 51)"])
    w = runs["whole"]["settings"]
    check("rehearsal", "whole (draft 10: 4 updates, seed 969): 7 settings checks: eval_at not judged; config seed, steps, "
          "eval_at; evals 0004 absent (0000 stands in); evals 0100 absent; 4 updates, not 100",
          len(w) == 7 and w[0].startswith("eval_at not judged at 4 updates")
          and w[1:4] == ["config.json seed (969, section 3: 71)", "config.json steps (4, section 3: 100)",
                         "config.json eval_at ([0], section 3: [0, 25, 50, 75, 100])"]
          and w[4].startswith("evals/0004.json absent") and w[5] == "evals/0100.json absent (section 3's H = 100)"
          and w[6] == "steps.jsonl: 4 updates, not 100" and len(runs["llama"]["settings"]) == 7)
    check("rehearsal", "pairings checked (shuffled, random, reference shift: yes)",
          text.count(": yes") >= 3 and "pairing, reference shift: its made_with measured is the look's: yes" in text)
    got = {**ms.SYN_HASHES, **ms.MEASURED}
    check("rehearsal", "the job path: 12 jobs in the export (the study's first job, the base-rate job, both checks, the "
          "three hand jobs, the whole run's two jobs, the rescoring job, the hashes job and another project's job), 4 "
          "recorded, 1 other project's job; the continuation 12719050 then 12719051, the list covering 4 files; the "
          "rescoring agreement and the six hashes",
          res["jobs"] == {"rows": 12, "recorded": 4, "others": 1, "runs": ["whole"],
                          "continuation": {"jobs": ["12719050", "12719051"], "continued": 1, "listed": 4},
                          "rescore": {"replies": 528, "agree": 528}, "hashes": got}
          and "1: 12719060 mistill-train" in text)
    check("rehearsal", "draft 10 (round 7 C's MF4): the continuation line: 12719050 TIMEOUT 10.0 minutes under the "
          "10-minute limit, 12719051 COMPLETED 6.0, one folder, its list covering both jobs' files",
          ("continuation (draft 10): whole Qwen run, 64 replies at H seed 969's jobs 12719050 TIMEOUT 10.0 minutes "
           "(limit 10), 12719051 COMPLETED 6.0 minutes (limit 10): 1 continuation(s), then the completed job, in one "
           "folder; its list reh/whole_969/written_by_12719051.sha256 covers the 4 files there, the continuations' "
           "included") in text)
    check("rehearsal", "the submission path on the completed job 12719051: syngpu from a real TresPerNode by the "
          "constraint of its sbatch line, Features and node from the export, its WorkDir the bound REH_CODE_DIR and its "
          "script REH_SCRIPTS' (draft 10, round 7 C's S7)",
          ("run job 12719051 syngpu by constraint syngpu@80g, Features syngpu@80g, node synnode1, WorkDir "
           f"{ms.WORKDIR}, script sha256 {ms.REH_SCRIPT_SHA['whole_run']} (COMPLETED, 6.0 minutes)") in text)
    check("rehearsal", "rescoring rehearsed: job 12719052 on syncpu1, outside every run's path; agreement 528 of 528 = "
          "512 (short) + 8 (whole) + 8 (Llama), by run in sorted order; draft 10: its made_with and not_done printed",
          "rescoring: job 12719052 (COMPLETED, 3.0 minutes, node syncpu1) wrote " in text
          and ("agree with the in-run scores on 528 of 528 replies; by run: llama_944 8 of 8, short_951 512 of 512, "
               "whole_969 8 of 8; made with lcd_rescore.py "
               + hashlib.sha256(b"synthetic rehearsal lcd_rescore.py").hexdigest() + "; not done: none (a report)")
          in text)
    check("rehearsal", "draft 10 (FACTS10.md sections 3 and 5): the hashes job 12719053 on syncpu1; environment, Qwen and "
          "Llama as measured; the code and listings reported",
          (f"full content hashes: job 12719053 (COMPLETED, 6.0 minutes, node syncpu1); environment, Qwen3-4B and "
           f"Llama-3.1-8B-Instruct as measured (FACTS10.md section 3); code {ms.SYN_HASHES['code']}, Qwen listing "
           f"{ms.SYN_HASHES['qwen_listing']}, Llama listing {ms.SYN_HASHES['llama_listing']} (the rehearsal's code "
           "folder; reported)") in text)
    d2 = tempfile.mkdtemp(prefix="lcd_reh_bad_")
    r2 = ms.write_rehearsal(d2, tamper=[("old_made_with",), ("llama_hf_id",), ("ref_other",), ("extra_job",)])
    text, res, code = lcd_read.rehearse(r2["config"], r2["consts"])
    TEXTS["rehearsal_tampered"] = text.replace(d2, "<tmp>")
    fl = res.get("fails", [])
    check("rehearsal", "tampered: exit 1, exactly 4 fails (the look's failure leaves the pairings unchecked; the jobs "
          "fail leaves the submission path, rescoring and the hashes unchecked)",
          code == 1 and len(fl) == 4 and "pairings: not checked (the look failed)" in text)
    check("rehearsal", "the four: lacks like; reference not lcd_ref.json's; Llama's model id; 12719044 not in the draft "
          "jobs_prelock.json",
          "lacks like" in fl[0] and "made_with reference is not" in fl[1]
          and "configuration differs from section 3 in model" in fl[2]
          and fl[3].startswith("jobs: ")
          and "study job 12719044 (evidence-reh-more), submitted before the lock, is not in jobs_prelock.json" in fl[3])
    d3 = tempfile.mkdtemp(prefix="lcd_reh_held_")
    r3 = ms.write_rehearsal(d3, tamper=[("held_probe",)])
    text, res, code = lcd_read.rehearse(r3["config"], r3["consts"])
    check("rehearsal", "a held-out probe in the rehearsal's split: refused, exit 2",
          code == 2 and "kept development probes only" in text)
    # once LOCKED["lcd_ref"] is filled at the lock, the reader's own constants also fail the synthetic lcd_ref.json on it
    REF_FILLED = [] if lcd_read.LOCKED["lcd_ref"] == "PENDING" else ["lcd_ref.json is not the file fixed at the lock"]
    text, res, code = lcd_read.rehearse(r["config"])
    check("rehearsal", "the reader's own constants on the synthetic rehearsal: exit 1, exactly two fails, the REF_PREFIX "
          "and (draft 10: REH_CODE_DIR is bound) the jobs fail on the first recorded job's WorkDir",
          code == 1 and res["fails"] == ["lcd_ref.json's SHA-256 does not begin with 6eb9ed3a21ff0aef"] + REF_FILLED + [
                                         "jobs: held-out job 12719050 ran in /scratch/USER/evid/code/math-30d4394, not "
                                         "in the locked code folder /scratch/USER/evid/code/math-56f735b (section 7.4)"])
    text, res, code = lcd_read.rehearse(r["config"], {"reh_code_dir": ms.WORKDIR})
    check("rehearsal", "the reader's constants with that code folder: exactly two fails, the REF_PREFIX and the GPU type "
          "of the completed job 12719051 (GPU is a100; the GPU check precedes the constraint and node checks)",
          code == 1 and res["fails"] == ["lcd_ref.json's SHA-256 does not begin with 6eb9ed3a21ff0aef"] + REF_FILLED + [
                                         "whole Qwen run, 64 replies at H seed 969, its jobs: its job 12719051 "
                                         "requested syngpu, not GPU a100"])
    print("incomplete rehearsals (review B's must-fix 1; FACTS7.md section 3)")
    for name, tam, words in (("drop_llama", ("drop_method", "llama"), "the rehearsal config lacks methods: llama"),
                             ("no_sacct", ("no_sacct",), '"sacct", "submissions", "rescore" and "hashes"'),
                             ("no_submissions", ("no_submissions",), '"sacct", "submissions", "rescore" and "hashes"')):
        dd = tempfile.mkdtemp(prefix=f"lcd_reh_{name}_")
        rr = ms.write_rehearsal(dd, tamper=[tam])
        text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
        check("rehearsal", f"{name}: refused, exit 2 ({words})", code == 2 and text.startswith("REFUSED")
              and words in text)
    dd = tempfile.mkdtemp(prefix="lcd_reh_nosub_")
    rr = ms.write_rehearsal(dd, tamper=[("no_sub_job",)])
    text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
    check("rehearsal", "an empty submission record: exit 1, exactly four fails, in order: the rescoring job absent, the "
          "hashes job absent, the continuation not rehearsed (draft 10), the submission path not rehearsed (their jobs "
          "precede the lock and are in jobs_prelock.json, so the export reconciles)",
          code == 1 and res["fails"] == ["rescoring: the rescoring job (jobs/reh_rescore_run.sbatch through "
                                         "lcd_submit.py --rehearse) is not in the submission record",
                                         "full content hashes: the hashes job (jobs/reh_hashes_run.sbatch through "
                                         "lcd_submit.py --rehearse) did not end COMPLETED: none recorded",
                                         "the continuation is not rehearsed: no job of the whole run is in the "
                                         "submission record (draft 10, section 7.1)",
                                         "no rehearsed run was submitted through lcd_submit.py's rehearsal mode "
                                         "(evidence-reh-sub): the submission path is not rehearsed"]
          and res["jobs"]["runs"] == [])
    print("draft 9's rehearsal cases: rescoring (FACTS9.md section 4)")
    dd = tempfile.mkdtemp(prefix="lcd_reh_norescore_")
    rr = ms.write_rehearsal(dd, tamper=[("no_rescore",)])
    text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
    check("rehearsal", "no rescoring job (no record, no export row, no agreement file): exit 1, exactly one fail",
          code == 1 and res["fails"] == ["rescoring: the rescoring job (jobs/reh_rescore_run.sbatch through "
                                         "lcd_submit.py --rehearse) is not in the submission record"]
          and res["jobs"]["runs"] == ["whole"] and "rescore" not in res["jobs"])
    dd = tempfile.mkdtemp(prefix="lcd_reh_rsinto_")
    rr = ms.write_rehearsal(dd, tamper=[("rescore_into_run",)])
    text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
    check("rehearsal", "the rescoring job's output is the whole run's folder: exit 1, exactly one fail (writes into "
          "reh/whole_969)",
          code == 1 and len(res["fails"]) == 1 and res["fails"][0].startswith("rescoring: rescoring job 12719052 "
                                                                              "writes into ")
          and "which holds or is a configured run path (reh/whole_969)" in res["fails"][0])
    dd = tempfile.mkdtemp(prefix="lcd_reh_unlisted_")
    rr = ms.write_rehearsal(dd, tamper=[("sub_unlisted",)])
    text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
    check("rehearsal", "the whole run's end_sample.json changed after its list: exit 1, exactly one fail, the list of "
          "the completed job 12719051",
          code == 1 and len(res["fails"]) == 1
          and "reh/whole_969/end_sample.json is not in the list of files its run job 12719051 wrote" in res["fails"][0])
    print("draft 8's rehearsal cases (FACTS8.md 1.4 and section 2; section 3)")
    for name, tam, want in (
            ("no_constraint", ("no_constraint",),
             "whole Qwen run, 64 replies at H seed 969, its jobs: its job 12719051's sbatch line does not carry "
             "--constraint=syngpu@80g (GPU syngpu by constraint syngpu@80g, section 3)"),
            ("sub_not_prelisted", ("sub_not_prelisted",),
             "jobs: jobs_prelock.json must also list the rehearsal's recorded jobs, which run before the real lock; "
             "missing: 12719050"),
            ("no_answered", ("no_answered",),
             "Llama end share seed 944: Llama end share (rehearsal): an evaluation file's answered is not 0/1 for "
             "every probe (section 2 reports the outcome's answered share at H from it)")):
        dd = tempfile.mkdtemp(prefix=f"lcd_reh_{name}_")
        rr = ms.write_rehearsal(dd, tamper=[tam])
        text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
        check("rehearsal", f"{name}: exit 1, exactly one fail: {want}", code == 1 and res["fails"] == [want])
    print("draft 10's rehearsal cases: the continuation, the hashes job, the rehearsal's own scripts (FACTS10.md section "
          "5; round 7 C's MF4 and S7)")
    for name, tam, want in (
            ("no_continuation", ("no_continuation",),
             "whole Qwen run, 64 replies at H seed 969, its jobs: no job of it is a continuation (TIMEOUT at REH_TIME, "
             "10 minutes, Elapsed at least a minute less): the continuation is not rehearsed"),
            ("no_hashes", ("no_hashes",),
             "full content hashes: the hashes job (jobs/reh_hashes_run.sbatch through lcd_submit.py --rehearse) did "
             "not end COMPLETED: none recorded"),
            ("hashes_wrong", ("hashes_wrong",),
             f"full content hashes: reh/sub/hashes_after/hashes.txt: environment {'0' * 64}, measured "
             f"{ms.MEASURED['environment']}"),
            ("reh_script_other", ("reh_script_other",),
             f"jobs: held-out job 12719051 ran a script whose SHA-256 ({ms.REH_SCRIPT_SHA['rescore_run']}) is not the "
             f"locked jobs/whole_run.sbatch's ({ms.REH_SCRIPT_SHA['whole_run']}) (section 7.4)")):
        dd = tempfile.mkdtemp(prefix=f"lcd_reh_{name}_")
        rr = ms.write_rehearsal(dd, tamper=[tam])
        text, res, code = lcd_read.rehearse(rr["config"], rr["consts"])
        check("rehearsal", f"{name}: exit 1, exactly one fail: {want}", code == 1 and res["fails"] == [want])
        if name == "no_continuation":
            check("rehearsal", "no_continuation: the whole run is not counted among the rehearsed runs, and no "
                  "continuation is recorded in the result",
                  res["jobs"]["runs"] == [] and "continuation" not in res["jobs"])
        if name == "no_hashes":
            check("rehearsal", "no_hashes: no hashes in the result; the rest passes (runs ['whole'], rescoring read)",
                  "hashes" not in res["jobs"] and res["jobs"]["runs"] == ["whole"] and "rescore" in res["jobs"])


# ---------------------------------------------------------------- amendment 4.1 (section 7.8)
TEXTS41 = {}  # amendment 4.1's outputs: kept apart from TEXTS, so the lock's 85 compared outputs are unchanged


def case41(name, **kw):
    d = tempfile.mkdtemp(prefix=f"lcd41_{name}_")
    s = ms.write_set(d, **kw)
    t0 = time.time()
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    TEXTS41[name] = text
    print(f"case {name} ({time.time() - t0:.1f} s): {res['status']}, exit {code}")
    return text, res, code, s


def t_amend41():
    print("amendment 4.1 (section 7.8): the rival parts on the Lambda box, a second record and export")
    kw = dict(n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT})
    text, res, code, s = case41("lam_clean", tamper=[("lambda",)], n_pos=N_POS, n_neg=N_NEG)
    check("lam_clean", "clean two-cluster set: read, exit 0, no run fails, the Lambda line printed",
          res["status"] == "read" and code == 0 and not res["failed"]
          and line_with(text, "Lambda box (amendment 4.1").startswith("Lambda box"))
    text0, res0, code0, _ = case41("lam_absent", **kw)
    text1, res1, code1, _ = case41("lam_clean_kw", tamper=[("lambda",)], **kw)
    check("lam_clean", "the same set with and without the move: the same status, tests and bars; only the jobs' lines "
          "and the Lambda line differ",
          res0["status"] == res1["status"] == "read" and res0["tests"] == res1["tests"]
          and res0["bars"] == res1["bars"] and "Lambda box" not in text0 and "Lambda box" in text1)
    text, res, code, s = case41("lam_disallowed", tamper=[("lambda_disallowed",)], **kw)
    check("lam_disallowed", "a Lambda job of random (not a rival part): void, exit 1",
          res["status"] == "void" and code == 1 and "which amendment 4.1" in text)
    text, res, code, s = case41("lam_four", tamper=[("lambda_four_attempts",)], **kw)
    check("lam_four", "three Explorer jobs of more64 61 cancelled while queued and its Lambda job: 4 attempts, the "
          "run fails (attempts count across both records)",
          "4 jobs for its step" in res["failed"].get("more64", {}).get(61, "")
          and {m: set(v) for m, v in res["failed"].items()} == {"more64": {61}})
    text, res, code, s = case41("lam_started", tamper=[("lambda_started",)], **kw)
    check("lam_started", "more64 61 ran 20 minutes on Explorer and again on the box: void, exit 1",
          res["status"] == "void" and code == 1 and "run on the Lambda box and on Explorer" in text)
    text, res, code, s = case41("lam_no_hb", tamper=[("lambda_no_hashes_before",)], **kw)
    check("lam_no_hb", "the box's hashes job before its runs missing: void, exit 1",
          res["status"] == "void" and code == 1 and "the Lambda box's full content hashes before" in text)
    text, res, code, s = case41("lam_unexported", tamper=[("lambda_unexported",)], **kw)
    check("lam_unexported", "more64 62's Lambda job in the box's record, not in its export: void, exit 1",
          res["status"] == "void" and code == 1 and "not in the scheduler export" in text)
    text, res, code, s = case41("lam_early", tamper=[("lambda_early",)], **kw)
    check("lam_early", "a Lambda job submitted before the amendment was fixed: void, exit 1",
          res["status"] == "void" and code == 1 and "before amendment 4.1" in text)
    d = tempfile.mkdtemp(prefix="lcd41_badcfg_")
    s = ms.write_set(d, N_POS, N_NEG, tamper=[("lambda",)])
    with open(s["config"]) as f:
        C = json.load(f)
    C["lambda"] = {**C["lambda"], "node": "lam1"}
    with open(s["config"], "w") as f:
        json.dump(C, f)
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    check("lam_config", "a \"lambda\" entry with a key not in amendment 4.1's set: refused, exit 2",
          code == 2 and "lambda" in text)


# ---------------------------------------------------------------- amendment 4.2 (section 7.9)
TEXTS42 = {}  # amendment 4.2's outputs: kept apart from TEXTS, so the lock's 85 compared outputs are unchanged


def case42(name, **kw):
    d = tempfile.mkdtemp(prefix=f"lcd42_{name}_")
    s = ms.write_set(d, **kw)
    t0 = time.time()
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    TEXTS42[name] = text
    print(f"case {name} ({time.time() - t0:.1f} s): {res['status']}, exit {code}")
    return text, res, code, s


def t_amend42():
    print("amendment 4.2 (section 7.9): Llama's and the whole run's parts on the Lambda box as well")
    kw = dict(n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT})
    text41, res41, code41, _ = case42("lam42_only41", tamper=[("lambda",)], **kw)
    text, res, code, s = case42("lam42_clean", tamper=[("lambda42",)], **kw)
    lam = line_with(text, "Lambda box (amendment 4.1")
    check("lam42_clean", "clean set with Llama and whole on the box: read, exit 0, no run fails, the Lambda line names "
          "4.2 and counts llama 3 and whole 3 jobs",
          res["status"] == "read" and code == 0 and not res["failed"] and "amendment 4.2, fixed" in lam
          and "llama 3, whole 3 jobs" in lam)
    check("lam42_clean", "the same tests and bars as with 4.1 alone; the llama/look and look/whole ratios not "
          "measured, the others as before",
          res41["status"] == "read" and res["tests"] == res41["tests"] and res["bars"] == res41["bars"]
          and res["cost"]["llama/look"] is None and res["cost"]["look/whole"] is None
          and res41["cost"]["llama/look"] is not None and res41["cost"]["look/whole"] is not None
          and res["cost"]["look/outcome"] == res41["cost"]["look/outcome"])
    check("lam42_clean", "no printed line claims a cost ratio or both measured costs for the moved parts",
          "measured cost ratio" not in text and "beside both measured costs" not in text
          and "not measured on one GPU type" not in text
          and "llama/look not measured" in text and "look/whole not measured" in text)
    w = [x for x in text.splitlines() if "independent whole training run" in x and "wording" in x]
    check("lam42_clean", "the whole run's wording names the look's cost only and says the whole run's minutes are on "
          "the box (when the look does not beat it)",
          all("the whole run's minutes are on the Lambda box and enter no cost (amendment 4.2)" in x for x in w
              if "not shown to beat" in x))
    text, res, code, s = case42("lam42_plain", tamper=[("lambda42",)], n_pos=N_POS, n_neg=N_NEG)
    w = [x for x in text.splitlines() if "independent whole training run" in x and "wording" in x]
    check("lam42_plain", "the default set with Llama and whole on the box: read, exit 0; where the look is not shown "
          "to beat the whole run, the wording gives the look's cost alone and says the whole run's minutes are on the "
          "box; no line claims a ratio",
          res["status"] == "read" and code == 0 and w
          and all(("not shown to beat" not in x) or "enter no cost (amendment 4.2)" in x for x in w)
          and "measured cost ratio" not in text and "beside both measured costs" not in text)
    text, res, code, s = case42("lam42_early", tamper=[("lambda42_early",)], **kw)
    check("lam42_early", "llama 44's box job submitted before amendment 4.2 was fixed: void, exit 1",
          res["status"] == "void" and code == 1 and "before amendment 4.2 was fixed" in text)
    text, res, code, s = case42("lam42_after_llama", tamper=[("lambda42_after_llama",)], **kw)
    check("lam42_after_llama", "with 4.2 in force, the box's hashes after its runs with a wrong llama line: void, "
          "exit 1 (with 4.1 alone those lines are not read)",
          res["status"] == "void" and code == 1 and "the Lambda box's full content hashes after its runs" in text
          and "differs from the locked values: llama 0000" in text)
    text, res, code, s = case42("lam42_after_listing", tamper=[("lambda42_after_listing",)], **kw)
    check("lam42_after_listing", "the same with a wrong llama_listing line: void, exit 1",
          res["status"] == "void" and code == 1 and "differs from the locked values: llama_listing 0000" in text)
    text, res, code, s = case42("lam42_refused", tamper=[("lambda42_refused",)], **kw)
    lam = line_with(text, "Lambda box (amendment 4.1")
    check("lam42_refused", "a box hashes job the locked script refused (recorded at hashes_before42, FAILED, 0 "
          "minutes): read, exit 0, listed on the Lambda line as refused, neither the before nor the after check",
          res["status"] == "read" and code == 0 and not res["failed"]
          and "refused by the locked script" in lam and "FAILED 0 minutes, hashes_before42" in lam
          and "full content hashes before its runs (job 90000001," in lam)
    text, res, code, s = case42("lam41_refused", tamper=[("lambda_refused",)], **kw)
    check("lam41_refused", "the same job under amendment 4.1 alone: read, exit 0 (the 4.1 reader passes it by)",
          res["status"] == "read" and code == 0 and not res["failed"])
    text, res, code, s = case42("lam42_started", tamper=[("lambda42_started",)], **kw)
    check("lam42_started", "llama 44 ran 20 minutes on Explorer and again on the box: void, exit 1",
          res["status"] == "void" and code == 1 and "run on the Lambda box and on Explorer" in text)
    d = tempfile.mkdtemp(prefix="lcd42_badcfg_")
    s = ms.write_set(d, N_POS, N_NEG, tamper=[("lambda42",)])
    with open(s["config"]) as f:
        C = json.load(f)
    C["lambda"]["hashes"] = {**C["lambda"]["hashes"], "before42": "lambda_hashes_before42/hashes.txt"}
    with open(s["config"], "w") as f:
        json.dump(C, f)
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    check("lam42_config", "a lambda hashes entry with a third path: refused, exit 2",
          code == 2 and "lambda hashes" in text)


# ---------------------------------------------------------------- amendment 4.3 (section 7.10)
TEXTS43 = {}  # amendment 4.3's outputs, kept apart as 4.2's are


def case43(name, **kw):
    d = tempfile.mkdtemp(prefix=f"lcd43_{name}_")
    s = ms.write_set(d, **kw)
    t0 = time.time()
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    TEXTS43[name] = text
    print(f"case {name} ({time.time() - t0:.1f} s): {res['status']}, exit {code}")
    return text, res, code, s


def t_amend43():
    print("amendment 4.3 (section 7.10): an environment line that differs by bytecode caches alone")
    kw = dict(n_pos=N_POS, n_neg=N_NEG, levels={"look": PERFECT})
    text42, res42, _, _ = case43("lam43_only42", tamper=[("lambda42",)], **kw)
    text, res, code, s = case43("lam43_clean", tamper=[("lambda43",)], **kw)
    a43 = line_with(text, "amendment 4.3 (fixed")
    check("lam43_clean", "the box's hashes after its runs list two networkx caches more, with its envcheck folder: "
          "read, exit 0, the same tests and bars as 4.2 alone, the 4.3 line names the job and the 2 caches",
          res["status"] == "read" and code == 0 and not res["failed"] and res["tests"] == res42["tests"]
          and res["bars"] == res42["bars"] and "lambda_hashes_after/hashes.txt (job" in a43
          and "plus 2 bytecode caches" in a43)
    check("lam43_clean", "without amendment43 the reader prints no 4.3 line",
          "amendment 4.3" not in text42)
    text, res, code, s = case43("lam43_explorer", tamper=[("lambda43_explorer",)], **kw)
    a43 = line_with(text, "amendment 4.3 (fixed")
    check("lam43_explorer", "Explorer's hashes after the runs with the same caches and its own envcheck: read, exit 0, "
          "both jobs on the 4.3 line",
          res["status"] == "read" and code == 0 and "hashes_after/hashes.txt (job 1" in a43
          and "lambda_hashes_after/hashes.txt (job" in a43)
    text, res, code, s = case43("lam43_unneeded", tamper=[("lambda43_unneeded",)], **kw)
    check("lam43_unneeded", "an envcheck named for a job whose line is the locked value: read, exit 0, 'not used'",
          res["status"] == "read" and code == 0 and "lambda_envcheck_after not used" in text)
    for name, why, frag in (
            ("lam43_noenvcheck", "the caches and no envcheck for the box's job", "differs from the locked values: environment"),
            ("lam43_nonpyc", "a .py file among the extra paths", "is not a bytecode cache"),
            ("lam43_nosource", "a cache whose source is not listed", "is not in the lock's listing"),
            ("lam43_other_listing", "a listing that is not the one the job hashed", "does not hash to the job's environment line"),
            ("lam43_changed", "an original file changed as well", "does not hash to the locked environment"),
            ("lam43_dup", "an extra path listed twice", "a path listed twice"),
            ("lam43_qwen", "the caches allowed, and the qwen line wrong", "differs from the locked values: qwen 0000"),
            ("lam43_early", "amendment 4.3 fixed before amendment 4.2", "amendment 4.3 was fixed before amendment 4.2")):
        text, res, code, s = case43(name, tamper=[("lambda43" + name[5:],)], **kw)
        check(name, f"{why}: void, exit 1", res["status"] == "void" and code == 1 and frag in text)
    d = tempfile.mkdtemp(prefix="lcd43_badcfg_")
    s = ms.write_set(d, N_POS, N_NEG, tamper=[("lambda43",)])
    with open(s["config"]) as f:
        C = json.load(f)
    for name, a43 in (("lam43_config_key", {**C["amendment43"], "envcheck": {"lambda_middle": "x"}}),
                      ("lam43_config_shape", {"record": "lcd_amend43.json"})):
        with open(s["config"], "w") as f:
            json.dump({**C, "amendment43": a43}, f)
        text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
        check(name, "an amendment43 entry of another shape: refused, exit 2", code == 2 and '"amendment43"' in text)
    C2 = {k: v for k, v in C.items() if k != "lambda"}
    with open(s["config"], "w") as f:
        json.dump(C2, f)
    text, res, code = lcd_read.main(s["config"], consts=s["consts"], git=False)
    check("lam43_config_nolambda", "a Lambda envcheck in a config with no lambda entry: refused, exit 2",
          code == 2 and "no \"lambda\" entry" in text)
    bad = [x for x in ("a/__pycache__/m.cpython-311.pyc", "./a/__pycache__/m.cpython-312.pyc", "./a/__pycache__/m.pyc",
                       "./a/m.cpython-311.pyc", "./a/__pycache__/sub/m.cpython-311.pyc") if lcd_read.PYC.fullmatch(x)]
    good = [x for x in ("./a/__pycache__/m.cpython-311.pyc", "./a/b/__pycache__/m_2.cpython-311.opt-1.pyc",
                        "./__pycache__/m.cpython-311.pyc") if lcd_read.PYC.fullmatch(x)]
    check("lam43_pyc", "(unit) PYC takes ./*/__pycache__/<module>.cpython-311[.opt-N].pyc and nothing else",
          not bad and len(good) == 3)


# ---------------------------------------------------------------- --compare (section 7.7)
def save_dir(texts, d):
    os.makedirs(d, exist_ok=True)
    for name, text in texts.items():
        with open(os.path.join(d, f"{name}.txt"), "wb") as f:
            f.write(text.encode("utf-8"))


def compare_dir(texts, d):
    """The outputs that are missing from d or not byte-identical to d's copy."""
    bad = []
    for name, text in sorted(texts.items()):
        p = os.path.join(d, f"{name}.txt")
        if not os.path.exists(p):
            bad.append(name)
            continue
        with open(p, "rb") as f:
            if f.read() != text.encode("utf-8"):
                bad.append(name)
    return bad


def t_compare():
    print("--compare (section 7.7): a reader whose bytes differ and whose behaviour does not compares equal")
    s, consts = SETS["beats"]
    with open(lcd_read.__file__) as f:
        src = f.read() + "\n# a comment added by test_reader.py: the bytes differ, the behaviour does not\n"
    d = tempfile.mkdtemp(prefix="lcd_copy_")
    p = os.path.join(d, "lcd_read_copy.py")
    with open(p, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("lcd_read_copy", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text2 = mod.main(s["config"], consts=consts, git=False)[0]
    check("compare", "the copy's SHA-256 differs, and its output on the 'beats' set is byte-identical",
          sha_of(p) != sha_of(lcd_read.__file__) and text2 == TEXTS["beats"])
    d2 = tempfile.mkdtemp(prefix="lcd_saved_")
    save_dir(TEXTS, d2)
    check("compare", "(unit check of save_dir and compare_dir, one process) every output equals its saved copy",
          compare_dir(TEXTS, d2) == [])
    name = sorted(TEXTS)[0]
    with open(os.path.join(d2, f"{name}.txt"), "ab") as f:
        f.write(b" ")
    check("compare", f"(unit check) one byte added to {name}.txt: exactly that output is reported",
          compare_dir(TEXTS, d2) == [name])


# ---------------------------------------------------------------- calibrations
def gen_set(rng, n=390, m=20, pairs=30):
    """Per probe a pass rate q (0 for 55% of probes, so many scores tie at 0); `pairs` two-probe families share q; m
    solved, drawn with probability rising in q. The same generator as drafts 4 to 6, in the same order of draws."""
    q = np.where(rng.random(n) < .55, 0.0, rng.beta(.5, 4, n))
    q[1:2 * pairs:2] = q[0:2 * pairs:2]
    w = .02 + q
    y = np.zeros(n, int)
    y[rng.choice(n, m, replace=False, p=w / w.sum())] = 1
    return q, y


def families(n=390, pairs=30):
    return [f"f{j // 2}" if j < 2 * pairs else f"s{j}" for j in range(n)]


def null_calibration(sets, seed=DATA_SEED):
    """Look and rival share one distribution: each method and seed draws Binomial(64, q)/64.
    The check: both tails of H1's reading under the reader's rule (the permutation test, family rule), "Beats" and
    "Loses", at most .039 each. Reports: the counts, the pooled per-tail share, the probe rule, the bootstrap interval
    under both rules, and the record (draft 5's printed shares, draft 6's counts; FACTS7.md section 1)."""
    print(f"\nnull calibration (the size gate): {sets} sets, data seed {seed}, n = 390, m = 20, 30 two-probe families, "
          "55% of rates 0")
    rng = np.random.default_rng(seed)
    n = 390
    fam = families()
    single = [str(j) for j in range(n)]
    rules = (("families", fam), ("probes", single))
    perms = {kind: lcd_read.perm_swaps(f) for kind, f in rules}  # fixed seed: the same in every call, as in the reader
    count = {kind: {"Beats": 0, "Loses": 0, "L > 0": 0, "U < 0": 0} for kind, _ in rules}
    t0 = time.time()
    for k in range(sets):
        q, y = gen_set(rng)
        look = [rng.binomial(64, q) / 64 for _ in range(3)]
        rival = [rng.binomial(64, q) / 64 for _ in range(3)]
        for kind, f in rules:
            _, L, U, _ = lcd_read.interval(look, rival, y, lcd_read.boot_weights(y, f))
            _, pb, pw = lcd_read.perm_test(look, rival, y, perms[kind])
            r = lcd_read.reading(L, U, pb, pw)
            c = count[kind]
            c["Beats"] += r == "Beats"
            c["Loses"] += r == "Loses"
            c["L > 0"] += L > 0
            c["U < 0"] += U < 0
        if k in (9, 99, 999):
            print(f"  {k + 1} sets in {time.time() - t0:.0f} s")
    band = 1.96 * math.sqrt(.025 * .975 / sets)
    for kind, label in (("families", "family rule (the reader's)"), ("probes", "probe rule (a report)")):
        c = count[kind]
        pooled = (c["Beats"] + c["Loses"]) / (2 * sets)
        half = 1.96 * math.sqrt(pooled * (1 - pooled) / (2 * sets))
        print(f"  permutation test, {label}: Beats {c['Beats']}/{sets} = {c['Beats'] / sets:.4f}, Loses "
              f"{c['Loses']}/{sets} = {c['Loses'] / sets:.4f}; target .025 each, binomial 95% band at {sets} sets "
              f"{.025 - band:.4f} to {.025 + band:.4f}; lock bound {BOUND}")
        print(f"    pooled per tail (the test is antisymmetric): ({c['Beats']} + {c['Loses']})/{2 * sets} = {pooled:.4f}, "
              f"95% interval of the estimate {pooled - half:.4f} to {pooled + half:.4f}")
        if sets == 2000 and seed == DATA_SEED:
            got = (c["Beats"], c["Loses"])
            shares = DRAFT5_SHARES[kind]
            agree = all(abs(g - 2000 * s_) <= 1 for g, s_ in zip(got, shares))
            print(f"    (report) draft 5 printed shares {shares[0]:.3f} and {shares[1]:.3f} (three decimals, so counts "
                  f"{round(2000 * shares[0]) - 1} to {round(2000 * shares[0]) + 1} and {round(2000 * shares[1]) - 1} to "
                  f"{round(2000 * shares[1]) + 1} of 2,000): {got[0]} and {got[1]} "
                  + ("agree" if agree else "DO NOT AGREE"))
            want = DRAFT6[kind]
            print(f"    (report) draft 6's counts, {want[0]} and {want[1]} of 2,000: "
                  + ("reproduced" if got == want else f"not reproduced ({got[0]} and {got[1]})"))
    cov = {}
    for kind, label in (("families", "family"), ("probes", "probe")):
        c = count[kind]
        cov[kind] = 1 - (c["L > 0"] + c["U < 0"]) / sets
        print(f"  bootstrap interval, {label} rule (a report): L > 0 in {c['L > 0']}/{sets} = {c['L > 0'] / sets:.4f}, "
              f"U < 0 in {c['U < 0']}/{sets} = {c['U < 0'] / sets:.4f}; covers 0 in {cov[kind]:.4f} (nominal .95)")
    print("  (report) the interval's coverage at m = 20, family rule (draft 5's COVERAGE, .914): "
          f"{cov['families']:.4f}; COVERAGE is taken from the planned-design run below")
    c = count["families"]
    RESULTS.append(("null", f"permutation test, family rule: share of Beats at most {BOUND} (section 7.1)",
                    c["Beats"] / sets <= BOUND))
    RESULTS.append(("null", f"permutation test, family rule: share of Loses at most {BOUND} (section 7.1)",
                    c["Loses"] / sets <= BOUND))
    return cov["families"]


def coverage_planned(sets, n=760, m=53, seed=COV_SEED):
    """The bootstrap interval's coverage of 0 under the null at the planned design (a report; it fills COVERAGE). The
    same generator, with round(30 n / 390) two-probe families, family rule. It prints its Monte Carlo error."""
    pairs = round(30 * n / 390)
    print(f"\nplanned-design coverage (a report; fills COVERAGE): {sets} sets, data seed {seed}, n = {n}, m = {m}, "
          f"{pairs} two-probe families, family rule")
    rng = np.random.default_rng(seed)
    fam = families(n, pairs)
    lo = hi = 0
    t0 = time.time()
    for k in range(sets):
        q, y = gen_set(rng, n, m, pairs)
        look = [rng.binomial(64, q) / 64 for _ in range(3)]
        rival = [rng.binomial(64, q) / 64 for _ in range(3)]
        _, L, U, _ = lcd_read.interval(look, rival, y, lcd_read.boot_weights(y, fam))
        lo += L > 0
        hi += U < 0
        if k in (9, 99):
            print(f"  {k + 1} sets in {time.time() - t0:.0f} s")
    cov = 1 - (lo + hi) / sets
    mc = 1.96 * math.sqrt(cov * (1 - cov) / sets)
    print(f"  L > 0 in {lo}/{sets} = {lo / sets:.4f}, U < 0 in {hi}/{sets} = {hi / sets:.4f}; covers 0 in "
          f"{cov:.4f} (nominal .95), Monte Carlo error +-{mc:.4f}")
    print(f"  COVERAGE for lcd_read.py (three places, at the lock): {round(cov, 3):.3f}; it describes the planned "
          f"design (n = {n}, m = {m}), not the design the runs realize")
    return cov


SCALE = {"llama": ("Llama's level, the rival reports 1 - (1 - x)^4", lambda x: 1 - (1 - x) ** 4,
                   ("llama", "whole", "whole_greedy")),
         "heat05": ("T = .5's level, the rival reports x^4", lambda x: x ** 4,
                    ("more64", "heat05", "heat07", "random", "short_end"))}


def scale_null(sets, seed=SCALE_SEED):
    """Equal ranking, unequal scale (module docstring). Returns the RANKED tuple it selects, or None if a level's
    group can use neither raw scores nor mid-ranks."""
    print(f"\nscale null: {sets} sets, seed {seed}; the rival ranks as a draw of the look's distribution, on another scale")
    rng = np.random.default_rng(seed)
    P = lcd_read.perm_swaps(families())
    count = {lev: {mode: {"Beats": 0, "Loses": 0} for mode in ("raw", "ranked")} for lev in SCALE}
    areas = []
    t0 = time.time()
    for k in range(sets):
        q, y = gen_set(rng)
        look = [rng.binomial(64, q) / 64 for _ in range(3)]
        areas.append(lcd_read.mean_area(look, y))
        for lev, (_, f, _) in SCALE.items():
            rival = [f(rng.binomial(64, q) / 64) for _ in range(3)]
            for mode in ("raw", "ranked"):
                _, pb, pw = lcd_read.perm_test(look, rival, y, P, ranked=mode == "ranked")
                count[lev][mode]["Beats"] += pb < lcd_read.ALPHA
                count[lev][mode]["Loses"] += pw < lcd_read.ALPHA
        if k in (99, 999):
            print(f"  {k + 1} sets in {time.time() - t0:.0f} s")
    print(f"  the look's mean area over the sets (the signal's level): {np.mean(areas):.3f}")
    ranked, ok = ["refshift"], True
    for lev, (label, _, group) in SCALE.items():
        share = {mode: max(count[lev][mode].values()) / sets for mode in ("raw", "ranked")}
        for mode in ("raw", "ranked"):
            cm = count[lev][mode]
            print(f"  {label}, {mode}: Beats {cm['Beats']}/{sets} = {cm['Beats'] / sets:.4f}, Loses "
                  f"{cm['Loses']}/{sets} = {cm['Loses'] / sets:.4f}")
        choice = "raw" if share["raw"] <= BOUND else "ranked" if share["ranked"] <= BOUND else None
        print(f"  -> {', '.join(group)}: {choice or 'neither holds both tails at or below .039: revise before the lock'}")
        RESULTS.append(("scale", f"{label}: raw scores or mid-ranks hold both tails at or below {BOUND}",
                        choice is not None))
        ok = ok and choice is not None
        if choice == "ranked":
            ranked += list(group)
    sel = tuple(ranked)
    print(f"  selected RANKED = {sel}")
    RESULTS.append(("scale", f"lcd_read.RANKED {lcd_read.RANKED} equals the scale null's selection {sel}",
                    ok and set(lcd_read.RANKED) == set(sel)))
    return sel if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", type=int, default=2000)
    ap.add_argument("--cov-sets", type=int, default=1000)
    ap.add_argument("--cov-n", type=int, default=760)
    ap.add_argument("--cov-m", type=int, default=53)
    ap.add_argument("--locked", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--save")
    g.add_argument("--compare")
    a = ap.parse_args()
    t0 = time.time()
    t_readings()
    t_holm()
    t_section5()
    t_pending()
    t_made_with()
    t_prelock()
    t_prelock_build()
    t_sacct()
    t_history()
    t_draft12()
    t_submit()
    t_job_scripts(a.locked)
    t_rescore()
    t_rates()
    t_bootstrap()
    t_permutation()
    t_hand6()
    t_reading_cases()
    t_holm_cases()
    t_orders()
    t_bars_and_voids()
    t_invalid()
    t_jobs()
    t_draft8_cases()
    t_draft9_cases()
    t_draft10_cases()
    t_integrity_and_refusal()
    t_rehearsal()
    t_amend41()
    t_amend42()
    t_amend43()
    t_compare()
    if a.save:
        save_dir(TEXTS, a.save)
        print(f"saved {len(TEXTS)} expected outputs to {a.save}")
    if a.compare:
        bad = compare_dir(TEXTS, a.compare)
        for name in sorted(TEXTS):
            RESULTS.append(("compare", f"{name} byte-identical to {a.compare}", name not in bad))
            print(f"  {'FAIL' if name in bad else 'ok  '} {name} byte-identical")
    null_calibration(a.sets)
    scale_null(a.sets)
    cov = coverage_planned(a.cov_sets, a.cov_n, a.cov_m)
    K = lcd_read.constants()
    if a.locked:
        print("\nthe lock's checks (--locked)")
        check("locked", "lcd_read.py's own fixed values: none reads PENDING", not lcd_read.pending(K))
        check("locked", f"COVERAGE ({lcd_read.COVERAGE}) equals the planned-design run's coverage, {round(cov, 3):.3f}",
              isinstance(lcd_read.COVERAGE, float) and near(lcd_read.COVERAGE, round(cov, 3)))
        check("locked", f"LOCKED['lcd_ref'] begins with REF_PREFIX {lcd_read.REF_PREFIX} (FACTS section 1)",
              str(lcd_read.LOCKED["lcd_ref"]).startswith(lcd_read.REF_PREFIX))
    else:
        print(f"\n(report) not run with --locked; lcd_read.py's values still PENDING: {lcd_read.pending(K) or 'none'}")
    fails = [r for r in RESULTS if not r[2]]
    print(f"\n{len(RESULTS) - len(fails)} of {len(RESULTS)} checks pass; {time.time() - t0:.0f} s in all")
    for c, w, _ in fails:
        print(f"  FAIL [{c}] {w}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
