# Protocol v4: the look on held-out LeetCode probes

DRAFT 11, Sat 2026-12-19 (EST): draft 10 with ERRATA_draft10.md (the continuation rehearsal's run lengthened to 8
updates) and round 8's two must-fixes (every job's exported time limit at most its part's, not only a TIMEOUT's; the job
given only LCD_SEED, LCD_OUT and PYTHON, never the submitting shell's environment, and every script setting PATH and
LC_ALL itself), with its should-fixes where noted under "Draft 11" in CHANGES.md. DRAFT 10 was draft 9 with round 7's must-fixes (the code's content bound by a hash every job checks,
and the full content of the environment, the weights and the code hashed before and after the runs; one job a part at
a time; a continuation rehearsed on Explorer; SBATCH_ARGS reduced to a fixed list; every job of a part held to the
part's output path; H1's printed sentence with its 1,024-token qualifier), round 7's should-fixes and nits, and
FACTS10.md's facts and decisions: the code math-56f735b, a time limit for each part, the caches under scratch, and the
measured content hashes (CHANGES.md lists every item, draft 10's under "Draft 10"). Binding at the dated lock commit
[pending]. Texts that cite it say "fixed before the runs". Times are US Eastern. MBPP numbers and LeetCode development
counts are development records (section 11; EVIDENCE.md, Fri 2026-12-18; DEV_RESULTS.md; FACTS8.md; FACTS9.md;
FACTS10.md): they size the test and are not predictions.

**State at this draft.**
- The training check is read: c = 12 on draft 4's 133 kept development probes (EVIDENCE.md 20:41; Explorer
  12714432; lcd_c.py sha256 af98aeb14716, rule of PROTOCOL_DRAFT bbf7baa), and c = 12 again on draft 5's 137 kept
  development probes (13 pass at update 100; DEV_RESULTS.md section 4).
- **Draft 5 changed n_h and n_v after c was seen.** The held-out set grew from 400 to 844 probes (kept: n_h from 359
  to 779) and n_v moved from 133 to 137 (section 2, which also says exactly what had been seen of the 200-update check
  at that moment).
  - The choice was made on development data only. No held-out probe has been evaluated.
  - The reason is power (section 5). At n_h = 359, E[m] was 25.1; at n_h = 779, E[m] = 52.8 (70.4 at the length
    check's c = 16, the locked training regime's figure; section 5).
  - The larger set also moved section 5 from step 2 to step 1: F30 = 7 is at most c = 12, so H = 100 and the order
    H1, H3, H2 are decided, without c₂₀₀. This consequence was visible when the set was chosen, and it is part of the
    choice made after c was read.
- **The length check is read** (FACTS8.md section 3; section 2). Its rule was written before its run. On the 1,758
  training problems the held-out runs use, at 1,024 tokens, c = 16 (Explorer 12722391). The 4,096-token evaluation
  answered .664 of the kept development probes at update 100, below the rule's .90, so **the outcome stays at 1,024
  tokens**, and the answered share at H is reported for each outcome seed. c = 16 is the check in the locked training
  regime: it is at least F16 = 4, so H stays 100. Step 1 was decided on c = 12 and is not decided again. E[m] at c = 16
  is 70.4, reported beside 52.8 wherever 52.8 is; the power figures stay at 52.8. c was 12 and 16 in two seed-1 runs
  differing in training set and code; run-to-run spread unknown.
- **The 200-update check is in a final state** (FACTS8.md section 4). Explorer 12716272 COMPLETED in 5 h 35 min. c₂₀₀
  = 0: training collapsed (the gradient norm reached 3.5 at update 180, and from update 190 nearly every reply reached
  1,024 tokens). Under step 1, c₂₀₀ is reported only. The rehearsals' draft jobs_prelock.json lists it with the role
  check200, COMPLETED, and the reader accepted it.
- **The rehearsals on real files passed with drafts 7's, 8's and 9's readers** (FACTS8.md section 1; FACTS9.md section 1;
  FACTS10.md section 1; section 7.1).
  - Draft 7's reader printed "every check passes under the rehearsal's own seeds and lengths" (REHEARSAL_draft7.txt)
    after seven readings, each failure before it a true catch (section 11). Draft 8's passed on its first reading
    (REHEARSAL_draft8.txt), its submission-path job 12726784 at seed 958, not the 960 draft 8 had named (section 7.1).
  - **Draft 9's folder rehearsal passed** (REHEARSAL_draft9.txt; sacct_reh9.txt; submissions_reh9.jsonl;
    rescore_agreement.json): a 2-update whole Qwen run, job 12729023, on d1029 in 8.1 minutes, a folder output read end
    to end through draft 9's lcd_submit.py; the rescoring job 12730069 on the CPU node d0144 in 1.6 minutes, agreeing
    with the in-run scores on 576 of 576 replies; `--prelock` built 211 study jobs.
  - Two lessons from running it (FACTS10.md section 1): `srun` inside a script that reaches the login node on stdin
    reads the rest of that script, so every `srun` in the protocol's commands takes `</dev/null`; and the three
    `reh-reader` jobs 12730166, 12730312 and 12730341 were readings stopped that way. They ran outside the study's names
    and folder, so by section 6's rule they are other projects' jobs: listed, never read.
  - The rehearsal's jobs 12719041–3 were submitted by hand, before lcd_submit.py existed, and are read for their files'
    formats only.
- **Draft 11's continuation rehearsal passed** (Sat 2026-12-19; REHEARSAL_draft11.txt; section 7.1): a whole Qwen run
  of 8 updates on 8 development probes (seed 966), cut off at a rehearsal-only limit of 10 minutes (12734133, TIMEOUT)
  and continued once (12735638, COMPLETED), then the rescoring job (12735785, 592 of 592 replies agreeing) and the full
  content hashes job (12737303, equal to `HASHES`), all through draft 11's `lcd_submit.py --rehearse` with the
  rehearsal's own script hashes and code folder; draft 11's reader exited 0. Draft 12 changes the reader and
  lcd_submit.py after it (the final check's M1 to M3), so draft 12's reader reads the same rehearsal files again before
  the lock (`lcd_read.py --rehearse`) and must exit 0.
- **The GPU is fixed: an A100 80 GB** (FACTS8.md section 2; FACTS9.md section 2; section 3): TresPerNode
  `gres/gpu:a100:1`, the constraint `a100@80g`, Features `a100@80g`, and a node of d1028 and d1029, the two that carry
  that feature.
- **The interpreter, the environment, the weights and the code are fixed** (FACTS9.md sections 2 and 3; FACTS10.md
  sections 2 and 3; section 2). The interpreter is /projects/MLIRLab/mistill/envs/mistill/bin/python, in an environment
  of 76 distributions shared with another project. The code is math-56f735b, which lets every part cut off at its
  time limit continue in its folder. Every job checks the interpreter's SHA-256, the environment's list of
  distributions and the SHA-256 of the code's Python files (`CODE_SHA`) at its start, and each GPU job a quick listing
  of the model folder it loads; the full content of the environment, both model folders and the code is hashed by a CPU
  job before the first held-out run and again after the last (section 7.4).
- The account is shared with other projects (FACTS7.md section 2). Two of this study's earlier jobs are held and never
  run: the arrays evidence-chq (12631591) and evidence-w2s (12631583). Section 6 gives the study's job scope and how
  the held arrays are treated.
- New in draft 10 (nothing here uses held-out data):
  - every job script checks `CODE_SHA`, the SHA-256 of the code folder's Python files, at its start, continuations
    included (sections 2 and 7.4; round 7 C's MF1, K's must-fix);
  - the full content hashes: a CPU job (jobs/hashes_run.sbatch) hashes the environment, both model folders and the
    code before the first held-out run and after the last; both must equal the locked values, or the test is void
    (sections 6 and 7.4; FACTS10.md section 3);
  - each GPU job checks a quick listing (path, size, time) of the model folder it loads, and puts every cache under
    /scratch/$USER/evid/cache (section 7.4; FACTS10.md section 3);
  - a time limit for each part: measuring runs 2 hours, the reference shift 1 hour, outcome runs 5 hours, every other
    GPU part 8 hours, rescoring and the hashes 1 day; a continuation is a TIMEOUT at the part's limit, read from the
    export's new Timelimit field (sections 3, 6 and 7.4; round 7 C's S2; FACTS10.md section 4);
  - one job a part at a time: lcd_submit.py refuses while a recorded job of the part is still queued, and the reader
    fails a part whose jobs ran at once (section 6; round 7 C's MF3); "submitted again at once" is gone;
  - every job of a part must have been given the part's output path, not only the completed one (section 6; round 7
    K's must-fix);
  - SBATCH_ARGS are exactly the partition, the part's limit, the constraint and the script, in that order (section
    7.4; round 7 C's MF5);
  - a seed's cost is its parts' completed jobs and their continuations; failed attempts are listed apart (section 3;
    round 7 C's S1);
  - a resumed run deletes the evaluations and samples written after its snapshot; the samplers' marks are saved 64
    probes at a time; the short run keeps a snapshot every 8 updates (section 2; round 7 C's S4, S8 and MF2);
  - rescoring runs with `python -P` and `--done-only`, over 18 runs; each rescored file records the code that made it;
    the reader counts the report only when its job, file and code check out (section 7.5; round 7 C's S3, K's
    should-fix);
  - the continuation rehearsal, with the rehearsal's own script hashes and code folder (section 7.1; round 7 C's MF4
    and S7);
  - H1's sentence, as the reader prints it, says "fixes them (a greedy reply passing within 1,024 tokens)" (section 4;
    draft 9's known defect 1).
- Unchanged since draft 9: section 5's rule, H = 100 and the order H1, H3, H2; the deduplication rule; the test; the
  interval; Holm's step-down after H1; the seeds; bar (a); `RANKED`; every threshold and seed of the calibrations; and
  every numeric.py option of the held-out job scripts but the short run's `--snapshot-every 8`, one of numeric.py's free
  settings, which changes no output.

## 1. What is tested

**The claim.** Before any weight update, the look ranks held-out LeetCode problems that Qwen3-4B never gets right by
whether GRPO training on the problems the model sometimes solves (1,754, plus 4 never solved and mostly unanswered)
will fix them, better than a short run of the same model that spends the same replies (H1). The look is one averaged
GRPO gradient, a weight copy moved along it, and probes sampled along the way (section 3).
- *Never right*: right in none of 8 sampled replies.
- *Fixed*: the greedy reply passes at the training horizon H, within 1,024 tokens (section 2: on LeetCode "fixed"
  partly means "fits in 1,024 tokens").
- *Analysis population*: held-out never-right probes kept by deduplication, less those whose starting greedy reply
  passes in two or more outcome seeds. Every claim names this population.
- *Training set*: the 1,754 problems right in 1 to 7 of 8 starting replies, plus the 4 never right with under half
  their replies answered (section 2). No never-right problem with at least half its replies answered is trained on.

**What it is not.**
- Not what the reward teaches. On MBPP, a step with rewards dealt at random kept most of the ranking (area .828
  against .914), and the look does not beat it by section 4's test (p .137; section 11). A reward-specific reading
  needs H3 to beat.
- Not that training moves along the look's image: marks fixed in advance refuted that on CodiEsp (EVIDENCE.md 07:06).
- Not a forecast of training length or of sampled pass rates, nor a training method.
- Scope: one task (LeetCode, Python), one forecast model (Qwen3-4B, thinking off), one training set (above), one
  horizon, LoRA, one learning rate, GRPO with no KL or entropy term, one reply length (1,024 tokens).
  Llama-3.1-8B-Instruct is a rival only, in one named, untuned configuration.
- Inference is conditional on the runs made: the test swaps, and the intervals resample, probe families, not seeds.

## 2. Data, outcome and training

**Data** (EVIDENCE.md 17:53, 18:13; DEV_RESULTS.md section 4; full hashes at the lock [pending]).
- Source: LeetCodeDataset (newfacade, Apache-2.0), turned into MBPP's layout by round16/lcd_prep.py.
  - The prompt shows the shortest assert of the problem's check(); scoring runs the full check (numeric.py `passes`).
  - 2,752 problems are kept; 117 are dropped because their reference fails its own tests (lcd.jsonl, sha256
    4bba94887de72bad).
- Base rates: Qwen3-4B, 8 replies, 1,024 tokens (Explorer 12711767; numeric.py's rates layout, FORMATS.txt). Never
  right: 998 problems; 994 of them with at least half their replies answered.
- Split (lcd_split.py, draft 5) of the 994, in the order drawn from seed "lcd-split/0" (draft 4's order): the first 150
  are development probes; every later one, 844, is a held-out probe. The script asserts that draft 4's 400 held-out
  probes are the first 400, in order. The development probes are draft 4's.
- **Membership, checked by lcd_dedup.py.** 2,752 = 1,754 sometimes right + 4 never right with under half answered +
  150 + 844. Training is the 1,754 + 4 = 1,758. All sets are disjoint; any other count stops the script.

**Why the held-out set was enlarged, and when.**
- Draft 4 kept 444 never-right problems out of both probe sets and trained on them. Draft 5 holds them out as well.
- The choice was made after c was seen, on development data only; no held-out probe has been evaluated as a probe
  (both checks trained on the 444 problems that are now held-out probes, as training problems, and evaluated only
  development probes).
- Why: power. Section 5 gives the test's power at both sizes; the larger set roughly doubles E[m].
- **What had been seen of the 200-update check when the choice was made.** The choice fell between 21:55:24 on Fri
  12-18 (the commit recording MBPP's re-reading) and 21:57:54 (the larger split's script written; its files at
  21:58:07, the deduplication at 21:58:32): the power run, then the split. Draft 5 was started at 22:01:06.
  - The only output of the 200-update check (Explorer 12716272) seen by then was its log line, printed every 5
    minutes by a watcher: the greedy share passing among the 150 development probes at update 0 (.007) and at update
    25 (.060). The watcher's lines at 21:52 and 21:57 show only updates 0 and 25. Update 50 (.060) was first printed
    at 22:03, after the choice.
  - No evaluation file of that check was opened, and no count over the 137 kept probes was made from it.
  - For comparison, the 100-update check (c = 12) had printed .030 at update 25.
  - Under draft 4, c₂₀₀ decided whether H3 stayed in the order (step 2 against step 3). So the 200-update check is the
    one input that could have steered the choice. What had been seen of it is the two log values above.
- Why the 444 add little to training: none was right in 8 starting replies, so in GRPO groups of 8 they mostly give
  all-failed groups, with zero advantage. This GRPO has no KL or entropy term, so such a group contributes no gradient
  at all. Removing them raises the share of informative groups. It is not zero change: as training improves, some
  would become mixed.
- **The first checks are planning evidence from a different training distribution.** The checks c and c₂₀₀ were
  trained on 2,202 problems, the 444 included; the held-out runs train on the 1,758 without them. Removing the 444
  changes sampling frequencies at a fixed number of updates, and can change learning where problems become mixed. So
  c, c₂₀₀, E[m] at c = 12, the floors and the power figures are heuristic planning evidence transported from that
  other regime, not a validation of H for the locked runs. Draft 7 said that a new development check on the 1,758
  would be needed if H were still open. The length check (below) is such a check, run under a rule fixed before it ran:
  its c is 16, at least F16 = 4, so H stays 100. H is not chosen again from it.
- The direction of the effect on m is unknown: more informative groups may push it up; hard problems that become
  mixed and are no longer trained on may push it down. Step 1 holds unless E[m] is overstated 1.7-fold (12/7).
- H and the order stand whatever m turns out to be. The realized m is reported beside the planning value 52.8 and the
  locked-regime figure 70.4 (section 5), and the paper says that n_h was chosen after c was seen.

**The length check, and the outcome's length** (FACTS8.md section 3; development probes only).
- **Its rule was written before its run**, in the code repository's protocol/v3/DEV_FORECAST.md at Sat 02:45 EST, and
  is quoted in the next commit's entry, "the length check read". The rule, as quoted: "If at update 100 the
  4,096-token evaluation answers at least .90 of the kept development probes and its c is at least the 1,024-token c,
  the outcome's greedy evaluation at H uses 4,096 tokens … Otherwise the outcome stays at 1,024 tokens, and the paper
  reports the answered share at H beside every result and says that on LeetCode "fixed" partly means "fits in 1,024
  tokens". Either way, this run's c is reported as the check in the locked training regime; H stays 100 unless its c
  is below F16 = 4, in which case no held-out run is made."
- The run: Explorer 12722391, code math-185f9b4 (which adds `--eval-max-new`: the same greedy evaluation again at
  4,096 tokens, into evals_long/), seed 1, 100 updates, draft 5's training set (the 1,758) and the 150 development
  probes, on an A100 80 GB. It COMPLETED in 4 h 53 min.
- On draft 5's 137 kept development probes, greedy, share answered / count right:

| Update | 1,024 tokens | 4,096 tokens |
|---|---|---|
| 0 | .956 / 1 | .978 / 0 |
| 25 | .942 / 4 | .942 / 5 |
| 50 | .891 / 9 | .912 / 11 |
| 75 | .788 / 12 | .803 / 15 |
| 100 | .620 / 16 | .664 / 16 |

- c (right at update 100 and not at update 0) is 16 under each limit.
- **The decision.** .664 < .90, so **the outcome stays at 1,024 tokens**: the held-out runs' greedy evaluations run at
  1,024 tokens, and no held-out script passes `--eval-max-new` (test_reader.py checks the scripts).
  - **The answered share at H is reported for each outcome seed.** The reader prints, for each of seeds 41 to 43, the
    share of the n_h kept held-out probes whose greedy reply at H is answered (its evaluation file's "answered").
    This is a report, not a test, and it voids nothing.
  - The paper reports it beside every result and says that on LeetCode "fixed" partly means "fits in 1,024 tokens".
- **The check in the locked training regime.** This run's c, 16, is at least F16 = 4, so H stays 100. Step 1 was
  decided on c = 12 (section 5) and stands. E[m] at c = 16 is 70.4 (section 5). It is reported beside 52.8, wherever
  52.8 is, as the locked-regime figure, and the power figures stay at 52.8, the smaller figure, decided before.
- **What the two counts show** (round 6 C's S2 and K's M1). c was 12 and 16 in two seed-1 runs differing in training
  set and code: the first 100-update check (code 5744c5a, 2,202 training problems) had c = 12; this one (code
  math-185f9b4, the 1,758) has c = 16. Run-to-run spread unknown. The difference of 4 is not read as the effect of
  either difference, nor as the spread between runs of the same settings, which no run has measured.
- **Also seen.** Four times the room barely raises the answered share at update 100 (.620 to .664), so the lengthening
  of replies is not only a cut at 1,024 tokens. At update 0 one probe passes at 1,024 tokens and not at 4,096. The
  longer evaluation runs in batches a quarter the size (eval_batch // 4), and greedy decoding is not bitwise stable
  across batch sizes.

**Deduplication** (lcd_dedup.py; dedup_lcd.json, draft 5, removed 13 of 150 development probes, all by family, and 65
of 844 held-out probes, by family and reference: n_v = 137, n_h = 779). All 359 of draft 4's kept held-out probes are
kept. The rule is draft 4's:
- Family key: the slug cut before its first "-"-separated token that is a Roman numeral from i to x
  ("jump-game-ii" → "jump-game"). As implemented and fixed now:
  - a slug led by such a token keeps the whole slug;
  - the pronoun "i" counts ("can-i-win" → "can").
  - Every key that differs from its slug is printed and recorded.
- A probe is removed if a training problem shares its family key, its slug, its question id, or the Python token
  sequence of its reference (comments, line breaks and indentation tokens dropped).
  - The question-id check is an assertion: ids derive from question ids, and every id is asserted unique.
  - A reference that does not tokenize stops the script.
- n_v moved from 133 to 137 because the training set is smaller: 4 development probes no longer share a key or token
  sequence with a training problem. They did share one with the 444 that the checks trained on. c is unchanged by
  them: none of the 4 is fixed at update 100 (c = 12 on the 133 and on the 137).
- Removed probes are not replaced. The script must reproduce the kept lists c was counted with (`--same-as`, draft 5's
  run, c = 12 on the 137) and keep every held-out probe draft 4 kept (`--draft4-held`), or the lock is not made.
- Also recorded, removing nothing:
  - family clusters (kept probes linked by a shared key or token sequence, named by their first probe in split order);
  - difficulty and date;
  - the top decile by TF-IDF statement similarity to training;
  - kept held-out probes that share a family key or token sequence with a development probe (section 9);
  - input hashes, n_h and n_v.
- Held-out runs read only the kept probes: lcd_dedup.py writes the kept split (split_lcd_held_kept.json), the held
  split restricted to them, and every held-out run reads it. Its SHA-256 is the "split" every look-layout file records.
  Every held-out job script stops unless the kept split it reads has the locked SHA-256 (`KEPT_SHA`, draft 9) and holds
  779 probes.

**Training (MBPP's).**
- GRPO with LoRA, no KL or entropy term; AdamW at a constant 5e-5; clip 1.0.
- 16 problems of 8 replies an update; 1,024 tokens; thinking off; the 1,758 training problems only (every update's
  problem ids are checked against the split's training list).
- Always passed: `--prompts 16 --k 8 --max-new 1024 --steps`. The held-out scripts pass numeric.py's train options
  exactly as the rehearsal's scripts did (section 7.4; jobs/*.sbatch; test_reader.py compares each command with the
  rehearsal's, option by option), the short run's `--snapshot-every 8` (a free setting, below) excepted.
- Greedy evaluations of the kept held-out probes every 25 updates to H, at 1,024 tokens.

**Outcome.**
- Qwen3-4B seeds **41, 42, 43**.
- A probe is excluded if its update-0 greedy reply passes in at least two seeds (e of them); n = n_h − e.
- A probe is *solved* if its greedy reply at H passes in at least two seeds; m are solved.
- H = 100 or 200, from the addendum (section 5). Now H = 100 (step 1).
- The greedy evaluation runs at 1,024 tokens (the length check, above). For each seed, the reader prints the share of
  the n_h kept probes whose greedy reply at H is answered, as a report.

**Code** (FACTS9.md section 3; FACTS10.md section 2).
- numeric.py at commit 56f735b of the code repository's local branch, deployed on Explorer as the code folder
  /scratch/$USER/evid/code/math-56f735b. `CODE_DIR` is fixed as that folder (draft 12; the final check's S6): it
  cannot be named after the lock commit, which holds lcd_read.py and so `CODE_DIR`, and numeric.py does not change
  again before the runs. The protocol's own scripts are copied into the folder at the lock; their hashes, not the
  folder's name, bind them. It adds
  to 30d4394 ("numeric look: record --like in made_with"), which the format rehearsal ran, what lets a part continue
  across jobs:
  - from 92c4a57 (numeric_92c4a57.diff), which draft 9's folder rehearsal ran: the end sample is saved 64 probes at a
    time (END_CHUNK), each chunk with its own seed (seed × 1,000,003 + 17 + c, c the chunk's first probe index), in
    end_sample.parts.json, which the final end_sample.json replaces; training resumes from its snapshot (every 10
    updates by default; the snapshot of the final weights is kept until done); numeric.py refuses to resume a folder
    whose snapshot was made with other settings ("holds a run with other settings"), and a parts file refuses other
    made_with;
  - from 56f735b (numeric_56f735b.diff; round 7 C's S4 and S8): **a resumed run deletes the evals/, evals_long/ and
    samples/ files whose step is above the snapshot's step**, which came from the trajectory that was cut off and are
    made again; and **each look mark** (the look, the shuffled look, the random direction, 64 more, T = .5, T = .7) **is
    sampled 64 probes at a time**, each chunk with its own seed, (seed + int(mark)) × 1,000,003 + c, saved in
    <out>.chunks.json, so a job cut off goes on from its last saved chunk; the output file keeps one part a mark, its
    format unchanged, and the chunk file is deleted at the end.
  - **What is tested** (36 of 36 numeric tests; ruff clean): a run cut at its fourth update, with a snapshot at 2, ends
    with evals/0003, evals/0004 and samples/0003 identical to an uncut run's; a look cut in its second mark's first
    chunk ends equal to an uncut one and samples only that mark's two chunks again; and (92c4a57) a run cut in its end
    sample's second chunk ends byte-identical to an uncut run and samples only that chunk again. Draft 9 said that "a
    run cut off and continued ends byte-identical to an uncut one"; that claimed more than was tested for a cut during
    training (round 7 C), and it is replaced by this list. The code repository's full suite has 519 passing; its three
    failures, in test_report_v2.py, fail the same way without the change (an older protocol's report).
  - The seeds of the end sample (92c4a57) and of the look's marks (56f735b) differ from 30d4394's; nothing locked used
    the old ones.
  - `--snapshot-every` is one of numeric.py's free settings (its `free` tuple: out, run, snapshot_every), not compared
    on resume. jobs/short_run.sbatch passes `--snapshot-every 8` (round 7 C's MF2): a short run of 16 updates then
    keeps snapshots at 8 and 16, and a job cut off in its 48-reply end sample resumes from update 16, not from update
    10 with six updates trained again. Every other held-out training script keeps the default, 10.
  - The length check ran math-185f9b4, which adds `--eval-max-new`; the held-out runs do not use it.
- **The code's content** (FACTS10.md section 3; round 7 C's MF1, K's must-fix). The code folder's path is bound
  (`CODE_DIR`, draft 9); its content is bound too. `CODE_SHA` is the SHA-256 of
  `cd $CODE_DIR && find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum`, locked. Every job
  script checks it at its start, beside the interpreter and environment checks; a continuation is a new job and checks
  it again, so the code cannot change between a part's jobs without stopping the next one. The reader prints
  `CODE_SHA` and the scripts' check, and the full content hashes jobs record it (section 7.4).

**Interpreter, environment and weights** (FACTS9.md section 2; FACTS10.md section 3).
- **The interpreter** (lcd_read.py `PYTHON_PATH`): /projects/MLIRLab/mistill/envs/mistill/bin/python, which resolves to
  Python 3.11.16, a file whose SHA-256 is bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94
  (`PYTHON_SHA`). Its environment is a uv environment without pip, of 76 distributions, which include
  torch==2.11.0+cu128, transformers==5.16.1, accelerate==1.14.0 and numpy==2.4.6. Their list, as sorted lowercase
  `name==version` lines from importlib.metadata (env_freeze.txt), has the SHA-256
  6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99 (`ENV_SHA`; the package list hashed).
  - The environment belongs to another project of the same author and is shared, so it could change under the runs.
    Every job script therefore checks, at its start, the SHA-256 of the file `$PYTHON` resolves to and of its
    environment's list, and stops if either differs. lcd_submit.py refuses any `PYTHON` but the locked path (section
    7.4). The list checks names and versions only, so an edit inside a distribution passes it (round 7 C); the full
    content hash below covers that.
  - Every job script sets PYTHONPATH to the code folder's src and runs Python with `-s` (and `-s -P` for the two
    scripts that live in the held-out folder, refshift_v4.py and lcd_rescore.py, so that folder is not put first on
    sys.path), so the code read is the code folder's.
- **The full content hashes** (FACTS10.md section 3; round 7 C's S5). Measured on 2026-12-19 on a CPU node (short
  partition, 4 cores):

| What | Folder | Files | Size | Time | SHA-256 |
|---|---|---|---|---|---|
| Environment | /projects/MLIRLab/mistill/envs/mistill | 28,484 | | 207 s | 1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12 |
| Qwen3-4B | /scratch/$USER/empty-trap-models/Qwen3-4B, a link to /projects/MLIRLab/mistill/models/Qwen3-4B | 42 | 7.6 GB | 53 s | 3ac04e184ae7b4d74d6c98718ca61d93563394474761c27f1de1760df085ac54 |
| Llama-3.1-8B-Instruct | /scratch/$USER/empty-trap-models/Llama-3.1-8B-Instruct, a link to /scratch/$USER/empty-trap-llama/Llama-3.1-8B-Instruct | 14 | 15 GB | 94 s | c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f |

  - Each is `cd -P DIR && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum`: the environment without
    `-L` (links not followed), each model folder with `find -L` (links followed). Qwen's hash was the same in two runs
    an hour apart. The environment and Qwen's weights are in another project's folders, shared by the same author.
  - These three, `CODE_SHA` and the two quick listings below are lcd_read.py's `HASHES`. A CPU job, jobs/hashes_run.sbatch,
    records all six once before the first other held-out submission and once after the last held-out job and before
    the manifest commit; the reader requires both records to equal `HASHES`, or the test is void (sections 6 and 7.4).
  - **The quick listing.** Every GPU job also checks, at its start, the SHA-256 of a listing of the model folder it
    loads, each file's path, size and modification time
    (`find -L DIR -type f -printf '%P %s %T@\n' | sort | sha256sum`), locked as `QWEN_LIST` and `LLAMA_LIST`. A full
    content hash in every GPU job would cost about 6 minutes of GPU time a job, roughly 4 GPU-hours over the study, so
    the full hash runs twice, on a CPU.
  - What remains trusted is stated in section 6: an edit between the two full hashes that keeps sizes and times, and is
    undone before the second.
- **Caches** (FACTS10.md section 3). Explorer's home folder is over its quota (a write there failed with "Disk quota
  exceeded"). Every job sets HF_HOME, XDG_CACHE_HOME, TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR to folders under
  /scratch/$USER/evid/cache. The study's jobs wrote nothing to the home folder in the rehearsals, but a library cache
  could. The interpreter itself lies under the home folder (~/.local/share/uv); reading it is unaffected.
- The lock checks `--end-sample`, `--shuffle-reward` (its own generator), sampling after given updates, per-update
  problem ids, saved replies, and that no schedule depends on `--steps`.
- **File formats, known from numeric.py at 30d4394 and refshift_v4.py (FACTS section 1; FORMATS.txt).** math-56f735b
  writes the same final files; while a part is cut off it also holds end_sample.parts.json, a look's <out>.chunks.json,
  and its snapshot.
  - A look-layout file's made_with has exactly the keys measured, rate, like, split, random, heat, n, seed and
    max_new (`MADE_WITH` in lcd_read.py), the --at 0 files included. Before 30d4394 there was no `like`.
  - `measured` is the SHA-256 of the measuring run's noise_sums.pt (`MEASURED_FILE` = "noise_sums.pt").
  - refshift_v4.py replaces round16/refshift.py for this protocol: marks 0, 2, 4, 8 and 16 only, and made_with
    {measured, rate, like, reference}, `reference` being the SHA-256 of lcd_ref.json (2,752 references, sorted keys;
    its SHA-256 begins 6eb9ed3a21ff0aef, `REF_PREFIX`).
  - An evaluation file (evals/NNNN.json) gives each probe "right" and "answered", 0/1, and the greedy "reply"; the
    answered share at H comes from "answered". A sample file (samples/NNNN.json) gives lists, with the reply "texts".
    end_sample.json and the look's files give right, answered and tokens without texts (section 7.5).
  - The scheduler export (sacct, section 7.6's command) gives a job's state, submit, start and end times, elapsed
    time, time limit (draft 10), allocation, working folder and node, but neither its GPU type nor its method, seed,
    part or output path. Those come from the submission record written at submit time by lcd_submit.py, with
    scontrol's TresPerNode and Features, the sbatch line, whose constraint names the GPU's memory, and the SHA-256 of
    the script submitted (sections 3, 6 and 7.4).
- Model ids and config.json field names (lcd_c.py `QWEN`, `LLAMA`, `CFG`, matched exactly): `lcd_c.py --check-only` on
  the training checks confirms `QWEN` and the fields a check holds; the checks are Qwen runs, so `LLAMA` and the
  sampling fields (sample_at, sample_n, end_sample) are confirmed by the format rehearsal's Llama and short runs
  (section 7.1).
- If numeric.py records a hash of each update's replies (`replies_sha256`), the reader reports how often the shuffled
  pairs agree.

## 3. The look and its rivals

Scores are per probe, higher meaning "more likely solved". Replies are at temperature 1 with 1,024 tokens unless
stated. **The look and every rival use three seeds**, fixed in lcd_read.py:

| Method | Seeds |
|---|---|
| Look | 21–23 |
| Shuffled-reward look | 21–23 (paired with the look) |
| Random direction | 31–33 |
| Matched short run | 51–53 |
| 64 more starting replies | 61–63 |
| T = .5 | 64–66 |
| T = .7 | 67–69 |
| Llama | 44–46 |
| Whole Qwen run | 71–73 |

The base-rate job's seed is 0 (lcd_dedup.py `RATES`), equal to none of these, so no seed is raised (draft 12; the
final check's S6). The rehearsals use seeds 900 to 999, never these.

**The look.**
- Measuring run: `numeric.py train --lr 0`, 16 updates of 16 × 8 replies (2,048), seed s. The look uses the mean of
  the per-update mean gradients. The run writes noise_sums.pt.
- Step: `numeric.py look --measured <run> --like 5e-5 --at 2,4,8,16 --n 16 --seed s`. Score: the share passing over
  the 64 replies.
- The scores file's made_with must have exactly numeric.py's nine keys, record `like` 5e-5, record as `split` the
  SHA-256 of the kept split, and record as `measured` the SHA-256 of its own measuring run's noise_sums.pt. So a look
  file and a shuffled-look file cannot be exchanged.

**Rivals.**
1. **Matched short run (H1):** training at 5e-5, 16 updates of 16 × 8, seed s. It takes 16 replies a probe after
   updates 2, 4, 8 and 16, then 48 more at update 16 (`--end-sample 48`).
   - H1's score: the share passing over the first 64, the same replies as the look.
   - *End-only short run* (bar (b)): the 64 replies at update 16, MBPP's allocation.
2. **Shuffled-reward look (H3):** the look's measuring run with `--shuffle-reward`; step and score as the look's.
   - Its per-update problem ids must equal the look's, or the run counts as failed.
   - It tests sharpening.
3. **T = .5, T = .7:** `look --at 0 --heat T --n 64`; score: the share passing.
4. **64 more starting replies:** `look --at 0 --n 64`; score: the share passing.
   - numeric.py's look takes a measuring run for every file. The scripts give the --at 0 rivals the look's measuring
     runs in section 3's order (61, 64 and 67 with 21; 62, 65, 68 with 22; 63, 66, 69 with 23), as the rehearsal gave
     them its one measuring run.
5. **Random direction:** `look --measured <look run> --random --like 5e-5 --at 2,4,8,16 --n 16 --seed s`, as long
   as the look's direction; scored as the look. Its made_with `measured` must equal the paired look's (31 with 21, 32
   with 22, 33 with 23).
6. **Finished Llama run (H2):** Qwen's settings, untuned, the same 1,758 problems, trained to H, then
   `--end-sample 64`. Score: its share passing.
7. **Reference shift, an oracle diagnostic:** refshift_v4.py on each look run, at marks 0, 2, 4, 8 and 16. Score: the
   mean per-token log-probability of the reference completion, averaged over marks 2–16, less mark 0. Its file's
   made_with `measured` must equal the paired look's, and its `reference` must be the SHA-256 of lcd_ref.json fixed at
   the lock.
8. **Whole Qwen run (reported rival, outside the order):** an independent outcome-style run, trained to H, then
   `--end-sample 64`. It has two scores: its greedy pass at H, and its share passing over the 64 replies.

**Costs.** The minutes in the table are planning estimates; measured minutes replace them.
- Rate: R = 22,016 replies in 144 A100-minutes = 152.9 a minute (base-rate job).
- T, a 100-update Qwen run: about 120 minutes. The check took about 2 h on one A100, its 150-probe evaluations
  included (PLAN_v7's 45 came from MBPP). The length check took 4 h 53 min, with a second evaluation at 4,096 tokens
  in quarter-size batches, so it does not measure T.
- Table at n_h = 779, H = 100:

| Method (a seed) | Gradient replies | Probe replies | Planning minutes |
|---|---|---|---|
| Look; shuffled look | 2,048 | 49,856 | .16 T + 326.1 = 345.3 |
| Matched short run, with its end-only 48 | 2,048 | 87,248 | 345.3 + 244.6 = 589.9 |
| Random; 64 more; T = .5; T = .7 | 0 | 49,856 | 326.1 |
| Qwen outcome run | 12,800 | 3,895 greedy | T + 20.6 = 140.6 |
| Whole Qwen run | 12,800 | 3,895 greedy + 49,856 | 140.6 + 326.1 = 466.7 |
| Llama run | 12,800 | as the whole run | not estimated (8B parameters; MBPP: 54.6 min, GPU type unrecorded) |
| Reference shift | 0 | forward passes | 3.6 × 779/150 × 5/6 = 15.6 |

- 49,856 = 64 × 779; 326.1 = 49,856/R. 87,248 = 112 × 779; 244.6 = 37,392/R, the 48 more replies a probe.
- 3,895 = 5 × 779 greedy replies; 20.6 = the 3,145 beyond the check's 750 evaluations, over R.
- On these estimates the look costs about 2.5 times an outcome run and .74 of a whole run read by 64 replies (at
  draft 4's n_h = 359: 1.3 and .61). The look's probe replies grow with n_h; the outcome run's gradient replies do
  not.
- The rehearsal's timings (FACTS9.md section 3; section 8) put a whole Qwen run at about 7 to 7.5 hours and a Llama run
  at about 8.5 to 9, so a Llama run needs two jobs of the 8-hour limit, a whole run may, and a matched short run (589.9
  planning minutes) may too (section 6; round 7 C and K).
- **The GPU: an A100 80 GB, by constraint, on d1028 or d1029** (FACTS8.md section 2; FACTS9.md section 2). Every
  held-out GPU job requests it: lcd_read.py `GPU` = "a100", the type scontrol's TresPerNode names (`gres/gpu:a100:1`),
  and `GPU_CONSTRAINT` = "a100@80g", the `--constraint` that selects the 80 GB nodes.
  - Explorer's A100 nodes are 40 GB (d1026: Gres gpu:a100:3, no a100@80g feature) and 80 GB (d1028 and d1029:
    AvailableFeatures zen2,prod,ib,a100@80g, Gres gpu:a100:4). TresPerNode reads `gres/gpu:a100:1` on both and does not
    show the memory. The memory shows in the sbatch line's constraint, in scontrol's `Features=a100@80g` (visible only
    while the job exists) and in the node the export's NodeList names (`GPU_NODES` = d1028, d1029).
  - A rehearsal job (12721558) ran out of GPU memory on the 40 GB node. Every later job used `--constraint=a100@80g`
    and ran.
  - **A job ran on the named GPU** (draft 9; round 6 C's S1 and N2, K's M2) when its recorded TresPerNode is exactly
    `gres/gpu:a100:1` (one GPU, of type a100), its recorded sbatch line carries `--constraint=a100@80g`, its recorded
    Features is `a100@80g`, and the export's NodeList names d1028 or d1029. A run cancelled before it started has no
    node and is not held to the node. A hand entry has none of these. NodeList is the one scheduler-measured fact of
    the four, and it suffices: d1028 and d1029 carry only 80 GB A100s (round 7 C).
- **Measured minutes.**
  - Every held-out job is submitted by lcd_submit.py from the locked code folder, with its job script
    jobs/<method>_<part>.sbatch (section 7.4). lcd_submit.py:
    - checks the method, seed and part against section 3, and that the output path is absolute;
    - checks the environment: `PYTHON` is the locked interpreter's path; no SBATCH_* variable is set (sbatch would take
      it over the script's #SBATCH lines); no PYTHON* variable but PYTHON and PYTHONPATH;
    - checks that it runs from the locked code folder (`CODE_DIR`, once filled), and that the script is exactly
      jobs/<method>_<part>.sbatch for the record's method and part, in that folder, and its SHA-256 the locked one
      (`SCRIPTS`, once filled);
    - **checks SBATCH_ARGS against a fixed list** (draft 10, round 7 C's MF5 and S2): exactly `-p gpu --time=<the
      part's limit> --constraint=a100@80g jobs/<method>_<part>.sbatch` for a GPU part, and `-p short
      --time=1-00:00:00` and the script for rescoring and the hashes jobs (CPU jobs, no constraint), in that order and
      spelling, nothing else: no `--gres`, `-c`, `--mem`, `--gpu-freq` or any other option, so a job's resources come
      from the locked script's #SBATCH lines alone; the part's limit is section 7.4's (lcd_read.py `LIMITS`);
    - checks that the script sets no array, requeueing, constraint, partition, time, working folder or environment in
      its #SBATCH lines, and ends with section 6's line listing its written files;
    - lists the queue (squeue) and refuses while it holds any study job other than this mode's own and the held
      arrays (section 6), and (draft 10, round 7 C's MF3) while it holds a job that the record lists for the same
      method, seed and part;
    - runs sbatch in the code folder, so the job's WorkDir is that folder, with `--no-requeue`, the job name
      evidence-lcd-held and `--export=LCD_SEED=<seed>,LCD_OUT=<out>,PYTHON=<the locked interpreter>` (draft 11: no `ALL`,
      so no other variable of the submitting shell reaches the job; each script then sets
      `PATH=/usr/bin:/bin:/usr/sbin:/sbin` and `LC_ALL=C` itself);
    - appends to the submission record (submissions.jsonl), at submit time: the job id, method, seed, part, output
      path, scontrol's TresPerNode and Features (visible only while the job exists), the sbatch line, the SHA-256 of
      the script submitted and the time.
    The record is committed after each submission.
  - If sbatch times out, lcd_submit.py lists the queue again and takes exactly one new job of that name as the
    submission; otherwise, or if the record cannot be written, it records nothing, exits 3 and prints the command for
    a **hand entry**. If scontrol fails, the job is recorded with an empty TresPerNode and Features.
  - A hand entry (`lcd_submit.py --hand`) is a dated line for a job that was submitted and not recorded: the same
    fields, an empty TresPerNode and Features, the script's SHA-256, the time it was written, and why. The reader lists
    every hand entry, counts its job as an attempt like any other (section 6), does not hold it to the recording
    window, and takes no GPU type from it.
  - After the runs, a committed sacct export (section 7.6) gives each job's state, submit, start and end times, elapsed
    time, time limit, WorkDir and node. The reader reconciles the record and the export by job id (section 6).
  - **A method's cost** (draft 10, round 7 C's S1) is the mean, over its seeds that have their completed jobs (one a
    part) and whose counted jobs all ran on the named GPU, of the summed elapsed minutes of **each part's completed job
    and its continuations** (section 6: the jobs of a part cut off at its time limit, whose work the completed job
    goes on from). The other jobs of a seed, its **failed attempts** (a job that failed, was cancelled or was cut off
    short of its part's limit, and every job of a run that failed), are listed on a line of their own, by method,
    seed, part, job, state and minutes, and are not in the figures. Draft 9 summed every job, so a cancel just before
    the limit added up to 8 GPU-hours to a seed and could move H2's cost ratio (round 7 C); a continuation, which is
    counted, can only come from the scheduler's limit. The reader prints beside each figure the minutes in
    continuations ("of which X in continuations").
  - A counted job not on the named GPU (another type, no constraint, other Features, another node), or whose GPU type
    is not recorded (a hand entry, or an empty TresPerNode), takes its seed out of that cost. Beside it, where the
    seeds counted differ, the reader prints the same mean over every seed with its completed jobs, of any GPU type,
    with that count. An extra `--gres` that once could drop a chosen seed from the figure is now refused (above).
  - The reader reports the costs, with the seeds counted, and the ratios Llama/look, look/whole run and look/outcome
    run, all on the named GPU ("a100 by constraint a100@80g", on nodes d1028, d1029). A ratio with a side missing on
    the named GPU is "not measured", and no cost claim is made.

## 4. Primary tests

**Statistic.** For each method and seed, the ROC area of the score against solved over the n probes, ties counted
half (tie shares reported). A method's score is its three seeds' mean area. Each difference is the look's less the
rival's.

**Test: one-sided paired permutation test, 4,000 permutations, seed 1** (lcd_read.py `perm_swaps`, `perm_test`).
- Families: dedup_lcd.json's clusters, restricted to the n probes (the family rule). With every cluster a single
  probe, each probe is swapped alone.
- Under the null, each family's look and rival scores are swapped with probability 1/2, independently of the other
  families. A swap exchanges every probe of the family and all three seeds at once: the look's k-th seed with the
  rival's k-th, in section 3's order.
- The statistic is the difference of the seed-mean areas, recomputed after the swaps.
- p (look better) = (1 + the permutations whose statistic is at least the observed one) / 4,001. p (rival better)
  is the same with "at most". Counting the observed assignment keeps both above 0.
- The test is antisymmetric: exchanging the two methods exchanges the two p values (test_reader.py checks it).
- **Mid-ranks (`RANKED`).** Against the reference shift, whose score is a log-probability and not a share of passing
  replies, both methods' scores enter the swap as within-seed mid-ranks divided by n. For the share-scored rivals of
  two groups, section 7.1's scale null chose raw scores or mid-ranks by a rule declared before it ran:
  - Llama's group: Llama's end share, and the whole run read both ways;
  - bar (b)'s group: 64 more starting replies, T = .5, T = .7, the random direction and the end-only short run.
  Draft 5's run chose raw scores for both groups, so `RANKED` = ("refshift",), fixed. Its tails were near 0 (section
  11): raw scores are conservative against rivals on another scale, so the test has less power against them, and not
  beating Llama's end share or a bar (b) rival is weaker evidence than its p value suggests. The rule is kept as
  declared, not retuned after its results were seen; the reader prints this note beside H2 and in bar (b)'s override.
  H1 and H3 use raw scores: their rivals are the look's own procedure on the same scale. With mid-ranks the areas, and
  so the observed statistic, do not change, and the swap exchanges values on one scale. That variant is approximate,
  because the ranks are taken before the swap.
- The statistic is linear in the swap indicators (lcd_read.py `swap_coef` gives the derivation), so each
  permutation's statistic is computed exactly in one product. test_reader.py checks it against areas recomputed
  after the swaps.

**Interval: stratified family-cluster percentile bootstrap, 4,000 draws, seed 0** (lcd_read.py `boot_weights`).
- Clusters: dedup_lcd.json's clusters, restricted to the n probes.
- Each draw resamples, with replacement and separately, the clusters holding a solved probe and those holding none,
  each to its own count.
- Each draw recomputes every seed's area of both methods, weighting probes by their cluster's draw count, and takes
  the difference of the means. A draw lacking a class (possible only when every cluster holds a solved probe) is left
  out, and the output prints how many were.
- 95% is the 2.5th to 97.5th percentile.
- With every cluster a single probe this is the stratified probe bootstrap of v4's first draft.
- Why clusters (in the test and the interval): they keep n_h, n_v, c and the floors as counted. A one-per-family
  rule would change n_v and c after c was read.
- The interval is reported with every comparison.

**Which reading uses which, and why.**
- "Beats" and "Loses" come from the permutation test only.
  - In draft 3 they came from the interval (L > 0, U < 0). Its null calibration (section 7.1: m = 20, n = 390, many
    ties at 0, 30 two-probe families) read "Beats" in .056 of 500 sets under both the family and the probe
    bootstrap, against .025 and a band up to .039. At these counts the percentile bootstrap undercovered.
  - The permutation test needs no large-sample approximation. Under the null that each family's look and rival
    scores are exchangeable, a randomization test is exact over the random draw of its permutations: averaged over
    that draw, P(p < .025) is at most .025 at any m, n and number of ties. The reader fixes one set of 4,000
    permutations (seed 1), and conditional on that one set the level is a Monte Carlo approximation, off by at most
    about ±.0025 at these counts. Section 7.1's null calibration measures the level of that fixed set.
  - That null is stronger than equal areas. Where two methods' scores differ in scale rather than in ranking, the
    level is approximate; section 7.1's scale null measured it for raw scores and for mid-ranks.
- "Matches", "Not worse by more than .05" and the "(worse, by less than .05)" qualifier come from the interval.
  - They bound the size of the difference, which a test of no difference cannot do.
  - The interval undercovers, so these readings are reached somewhat more easily than stated. No correction is made.
    Instead the reader prints, beside each of these readings, the interval's coverage of 0 under section 7.1's null
    at the **planned** design (`COVERAGE`: n = 760, m = 53, 58 two-probe families, family rule, 1,000 sets, so known
    to about ±.016), fixed at the lock from that run. It is not the coverage at the design the runs realize, whose m
    and n are known only after the runs; the reader prints both designs' n and m. Draft 5's run at m = 20 gave .914;
    draft 6's planned-design run gave .924 (section 11). The paper quotes it with any of these readings.

**Readings,** in order; the first that holds applies. The level is .025, or Holm's level for a test after H1 (below):
1. *Beats:* p (look better) below its level.
2. *Loses:* p (rival better) below its level ("worse, by less than .05" if the interval's lower end L > −.05).
3. *Matches:* −.05 < L and U < .05.
4. *Not worse by more than .05:* L > −.05.
5. *Not shown to differ:* otherwise.

- The two p values sum to more than 1, so at most one is below .025.
- A p value prints to four places, but the reading uses its exact value, a count over 4,001: 100/4,001 prints
  0.0250 and reads "Beats", and 50/4,001 prints 0.0125 and is below Holm's .0125 (draft 12; the final check's nit).
- The test and the interval can disagree. An interval above 0 without "Beats" reads "Matches" or "Not worse by more
  than .05"; an interval below 0 but inside the margin, without "Loses", reads "Matches" (the mirror case); and "Loses"
  can come with U ≥ 0. The output prints both p values, Holm's levels where they apply, and the
  interval.
- Bar (b), the reported rival and section 9's variants use the same readings at .025.

The tests:
- **H1:** look less the matched short run.
- **H3:** look less the shuffled-reward look, paired by seed.
- **H2:** look less Llama's end share.

**Multiplicity: H1 a gate, then Holm's step-down** (the order from the addendum: H1, H3, H2, or H1, H2 under section
5's step 3; now H1, H3, H2).
- **H1** is tested one-sided at .025 in each direction. It is the gate: a test after it is confirmatory only if H1
  beats.
- **The tests after H1** (H3 and H2; H2 alone under step 3) form one family, read by Holm's step-down at .025, in each
  direction separately (lcd_read.py `holm_levels`). The smaller of the two p values faces .025/2 = .0125; if it is
  below, the other faces .025; if not, neither test is rejected in that direction, and the other's level prints "not
  reached". Ties go by the order. A family of one test faces .025.
- A void, missing, failed or unreadable test counts as "does not beat", and as p = 1 in Holm's family. If H1 does not
  beat, every later test is exploratory. If H1 beats, H3 and H2 are both confirmatory, whatever the other reads.
- **Family-wise error, by kind of claim** (round 5 A's S1):
  - confirmatory "Beats" claims: at most .025. The gate and Holm's step-down form a serial gatekeeper in the "look
    better" direction: H1 at .025, then Holm at .025 on the rest only if H1 beats.
  - confirmatory "Loses" claims: at most .05. H1's "Loses" is read at .025; the family's "Loses" claims are read by
    Holm at .025 once H1 beats, and the gate, which is in the other direction, does not protect them. By Bonferroni
    the two add to .05.
  - any confirmatory claim of either kind: at most .075 (.025 + .05).
  - Under the global null with two independent p values, Holm rejects some test of the pair, in one direction, with
    chance 1 − (1 − .0125)² = .0248.
- Why Holm (round 4): under draft 5's fixed order H2 was confirmatory only when H3 beat, which capped its chance at
  H3's (.53 against its own .93 at E[m]). Holm lifts H2's confirmatory chance to about .90 at E[m]. It costs H3 .01 at
  E[m] (.57 to .56), .03 at m = 40.4 (.38 to .35) and .03 at m = 30 (.18 to .15) (section 5). It is adopted before
  the lock, with no held-out data; the order still decides the gate, the family, and ties.

**Wording** (H3 and H2 cells when confirmatory; otherwise the same words, marked exploratory):

| Reading | H1 | H3 | H2 |
|---|---|---|---|
| Beats | Abstract: before any weight update, the look ranks held-out never-right problems (deduplicated; failed by the starting greedy reply) by whether GRPO training on the problems the model sometimes solves (1,754, plus 4 never solved and mostly unanswered) fixes them (a greedy reply passing within 1,024 tokens), better than a short training run of the same model that spends the same replies. | The ranking depends on which replies the reward pays: more than sharpening. | Better than a finished Llama-3.1-8B-Instruct run with Qwen's settings, at the measured cost ratio. |
| Matches | "Matches an equal-reply short run (within ±.05)." | "A sharpening forecast: the reward's assignment adds less than .05." | "About as well as a finished run of another family", with the measured cost ratio. |
| Not worse by more than .05 | "Not shown to beat an equal-reply short run; not worse by more than .05." | Unresolved. | "Not shown to beat a finished run of another family; not worse by more than .05", with the measured cost ratio. |
| Not shown to differ | "Not shown to differ from an equal-reply short run." | Unresolved: may read sharpening; title and claim say nothing about the reward. | "Not shown to match a finished run of another family." |
| Loses | The paper leads with the failure. | Not reward-specific, and the paper says so. | "Cheaper but worse" only if the measured ratio shows Llama costlier; else "Worse, and not cheaper", with the ratio. |

- "Equal-reply" replaces "equal-cost" throughout.
- H1's "Beats" sentence says "fixes them (a greedy reply passing within 1,024 tokens)" (round 6 C's S3): the outcome
  is read at 1,024 tokens (section 2). **Draft 10 puts the same words in the sentence the reader prints**
  (lcd_read.py `WORDS["H1"]["Beats"]`; draft 9's known defect 1, a must-fix of both round 7 reviews), and
  test_reader.py's `beats` case asserts them in the printed sentence, so the expected outputs saved at the lock carry
  them. The reader prints H1's result line with "[the outcome read at 1,024 tokens (section 2); ...]" at its end and
  the sentence on the next line; the paper uses this table's sentence.
- H2's cost words need the measured Llama/look ratio on the named GPU. Without it, H2's sentence states performance
  only.
- H2's "Not worse by more than .05" bounds one side only, so its words say so; draft 5 had used Matches' words.
- When H2 reads neither "Beats" nor "Loses", the output adds that Llama's end share was tested on raw scores, which
  section 7.1's scale null found conservative.
- "Matches", "Not worse by more than .05" and the qualifier are quoted with the interval's null coverage at the
  planned design.
- Every reading is quoted with the outcome seeds' answered shares at H (section 2): the reader prints them on each
  primary test's line (draft 9, round 6 K's nit), as well as once with the outcome.

**Secondary bars, outside the order** (PLAN_v7's (a), (b)).
- (a): the look's mean area, as a point estimate, is at least .70. The author set it before the lock and before any
  held-out data (Sun 2026-12-20), relaxing PLAN_v7's .75: on MBPP's development runs the look's area was .914, the
  end-only short runs' .756 and the weakest rivals' about .61, and LeetCode is the harder task, so .75 could call a
  look that beats every rival "a difficulty score" for the task's difficulty alone; .70 still asks for a clear signal
  above the weakest rivals' level.
- (b): the look *beats* (by the permutation test at .025) each of 64 more starting replies, T = .5, T = .7, the random
  direction, the reference shift and the end-only short run. This is one conjunction, not six claims.
- If (a) or (b) fails, or a rival in (b) is missing, the abstract calls the look "a difficulty score" and names each
  rival not beaten. Beside a share-scored rival not beaten, it adds that the rival was tested on raw scores, which the
  scale null found conservative. This overrides H1's "Beats" sentence, which follows it, and H1's sentence is itself
  marked "overridden" in the output. The override touches H1's sentence only: H3's and H2's readings stay confirmatory
  and are worded as section 4's order gives them (draft 12; the final check's nit).
- If the look itself failed, there is no reading: the bars print "look failed: no reading", and nothing is called a
  difficulty score.
- All must hold at once, so no correction is applied.

**Reported rival** (fixed now, outside the order): the look less the whole Qwen run, read both ways, with its p
values, interval and reading. If the look does not *beat* the 64-reply reading, the abstract says so, beside both
measured costs, which the reader prints in that sentence (the look's and the whole run's minutes a seed).

## 5. Power, and the fixed fallback

**Power of the test** (section 11; DEV_RESULTS.md section 3, power_perm.py). MBPP's 150 probes (16 solved, one look
seed) were resampled: solved probes drawn with replacement to m, unsolved to n − m, MBPP's observed differences taken
as true, 1,000 sets a cell. A cell's figure is the share of sets the permutation test of section 4 reads "Beats" at
.025.

| n | m | H1 (matched short run) | H3 (shuffled-reward look) | H2 (Llama end share) |
|---|---|---|---|---|
| 359 | 16 | .19 | .05 | .23 |
| 359 | 20 | .40 | .07 | .33 |
| 359 | 25 | .62 | .16 | .48 |
| 359 | 30 | .80 | .23 | .55 |
| 359 | 40 | .94 | .40 | .74 |
| 779 | 40 | .95 | .40 | .82 |
| 779 | 50 | .99 | .54 | .92 |
| 779 | 60 | .99 | .69 | .97 |

What these figures are:
- **Conditional on MBPP's differences being the truth.** H3's .58 at E[m] is ".58 if MBPP's difference is the truth".
  No MBPP difference was significant by this test, and H3's old interval on MBPP was −.029 to +.208, so the true power
  at E[m] could be anywhere from about .03 to near 1. Sampling, not only selection, is the main uncertainty.
- **Selection** may also have inflated MBPP's observed differences, so the true differences, and the powers, may be
  smaller.
- **One look seed.** MBPP has one look seed; LeetCode has three. That caveat concerns the variance only: the mean of
  three seeds carries less seed noise, but averaging per-seed areas does not undo any attenuation of the difference.
- **H1's row** used the protocol's statistic: the mean of the three short-run seeds' areas (.777, a difference of
  +.137), with power_perm.py passing the one look three times against the three seeds; not the area of the seeds'
  mean scores (.835, +.079).
- **Other training distribution.** The figures come from MBPP and are transported to LeetCode, and now to a training
  set without the 444 (section 2).
- Also: the draws reuse MBPP's 16 solved probes, so they understate how much LeetCode's solved probes can vary; and
  LeetCode's differences need not resemble MBPP's.

**Expected power at .025** (interpolated linearly between m = 50 and m = 60 at n = 779).
- At E[m] = 52.8 (70.4 at the length check's c = 16, beyond the table): H1 .99, H3 .58, H2 .93.
- At the low end of E[m]'s range below (40.4; the m = 40, n = 779 cell): H1 .95, H3 .40, H2 .82.
- At m = 30 (n = 359, the nearest cells measured): H1 .80, H3 .23, H2 .55.
- The power figures stay at E[m] = 52.8, the figure from c = 12 on which step 1 was decided. The locked-regime figure
  70.4 (below) lies beyond the table's last measured cell (m = 60) and is not used to raise them.

**Chances of a confirmatory "Beats"** under draft 5's fixed order and under draft 6's rule (kept), taking the tests as
independent (normal approximation; an illustration, not a validated figure, since the tests share the look and the
outcome). A test's power at Holm's .0125 is Φ(δ − 2.2414), with δ = Φ⁻¹(power at .025) + 1.96. Under Holm, H3 is
confirmed if p₃ < .0125, or if p₂ < .0125 and .0125 ≤ p₃ < .025; H2 the same way round; both, if both are below .025
and one is below .0125. Each is multiplied by H1's power.

| Point | H1 | H3: fixed → Holm | H2: fixed → Holm | All three: fixed → Holm |
|---|---|---|---|---|
| E[m] = 52.8 (n = 779; 70.4 at c = 16, beyond the table) | .99 | .57 → .56 | .53 → .90 | .53 → .53 |
| m = 40.4 (n = 779) | .95 | .38 → .35 | .31 → .72 | .31 → .30 |
| m = 30 (n = 359) | .80 | .18 → .15 | .10 → .36 | .10 → .09 |

- Power at .0125: at E[m] H3 .468, H2 .884; at 40.4 H3 .296, H2 .737; at m = 30 H3 .154, H2 .438.
- At E[m]: H2 = .99 × (.884 + .468 × (.93 − .884)) = .99 × .905 = .896; H3 = .99 × (.468 + .884 × (.58 − .468)) =
  .99 × .567 = .561; all three = .99 × (.58 × .93 − (.58 − .468)(.93 − .884)) = .99 × .534 = .529. CHANGES.md gives the
  other rows.
- So Holm's cost to H3 is .01 at E[m] and .03 at the two lower points; its gain to H2 is .37 at E[m], .41 at 40.4 and
  .26 at m = 30.

**H3 is the weakest test.**
- Its power is about .58 at E[m] and .23 at m = 30, if MBPP's difference holds. On MBPP itself (m = 16) the look did
  not beat the shuffled-reward look (p .137; section 11).
- .58 is weak power for the reward-specific conclusion. The design accepts a miss in about four runs of ten at E[m]
  even if MBPP's difference is true, and does not present .58 as adequate power.
- Under Holm, H2 no longer depends on H3: its confirmatory chance is about .90 at E[m].
- What a miss on H3 (any reading but "Beats") would mean: no reward-specific claim is made; the title and claim say
  nothing about the reward.
- What it would not mean:
  - that the look reads sharpening only: only "Matches" (with the interval's coverage quoted) or "Loses" speaks to
    that, and "Not shown to differ" is unresolved;
  - anything about H1, whose reading stands, or about H2, which is still read confirmatory by Holm's rule if H1 beats;
  - a surprise.

**Expected count.**
- One seed tends to overstate the two-of-three outcome. On MBPP the single seeds solved 27, 15 and 20 (mean 62/3)
  and the outcome 16, a ratio of 48/62 = .774.
- E[m] = count × (n_h/n_v) × 48/62. At c = 12: 12 × 779/137 × 48/62 = 52.8.
- **The locked-regime figure** (the length check, section 2): at c = 16, 16 × 779/137 × 48/62 = 598,272/8,494 = 70.4.
  It is reported beside 52.8 wherever 52.8 is, in this file and in the reader's output (the addendum line prints both;
  round 6 K's M1). It does not replace 52.8 in the power figures or in step 1.
- **The spread of c is unknown** (round 6 C's S2 and K's M1). c was 12 and 16 in two seed-1 runs differing in training
  set and code; run-to-run spread unknown. So E[m] at either count carries an unmeasured run-to-run spread as well as
  the ratio's.
- Sensitivity to the ratio: from 16/27 to 16/15 (outcome over the largest and smallest single seed), E[m] at c = 12
  runs from 40.4 to 72.8; at a ratio of 1 it is 68.2.
- The first checks trained with the 444 problems that the held-out runs leave out (section 2); E[m] at c = 12 does not
  model it, and its direction is unknown. The length check trained without them.

**Floors** (exact fractions, lcd_c.py).
- F30 = ⌈38.75 n_v/n_h⌉, the least count with E[m] ≥ 30.
- F16 = ⌈(62/3) n_v/n_h⌉, the least count with E[m] ≥ 16.
- At 779 and 137: F30 = ⌈6.81⌉ = 7, F16 = ⌈3.63⌉ = 4. (At draft 4's 359 and 133 they were 15 and 8.)

**Fallback**, in order:
1. **c ≥ F30:** H = 100; order H1, H3, H2.
2. **c < F30:** a fresh 200-update check on development probes (seed 1, same settings, evaluations every 25). c₂₀₀ is
   its count at update 200, against its own update 0; its update-100 count is reported, not used. If c₂₀₀ ≥ F30,
   then H = 200 for the outcome runs, the whole run and Llama, with order H1, H3, H2. The look and the short runs do
   not change.
3. **max(c, c₂₀₀) in [F16, F30):** H is the horizon with the larger count (100 on a tie). The order is H1, H2: H3 is
   exploratory and no reward-specific claim is made; H2, after H1, faces .025. At m = 16 (n = 359), power is about
   .19 (H1) and .23 (H2).
4. **max(c, c₂₀₀) < F16:** no held-out run.

**Now:** c = 12 ≥ F30 = 7, so step 1 applies: H = 100, order H1, H3, H2.
- The length check's c = 16, in the locked training regime, is at least F16 = 4, so by its own rule H stays 100 and
  held-out runs are made (section 2). It does not decide the step again.
- The 200-update check (Explorer 12716272) COMPLETED with c₂₀₀ = 0: training collapsed (section 11). It cannot change
  H or the order, and its c₂₀₀ goes into the addendum as a report (section 7.2).
- Steps 2 to 4 stay in the rule, and in lcd_c.py, as fixed in draft 4.

**The addendum.** lcd_c.py writes a dated addendum with c, c₂₀₀, n_h, n_v, the floors, the step, H, the order, E[m],
the checks' job ids and minutes (both required), and the hashes of its inputs (each check's config.json included) and
of lcd_c.py. It stops unless each check's config.json is section 5's check (Qwen3-4B, seed 1, lr 5e-5, 16 × 8, 1,024
tokens, no shuffling, evaluations every 25 from 0). The reader rebuilds the addendum with lcd_c.py from the checks'
files and requires it to be identical, and requires each check it reads to be jobs_prelock.json's job of that role:
the same job id, the state COMPLETED, and the role's output path equal to the folder read. Beside each check's minutes
in the addendum the reader prints that job's elapsed minutes in the scheduler export, and flags a difference of more
than a minute; the flag is a report and voids nothing (round 5 A's N2). Beside the addendum's E[m] (52.8) the reader
prints E[m] at the length check's c = 16 (70.4), the locked training regime's, with the note that the two seed-1 checks
differ in training set and code and that run-to-run spread is unknown (draft 9). Realized m and widths are reported
with every result, never as guaranteed power. The length check is not an input of lcd_c.py: its rule is section 2's,
its record is in sections 2 and 11, and jobs_prelock.json lists its job (12722391) with probes "development" and no
role.

## 6. Voids and missing runs

**The study's jobs** (FACTS7.md section 2). The Explorer account also runs other projects' jobs. A job in the
scheduler export is a **study job** if its name begins "evidence-", or its working folder (WorkDir, normalized) lies
in the study's folder /scratch/$USER/evid, or it has no WorkDir. No other name, prefix or pattern takes a job out of
scope: a rerun under another name in the study's folder is a study job, and so is an evidence- job run elsewhere.
- Every study job submitted at or after the lock must be in the submission record; every study job submitted before
  it must be in jobs_prelock.json, by its bare job number (an array by its job number: 12631591 for 12631591_[0-49],
  12581580 for 12581580_0; the reader refuses an entry that is not a bare number).
- **No job of jobs_prelock.json runs after the lock** (draft 9, round 6 K's M3). sacct -D shows a requeue as another
  run of the same job id, whose first Submit stays before the lock. So a run of a job of jobs_prelock.json (the held
  arrays excepted, below) that was submitted or started at or after the lock voids the test: it is not in the
  submission record. A job submitted before the lock and started after it voids it too, which is why every pre-lock
  study job is final before the lock (section 7.1).
- jobs_prelock.json is built from the export by the reader's own rule (`lcd_read.py --prelock`, section 7.1), so the
  scope has one definition, `study_job()`, used both to build the list and to check it. Early jobs fall under the
  WorkDir rule without the name (FACTS8.md 1.1: `zero` 12569521, `evid-pilot`, `evid-bench`, `evid-greedy`, and
  arrays named `evidence`), and the builder lists them. It must list the study's first job, 12569521 (`zero`,
  submitted 2026-12-10 12:37:57; lcd_read.py `FIRST_JOB`), so the export it was built from reaches back to the study's
  start (round 6 C's M3).
- **The reader rebuilds jobs_prelock.json** (round 6 C's S4): from the locked spec and the export taken at the lock
  (the config's prelock_spec and prelock_sacct, both in the manifest), with the same builder, and requires the rebuild
  to equal jobs_prelock.json, its export_sha256 included. So the list is the builder's output for that export, not an
  edited copy.
- **The export covers the study's window** (round 6 C's M3). Both exports, the one taken at the lock and the one taken
  for the reading, are taken with section 7.6's one command, from 2026-12-10T00:00:00. The reader refuses (a setup
  error: nothing is read, exit 2) an export that lacks any job of jobs_prelock.json, and names the command.
- Every other job submitted at or after the lock is another project's. The reader lists each by id and name, counts
  them, and reads nothing from them. A reading run as a job under a name and folder outside the study's (section 7.1)
  is such a job, as the three `reh-reader` jobs of draft 9's rehearsal were (section 11).
- **The held arrays** evidence-chq (12631591) and evidence-w2s (12631583) are in jobs_prelock.json with probes "none"
  (lcd_read.py `HELD_ARRAYS`). They never run. They are the named exceptions to "every pre-lock study job is final
  before the first submission": they stay PENDING, and lcd_submit.py does not count them as running study jobs.
  Cancelling them, before or after the lock, is allowed and changes nothing else. The reader requires each of their
  rows in the export to be PENDING, or CANCELLED after 0 minutes; a row that ran voids the test.

**Integrity voids of the whole test.** All of these come from files, not from declared flags, and every test then
counts as "does not beat":
- a file listed in the manifest is missing or does not match its hash;
- the held split, dedup_lcd.json, jobs_prelock.json, lcd_c.py or lcd_ref.json differs from the hash fixed in
  lcd_read.py, or the lock bundle (lcd_lock.json) lists another hash for any of them;
- the kept split is not the held split restricted to the kept probes, in split order;
- a run whose every part has its one COMPLETED job has a file, its measured file or a list of written files left out
  of the manifest (draft 12; the final check's M2): a completed run is never dropped from the reading as failed;
- jobs_prelock.json, the locked list of every study job before the lock (id, name, submit time, state, probes read;
  for a job with a role, its output path):
  - lists a job by anything but its bare job number;
  - does not list the study's first job, 12569521 (draft 9);
  - is not the builder's output for the locked spec and export (draft 9: the rebuild differs, or its export_sha256 is
    not that export's);
  - has no base-rate role, or that role is not the base-rate job (Explorer 12711767) reading base-rate probes and
    COMPLETED;
  - has no check100 role, or that job is not COMPLETED on development probes;
  - has a check200 role that did not read development probes, or whose state is not final (COMPLETED, FAILED,
    CANCELLED, TIMEOUT, OUT_OF_MEMORY, NODE_FAIL, PREEMPTED, BOOT_FAIL or DEADLINE): the lock waits for it (round 5
    A's S5);
  - gives a role without a state or an output path, or repeats a job id or a role;
  - shows a job other than the base-rate job that read held-out probes;
- a role's job is absent from the sacct export, or its state there differs from its state in jobs_prelock.json (round
  5 A's S5);
- a row of a held array ran (any state but PENDING, or CANCELLED after more than 0 minutes);
- a job of jobs_prelock.json, other than a held array, has a run submitted or started at or after the lock (draft 9,
  round 6 K's M3);
- the addendum is not lcd_c.py's record of its inputs: rebuilt from the checks' files, it differs (a decision, count,
  hash or job record), or a check's config.json is not section 5's check;
- a check the addendum reads is not jobs_prelock.json's job of that role: another job id, a state other than COMPLETED
  (a 200-update check FAILED at the lock cannot be read), or an output path other than the folder read;
- **the job records** (section 3):
  - the submission record repeats a job id, or holds a record without a numeric id, method, seed, part, output path,
    TresPerNode field, Features field, sbatch line, script SHA-256 (draft 9) or time, or a hand entry without a
    reason;
  - its committed history, up to the manifest's commit, does not only append: a commit changes or removes a line an
    earlier commit holds, a commit deletes the file, or the last committed version is not the file read (review B's
    should-fix; section 7.4);
  - a recorded job is absent from the sacct export, or is named there other than evidence-lcd-held;
  - a recorded job, other than a hand entry, was recorded more than 10 minutes after (or more than one minute before)
    its first Submit in the export (round 5 A's S7): lcd_submit.py records within seconds, so a later record is a hand
    entry and is marked as one;
  - **a recorded job did not run its locked script in the locked code folder** (draft 9, round 6 C's M1): its recorded
    script SHA-256 is not `SCRIPTS`' entry for its method and part (jobs/<method>_<part>.sbatch; rescoring
    jobs/rescore_run.sbatch; the hashes jobs jobs/hashes_run.sbatch), or a run's WorkDir in the export, the user's name
    read as USER, is not `CODE_DIR`;
  - **the recorded output paths and WorkDirs name more than one user under /scratch** (draft 10, round 7 C's nit): the
    user's name is read as USER only when it is the one name they show;
  - **a recorded job's record contradicts itself** (draft 9, round 6 K's M2): its Features, scontrol's echo of the
    constraint asked for, is not empty and not its sbatch line's constraint;
  - the export holds a study job submitted at or after the lock that the submission record lacks, or one submitted
    before the lock that jobs_prelock.json lacks (review B's must-fix: there is no name filter);
  - a held-out job was submitted before (strictly earlier than) the lock time recorded in jobs_prelock.json (the
    hashes jobs included);
  - the rescoring job writes into a configured run path, or into a folder that holds one (section 7.5; round 5 A's
    M1), the paths compared after resolving both;
- **the full content hashes** (draft 10; FACTS10.md section 3; section 7.4), for each of the two hashes jobs, the one
  before the runs and the one after (the config's "hashes", each a hashes.txt in its job's output folder):
  - its jobs for that folder are not one COMPLETED job, the last, of at most three;
  - the one before did not end before the first Submit of any other recorded job;
  - the one after was submitted before every other recorded job had ended (a job with no End has not ended);
  - its hashes.txt is not in that job's list of written files with its manifest SHA-256, is not six lines "<name>
    <SHA-256>" in `HASHES`' order, or differs from `HASHES` in any line: the environment, Qwen3-4B, Llama-3.1-8B-Instruct,
    `CODE_SHA`, or either quick listing;
- a shared input (split, kept split, dedup file, lock bundle, job lists, the prelock spec and its export, the export,
  addendum, the hashes files) is absent from the manifest or fails validation. A config without "hashes" is refused (a
  setup error, nothing read).

A held-out job that is not on the named GPU (section 3: a TresPerNode other than exactly `gres/gpu:a100:1`, no
`--constraint=a100@80g` in its sbatch line, Features other than `a100@80g`, or a node other than d1028 and d1029)
cannot be submitted that way through lcd_submit.py except by the scheduler's choice of node or by a hand entry. Its
seed leaves the cost figures, and nothing else follows from it.

**Every result exploratory** (the timestamp record, lcd_timestamp.json, gives the posting time, URL, the addendum's
hash and the lock bundle's hash): no record, a record that does not post this addendum or this lock bundle, or a
held-out job other than a hashes job (which reads no probe) submitted before the posting time. The output then opens
with one banner that says so, before the outcome, the areas, the intervals, the tests, the bars, the costs and section
9. The tag also carries to the bars, the override sentence and every claim.

**Outcome voids.** If an outcome seed fails, or m = 0 or m = n, every test counts as "does not beat"; tests and bars
print "void", never "difficulty score". Aggregate training effects (mean greedy pass at 0 and H) and the answered
share at H (section 2) are reported and void nothing.

**Failed runs.** A run fails, and every test or bar needing it does not beat, in two cases:
- any of its files is absent from the manifest (partial outputs are never listed, never opened); for the look and the
  shuffled look this includes the measuring run's noise_sums.pt; and the lists of written files of its completed jobs.
  This holds for a run whose jobs do not form one valid completed run (a part with no COMPLETED job, or jobs that break
  section 6's job rules, such as a second COMPLETED job or a job after the completed one, which fail the run on their
  own). A run whose jobs do form one, every part with its one COMPLETED job as its last, and any of whose files is
  absent from the manifest is an integrity void of the whole test, not a failed run (section 6's list; draft 12);
- it fails validation of:
  - keys and kept ids; reply counts (16, 48 or 64) and 0/1 values; finite numbers;
  - a look-layout file's made_with: exactly numeric.py's nine keys; seed, heat, n, max_new, random and (for the look,
    the shuffled look and the random direction) like 5e-5, a positive rate and a SHA-256 as measured; and as split
    the SHA-256 of the kept split;
  - a scores file's made_with `measured`: the SHA-256 of its own measuring run's noise_sums.pt for the look and the
    shuffled look; the paired look's value for the random direction and the reference shift;
  - the reference shift's file: refshift_v4.py's keys and made_with keys, like 5e-5, and as `reference` the SHA-256
    of lcd_ref.json fixed at the lock;
  - the run configuration, with exact model ids;
  - every training update's problems, which must be in the split's training list;
  - the job record (below);
  - the lists of written files (below);
  - the pairing with the look.
- **The job record** (draft 9; draft 10). For each part of a run:
  - exactly one COMPLETED job, which wrote the path the config names and is the last job of that part;
  - at most **three jobs of the part that are not continuations** (`ATTEMPTS`), the completed one included: the first
    and two reruns;
  - at most **six jobs of the part in all** (`CHAIN`), continuations included;
  - **every job of the part was given the part's output path** (draft 10, round 7 K's must-fix): a continuation or a
    failed attempt recorded with another path fails the run, as a completed job that wrote another path always did;
  - **no two jobs of the part ran at once** (draft 10, round 7 C's MF3): sorted by Start, each job started at or after
    the End of the one before; a job that started and has no End in the export is still running.
  A **continuation** (draft 10; FACTS10.md section 4) is a job that ended TIMEOUT under its part's time limit (its
  Timelimit in the export equal to the part's `LIMITS` value; section 7.4) after an Elapsed of at least that limit
  less one minute, for the scheduler's clock. Every other job of the part, of any state (FAILED, CANCELLED,
  OUT_OF_MEMORY, NODE_FAIL, PREEMPTED, a TIMEOUT short of the limit or under another limit, the COMPLETED one), is an
  attempt. Two COMPLETED jobs, a fourth attempt, a seventh job, a job submitted after the COMPLETED one, another path
  on any job, or two jobs at once fails the run. Each run of a requeued job (a row of the sacct -D export) counts as a
  job of that part; a hand entry counts like any other.
  - **Why continuations, and why these caps.** Each part has its own time limit (section 7.4): 2 hours for the
    measuring runs, 1 hour for the reference shift, 5 hours for the outcome runs, and the `gpu` partition's maximum, 8
    hours, for every other GPU part (a request over 8 hours is refused). A Llama run needs about 8.5 to 9 hours and a
    matched short run about 9 to 10 (section 8), so some parts must take more than one job. The limit is fixed for each
    part (lcd_submit.py accepts no other, and refuses `--time-min`), and the reader takes it from the export's
    Timelimit, so a TIMEOUT at the part's limit is the scheduler's, not a choice; a job whose limit was lowered while it
    ran ends under another Timelimit, or short of it, and counts as an attempt. Draft 11 (round 8 K's must-fix): a job of
    a part whose exported Timelimit is above the part's limit, or missing, fails the run, whatever its state, so a limit
    raised with scontrol cannot let a COMPLETED job escape the chain rules. A continuation cannot change what the
    part computes: it goes on in the same folder; numeric.py refuses a folder of other settings; every job checks
    `CODE_SHA`, the interpreter and the environment at its start, so the code cannot change between a part's jobs; and
    what a resumed run writes is section 2's tested list (a resumed run deletes the files written after its snapshot
    and makes them again). Counting it as an attempt would fail Llama's runs for want of time alone, so it is not
    counted. Attempts stay at three, as in drafts 5 to 9: what can be steered is the choice to cancel or redo a part,
    and nothing is opened before step 7.7, so an attempt is blind; the cap bounds how often it can be made, and every
    job of the part is printed. Whether to cancel a running job or let it reach its limit is still a choice, and it
    changes whether that job's minutes count as a continuation's or as a failed attempt's in the cost (section 8): that
    choice is blind and capped, not removed (round 8 K). NODE_FAIL and PREEMPTED count as attempts too: they are rare, a rule that asked why a
    job failed would rest on a label the operator can influence (a cancel reads CANCELLED whoever caused it), and the
    cost of the simpler rule is that a part hit three times by the cluster fails. The chain cap, six jobs, is 48
    GPU-hours at the 8-hour limit, three times the two jobs the longest part (Llama) needs: a part that needs more is
    not the run the estimates describe, and an unbounded chain would leave a stuck run open without end. Counting only
    FAILED jobs (FACTS9.md section 3's other option) was not taken, for the reason above about labels.
  - **Why one job at a time** (round 7 C's MF3). Two jobs of one part running at once would write into one folder from
    two trajectories. lcd_submit.py refuses a part's next job while its last recorded one is still in the queue, and
    the reader fails a part whose jobs overlap in the export, so neither a slip nor a choice can produce it unseen.
  - **Paths are resolved before they are compared** (FACTS8.md 1.5). lcd_submit.py records the absolute output path;
    a config may give it relative to its own folder. The reader resolves both against the config's folder
    (posixpath.normpath of the join), so an absolute and a relative spelling of one path match and two different
    paths still differ.
- **The lists of written files** (round 5 A's S2; FACTS8.md 1.6). Each held-out job script (jobs/*.sbatch, section
  7.4) ends by running sha256sum over the files it wrote, in its output's folder, with one of two lines, which
  lcd_submit.py requires as the script's last line:
  - a folder output (a run or a measuring run) gets written_by_<job id>.sha256 inside it, listing every file in the
    folder but the lists themselves, in sorted order:
    `cd "$LCD_OUT" && find . -type f ! -name 'written_by_*' -print0 | sort -z | xargs -0 -r sha256sum > "written_by_${SLURM_JOB_ID}.sha256"`
  - a one-file output (a step) gets <file>.written_by_<job id>.sha256 beside it:
    `cd "$(dirname "$LCD_OUT")" && sha256sum "$(basename "$LCD_OUT")" > "$(basename "$LCD_OUT").written_by_${SLURM_JOB_ID}.sha256"`
  The reader drops find's leading "./" (FORMATS.txt). Every file the reader reads from a run must be in the list of
  its part's completed job, with the same SHA-256. So a file moved or copied between runs after they were written
  fails both runs. **Files written by an earlier job of a part** (a continuation or a failed attempt) are in the
  folder when the completed job ends, so the completed job's list covers them, with the SHA-256 they have then; the
  earlier jobs' lists, if any were written, are not read.

**Reruns and continuations.** Every job of a part is submitted the same way, with the same seed, output path and
script, through lcd_submit.py, on the named GPU, with the part's fixed partition and time limit: lcd_submit.py accepts
no other constraint, partition, limit or option (drafts 8 to 10).
- **A part cut off at its time limit** (TIMEOUT) is submitted again with the same command **once its job has left the
  queue** (draft 10, round 7 K's must-fix: draft 9's "at once" named no rule and none was checked; lcd_submit.py now
  refuses while the part's last recorded job is queued, and the reader fails jobs of a part that ran at once). No
  interval between the jobs is required, and none decides anything. numeric.py goes on in the same folder: training
  from its snapshot (the evaluations and samples written after the snapshot are deleted and made again), the end
  sample from its saved chunks, the look's marks from their saved chunks; files at or before the snapshot are not
  redone. A measuring run takes no snapshot and starts again from update 0 in its folder.
- **A failed job** (any other state but COMPLETED) is rerun in the same folder too (FACTS9.md section 3), the same way.
  numeric.py's own checks refuse a folder whose snapshot holds other settings and a parts or chunk file with other
  made_with, so a rerun cannot mix settings. Nothing is moved aside (this replaces round 6 C's S6, "move the folder
  aside"): continuing is what makes the time limits workable, and the completed job's list covers every file the
  folder holds.
- A part has at most three attempts and six jobs (above). A run that cannot finish within them stays failed.
- Jobs are submitted with `--no-requeue`, so the scheduler does not rerun a job by itself. If it requeues one anyway,
  the export's -D rows show each run, and each counts as a job of that part.
- A COMPLETED job is never rerun: lcd_submit.py refuses a part whose output already holds a list of written files,
  which only a job that reached its last line writes (draft 12; the final check's M3), since a second completed job
  of a part voids the run. Files are not opened before step 7.7, so before reading a run is known to have failed
  only by its job state or by the watcher's configuration check, and a job that fails that check is cancelled. The
  run log notes why each job of a part was cancelled or rerun; the reader prints every job's state from the export.
- No seed is replaced.

**What the checks rest on: the residual trust** (round 6 K's should-fix; round 7 C's section 3 and S5; FACTS10.md
section 3).
- **Between the two full content hashes.** The environment, both model folders and the code are hashed in full before
  the first run and after the last. Every job checks the interpreter, the environment's list of distributions and
  `CODE_SHA` at its start, and every GPU job the quick listing (path, size, time) of its model folder. What none of
  these sees: an edit to the environment's or the weights' content that keeps every file's size and time, made after
  the hashes job before the runs and undone before the one after; and an edit to the code or the interpreter made
  after a job's check, while it runs, and undone before the next job's check and the second hash.
- **What the hashes do not cover.** The environment is hashed without following links, so a file the environment
  links to outside its folder is not hashed (its link is); the interpreter's standard library lies under the home
  folder (~/.local/share/uv), outside the environment folder: `PYTHON_SHA` covers the interpreter file itself, not that
  library. The caches under /scratch/$USER/evid/cache (Hugging Face, Triton, Torch Inductor) are not hashed. Every
  hash's file order follows the job's locale: draft 11's scripts set LC_ALL=C, and the locked values, measured in
  Explorer's login shell (C.UTF-8), sort the same (checked for CODE_SHA and the Qwen listing).
- **Shared folders.** The environment and Qwen's weights lie in another project's folders, shared by the same author;
  the full hashes, not ownership, are what bind them.
- **The submission record before its first commit.** Its committed history must only append (above), which detects a
  later committed edit, not an edit made before the first commit. lcd_submit.py writes each line at submit time and
  the record is committed after each submission; between the two, an edit would not show.
- **The script's SHA-256 is lcd_submit.py's.** lcd_submit.py hashes the script file just before sbatch reads it; the
  scheduler's own copy (`scontrol write batch_script`) is not taken (section 10). A script swapped in that moment
  would not show; WorkDir, `CODE_SHA` and the locked scripts' own checks still hold.
- **Author-supplied metadata.** The record's method, seed, part and output path, the probes each pre-lock job read
  (jobs_prelock.json's spec), the run log's reasons, and the timestamp record are written by the author or the
  author's scripts. The export and the files' own made_with check much of it (a recorded output path is what the
  completed job wrote; a look file names its measuring run), but a mislabelled pre-lock job's probes rest on the spec.
- **The environment beyond PYTHON* and SBATCH_*.** lcd_submit.py refuses SBATCH_* and every PYTHON* variable but
  PYTHON and PYTHONPATH, and each script checks the interpreter and the environment's distributions and sets the cache
  variables itself. Draft 11 (round 8 K's must-fix): the job is given only LCD_SEED, LCD_OUT and PYTHON, so a variable
  of the submitting shell (BASH_ENV, LD_PRELOAD, PATH and the like) does not reach it, and each script sets PATH and
  LC_ALL before its checks (checked on Explorer: with an explicit list a shell's BASH_ENV and other variables are not
  passed). What the scheduler itself sets in the job (HOME, USER, SLURM_* and its default PATH, which the script
  replaces) and the node's own files (/etc/profile is not read by a batch script) remain trusted.
- **Jobs outside the study's names and folder.** A job under another name, outside /scratch/$USER/evid, or on another
  cluster (AICR) is not a study job by section 6's rule and is invisible to the reader. The rule is that every study
  job runs through lcd_submit.py; the reader cannot see a breach of it outside the export's scope.
- **A second manifest** (draft 12; the final check's M2). The reader reads the manifest at the commit given on its
  command line, and voids the test when a completed run is left out of it; but it cannot tell which of two committed
  manifests was made first. So before the first reading the manifest commit is pushed to the study's private remote
  (the paper repository, branch code-backup/v4-manifest), whose push time is kept by a third party (GitHub), and the
  reading's run log names that commit and that push. Posting it publicly (section 7.6) needs the author's approval;
  without it, what remains trusted is that no other manifest commit was made and read before the pushed one.
- **Deleting a run's files.** A file deleted before the completed job ends is written again by numeric.py and listed
  by the completed job, so a deletion that forces part of a run to be redone leaves no trace in the lists. It cannot
  be aimed: nothing is opened before step 7.7.
- **A lowered time limit.** scontrol can lower a job's limit while it runs. The export's Timelimit then differs from
  the part's limit and the job counts as an attempt, so a lowered limit cannot create an uncounted rerun; but the
  reason is not recorded, and a cancel reads CANCELLED whoever caused it.
- **The rescoring outputs.** lcd_rescore.py keeps an output already in OUT whose source SHA-256 and made_with match its
  own (so a job cut off continues); a file put there by hand with those values would be kept. The agreement is a
  report and decides nothing.

## 7. Lock, order of runs, and what is read when

The steps run in this order, 7.1 to 7.7.

### 7.1 Before the lock

- **The 200-update check is final.** Explorer 12716272 COMPLETED (5 h 35 min; c₂₀₀ = 0). jobs_prelock.json records
  that state and its output path; the reader refuses any other state for a check200 role; and the addendum reads the
  check, since its state is COMPLETED.
- **Every pre-lock study job is final before the first lcd_submit.py submission** (FACTS8.md 1.3), the rehearsals'
  included. A by-hand job submitted after the first recorded rehearsal job (12722329) was rightly failed by the reader
  as a study job after the opening that is not in the record; the same rule applies at the real lock. The held arrays
  are the only exceptions (section 6). lcd_submit.py lists the queue before each submission and refuses, listing them,
  while it holds any study job other than this mode's own and the held arrays. A pre-lock job that runs again after
  the lock voids the test (section 6).
- **Where scripts run** (round 6 C's S8; FACTS10.md section 1).
  - lcd_submit.py runs on the login node, in the locked code folder (section 7.4), with the locked interpreter as
    `PYTHON`.
  - Every other script of the protocol runs as a batch job, under a name that does not begin "evidence-" and in a
    folder outside /scratch/$USER/evid: every reading (the rehearsal's, `--prelock`, and step 7.7's) and lcd_c.py
    (step 7.2's addendum, and `--check-only` below), for example
    `srun -p short -c 4 --mem=32G -J reh-reader --chdir=$HOME $PYTHON <code folder>/lcd_read.py --rehearse <absolute path>/rehearsal10.json </dev/null`.
    Otherwise a script run after the opening is itself a study job that the record lacks. Readings never run on the
    login node: draft 7's first rehearsal reading was killed there (exit 137; FACTS8.md section 5).
  - **Every `srun` takes `</dev/null`** (draft 10). An srun in a shell script fed to the login node on stdin reads the
    rest of that script as its own input. Draft 9's three `reh-reader` jobs 12730166, 12730312 and 12730341 were
    readings stopped that way (section 11).
  - The hash checks of the held-out folder's files (section 7.4: the kept split, lcd_ref.json, refshift_v4.py,
    lcd_rescore.py, lcd.jsonl) are `sha256sum -c` commands on the login node, which are not jobs. Each job script
    checks its own files again at its start (`KEPT_SHA`, `REFSHIFT_SHA`, `RESCORE_SHA`, `CODE_SHA`, the interpreter,
    the environment and the model listing).
- **jobs_prelock.json is built with the reader's own rule** (FACTS8.md 1.1 and 1.2), never by hand:
  `$PYTHON lcd_read.py --prelock SPEC.json jobs_prelock.json`, as a batch job (above). The export is taken with section
  7.6's command (`sacct -P -D -S 2026-12-10T00:00:00 -E now ...`) at the lock, once every pre-lock study job is final.
  SPEC.json gives the export's path, the lock time, the roles (base-rate 12711767, check100 12714432, check200
  12716272, each with its output path), the probes of the other jobs that read probes (the length check 12722391, the
  rehearsals' jobs: development), and a note. The builder takes every study job of the export by `study_job()`, once
  by its bare job number, with its name, first Submit, state and probes ("none" where the spec gives none). It refuses
  a study job submitted at or after the lock, a study job not in a final state (the held arrays excepted), a role or
  probes entry for a job that is not a study job, probes that disagree with a role, an export without the study's
  first job 12569521 (draft 9), and an existing output file. It prints the jobs in scope by WorkDir alone, which the
  author reads before the list is committed. The list holds the base-rate job, both checks, the length check, the
  rehearsals' jobs (12719041–3, 12723889, 12726784, draft 9's 12729023 and 12730069, and draft 10's), the held arrays
  12631591 and 12631583, the early jobs in scope by WorkDir alone, and any other. The spec and the export are locked
  with it, and the reader rebuilds the list from them (section 6).
- lcd_split.py reproduces both split files, and lcd_dedup.py reproduces the kept lists (`--same-as`, draft 5's run)
  and keeps draft 4's kept held-out probes (`--draft4-held`); it writes the kept split. lcd_dedup.py reads the
  base-rate file in numeric.py's rates layout (draft 4's version stopped on the real file; section 11).
- `lcd_c.py --check-only` passes on the 100-update check and on the 200-update check: each config.json is section 5's
  check, which confirms `QWEN` and lcd_c.py's field names against a real file.
- **The rehearsals** (round 4's real-format must-fix; round 5 A's M3 and review B's must-fix; FACTS7.md section 3;
  FACTS8.md section 1; FACTS9.md sections 1 and 4; FACTS10.md sections 1 and 5).
  - Files: numeric.py at 30d4394 wrote one small file of every kind on the first 8 kept development probes, at seeds
    from 900 to 999, never section 3's: the look chain (measuring run, look, random direction, 64 more, T = .5, T =
    .7, refshift_v4.py), the shuffled measuring run and look, a matched short run, and 2-update Qwen and Llama runs
    with `--end-sample 64`. Jobs 12719041–3 wrote most of them; they were submitted by hand before lcd_submit.py
    existed, so they are read for their files' formats only.
  - Draft 7's reading passed (REHEARSAL_draft7.txt; rehearsal.json): its submission-path job 12723889 (64 more starting
    replies, seed 959, a step) went through `lcd_submit.py --rehearse submissions_reh.jsonl`, and its script ended
    with its list of written files.
  - **Draft 8's reading passed on its first reading** (REHEARSAL_draft8.txt; rehearsal8.json, prelock_spec8.json; the
    export sacct_reh8.txt, taken with `-S 2026-12-01`, a superset of section 7.6's window). Its submission-path job
    12726784 ran jobs/reh_more64_step.sbatch through draft 8's `lcd_submit.py --rehearse submissions_reh8.jsonl` (the
    queue check, the constraint, the script check, Features): 64 more starting replies, a step, written to
    /scratch/$USER/evid/reh/sub/more64_958.json, which the config names by the relative path sub/more64_958.json. Its
    record carries TresPerNode `gres/gpu:a100:1`, Features `a100@80g` and the constraint in its sbatch line, and it
    COMPLETED in 3.6 minutes (draft 9's export: Submit 10:18:48, Start 10:22:59, End 10:26:34). **Correction:** draft 8
    gave this command with seed 960, "the next unused seed"; 960 had been used by draft 7's attempt 12723731
    (sub/more64_960.json exists), so the job ran at seed 958. Draft 8's command gave `--time=01:00:00`; whether the job
    ran with it is **not verified** (round 7 K's should-fix): submissions_reh8.jsonl, which holds its sbatch line, is
    not in this draft's folder, and draft 9's export has no Timelimit field. Draft 10's lcd_submit.py would refuse that
    limit for a step (8 hours); the job is a record of draft 8's submission path and is not run again
    (lcd_read.REH_SCRIPTS has no entry for it, so draft 10's `--rehearse` refuses it).
  - **Draft 9's folder rehearsal passed** (round 6 C's M2; FACTS9.md section 4; FACTS10.md section 1;
    REHEARSAL_draft9.txt, rehearsal9.json, prelock_spec9.json, sacct_reh9.txt, submissions_reh9.jsonl,
    sub/rescored/rescore_agreement.json). With draft 9's commands (draft 9's section 7.1), from the code folder
    math-92c4a57: jobs/reh_whole_run.sbatch, a 2-update whole Qwen run at seed 970, went through draft 9's
    `lcd_submit.py --rehearse` as job 12729023, ran on d1029 and COMPLETED in 8.1 minutes, a folder output read end to
    end; jobs/reh_rescore_run.sbatch, job 12730069, ran on the CPU node d0144 in 1.6 minutes, wrote outside every
    rehearsed run and agreed with the in-run scores on 576 of 576 replies; `--prelock` built 211 study jobs; draft 9's
    reader exited 0. Its whole run waited 52 minutes in the queue for an 8-hour slot with 8 minutes of work, which is
    why draft 10 gives the short parts shorter limits (FACTS10.md section 4). Its equality checks on `SCRIPTS` and
    `CODE_DIR` did not run (both PENDING), and no continuation was rehearsed (round 7 C's MF4 and S7): draft 10's
    rehearsal does both.
  - **Draft 11's continuation rehearsal** (round 7 C's MF4 and S7; FACTS10.md section 5; ERRATA_draft10.md; draft 10's
    attempt 12733050 finished inside its limit, and 12733541 was cancelled before it ran when round 8 asked for code
    changes). The time limits and continuations, the `CODE_SHA` and listing checks, the caches, the hashes job and
    draft 11's lcd_submit.py and reader have not run on Explorer. So one whole run cut off and continued, the
    rescoring job and the hashes job run through draft 11's `lcd_submit.py --rehearse`, bound to the rehearsal's own
    scripts and code folder, and draft 11's reader reads them, before the lock:
    - jobs/reh_whole_run.sbatch: jobs/whole_run.sbatch with the rehearsal's split (its 8 kept development probes), a
      rehearsal seed (966, unused; draft 11), 8 updates and `--snapshot-every 1` (a free setting); every other line is the
      held-out script's, the interpreter, environment, `CODE_SHA`, listing and cache lines and every numeric.py option
      included (test_reader.py compares the two commands option by option). Its evaluations at 25 to 100 lie beyond its
      8 updates, so it writes evals/0000.json, then the end sample at update 8 (64 replies a probe, one chunk). Draft 9's
      2-update run took 8.1 minutes and draft 10's 4-update run 969 9.4 (ERRATA_draft10.md); 8 updates take about 14 minutes uncut, so cut at
      10 minutes the run continues from its last snapshot or saved chunk, about 15 minutes in all. (FACTS10.md offered
      2 updates with `--end-sample 192` instead; that end sample would still be one chunk of 8 probes, sampled again in
      full by every continuation, so it might never finish.)
    - jobs/reh_rescore_run.sbatch: jobs/rescore_run.sbatch, with `-P` and `--done-only` as there, on the rehearsal's
      folder outputs (the measuring runs 921, the short run 951, the 2-update whole and Llama runs 971 and 944, draft
      9's whole run 970 the whole run 969 and the whole run 966), writing to /scratch/$USER/evid/reh/sub/rescored10, with draft 10's
      lcd_rescore.py placed in the rehearsal's folder.
    - jobs/reh_hashes_run.sbatch: jobs/hashes_run.sbatch writing to /scratch/$USER/evid/reh/sub/hashes_after; every
      hashing line is the held-out script's.
    - The rehearsal's limit is `REH_TIME`, `--time=00:10:00`, which lcd_submit.py accepts only with `--rehearse` and
      only for a GPU part; a rehearsal job that ends TIMEOUT under Timelimit 00:10:00 after at least 9 minutes is a
      continuation. `REH_SCRIPTS` holds the three rehearsal scripts' SHA-256 and `REH_CODE_DIR`
      (/scratch/USER/evid/code/math-56f735b) the rehearsal's code folder; lcd_submit.py and the reader compare each
      rehearsal job with them, so the equality checks run on real data (round 7 C's S7). Neither is a held-out value.
    The commands, with C = /scratch/$USER/evid/code/math-56f735b (holding draft 11's lcd_submit.py, lcd_read.py,
    lcd_c.py and jobs/, and src/; logs/ exists) and R = /scratch/$USER/evid/reh:
    1. In the login shell: `cd $C`, `export PYTHON=/projects/MLIRLab/mistill/envs/mistill/bin/python`, no SBATCH_*
       variable set and no PYTHON* variable but PYTHON and PYTHONPATH; no study job queued but the held arrays.
    2. Draft 10's lcd_rescore.py copied to `$R/lcd_rescore.py`; the rehearsal's split `$R/split_lcd_reh.json` and the
       folders meas_921, meas_921_shuf, short_951, whole_971_2updates, llama_944_2updates and sub/whole_970 present in
       $R, each run folder with its done file.
    3. Fill the rehearsal's values, in this order: in jobs/reh_whole_run.sbatch and jobs/reh_rescore_run.sbatch,
       `CODE_SHA=` the output of `find src -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1`
       run in $C; in jobs/reh_whole_run.sbatch, `QWEN_LIST=` the output of
       `find -L /scratch/$USER/empty-trap-models/Qwen3-4B -type f -printf '%P %s %T@\n' | sort | sha256sum | cut -d' ' -f1`;
       then, in $C/lcd_read.py, `REH_SCRIPTS` = the SHA-256 of jobs/reh_whole_run.sbatch, jobs/reh_rescore_run.sbatch
       and jobs/reh_hashes_run.sbatch as they now are. lcd_submit.py --rehearse refuses while an entry reads PENDING.
    4. `$PYTHON lcd_submit.py --rehearse $R/sub/submissions_reh11.jsonl whole 966 run $R/sub/whole_966 -- -p gpu --time=00:10:00 --constraint=a100@80g jobs/reh_whole_run.sbatch`
    5. Once squeue no longer lists that job and sacct shows it TIMEOUT, the same line again: the continuation
       (lcd_submit.py refuses it while the first job is queued). If the first job COMPLETED within the 10 minutes, the
       continuation is not rehearsed: the rehearsal fails, and draft 11 lengthens the run.
    6. Once the whole run has a COMPLETED job:
       `$PYTHON lcd_submit.py --rehearse $R/sub/submissions_reh11.jsonl rescore - run $R/sub/rescored10 -- -p short --time=1-00:00:00 jobs/reh_rescore_run.sbatch`
    7. Once that is COMPLETED:
       `$PYTHON lcd_submit.py --rehearse $R/sub/submissions_reh11.jsonl hashes - run $R/sub/hashes_after -- -p short --time=1-00:00:00 jobs/reh_hashes_run.sbatch`
    8. Once that is COMPLETED, the export, with section 7.6's command:
       `sacct -P -D -S 2026-12-10T00:00:00 -E now --format=JobID,JobName,State,Submit,Start,End,Elapsed,AllocTRES,WorkDir,NodeList,ExitCode,Timelimit > $R/sacct_reh11.txt`
       (the user's name in WorkDir may be replaced by USER; nothing else is changed).
    9. `$R/prelock_spec11.json`: prelock_spec9.json with "sacct": "sacct_reh11.txt", "lock": the time the export was
       taken, probes "development" for the whole run's two jobs and the rescoring job (the hashes job reads none), and
       for draft 10's rehearsal jobs 12733050 and 12733541 (outside submissions_reh11.jsonl, before its first job),
       and a note.
    10. `srun -p short -c 4 --mem=32G -J reh-reader --chdir=$HOME $PYTHON $C/lcd_read.py --prelock $R/prelock_spec11.json $R/jobs_prelock_reh11.json </dev/null`
    11. `$R/rehearsal11.json`: rehearsal9.json with "whole": {"seed": 966, "path": "sub/whole_966"}, "jobs_prelock":
        "jobs_prelock_reh11.json", "sacct": "sacct_reh11.txt", "submissions": "sub/submissions_reh11.jsonl",
        "rescore": "sub/rescored10/rescore_agreement.json", "hashes": "sub/hashes_after/hashes.txt", and a note.
    12. `srun -p short -c 4 --mem=32G -J reh-reader --chdir=$HOME $PYTHON $C/lcd_read.py --rehearse $R/rehearsal11.json > $R/REHEARSAL_draft11.txt </dev/null`
    It must exit 0. Expected: the whole run 966 read under its own seed and 8 updates (its settings checks listed);
    **its continuation**: the first job TIMEOUT under Timelimit 00:10:00 after at least 9 minutes, the second COMPLETED,
    started after the first ended, in the same folder, with its list of written files covering the run's files, those
    the first job wrote included; the completed job on d1028 or d1029, with TresPerNode `gres/gpu:a100:1`, the
    constraint and Features `a100@80g`, its WorkDir `REH_CODE_DIR` and its script's SHA-256 `REH_SCRIPTS`'; the rescoring
    job COMPLETED on a CPU node, writing outside every rehearsed run, its agreement, made_with and not_done printed; the
    hashes job COMPLETED, its hashes.txt in its list, the environment's, Qwen's and Llama's lines equal to the measured
    values, and the code and listing lines printed.
  - `lcd_read.py --rehearse` (draft 11's) requires every method (look, shuffled, random, 64 more, T = .5, T = .7,
    reference shift, short, whole, Llama), the draft jobs_prelock.json (built with `--prelock` from an export taken
    after the rehearsal's jobs, its lock time that export's), a real sacct export (section 7.6's command), the
    rehearsal's submission record, the rescoring agreement file and the hashes file. Without any of them it refuses. It
    checks, with the reader's own fixed values:
    - every format, made_with and pairing check of a reading, under the rehearsal's own seed and length;
    - the settings checks again under section 3's seeds and lengths, listing those that fail only because of the
      rehearsal's (its seeds, its updates, its missing evaluations);
    - lcd_ref.json's SHA-256 against `REF_PREFIX` (and `LOCKED["lcd_ref"]` once filled);
    - the whole Qwen and Llama runs' evaluation files give a 0/1 "answered" for every probe (the answered share's
      source, section 2);
    - the draft jobs_prelock.json (its roles, check200's final state, bare job numbers), the export parsed and covering
      it, and the rehearsal's submission record reconciled with it by held_jobs(): from the first recorded job's Submit
      on, every study job in the record, named evidence-reh-sub and recorded within 10 minutes; every study job before
      then in the draft jobs_prelock.json, with no run after then; the rehearsal's recorded jobs in it too, since they
      run before the real lock; the held arrays never run; other projects' jobs listed; each role's state equal to the
      export's; each recorded job's script SHA-256 equal to `REH_SCRIPTS`' and its WorkDir to `REH_CODE_DIR` (draft
      10); Features equal to its sbatch line's constraint; one user under /scratch;
    - for each rehearsed run whose jobs are in the record, run_jobs() with the rehearsal's limits (one completed job,
      every job given the configured path, no two at once, continuations at the part's limit or at `REH_TIME`), the
      list of written files against every file read, the GPU type from a real TresPerNode (equal to `GPU`), the
      constraint in its recorded sbatch line and its Features (each equal to `GPU_CONSTRAINT`), and its node (d1028 or
      d1029);
    - the whole run: at least one continuation before its completed job, whose list covers the folder (draft 10);
    - the rescoring job in the record, ending COMPLETED, writing outside every rehearsed run's path, and its agreement
      file in lcd_rescore.py's layout (printed as a report, with its made_with and not_done);
    - the hashes job in the record, ending COMPLETED, its hashes.txt in its list, the environment's and both model
      folders' lines equal to `HASHES` (draft 10);
    - at least one rehearsed run submitted through `lcd_submit.py --rehearse`; none fails the rehearsal.
  - The rehearsal must exit 0 with draft 11's reader: any check that fails under its own settings is resolved before
    the lock, by changing the code, the scripts or the reader, never by a held-out run. Its config, output, export, spec
    and submission records are committed.
- **lcd_read.py's fixed values and the scripts' locked values are filled, in this order** (draft 10):
  1. the values the job scripts check: `KEPT_SHA` (the kept split) in every held-out GPU script; `REFSHIFT_SHA`
     (refshift_v4.py) in jobs/refshift_step.sbatch; `RESCORE_SHA` (lcd_rescore.py) in jobs/rescore_run.sbatch;
     `CODE_SHA` (computed in the locked code folder by the command of section 2) in every held-out script that runs
     Python, jobs/rescore_run.sbatch included; `QWEN_LIST` and `LLAMA_LIST` (the quick listings) in the GPU scripts that
     load each model;
  2. then the SHA-256 of each of the 15 scripts so filled (the 13 held-out scripts, jobs/rescore_run.sbatch and
     jobs/hashes_run.sbatch) into lcd_read.py's `SCRIPTS` (a script changed after this step no longer matches);
  3. then, in lcd_read.py, the values of step 1 that the reader holds: `HASHES["code"]` (`CODE_SHA`),
     `HASHES["qwen_listing"]`, `HASHES["llama_listing"]` and `RESCORE_SHA`;
  4. the hashes of `LOCKED` (held split, dedup_lcd.json, jobs_prelock.json, lcd_c.py, lcd_ref.json, the last beginning
     with `REF_PREFIX`) and `COVERAGE` (from the planned-design run below).
  `CODE_DIR` (/scratch/USER/evid/code/math-56f735b) is filled in draft 12. `GPU`, `GPU_CONSTRAINT`, `GPU_NODES`, the partitions, `LIMITS`, `REH_TIME`, `ATTEMPTS`, `CHAIN`, `PYTHON_PATH`,
  `PYTHON_SHA`, `ENV_SHA`, `FIRST_JOB`, `EXPORT_START`, `HASHES`' environment, Qwen and Llama values and `REH_CODE_DIR`
  are filled in draft 10; `MEASURED_FILE`, `MADE_WITH`, `REF_MADE_WITH` and `REF_PREFIX` from numeric.py and
  refshift_v4.py already. `REH_SCRIPTS` is filled at the rehearsal (its step 3), not at the lock, and is not a held-out
  value. lcd_read.py's own SHA-256 is taken after these, so it is hashed with them in it.
- **`test_reader.py --locked` passes.** That includes:
  - every known-answer case, with a failing case for each of round 3's to round 7's must-fixes and for each of drafts
    8's to 10's changes to a script (CHANGES.md names each);
  - the job scripts: one for each of section 3's 13 method parts, the rescoring script and the hashes script, each
    passing lcd_submit.py's script check and holding section 3's settings and drafts 9's and 10's checks; each
    numeric.py command equal, option by option, to the rehearsal's (round 6 C's N3); with `--locked`, no PENDING left
    in any of them and each one's SHA-256 equal to `SCRIPTS`; and, where bash and sha256sum exist, both written_by lines
    run and read back;
  - lcd_rescore.py with a stand-in scorer, and record_history() and committed() against a real git repository;
  - the antisymmetry check, p (look better) for (a, b) = p (rival better) for (b, a);
  - none of lcd_read.py's fixed values reading PENDING, `COVERAGE` equal to the planned-design run's value, and
    `LOCKED["lcd_ref"]` beginning with `REF_PREFIX`;
  - **the null calibration (the size gate)**: 2,000 synthetic sets, data seed 20261219, where the look and its rival
    share one distribution (m = 20, n = 390, ties at 0, 30 two-probe families). **The lock requires the share read
    "Beats" and the share read "Loses" by the reader's rule (the permutation test, family rule) each to be at most
    .039.** Reported with no condition: the counts and four decimals, the pooled share per tail, the probe rule, and,
    under both rules, the bootstrap interval's share with L > 0, its share with U < 0, and its coverage of 0. The run
    reports whether its counts agree with draft 5's printed shares and reproduce draft 6's counts (section 11).
  - **the scale null**: 2,000 sets, seed 20261220, as in draft 5 (section 4's groups). `RANKED` must equal its
    selection.
  - **the planned-design coverage run** (a report that fills `COVERAGE`): 1,000 sets, data seed 20261221, at the
    design the protocol plans: n = 760, m = 53, 58 two-probe families (30 × 760/390, rounded), the same generator,
    family rule. It reports the interval's shares with L > 0 and U < 0, its coverage of 0 and that coverage's Monte
    Carlo error (about ±.016 at 1,000 sets); `COVERAGE` is that coverage, three places. The m = 20 run stays the size
    gate.
  - The test, the threshold, the permutation seed and the `RANKED` rule are not changed in response to any calibration
    result.
- History: draft 3's run failed its condition (.056, the interval deciding). Draft 4's run passed (Beats .032, Loses
  .010 at data seed 20261218, 500 sets), as did two more data seeds. Draft 5's run passed and draft 6's run reproduced
  it (section 11): Beats 64 and Loses 41 of 2,000 under the family rule (draft 5 printed shares, .032 and .021; draft 6
  the counts); `COVERAGE` .914 at m = 20 and .924 at the planned design (draft 6); the scale null chose raw scores for
  both groups. Draft 7's suite passed 310 of 310 checks (TEST_OUTPUT_draft7.txt), draft 8's 387 of 387
  (TEST_OUTPUT_draft8.txt: calibration unchanged, family rule 64 and 41 of 2,000, `COVERAGE` .924), and draft 9's 499 of
  499 after three corrections to test expectations, each a value the test expected that the code's own rounding or
  wording did not give (ERRATA_draft9.md; TEST_OUTPUT_draft9.txt). None was a locked run (the constants were PENDING
  and `--locked` was not used). Draft 10's suite passed 570 of 570 (TEST_OUTPUT_draft10.txt; with its errata,
  TEST_OUTPUT_draft10_errata1.txt), draft 11's 577 of 577 (TEST_OUTPUT_draft11.txt); draft 12's output is in
  TEST_OUTPUT_draft12.txt, written after this draft.
- `test_reader.py --save DIR` and `test_reader.py --compare DIR` are run in two separate processes, and both outputs
  are committed. `--save` writes the expected outputs, the first permutations at seed 1 and the rehearsal cases
  included. It is run only after test_reader.py asserts H1's printed sentence with its 1,024-token qualifier (section
  4), which draft 10's does.
- **The lock bundle.** lcd_lock.json lists the SHA-256 of the held split, dedup_lcd.json, jobs_prelock.json,
  lcd_ref.json and lcd_c.py; each must equal the hash fixed in lcd_read.py. Draft 12 (the final check's S5) adds the
  SHA-256 of lcd_read.py, lcd_submit.py, lcd_watch.py, lcd_rescore.py, this file and each of the 15 job scripts, so the
  posted hash binds the decision rule and not only the data (the reader checks the first five names and ignores the
  rest). Its own SHA-256 is posted with the timestamp (step 7.3), and lcd_timestamp.json records the lock commit's id.
- **A dry reading before the lock commit** (draft 12; the final check's S1). The strings the config names (the lock
  bundle's keys, the checks' folders, the manifest's keys) are fixed at the lock and must match the later config
  character for character, on a path no test or rehearsal runs. So the reading folder's layout is settled now, with
  paths relative to the config, and after the fill the locked reader is run once on the real locked files laid out
  that way, in a git repository that holds them and their manifest, with an empty submission record and the lock's
  export, the commit on the command line. The expected output is an integrity void that names the two hashes jobs and
  nothing else (no run has been submitted). Any other output is resolved before the lock commit, and the output is
  committed with it.
- The lock commits, hashed: this file, CHANGES.md, FORMATS.txt; the protocol's scripts (lcd_split.py, lcd_dedup.py,
  lcd_c.py, lcd_read.py, lcd_submit.py, lcd_rescore.py, lcd_watch.py, refshift_v4.py, make_synthetic.py,
  test_reader.py) and the job
  scripts (jobs/*.sbatch: the 13 held-out scripts of step 7.4, the rescoring script and the hashes script, each ending
  with its list of written files, and the rehearsal scripts jobs/reh_more64_step.sbatch, jobs/reh_whole_run.sbatch,
  jobs/reh_rescore_run.sbatch and jobs/reh_hashes_run.sbatch); the development scripts the protocol cites
  (power_perm.py, mbpp_perm_read.py), with their SHA-256 recorded in CHANGES.md at the lock; the expected outputs and
  the comparison's output; the rehearsals' configs, outputs (drafts 7's to 10's), sacct exports, `--prelock` specs and
  submission records (submissions_reh.jsonl, submissions_reh8.jsonl, submissions_reh9.jsonl,
  submissions_reh10.jsonl, submissions_reh11.jsonl), their rescoring agreement files and the rehearsal's hashes.txt; dedup_lcd.json, both split
  files and the kept split; lcd_ref.json; jobs_prelock.json (the lock time, the export's SHA-256, every study job
  before it, and by role the base-rate job and both checks, with their states and output paths), its spec and its
  export; lcd_lock.json; the configurations, the code id (numeric_56f735b.diff and numeric_92c4a57.diff with it) and
  the package list (env_freeze.txt).

### 7.2 Addendum

lcd_c.py is run, as a batch job outside the study's names and folder (section 7.1), with both checks' job ids and
minutes (under step 1 the 200-update check is a report), and its addendum committed.

### 7.3 Public timestamp

**This step needs the author's explicit approval and is not taken without it.** Before the first held-out job, the
addendum commit id, the addendum's SHA-256 and the lock bundle's SHA-256 are posted where anyone can see the date, at a
place the author chooses. lcd_timestamp.json records the URL, the time and both hashes, and is committed. No held-out
job is sent before it, the hashes job included (the reader would not make the results exploratory for a hashes job
before the posting, since it reads no probe, but it voids the test for any held-out job before the lock).

### 7.4 Held-out runs

In any order the dependencies below allow, all GPU parts on the named GPU, each submitted by
`$PYTHON lcd_submit.py submissions.jsonl METHOD SEED PART OUT -- -p gpu --time=LIMIT --constraint=a100@80g jobs/<method>_<part>.sbatch`
with LIMIT the part's limit in the table below, from the locked code folder (`CODE_DIR`: its checkout,
/scratch/$USER/evid/code/math-<id>, so that the job's WorkDir is in the study's folder and is the folder the reader
requires).

- **Before the first submission:**
  - the locked files the scripts read are placed in the held-out folder H = /scratch/$USER/evid/held and checked
    against their locked hashes (`sha256sum -c`): the kept split (split_lcd_held_kept.json), lcd_ref.json,
    refshift_v4.py and lcd_rescore.py; lcd.jsonl is at /scratch/$USER/evid/nat/lcd.jsonl, checked against its hash;
  - in the shell that runs lcd_submit.py, `PYTHON` is the locked interpreter
    (/projects/MLIRLab/mistill/envs/mistill/bin/python), no SBATCH_* variable is set, and no PYTHON* variable but PYTHON
    and PYTHONPATH (lcd_submit.py refuses otherwise; it passes `PYTHON` to the job in its export list, and every script
    stops without it); every script sets `LC_ALL=C`, and the login shell's locale (C.UTF-8) sorts the hashed lists the
    same way (checked on Explorer for CODE_SHA and the Qwen listing, Sat 2026-12-19);
  - logs/ exists in the code folder (`-o logs/%x-%j.out`), and /scratch/$USER/evid/cache can be written;
  - **the full content hashes before the runs** (FACTS10.md section 3):
    `$PYTHON lcd_submit.py submissions.jsonl hashes - run /scratch/$USER/evid/held/hashes_before -- -p short --time=1-00:00:00 jobs/hashes_run.sbatch`
    (method hashes, seed "-", part run; a CPU job, 4 CPUs and 8 GB, no GPU, no constraint, no Python; about 6
    minutes). No other held-out job is submitted until it has ended COMPLETED: the reader voids the test if it ended
    after the first other held-out Submit. Its hashes.txt holds no result and may be compared with `HASHES` at once; if
    it differs, no held-out run is made, since going on would need new locked values, a change of the protocol.
- **What each script checks at its start** (draft 9; draft 10; round 6 C's M1 and S5; round 7 C's MF1 and S5, K's
  must-fix; FACTS9.md section 2; FACTS10.md section 3): the SHA-256 of the file `$PYTHON` resolves to (`PYTHON_SHA`)
  and of its environment's list of distributions (`ENV_SHA`); that the code folder holds src/evidence/numeric.py, which
  PYTHONPATH then names; **`CODE_SHA`**, the SHA-256 of the code folder's Python files; **the quick listing of the
  model folder it loads** (`QWEN_LIST`, or `LLAMA_LIST` in jobs/llama_run.sbatch); the kept split's SHA-256
  (`KEPT_SHA`) and its 779 probes; refshift_v4.py's SHA-256 (`REFSHIFT_SHA`, jobs/refshift_step.sbatch); lcd_rescore.py's
  (`RESCORE_SHA`, jobs/rescore_run.sbatch); the seed against the method's seeds; LCD_OUT against its expected output
  under H; and, for a step, that its measuring run is done. Any failure stops the job before numeric.py runs. Each
  sets HF_HOME, XDG_CACHE_HOME, TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR under /scratch/$USER/evid/cache, and runs
  Python with `-s` (`-s -P` for the scripts in H). jobs/hashes_run.sbatch checks nothing and records (section 2).
- **The run list.** One script for each method part (jobs/<method>_<part>.sbatch), built from the rehearsal's scripts
  (reh_scripts/) with section 3's held-out settings: the kept split; the seed from LCD_SEED; H = 100 with evaluations
  every 25 updates for the training runs; 1,024 tokens and no `--eval-max-new`. Each ends with its written_by line.
  SBATCH_ARGS are exactly `-p gpu --time=LIMIT --constraint=a100@80g` followed by the script (draft 10, round 7 C's MF5
  and S2; FACTS10.md section 4). The limits come from section 3's estimates with a margin of at least 1.6 (section 8):

| Method part | Seeds | OUT (under H) | Script | Limit | Submit after |
|---|---|---|---|---|---|
| Qwen outcome run | 41–43 | outcome_<s> | jobs/outcome_run.sbatch | 05:00:00 | the hashes job before |
| Look, measuring run | 21–23 | measure_<s> | jobs/look_measure.sbatch | 02:00:00 | the hashes job before |
| Look, step | 21–23 | look_<s>.json | jobs/look_step.sbatch | 08:00:00 | measure_<s> COMPLETED |
| Shuffled-reward look, measuring run | 21–23 | measure_shuf_<s> | jobs/shuffled_measure.sbatch | 02:00:00 | the hashes job before |
| Shuffled-reward look, step | 21–23 | shuffled_<s>.json | jobs/shuffled_step.sbatch | 08:00:00 | measure_shuf_<s> COMPLETED |
| Random direction | 31–33 | random_<s>.json | jobs/random_step.sbatch | 08:00:00 | measure_21, _22, _23 COMPLETED (31, 32, 33) |
| 64 more starting replies | 61–63 | more64_<s>.json | jobs/more64_step.sbatch | 08:00:00 | measure_21, _22, _23 COMPLETED (61, 62, 63) |
| T = .5 | 64–66 | heat05_<s>.json | jobs/heat05_step.sbatch | 08:00:00 | measure_21, _22, _23 COMPLETED (64, 65, 66) |
| T = .7 | 67–69 | heat07_<s>.json | jobs/heat07_step.sbatch | 08:00:00 | measure_21, _22, _23 COMPLETED (67, 68, 69) |
| Reference shift | 21–23 | refshift_<s>.json | jobs/refshift_step.sbatch | 01:00:00 | measure_<s> COMPLETED |
| Matched short run | 51–53 | short_<s> | jobs/short_run.sbatch | 08:00:00 | the hashes job before |
| Finished Llama run | 44–46 | llama_<s> | jobs/llama_run.sbatch | 08:00:00 | the hashes job before |
| Whole Qwen run | 71–73 | whole_<s> | jobs/whole_run.sbatch | 08:00:00 | the hashes job before |

- For example: `$PYTHON lcd_submit.py submissions.jsonl look 21 measure /scratch/$USER/evid/held/measure_21 -- -p gpu --time=02:00:00 --constraint=a100@80g jobs/look_measure.sbatch`,
  and once that job is COMPLETED in sacct,
  `$PYTHON lcd_submit.py submissions.jsonl look 21 step /scratch/$USER/evid/held/look_21.json -- -p gpu --time=08:00:00 --constraint=a100@80g jobs/look_step.sbatch`.
- A step submitted before its measuring run is done stops at once and counts as one of its part's three attempts, so
  a step is submitted only after its measuring run's job is COMPLETED in sacct.
- **A part cut off at its limit** (TIMEOUT) is submitted again with the same command once its job has left the queue
  (lcd_submit.py refuses it before); it continues in its folder and counts as a continuation, not an attempt (section
  6). Each Llama run is expected to need two jobs; a whole Qwen run and a matched short run may (section 8).
- 39 jobs if none is rerun or continued, between the two hashes jobs; then the rescoring job (step 7.5) and the hashes
  job after the runs (step 7.6).
- The config names these outputs (lcd_read.py's config: the outcome, look, shuffled, short, random, more64, heat05,
  heat07, llama, whole and refshift entries, and "hashes"), by the same absolute paths or relative to the config's
  folder.
- The submission record is committed after each submission, and only appended to: a mistake is corrected by a later
  line or noted in the run log, never by editing a line. A job that lcd_submit.py submitted and could not record gets
  its hand entry (`lcd_submit.py --hand`) as soon as it is found in squeue or sacct.
- Every study job after the lock (section 6) is submitted this way; other projects' jobs on the account run outside
  /scratch/$USER/evid and under names that do not begin "evidence-". The watcher is lcd_watch.py (draft 12; the final
  check's S4), committed with the lock: `lcd_watch.py submissions.jsonl H --cancel` prints each recorded job's state
  and elapsed time from squeue, each run's update count (the lines of its steps.jsonl) and whether its config.json is
  section 3's, and cancels a queued or running job whose config.json differs. It opens no other file of a run. A job's
  log, which holds both errors and the runs' printed shares, is read only through `lcd_watch.py --log FILE`, which
  shows no line as written and copies no word from the log (rounds 10 to 13 K): each error line it recognizes is
  replaced by fixed text. All it takes from the log is a traceback's line number, a process exit code, the path of a
  file that exists under the locked code folder or the locked environment (both fixed by their hashes), and an
  exception type that is one of Python's built-in exceptions or torch's out-of-memory error; messages, function names
  and every other line are dropped. The watcher runs outside the study's names and folder. Evaluation and sample files, and logs that may print pass rates, are not opened before step 7.7.

### 7.5 Rescoring

Round 5 A's M1; draft 9, FACTS9.md section 4; draft 10, round 7 C's S3 and K's should-fix. **The config names the
in-run files; rescoring is reported only.**
- Once every run has finished or failed for good (every run job's last job has ended), one job rescores every kept
  reply text of the held-out runs:
  `$PYTHON lcd_submit.py submissions.jsonl rescore - run /scratch/$USER/evid/held/rescored -- -p short --time=1-00:00:00 jobs/rescore_run.sbatch`
  (method rescore, seed "-", part run; a CPU job, 16 CPUs and 32 GB, no GPU and no constraint).
- jobs/rescore_run.sbatch checks the interpreter, the environment, `CODE_SHA` and lcd_rescore.py's SHA-256
  (`RESCORE_SHA`), then runs `"$PYTHON" -s -P $H/lcd_rescore.py --done-only lcd.jsonl $H/rescored RUN...` over the **18**
  folder outputs with reply texts: the outcome runs 41–43 (3), the measuring runs of the look and the shuffled look
  21–23 (6), the short runs 51–53 (3), the Llama runs 44–46 (3) and the whole runs 71–73 (3). Draft 9 said 15; the
  script's list was 18 (round 7 K). It ends with the folder written_by line.
- **`--done-only`** (draft 10, round 7 K's should-fix): a run folder without numeric.py's done file is not read, and
  its name is listed in the agreement file's "not_done", so a run that failed for good no longer blocks the report for
  every other run. The job is submitted after every run job has ended, and the reader checks that it started after
  the last run job's End, so a run listed there is one that never finished.
- **`-P`** (draft 10, round 7 C's S3): lcd_rescore.py lies in H, and `python -P` keeps H off the front of sys.path, so
  a numeric.py or evidence/ placed there cannot shadow the locked code; lcd_rescore.py also refuses unless
  evidence.numeric is imported from the src of the folder it runs from (the locked code folder, which `CODE_SHA`
  covers).
- lcd_rescore.py scores each reply text with numeric.py's own `paid(reply, row)`, `row` the problem's line of
  lcd.jsonl: for code, `passes(code_of(reply), row["tests"], row.get("setup", ""))`, a fresh isolated interpreter in an
  empty temporary folder with numeric.py's time and memory limits. It imports evidence.numeric for it (the one import
  beyond numpy and the standard library, since it is the scoring code itself), so it runs with the locked interpreter
  and PYTHONPATH set to the locked code's src. It scores in up to 16 threads on the job's 16 CPUs; the runs scored with
  min(16, os.cpu_count()) threads, os.cpu_count() being the node's CPUs, so 16 threads on 8 allocated CPUs. A reply near
  numeric.py's time limit can pass under one load and time out under the other, and such replies are among the
  disagreements the report counts (round 7 C's nit: draft 9's "as numeric.scores() does" was wrong).
- **What can be rescored.** evals/NNNN.json and evals_long/NNNN.json hold each greedy "reply"; samples/NNNN.json holds
  the "texts". end_sample.json (and end_sample.parts.json) and the look's, the samplers' and the reference shift's
  output files hold right, answered and tokens without texts, so they cannot be rescored: lcd_rescore.py lists the
  end-sample files it finds as not rescored, with that reason, and the 64-reply scores of the whole and Llama runs and
  every look-layout score rest on the in-run scores alone.
- **What it writes.** For each file, OUT/<run folder's name>/<path in the run>, holding the in-run and rescored scores
  of each probe, the source's SHA-256 and (draft 10) made_with: the SHA-256 of lcd.jsonl, lcd_rescore.py and
  numeric.py; then OUT/rescore_agreement.json: the replies, how many agree, the same by run and by file, the runs not
  done, and made_with. An output whose source's SHA-256 and made_with are both unchanged is kept and not scored again,
  so a job cut off at its limit is submitted again and continues; any other output there, made by other code or from
  another source, is replaced (round 7 K's should-fix: draft 9 kept an output by its source's hash alone).
- lcd_rescore.py refuses, writing nothing, an OUT inside a run folder or holding one, two run folders with one name, a
  run folder that does not exist, a text file not in its layout or naming a probe lcd.jsonl lacks, a missing
  evidence.numeric or one imported from outside ./src, and, with `--done-only`, no run folder holding done.
- The reader reads the in-run scores and prints the agreement, overall and by run, with the runs not done, as a report.
  **It counts the report only if** (draft 10, round 7 C's S3): the rescoring jobs are one COMPLETED job, the last; it
  started after every run job had ended; the agreement file lies in its output folder and in its list of written files
  with its manifest SHA-256; and its made_with names lcd_rescore.py as `RESCORE_SHA`. Otherwise it prints "NOT COUNTED"
  and why, then what the file says. Either way it decides nothing. A rescoring job whose output path is or holds a
  configured run path voids the test (section 6). The rescoring job is rehearsed before the lock (section 7.1).

### 7.6 Manifest commit

Once every run has finished or failed for good, the rescoring job has ended, and before any outcome is computed.
- **The full content hashes after the runs** (FACTS10.md section 3), once every other held-out job has ended:
  `$PYTHON lcd_submit.py submissions.jsonl hashes - run /scratch/$USER/evid/held/hashes_after -- -p short --time=1-00:00:00 jobs/hashes_run.sbatch`.
  The reader voids the test if it was submitted before every other recorded job had ended, or if its hashes.txt
  differs from `HASHES` (section 6). lcd_submit.py refuses it while the hashes job before the runs is still queued.
- **The sacct export** is made then, with the one command both exports use (round 6 C's M3; lcd_read.py
  `SACCT_COMMAND`; draft 10 adds Timelimit):
  `sacct -P -D -S 2026-12-10T00:00:00 -E now --format=JobID,JobName,State,Submit,Start,End,Elapsed,AllocTRES,WorkDir,NodeList,ExitCode,Timelimit`
  over every job of the account from the study's first day (its first job, 12569521, was submitted 2026-12-10
  12:37:57) to that time, other projects' jobs included, and committed. -D (round 5 A's S3) prints each run of a
  requeued job; Start shows a run that started after the lock (section 6); Start and End show jobs of a part that ran
  at once; NodeList gives the node (draft 9, round 6 C's S1); Timelimit gives each job's limit, which tells a
  continuation from an attempt (draft 10). The export taken at the lock for `--prelock` (section 7.1) is taken with the
  same command. The export may replace the user's name in WorkDir by USER; no other field or row is changed. The reader
  refuses an export that lacks a job of jobs_prelock.json, or whose header is not this command's.
- lcd_manifest.json lists the SHA-256 of every file the reader opens: the submission record, the sacct export, the
  prelock spec and its export, the kept split, the lock bundle, both hashes files, every list of written files and the
  config included. Since the config is in the manifest, it cannot name the commit that holds the manifest: its
  manifest_commit reads "command line", and the commit's full 40-character id is given to the reader (section 7.7;
  draft 12, the final check's M1).
- **Before reading, the manifest commit is pushed to the study's private remote** (draft 12; the final check's M2):
  the paper repository's branch code-backup/v4-manifest, its push time kept by GitHub. The run log records the commit
  and the push time. The reading names that commit and no other.
- **Posting the manifest commit id where anyone can see the date, before reading, needs the author's explicit approval
  and is not taken without it.** With it, the posting is recorded beside lcd_timestamp.json.

### 7.7 Reading

`$PYTHON lcd_read.py lcd_config.json COMMIT`, with COMMIT the manifest commit's full id (section 7.6), run as a batch
job outside the study's names and folder (section 7.1), for example
`srun -p short -c 4 --mem=32G -J lcd-reader --chdir=$HOME bash -c '$PYTHON <code folder>/test_reader.py --compare <expected outputs> && $PYTHON <code folder>/lcd_read.py <absolute path>/lcd_config.json COMMIT' </dev/null`.
- **The reading's environment is tied to the expected outputs** (draft 12; the final check's S3): numpy does not promise
  to keep its random streams across releases, so `test_reader.py --compare` runs first in the reading's own job and
  interpreter, and the reading runs only if it passes. Its output is committed with the reading's.
- The reader compares the manifest with its copy at the commit given, and reads the submission record's committed
  history up to that commit (section 6). Replaced constants, or a skipped commit comparison, are refused unless the
  config's manifest commit is "synthetic" (test sets only).
- It validates every input, then prints everything at once: integrity, the jobs line (recorded jobs, hand entries,
  other projects' jobs), the code and environment line (`CODE_SHA`, the hashes jobs and `HASHES`), outcome (with the
  answered share at H by seed), H1, H3, H2 in order (with Holm's levels for the tests after H1, and the answered share
  on each line), the bars, the reported rival, the costs (with failed attempts listed apart), and section 9 with the
  rescoring report.
- Every invocation appends start and end lines to lcd_read.log: the time, and the hashes of the reader, lcd_c.py, the
  config, the manifest, the addendum and the output. lcd_read.log is committed with the output.
- The output carries no hash of the reader or of lcd_c.py; the command line prints both after it, and the log keeps
  them. So a crash fix that changes nothing else leaves the expected outputs byte-identical.
- A refusal (a setup error) and a reader error print nothing else. A crash is fixed only by a committed diff that
  leaves the expected outputs byte-identical (`test_reader.py --compare`, in its own process). Failing that, the
  affected test counts as "does not beat".
- **A second reading** (draft 12; the final check's S2) is allowed only after a refusal or an integrity void that
  returns before any run is scored (a setup error: the record's history not found, a path string). The cause is fixed
  by a commit, the earlier output and its log lines are kept, and the reading is run again. Any other output stands.
- The output goes into EVIDENCE.md with the reader's hash from the log, whatever it shows.

### 7.8 Amendment 4.1 (Sun 2026-12-20, written Mon 2026-12-21 00:16 EST)

**Why.** After the lock, Explorer's fair-share left the remaining held-out jobs queued: the scheduler's earliest start
was Mon 12-21 14:53, at a priority near 5,290 against 8,000 to 11,000 for other users' jobs. Northeastern Research
Computing does not take reservations. With the author's go (Sun 12-20, about 23:55 EST), four rival parts move to one
rented machine of the same GPU type. The amendment was made before any held-out outcome was read: the watcher
(lcd_watch.py) shows only job states, update counts and the config check, and no evaluation, sample or scores file
was opened.

**What moves.** Only these parts may run on the Lambda box: 64 more starting replies, seeds 61 to 63; T = .5, seeds 64
to 66; T = .7, seeds 67 to 69 (their steps); and the matched short run, seeds 51 to 53 (its runs). A Lambda job of any
other method, a Lambda job submitted before this amendment was fixed (lcd_amend41.json's "locked"), or a Lambda job
that ran on a node other than the box's voids the test. Explorer keeps every other part, among them the whole runs and
Llama, so every cost ratio stays on the named GPU.

**What does not change.** Every other rule of sections 1 to 7 and 9: the job scripts, lcd_submit.py, the parts' time
limits, three attempts and six jobs a part, the hashes, the manifest, rescoring (on Explorer, after the box's outputs
are copied into H) and the reading. The config without "lambda" is read exactly as before; the 85 expected outputs of
section 7.7 are byte-identical.

**The three cancelled jobs.** Explorer jobs 12761097, 12761098 and 12761099, of moved parts, were cancelled while
queued. Each counts as an attempt of its part (section 6), so that part has at most two attempts left on the box.
A moved part may run on the box only if no Explorer job of it started; if one started, the part stays on Explorer, and
a part with jobs that ran on both voids the test.

**The box.** One Lambda machine with 8 A100 80GB SXM4 GPUs, set up to mirror Explorer so that the job scripts and
lcd_submit.py run there unchanged:
- user saharoy.d and the same paths: /scratch/saharoy.d/evid/... (H, the locked code folder `CODE_DIR` and its logs/),
  the locked interpreter at /projects/MLIRLab/mistill/envs/mistill/bin/python copied byte for byte, and the Qwen3-4B
  folder with the same content and file times (its listing line includes them; copied with times kept, then checked);
- single-node Slurm, node lam1 with Features=a100@80g and Gres=gpu:a100:8 (so a job's TresPerNode names the GPU),
  partitions gpu and short, FirstJobId=90000000 so its ids never meet Explorer's;
- the clock on America/New_York with NTP, since sacct prints times without a zone;
- an empty folder at the Llama path, which the hashes script lists under `set -euo pipefail`; the box's llama lines
  are those of an empty folder and are not read;
- checks before its first held-out job (interpreter, environment, code, listing, a GPU test) run under other names
  (lam-smoke-...) and outside /scratch/saharoy.d/evid, and open no held-out file.

**Its record and export.** On the box, lcd_submit.py writes its own record; at reading time it is H's
submissions_lambda.jsonl, committed with its own history in the same repository as submissions.jsonl. The box's export
(the same `SACCT_COMMAND`, taken after its last job) is sacct_lambda.txt. The box runs its own pair of hashes jobs (the
"before" job ends before its first held-out job is submitted, the "after" job is submitted after its last one ends),
copied into H as lambda_hashes_before/ and lambda_hashes_after/. The config gains "lambda": {"submissions",
"sacct", "hashes": {"before", "after"}, "amendment"} (FORMATS.txt).

**What the reader adds** (lcd_read.py; tests in test_reader.py t_amend41). Each record is reconciled with its own
export (a recorded job missing from its export voids, as on Explorer; jobs_prelock.json is checked against Explorer's
export only). No job id may be in both records. Attempts, continuations, lists of written files and paths are taken
over the union of both records, so a part's cancelled Explorer jobs and its Lambda jobs share the three attempts. The
box's hashes must equal `HASHES` for environment, qwen, code and qwen_listing; Explorer's "after" job must also follow
every Lambda job's end. A Lambda job's minutes never enter a cost on the named GPU: a moved part's cost is printed as
its figure over all completed seeds, any GPU type, and the Lambda line names the box's GPU. It enters no ratio.

**Residuals.** The two clocks can differ by the NTP offset; the ordering checks between the records (Explorer's
"after" job against the box's runs) rely on it. The box's GPU is the same model as Explorer's a100@80g nodes but a
different machine, so the moved parts' minutes are not comparable with the costs on the named GPU, and are not
compared.

### 7.9 Amendment 4.2 (Mon 2026-12-21, written Mon 2026-12-21 about 11:45 to 12:05 EST)

**Why.** The six parts amendment 4.1 kept on Explorer, Llama seeds 44 to 46 and the whole Qwen run seeds 71 to 73
(their runs), stayed queued: Llama's jobs from 00:08 and the whole runs' from 01:10, with no start time from the
scheduler and a priority near 5,350 at 10:42, while the box's 8 GPUs fall to 3 in use from about 12:30, when its last
steps end. With the author's go (Mon 12-21, about 11:35 EST: "yes approved, keep the box running, and amendment 4.2 to
move Llama 44-46 and whole 71-73 onto its idle GPUs"), these six parts move to the box. As with 4.1, no held-out
outcome had been read: the watcher shows only job states, update counts and the config check.

**What it costs.** Amendment 4.1 kept these parts on Explorer so that every cost ratio stays on the named GPU. With
them on the box, the llama/look and look/whole ratios are not measured (the reader's costs line prints "not measured"
for both, and their minutes appear only as figures over all completed seeds, any GPU type). H2's statement then
carries no cost claim, and the reported whole-run line gives the look's measured cost alone. The look/outcome ratio is
unchanged. Nothing else changes: hypotheses, the order of the tests, bars (a) and (b), seeds, job scripts, time
limits, attempts, scoring and the reading are those of sections 1 to 7 and amendment 4.1.

**The cancelled jobs.** Explorer jobs 12761999, 12762000 and 12762001 (Llama 44 to 46) and 12762569, 12762570 and
12762571 (whole 71 to 73) were cancelled while queued at 11:40 EST (sacct: no start, 0 minutes). Each counts as an
attempt of its part (section 6), so each part has at most two attempts left on the box. As in 4.1, a part may run on
the box only if no Explorer job of it started, and a part with jobs that ran on both machines voids the test.

**The Llama folder on the box.** The box held an empty folder at the Llama path (amendment 4.1). On Explorer that
path, /scratch/saharoy.d/empty-trap-models/Llama-3.1-8B-Instruct, links to a folder of 2 files and 12 links into
/projects/MLIRLab/mistill/models/Llama-3.1-8B-Instruct. The box's folder at the Llama path now holds the same 2 files
and the same 12 links, and the 12 files they point to are at the same path on the box. All were copied directly from
Explorer (read there, nothing changed) in tar's pax format, so that each file's sub-second time, which the listing
includes, is kept; the listing follows links (`find -L`), so both machines give the same listing. Every Llama
job's script checks its listing against `LLAMA_LIST` at the job's start, as on Explorer. Before the first Llama job, a
check by hand compared the box's listing with `LLAMA_LIST` and its content hash, made by the hashes script's own
method, with `HASHES`["llama"] (RUNLOG.md); the reader does not read that check. The reader's checks of the Llama folder on the box
are each job's listing check and the box's hashes job after its runs, which with 4.2 in force must equal all of
`HASHES`, the llama and llama_listing lines included. The box's hashes job before its runs (job 60000000) ran while
the folder was empty and stays held to environment, qwen, code and qwen_listing only.

**A refused hashes job.** A second hashes job was tried on the box before the Llama jobs: job 60000016, submitted at
11:49 EST through lcd_submit.py with OUT H/hashes_before42 and recorded in submissions_lambda.jsonl. The locked
jobs/hashes_run.sbatch accepts only H/hashes_before or H/hashes_after, so the job stopped at that check, before hashing
anything or making a folder: FAILED, exit 2, 0 minutes, on lam1. The reader lists such a job on the Lambda line, as a
hashes job refused by the locked script, and it counts as neither the before nor the after check. It does not void
the reading.

**What the reader adds** (lcd_read.py; tests in test_reader.py t_amend42). The config's "lambda" entry gains
"amendment42" (the path of lcd_amend42.json; FORMATS.txt). With it, a box job of llama or whole voids the test unless it
was submitted after 4.2's "locked", and a box job of any method outside 4.1's four and these two still voids it. The
box's hashes job after its runs is held to all of `HASHES`. The Lambda line names both amendments, counts llama and
whole jobs, lists any refused hashes job, and says that the moved parts' minutes enter no ratio. H2's wording and the
reported whole-run line say that no cost ratio is stated because these runs were on the box. Without "amendment42"
the reader is amendment 4.1's, output for output, and the 85 expected outputs of section 7.7 are byte-identical.

**Recorded departures from section 7.8's text.** FirstJobId on the box is 60000000, not 90000000: its Slurm caps job
ids at 67,043,328 (MAX_JOB_ID). Explorer's ids are near 12.7 million, and the reader checks for ids in both records
directly (RUNLOG.md, 2026-12-21 00:33 EST).

### 7.10 Amendment 4.3 (Tue 2026-12-22, written Tue 2026-12-22 about 11:40 to 12:00 EST)

**Why.** The box's hashes job after its runs, job 60000032 (OUT H/hashes_after), completed on Tue 12-22 at 03:23
EST. Five of its six lines equal `HASHES`: qwen, llama, code, qwen_listing and llama_listing. Its environment line,
a5332c4a..., does not equal `HASHES`["environment"], 1fc35d39.... The box's copy of the environment holds 285 files
more than at the lock. All of them are networkx bytecode caches (lib/python3.11/site-packages/networkx/**/__pycache__/
*.cpython-311.pyc), written by Python at 2026-12-21 13:17 EST while the study's jobs ran: the box's copy was writable
by the jobs' account. The 28,484 files copied from Explorer are all unchanged and none is missing. The job's own
method, taken over those files alone, gives the locked value (RUNLOG.md, 2026-12-22 03:23 EST). Under section 7.4 and
amendment 4.2 a differing environment line voids the test, though the code the jobs ran is the code fixed at the lock.
This amendment says when such a line still passes. It was written after the mismatch was found, with this case in
view, and before any held-out outcome was read: the watcher shows only job states, update counts and the config
check. The author's go: "yes write amendment 4.3 and lock it" (Tue 12-22).

**The rule.** A hashes job whose environment line differs from `HASHES`["environment"], and whose other lines all
equal what they are held to, passes only if the config's "amendment43" entry names an envcheck folder for it, and that
folder shows all of the following:
1. env_now.sha256, the environment's listing as the job's command prints it (sha256sum's "<SHA-256>  <path>" lines,
   before the final sha256sum), hashes to the job's environment line. A listing that is not the one the job hashed
   fails, short of a SHA-256 collision; so the reader does not need to know who made the folder.
2. Every path in extra_files.txt is in that listing, and is a bytecode cache:
   ./<folders>/__pycache__/<module>.cpython-311.pyc, or the same with .opt-1 or .opt-2.
3. Each such cache's source, ./<folders>/<module>.py, is in the listing and is not itself among the extra paths.
4. No path is listed twice in either file.
5. The listing without the extra paths' lines hashes to `HASHES`["environment"]. So every other file, sources
   included, is byte for byte the file fixed at the lock, and no file is missing.

Nothing else gets any allowance. A differing qwen, llama, code or listing line still voids the test, and so does an
environment that differs in any other way. A job whose environment line is the locked value is read as before, and an
envcheck named for it is reported as not used.

**Where it applies.** The config may name an envcheck for any of the four hashes jobs: "before" and "after" on
Explorer, and "lambda_before" and "lambda_after" on the box. Only the box's job after its runs needs one now:
lambda_envcheck_after/ in H, holding env_now.sha256 (28,769 lines, made on the box by the job's own command after it
ended) and extra_files.txt (the 285 paths). Explorer's environment, hashed read-only with the job's own command on Tue
12-22 at 11:39 EST, equals the locked value and holds no networkx caches. Its copy is also writable, so if a later
Explorer job adds caches before Explorer's hashes job after the runs, that job is read under the same rule, with an
envcheck folder made the same way.

**What the reader adds** (lcd_read.py; tests in test_reader.py t_amend43). It adds an optional config entry
"amendment43": {"record": "lcd_amend43.json", "envcheck": {name: folder}}. The test is void if 4.3's "locked" is not
later than the lock, and not later than 4.2's when the config has "amendment42" (4.1's when it has only that). The
rule is env_allow. A new report line, after the Lambda line, names each hashes job whose environment line was read
with its envcheck and how many caches it allowed. Without "amendment43" the reader is 4.2's, output for output. The 85
expected outputs of section 7.7 are byte-identical, and so are 4.2's and 4.1's cases (TEST_OUTPUT_compare.txt). On the
box's real files, env_allow passes with 285 caches allowed (RUNLOG.md).

Nothing else changes: hypotheses, the order of the tests, bars (a) and (b), seeds, job scripts, time limits,
attempts, scoring and the reading are those of sections 1 to 7 and amendments 4.1 and 4.2.

## 8. Compute

Explorer and AICR only; paid GPUs need the author's OK. Planning estimates at n_h = 779, T ≈ 120 and H = 100, three
seeds each, in GPU-minutes:
- outcome runs 421.7; look 1,035.9; shuffled look 1,035.9; short runs 1,769.6; random 978.3; samplers 2,934.8; whole
  runs 1,400.0; shift 46.7.
- Total without Llama: about 9,600 (160 hours), against draft 4's 4,900 at n_h = 359. Llama's three runs are not
  in the table.
- **From the rehearsal's timings** (FACTS9.md section 3; round 7 C's section 5; 8 probes, A100 80 GB; no held-out
  data): training samples an update in 46 to 73 s for Qwen and 66 to 69 s for Llama; the end sample runs at about 168
  replies a minute for Qwen and 140 for Llama. At 779 probes:
  - a whole Qwen run about 7 to 7.8 hours (2 to 2.5 h of updates and evaluations, about 4.9 h of end sample at
    update-0 lengths), longer if replies lengthen with training, as the checks showed: **it often needs two jobs**;
  - a Llama run about 8.5 to 9 hours (about 2.4 h of training, about 5.9 h of end sample): **it cannot finish in one
    8-hour job**, so each needs two (section 6's continuations);
  - **a matched short run about 9 to 10 hours**: 589.9 planning minutes (9.8 hours) at the base-rate job's 152.9
    replies a minute; at the rehearsal's 168 a minute its 87,248 probe replies take 87,248/168 = 519 minutes, about 9
    hours with its 16 updates (round 7 C put it at about 9.2 hours). **It may need two jobs**, and with
    `--snapshot-every 8` a job cut off in its end sample resumes from update 16 (section 2). Draft 9 said that short
    runs "fit easily"; that was wrong (round 7 C and K);
  - an outcome run about 2.3 to 3 hours, within its 5-hour limit;
  - a measuring run under an hour, within its 2-hour limit; a measuring job cut off starts again from update 0;
  - the reference shift about 16 minutes, within its 1-hour limit;
  - the look's and the shuffled look's steps, the random direction, 64 more starting replies, and T = .5 and .7 about
    5 to 5.4 hours each, within 8; each mark is saved 64 probes at a time (section 2), so a job cut off goes on from its
    last chunk.
- **Why a limit for each part** (FACTS10.md section 4; round 7 C's S2). The pool has two nodes of four 80 GB A100s,
  and the scheduler fits short requests into gaps sooner: draft 9's rehearsal job 12729023 had 8 minutes of work and
  waited 52 minutes for an 8-hour slot. Each limit is section 3's estimate with a margin of at least 1.6, and the
  partition's 8 hours above 4; a part that overruns its limit continues like any other. Round 7 K advised keeping 8
  hours for every part (section 10).
- A part may use at most six jobs (48 GPU-hours at 8 hours; section 6).
- Every held-out GPU job runs on an A100 80 GB (section 3): Explorer has two such nodes (d1028, d1029), with four such
  GPUs each; parallel submission across them is the main lever on the wall time (round 7 K).
- Rescoring runs on the `short` CPU partition (16 CPUs, 32 GB, a 1-day limit, continued if cut off); draft 9's
  rehearsal rescored 576 replies in 1.6 minutes.
- **The full content hashes**: two CPU jobs on `short` (4 CPUs, 8 GB, a 1-day limit), each about 6 minutes (the three
  trees took 207 + 53 + 94 = 354 s; FACTS10.md section 3). The same hashes in every GPU job would cost about 6
  GPU-minutes a job, roughly 4 GPU-hours.
- Development jobs already run: the length check (4 h 53 min) and the 200-update check (5 h 35 min), each on one GPU.
- The rehearsals (8 probes, one seed a method) are small beside these: draft 7's submission-path job took 3.4 minutes,
  draft 8's 3.6, draft 9's folder rehearsal 8.1 minutes of GPU and 1.6 of CPU; draft 10's continuation rehearsal is
  about 15 minutes of GPU and two short CPU jobs.
- H = 200 cannot apply now (section 5, step 1).

## 9. Exploratory (no claim rests on them; all in lcd_read.py)

- Every seed's area for every method, and the seed spread.
- The look's mark 16 alone; the short run's update 16 alone (16 replies).
- Outcome variants: each outcome seed alone; the per-seed transfer outcome (fails at 0, passes at H, in the same seed,
  in two seeds); the outcome with update-0 passes included.
- Area by difficulty; by release-date half (contamination); and within fifths of the reference log-probability at
  mark 0, which is also read as a score.
- Other scores: Llama's greedy pass at H; the answered share of the 64 starting replies (format learning).
- Variants of H1–H3: at the probe level (clusters ignored in both the test and the interval); with the top decile by
  statement similarity to training dropped; with the held-out probes that share a family key or token sequence with a
  development probe dropped (dedup_lcd.json's `dev_linked`). Each at .025.
- Cross-validated logistic area (5 folds × 20; L2 penalty with C = 1): 64 starting replies plus Llama, and plus the
  reference shift, each with and without the look.
- The shuffled pairs' reply-hash agreement; rescoring agreement (a report, section 7.5, counted only under its
  conditions); any test after H1 when H1 does not beat.
- The outcome's answered share at H is a report printed with the outcome and on each test's line (section 2), not an
  exploratory read.
- Not run: mean token entropy and error types (numeric.py's files record neither); mark 1; Llama forecasting its own
  outcome; MBPP split 1; the mechanism reads; any use in training; the outcome at 4,096 tokens (section 2's rule kept
  it at 1,024).

## 10. Review items not taken (reasons in CHANGES.md)

- Round 1: the eight items of draft 2's section 10 stand (a decile now answers the similarity item).
- Round 2: one probe per family, and removing held-out clusters seen in development (K; draft 5 adds the
  development-linked probes as a section 9 variant instead); the corrected factor .457 and count 40 (K: the recorded
  values gave .473 and 41; moot since draft 5, whose power no longer comes from widths). Round 2's Holm item (C S5),
  not taken then, is taken in draft 6.
- Round 3:
  - review A's S2: calibrating "Matches" at a planted ±.05, or widening the percentiles until the null coverage
    reaches .95 (the coverage is printed beside the reading instead);
  - review A's request to pin the first permutations of P in test_reader.py (they cannot be worked out by hand; they
    are pinned in the saved expected outputs instead);
  - review B's advice to keep draft 4's calibration unchanged (review A's fresh seed and 2,000 sets are taken; review
    B called more sets optional precision).
  - Round 3 review A's S6 (generate the job list from the scheduler), not taken then for want of a real export, is
    taken in draft 6: the reader parses the sacct export itself. Draft 8 also builds jobs_prelock.json from it.
- Round 4:
  - review A's S2, choosing the scale-null variant nearest .025 within the bound: not taken. The rule was declared
    before draft 5's run, and changing it after seeing the tails would tune the test to its calibration (review B,
    section 4). Its conservativeness is reported beside H2 and bar (b) instead.
  - review A's M1, running held_jobs and run_jobs on the rehearsal: taken in substance in draft 6, and in full in
    draft 7 (round 5 A's M3): the rehearsal's submission-path job is reconciled and its run checked.
- Round 5:
  - review A's S4, reading the GPU from the export's NodeList and a node map: not taken in drafts 7 and 8, for want of
    a real NodeList column and node map. **Taken in draft 9** (round 6 C's S1): FACTS9.md section 2 gives the node map
    (d1028 and d1029 carry a100@80g, d1026 does not), the export now carries NodeList, and a job counts on the named
    GPU only on d1028 or d1029.
  - review A's N2, as a void: taken as a report only. A check's minutes in the addendum that differ from the export's
    are flagged beside them; they decide nothing, so a difference voids nothing.
- Round 6:
  - review C's S6, moving a failed attempt's folder aside before a rerun: replaced by continuation in the same folder
    (section 6). With time limits and parts that need more, a part must go on in its folder; numeric.py refuses other
    settings there, every job checks `CODE_SHA` (draft 10), and the completed job's list covers every file. Each job's
    sacct state is printed; the run log gives the reasons.
  - review C's N1, passing `--max-new 1024` explicitly to the steps: not possible. numeric.py's look has no `--max-new`
    option; it uses 1,024 tokens, the rehearsal's steps ran so, and each step's made_with records max_new, which the
    reader checks against 1,024.
  - review C's N4, each list's SHA-256 in the job's Comment: not taken. The lists are bound by the manifest, which
    holds their SHA-256, and by the completed job's id in their names; the Comment would add a field the operator
    writes, not one the scheduler measures.
  - review K's suggestion of canonical validation of the sbatch fields: taken in substance in draft 9, and in full in
    draft 10 (round 7 C's MF5): lcd_submit.py fixes the whole of SBATCH_ARGS and builds the rest of the line itself.
- Round 7:
  - review C's S6, hashing the scheduler's copy of each batch script (`scontrol write batch_script`): not taken. It
    would be read by lcd_submit.py at submit time, as the script's SHA-256 already is, and would close only the moment
    between lcd_submit.py hashing the file and sbatch reading it; the job runs in the locked code folder (WorkDir),
    checks `CODE_SHA`, and the script's own checks run whatever its hash. The moment is stated as residual trust
    (section 6).
  - review C's S5, "better, a study-owned copy of the environment": not taken. FACTS10.md section 3 decided instead to
    hash the shared environment's full content (and both model folders) before and after the runs, beside each job's
    interpreter, distribution-list and listing checks; what that leaves open is stated (section 6).
  - review K's request to put the code digest in numeric.py's snapshot and parts metadata: not taken. Every job checks
    `CODE_SHA` at its start, continuations included, so a code change between a part's jobs stops the next job before
    numeric.py runs; recording the digest in numeric.py's files would need another code change for no further case.
  - review K's advice to keep a fixed 8-hour limit for every part: not taken. FACTS10.md section 4 chose limits for
    each part (review C's S2), with continuations at each part's limit; K's condition for such a table, "a locked
    per-method table and matching continuation thresholds", is what draft 10 adds (`LIMITS`, `continued()`).

## 11. Development record

No held-out probe has been read. Every figure here is from MBPP or from LeetCode's development probes.

**The null calibration's record, corrected** (FACTS7.md section 1; round 5 A's M4). Draft 5's test_reader.py printed
three-decimal shares; draft 6's FACTS.md turned them into counts and got two wrong (Loses 42 and probe-rule Beats 66);
draft 6 printed "NOT reproduced" against those wrong counts, and its CHANGES.md guessed at a NumPy-stream cause. Draft
6's run reproduces draft 5's, and the record was wrong.

| Run, data seed 20261219, 2,000 sets | Family rule | Probe rule |
|---|---|---|
| Draft 5 (164 of 164 checks; TEST_OUTPUT_draft5.txt): Beats, Loses, as printed | .032, .021 | .033, .021 |
| Draft 6 (250 of 250 checks; TEST_OUTPUT_draft6.txt): Beats | 64 (.0320) | 65 (.0325) |
| Draft 6: Loses | 41 (.0205) | 41 (.0205) |
| Bootstrap interval, draft 6: L > 0, U < 0, coverage of 0 | 95 (.0475), 76 (.0380), .9145 | 98 (.0490), 80 (.0400), .9110 |
| Same, draft 5, as printed | .048, .038, .914 | .049, .040, .911 |

- A share printed to three decimals at 2,000 sets stands for a count within one of 2,000 times it: .032 for 63 to 65,
  .021 for 41 to 43, .033 for 65 to 67. Draft 6's 64, 41 and 65 lie inside, and its interval counts round to draft
  5's printed shares. Neither was a locked run (the constants were PENDING and `--locked` was not used). Draft 8's
  suite (387 of 387; TEST_OUTPUT_draft8.txt) reproduced the family rule's 64 and 41 and the planned design's .924.
- Both tails pass the lock bound of .039. The binomial 95% band around .025 at 2,000 sets is .0182 to .0318; Beats,
  .0320, sits just above its upper end.
- The test is antisymmetric and the generator draws the look and the rival alike, so both tails have the same
  expected share. Pooled per tail: (64 + 41)/4,000 = .02625 (95% interval of the estimate
  .02625 ± 1.96 × √(.02625 × .97375/4,000) = ±.0050: .0213 to .0312).
- Over the four calibration runs to date (draft 4's three of 500 sets and the 2,000-set run of drafts 5 and 6): Beats
  16 + 10 + 12 + 64 = 102 and Loses 5 + 8 + 9 + 41 = 63, so 165 of 7,000 tail readings, .0236. The 500-set counts are
  exact (a three-decimal share of 500 sets is a whole count: .032 × 500 = 16); the 2,000-set counts are draft 6's,
  which agree with draft 5's printed shares, so draft 5's own counts are inferred from them.
- Beats exceeded Loses in all four runs (102 against 63; a sign test gives z = (102 − .5 − 82.5)/(√165/2) = 2.96, a
  two-sided p near .003). No mechanism for it was found in the code, and it cannot bias a size that antisymmetry makes
  equal in the two tails. It is reported, not acted on.
- Scale null (seed 20261220, 2,000 sets; draft 6's counts, which round to draft 5's printed shares): at Llama's level,
  raw scores Beats 1 and Loses 0, mid-ranks 5 and 16; at T = .5's level, raw 0 and 0, mid-ranks 6 and 14. The rule
  chose raw scores for both groups, so `RANKED` = ("refshift",). Tails near 0 mean the test is conservative against
  those rivals (section 4).
- The interval's coverage: .914 at m = 20 (draft 5); at the planned design (n = 760, m = 53, 1,000 sets, data seed
  20261221; draft 6, there called the realized design) L > 0 in 36 and U < 0 in 40, so .924, with a Monte Carlo error
  of 1.96 × √(.924 × .076/1,000) = ±.016. `COVERAGE` is [pending] in lcd_read.py and is filled at the lock from that
  run.

**Draft 4's test under its null, at three data seeds** (test_reader.py, 500 sets each, only the data seed changed;
DEV_RESULTS.md section 1). 111 of 111 checks passed at each.

| Data seed | Family rule: Beats, Loses | Probe rule: Beats, Loses | Bootstrap: L > 0, U < 0, coverage |
|---|---|---|---|
| 20261218 (draft 4's) | .032, .010 | .028, .010 | .056, .018, .926 |
| 7 | .020, .016 | .020, .016 | .036, .024, .940 |
| 8 | .024, .018 | .024, .020 | .036, .034, .930 |

Pooled over 1,500 sets under the family rule: Beats .025, Loses .015.

**MBPP's rivals re-read with draft 4's permutation test** (probes swapped alone; 150 probes, 16 solved, one look
seed; look area .914; mbpp_perm_read.py; DEV_RESULTS.md section 2).

| Rival | Rival's area | Look less rival | p (look better) | p (rival better) | Reading | Old percentile bootstrap |
|---|---|---|---|---|---|---|
| End-only short runs (mean of 3) | .809 | +.105 | .1092 | .8915 | does not beat | −.036 to +.253 |
| Matched short runs (mean of 3) | .835 | +.079 | .1635 | .8375 | does not beat | −.044 to +.207 |
| Llama end share | .839 | +.075 | .0767 | .9240 | does not beat | +.003 to +.170 |
| Shuffled-reward look | .828 | +.086 | .1372 | .8640 | does not beat | −.029 to +.208 |
| T = .5 | .501 | +.413 | .0030 | .9975 | Beats | +.302 to +.509 |
| T = .7 | .572 | +.342 | .0057 | .9948 | Beats | +.218 to +.462 |
| Reference shift | .494 | +.420 | .0002 | 1.0000 | Beats | +.260 to +.578 |
| End-only short runs, per-seed areas (mean .756) | .744, .743, .783 | +.157 | .0347 | .9655 | does not beat | |
| Matched short runs, per-seed areas (mean .777) | .798, .745, .788 | +.137 | .0547 | .9455 | does not beat | |

- On MBPP at 16 solved, by this test, the look beats the sampling rivals that were re-read (T = .5 and T = .7) and
  the reference shift. It does not beat the short runs (matched or end-only, read either way), the shuffled-reward
  look or Llama's end share. 64 more starting replies and the random direction were not re-read.
- So on MBPP, read as section 4 reads LeetCode, H1, H3 and H2 would each "not beat", and bar (b) would not hold (the
  end-only short run is not beaten).
- Llama's old interval (+.003 to +.170) lay above 0 while the test does not beat it: the bootstrap's undercoverage
  (section 4) in a real case.

**Power** (DEV_RESULTS.md section 3): section 5's table, with its caveats.

**The larger held-out set** (DEV_RESULTS.md section 4): section 2. Deduplicated on the larger split, 844 held-out
probes keep 779 (65 removed: family, reference) and 150 development probes keep 137 (13 removed: family); all 359 of
draft 4's kept held-out probes are kept. c on the 137, from the 100-update check: 12, unchanged (13 pass at update
100). E[m] = 12 × 779/137 × 48/62 = 52.8 (70.4 at the length check's c = 16); F30 = 7 and F16 = 4. Section 2 records
what had been seen of the 200-update check when the set was chosen.

**The length check** (FACTS8.md section 3; Explorer 12722391, code math-185f9b4, rule fixed before its run): section
2's table and decision. c = 16 at 1,024 tokens and at 4,096; answered share at update 100 .620 and .664; the outcome
stays at 1,024 tokens; E[m] at c = 16 = 70.4, beside 52.8. c was 12 and 16 in two seed-1 runs differing in training
set and code; run-to-run spread unknown.

**The 200-update check** (FACTS8.md section 4; Explorer 12716272, COMPLETED in 5 h 35 min). Greedy passes among the
137 kept development probes at updates 0, 25, 50, 75, 100, 125, 150, 175 and 200: 1, 9, 9, 13, 11, 8, 12, 14, 0. c₂₀₀
= 0: training collapsed. The gradient norm reached 3.5 at update 180, and from update 190 nearly every reply reached
1,024 tokens. Under step 1 it is reported only. It trained on the 2,202 problems, as the 100-update check did.

**A bug found on the real files** (DEV_RESULTS.md section 5). Draft 4's lcd_dedup.py stopped on the real base-rate
file: it assumed numeric.py's look layout, and the file is in numeric.py's rates layout. make_synthetic.py wrote the
wrong layout, so the tests passed. Draft 5's lcd_dedup.py reads the rates layout, make_synthetic.py writes it, and
test_reader.py reads a synthetic rates file and refuses the look layout. Draft 6 extends the lesson to every file the
reader reads: make_synthetic.py writes numeric.py's, refshift_v4.py's and sacct's real layouts, and the format
rehearsal reads real files before the lock. Draft 7 keeps to it: the export's new features (-D rows, array ids) are
sacct's documented layout, and the rehearsal reads a real export and a real submission record before the lock. Draft 9
added NodeList, which draft 9's folder rehearsal read in a real export (sacct_reh9.txt). Draft 10 adds Timelimit, whose
layout the real files do not yet show, so draft 10's continuation rehearsal reads a real export with it before the
lock.

**What the rehearsal reading on real files caught** (FACTS8.md section 1). Draft 7's reader passed on the seventh
reading. Each earlier failure was a true catch, and draft 8 changes the scripts or the steps so that none recurs:
1. The first draft jobs_prelock.json listed only jobs named evidence-*, while the reader's scope also takes jobs by
   WorkDir (12569521 `zero`, `evid-pilot`, `evid-bench`, `evid-greedy`, arrays named `evidence`). Draft 8 builds the
   list with the reader's own rule (`--prelock`).
2. An entry 12581580_0 never matched the export's job number. Draft 8 requires bare job numbers and says so.
3. A by-hand job (12722329) after the first recorded rehearsal job was a study job after the opening without a
   record. Draft 8 requires every pre-lock study job to be final before the first submission, has lcd_submit.py refuse
   while the queue holds another study job, and runs readings outside the study's names and folder.
4. The message for the rehearsal's recorded jobs missing from the draft jobs_prelock.json read backwards. Draft 8
   rewords it; the check is kept.
5. An absolute recorded path and a relative configured path of one file did not match. Draft 8 resolves both.
6. The first rehearsal job script wrote no list of written files. Draft 8 ships the held-out scripts, each ending with
   its list, and lcd_submit.py refuses a script without it.
Also caught on real files: a rehearsal job (12721558) ran out of GPU memory on a 40 GB A100, which fixed the GPU as
the 80 GB A100 by constraint (section 3); and the first reading was killed on the login node (section 7.1).

**Draft 8's rehearsal on real files** (FACTS9.md section 1). Draft 8's reader passed on its first reading
(REHEARSAL_draft8.txt): `--prelock` built 209 study jobs (probes: base-rate 1, development 20, none 188), 27 of them in
scope by WorkDir alone; the submission-path job 12726784 (seed 958; section 7.1's correction) COMPLETED in 3.6
minutes with TresPerNode `gres/gpu:a100:1`, Features `a100@80g` and the constraint in its sbatch line; and the relative
path of its output resolved. Its `--time` is not verified (section 7.1).

**Draft 9's folder rehearsal on real files** (FACTS10.md section 1). Draft 9's reader exited 0 (REHEARSAL_draft9.txt):
the whole run 12729023 (seed 970, 2 updates) ran on d1029 and COMPLETED in 8.1 minutes after waiting 52 minutes for an
8-hour slot; the rescoring job 12730069 ran on the CPU node d0144 in 1.6 minutes and agreed with the in-run scores on
576 of 576 replies; `--prelock` built 211 study jobs. Two lessons, both taken in draft 10: srun reads a script fed to
the login node on stdin, so every srun takes `</dev/null` (section 7.1); and the three `reh-reader` jobs 12730166,
12730312 and 12730341, readings stopped that way, ran outside the study's names and folder and are other projects'
jobs by section 6's rule. Draft 9's suite passed 499 of 499 checks after three corrections to test expectations
(ERRATA_draft9.md): lcd_c.expected_m rounds to six places, and two refusal messages name "rescore"; no script changed.
