# Protocol v4: the look on held-out LeetCode probes

DRAFT 2, Fri 2026-12-18; binding at the dated lock commit [pending]. Decided before any held-out run. Texts that cite
it say "fixed before the runs". Times are US Eastern. "MBPP" numbers are development records (EVIDENCE.md, Fri
2026-12-18): they size the test and are not predictions.

**c is an input, not yet known.** The training check (section 5) is running: Explorer job [pending], its state
recorded at the lock. The lock is made before it finishes, and no one opens its evaluation files before then. So the
floor and fallback rules are fixed now as functions of its count c. A dated addendum records c, applies section 5 and
changes nothing else. Every other slot is filled at the lock, except c and, if needed, c₂₀₀.

## 1. What is tested

**The claim.** Before any training, the look ranks held-out LeetCode problems that Qwen3-4B never gets right by whether
GRPO training on other problems will fix them. *Never right*: right in none of 8 sampled replies, and failed by the
starting greedy reply. *Fixed*: the greedy reply passes at the training horizon. The look ranks them better than an
equal-cost short run of the same model (H1). It is one averaged GRPO gradient, a weight copy moved along it, and the
probes sampled along the way (section 3): a forecast of which never-right problems training fixes by transfer.

**What it is not.**
- Not what the reward teaches. On MBPP a step with rewards dealt at random kept most of the ranking (area .828 against
  .914; interval of the difference −.029 to +.208). A reward-specific reading needs H3 to beat.
- Not that training moves along the look's image: on CodiEsp (EVIDENCE.md 07:06; one seed-7 run, 359 probes), marks
  fixed in advance refuted it (eps_obs 1.110; drift 1.396 by update 32).
- Not a forecast of how much training is needed or of sampled pass rates; not a training method (panel 17's ask 2
  stays open).
- Scope: one task (LeetCode, Python), one forecast model (Qwen3-4B, thinking off), one horizon, LoRA, one learning rate.
  Llama-3.1-8B-Instruct is only a rival, in one named configuration. Inference is conditional on the runs made:
  intervals resample probes, not seeds.

## 2. Data, outcome and training

**Data** (EVIDENCE.md 17:53 and 18:13; SHA-256 prefixes as recorded there; full hashes at the lock [pending]).
- Source: LeetCodeDataset (newfacade, Apache-2.0; train and test files), turned into MBPP's layout by
  round16/lcd_prep.py. The prompt shows the shortest assert of the problem's check(); scoring runs the full check
  (numeric.py `passes`, with its memory and CPU limits). 2,869 problems; 2,752 kept, 117 dropped because their
  reference completion fails its own tests (lcd.jsonl, sha256 4bba94887de72bad).
- Base rates: Qwen3-4B, thinking off, 8 replies, 1,024 tokens (Explorer 12711767, 2.4 h on one A100). Right in one
  reply .444. Never right .363 (998 problems): every reply answered .89; at least half answered for 994. Cut at the
  limit .012; mean 259 tokens.
- Split: round16/lcd_split.py (sha256 1abe095f4792) orders the 994 from seed "lcd-split/0": positions 1–150 are
  development probes (split_lcd_dev.json, sha256 40dced9d5b60918e), 151–550 held-out probes (split_lcd_held.json,
  sha256 35ee19b6b1f819f7). The 2,202 training problems are 1,754 sometimes right (2,752 − 998), 4 never right with
  under half answered, and the 444 unused never-right problems; the lock checks this membership by script.
- **Deduplication, fixed now, applied at the lock.** A probe's family key is its slug cut before the first token that
  is a Roman numeral from i to x, else the whole slug ("jump-game-ii" → "jump-game";
  "two-sum-ii-input-array-is-sorted" → "two-sum"). A held-out probe is removed if a training problem shares its family
  key or question id, or has an identical reference completion after Python tokenization with comments, blank lines and
  spacing dropped. Development probes get the same rule, for c only. Removed probes are not replaced; the training list
  is unchanged. dedup_lcd.json (sha256 [pending]) lists each removal and reason, and the counts kept, n_h and n_v.
- **The 444 unused never-right problems stay in training.** Moving them would give about 2.1 times the solved count,
  but the running check trains on them (they are no longer untouched), and c would describe another training set.
- Held-out status: the only held-out replies before the lock are the base-rate job's 8 a problem, which define the
  probes and enter no score. The lock lists every LeetCode job run before it [pending: job ids].
- lcd_ref.json, for the reference shift only: lcd.jsonl's kept reference completions in mbpp_ref.json's format
  [pending: hashes].

**Training (MBPP's).** GRPO with LoRA; AdamW at a constant 5e-5; clip 1.0; 16 problems of 8 replies an update
(`--prompts 16 --k 8`); 100 updates (`--steps 100`); 1,024 tokens (`--max-new 1024`); thinking off; greedy evaluations
of the held-out probes at `--eval-at 0,25,50,75,100`; the 2,202 training problems only. MBPP's configuration file is
copied field for field; only problem file, split file and seed change [pending: config hashes]. `--max-new`,
`--steps` and `--prompts` are always passed, as their defaults (768, 250, 32) differ. These are the check's settings.

**Outcome.** Qwen3-4B seeds **41, 42, 43**. Probes whose update-0 greedy reply passes the full check in at least two
seeds (e of them) are excluded from every primary and secondary analysis. Of the other n = n_h − e, a probe is *solved*
if its greedy reply at update H passes in at least two seeds; m are solved. H = 100 unless section 5 sets 200.

**Code.** numeric.py at the code id the lock names [pending] (MBPP: icml-math 5744c5a); the package list hashed
[pending]. The lock checks in the code (NUMERIC_CLI.txt cuts lines 490 and 508): `--end-sample` and `--shuffle-reward`
exist; the shuffle uses its own generator, so a shuffled run with the look's seed draws the look's problems and
sampling stream; one training run can sample 16 replies a probe after updates 2, 4, 8 and 16; runs record each
update's problem ids and save every scored reply; `passes` bounds CPU time, not wall time; no learning-rate schedule
depends on `--steps`. Anything missing is added before the lock and tried on development probes only.

## 3. The look and its rivals

Scores are per probe, higher meaning "more likely solved"; replies at temperature 1, 1,024 tokens, unless stated. **The
look and every rival use three seeds**; a method's primary score is its mean ROC area over them. Seeds: look 21–23;
shuffled-reward look 21–23 (paired); random 31–33; matched short run 51–53; 64 more starting replies 61–63; T = .5
64–66; T = .7 67–69; Llama 44–46 (not 41, an outcome seed). Any sampler seed equal to the base-rate job's is raised by
100 at the lock, so the probes' defining replies are never redrawn.

**The look (MBPP's score; mark 1 not run).**
- Measuring run: `numeric.py train --lr 0`, 16 updates of 16 problems of 8 replies (2,048), seed s. The weights do not
  move; the look uses the mean of the per-update mean GRPO gradients.
- Step: `numeric.py look --measured <run> --like 5e-5 --at 2,4,8,16 --n 16 --seed s`: a merged weight copy moves along
  that mean, one mark as far as one AdamW update at 5e-5, and each probe gets 16 replies a mark.
- Score: share passing over marks 2–16 (64 replies). MBPP ran mark 1 unscored; without it the look spends exactly the
  matched short run's replies.

**Rivals.**
1. **Matched short run (H1):** `numeric.py train` at 5e-5, 16 updates of 16 × 8 (2,048), seed s; 16 replies a probe
   after updates 2, 4, 8 and 16 of the same run. Score: share passing over the 64. As fixed in EVIDENCE.md before its
   MBPP runs.
2. **Shuffled-reward look (H3):** the look's measuring run, seed s, with `--shuffle-reward`: each batch's rewards dealt
   to its replies at random from a separate generator, nothing else changed. Step (seed s), marks and score as the
   look's. The reader checks that each pair's per-update problem ids agree; a mismatch is rerun. It tests sharpening:
   making the model's own likely replies likelier, right or not.
3. **Lower temperature:** `numeric.py look --at 0 --heat T --n 64`, T = .5 and .7. Score: share passing.
4. **64 more starting replies:** `numeric.py look --at 0 --n 64`. Score: share passing.
5. **Random direction:** `numeric.py look --measured <look run 21/22/23> --random --like 5e-5 --at 2,4,8,16 --n 16
   --seed 31/32/33`, as long as the matching look's direction. Scored as the look.
6. **Finished Llama-3.1-8B-Instruct run (H2):** Qwen's settings, untuned for Llama, same 2,202 problems; greedy
   evaluations at 0, 25, 50, 75, 100 (to H); then `--end-sample 64`. Score: its share passing at the end.
7. **Reference log-probability shift, an oracle diagnostic:** it alone reads held-out reference completions.
   round16/refshift.py (MBPP sha256 0d08822295de; new hash [pending] if it takes the reference file as an argument) on
   each look run: weights moved as the look moves them, marks 0, 2, 4, 8, 16, nothing sampled. Per probe, the mean
   per-token log-probability of the reference completion as a reply ("```python", code, "```"). Score: mean over marks
   2–16 less mark 0.

**Costs.** Replies are exact. Minutes are planning estimates from unrounded terms; measured ones are reported and used
in the paper. R = 22,016 replies in 144 A100-minutes = 152.9 a minute. T, a 100-update Qwen run, is about 45 (PLAN_v7).
Llama took 54.6 GPU-minutes on MBPP (GPU type unrecorded), evaluations and end sampling included; 250 more probes' 69
replies are added at R, a floor. Table at n_h = 400.

| Method (3 seeds each) | Gradient replies | A probe | Probe replies | Minutes a seed |
|---|---|---|---|---|
| Look; shuffled look; matched short run | 2,048 | 64 | 25,600 | .16 T + 167.4 = 174.6 |
| Random; 64 more; T = .5; T = .7 | 0 | 64 | 25,600 | 167.4 |
| Llama finished run | 12,800 | 64 + 5 greedy | 27,600 | 54.6 + 112.8 = 167.4 (GPU) |
| Reference shift | 0 | 0 (forward passes) | 0 | 3.6 × 400/150 × 5/6 = 8.0 |
| Qwen outcome run | 12,800 | 5 greedy | 2,000 | T + 8.2 = 53.2 |

167.4 = 25,600/R; 112.8 = 250 × 69/R; 8.2 = 1,250 greedy replies beyond MBPP's evaluations, over R.

## 4. Primary tests

**Statistic.** Per method and seed, the ROC area of the score against solved over the n probes, ties half (tie shares
reported). A method's score is its three seeds' mean area; each difference is the look's less the rival's.

**Interval.** Stratified paired bootstrap, 4,000 draws: each resamples with replacement m solved and n − m unsolved
probes, recomputes every seed's area of both methods, and differences the means. 95%: the 2.5th to 97.5th percentile.
The bootstrap seed is fixed in lcd_read.py.

**Readings,** in order; the first that holds applies:
1. *Beats:* lower end L > 0.
2. *Loses:* upper end U < 0 ("worse, by less than .05" if L > −.05).
3. *Matches:* −.05 < L and U < .05.
4. *Not worse by more than .05:* L > −.05.
5. *Not shown to differ:* otherwise.

The margin .05 is PLAN_v7's other-family margin and MBPP's shuffled-reward mark. Expected intervals are wider than .10
(section 5), so "matches" is unlikely to be reachable.

- **H1:** D1 = look less the matched short run.
- **H3:** D3 = look less the shuffled-reward look, paired by seed.
- **H2:** D2 = look less Llama's end share.

**Multiplicity: fixed order H1, H3, H2**, each at 95%. A test is confirmatory only if every earlier one *beats*. A void,
missing or unreadable test counts as "does not beat" and stops the order; later tests are exploratory. This holds the
family-wise error of confirmatory claims at .05 (v3's `regime.in_order`); H2's readings share one interval and are
nested. H3 precedes H2: the reward test is panel 17's top request, PLAN_v7 asks of the other family only "about as
well", and Llama is the costlier, more failure-prone run.

**Wording** (H3 and H2 cells when confirmatory; otherwise the same words, marked exploratory):

| Reading | H1 | H3 | H2 |
|---|---|---|---|
| Beats | Abstract: the look ranks never-right problems by whether training fixes them better than an equal-cost short run of the same model. | The ranking depends on which replies the reward pays: more than sharpening. | Better than a finished Llama-3.1-8B-Instruct run with Qwen's settings, at the measured cost ratio. |
| Matches | "Matches an equal-cost short run (within ±.05)." | "A sharpening forecast: the reward's assignment adds less than .05." | "About as well as a finished run of another family", with the cost ratio. |
| Not worse by more than .05 | "Not shown to beat an equal-cost short run; not worse by more than .05." | Unresolved. | As Matches. |
| Not shown to differ | "Not shown to differ from an equal-cost short run." | Unresolved: may read sharpening; title and claim say nothing about the reward. | "Not shown to match a finished run of another family." |
| Loses | The paper leads with the failure. | Not reward-specific, and the paper says so. | "Cheaper but worse." |

The cost ratio uses measured minutes of the whole Llama run against the whole look.

**Secondary bars, outside the order** (PLAN_v7's (a), (b)): (a) the look's mean area, as a point estimate, is at least
.75 (PLAN_v7's value; the author confirms it before the lock or not at all); (b) the look *beats* 64 more starting
replies, T = .5, T = .7, the random direction and the reference shift. If (a) or (b) fails, or a rival in (b) is
missing, the abstract calls the look "a difficulty score" and names each rival not beaten; this overrides H1's "Beats"
sentence, which follows it. All must hold at once, so no correction.

## 5. Power, and the fixed fallback

**MBPP (16 of 150 solved; one look seed).** Look area .835 to .971 (width .136). H1 against end-only short runs +.043 to
+.285 (width .242; difference .158). H2 +.003 to +.170 (.167; .075). H3 −.029 to +.208 (.237; .086).

H1's rival is now the matched short run, whose MBPP result is not in the records this was written from. The look's mark
16 alone scored .764 against the end-only runs' .756, so the matched difference may be far below .158: H1's counts are
an optimistic reference. Half the table's widths give the difference each test resolves at even odds.

**Scaling.** With areas and per-probe spread as on MBPP, the standard deviation of an area or paired difference goes as
√(1/m + 1/(n − m)); on MBPP √(1/16 + 1/134) = .2645. So w(m, n) = w_MBPP × √(1/m + 1/(n − m)) / .2645 (seed averaging
and stratification not modelled). At n = 400, an upper bound:

| m solved | factor | Look | H1 | H2 | H3 |
|---|---|---|---|---|---|
| 16 | .965 | .131 | .233 | .161 | .229 |
| 20 | .867 | .118 | .210 | .145 | .206 |
| 30 | .718 | .098 | .174 | .120 | .170 |
| 40 | .630 | .086 | .152 | .105 | .149 |
| 60 | .529 | .072 | .128 | .088 | .125 |
| 80 | .473 | .064 | .114 | .079 | .112 |

**Counts needed at MBPP's differences** (even odds: half-width below the difference; about 80%: below .7 of it): H1 9
and 18; H2 19 and 41; H3 30 and 67. These are odds at an optimistic effect: MBPP's differences, from 16 positives,
prompted v4. At m = 30, power is about .95 (H1), .51 (H3), .69 (H2); taken as independent, about .33 for the whole order
and .48 for H1 with H3. H2 is likely exploratory, and the paper says so in advance.

**Expected count.** The check (job [pending]; seed 1; 100 updates; greedy at 0, 25, 50, 75, 100 on the 150 development
probes) gives c: development probes kept by deduplication whose greedy reply fails at update 0 and passes at update 100.
One seed tends to overstate the two-of-three outcome: on MBPP the single seeds solved 27, 15 and 20 (mean 62/3) and the
outcome 16, a ratio of 48/62 = .774, assumed to carry over. E[m] = c × (n_h/n_v) × (48/62); at 400 and 150, 2.065 c.

**Floors, functions of c.** F30 = ⌈38.75 n_v/n_h⌉, the least c with E[m] ≥ 30 (H3's even-odds count). F16 =
⌈20.67 n_v/n_h⌉, the least with E[m] ≥ 16 (MBPP's count). With nothing removed, F30 = 15 (14 × 2.065 = 28.9) and F16 = 8
(7 × 2.065 = 14.5).

**Fallback**, in order:
1. **c ≥ F30:** H = 100; order H1, H3, H2.
2. **c < F30:** a fresh 200-update check on development probes only (seed 1, same settings, evaluations every 25).
   c₂₀₀ is its count at update 200, defined as c (its update-100 count reported, not used). If c₂₀₀ ≥ F30, H = 200 for
   the Qwen outcome runs and Llama, evaluated every 25 to 200. The look and short runs do not change: the cost pairing
   is with the look, not the horizon.
3. **max(c, c₂₀₀) in [F16, F30):** H is the horizon with the larger count (100 on a tie). H3 is exploratory, the order
   is H1, H2, and no reward-specific claim is made. At m = 16, power is about .76 (H1) and .45 (H2).
4. **max(c, c₂₀₀) < F16:** no held-out run; the probes stay unread; a later protocol version decides.

A failed check is rerun under section 6; no other job enters c. The addendum records c, c₂₀₀, n_h, n_v, E[m], the step
and the check's minutes. Realized m and widths are reported with every result, never as guaranteed power.

## 6. Voids and missing runs

**Integrity voids of the whole test**, checked before the outcome is computed: a job before the lock sampled, evaluated
or scored a held-out probe, apart from the base-rate job; or a manifest file differs from its committed hash. A
held-out job sent before the public timestamp makes every result exploratory.

The only outcome-dependent void is m = 0 or m = n (areas undefined): every test counts as "does not beat". Aggregate
training effects void nothing and are reported beside the results: the mean greedy pass rate at 0 and H, Qwen's over
seeds 41–43 and Llama's.

**Missing runs.** A run *fails* if it exits without its final output file; partial outputs are never opened. It is
rerun with the same seed and configuration on the largest GPU available (an H200 on Explorer, as on MBPP) before the
two-rerun limit counts; this is not a deviation, and no seed is replaced. If a run cannot finish after two reruns, every
test or bar needing it counts as "does not beat"; without all three outcome seeds, every test does. A configuration
that fails the script check is rerun.

## 7. Lock, order of runs, and what is read when

1. **Before the lock** (the check running): deduplication is applied. lcd_read.py is written and **tested end to end on
   synthetic LeetCode-format files** made by a script with known answers (hand-checkable areas, ties, a single-class
   outcome, update-0 exclusions, a missing run, a hash mismatch, a shuffle-pair problem mismatch); its outputs must
   equal the expected ones before it is hashed. The lock commits, hashed [pending]: this file, lcd_read.py, the
   synthetic generator, files and expected outputs, lcd_ref.json, dedup_lcd.json, configurations, code id, package list,
   and the LeetCode job list with the check's job id and state.
2. **Addendum:** c is read and section 5 applied (with the 200-update check if its step 2 applies).
3. **Public timestamp. This step needs the author's explicit approval and is not taken without it.** Before the first
   held-out job, the lock commit id and the lock bundle's SHA-256 are posted where anyone can see the date, at a place
   the author chooses (for instance the public code repository); URL and time go in EVIDENCE.md. No held-out job is sent
   before it.
4. **Held-out runs,** in any order. A script that prints only job state, update count and the configuration check
   watches them. Evaluation and sample output, and logs that may print pass rates, go to files never opened before step
   7.
5. **Rescoring:** every saved reply, outcome greedy replies included, is rescored with `passes` in one job on one
   Explorer CPU node type (named in the manifest). These scores are used; agreement with the in-run scores is reported.
6. **Manifest commit,** once every run has finished or failed for good and before any outcome is computed:
   lcd_manifest.json, with the SHA-256 of every file lcd_read.py opens (score files, outcome and Llama evaluation files,
   rescoring outputs, run records, configurations, split files, dedup_lcd.json, logs). The reader refuses any file
   absent from it or not matching it.
7. **Reading:** lcd_read.py checks the integrity voids, then computes the outcome, H1, H3, H2 in order, the secondary
   bars, and the exploratory reads. It may rerun only unchanged on the identical manifest, every invocation logged. A
   crash is fixed by a committed diff that leaves the synthetic outputs byte-identical; failing that, the affected test
   counts as "does not beat". The result goes into EVIDENCE.md with the reader's hash, whatever it shows.

## 8. Compute

Explorer and AICR only; paid GPUs need the author's OK. At n_h = 400 and T = 45, three seeds each: outcome 159.5; look,
shuffled look and short runs 523.9 each; random 502.3; samplers 1,507.0; Llama 502.3; shift 24.0. Total 4,266.9
GPU-minutes, about 71 GPU-hours. Fallback step 2 adds the 200-update check (2 T), outcome training (3 T) and at most
3 × 54.6 for Llama: at most 388.8 minutes (about 6.5 hours), plus 1,600 greedy replies a finished run. Rescoring is CPU.

## 9. Exploratory (no claim rests on them)

- Every seed's area for every method; the seed spread.
- The end-only short run (its 16 replies at update 16) beside the look's mark 16 alone (MBPP's end-only rival used 64).
- The outcome including probes passed at update 0; the per-seed transfer outcome (fail at 0, pass at H, same seed, in
  two seeds); each outcome seed alone; areas by difficulty.
- Cross-validated logistic area (5 folds × 20): 64 starting replies plus Llama, with and without the look; the same with
  the reference shift.
- The reference log-probability at mark 0 (difficulty) and the look's area within its fifths; mean token entropy of the
  64 starting replies, as the area with higher entropy "more likely solved" (the other sign is 1 minus it).
- Llama's greedy pass at H as a score; the shuffled look's own area; any test after the order stops.
- Not run: mark 1, Llama forecasting its own outcome, MBPP split 1, the mechanism reads, any use in training.

## 10. Review items not taken

- C S1, moving the 444 into the held-out set: the running check trains on them, and c would describe another training
  set; power is stated instead.
- C S8, similarity of reference solutions: only normalized identity is used; a similarity cut needs a threshold no
  record supplies.
- K 4, per-seed transfer as primary: update 0 is the same starting model in every seed, so it differs from the
  primary rule only by nondeterminism; it is reported.
- K 10, 80% power: H3 would need 67 solved; the floor gives H3 even odds, the chain's power is stated, and below it H3
  leaves the order.
- K 10–11, three development outcome seeds: c from the running check is the one fixed input; 48/62 is stated as an
  assumption.
- K 11, simulating the width scaling: only the floor uses it; realized widths are reported, never as guaranteed power.
- K 12, seed-plus-probe resampling: three seeds are too few to resample; inference is stated as conditional on the runs.
- K 13, tuning Llama: H2 is narrowed instead to the named configuration, the review's alternative.
- K 14, the reference shift out of bar (b): labelled an oracle diagnostic, but its extra information only makes (b)
  harder for the look, and panel 17 asked for it as a bar.
