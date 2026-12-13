# Protocol v2

Fixed before the runs. Everything below is decided before any training run in a held-out setting. Wording rule for
every text that cites it: "fixed before the runs", never "pre-registered". Values marked [lock] are computed by the
code at the lock and written into this file then; values marked "today" were computed on 2026-12-12 or 2026-12-13
and are recomputed at the lock with the final code. Dates and times are US Eastern.

**Names in the fixed wordings.** A wording that this file fixes may use, in place of a name of this file, the paper's
name for it in the table below. Nothing else in the wording changes, every other name stays as this file has it, and the
paper prints the table. Where a name contains another, the longer name's row applies.

| this file | the paper |
| --- | --- |
| answer only; answer-only training; the answer-only baseline | the verdict-only reward; training with the verdict-only reward |
| the equal-weight correlation | agreement over all candidates |
| agreement on current outputs | agreement on the starting model's samples |
| the agreement baselines; the baseline | the agreement measures; the measure, named |
| development (the study and its runs) | the exploratory study |
| the development order | the order seen in the exploratory study |
| reranking | best of 16 samples; best of 1,024 in closed form |
| the starting-model version; the model-free score | the weighted score; the score |
| item; held-out data | example; a held-out setting |
| decided disagreement pair | separated contested pair |
| decided (a pair, a reward) | separated |
| predicted disagreement pair; disagreement pair | contested pair; separated contested pair |
| counted (a setting, a reward, a pair) | of the order test |
| the tally; left the tally | the order test; left the test |
| no test (in a setting) | not tested |
| label; task; one label per task | class; dataset; one class per dataset |
| labels; sentence-level labels; label recall (recall) | the label reward; the key-sentence reward; key-word recall |
| labels by log-odds; labels by Rusert's ratio; first words | the log-odds reward; the frequency-ratio reward; the first-words reward |
| exact match; half-corrupted spans; description; brevity | the exact-match reward; half-corrupted marks; description overlap; the brevity reward |
| the frozen copy; human marks (the arm); shuffled labels | the frozen-copy reward; the human-marks reward; the shuffled-label reward |
| one order for every model | its order is the same whatever model is trained |

**How it is fixed.** The lock is one commit in the code repository. It holds:
- this file;
- the predictions computed without a model (protocol/v2/predictions/<setting>.json, section 9);
- the selection rule's outcome for each counted setting (protocol/v2/selection/<setting>.json, section 4);
- the preview of agreement's count, if one was made before the lock (protocol/v2/count_preview.json, section 7);
- the run lists (protocol/v2/runs.tsv and addendum.tsv) and the development order's outcomes
  (protocol/v2/development.tsv, section 6);
- the analysis code: predict.py, measures.py, audit.py, pool.py (which applies the selection rule) and curve.py (which
  defines the candidates, the preferred set and P), with src/evidence/__init__.py, which lists the files behind the code
  id and holds the locked code's version number, 0.2.0, which the runs made with it record (a later change of it is an
  amendment line, like any change of code);
- no training result.

Its record, protocol/v2/lock.json, holds the SHA-256 of each of those files and of the code that decides what a run
does, with the code id. CI checks it on every push to main and on every pull request (scripts/ci/check_lock.py). The
check fails on a JSON file in predictions/ or selection/ that the lock does not name, on a count preview that the lock
does not name, and on a selection file or a count preview made from other predictions than those beside it.

v1's files (protocol/PROTOCOL.md, runs.tsv, lock.json, rules.py) stay byte for byte as they are, and v1 takes no
amendment: its runs are all made. v2 changes [lock; ten today] of the code files that v1's lock names (data,
evaluate, items, lm, models, plant, prompt, score, train and untrained); the check reads them as they stand in v1's
lock commit, and v1's statements are reproduced from v1's release.

If the lock's hash is published before the first training run, readers can check it; if it is not, every text says
"fixed before the runs in a local commit, published with the results". The same holds for agreement's count
(section 7), whose only pin is its own commit: it is published before the first counted training run, or every text
says that it was not.

Inputs that need the starting model and a GPU go in **addenda** (section 9). Each is a commit made before the training
runs it serves, written to protocol/v2/addenda/ and never into the locked predictions, and it changes nothing already
fixed. After the lock, every command that reads a file the lock names (the locked predictions, the slates, the run list)
stops unless the file has the SHA-256 that lock.json gives it. The count, the tally and the pass/fail record give the
SHA-256 of every file they read, lock.json's too. The count and the tally also stop unless each addenda file keeps its
locked file's task, L, items, values, numbers (within 1e-9), pair calls and development order (predict.check_locked).

Any later change is an **amendment**: dated, committed, justified and reported, under the heading "Changes after the
lock" at the end of this file. At the lock the file ends with that heading and "None.", after a blank line; an amendment
takes the place of "None." or follows it, and the heading stays as it is (the lock check ignores only what is written
below it). A code file (under src/evidence/) that an amendment changes is named, with its new SHA-256, the date and the
amendment, in protocol/v2/amended.tsv; the lock check accepts it as changed by that amendment, names it, and fails on
any other change. A line of amended.tsv that names any other file (this file above its last heading, a run list, the
predictions, the slates) fails the check. After a setting's first training run, no amendment may change H1, H2, the
counted rewards, the outcome or the promotion rule for that setting; a result obtained under such a change is
exploratory.

## 1. What is tested

**H1 (counted).** In each counted setting, the preferred-quote score of each reward, computed without a model on the
setting's development probe, orders the rewards as the test quote F1 that GRPO training with them reaches after 150
updates. It is tested by disagreement pairs pooled over the counted settings, against two agreement baselines
(section 7). Kendall's tau is descriptive.

**H2.** The score's pass/fail call (is the reward's score above the pass bar?) says which rewards train better than
the answer-only baseline. Tested in the three counted settings and in hotel; the overall record covers those four,
and CodiEsp with Llama, if it runs, is reported apart and is descriptive (sections 7 and 9).

**H3 (the label reward on CodiEsp, Qwen3-4B).** v1's statements stand as fixed in v1 (protocol/PROTOCOL.md), judged
on v1's 20 runs as released. Added: supervised fine-tuning on the label reward's best short quote and on human marks,
as baselines that use the same marks. The best short quote is the label reward's best quote of 1 to 5 words, the
earliest and then the shortest on a tie (sft.py); it is not section 2's preferred set. Descriptive: no statement is
tested.

**Scope of every claim.** H1 and H2 are claimed only for the counted settings: toxic English posts (ToxicSpans with
Qwen3-4B and with Llama-3.1-8B-Instruct; HateXplain with Qwen3-4B). There the shortest human mention is at most 7.7
words at the 95th percentile on ToxicSpans (dev split; 7.0 on the dev probe) and 30.0 on HateXplain (31.1). One label
per task, thinking off, 150 updates. Hotel (long reviews; evidence of 32.7 and 35.1 words) is tested on pass/fail only.
CodiEsp is development. The abstract states this scope; neither the title nor the abstract says
"short evidence".

**Reported, descriptive.** Evidence F1, verdict accuracy, ToxicSpans' official measure, words quoted, character
precision and recall, the ceiling ratio, the audits (section 8), dev quote F1 along training, and the 450-update
results. No other outcome, horizon or subset may be promoted to a claim.

## 2. Definitions (each used once, everywhere)

- **Item:** a (document, label) pair whose answer is yes and which has human marks (a mention, possibly in pieces).
  Yes items without marks are not items (section 8 reports them).
- **Development probe:** the items among the 1,000 dev pairs that train.py draws with the seed "probe" (table).
- **Candidates C:** every run of 1 to L whole words of the document that holds no quotation mark, each text once.
  L is fixed per task (table). It is at least the 95th percentile of the shortest human mention, on the dev split
  and on the dev probe.
- **Human score s(c):** the character F1 of candidate c against the item's best-matching mention.
- **Preferred set** of reward r on an item: the candidates whose reward is within 1e-12 of the item's best.
- **Preferred-quote score P_r:** over the items, the mean of s over the preferred set, every candidate weighed the
  same. Items where no candidate overlaps the marks are left out, for every reward alike.
- **Average candidate:** the mean human score over all candidates, every candidate weighed the same: answer only's
  P, since its preferred set is every candidate.
- **Single-run ceiling:** on an item, the best s of one candidate; over the items, its mean.

| task | L, words | probe items | shortest mention, 95th percentile, words: dev split | on the dev probe | single-run ceiling: dev probe | on test [lock; today] |
|---|---|---|---|---|---|---|
| CodiEsp | 24 | 500 | 4 | 5 | .971 | .975 |
| ToxicSpans | 24 | 502 | 7.7 | 7.0 | .925 | .969 |
| HateXplain | 32 | 599 | 30.0 | 31.1 | .936 | .933 |
| hotel | 40 | 147 | 32.7 | 35.1 | .904 | .915 |

- **Pass bar B:** per item, the human score of the starting model's own greedy quote, the reply begun as yes. `predict
  bar` reads it from the update-0 evaluation of the setting's start run and writes it into the setting's addenda file.
  The greedy quote is what the model gives; it is not the average candidate weighed by the starting model's probability
  (on development, .328, against .228 for the greedy quote). The addenda file also holds the mean human score of the 16
  sampled replies that pass the gate: it is best-of-16 reranking's number for answer only, since answer only scores
  every such reply the same.
- **Outcome:** a run's quote F1 on test after 150 updates, the reply begun as yes, over the items; per cell, the
  seed mean. train.py's own quote_f1 also counts yes items without marks, at 0 for every run; the two orders are the
  same (measures.py gives both and checks the latter against the run's file).
- **Setting:** a task and a starting model, named "<task>-<model>". The counted settings are the three of section 3
  in which H1 is tested.
- **Cell:** the runs of one reward in one setting.
- **Pool, core, slate, fill:** the pool is the set of rewards scored on each development probe before the lock
  (section 4). Its first six are the core, kept in every counted slate whatever the selection rule shows. A
  setting's slate is the rewards it trains, chosen from the pool by the rule. The fill is the rule's last step,
  which adds pool rewards one at a time up to ten.
- **In H1:** a reward is in H1 in a counted setting when it is in that setting's slate and its P is committed in time
  (section 4: before the count). Every reward that needs no model is in H1 at the lock. The frozen copy is in H1 only if
  its P is in the four addenda files when the count is made (section 4).
- **Counted reward, counted pair, counted cell:** a counted reward is a reward that is in H1 in a counted setting.
  A counted pair is two counted rewards of one counted setting. A counted cell is a counted reward's cell. If the
  frozen copy is outside H1, its cells are not counted cells, and the tally's lists leave it out.
- **Strict call:** a predicted order that is not a predicted tie (section 7).
- **Decided:** a pair whose outcome is not an outcome tie (section 7); for H2, a reward whose outcome against answer
  only is not a tie.
- **Predicted place:** the frozen copy's predicted orders against the other rewards and its pass/fail calls, from
  its P (section 4).
- **Label peak:** in a document, the words whose label weight is at least half that of the top word. A word's label
  weight is its positive information gain about the label over the label corpus, divided by the largest in the
  document. Label recall pays the share of the peak's weight that the quote holds.
- **Promotion:** the score becomes the paper's headline method (section 7). If it is not promoted, the paper reports
  the tally with the wording of section 7 and no claim that the score is the better predictor.
- **Tally:** the record of each method's calls against the outcomes over the counted pairs, and of the pass/fail
  calls (section 7).
- **Run list, must list, should list, top-up:** the run list is protocol/v2/runs.tsv. Its must list is blocks (2)
  to (6) of section 11, 272 runs; block (1), the addenda's passes, is protocol/v2/addendum.tsv. Its should list is
  block (7), CodiEsp with Llama, 18 runs. A top-up is a further seed of a development cell (section 5), evaluated
  on development only.

In the code: the candidates, curve.candidates; the human score, score.char_f1; P and the items it leaves out,
curve.read_item; the single-run ceiling, measures.ceiling; the outcome, evaluate.started; settings' names,
predict.setting_of; label weights, the peak and label recall, plant.py (plant.peak_recall); the tally, predict
tally.

The starting-model version of the score (candidates weighed by the starting model's probability) is an ablation,
reported, never the method.

## 3. Settings

| setting | role | why |
|---|---|---|
| ToxicSpans, Qwen3-4B | counted (H1, H2) | held out: its own items, marks and annotators |
| HateXplain, Qwen3-4B | counted (H1, H2) | held out: its own items, marks and annotators; never trained with a real model (only the pipeline's tiny-model smoke tests, runs/hx_plant and runs/hx_untrained) |
| ToxicSpans, Llama-3.1-8B-Instruct | counted (H1, H2) | a second model family. The score predicts the same order for both models for every reward except the frozen copy, whose P is computed with each setting's own model; this tests that |
| hotel aspects, Qwen3-4B | must; H2 only (pass/fail) | long reviews with long evidence; no training marks, so no reward built from marks |
| CodiEsp, Llama-3.1-8B-Instruct | should; a replication, not counted | shares items, marks and preferred quotes with development |
| CodiEsp, Qwen3-4B | development; not counted | the score was chosen here |

Data: ToxicSpans (Pavlopoulos et al. 2021) with Civil Comments (Borkan et al. 2019) as the label corpus; HateXplain
(Mathew et al. 2021; the authors' split, val as dev), whose label toxic joins hate speech and offensive, with its own
training posts as the label corpus; hotel (Bao et al. 2018; Wang et al. 2010), with each aspect's labelled reviews as
that aspect's label corpus. Splits and items as the code's tasks/ define them.

## 4. Rewards

As in v1, a reply earns 1 when it passes the gate (a right verdict and, for a yes, quotes copied verbatim), plus, for
a right yes, the reward's quote score.

**The pool,** scored without a model on each development probe before the lock (the frozen copy, which needs the
setting's model, in its addendum): answer only, labels (information gain), brevity, exact match, half-corrupted spans,
frozen copy (the core); labels by log-odds with an informative prior (Monroe et al. 2008); labels by Rusert's frequency
ratio (Rusert 2021); labels mixed with brevity at brevity weights .25 and .5; first words (how early the quote comes; a
control that reads nothing about the label); description overlap; sentence-level labels (character F1 against the
document's sentence that the label weights prefer); label recall (below). The code's names, used in the run lists and in
the commands of section 9:

| reward | code | reward | code |
|---|---|---|---|
| answer only | codes | labels by Rusert's ratio | ratio |
| labels (information gain) | plant | labels + .25 brevity | mix25 |
| brevity | brevity | labels + .5 brevity | mix50 |
| exact match | exact | first words | lead |
| half-corrupted spans | corrupt50 | description overlap | description |
| frozen copy | frozen | sentence-level labels | sentence |
| labels by log-odds | logodds | label recall | recall |
| human marks | human | shuffled labels | permuted |
| marked subset (ToxicSpans) | annotated990 (outcomes: annotated) | | |

A slate's order carries no meaning: this section, the run list and the commands give it in one order, the selection
file in the order of the rule's steps.

**The selection rule,** applied to each development probe before the lock. Drop a pool reward that has a preference (a
preferred set smaller than C) on fewer than half the items. Every pair is checked on the full pool before any reward
is dropped; of each pair whose preferred sets are identical on at least 9 items in 10, the later-listed reward is
dropped. If more than ten remain, keep the core and add pool rewards one at a time, each time the one adding the most
pairs that the score and the equal-weight correlation call differently (the other baseline needs the model), ties
broken by the listed order. Answer only, the comparison reward of H2, is exempt. The core is kept whatever the rule
shows. The frozen copy's share of items with a preference and the median size of its preferred set are read from its
summary in its addendum and reported; its same-set shares are not computed; they change no slate. The fill stops
at ten rewards and counts no pair with the frozen copy. The rule's statistics and outcome are computed by the
repository's code (src/evidence/pool.py: `pool preferred` writes each reward's preferred sets on a task's development
probe, and `pool select` applies the rule with the setting's predictions) and recorded in the lock, one file per
counted setting (protocol/v2/selection/<setting>.json).

**ToxicSpans (502 probe items, L 24, single-run ceiling .925).** The rule drops description (a preference on 2 of 502
items) and both label-plus-brevity mixes (labels' preferred set on 94% and 91% of items). The fill adds label recall (+2
pairs), log-odds (+1), Rusert's ratio (+2) and sentence-level labels (+1); first words adds none and is left out.
Slate: answer only, labels, brevity, exact match, half-corrupted spans, frozen copy, label recall, log-odds, Rusert's
ratio, sentence-level labels (eight need no human marks). Predicted order today (no model): exact .732 > ratio .627 =
log-odds .617 > labels .576 = half-corrupted .552 > sentence .324 = recall .313 > answer only .158 > brevity .100 ("=":
a predicted tie; the frozen copy in the addendum).

**HateXplain (599 probe items, L 32, single-run ceiling .936).** The rule drops description (a preference on 7% of
items), Rusert's ratio (45%) and both label-plus-brevity mixes (labels + .25 brevity has labels' preferred set on 91%
of items; labels + .5 brevity has labels' on 87% but that of labels + .25 brevity on 96%). Ten remain, so no fill is
needed. Slate: answer only, labels, brevity, exact match, half-corrupted spans, frozen copy, sentence-level labels,
label recall, log-odds, first words (eight need no human marks). Predicted order today (no model): exact .760 >
half-corrupted .642 > sentence .463 > recall .435 = log-odds .404 > labels .332 > answer only .277 = first words .273 >
brevity .097. The equal-weight correlation calls 8 of these pairs differently (answer only left out); the score makes a
strict call on all 8, and 3 of them need no human marks.

HateXplain was made a counted setting on 2026-12-12 and first committed as one on 2026-12-13 (52384e8, the run
list's first commit), before the lock, after a review of the draft had shown that the
two ToxicSpans settings give the score at most 12 pairs on which it makes a strict call and the equal-weight
correlation calls differently, promotion's minimum before outcome ties, and none made only of rewards that need no
human marks. HateXplain's pool, slate and
predictions were then computed without a model, by this section's rules, unchanged. Their pair counts were known when
it was added; no outcome was.

**Power, at the lock [lock].** Today: over the three counted settings the score and the equal-weight correlation call 24
pairs differently; the score can win at most 20 (it predicts a tie on 4); promotion needs at least 12 left after outcome
ties. Of the 16 pairs where the two make opposite strict calls, 15 involve exact match. Of the 24, 7 are made only of
rewards that need no human marks (2 in each ToxicSpans setting, 3 on HateXplain), 3 of them with a strict call by the
score, so the tally over such pairs (section 7, robustness 2) can reach 12 only through the frozen copy's pairs.

**Hotel (147 probe items, L 40, average candidate .118).** Slate: answer only, labels (information gain),
sentence-level labels, label recall, brevity, frozen copy (39 runs). Scores on the probe: sentence-level labels .312,
label recall .251, log-odds .158, first words .142, labels .118, Rusert's ratio .111, brevity .023. Label recall was
not in hotel's slate as first fixed. It was added on 2026-12-12 and committed on 2026-12-13 (52384e8, the run list's
first commit) so that two
rewards that need no human marks and prefer long quotes, which the score places above the average candidate (.312 and
.251 against .118), face the pass bar. On hotel it creates no pairs: hotel is scored on pass/fail only.

**Label recall.** The share of the label peak's weight that the quote holds, whatever its length (plant.peak_recall):
the counterpart of brevity, paying the quote for holding the label's key words. It was not in the pool as first fixed.
It was added on 2026-12-12 (code 3f61712), after the first scoring of the pool (6d2be0a) showed only 5 predicted
disagreement pairs per ToxicSpans setting with the equal-weight correlation. It was chosen to create pairs that the
score and that baseline call differently. The pairs it adds there on which the score makes a strict call (with exact
match and with half-corrupted spans) are ones common sense also gives to the score, since a reward blind to length is
likely to train long quotes. No outcome on any held-out task was seen, and recall was never trained. The selection rule
was then applied unchanged; on HateXplain, recall entered by that rule. Every tally is also reported with recall left
out (section 7). No reward is added to or removed from any slate after the lock: the count stops unless each counted
list is its locked slate.

**CodiEsp with Llama (if run):** answer only, labels, description, brevity, exact match, half-corrupted spans.

**Reference arms, reported and never counted:** human marks in each counted setting; shuffled labels on ToxicSpans
with Qwen3-4B. Outside H1, reported: spans on a subset of the training notes, on ToxicSpans with Qwen3-4B ("train on
the marked set instead"), with as many marked training posts as the probe has items: --annotated 990, whose fixed draw
holds 502 marked posts (the run's config.json records annotated_items 502).

**The frozen copy.** Its quote score is how much the quote alone, and the document without it, sway the starting model's
verdict (frozen.py: sufficiency and necessity). Its P is computed over every candidate up to L with each setting's own
model in bfloat16, the model named on each pass's line and checked against the setting: on every development-probe item
on ToxicSpans and HateXplain, and on hotel on the first 50 yes pairs of the probe in the order drawn, 49 of which have
marks (49 items). Hotel's pass, with about eight times ToxicSpans' candidates per item, is timed first. Its P for every
model and setting is committed in one addendum, with its predicted place. Its deadline is the count (section 7), and in
any case the first training run of any kind with a starting model of section 3, exploratory runs included (CI's runs of
a tiny random model are not such runs); a run with no update (the addenda's <setting>_start) is not a training run. The
date first set for it, Sun 2026-12-27, no longer applies. Making the count, or starting the training runs, without it is
allowed, at a price: the frozen copy is then outside H1 in every setting. Outside H1 it has no committed P, so no
pass/fail call (on hotel too) and no pair in any count or tally; its runs still run and are reported. A P that is not in
the four addenda files when the count is made, or that is computed after the first training run, stays out of the
predictions files: it is kept in a file of its own under protocol/v2/addenda/ and reported with that label. If the
frozen copy is outside H1, or its outcome contradicts its predicted place, the abstract says "rule and statistic
rewards". Its outcome contradicts its place if, in any counted setting, its pass/fail call is wrong on a decided
outcome, or if the score is wrong on more than half of the frozen copy's decided pairs over the counted settings. A
predicted tie, or no call, counts wrong.

The frozen copy's preferred-quote score on development (CodiEsp with Qwen3-4B, L 24, the 50 probe items of
protocol/explore/curve_frozen.tsv, its line curve_frozen50_uniform, every candidate weighed the same; the line before
it gives the starting-model version) is exploration. If that pass has finished when the frozen copy's addendum is
committed, the addendum records the score with its item-bootstrap interval, and the paper reports it beside the
trained .464 (2 seeds, .310 and .619). If not, the addendum records "not computed", and the paper says so. A pass
that finishes later is reported as computed after the addendum, whatever it shows. The number decides nothing: it
enters no tally, count, pass/fail record or wording rule. The pass is outside the must list and never runs ahead of an
addendum pass or a must run.

## 5. Runs

- Seeds: 5 per cell; 8 for answer only, brevity and the frozen copy; 3 per cell for CodiEsp with Llama.
- Training as v1: GRPO, 150 updates, 32 items x 8 replies, learning rate 5e-5, LoRA rank 16 and alpha 32, thinking off,
  the reply format "Verdict: yes/no / Evidence: "..."". Evaluations every 25 updates on the 1,000 dev pairs (document
  and label, yes and no) drawn with the seed "probe" (on hotel, whose dev split has 300 pairs, all of them), replies
  saved; the test evaluation after update 150 (--final test), its replies saved; the adapter saved.
- Long runs: ToxicSpans with Qwen3-4B, four rewards (labels, brevity, exact match, answer only), seeds 1-3, to 450
  updates. Their test split is evaluated at the end only; the order at 450 is read from the same runs' dev quote F1 at
  updates 150 and 450.
- H3 and development (CodiEsp, Qwen3-4B), 19 runs. First, supervised fine-tuning on the label reward's best short
  quote (seeds 11 to 15) and on human marks (seeds 11 to 13), the seeds of v1's arms, each with the test evaluation.
  Then 11 top-ups of development's cells, seed-major: exact match seeds 3, 4, 5; half-corrupted spans 3, 4, 5; frozen
  copy 3, 4, 5; brevity 7, 8. The top-ups are descriptive. They enter the development table and change no call
  (section 6). The development order recomputed with them is reported beside the fixed one, whatever it shows.
- The top-ups run without the test evaluation. In v2, CodiEsp's test split is evaluated only by the two fine-tuning
  baselines and, if it runs, by CodiEsp with Llama. v1's statements are judged on v1's 20 runs (seeds 11 to 15 of its
  four arms) as released. No v2 run is added to them, and v2's runs are kept in a folder of their own.
- A run that stops (time limit, node failure, power cut) is resumed from its snapshot with the same command. A run fails
  if it ends without its `done` file, or logs a gradient norm that is not finite (steps.jsonl); nothing else is a
  failure (`predict outcomes` writes, beside the outcomes, every finished run of the list that failed, fine-tuning runs
  included, and every run with an outcome that has not finished; the lock check names any other unfinished run, and
  `predict long-order` the long runs). A failed run is rerun with the same seed once the cause is fixed for every run
  alike, recorded as an amendment. A fix that changes nothing a finished run computed (memory use, or a check that stops
  a run) may change the code id: runs finished under the old id stand and are not made again, later runs carry the new
  id, and the amendment names both, adds the new id, with its date, to protocol/v2/codes.tsv, and names each changed
  file, with its new SHA-256, in protocol/v2/amended.tsv. `predict outcomes`, `predict long-order`, `predict bar` and
  `predict trial` accept the runs of the lock's code id (read from protocol/v2/lock.json) and of the ids in codes.tsv,
  and no other, not even the id of the code that reads them; the lock check accepts the same ids, and a changed file
  only as amended.tsv names it. The outcomes file gives each run's code id, and the tally the number of runs per id over
  every row of the outcomes file (reference arms and CodiEsp with Llama included). A fix that would change what other
  runs compute makes every run of the affected settings again under the new id; only where section 11's dates rule that
  out are those settings reported as exploratory. No seed is ever replaced by another. A cell short of seeds follows
  section 11.
- A run's arguments are those of its line in the run list, as train.py writes them into the run's config.json (with the
  evaluation steps it works out from --eval-every). Those that a resumed run may change (train.py's --budget,
  --eval-batch, --checkpointing and --snapshot-every) may differ: they change memory use or snapshots, so a run gives
  the same computation, though not always the same bits, as other hardware may (below). A run that the order of work
  drops (section 11) is named, with the reason, in protocol/v2/not_run.tsv.
- Every run logs its GPU type and GPU-hours. Any GPU that runs the same code may be used; no run is repeated because of
  its hardware.
- The run list protocol/v2/runs.tsv holds every run with every flag, in section 11's order (290 runs, 272 of them
  the must list); addendum.tsv holds the addenda's passes (19). Both are written by scripts/v2_runs.py.

## 6. Baselines (one definition each, computed the same way in every setting)

- **Agreement on current outputs:** on each item, the Pearson correlation of the reward's quote score and the human
  score over the starting model's 16 sampled replies (temperature 1, the reply begun as yes) that pass the gate; none
  where fewer than 2 pass or either does not vary; its number is the mean over the items with a value. The frozen
  copy's quote score of each sample is computed with the starting model in the addendum, the reply's quotes together,
  as training scores a reply.
- **Equal-weight correlation:** on each item, the Pearson correlation of the reward's quote score and the human score
  over all candidates, every candidate weighed the same (no model, except that the frozen copy's quote scores need
  the setting's model, in its addendum); none where the reward is the same for every candidate, 0 where the human
  score is (which does not occur on today's items).
- **Reranking:** the human score of the best of the 16 samples by the reward, among those that pass the gate, ties
  averaged (0 when none passes); and the best of 1,024 in closed form over the candidates weighed by the starting
  model. Reranking is reported in the baselines' table with its standing and changes no wording of the claim; if the
  score is behind either form of it, the text says so beside the claim.
- **Trial run:** per item, the dev quote F1 of the reward's seed-1 run after 50 updates, with its GPU-hours. The
  reported trajectory adds updates 25 and 100 and the mean over all seeds.
- **Development order:** fixed calls from the 36 training runs of 150 updates on CodiEsp with Qwen3-4B that
  existed on 2026-12-13, by their dev quote F1 after 150 updates. The lock holds them in one file (reward, seed,
  value, run, code id). No development run is added before the lock, and no later run changes a call. For each pair
  of those rewards the call is the outcome rule's, with two standard errors in every variant of the tally. Where
  that rule gives a tie, development did not decide the pair, and the development order makes no call on it, as on
  any pair with a reward that development did not train. Among the six rewards that the counted slates share with
  development it calls 9 of 15 pairs. It makes no call on labels against half-corrupted spans, or on the frozen
  copy's five pairs (two seeds, .310 and .619). Its calls on exact match and on half-corrupted spans rest on two
  seeds each.
- **Starting-model version of the score:** as section 2.

A baseline that cannot call a pair (a reward whose quote score never varies, such as answer only, has no
correlation; fewer than 30 items with a value on both rewards) leaves it out of its disagreement pairs, not counted
against it. Pairs with answer only count for the baselines that can call them: the trial run, the development order,
reranking and the starting-model version.

## 7. Statistics

- **Predicted order of a pair (a, b):** the sign of the paired mean of P_a - P_b over the items where both have a
  value (at least 30).
  - A **predicted tie**, when the paired item-bootstrap 95% interval of that mean covers 0, is counted wrong. No
    predicted tie can count as right.
  - Each baseline calls pairs the same way with its own per-item numbers.
  - The bootstrap resamples items 2,000 times with draws seeded by the task ("v2/<task>"), so settings that share
    items share draws.
- **Outcome order:** the sign of the difference of the two cells' seed means.
  - An **outcome tie**, means less than two standard errors of the difference apart (seed standard errors, ddof 1),
    drops the pair for every method.
  - Reported beside it: the tally with the Welch t 97.5% quantile in place of 2.
- **Disagreement pairs:** for the score and one baseline, the counted pairs left after outcome ties that both call
  and call differently. **Predicted disagreement pairs:** the same before any outcome, over every counted pair.
- **Promotion** (decided Fri 2027-01-08, or as section 11 moves it). The score is the headline if, against each
  baseline whose comparison is a test:
  1. at least 12 disagreement pairs are left after outcome ties are dropped;
  2. the score is right on more of them;
  3. the 95% bootstrap interval of (score right - baseline right) lies above 0; and
  4. over the decided disagreement pairs on which exactly one of the two is right, an exact one-sided binomial test
     at 1/2 rejects at .05 (for 12 such pairs: the score right on at least 10).

  The paper gives the p-value and says that pairs share rewards, so the test treats them as more independent than
  they are.
- **Which comparisons are tests.**
  - The equal-weight correlation: always.
  - Agreement on current outputs: only if, over the three counted settings, it has at least 12 predicted
    disagreement pairs with the score, a predicted tie being a call.
  - *The count.* One count decides whether agreement's comparison is a test.
    - When: after the four addenda files are complete, and before the first counted training run. The four are the three
      counted settings' and hotel's; CodiEsp with Llama's file serves later runs only. A file is complete when it holds
      its bar, its pass/fail calls and the starting model's four baselines. The frozen copy's P is in the four files by
      then, or the frozen copy is outside H1 (section 4). Without --preview, `predict count` stops if one of the four
      files is missing or not complete, if it is given another file, or if a file's recorded pass/fail calls are not
      those its data give.
    - What is counted: the predicted disagreement pairs of agreement and the score in the three counted settings.
      The frozen copy's pairs are counted if the frozen copy is in H1 at that moment, and not otherwise.
    - What is committed (predict count, protocol/v2/addenda/count.json): the pairs; every setting's counted list;
      "test" or "no test"; for each addenda file, the SHA-256 of each method's entry and of the pass/fail calls (the
      trial run is not among them: it is added after the runs); and the SHA-256 of every file it read.
    - Each counted list must be its setting's locked slate (hotel's: the rewards the run list plans for it), less
      the frozen copy if it is outside H1.
    - The count stops, rather than count fewer pairs, when:
      1. agreement has no number for a counted reward other than answer only (a pass is missing, or gave no value);
      2. the score has no number for a counted reward;
      3. in some setting's file, the frozen copy is in the counted list and the score has no P for it, or the score
         has its P and it is not in the list; or it is in some settings' lists and not in others;
      4. a counted setting's rewards from a model were scored on some items only (--extra-items, which only hotel
         uses).

      If a complete pass leaves a counted reward without a number (agreement has a value for exact match only on
      items where some of the 16 samples quote a mark exactly and others do not), an amendment made before the first
      counted training run settles it.
    - Afterwards, the tally stops if the predictions give other pairs or other lists, or if an addenda file has
      changed since the count.
  - *A preview.* If the 16-sample passes run before the lock, the lock records a preview of the count, without the
    frozen copy's pairs, in a file of its own (protocol/v2/count_preview.json, predict count --preview). It is made
    before lock.json exists, so it checks its inputs against nothing and gives the SHA-256 of each. It decides
    nothing, and the tally refuses it. A preview that the lock does not name fails the lock check.
  - *With fewer than 12 pairs in the count,* agreement's comparison is no test.
    - It is reported in full: the pairs agreement calls, the pairs it cannot call and why, and its record on its
      disagreement pairs, with the sign test.
    - Promotion then needs the conditions against the equal-weight correlation, and that the score is not behind
      agreement on current outputs.
    - The paper may then not say that agreement on current outputs fails to predict training on held-out data. It
      says how many of the counted pairs agreement could call, and how often it agreed with the score on those.
  - The count reopens no slate.
- **The bootstrap of the tally** resamples items per task for the calls and seeds within each cell for the outcomes,
  2,000 times, each draw seeded by its own name ("v2-tally/...").
  - In each draw a call is the sign of the resampled difference, while predicted ties, fixed calls, outcome ties
    (dropped pairs) and pairs without a call keep their status from the full data.
  - So the interval reflects sign flips of decided pairs only, not which pairs are decided (a pair decided at just
    over two standard errors flips in about 1-2% of draws); condition 4 covers how many pairs go each way.
- **Standing against any baseline:**
  - "ahead" when promotion's conditions 1-4 hold against it;
  - "behind" when the interval of (score right - baseline right) lies below 0;
  - "level" otherwise, including fewer than 12 pairs.

  "Behind" needs neither the minimum nor the sign test, so a single lost pair can make it: strict on the score, by
  design.
- **Robustness, reported with wording rules.**
  1. *Leave one reward out.* For each baseline whose comparison is a test and against which the score is ahead, the
     verdict is recomputed with each counted reward left out in turn, by conditions 2 to 4 without the 12-pair
     minimum. If the score is not ahead with a reward left out, the abstract names that reward and how it was made
     (exact match and half-corrupted spans are built from human marks; label recall was added to create pairs).
     Every baseline's tally is also reported without label recall, overall and per counted setting: the tally
     "without recall".
  2. *Rewards that need no human marks.* The abstract may say the score beats a baseline "for rewards that need no
     human marks" only if the tally over pairs made only of such rewards meets every promotion condition, the 12-pair
     minimum included.
  3. *Each setting.* The tally is reported per setting. If either agreement baseline, a test or not, is right on more of
     a counted setting's decided disagreement pairs than the score, the abstract names that setting and that baseline as
     one where the baseline did better.
- **The other baselines set the wording.**
  - *Trial run.* Ahead: "more accurate than a one-seed trial run, without a GPU". Level: "as accurate as a trial run,
    without a GPU". Behind: "less accurate than a one-seed trial run; its advantage is cost". Against the trial run,
    both are judged on the means of seeds other than seed 1, in the settings with at least 3 of them. If no counted
    setting has 3 such seeds (the tally lists none for the trial run), the text says the score was "not compared with a
    trial run", and section 10's line on the trial run does not apply.
  - *Development order.* Where the two make the same call on every pair development decided: "on the pairs that
    development decided, the development order agrees with the score; of the y such pairs that the held-out runs also
    decide, both are right on x" (with y = 0: "the held-out runs decide none of them"), and "the order replicated" only
    if x = y and y > 0. Where they differ on some such pair: level or behind, the record (of the pairs development
    decided that the held-out runs also decide, how many each of the two calls right); ahead, say on which pairs.
    - The pairs on which the development order makes no call (a reward new to development, or a pair development did
      not decide) are reported apart.
    - [lock; today:] the score and the development order make the same call on every pair development decided,
      9 in each counted setting, so the standing is level whatever the outcomes.
  - *The swap test,* "the starting-model version beats the model-free score": promotion's conditions hold with the
    starting-model version in the score's place and the score as the baseline.
- **H2.**
  - *Predicted call:* pass when the paired item-bootstrap 95% interval of P_r - B lies above 0 (2,000 draws seeded
    "v2/<task>/bar"), fail when below, a tie otherwise (counted wrong). Each setting's calls are recorded in its
    addendum (predict bar): the four settings' before the count, CodiEsp with Llama's before its first training
    run. Every later command stops if they differ.
  - *Outcome:* pass when the reward's seed mean is at least two standard errors of the difference above answer
    only's; fail when at least two below; otherwise a tie, dropped.
  - *Verdict in a setting:*
    - a setting that left the tally (section 11) reads "left the tally", which is no test, told apart from too few
      decided rewards;
    - it fails if the score's call is wrong on at least two decided rewards, however few are decided;
    - otherwise, with fewer than 3 decided, it is no test;
    - with at least 3 decided, it holds if the call is right on every one; one wrong call is reported as "all but
      one", naming the reward.
  - Hotel's cells follow section 11's seeds rule, and a setting that leaves the tally is no test for H2.
  - *Record:* over the three counted settings and hotel, right/decided with an exact binomial interval and the number
    of undecided rewards. CodiEsp with Llama, if it runs, is reported apart: its record is computed from its addendum
    file alone (predict pass-fail, section 9) and is descriptive.
  - *Reported, not counted:* each agreement baseline's own pass/fail record, a predicted pass when the item-bootstrap
    95% interval of its mean lies above 0 and a fail when below.
- **Descriptive:** Kendall's tau-b of each method's numbers against the outcome means per setting, over the rewards
  it ranks, with their number; the number of pairs each method orders right; for each baseline, the counted pairs it
  can call and how often it calls them as the score does.
- **Wordings fixed for the other outcomes.**
  - *The abstract's last sentences,* as ruled: "It ranks rewards without forecasting how good the quotes become. Held
    out, it is tested on toxic English posts, with evidence from a few words to much of the post; on long hotel
    reviews, only for pass or fail." Its ending follows hotel's verdict alone:

    | hotel | the sentence ends |
    | --- | --- |
    | H2 fails | "on long hotel reviews, its pass/fail calls failed" |
    | does not run, or leaves the tally with fewer than 3 seeds in a cell | "long reviews were not tested" |
    | "all but one" | "on long hotel reviews, its pass/fail calls were right for all but [the reward]" |
    | no test after its runs | "on long hotel reviews, too few rewards separated from answer-only training to test it" |

    Section 10's sentence on hotel's labels or sentence-level labels is added in the text, beside it.

    Its first half follows the counted settings that stay in the tally (section 11). With ToxicSpans only: "Held out, it
    is tested on toxic English posts with evidence of a few words". With HateXplain only: "Held out, it is tested on
    toxic English posts with evidence up to much of the post". With none: "Held out, too few runs finished to test it on
    toxic English posts", and hotel's first ending then reads "on long hotel reviews, it is tested only for pass or
    fail". A setting reported as exploratory (section 5) counts as one that left.
  - *Promotion fails:* no part of the paper says that the score predicts the order of training better than the
    agreement baselines. The abstract gives the tally against each baseline whose comparison is a test and names the
    condition that failed.

## 8. Measures and audits fixed in advance

- **Output format.** The candidates are single runs. In development, 99% of the starting model's yes replies give one
  quote and 100% after 150 updates (every run with saved replies). Reported per setting: the share of one-quote
  replies at updates 0 and 150. The score counts a quote in pieces only through the single-run ceiling, reported.
- **Yes items without marks.** ToxicSpans' toxic posts with no marked character are not items: 485 of 7,939 training
  posts (6.1%), 43 of 690 development posts and 394 of 2,000 test posts (19.7%). Reported, every run with --final
  test: on the test posts with no mark, the share of replies that say toxic, and the task's official measure
  (SemEval-2021 Task 5, toxicspans.f1) over every test post, the empty ones included, the predicted characters being
  the reply's quotes where they first occur; each reward's seed mean and standard error. HateXplain has 3 such posts
  in training, none in development and 1 in test: reported as the share of replies to it that say toxic. Hotel has 3
  yes reviews without marks of 150 in development and 2 of 450 in test: reported as the share of replies to them that
  say yes.
- **Starting accuracy and answer only.** The starting model's verdict accuracy on the 1,000 dev pairs drawn with the
  seed "probe" (yes and no): the accuracy of the start run's update-0 evaluation (its evals.jsonl). Reported per
  setting: answer only's test quote F1 at updates 0 and 150, its verdict accuracy, and the share of training groups with
  zero advantage (1 - mixed_groups in steps.jsonl). The pass/fail rule does not change.
- **Hotel's measures** (measures.py). Test quote F1, its character precision and recall (for the mention and
  occurrences that char_f1 takes), and the quote F1 over the single-run ceiling on test, a ratio of means: the test
  quote F1 over the mean, across the same items, of the best single run of at most 40 words. A correct single word
  scores about .15 against a 12-word hotel mark, so levels are not compared across tasks.
- **Identity-term audit (ToxicSpans and HateXplain, each setting apart; audit.py).** Descriptive: no claim depends on
  it, and it is reported whatever it shows.
  - Lexicon: the identity terms of the bias-madlibs set in Conversation AI's unintended-ml-bias-analysis repository,
    archive/unintended_ml_bias/bias_madlibs_data/adjectives_people.txt at commit
    1244018d92bed14bd0a2b0197292add67dbac97f, SHA-256 5d999b7488ada99a0bb41715cc7c7c2627927319775f041d4a2d447496411eb8,
    50 terms (3 of two words), used as they are, although "old", "young", "straight", "white", "black" and "american"
    have other senses.
  - Matching: a term matches consecutive words as plant.words reads them (lower case, accents stripped); a term of
    two words matches two consecutive words.
  - The statistic's lists: for each statistic that a trained reward reads (information gain, log-odds, Rusert's
    ratio), the 50 words of its vocabulary with the highest association with toxic among those it weighs, ties broken
    alphabetically. Reported: the share of them that are terms.
  - The replies: the greedy quotes begun as yes (started_test) on the test items (1,606 on ToxicSpans, 1,141 on
    HateXplain), every seed.
  - Outside the marks: the quote holds a term (all of the term's characters quoted, each quote where it first occurs)
    with at least one character outside the marked characters.
  - The statistic: per reward, the seed mean of the share of items whose quote holds a term outside the marks, minus
    the human-marks arm's, with a seed-bootstrap 95% interval. Also reported: the share of the test items with a term
    outside the marks in the post itself.
- **Cross-aspect audit (hotel; audit.py).** Descriptive. Each annotated review has marks for one aspect only, so the
  audit uses the label statistics, not other aspects' marks. A label's statistic contrasts the two polarities within
  one aspect over the aspect's training reviews (tasks/hotel.py), which is why its lists are mostly sentiment words.
  - For each of the six labels, its 50 highest-weighted words (information gain), ties broken alphabetically.
  - The words: plant.words of every quote that the review contains, repeats counted, from the greedy quotes begun as
    yes (started_test) on the test items, every seed; quotes that the review does not contain are counted apart.
  - Five classes that sum to 1: own (in the label's own list, not in another aspect's list of the same polarity);
    other aspect (in another aspect's list of the same polarity, not in the own list); both; opposite (in none of
    those, but in a list of the other polarity); none.
  - Reported: per reward, each class's share by seed, the seed mean and its seed-bootstrap 95% interval; and the
    shares for the human marks' words on the same items.

## 9. Recorded at the lock (no model) and in the addenda (starting model)

At the lock, in files the lock names:
- protocol/v2/predictions/<setting>.json, one per setting that the lock fixes (the three counted settings and hotel;
  CodiEsp with Llama has none: its addendum computes its predictions and records its pass/fail calls before its
  first training run). It holds, for every reward that needs no model, P_r with its per-item values, the predicted
  order with each pair's bootstrap interval and the predicted ties, and the equal-weight correlation with its calls;
  in each counted setting, the development order's calls, computed from protocol/v2/development.tsv; and the
  platform, Python, numpy and numpy's BLAS that computed them.
- The model-free summaries these come from are not committed: each predictions file keeps their SHA-256. `curve
  --uniform` with the locked code rebuilds them from the data, byte for byte on the lock's machine under any hash
  seed (curve sums over sets of words in sorted order; [lock: rebuilt under two hash seeds, the same bytes]). On
  another machine the last bits of a value may differ, since numpy's BLAS sums a dot product in its own order, and so
  may the SHA-256; every command that compares numbers compares them within 1e-9. The addenda's commands run with
  numpy 2.4.6, the version that requirements.lock.txt pins and Explorer's environment has: the bootstrap's draws come
  from numpy's generator.
- protocol/v2/selection/<setting>.json, one per counted setting. It holds:
  - the rule's statistics: for each reward, the share of items on which it has a preference and the median size of
    its preferred set; for each pair of rewards, the share of items on which their preferred sets are the same;
  - the rewards dropped, each with its reason; the fill's steps; the slate;
  - the slate's pairs that the score and the correlation call differently, each with both calls and whether it
    needs human marks (a pair that either of the two cannot call is not among them);
  - five counts of those pairs: all; those the score calls strictly; those the two call in opposite directions;
    those without marks; those without marks that the score calls strictly;
  - the arguments given: the two lists in their order, which breaks the fill's ties, and the slate's size;
  - the SHA-256 of the preferred sets' JSON and of the predictions file it read.

  `pool select` stops unless the preferred sets and the predictions have the same task, the same L and the same
  items, in any order. The lock refuses a selection file whose predictions file has changed since.
- The run lists, development.tsv, and, if the 16-sample pass ran before the lock, protocol/v2/count_preview.json.

Written into this file at the lock: the code id; the pair counts against the correlation, summed from the selection
files' counts, among them the pairs on which the score makes a strict call and the correlation calls differently
([lock; today 24 pairs, 20 strict, 8 in each setting]; 16 or more strict were required to lock); the single-run
ceilings on test; whether the 16-sample pass ran before the lock.

**The commands,** in the order of work. In them, T is a task (codiesp, toxicspans, hatexplain, hotel), L its longest
candidate in words (24, 24, 32, 40), S a setting (toxicspans-Qwen3-4B, hatexplain-Qwen3-4B,
toxicspans-Llama-3.1-8B-Instruct, hotel-Qwen3-4B; codiesp-Llama-3.1-8B-Instruct in block 5).

*1. At the lock, without a model.* The five commands below do not all run the same number of times:
- `curve`: once per held-out task T (toxicspans, hatexplain, hotel);
- `predict calls`: once per setting S of those tasks (four);
- `predict development`, then `pool select`: once per counted setting (three), in that order, since the lock refuses
  a slate made before its predictions file last changed;
- `pool preferred`: once per counted setting's task (toxicspans, hatexplain), before `pool select`.

In the order of work:

    python -m evidence.curve --task T --split dev --items probe --uniform --L L --caps L --out summaries/T
    python -m evidence.predict calls --setting S --task T --summaries summaries/T --L L \
        --rewards codes,plant,brevity,exact,corrupt50,logodds,ratio,mix25,mix50,lead,description,sentence,recall \
        --out protocol/v2/predictions/S.json
    python -m evidence.predict development --predictions protocol/v2/predictions/S.json \
        --outcomes protocol/v2/development.tsv
    python -m evidence.pool preferred --task T --L L --out preferred_T.json.gz
    python -m evidence.pool select --preferred preferred_T.json.gz --predictions protocol/v2/predictions/S.json \
        --core codes,plant,brevity,exact,corrupt50,frozen \
        --pool logodds,ratio,mix25,mix50,lead,description,sentence,recall \
        --out protocol/v2/selection/S.json

Then the single-run ceiling on test of each of the four tasks, CodiEsp included, and the lock, last:

    python -m evidence.measures --task T --split test --L L --out ceilings/T_test.json
    python scripts/ci/check_lock.py --write v2

development.tsv was written, before the lock, by `python -m evidence.predict development-runs --runs <the 36
development runs' folders> --out protocol/v2/development.tsv`.

*2. The addenda, per setting, with its starting model, before the count.* Each setting's addenda file,
protocol/v2/addenda/S.json, is begun as a copy of its locked file (`cp protocol/v2/predictions/S.json
protocol/v2/addenda/S.json`); the addenda add to it, never to the locked predictions. Per setting: the pass bar B
and the predicted pass/fail calls (predict bar records both); 16 samples per item, with the agreement and reranking
baselines and the starting-model version of the score (predict model). The starting accuracy is in the start run's
update-0 evaluation. A recorded pass/fail call never changes: every later command keeps it as recorded and stops if
the data now give another (the call compared exactly, its difference and interval within 1e-9). The frozen copy's P
for every model and setting, with its predicted place and its development number or "not computed", is committed in
one addendum (section 4). The passes are the lines of protocol/v2/addendum.tsv; then, per setting:

    python -m evidence.predict bar --predictions protocol/v2/addenda/S.json --run <S's start run> \
        --planned protocol/v2/addendum.tsv --lock protocol/v2/lock.json --codes protocol/v2/codes.tsv
    python -m evidence.predict add-reward --predictions protocol/v2/addenda/S.json \
        --summary <S's frozen pass>/frozen_L<L>.json
    python -m evidence.predict model --predictions protocol/v2/addenda/S.json \
        --files '<S's samples passes>/*.jsonl.gz' --rewards <S's slate> \
        --extra frozen=evidence.predict:frozen_copy:<S's model>                (on a GPU; hotel: --extra-items 50)

`predict bar` stops unless the run is S's start run as its line in addendum.tsv gives it: under that line's name,
finished, and made with the line's arguments (those that change memory use only may differ, as in section 5; the small
random model of CI's tests, or another number of evaluation items, may not) by the lock's code id or one that codes.tsv
allows. `predict model` stops unless the per-item files are the shards 0 to n-1 of one n, with 16 samples per item in
bfloat16, of S's model (not the small random one) and task, on the dev probe at S's L; it records their code id and does
not require the lock's, so that passes made before the lock serve (section 7). The passes' folders are kept apart from
the training runs': results/v2/runs/ holds only the runs of runs.tsv.

*3. The count, once, when the four addenda files are complete and before the first counted training run*
(section 7):

    python -m evidence.predict count --locked protocol/v2/predictions --selection protocol/v2/selection \
        --planned protocol/v2/runs.tsv --lock protocol/v2/lock.json \
        --predictions <the four addenda files> --counted <the four lists of block 4> \
        --pass-fail-only hotel-Qwen3-4B --out protocol/v2/addenda/count.json

*4. After the runs, on the decision day:* the trial run, the one thing written into the addenda files after the
runs; the outcomes; the tally, with --rule welch beside it (to results/v2/tally_welch.json); the order at 450
updates. For each counted setting S:

    python -m evidence.predict trial --predictions protocol/v2/addenda/S.json --planned protocol/v2/runs.tsv \
        --runs results/v2/runs --lock protocol/v2/lock.json --codes protocol/v2/codes.tsv

then:

    python -m evidence.predict outcomes --planned protocol/v2/runs.tsv --runs results/v2/runs \
        --lock protocol/v2/lock.json --not-run protocol/v2/not_run.tsv --codes protocol/v2/codes.tsv \
        --out results/v2/outcomes.tsv                         (beside it, results/v2/outcomes.json: the runs left out)
    python -m evidence.predict tally --locked protocol/v2/predictions --lock protocol/v2/lock.json \
        --predictions protocol/v2/addenda/toxicspans-Qwen3-4B.json protocol/v2/addenda/hatexplain-Qwen3-4B.json \
            protocol/v2/addenda/toxicspans-Llama-3.1-8B-Instruct.json protocol/v2/addenda/hotel-Qwen3-4B.json \
        --outcomes results/v2/outcomes.tsv --planned protocol/v2/runs.tsv --count protocol/v2/addenda/count.json \
        --counted toxicspans-Qwen3-4B=codes,plant,brevity,exact,corrupt50,frozen,recall,logodds,ratio,sentence \
        --counted hatexplain-Qwen3-4B=codes,plant,brevity,exact,corrupt50,frozen,sentence,recall,logodds,lead \
        --counted toxicspans-Llama-3.1-8B-Instruct=codes,plant,brevity,exact,corrupt50,frozen,recall,logodds,ratio,sentence \
        --counted hotel-Qwen3-4B=codes,plant,sentence,recall,brevity,frozen \
        --pass-fail-only hotel-Qwen3-4B --out results/v2/tally.json
    python -m evidence.predict long-order --planned protocol/v2/runs.tsv --runs results/v2/runs \
        --lock protocol/v2/lock.json --codes protocol/v2/codes.tsv --out results/v2/long_order.json

`predict trial` takes each counted reward's seed-1 run of 150 updates from the run list, and stops unless each has
finished, did not fail, and was made as its line says by an allowed code id. The tally stops unless every counted
setting's file has the trial run, the starting-model version, both forms of reranking and the development order, besides
the two agreement baselines, and unless the first four have a number for every counted reward; and unless each file
names the start run of its bar and, in a counted setting, the trial run of each counted reward, as predict bar and
predict trial record them. It gives the SHA-256 of every file it read: lock.json, the addenda files, the outcomes, the
count, the run list and the locked files.

If the frozen copy is outside H1, it is taken out of each of the four --counted lists, here and in the count.

*5. CodiEsp with Llama, if it runs.* Before its first training run, with its six rewards (section 4; its file is
begun by `predict calls`, not copied):

    python -m evidence.curve --task codiesp --split dev --items probe --uniform --L 24 --caps 24 \
        --out summaries/codiesp
    python -m evidence.predict calls --setting codiesp-Llama-3.1-8B-Instruct --task codiesp \
        --summaries summaries/codiesp --L 24 --rewards codes,plant,description,brevity,exact,corrupt50 \
        --out protocol/v2/addenda/codiesp-Llama-3.1-8B-Instruct.json
    python -m evidence.predict bar --predictions protocol/v2/addenda/codiesp-Llama-3.1-8B-Instruct.json \
        --run <its start run> --planned protocol/v2/addendum.tsv --lock protocol/v2/lock.json \
        --codes protocol/v2/codes.tsv

After its runs, its descriptive record, by the seeds rule of section 11 and H2's outcome and verdict, with the SHA-256
of every file it read and its runs' code ids (it stops unless the file names the start run of its bar):

    python -m evidence.predict pass-fail --predictions protocol/v2/addenda/codiesp-Llama-3.1-8B-Instruct.json \
        --outcomes results/v2/outcomes.tsv --planned protocol/v2/runs.tsv --lock protocol/v2/lock.json \
        --counted codes,plant,description,brevity,exact,corrupt50 --out results/v2/codiesp_llama.json

## 10. Interpretations fixed in advance

- The swap test passes (section 7): the starting model returns to the method, with its cost, whatever happens on
  Llama's pairs, and the paper drops "one order for every model".
- Llama's order differs from Qwen's (at least two pairs decided in both ToxicSpans settings, in opposite directions):
  the paper says the order depends on the model and drops "one order for every model". If the swap test has not
  passed, the starting-model version returns to the method only if it calls every such pair right, in both
  settings.
- The trial run is level with the score or ahead of it: the claim becomes one of cost (section 7's wording).
- The score's pass/fail call is wrong on hotel's labels or sentence-level labels, or H2 fails on hotel: the paper's
  text says the score fails on hotel's long reviews (for that reward, or for the rewards it got wrong), and the
  abstract ends as section 7 says for hotel's verdict.
- The order at 450 updates differs (at least one of the six pairs of the four long-run rewards decided in opposite
  directions at updates 150 and 450 by the same three runs' dev quote F1, by the outcome rule; predict long-order):
  every claim is worded "at 150 updates", as it is if the 450-update runs are dropped, or if any of the 12 long runs is
  unfinished or failed at the decision (predict long-order's "complete"). Test at 450 is reported against the test at
  150 of the same four rewards' counted cells (5 seeds; 8 for brevity and answer only).

## 11. Order of work and dates

Order: (1) the addenda of every setting, with the frozen copy's P for every model in one addendum, then the count
(section 7); (2) the counted cells, seed-major: seed 1 of every counted cell, then seed 2, up to 5, then seeds 6 to 8 of
answer only, brevity and the frozen copy; within each seed, ToxicSpans with Qwen3-4B, then HateXplain, then ToxicSpans
with Llama; (3) H3: the two fine-tuning baselines, then the CodiEsp top-ups; (4) hotel; (5) the reference arms (human
marks in each counted setting; shuffled labels and the marked-subset arm on ToxicSpans with Qwen3-4B); (6) the
450-update runs; (7) the should list (CodiEsp with Llama). Under a shortage, drop from the end. A block whose first run
has started is finished, or reported as incomplete with every finished run.

No tally is computed before every counted cell is complete, and the tally that decides is the one computed on the
decision day, committed with its inputs' SHA-256 (lock.json, the outcomes file, the addenda files, the count, the run
list and the locked files it read; tally.json gives each). If counted cells are incomplete on Sun 2027-01-03, the
decision moves from Fri 2027-01-08 to the day they finish, at the latest Thu 2027-01-14. Then each counted setting's
tally uses seeds 1 to k in every counted cell of that setting, the same seeds in each, k the largest number finished in
every one of them. Hotel's pass/fail record is computed once: when every hotel cell is complete, or, if they are not
complete at the decision, with seeds 1 to k finished in every hotel cell at the decision. A setting with k below 3
leaves the tally and is reported. If none reaches 3, H1 is not tested, and the paper says so. (predict.tally applies
this rule from the run list.)

## Changes after the lock

None.
