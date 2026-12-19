# The development pilot's forecasts, written before its runs (exploratory)

The pilot (CodiEsp, level k = 16, plain SGD at rate 1.01188 unclipped, G = 8; seeds 1 to 3 at N = 64 and 256, and one run at
G = 2) was submitted at 15:20 EST on 2026-12-15. When each entry below was written, no run of it had started or no output had been opened, as
the entry says. Nothing here is a confirmatory test; it checks the method before the lock.

## N = 256 (written Tue 2026-12-15 16:13 EST; every pilot job pending, no output folder exists)
From the replay of dev_meas_n256 with every candidate quote scored at updates 16, 32 and 64 (file's SHA-256 starts 6735c70cf5c2bef3).

| Forecast | Updates to the median prompt's crossing | Over the eight jackknife replicates |
|---|---|---|
| The push growing, each prompt at its own speed (absolute_feedback; the one the call reads if when_rule holds) | 18.9 | not computed |
| The push growing, one speed for all (absolute_feedback_shared) | 15.3 | not computed |
| Frozen, each prompt (absolute_margin) | 35.3 | 29.2 to 37.4 |
| Frozen, one speed for all | 45.2 | 39.8 to 54.1 |

- when_rule at this N: every replicate within 1.25 of 35.3 (the farthest 1.21), so the first row stands here; N = 64 and 1024
  are still to be read.
- Read as on time: the seed-median take-off within 1.5-fold of 18.9, that is 12.6 to 28.4 updates.
- The frozen row is on record too: a take-off near 35 would say that the push does not grow as assumed.
- 15.0% of the prompts have a replayed speed that is not positive: the frozen forecast says they never cross.
- The class log-odds' speed is .248 nats per update against .415 to first order: the drag takes 40% by update 64. An earlier
  replay that scored few candidates read .351 and 15%; it was wrong, since most of what becomes likely was not among them.
- The check that the candidates scored are enough: at update 48, 13.30 and 13.60 nats over the scored set against 13.37 and
  13.69 over all, on 32 prompts.
- Correction to the drag line above (added 16:14 EST, the same day; no forecast changes): the 40% is not the batch noise's. The replay of the
  cell's mean gradient, with no noise, loses the same share (40.0% against 40.2%): the path itself bends. The mean change runs
  ahead of first order at first (by 27% at update 32), reaches 15.3 nats at update 40, and then stays near 16. So noise
  costs almost nothing at N = 256, and a take-off much past update 40 would rest on an extrapolation the path does not support.

## N = 64, and which forecast the call reads (written Tue 2026-12-15 17:43 EST; every pilot job pending, no output folder exists)
From the replays of dev_meas_n64 (256 updates, four replays of 64; SGD file c81912cc860553f5, AdamW file c2e21d08b8a78521).

| Forecast, plain SGD | N = 64 | N = 256 (from above) |
|---|---|---|
| Frozen, each prompt; its jackknife replicates | 23.8; 24.1 to 72.4 | 35.3; 29.2 to 37.4 |
| Push growing, each prompt (absolute_feedback) | 9.7 | 18.9 |
| **Push growing, one speed for all (absolute_feedback_shared): the one the call reads** | **22.3** | **15.3** |
| Frozen, one speed for all; its replicates | 85.9; 66.8 to 91.2 | 45.2; 39.8 to 54.1 |

- when_rule, written before any replay was read: at N = 64 a replicate lies 3.0-fold from the frozen point, beyond 1.25, so
  every N reads the shared speed. N = 1024 cannot change that. The N = 256 entry's first row therefore no longer stands as the
  call's; its second row does.
- Read as on time, SGD's seed-median take-off: at N = 64, 14.9 to 33.5 updates; at N = 256, 10.2 to 23.0.
- Also on record, with no say: the forecast says N = 64 takes off 1.46 times later than N = 256.
- AdamW, reported, not judged: frozen on the margin at N = 64, 130.0 updates (replicates 122.4 to 170.5).
- Why N = 64 is unstable: the mean path under SGD rises by 8.9 nats in its first 8 updates, reaches 14.1 at update 32 and then falls
  back to 9.7 to 11.8. A prompt's first crossing on so uneven a path depends on the order of a few noisy steps.

## AdamW at N = 256, and SGD with dropout on the advantages (written Tue 2026-12-15 18:13 EST; every pilot job pending)
From the replays of dev_meas_n256 (AdamW, file 8627ddd68872689d) and dev_meas_n256_dither (SGD, file e21a7c6c479166ce).
- AdamW, reported, not judged: frozen on the margin, 54.8 updates (replicates 48.7 to 64.1). With 130.0 at N = 64, the forecast ratio is
  2.37; the clock's curve at the measured noise says 1.99, a count of rewarded replies 4.
- SGD at N = 256 with three quarters of the advantages dropped, shared speed, push growing: 20.3 updates against 15.3 without. The
  pilot has no such run.

## AdamW with the push growing (written Tue 2026-12-15 20:07 EST; exploratory; the pilot has no AdamW run)
Until now AdamW was forecast at its frozen speed, on the argument that its division by the gradient's size removes the push's growth.
At the measured noise scale (b = 17,878 replies, b/N about 70 at N = 256) that is wrong: the size it divides by is nearly all
noise, which the push does not move, so the step still grows with the push. With R the push over its start's, a step goes as
R·sqrt((1 + N/b)/(1 + R²N/b)); nothing is fitted. One speed for all prompts, as when_rule's test says here too (at N = 64 a
replicate lies 1.31-fold from the point, beyond 1.25):

| AdamW at 5e-5, clip 1 | Frozen, each prompt (above) | Growing, each prompt | **Growing, one speed for all** |
|---|---|---|---|
| N = 64 | 130.0 | 69.6 | **41.9** |
| N = 256 | 54.8 | 30.1 | **25.7** |
| N = 256, three quarters of the advantages dropped | 74.8 | 41.8 | **29.6** |

Also the SGD run with the clip that binds (N = 64, rate 2.02376, clip .11246): frozen, one speed, 86.1; growing 25.9.
- Correction (Tue 2026-12-15 20:08 EST): the heading above and this file's first paragraph are wrong about the pilot's runs. It also holds AdamW at 5e-5,
  clip 1, seeds 1 to 3 at N = 64 and at N = 256. All of its jobs were still pending when this section was written, so its
  forecasts stand before those runs too. Read at a 2-fold mark: on time is 21.0 to 83.8 updates at N = 64 and 12.9 to 51.4 at
  N = 256; the frozen forecasts (118.4 and 67.6 with one speed) lie outside both.

## The push of every prompt, not only the unpaid ones (written Tue 2026-12-15 20:28 EST; exploratory; every pilot job pending)
The growing push above is the mean over the 359 prompts whose greedy quote is unpaid at the start. Of the 500 probe prompts
whose answer is yes, 427 have candidate quotes of both kinds, and the other 68 of these are paid already. At the start
those 68 hold 55% of the total p(1 - p), and their push falls as they improve. If every prompt is moved by the batch's total
push, as the forecast assumes, R must count them. Same replays, same single speed, the 68 moved along the same mean path:

| Growing push, one speed for all | Unpaid prompts only (recorded above; the call's form so far) | **All 427** | All 427, the paid ones' push held at its start |
|---|---|---|---|
| SGD, N = 64 | 22.3 | **45.4** | 35.9 |
| SGD, N = 256 | 15.3 | **29.4** | 22.7 |
| SGD, N = 64, the binding clip | 25.9 | **50.8** | 39.8 |
| AdamW, N = 64 | 41.9 | **76.7** | 60.5 |
| AdamW, N = 256 | 25.7 | **45.4** | 36.0 |

- The entries above stay, and the pilot is read against them first. This is a second forecast, about twice as late, and we
  think it is the right reading of our own assumption; the pilot's runs can tell the two apart.
- The paid prompts' own path has not been replayed; a measurement with it, and with how much each prompt's push moves each
  other one (evidence.push), is queued. If it comes back before the pilot it gets its own entry.

## The prompts' push on each other, measured; straight-line paths (written Tue 2026-12-15 21:45 EST; preliminary, exploratory; every pilot job pending)
evidence.push on the three measuring runs together (49,152 replies; pooled mean gradient), 427 prompts, each prompt's gradients taken at the start. The
line's bend is still being measured, so margins here move in straight lines. Under SGD this is one forecast for every N.

| Growth rule (push.take_off) | Median take-off | Its eight jackknife replicates |
|---|---|---|
| None (the first gradient never changes) | 35.4 | not computed |
| One factor, the batch's mean push | 50.7 | 47.2 to 56.4 |
| The measured matrix's row means | 47.0 | not computed |
| **The measured matrix** | **46.6** | 41.3 to 53.7 |

- The matrix holds nothing fitted. Summed over the prompts' starting pushes it gives each prompt's first-order speed with a
  correlation of .92 to the speed measured from the gradients, and 73% of its mean (the rest: the base reward and prompts outside the probe).
- The prompts differ far more than one shared speed allows: 39% of the unpaid prompts are not closing their gap at the start,
  38% of the pairs push against each other, and the best rank-one matrix holds 57% of the squared entries.
- The push falls over the forecast run: at the median take-off the mean closing speed is .47 of its start under the matrix, and the
  mean push .41 of its start under one factor. The prompts already paid saturate. The entries
  before the last section have it growing about fourfold, since they left those prompts out; the last section had it doubling.
- Forecast shares of the unpaid prompts flipped by updates 16, 32, 64, 128, 256 and 900: .38, .46, .52, .55, .56, .57. So 43% are
  forecast not to flip at all, and the median lies on a flat stretch of the curve: a small error in the share moves it a lot.

## How the pilot will be read: the whole curve (fixed Tue 2026-12-15 21:50 EST; every pilot job pending, no output folder exists)
The median take-off lies on a flat stretch of the forecast curve, so a small error in the share flipped moves it a lot. The
judged quantity is therefore the curve itself, the share of prompts flipped by each update.

- **Prompts:** the 359 whose greedy quote is unpaid at the start (a positive gap in the passes).
- **Forecast:** push.take_off with the measured matrix (rule "kernel") and the measured bent line, for plain SGD at rate 1.01188. The
  line is still being read. It gets its own entry before any pilot output is opened; if it cannot be read, the straight-line
  forecast above is the judged one. No other rule will be put in its place after the pilot is seen.
- **Observed:** for each of seeds 1 to 3, the first evaluation at which a prompt's greedy quote is paid; the share flipped by each
  update, averaged over the seeds (tally.paid_curve).
- **Criterion:** the largest vertical distance between the two curves, over updates 2 to 250, is at most .15. Judged at N = 64 and at
  N = 256; the forecast holds if both pass.
- **Reported beside it, with no say:** the same distance for every forecast recorded above, the median and the quarter's time, the
  one time factor that fits best, the prompt-by-prompt order and stall tests, AdamW's curves, and the G = 2 run.
- The marks written earlier for the median (1.5-fold for SGD, 2-fold for AdamW) are still read and reported for the forecasts they were written for.

What the mark can and cannot tell (simulated, 3 seeds, straight-line paths; the spreads are assumed: first the milder, then the rougher set):

| If this is the truth | Chance to pass |
|---|---|
| The forecast | 1.00, .96 |
| Every prompt 1.5 times later | .90, .83 |
| Every prompt 2 times later; 2 times earlier | .59, .60; .64, .62 |
| The prompts forecast never to flip all flip between updates 60 and 250 | 0, 0 |
| The shared-speed forecasts recorded first (unpaid prompts only; frozen) | 0, 0 |
| The gap alone with one speed, or one time for every prompt, set to this forecast's median | 0, 0 |
| No growth rule at all, one factor, or the row means, with the same measured speeds | .99 to 1.00, .95 to .96 |

So it tests the measured per-prompt speeds and the share that never flips. It is weak on the clock: a twofold error in time often
passes. It cannot tell the matrix from simpler rules that use the same speeds; nothing about the push's growth may be claimed from it.

## A stricter test of the clock, beside the curve (fixed Tue 2026-12-15 21:55 EST; every pilot job pending, no output folder exists)
The curve's mark lets a twofold error in time pass too often, so the clock is judged on its own, prompt by prompt (tally.clock_factor).

- **Which prompts:** those the judged forecast puts at 4 to 100 updates (149 with straight lines). They are chosen by the forecast alone, so a
  prompt that never flips counts as infinitely late and is not left out.
- **The number:** for each, its observed flip over its forecast one, the observed the median of the 3 seeds, read as the geometric middle
  of the interval between evaluations in which it fell; then the median over the prompts. 1 is on time, 2 is twice as late.
- **Criterion:** the geometric mean of the factors at N = 64 and at N = 256 (one forecast serves both under SGD) lies between 1/1.5 and 1.5.
- The pilot supports the forecast only if the curve's test (above) and this one both pass. Each is reported, and each N's factor too.
- A flip, here and for the curve: the first evaluation at which the prompt's greedy quote is paid and is still paid at the next one (tally.first_paid).

Chances (simulated with the pilot's evaluations and 3 seeds at each N; straight lines; run and prompt spreads are assumed):

| If this is the truth | Clock error .1, runs .3 | .2, .3 | .3, .45 |
|---|---|---|---|
| The forecast | .99 | .92 | .75 |
| 1.25 times later | .87 | .77 | .66 |
| 1.5 times later | .49 | .50 | .48 |
| 2 times later; 2 times earlier | .04; .03 | .10; .10 | .19; .20 |
| 3 times later | 0 | 0 | .03 |
| The gap alone with one speed | 0 | 0 | 0 |

The forecast's own clock error, from its jackknife, is .05 in the log; the rest of the assumed error stands for what the method leaves out.
The prompts that are forecast never to flip do not enter this test (.73 to .99 pass if they all do flip); the curve's test is the one that sees them.
Like the curve's, it cannot tell the measured matrix from simpler rules on the same speeds: their clocks differ by 1 to 2%.

## How the bent line enters the judged forecast, corrected (written Tue 2026-12-15 22:00 EST; every pilot job pending; the bent line not yet read)
An independent check of the code against its mathematics found two errors in how push.take_off used a line that bends. Both were
fixed before the bent line was available, on made-up worlds whose true take-off is known (tests/test_push.py):
- The prompts' common progress was a sum of speeds over all prompts, though 39% of the unpaid ones move backwards at the start. It is now read on those that rise.
- Where the line bends, the gradients that carry the push have changed too, and the rule did not say so. Every speed is now
  multiplied by the line's slope there over its slope at the start. Without this a bent line made the forecast early by 10 to 40% in that check.
- In 12 kinds of world (straight, bent and hard bent; alike and unlike prompts; up to a third moving backwards; two draws of each), the matrix rule's median
  now lies within 5% of the truth in all but the hardest kind (.82 and 1.05 of it).

On straight lines the judged forecast does not move (46.6; replicates 41.3 to 53.7). The simpler rules do: one factor 146.8 (it was 50.7), now the ratio
of gradients and not of pushes; the row means 51.9 (it was 47.0), now without the prompt's own entry. So the sentence above
that their clocks differ from the matrix's by 1 to 2% holds for the rule with no growth only, and the curve's and clock's marks
stay as they were fixed.

## Who ever flips: the first push's direction (fixed Tue 2026-12-15 22:16 EST; every pilot job pending, the bent line not yet read)
Read beside the two tests above; it changes neither of them, nor what the pilot needs to support the forecast.

- **The prediction:** a prompt whose margin the starting gradient moves towards being paid will flip within 250 updates, and one it moves
  away will not. The speeds are the starting model's alone (gram's q_push, the pooled mean gradient); nothing about the push's growth,
  the bent line or the clock enters.
- Of the 362 prompts unpaid at the start under the matrix's candidates, 222 move towards and 140 away; 126 of the 140 by more
  than two jackknife standard errors, and 200 of the 222.
- On straight lines the matrix rule has .88 of the first kind flip by 250 and .05 of the second (its replicates .87 to .90, .04 to .06).
- **Criterion** (tally.direction), at N = 64 and at N = 256 under SGD, the flip the median of the 3 seeds: the area under the ROC curve of the starting
  speed against flipped or not is at least .80 and above the starting gap's. The rule forecasts .985 against the gap's .62.

Chances at one N (simulated, 3 seeds; run and prompt spreads assumed, two settings):

| If this is the truth | Met |
|---|---|
| The forecast, on time or twice as late | 1.00 |
| A quarter of the prompts' flips unrelated to it | 1.00 |
| Half of them unrelated | 0 to .03 |
| All unrelated; the gap alone decides | 0 |

It says who flips and not when, and any rule on the same starting speeds predicts it equally well.

## The first push's direction does not last: the prediction above is withdrawn (written Tue 2026-12-15 22:26 EST; every pilot job pending, the bent line not yet read)
The section "Who ever flips" was fixed from straight lines only. Development's replays, read along their path after it was written, contradict it:

- They follow the updates of the lr-0 runs, whose gradients are all the starting model's, for 64 updates (SGD, N = 1024; N = 256 agrees).
- Of the 140 prompts the first push moves the wrong way, .74 are behind their start at update 8, .41 at 16 and .21 at 64. Half of the 140 have
  crossed their gap on that path by 64, against .76 of the 219 others.
- So the first direction is measured well but is a matter of the first updates: the path bends, prompt by prompt, with no change in the
  gradient at all. The prediction is expected to fail. It is not used as evidence for or against the forecast; its number is still reported.

**In its place,** with the same mark and the same function: the score is the judged forecast's own flip time (the matrix rule on the bent line), as
1/time if it is within 250 updates and 0 if not. Criterion at N = 64 and at N = 256 under SGD: area under the ROC curve at least .80 and above the gap's.
Its chances are to be computed with the judged forecast's entry, before any pilot output is opened. If no bent line is read, there is no such test.

**What else this touches.** Every straight-line number in this file that says which prompts never flip (.43 never; the kernel's shares by
update; the chances of the curve's and the clock's tests; the 149 prompts of the clock's window) assumes that first directions last. The rules stay as they were
fixed; the judged forecast is the bent line's. Should that line be missing, the straight-line forecast is the one judged, as fixed, and is now expected to do badly.

## The bent line is checked against the replays before its forecast is recorded (fixed Tue 2026-12-15 22:28 EST; the bent line not yet read, every pilot job pending)
The pooled line and the replays follow the same thing, the starting model's gradients unchanged, so they must agree prompt by prompt. Over the
unpaid prompts they share, against the N = 1024 replay at update 64 (N = 256's is shown beside it):

| | Two replays against each other (N = 256, 1024) | The line must reach |
|---|---|---|
| Correlation of the margins' changes | .97 | .80 |
| Same direction | .97 | .85 |
| Crossed or not agrees | .93 | .80 |
| Largest distance between the shares crossed, updates 8 to 64 | .145 | at most .15 |

- If it agrees, the bent-line forecast is recorded as fixed above. If not, the cause is found first and written here, before any pilot output is opened.
- It is a check of the line only, and not an independent one: the replays' runs are among those pooled. The replays hold no growth of the push, so they say nothing about that part of the forecast.

## Who flips: the rivals read beside the judged forecast (fixed Tue 2026-12-15 22:44 EST; the bent line not yet read, every pilot job pending)
Reported, not part of what the pilot must pass. tally.who_flips gives each score's area under the ROC curve for flipped within 250 updates or not, at
N = 64 and N = 256 under SGD, and the judged forecast's area less each rival's with a 95% interval over prompts. All are read before training:

1. the judged forecast: 1/(its flip time) if within 250 updates, else 0;
2. the starting gap (smaller is likelier), and 3. the starting log-odds of a paid reply (the pass rate among passing replies);
4. the first push: the margin's measured speed at the start (the prediction withdrawn above), and 5. that speed over the gap;
6. the prompt's push on itself alone: the matrix's diagonal times its own starting push;
7. the judged forecast with the push never growing: the bent line by itself.

As a ceiling, one seed's flips are ranked by the other seeds' times. The case that tells 1 from 4 is the prompts that start backwards: the same
areas are given over them alone. If 7 does as well as 1, the growth of the push adds nothing to who flips, and the paper will say so.

## The bent line is in and agrees with the replays; the matrix rule read its start wrongly, corrected (written Wed 2026-12-16 01:26 EST; every pilot job pending)
**The check fixed above is met.** Against the N = 1024 replay at update 64: correlation .995, same direction .98, crossed or not .99, largest distance between the
shares crossed .045. (That run holds much of the pooled gradient, so this checks the line's computation, not the forecast.)

**No forecast was recorded from it, because the matrix rule failed its own replicates:** median 25.9, its eight jackknife replicates 40 to 48. The rule
with no growth did not (26.3; 26.1 to 27.8). The cause: take_off scales the push by the line's slope over its slope at the start, and the start was read off the line's first
marks, 2 for the pooled line and 4 for the replicates. There the line moves at about a third of the speed its gradients give.

**Rounding, not a bend.** The expectation was written down before the result: if rounding is the cause, the same line read in float32 starts at the gradients' speed. Change per
update over the gradients' own, prompts that rise:

| Update | .25 | .5 | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|---|---|
| float32 | 1.00 | .99 | .98 | .95 | .90 | .82 | .67 | .53 |
| bfloat16, as the model runs | .03 | .14 | .20 | .36 | .49 | .59 | .60 | .51 |

**The correction, by principle:** a change too small to move a rounded activation is hidden from every reading, but the gradients pass through the rounding. So what scales
the push is the float32 line's slope, the gradients' own at the start; what is read (pass rates, margins, flips) stays in bfloat16, as in the runs.
On made-up worlds with this fault the corrected rule lies within 6% of the truth, and does not depend on the marks; the old one misses by over 15% (tests/test_push.py).

**Not yet the judged forecast.** The float32 line is being read to update 256 (and on each half of the updates). Provisional, with float32 slopes to 24 only: median 69, shares flipped
by 4, 8, 16, 32, 64, 128 and 250 updates .06, .12, .28, .40, .49, .55, .59. The median is a poor summary here: about half the prompts ever flip, so it lies on the curve's flat part and
moves from 69 to 88 with the marks, while the whole curve moves by at most .044 and the prompts' clock by less than 1%. Against its replicates: .025 and 2%.
All medians of the matrix, row and one-factor rules written above this section (46.6, 51.9, 146.8 and their ranges) came from straight lines and are superseded.

**One thing the forecast leaves out:** batch noise makes the weights move further at small N, so less is hidden by rounding there: at update 8 the N = 64 replay has moved by 9.0 on average,
the N = 1024 one by 2.2. One forecast serves both N, as fixed, so at N = 64 the first flips may come earlier than forecast.

## The judge is written down too (fixed Wed 2026-12-16 02:17 EST; every pilot job pending)
evidence.pilot reads the pilot, so that no choice about its analysis is left for after it is opened. "forecast" freezes the judged forecast prompt by prompt, with the simpler rules and
scores, into one file, whose sha256 will be given here with the judged forecast's entry. "read" takes that file, refuses any other, checks that the six runs are the ones planned
(task, model, level, group size, batch, rate, no clipping, three seeds, evaluations 0 to 250) and applies the criteria above: the curve at N = 64 and 256, the pooled clock, and, beside
them, who flips. The prompts are the 359 named above. Three more count as unpaid under the matrix's candidates and are left out.

## The judged forecast (recorded Wed 2026-12-16 04:38 EST; every pilot job pending)
**File:** protocol/v3/dev_forecast.json, sha256 `da7a1a390af8b791ea7bafa534c9b9744da6ab97a78ef7f65322c0bf3ca1798d`. It holds each of the 359 prompts' forecast flip time, the simpler rules' times
and the scores of "who flips". evidence.pilot read takes this file and no other. It comes from the matrix rule on the bent line, with the float32 slopes read at all marks to update 256.

| By update | 4 | 8 | 16 | 32 | 64 | 128 | 250 |
|---|---|---|---|---|---|---|---|
| Share flipped, judged forecast | .05 | .09 | .22 | .37 | .45 | .52 | .56 |
| If the push never grew | .06 | .16 | .36 | .56 | .65 | .69 | .69 |
| One factor for all prompts | .06 | .10 | .29 | .42 | .53 | .57 | .58 |

- One forecast for N = 64 and N = 256. The clock is judged on the 162 prompts forecast at 4 to 100 updates. The provisional shares above are superseded.
- **Stable.** Step halved from .2 to .1: curve .003. Coarser marks: at most .042, clock within 1%. The eight replicates against the whole: curve at most .025, clock within 3%.
  Jackknife standard errors: curve at most .031, clock 3%.
- **Marks unchanged:** curve within .15 at both N, and the pooled clock within 1.5-fold; beside them, who flips (area at least .80 and above the gap's).

**Chance of passing, simulated** (both parts in the same made-up pilots, three seeds at each N; the spreads between runs and prompts are assumed, from mild to large):

| If the truth were | Supported | Who flips met |
|---|---|---|
| the forecast | .73 to .99 | 1.00 |
| the forecast, 1.25 times later | .64 to .86 | 1.00 |
| the forecast, 1.5 times later | .48 to .51 | 1.00 |
| the forecast, 2 times later | .03 to .21 | 1.00 |
| one factor for all prompts | .58 to .73 | 1.00 |
| a push that never grows | .01 to .15 | 1.00 |
| right for half the prompts, unrelated for the rest | .65 to .96 | .01 to .02 |
| the same times, dealt to prompts at random | .00 | .00 |

So a pass would speak against a forecast off by 2-fold, a push that never grows, and times unrelated to the prompts. It would not tell the matrix from one factor for all prompts, nor rule out
an error of 1.5-fold; and "supported" without "who flips" could mean that only part of the prompts are forecast.

## What the judged forecast rests on: the line's bending, not the prompts' effects on each other (written Wed 2026-12-16 04:47 EST; every pilot job pending)
Found by switching parts off after the forecast was recorded. The judged file and what the pilot must pass do not change.

| Forecast with | Largest curve distance from the judged one | Clock against it |
|---|---|---|
| every push held at its starting value, bending kept | .03 | 1.05 |
| pushes that fall as prompts are solved but never grow | .15 | 1.89 |
| pushes that grow but never fall | .10 | .72 |
| pushes as judged, speeds not slowed by the bending | .21 | .56 |

- In the judged forecast the batch's total push stays between .9 and 1.4 times its start: prompts coming near their flip make up for those already solved. What slows the rising prompts'
  margins, to .45 of their first speed at update 20 and .07 at 100, is that the same gradient moves the model less and less along its line (.41 and .11).
- **One more rival, reported only:** the first row, the measured speeds slowed by the bending alone. protocol/v3/dev_forecast_bend_only.json, sha256 `23c9d9f2736e5f5c7dc067194c2ca7f44604f5e793f22de2bb813b46e84a80b5`.
  The pilot cannot tell it from the judged forecast, so a pass will not be called evidence for the matrix of the prompts' effects on each other.
- **Where this would fail:** the slowing is read along one fixed direction. Training takes its gradient anew at each step; if that gradient turns, learning goes on where the line has
  flattened, and more prompts flip after about update 30 than forecast. An observed curve above the forecast there would point to this.

## The two halves of the gradients give the same forecast (written Wed 2026-12-16 05:11 EST; every pilot job pending)
The float32 slopes were also read along the mean gradient of each half of the updates. With either half's slopes in place of the whole's, the forecast's curve moves by at most .022, the clock by
3%, and 98% of the prompts keep their call to flip by update 250 or not; the two halves differ from each other by .011 and 3%. By update 250 the forecast has come only as far as mark 31 of the line; up to mark 32
the halves' mean change is within 5% of the whole's. Beyond mark 128 the halves fall well short of it (.27 and .42 at 256), so the line's far end is not to be relied on. The judged file is unchanged.

## A second rival, the kernel fixed at the start (written Wed 2026-12-16 05:43 EST, after the pilot's first runs had started at 05:12; no output of any pilot run had been opened, only update counts, speeds and errors)
A paper posted on 15 December (arXiv 2612.24033) predicts runs' final accuracy from a kernel fixed at the starting weights. Its idea applied here: our matrix and first speeds, with every margin and log-odds linear in the
weights, so the model is never read again. Its forecast, protocol/v3/dev_forecast_fixed_kernel.json, sha256 `89d9ae977e70fe2fbdc7d728b6a05d24bb460a362c3c9fd87aba804610e17a47`:

| By update | 4 | 8 | 16 | 32 | 64 | 128 | 250 |
|---|---|---|---|---|---|---|---|
| Share flipped, kernel fixed | .12 | .23 | .37 | .46 | .52 | .54 | .55 |
| Judged forecast | .05 | .09 | .22 | .37 | .45 | .52 | .56 |

The two end at the same share but disagree on 37% of the prompts about who flips by update 250. Reported at N = 64 and N = 256 beside the judged forecast: the same curve and clock, the area for who flips with the difference's 95%
interval over prompts, and, on the prompts where they disagree, the share each calls rightly. It is our version of the idea, not that paper's method. The judged file, the criteria and the other rivals are unchanged.

Also under way, and no forecast for the pilot: a reading on the starting model of whether the gradient weakens or turns along the line (the failure named above). It changes nothing in what the pilot must pass.

**How the two rivals are read** (added Wed 2026-12-16 05:44 EST, no pilot output opened): evidence.pilot read takes each with --rival NAME FILE SHA256 and adds "rivals" to its output (pilot.against). What it judges, and how, is unchanged.

## The gradient turns along the line (written Wed 2026-12-16 07:40 EST; some pilot runs are done, none has been opened)
The reading named above, on the starting model with every candidate reply listed (no training run read). P is the prompts' mean push on the weights. At two points of the line:

| Mark | Size of P over the start's | Its cosine to the start's | A prompt's own gradient: median size, cosine to its start's |
|---|---|---|---|
| 16 | 1.05 | .54 | .74, .25 |
| 32 | .43 | .18 | .61, .08 |

- The meanings were fixed before the job was sent: at marks 16 and 32, a size of at most .6 with a cosine of at least .8 would say that the gradient weakens (the slowing is real); a size of at least .8 with a cosine of at most .6, that it turns (the
  slowing is, at least in part, a product of following one fixed direction). Mark 16 says it turns; mark 32 says both.
- **So the judged forecast's main assumption is wrong on development, and this is said before the pilot is opened.** Expected from it: more prompts flip late than the judged forecast says. The judged file and the criteria do not change; if the pilot does
  not support the forecast, this is the first explanation, and if it does, the forecast was right for a reason other than the one given.
- The same job goes on to a path that takes the gradient anew at each step (expected training on the listed replies, 20 steps to update 250). If it ends before the pilot is opened it will be recorded here as a further rival; if not, it is exploratory.

**The path with the gradient taken anew: how it becomes a forecast** (fixed Wed 2026-12-16 07:43 EST, before any of its readings). Updates 0, 1, 2, 4, 6, 8, 11, 14, 18, 22, 27, 32, 40, 50, 64, 80, 100, 128, 160, 200, 250. At each, the prompts' mean push is computed on the listed replies at the current weights;
the part of the starting gradient that it does not explain is held fixed. Between readings margins are joined by straight lines, and a prompt flips at its first crossing, as in the judged forecast. Known flaws: the steps are coarse; a
probe prompt pushes itself here, which it does not in training; the held part cannot turn. It costs about as much computing as the other readings but is a simulated training, so it is a rival and a diagnosis, not a reading of the start alone.

## A third rival: the gradient taken anew (written Wed 2026-12-16 08:20 EST; four pilot runs are done, two of them SGD at the judged cells; none has been opened)
protocol/v3/dev_forecast_retaken.json, sha256 `de587864e3e47a3dbe0469135d7283f30dbedba011ea112f4a7a36b257d58c31`, made by the rule fixed above.

| By update | 4 | 8 | 16 | 32 | 64 | 128 | 250 |
|---|---|---|---|---|---|---|---|
| Share flipped, gradient taken anew | .06 | .16 | .40 | .60 | .67 | .69 | .71 |
| Judged forecast | .05 | .09 | .22 | .37 | .45 | .52 | .56 |

- Curve .23 from the judged one, clock .55 of it (the typical prompt flips almost twice as early); 15% of the prompts get another answer on who flips by 250, every one of them flipping only here.
- It is .15 above the judged share at 250. Before it was run, more than .10 above was named as the sign that the judged forecast is too low late.
- It counts a prompt's first crossing. At any one reading fewer stand past their flip (.58 to .63 from update 64 on): some cross back. The pilot counts a flip only if the prompt is still paid at the next evaluation, so the observed share may lie below this one.
- **Caution.** The prompts' push turns at once (cosine to its start .55 at update 14, .05 at 32), but the weights stay near the line (cosine .96 at 32, .91 at 250). The part of the starting gradient that the pushes do not explain is most of it
  (the pushes' part is .42 of its size, at cosine .56) and is held fixed here. Whether that part also turns in training is not known from this.
- Read beside the others by evidence.pilot read --rival; the criteria do not change.

## THE PILOT'S VERDICT: NOT SUPPORTED (written Wed 2026-12-16 10:49 EST; read once, by evidence.pilot read, finished 10:47 EST)
protocol/v3/dev_pilot_read.json, sha256 `7320b1db0a6e8072c9d528444e759a85afd1e1e6d01e95992158f550c766f6db`. 356 prompts (three of the 359 were paid at the start in a run), three seeds at each N, plain SGD. A first attempt on
the login node died without output or file; the same command then ran as a job.

| | Forecast | Observed, N = 64 | Observed, N = 256 | Mark |
|---|---|---|---|---|
| Flipped by update 250 (median over seeds) | .56 | .08 | .28 | |
| Largest distance between the curves | | .39 (at 250) | .24 (at 250) | .15: NOT MET at either |
| Clock, observed over forecast | | not defined: most never flipped | .98 | within 1.5 pooled: NOT MET |
| Who flips, area under the curve | | .92 (gap .87) | .92 (gap .77) | .80 and above the gap's: MET at both |

- **The forecast is wrong about how many flip, and the expectation written at 07:39 EST was wrong too:** it said that more would flip late than forecast. Far fewer did. The turning of the gradient is therefore not the explanation given there.
- The two N differ by far (.08 and .28) where the forecast has one curve for both. At N = 256 the first quarter flips earlier than forecast (by update 10, not 19) and then few follow.
- **Who flips is forecast well, ranked by the judged forecast:** at N = 256 its area is above the gap's by .15 (95% interval .11 to .20), above the starting log-odds' by .15 (.10 to .20) and above the first push's by .22 (.16 to .28). At N = 64 only 8% flip; above the gap's by .05 (.00 to .09).
  Ranked by the other seeds' times, one seed's flips have an area of .79 (N = 256) and .52 (N = 64): which prompts flip differs much between seeds at N = 64.
- Of the prompts forecast never to flip (157), one flipped at N = 256 and none at N = 64. The errors are nearly all prompts forecast to flip that did not.

**The rivals** (reported only; judged area less the rival's, 95% interval over prompts):

| Rival | N = 256 | N = 64 | Where the two disagree, the judged one is right (N = 256, N = 64) |
|---|---|---|---|
| The kernel fixed at the start | +.22 (.16 to .28) | +.16 (.05 to .27) | 71% (64 to 79), 55% (46 to 63) of 132 |
| The bending alone | -.01 (-.01 to .00) | +.01 (-.01 to .04) | 50%, 58% of 12 |
| The gradient taken anew | .00 (-.01 to .01) | -.00 (-.02 to .02) | 100%, 100% of 52 |

So for who flips, reading the model along the line beats the kernel fixed at the start; the prompts' effects on each other add nothing; and no rival gets the number that flip right (curve distances .24 to .53).
AdamW and G = 2 are still running and will be read apart.

## Why: every SGD run of the pilot collapsed (exploratory, written Wed 2026-12-16 10:50 EST, after the verdict; the verdict stands)
The runs' logs show training that broke, not training that was slow. The rate is 1.01, plain SGD without clipping.

| Run | What happened | When |
|---|---|---|
| N = 256, seed 1 | accuracy under .1, no reply passes, gradient exactly 0 | from about update 13 |
| N = 256, seed 2 | gradient 0 from about update 10, accuracy about .5; then broken | from about update 52 |
| N = 256, seed 3 | accuracy under .1, replies of 125 tokens, gradient 0 | from about update 18 |
| N = 64, seed 1 | gradient 0, accuracy about .5 | from about update 10 |
| N = 64, seed 2 | accuracy near 0, gradient 0 | from about update 6 |
| N = 64, seed 3 | gradient 0, accuracy about .5; then near 0 | from about update 10; 132 |

Once every reply of a group earns the same, GRPO's advantages are all 0 and plain SGD stops for good: the run cannot come back. The AdamW runs at N = 64 ended at accuracies of .75 to .85, one of them after a long stretch with gradients near 0.

- **What the pilot did not test:** the forecast past the first 10 to 20 updates. The shares .08 and .28 at update 250 are what the runs had reached when they broke.
- **"Who flips" must be read with this:** the prompts that count as flipped are nearly all those that flipped in the first updates. It says that the forecast ranks the earliest flips well. It does not say that it knows who flips within 250 updates of training that works.
- The share of disagreements that the judged forecast calls rightly is inflated against any rival that forecasts more flips.
- **What was missed:** no stability check of SGD at this rate was asked for before the pilot. The forecast follows the average path and has no way to see a collapse. The study's SGD runs must not start at this rate before that is settled.

## Who flips under AdamW: exploratory at N = 64, and a test fixed for N = 256 (written Wed 2026-12-16 10:58 EST; no AdamW run at N = 256 has started)
The three AdamW runs at N = 64 (rate 5e-5, clip 1) trained to the end. Each forecast, all recorded before, read against each run: the area for who flips (paid at two evaluations running) by update 250.

| AdamW, N = 64 | Share flipped | Judged forecast | Gradient taken anew | Bending alone | Starting gap | Kernel fixed at the start |
|---|---|---|---|---|---|---|
| Seed 1 | .62 | .93 | .96 | .92 | .79 | .71 |
| Seed 2 | .58 | .94 | .97 | .95 | .79 | .72 |
| Seed 3 | .39 | .93 | .93 | .93 | .77 | .70 |

The forecasts were made for plain SGD, and this reading was not planned before the runs were opened. So it is exploratory. It is not touched by the collapse: these runs work, and about half of the prompts flip late.

**The test.** The three AdamW runs at N = 256 (dev_nratio_adamw_x32_s1 to s3, queued in job 12659475) are read once, when all three are done, with tally.who_flips at horizon 250 on the judged prompts, a prompt's time being the median over the seeds:
1. the judged forecast's area is at least .85;
2. it is above the starting gap's, with the 95% interval of the difference over prompts above 0;
3. it is above the fixed kernel's, with the 95% interval above 0.
**Supported only if all three hold.** Reported beside: each seed alone, the other forecasts, the first push, the ceiling between seeds, the share flipped. If fewer than 10% or more than 90% of the prompts flip, the test is void. A run whose accuracy stays under .3 for five updates
running has collapsed; it is still read, and said. No clock or curve is judged: the forecast has no time scale for AdamW.

**Added to the AdamW test, secondary** (fixed Wed 2026-12-16 11:43 EST; no AdamW run at N = 256 has started; the three tests above are unchanged). On the opened N = 64 runs the simplest readings ranked who flips as well as the judged forecast. Seeds' median, area: the margin at mark 32
of the line .98, the largest margin on the line of only 2,048 replies' mean gradient .94 (first eighth), the judged forecast .94, the gap .80. Mark 32 was chosen among six after those runs were opened (the others: .72 to .95), so it needs new runs.
File protocol/v3/dev_who_simple.json, sha256 `4d5610a2cab1e73fae8737158cd1ff229f7b98c44771dbc48d1aab6370d4e9e3`. Predicted for N = 256, each met only if its area is at least .85 and above the gap's with the 95% interval above 0: (a) at32; (b) few_line; (c) few_at32. If (b) or (c) is met, the forecast of who flips costs 2,048 sampled
replies and not 98,304. The rival it must then meet is a training run of the same cost: who is paid after 8 updates of N = 256, read in the same runs and reported beside.

## Is plain SGD stable at a quarter of the rate? (fixed Wed 2026-12-16 12:24 EST, before the two runs are sent)
Two development runs like the pilot's, seed 1, N = 64 and N = 256, at rate .25297 (the pilot's over 4), 250 updates. **Stable** if, in both, accuracy is never under .3 for five updates running and the gradient is never exactly 0 for ten updates running.
If both are stable, plain SGD stays in the study at this rate or below, as a small check of the mechanism. If either is not, it leaves the main study. One seed each cannot show that a collapse is rare. No forecast is judged on them.

**Read: not stable** (Wed 2026-12-16 13:14 EST). N = 64: accuracy under .3 for five updates running from update 92, the gradient exactly 0 for ten running from update 36; its last update has accuracy 0. N = 256: from updates 62 and 67. This run was stopped by hand after about 85 updates, its verdict settled. Plain SGD leaves the main study.

## Can sampling from the moved model replace the list of rewarded replies? (fixed Wed 2026-12-16 13:14 EST, before the job is sent)
For a task whose rewarded replies cannot be listed (a math problem), the margin cannot be read. Instead: move the weights to mark 32 along the mean gradient of 2,048 replies (the first 8 updates of the measuring run at N = 256, direction a), let the moved model write 32 replies to each of the 359 probe prompts, and score a prompt by its share paid, ties broken by the starting model's share of 64.
Outcome: who is solved by update 250 in the three opened AdamW runs at N = 64 (the seeds' median, as before), so this is exploratory and chooses a design; it confirms nothing. **It works** if its area is at least .90 and above the area of the starting model's own pass rate from 64 replies, with the 95% interval (prompts resampled) above 0. The rival has the larger budget for each prompt: 64 replies against 32 and the 2,048 shared ones, about 38.
Reported beside: direction b (the last 8 updates), marks 16 and 64, 8 and 16 replies a prompt, the greedy reply, the listed margins at the same points, and the listed margins along the Adam-preconditioned direction (the mean over the root mean square of the same 8 updates' gradients) at the raw line's length.

**Added to the sampling test** (Wed 2026-12-16 13:23 EST; the job is still queued; the mark above is unchanged). Two controls of 32 replies a prompt: the weights moved as far along a random direction (each matrix as long as the mean gradient's), and the starting model sampled at temperature 1.5. Also read apart: the prompts whose exact starting share paid is under 1/256. If a control ranks as well as the look, the gradient is not what the look reads.
The exact look on those prompts (opened runs, exploratory): 318 of the 359, 55% of them solved; area .95 at mark 32 of 2,048 replies' gradient (the other 2,048: .96), the starting share .79.

## The look against a real short run of the same cost (exploratory; read Wed 2026-12-16 14:17 EST, scoring written before the short runs' margins existed)
Six short AdamW runs of 2,048 replies, seeds 4 to 6 (32 updates of 64 replies, or 8 of 256), their margins on the same 359 prompts; outcome: who is solved by 250 in the opened runs at N = 64. The short run's step size was tuned on these very outcomes, in its favour; the look keeps mark 32.
Areas: the look .96. The short runs .88, .81, .94 (updates of 64) and .85, .83, .89 (updates of 256). The look is above five of the six with the 95% interval over prompts above 0; against the best it is .016 above (-.009 to .039). Three short runs averaged, at three times the cost: .92 and .88.

## Verdict: who flips under AdamW at N = 256: SUPPORTED (read once, by job 12660867, when the third run was done; written Wed 2026-12-16 15:07 EST)
adamw_read.json, sha256 `30bbcfa10d5b95fd6d89f4523873c5ae90f0585a739e9bfab3b588af3d9e0e0e`. 356 prompts read, 65% solved by update 250; no run collapsed.
1. Area .917, at least .85: met. 2. Above the gap's (.799) by .117 (.065 to .171): met. 3. Above the fixed kernel's (.702) by .215 (.163 to .268): met. Each seed alone: .909, .900, .910.
Secondary, all three met: at32 .982; few_line .948; few_at32 (one look, 2,048 replies) .966, above the gap by .167 (.117 to .218) and above who is already paid after 8 updates of the same runs (.824) by .142 (.099 to .188).
Beside: the ceiling between seeds .963. **The judged forecast is not the best one:** the line with no growth in it scores .972, above it by .056 (.031 to .082), and retaken .971. The growth model that the timing forecast needs makes the ranking worse; the single look is simpler and better.
Not shown by this: other models, tasks, rewards or learning rates; when or how many; prompts that are trained on. Same model, task, prompts and reward as the runs the single look was chosen on; the seeds' runs and the batch size are new.

**After the verdict, exploratory** (Wed 2026-12-16 15:14 EST; not fixed before the runs). The 318 prompts whose exact starting share paid is under 1/256: 62% solved; the single look of 2,048 replies .962 (the other 2,048 replies: .951), the starting share .795, the look above it by .17 (.11 to .22). The six real short runs of 2,048 replies, their step size tuned on these outcomes: .81 to .93 (the best .928); the look is above each of the six with the 95% interval above 0.

## Why a real step, and how far (exploratory, Wed 2026-12-16 15:15 EST; outcomes of the AdamW runs at N = 64 and 256, seeds' median)
**A straight line is not enough.** The starting margin plus its exact first slope times a distance, the distance chosen on these outcomes in its favour: at most .845 and .836. The margin read after really moving the weights, along the gradient of all replies: .813/.816 at mark 2, .893/.886 at 8, .977/.982 at 32, .914/.955 at 64, .721/.760 at 256. The first slope's correlation with the change at 32 is .37.
**The model shows how far to go.** Along that line the share of the failed probe prompts past their flip rises to .55 at mark 48 and falls to .17 at 256; the area peaks at 32. A rule that reads no outcome: stop at the first mark whose share reaches a fraction f of its highest. For f from .7 to .9 the lowest area over eight gradients (all replies, and seven smaller sets) and both batch sizes is .905 to .941; f = 1 gives .881. **From here on f = .8** (lowest .915), chosen on these outcomes: it needs new settings to be tested.

**Read: the sampling test is NOT MET** (Wed 2026-12-16 15:37 EST; job 12664816, moved.json). Direction a, mark 32, 32 replies: area .559 against the .90 needed, above the start's 64 replies by .022 (.004 to .040). The moved model there writes broken replies of about 6 tokens: .5% paid.
Controls: the random direction as far .54, pass rate as at the start; the start sampled at temperature 1.5 .55; the start's own 64 replies .54 (.51 on the always-failed prompts, where 64 replies nearly always tie).
Reported beside, as planned, and not fixed as a test: direction b at mark 32, .854 at N = 64 and .821 at 256; direction a at mark 16, .816 and .787; with 8 replies a prompt .836 and .780. A quarter to a half of the pairs tie. So sampling works where the moved model still writes proper replies, less well than the exact margin (.95 to .97), and the distance must come from the sampled pass rate itself.
The exact margin along the Adam-preconditioned direction: .965/.973 (a) and .971/.960 (b) at mark 64, as good as the raw one at 32. The random direction's margins: .791/.798, the starting margin's own.

**One or two big updates instead** (Wed 2026-12-16 16:23 EST, exploratory; 2,048 replies each, AdamW, seeds 4 and 5, margins on the same prompts, the step size tuned on the outcomes in their favour). Areas at N = 64 / N = 256:
one update at rate 8e-4: .969/.962 and .925/.923; one at 2e-4: .881/.873 and .853/.848; two updates of 1,024 replies at 2e-4: .881/.871 and .870/.865; two at 8e-4: .800/.802 and .822/.824. The look: .958/.966.
So ONE update at 16 times the training rate is as good as the look in one seed (-.011 to .004 apart) and a little worse in the other (.033 and .043 below it, intervals above 0). It is the look itself, with the optimizer's step (about the sign of the gradient) for its direction. What loses is spreading the replies over many small updates or taking a second big one. The paper must not say that the look is something other than one large training step.

**The sampled look at other distances** (Wed 2026-12-16 16:43 EST, exploratory, opened outcomes; mech.json). Share paid of 32 replies on the failed prompts, direction a: .07 at mark 4, .16 at 8, .23 at 12, .24 at 16, .08 at 24, .005 at 32; b: .03, .10, .16 (12), .31 (24), .30 (32). The area is best at or next to the mark with the highest share, along each direction. Along the Adam-preconditioned one: a .22 at 32 and 0 at 64; b .25, .37 (64), .29 (96), its best area .903/.861.
Past the peak the moved model drops the quotation marks or copies words of the instructions: a broken format.
**Spread, not one distance.** The same 30 to 32 replies a prompt, spread evenly over all the marks read, against all at the peak: a .836/.807 against .808/.780; b .875/.838 against .829/.790; Adam b .926/.888 against .896/.856; Adam a, with two marks only, .770/.738 against .784/.754. Three of four better, and no stopping rule is needed. From here on the sampled look is the share paid over an even spread of distances, the grid ending where the share has fallen under a tenth of its highest. Chosen on these outcomes.

**Where the bend is: in the model** (Wed 2026-12-16 16:49 EST, exploratory; scoring written before the arrays existed). Each listed reply's log-probability was read in 32 bits at 0, 1, 2, 8, 16 and 32 of both directions. Areas at mark 32 for N = 256, direction a / b:
the margin's own straight line .746 / .761; each reply carried on in a straight line first and the likeliest taken after .764 / .783 (at its best distance, chosen on the outcomes, .851 / .841); each reply's parabola from marks 0, 1, 2: .591 / .698; the model moved .966 / .954. The moved model is above the replies' lines by .20 (.155 to .250) and .17 (.129 to .213).
The likeliest rewarded reply does change by mark 32 in 58% and 55% of the prompts, but this alone gives little. The slope read from mark 8 gives .886 / .868. So neither the slope nor the curvature at the start holds what the real step shows.

**A fairer straight line: in the logits** (Wed 2026-12-16 17:35 EST, exploratory; scoring written before its arrays existed; job 12666750). The lines above carry log-probabilities on, which can pass probability 1. Here every token's logits go on in a straight line from their values at 0 and at mark 1 (32 bits) and the softmax is taken after, as a tangent kernel on the logits gives.
At its best distance, chosen on the outcomes: direction a .899 (N = 64) and .890 (N = 256); b .893 and .881. The model moved to mark 32: .957, .966; .962, .954. It is above the line by .057 (.031 to .089), .076 (.048 to .108), .068 (.041 to .097) and .073 (.042 to .102).
So the earlier gap of .10 to .12 to the lines at their best was partly the missing ceiling: in prompts that fall first and are then solved, the likeliest unrewarded reply rises fast, nears probability 1 and gives way. What the real step adds beyond that is .06 to .08.
**The same flaw is in dev_forecast_fixed_kernel.json** (margins and log-odds linear): its .70 is a weak version of 2612.24033's idea and must not stand for it. The verdict above is unchanged, since its third condition named that file; the paper needs their own code or this line as the rival.

**What arXiv 2612.24033's model is, read from its full text** (Wed 2026-12-16 17:51 EST). It corrects the entry above on the fixed kernel's flaw. Its surrogate (Eqs. 5 to 7) keeps a bank of sampled replies a prompt and gives them softmax(X(θ - θ0)), X the starting gradients of their log-probabilities, with the kernel kept at the start.
So the log-ratio of two replies moves in a straight line in the weights, as in our fixed kernel and in our lines of log-probabilities; the softmax over the bank changes no ratio. Our version is therefore near their model and not a weak form of it, though it is ours: listed replies and true starting probabilities in place of a sampled bank with equal ones, and margins read in place of the mean reward.
The line in the logits is another, stronger rival, since it keeps each token's probability below one. Both stay in the paper, each under its own name.
On prompts whose sampled bank holds no rewarded reply their forecast reward is zero at every step, so it ties them all. They forecast no single prompt, and name the fixed kernel and the finite bank as limits (their section 7.1).

**The same prompts fall in real training** (Wed 2026-12-16 17:54 EST, exploratory; round13/dips_real.py on the six short AdamW runs at the training rate, 2,048 replies each). After each run's last update, the margin is below its start in .42 to .82 of the prompts that fall at mark 1 of the averaged gradient, and in .13 to .45 of the others; in each of the six runs the first share is the higher.
Seed 5's runs do not show it at their first readings (.45 against .73 at 8 updates of 64 replies; .61 against .61 at 4 of 256) and show it at their last.
At the end of the runs the change correlates (ranks) .38 to .83 with the change at mark 2 and .18 to .69 with the change at mark 32; only one of the six (seed 6, updates of 64) is as close to mark 32 as to mark 2. So most short runs of ordinary updates are read while these prompts are still falling. This fits their worse ranking and does not prove it.
Not a reason why the straight line loses: the moved model is above the line by about as much among the prompts that rise at once (.06 to .08) as among those that fall first (.07 to .10). The fall explains why the first SLOPE misleads, not why the line does.

**Where the straight line goes wrong** (Wed 2026-12-16 17:57 EST, exploratory; round13/slowing.py, the same arrays, 359 prompts, 32 bits). At mark 2 the line in the logits and the moved model agree (margin changes correlate .99 and 1.00). Then the model's changes level off and the line's do not: at mark 32 the margin changes spread (standard deviation over prompts) 15.2 and 13.9 nats in the model, 48.2 and 26.7 in the line (directions a, b), and correlate .55 and .64.
The line puts 95% and 93% of the listed replies lower than the model does. Its area is at its best at marks 12 to 24 (.88 to .90) and falls after; the model's goes on rising to mark 32 (.95 to .97).
**The ceiling story is withdrawn.** In the toy example a probability's ceiling sets when the margin turns; whether it ever crosses is set by the slope at the token where the two replies part (long_range.py: with that gain at 0 or below it never crosses). The entry above that says the wrong reply "gives way" describes a typical curve and is not an explanation.

**One real run beside the look** (Wed 2026-12-16 20:30 EST, exploratory, one AdamW run of 250 updates at N = 256, seed 7; traj.json sha256 49e7a7ca..., the reader written before the file existed). The look: 2,048 replies of a model that never moves, the same starting adapter, none of the run's first 8 updates' batches.
In the margins' changes (rank correlation over 359 prompts) the run passes along the look's path: closest to mark 2 at updates 8 and 16 (.28, .75), mark 8 at 24 (.87), mark 16 at 32 (.88), and it stays at marks 16 to 24 up to update 250 (.84 to .90). The look's rule picks mark 16 here (share past the flip .54; the highest, .56, at 24).
The share past the flip in the run is .01 at update 8, .25 at 24, .50 at 32, .57 at 48 and .61 at 250. So most of who gets solved is settled by about update 50, which is why a forecast of the first stretch lasts. The look's area for the prompts past the flip is .94 to .98 from update 32 on.
At update 8, 61% of the prompts are below their start; 56% of these are past the flip at 250. The look at its rule's mark puts 80% of those above zero and 6% of the rest.
**In the weights the two are far less alike:** the cosine of the run's change (merged weights) with the look's direction is .06 at update 4, at most .19 (update 32) and .12 at 250. So the run does not follow the direction closely; what agrees is what the change does to these prompts. At update 4 the margins' changes do not agree either (-.04 to 0).
Not shown: that this holds in other runs, tasks or models, or why different changes of the weights act alike.

## Verdict: the practical-use gate on development: NOT MET (Thu 2026-12-17 03:27 EST; one seed an arm; rule and reader, gate_read.py, fixed before any run was read)
1,024 training prompts with a payable quote; 947 got no bonus in 8 replies (Z). Five AdamW runs of 256 replies an update, read at equal GPU time (scoring included); greedy reply paid:
held-out prompts (427): keep all .611, drop all of Z .304, drop the half of Z the look ranks lowest .518, drop the half with the lowest pass rate from 48 more replies .536, drop a random half .628.
Z, dropped prompts counted: .673, .276, .546, .553, .652. The look's arm is below the random half by .110 (.074 to .149) and .106 (.085 to .129). It does not pass.
**Read after the verdict, exploratory:** it is not the cost. Per update the look's arm was the fastest (5.1 s; random 5.4 s); scoring (850 s) cost it about 125 updates. At equal updates (350) it is lower still: held out .478 against .628 for the random half and .611 for keeping all, and it falls from update 225 (.518) to 350.
So, on this task, dropping always-failed prompts does not help however they are chosen (keeping all is as good as the best half), and dropping the ones the look ranks lowest hurts most. Trained on, the look still ranks Z (in the keep-all run) at .660 against .514 for 48 more replies, below its .95 on prompts never trained on.
The gate's rule says: no more seeds. The use, as planned, leaves the plan.

## The math pilot: VOID, because training broke (Thu 2026-12-17 07:28 EST; Mistral-7B-v0.3 on MATH, whole-number answers; 350 probes that failed 64 of 64 with at least half the replies answered; one run each at N = 64 and N = 256, AdamW 5e-5, LoRA, 768 tokens; scored by math_read.py, fixed before any evaluation was opened)
Solved by update 250: 1% of the 271 probes that also failed 64 fresh replies (2% of all 350), under the 10% that makes a setting count. No ranking is judged.
Training did not learn. N = 64: training reward .058 in the first 25 updates, .000 in the last 25; replies cut at the limit .65 then .98. N = 256: reward .154 then .074; replies shrank from 444 tokens to 13. Both runs left the format the reward needs.
The look, for the record (not judged): share right on the probes .0086, .0139, .0039 at marks 2, 4, 8 and about 0 beyond; a random direction .0057, .0075, .0050, .0039. The look leaves 30 to 54% of the pairs tied.
Next, if math stays: a setting where GRPO is known to improve the model (another model, a lower rate, or a format reward), checked by a short training run BEFORE any probe is chosen.
## The transfer test: met by its letter, not supported (Thu 2026-12-17 08:08 EST; dev, exploratory; margins.json sha256 8f2f283f..., reader transfer_read.py fixed before any of its runs)
Training families split at random into two halves; the look and two training runs (seeds 1, 2) from each. First measure, as fixed: rank correlation over the 359 failed probes of (look, half 1 less half 2) with (margin at update 250, half 1 less half 2, seeds averaged): .16, 95% interval over families .05 to .25, above 0.
What weighs against it: the two seeds' own differences correlate only .17, so the halves change these prompts little beyond noise; at updates 128, 64, 32 the correlation is -.26, .02, -.14; and the look says a prompt's own half LOWERS its margin (-2.14 nats, own less other) where the runs raise it (+1.31 at 250). Prompts past the flip in one half's two runs only: 7 and 2.
So the test cannot show that the look reads transfer between prompts. Splitting by diagnosis family changes too little here: a stronger contrast (other tasks or rewards in the two pools) would be needed.

## Thu 2026-12-17 13:42 EST: a second practical use, fixed before its runs (development, exploratory)

Why: in the gate runs, the 221 always-failed training prompts the look scores above zero were solved .91 at update 350 in drop_zero, where no always-failed prompt was trained on; look = 0: .09. Trained on or not, they ended near .97. So the look marks prompts that carry-over solves without training on them.

Use: skip those prompts in training and spend their rollouts on the rest. Arms, same pool, settings and seeds as the gate (pool_1.arms.json, sha 0e8706363f1b5d79): keep_all (1,024 yes prompts); skip_free (drop the 221); skip_random (drop 221 always-failed prompts drawn at random). Seeds 1, 2, 3; keep_all seed 1 is the gate's run (same pool, keep list and seed).

Read at update 350 and at equal training seconds, same scorer as the gate. Primary: held-out share solved (dev yes prompts with a payable quote), skip_free less skip_random, pooled over seeds, interval by resampling notes. Supported if above zero with the interval above zero. Secondary: skip_free less keep_all; the share of the 221 skipped prompts solved anyway (expected at least .85).

## Thu 2026-12-17 14:20 EST: a rival from another model family, fixed before its run (development, exploratory)

The strongest per-problem predictor in recent work is a finished training run of another model family. Rival: one run of Llama-3.1-8B-Instruct with the development runs' settings (AdamW, 250 updates, 32 prompts of 8 replies, lr 5e-5, the same evaluation schedule), seed 1. Its score for each of the 359 probe prompts: minus the first evaluation at which its greedy reply earns the bonus at two evaluations in a row (never: lowest). Judged by ROC area against the Qwen3-4B outcomes the look is judged on (the AdamW runs' median at N = 64 and N = 256), beside the look's area and another Qwen3-4B seed's. Reported whatever it shows; no threshold.

## Thu 2026-12-17 15:23 EST: the second practical use, read: NOT SUPPORTED

Read by p1_read.py (written before the runs were read). Held-out share solved at update 350, seeds 1 / 2 / 3: keep_all .611 / .593 / .607; skip_free .569 / .560 / .576; skip_random .581 / .522 / .590. skip_free less skip_random +.004 (-.013 to +.021): the criterion (above zero with the interval above zero) is not met. Both skip arms fall below keep_all by about .04 (skip_free -.035, -.055 to -.016). Equal training seconds gives the same reading (every arm read at 350). The skipped 221 prompts were solved anyway: .928 / .932 / .923 (expected at least .85). Seeds 2 and 3, and both skip arms at seed 1, ran on 8 H100s (Lambda; evaluation and update batches smaller, memory only); keep_all seed 1 is the gate's H200 run.

## Thu 2026-12-17 16:43 EST: the hint test, fixed before its runs (development, exploratory)

Claim: before training, the look says where help should go; help pays on the prompts carry-over will not reach. Design settled after two independent reviews and their rebuttals of a first draft (which compared against random hints, a contrast the gate re-read already decides).

Help: in training only, 200 always-failed prompts of the gate's pool get a hint line, the note's best-paid quote (all 1,600 hints checked: a reply quoting the hint earns the bonus). Every prompt is trained on in every run; evaluations ask without hints. hint2.json sha 5278ef92e57fc632.
Arms, 200 hinted prompts drawn afresh for each seed: look (from the 726 always-failed prompts the look scores 0; it cannot order them further), rival (from the 486 a 50-update probe run, the gate's keep_all seed 1, leaves unsolved at update 50; 482 of them have look 0), none. Seeds: look and rival 1 to 4, none 1 to 3. All eleven runs fresh on one GPU type (8 B200s on Lambda; evaluation and update batches 48 and 16,000 tokens, memory only).

Read by hint_read.py (sha 7ea6b6e1cede) at update 350. Primary: held-out share solved without hints, look less rival, paired by seed; interval resampling seeds (paired) and notes together. Reading: look better if the interval is above zero; look as good as the rival at lower cost (one large step against 50 updates of training) if the interval lies within -.03 to +.03, the drift of one seed between GPU types; rival better if the interval is below zero; otherwise undecided. Secondary, descriptive only: each arm less none; share of the 947 always-failed prompts solved; on the hinted 200, waste (none solves them anyway) and conversion (of those none leaves unsolved, the share solved).

## Thu 2026-12-17 18:08 EST: the hint test, read: UNDECIDED; the hints hurt

Read by hint_read.py as fixed. Held-out share solved at update 350: none .560 / .562 / .578 (seeds 1-3); look .501 / .548 / .527 / .567; rival .553 / .574 / .466 / .513. Primary, look less rival (seeds 1-4): +.009 (-.045 to +.062). The interval is neither above zero, below zero, nor within -.03 to +.03: undecided.
Secondary (descriptive): look less none -.041 (-.076 to -.006); rival less none -.036 (-.107 to +.021). On the hinted 200, both arms end with FEWER solved than the no-hint run of the same seed solves among the same prompts (look: .37 to .49 solved against .53 to .56 solved without hints; rival: .22 to .26 against .33 to .40); conversion .04 to .16. Share of the 947 always-failed prompts solved also falls (none .61 to .65; look .54 to .62; rival .52 to .61). So help of this kind (the paid quote shown in training, removed at evaluation) harms, and the test cannot say where help should go. Ran on 8 B200s (Lambda); three runs moved to free GPUs at update 200 from their snapshots.

## Thu 2026-12-17 18:31 EST: why the run follows the look with a cosine of at most .19 (development, exploratory; written before its numbers)

Asked by five reviewers of the last panel. split.py (sha in the work log): the traj run (AdamW, N 256, seed 7) at updates 16, 32, 64, 128, 250; its merged change split into the projection on the look's direction and the rest; the 359 probes' margins read with each part alone (exact rank-32 adapters). Expected if the agreement lives in the small shared part: the projection's margin changes rank like the full run's (correlation .8 or more) and the rest's do not, or are small. Expected if not: the rest carries the agreement too, through directions the cosine does not see. Reported either way.

## Thu 2026-12-17 19:54 EST: the rival from another model family, read (development, exploratory)

Read by o1_read.py (fixed before the run) on Llama-3.1-8B-Instruct seed 1 (Explorer job 12685282, 250 updates; paid share at the first evaluation .067, at the last .599). It solved .69 of the 359 probe prompts. ROC area against the Qwen3-4B outcomes: at N = 64, the Llama run .943, the look's forecast .938, other Qwen seeds .944, .943 and .814; at N = 256, the Llama run .956, the look's forecast .916, other Qwen seeds .967, .978 and .974. A finished run of another family ranks the probes as well as the look at N = 64 and better at N = 256; it costs 250 updates against the look's one averaged gradient. The look does not beat this rival on ranking alone.

## Thu 2026-12-17 19:55 EST: why the run follows the look, read: the rest carries the agreement too (development, exploratory)

split.json (Explorer job 12693338; sha256 128d855a1573026f...), read on the 359 probes (outcome: the N = 256 AdamW runs' median, solved .655). The projection on the look's direction holds .025, .035, .024, .019 and .015 of the change's squared length at updates 16, 32, 64, 128 and 250 (coefficient 1.7 to 4.2 marks). Spearman correlation of each part's margin change with the full run's: projection .73, .57, .40, .45, .41; rest .57, .93, .97, .99, .99. ROC area for the final outcome, from each part's margins: full .854, .970, .975, .979, .975; projection .840, .875, .888, .898, .906; rest .807, .955, .968, .975, .977. The second expectation fixed beforehand holds: after update 16 the rest carries the full run's ordering, and the projection does not (correlation under .8). The projection alone still ranks the outcomes at .84 to .91 with 2 to 4 percent of the change: the look's direction and the other directions move the same prompts.

## Thu 2026-12-17 20:28 EST: two checks of the mechanism note, read (development, exploratory; marks fixed in the note, theory_v28.md sha256 d47f9353c4b1..., before either was computed)

A caveat on the split entry above: the look's direction comes from about 2,048 replies, and on record the halves' cosine at 49,152 replies is .71. If the signal share falls as one over the replies, the look holds about .09 signal (an extrapolation, not a measurement). Then the rest still contains most of the run's part along the true mean gradient, and the split does not by itself show that other directions carry the agreement. To be settled by the split redone on the pooled mean.

Substitution (split.json, 359 probes): the standard deviation over probes of full − rest against that of proj − start: ratio 1.25, .92, .63, .46, .44 at updates 16, 32, 64, 128, 250; correlation .81, .00, .15, −.10, .10. Mark: one path that levels off predicts a ratio of at most .5 from update 32; first order predicts ratio and correlation near 1. First order is rejected (correlation near zero from update 32); the one-path mark is met only from update 128.

Patterns across disjoint looks (grams_k16.npz, q_push rows 9 and 10, first-order margin speeds of the 359 probes under looks from disjoint replies): correlation .910 (Spearman .898); spreads 1.91 and 1.07. Mark: at least .8; under .5 rejects a shared pattern at the start. Met. All 16 stored rows correlate at .86 or more.

## Thu 2026-12-17 20:31 EST: the mechanism note's nested-flips check, read (development, exploratory; mark fixed in theory_v28.md before)

traj.json and split.json, 359 probes (one starts just above zero, at .13; the note said all below). Flipped sets (margin above zero) for the look at marks 2, 4, 8, 16, 24, 32, the run and the rest at updates 16, 32, 64, 128, 250; for the 85 pairs from different families, the share of the smaller set inside the larger. Mark: at least .9 expected; below .8 rejects the one-path claim. Read: median .898, lowest .625; 43 pairs below .9 and 7 below .8 (median chance .574). By family: run and rest median .950 (lowest .875); look and run .890 (lowest .739); look and rest .878 (lowest .625). The pairs below .8 involve the look at mark 32 or mark 2. By its own mark the strict one-path claim is rejected; the flips are nested well above chance but not as tightly as it says.

## Thu 2026-12-17 22:13 EST: math base rates and a training check (development, exploratory; DAPO-Math-17k, the English whole-number problems, 14,093; no forecast was made)

Base rates, 8 replies a problem, thinking off (problems read / share right in one reply / never right in 8 / of those, all 8 answered / replies cut at the limit): Qwen3-1.7B at 2,048 tokens 800 / .270 / .469 / .17 / .318; at 4,096 200 / .289 / .365 / .67 / .061. Qwen3-4B at 2,048 800 / .399 / .354 / .11 / .357; at 4,096 200 / .471 / .240 / .40 / .104. At 2,048 tokens most never-right problems are cut off; at 4,096 most are answered. Training check (GRPO, LoRA, AdamW, 16 prompts of 8 replies, 40 updates, 2,048 tokens; greedy, 200 held-out problems): Qwen3-1.7B at lr 2e-5 .305 to .300 to .310 (updates 0, 20, 40), at 5e-5 .305 to .285 to .305; Qwen3-4B at 2e-5 .395 to .395 to .410, at 5e-5 .395 to .400 to .395. Training reward over the first and last ten updates .25 to .31 (1.7B) and .40 to .44 (4B). No held-out gain in 40 updates. Runs at 4,096 tokens did not get far: 1.7B about 7 minutes an update on an A100 (8 updates, no evaluation after the start), 4B out of memory. Copy of all outputs: the paper repository's local archive, m_final.tgz sha256 bdf75428d6c08edb...

## Fri 2026-12-18 01:41 EST: the clean split, read (development, exploratory; marks fixed in theory_v28.md check 1 before; replaces an earlier attempt on another seed's LoRA A, which was void because directions on different A do not compare)

Signal share of a mean of 2,048 replies, from the earlier noise job's printout: .11 (mark: .05 to .2; met). Direction: the mean gradient pooled over 36,864 replies on the training run's own LoRA A (the seed-7 measuring run, 4,096 replies, which holds the look's own sample, and two new measuring runs with prompt seeds 11 and 12; meas_lora7.py, split3.py, Explorer 12695923, 12695924, 12698392; split_clean.json sha256 0a5f71185a02e3fb...). Its cosine with the look .67 (inflated by the shared sample). The run's cosine with it at updates 16, 32, 64, 128, 250: .26, .28, .23, .20, .17 (with the look: .16, .19, .16, .14, .12); share of the change's squared length .065, .077, .051, .039, .029: two to three times the look's, not the nine times that noise alone would give. Spearman of each part's margin change with the full run's: projection .80, .68, .51, .54, .49; rest −.07, .82, .94, .95, .98. ROC area for the outcome: full .854, .970, .975, .979, .975; projection .871, .907, .918, .925, .932; rest .773, .932, .966, .971, .977. Mark: the rest near .80 means the mean gradient carries the agreement; above .95, other directions do. Read: at update 16 the mean gradient carries it (rest .77); from update 64 the rest does (above .95). The run starts along the mean gradient and leaves it, and the directions it takes move the same prompts in the same order.

## Fri 2026-12-18 01:43 EST: the look on code (MBPP), fixed before its runs (development, exploratory)

Task: MBPP, 970 problems (4 whose reference solution fails its own tests dropped), kind code, unit tests run in a fresh interpreter. Qwen3-4B, thinking off, 1,024 tokens. Probes: 150 problems that 8 replies never got right (answered in at least half), split seed 0; 820 to train on. Training runs: GRPO, LoRA, AdamW lr 5e-5, 16 problems of 8 replies an update, 100 updates, seeds 1 (done before this entry: probes solved .007, .080, .140, .173, .180 at updates 0, 25, 50, 75, 100), 2 and 3. Outcome per probe: its greedy reply passes at update 100 in at least two of the three seeds.
The look: a measuring run (lr 0, 16 updates of 16 problems of 8 replies, 2,048 replies, seed 5) gives the mean gradient; numeric.py look moves the weights 1, 2, 4, 8 and 16 updates along it (--like 5e-5) and samples 16 replies to each probe. Score per probe: its share of passing replies averaged over marks 2, 4, 8 and 16. Judged by ROC area against the outcome. Rivals, read the same way: the same look along a random direction of the same length (--random); 64 more replies from the starting model (share passing). Reported whatever it shows; no threshold. If no probe or every probe is solved by the outcome rule, void.

## Fri 2026-12-18 01:54 EST: does the look add anything beyond difficulty? (development, exploratory; no marks fixed beforehand; asked by two theory reviews)

difficulty_read.py on the 359 probes: the look's stored forecast, the start margin, the Llama-3.1-8B run's solve time (never: lowest); outcome the Qwen AdamW runs' median solved by 250. ROC areas at N = 64 / N = 256: look .938 / .916, start margin .797 / .802, Llama .943 / .956. The look within quintiles of the start margin (weighted) .915 / .894. Within the probes Llama solves early (135), late (112) and never (112): .808, .858, .982 / .831, .845, .778. Ten-fold cross-validated logistic models, 20 fold draws: start margin and Llama .917 / .946; with the look added .925 / .950 (gain +.007, range +.001 to +.013 / +.004, range −.000 to +.010). The look is not the start margin, and it ranks within Llama's strata, but beside Llama's order it adds little: which probes are solved is largely a property of the prompts that a finished run of another family also reveals. The look's case rests on cost (one averaged gradient against a 250-update run of another model), not on information Llama's run lacks.

## Fri 2026-12-18 02:20 EST: Adam's share of the small cosine, read (development, exploratory; mark fixed in theory_v28.md check 6 before)

adam_cos.py (Explorer 12702401) on the N = 256 measuring run (64 updates, 8 blocks of 8 updates, 2,048 replies a block), in LoRA B coordinates: cosine of a block's raw mean gradient with the Adam-scaled direction (m / sqrt(v)) of the same replies .564 to .617, mean .599. Mark: at most .3 expected. Not met: Adam's rescaling alone accounts for a factor of about 1.7 in the cosine, not for the cosine of .12 to .19. Between different blocks: raw .120, Adam .101 (in line with the signal share of .11 for 2,048 replies).

## Fri 2026-12-18 02:21 EST: probe-space agreement along the run, fixed before its numbers (development, exploratory; asked by two theory reviews)

kappa.py (sha 011fdf9dbda9; Explorer 12702497 -> kappa.json). At the seed-7 run's checkpoints 0, 16, 32, 64, 128: the probes' margin response to a symmetric step one look-mark long along the run's next increment (to the next checkpoint), the look (2,048 replies), the pooled mean gradient (36,864 replies, same A) and a random direction; kappa = cosine of two responses over the 359 probes; beside each pair's cosine in merged weights. Mark (from the review): the shared-pattern account is supported if kappa between the increment and the look or the pooled gradient is at least .8 at every checkpoint while their weight cosine is at most .3; refuted at the checkpoints where kappa falls below .5. The random direction's kappa with the others is reported as the floor.

## Fri 2026-12-18 02:53 EST: probe-space agreement along the run, read (development, exploratory; mark fixed in the entry before)

kappa.json (sha256 b5f5bb52c58cc701...; reader kappa_read.py). Kappa of the run's increment with the look / the pooled mean gradient, and their merged-weight cosines, at checkpoints 0, 16, 32, 64, 128: .370 / .406 (weights .159 / .255); .930 / .947 (.142 / .183); .847 / .882 (.038 / .049); .130 / .025 (.031 / .037); .744 / .693 (.025 / .028). Look with pooled .96, .97, .96, .86, .90 (weights .67). Every pair with the random direction between −.15 and +.12. Mark: support needs at least .8 at every checkpoint; below .5 refutes there. Not supported as stated: it holds at updates 16 and 32 (where the run takes half the probes past the flip, with weight cosines down to .04), fails at the start (.37 to .41) and at update 64 (.03 to .13, refuted there), and is partial at 128 (.69 to .74). The look and the pooled gradient keep one response pattern at every checkpoint (.86 to .97) while the run's increments share it only in some phases.

## Fri 2026-12-18 06:13 EST: the look on code (MBPP), read (development, exploratory; rule and reader mbpp_gate_read.py fixed before the runs)

All outputs: the paper repository's local archive, nat_gate.tgz sha256 56813d8c743f8ff0... Probes solved at update 100: seed 1 27, seed 2 15, seed 3 20 of 150; outcome (two of three seeds) 16. ROC area, primary: the look .914, the random direction .619, 64 more start replies .606. Bootstrap over probes (4,000 draws, 95%): look .835 to .971; random .490 to .753; start replies .478 to .739; look less start replies +.179 to +.434; look less random +.164 to +.429. By mark: the look's share of passing replies .047, .112, .181, .180, .050 at marks 1, 2, 4, 8, 16 (areas .664, .881, .905, .873, .764); the random direction's .018 to .022 at every mark. Against each seed alone: .919, .884, .863 (start replies .625, .654, .660). Not void. On a natural reward with real unit tests, the look ranks which never-solved problems training will fix well above sampling the starting model 64 more times. Caveats: 16 positives; one model; the start-replies rival is the cheap one, and the stronger rivals (another family's run, a short probe run) are not yet run on MBPP.

## Fri 2026-12-18 06:22 EST: the look against an equal-cost short run and a shuffled-reward step on MBPP, fixed before their runs (development, exploratory; asked by the round-16 panel)

Same probes and outcome as the MBPP gate (16 of 150 solved in two of three seeds). Code icml-math 5744c5a (numeric.py --end-sample, --shuffle-reward).
(1) Equal-cost short run of the same model: GRPO, LoRA, AdamW 5e-5, 16 updates of 16 problems of 8 replies (2,048 replies, as the look's measuring run), seeds 11, 12, 13; then 64 replies to each probe from the final weights. Score per probe: share passing. The look spends the same 2,048 replies and 4 marks x 16 = 64 replies a probe. Primary: the look's area (the gate's score) less each short run's, with a paired bootstrap over probes (4,000 draws, 95%); the look beats the short run if the interval of the difference lies above zero for the mean of the three short runs' areas' differences; ties if it holds zero; loses if below.
(2) Shuffled-reward step: a measuring run as the gate's (seed 5, lr 0, 16 x 16 x 8) with the batch's rewards dealt to its replies at random; numeric.py look along it at marks 1, 2, 4, 8, 16 with 16 replies a probe; scored as the look. If its area is within .05 of the look's, the look's ranking does not depend on the reward (sharpening).
(3) The starting model's greedy pass on each probe (the training runs' update-0 evaluation), reported with the probes it passes set apart.
Reported whatever they show. Cost of each method reported in replies and GPU-minutes.

## Fri 2026-12-18 06:45 EST: a rival from another model family on MBPP, fixed before its run (development, exploratory; asked by the round-16 panel)

Same probes and outcome as the MBPP gate (150 Qwen3-4B probes; 16 solved in two of three seeds). Rival: one training run of Llama-3.1-8B-Instruct on the same 820 training problems with the Qwen runs' settings (GRPO, LoRA, AdamW 5e-5, 100 updates of 16 problems of 8 replies, 1,024 tokens, evaluations at 0, 25, 50, 75, 100), seed 1, then 64 replies to each probe from its final weights (--end-sample 64). Score per probe: Llama's share passing. Judged by ROC area against the Qwen outcome, beside the look's (.914). Primary: the look's area less Llama's, paired bootstrap over probes (4,000 draws, 95%): above zero, the look beats it; holding zero, ties; below, loses. Secondary (exploratory, as on CodiEsp): cross-validated logistic ROC area of the starting model's 64-reply share plus Llama's score, with and without the look's score added (5 folds, repeated 20 times). Also reported: Llama's greedy pass at update 100, and its cost in GPU-minutes against the look's. Reported whatever it shows. Void if Llama's training does not raise its own held-out pass rate between updates 0 and 100.

Clarification (06:45 EST, before the run is sent): the training run evaluates only the 150 probes, which it never trains on; so "its own held-out pass rate" in the void rule above means Llama's greedy pass rate on those 150 probes at updates 0 and 100.

## Fri 2026-12-18 07:05 EST: the probe-space bound's checks on archived data, fixed before they are computed (development, exploratory; asked by the theory note v29 and its two reviews)

Data: kappa.json (responses to symmetric one-mark steps at checkpoints 0, 16, 32, 64, 128; increment lengths in marks) and split_clean.json (margins at the start and at 16, 32, 64, 128, 250), the 359 probes of fig1_data.json, the seed-7 run. Increment image b_k = increment response times its length in marks; look image a_k = response to the look's fixed start direction at checkpoint k; curvature e_k = margin change over the increment less b_k.
(a) Centring: kappa recomputed as a Pearson correlation (centred over probes), increment against look and pooled, at each checkpoint, beside the uncentred value. If any differs from the uncentred by more than .2, the phase reading is restated on centred values.
(b) Cumulative alignment K (weights |b_k|), and eps_obs = |M - c a0hat| / c with c = B K, over 16 to 64 and over 0 to 250. Marks (theory v29, check 1): over 16 to 64, K at least .85 and eps_obs at most .5 expected; eps_obs at least 1 refutes the phase claim. Over 0 to 250, K below .71 expected; if not, the 64 to 128 image is too small to matter and the collapse is dropped as a phase.
(c) Drift d_k = |a_k/|a_k| - a_0/|a_0|| at 16, 32, 64, 128: at most .45 at 16 and 32 expected; at least 1 at either refutes "the run follows the start's image" there. Curvature sum |e_k| / (B K) over 16 to 64: above .5 expected; at most .25 makes a finer-checkpoint rerun unnecessary.
(d) Descriptive: the share of probes whose margin crosses zero (either way) after update 32, and the run's margins at 32 as a ranking of the outcome.
Each read centred and uncentred; reported whatever it shows.

## Fri 2026-12-18 07:06 EST: the probe-space bound's checks, read: the bound is vacuous and the phase claim against the start's image is refuted (development, exploratory; marks fixed in the entry before; reader bound_read.py sha256 43f6d9dd5169)

(a) Centring changes kappa by at most .04 (centred, increment against look/pooled: .389/.425 at 0, .916/.938 at 16, .808/.852 at 32, .116/.013 at 64, .747/.694 at 128): the phase reading stands on centred values.
(b) Over 16 to 64, K .885 (look) and .912 (pooled), near the .85 mark, but eps_obs 1.110 and 1.109 (centred 1.124, 1.122): at least 1, so the claim that the run's margin change in this phase lies near a multiple of the start's look image is REFUTED; cos(M, a0) is only .182 (centred .077). Over 0 to 250, K .667 and .650 (below .71, as expected), eps_obs 1.005 and 1.012; cos(M, a0) .312.
(c) Drift of the look's image from its start value: .867 at 16, 1.396 at 32, 1.395 at 64, 1.488 at 128 (pooled .888, 1.412, 1.423, 1.458): at least 1 at 32, so "the run follows the start's image" is REFUTED from update 32. Curvature over 16 to 64: .966 (pooled .938), above .5, as expected.
(d) 19.8% of probes cross zero after update 32 (past zero: 49.9% at 32, 61.3% at 250); the run's margins at 32 rank the outcome at .970.
Read: each increment shares the image of the look's direction read at the current weights (kappa .85-.95 at 16 and 32), but that image turns away from the start's (cosine about .02 by 32), and the run's total margin change is nearly orthogonal to the start's image. The start look forecasts the outcome by ranking (with the start margins), not because the run's margin change follows its image. The section's Proposition 1 is correct but certifies nothing on this run.

## Fri 2026-12-18 07:13 EST: is the look's probe pattern forced by the Jacobian on the gradient span? Fixed before its run (development, exploratory; asked by the theory v29 review)

At the start weights (LoRA A of seed 7), the probes' margin images (symmetric one-mark steps, as kappa.json) of: the 24 block-mean gradients of the three seed-7-A measuring runs (8 blocks each; 512 replies a block in the seed-7 run, 2,048 in d11 and d12); each block's deviation from the pooled mean of all three (sampling noise only); the pooled mean; 4 random directions. Each direction scaled to one look-mark in merged weights. Script round16/blocks.py (sha256 7663598cba79), Explorer, code 7a0f0517; 359 probes of fig1_data.json; images centred over probes.
(1) Spectrum of the 24 block images (each scaled to unit length): top component's share of the squared singular values at least .8 with sigma2/sigma1 at most .3 supports a near-rank-one pattern on the gradient span; a share at most .5 refutes it.
(2) The deciding read: the mean cosine of the 24 noise-deviation images with the pooled mean's image. At least .5: the pattern is forced by the probe Jacobian on the span of policy gradients (noise moves the probes the same way), and the looks agree for that reason; at most .2 (as random directions): the pattern comes from the mean gradient's signal, and the looks agree because each holds enough of it; between: mixed.
(3) Reported: the random directions' cosines with the pooled image; each image's ROC area for the outcome; the deviations' weight cosines with the pooled mean.

## Fri 2026-12-18 09:31 EST: the look against the equal-cost short run on MBPP, read: the look BEATS it (development, exploratory; rule fixed in the 06:22 entry; reader mbpp_rivals_read.py sha256 6fd91fb94b5c, written before the results)

Short runs (Qwen3-4B, 16 updates of 16 problems of 8 replies, lr 5e-5, seeds 11, 12, 13; 64 replies a probe from the final weights; configs checked): ROC areas .744, .743, .783 (mean .756); share of probe replies passing .081, .057, .080. The look: .914. PRIMARY, look less the mean of the three, paired bootstrap over probes (4,000 draws, 95%): +.043 to +.285, above zero: the look BEATS the equal-cost short run of the same model. (3) The starting model's greedy reply passes 1 probe, not among the 16 solved; without it: look .914, short runs .759.
(2) The shuffled-reward look is not yet read: its measuring run ran out of memory on a 40 GB A100 (12705061) and was resent on an H200 (12706664, look 12706665); the primary does not depend on it. The reader was run with the look's own file in its place and those lines discarded.

## Fri 2026-12-18 09:58 EST: the look against a finished Llama-3.1-8B-Instruct run on MBPP, read: the look BEATS it (development, exploratory; rule fixed in the entry of 07:00 and its clarification; reader mbpp_llama_read.py sha256 ffc6cdbd7dc7, written before the results)

Llama run (config checked: 100 updates of 16 x 8, lr 5e-5, seed 1, 1,024 tokens; Explorer 12705239, 54.6 minutes on one GPU): greedy pass on the 150 probes .127 at update 0, .147, .180, .233, .213 at 25-100: training raised it, so not void. Its end share passing (64 replies a probe) mean .213.
ROC areas for the Qwen outcome (16 of 150): the look .914; Llama's end share .839; Llama's greedy pass at 100 .800; the starting model's 64 replies .606.
PRIMARY, look less Llama, paired bootstrap over probes (4,000 draws, 95%): +.003 to +.170, above zero: the look BEATS the finished Llama run (narrowly at the lower end).
SECONDARY (cross-validated logistic, 5 folds x 20): start64 + Llama .777; adding the look .882, a gain of +.104 (on CodiEsp the look added .007/.004 beside Llama).

## Fri 2026-12-18 10:09 EST: the shuffled-reward look on MBPP, read: not within .05 by its mark, but the difference is not resolved (development, exploratory; rule fixed in the 06:22 entry; reader mbpp_rivals_read.py sha256 6fd91fb94b5c)

Measuring run with each batch's rewards dealt at random to its replies (config checked: lr 0, 16 x 16 x 8, seed 5, shuffle on; resent on an H200 as 12706664 after the first ran out of memory; look 12706665). ROC area .828 (.830 without the start-greedy pass), against the look's .914: .086 lower, so by the fixed mark (within .05) the look's ranking is not attributed to sharpening. But the paired interval of the difference, -.029 to +.208, holds zero, and a step that does not see which replies passed still ranks the outcome at .828, above the equal-cost short runs (.756). Read: most of the look's ranking on MBPP survives losing the reward's assignment to replies; what the reward adds, about .09, is not resolved by 150 probes with 16 solved. Any claim that the look reads "what the reward teaches" must carry this.

## Fri 2026-12-18 10:27 EST: the gradient-span test, first run: (1) read; (2) VOID by my scaling error, rerun (development, exploratory; marks fixed before)

(1) The 24 block images (unit length, centred over the 359 probes): top component's share .529, sigma2/sigma1 .450, next shares .107, .069, .055, .049: between the marks (not near rank one, not refuted). Their cosine with the pooled image: mean .621, range -.161 to .939. Random directions' cosine with it: .036, -.014, .093, .140. ROC areas: pooled image .699, blocks' mean .627, random .497-.577.
(2) VOID: blocks.py divided each block's sum by replies x updates instead of updates (block_sum holds a sum of per-update mean gradients, as push.pooled_mean reads it), so each block mean came out 256 times too small and every "deviation" was minus the pooled mean (weight cosine -1.000; image cosine -.979). The block images in (1) are scaled to unit length and unaffected. Fixed (blocks.py sha256 4b3defd5ca32); the deviation images are recomputed by the same job with their old entries removed; the marks stand.

## Fri 2026-12-18 11:06 EST: reward-free sharpening rivals on MBPP, fixed before their runs (development, exploratory; asked by the round-17 panel)

Same probes and outcome as the MBPP gate (16 of 150 solved). Rival: the starting model sampled at a lower temperature, 64 replies a probe (numeric.py look --at 0 --heat T --n 64, which does not move the weights), at T = .5 and T = .7; score: share passing. Judged by ROC area beside the look (.914) and the shuffled-reward look (.828); the look less each, paired bootstrap over probes (4,000 draws, 95%): above zero, the look beats it. Cost: 64 replies a probe, no gradient. Reported whatever it shows.

## Fri 2026-12-18 12:57 EST: the gradient-span test, read: the look's probe pattern comes from the signal, not from the Jacobian on the noise (development, exploratory; marks fixed before; blocks.py sha256 4b3defd5ca32 after the scaling fix; blocks.json sha256 4fc04a9e9f40c595; reader blocks_read.py sha256 494696eada9d)

(2) The 24 noise-deviation images (block mean less the pooled mean, one look-mark each, centred) have mean cosine .000 with the pooled image (per run .137, -.249, .112; range -.905 to .877): at most .2, so by the mark the pattern comes from the mean gradient's signal; sampling noise does not move the probes the pooled way on average. Their ROC areas average .499 (random directions .497-.577; pooled .699). Their weight cosine with the pooled mean averages .012.
Not marked, reported: the deviation images are not random either: the top component of the 24 holds .404 of their squared length (blocks .529), and their pairwise cosines average -.032; single deviations can align strongly with the pooled image or against it (|cos| up to .9).
(1) stands as read before: block images top share .529, sigma2/sigma1 .450, between the marks.
Read: two looks agree in probe space because each holds enough of the same signal, not because the Jacobian forces every gradient direction onto one pattern. Reviewer C's rank-one premise is not supported (between the marks), and its "forced" reading is refuted by (2).

## Fri 2026-12-18 13:23 EST: reward-free sharpening rivals on MBPP, read: the look BEATS both (development, exploratory; rule fixed in the entry before their runs; reader mbpp_heat_read.py sha256 95f226f6167f)

The starting model at a lower temperature, 64 replies a probe, no weight change: T = .5, ROC area .501 (share passing .009); T = .7, .572 (.014). The look less each: +.302 to +.509 and +.218 to +.462: BEATS both. The shuffled-reward look less each: +.196 to +.456 and +.089 to +.411. Read: the shuffled-reward step's .828 is not sharpening of the starting model's own replies by lower temperature; moving the weights along a gradient of the model's own replies, whichever passed, carries what lower-temperature sampling does not.

## Fri 2026-12-18 13:43 EST: a gradient-only rival on MBPP (the reference solution's log-probability along the look's step), fixed before its run (development, exploratory; asked by the round-17 panel)

Same probes and outcome as the MBPP gate (16 of 150 solved). The weights move exactly as the look moves them (the gate's measuring run, --like 5e-5, marks 0, 1, 2, 4, 8, 16), but nothing is sampled: per probe, the mean per-token log-probability of MBPP's reference solution as a reply ("```python", the code, "```"; mbpp_ref.json sha256 d7cc3197aa878929). Script round16/refshift.py (sha256 0d08822295de).
Primary score: the change from mark 0, averaged over marks 2, 4, 8 and 16 (the look's marks). Judged by ROC area beside the look (.914); the look less it, paired bootstrap over probes (4,000 draws, 95%): above zero, the look beats it; holding zero, ties; below, loses. Also reported: the level at mark 0 (the reference's likelihood under the starting model, a difficulty rival) and the level averaged over marks 2-16; cross-validated logistic of start64 + the primary score, with and without the look (5 folds x 20).
Reported whatever it shows.

## Fri 2026-12-18 14:50 EST: the reference log-probability rival on MBPP, read: the look BEATS it; the rival is at chance (development, exploratory; rule fixed in the entry before; refshift_mbpp.json from Explorer 12710525, 3.6 minutes on one A100; reader refshift_read.py sha256 23cd0b71d6c3, written before)

Mean per-token log-probability of the reference solution by mark (0, 1, 2, 4, 8, 16): -3.568, -3.509, -3.425, -3.263, -3.175, -3.093: the step raises it, but its change does not rank the outcome. ROC areas: PRIMARY shift (marks 2-16 less 0) .494; level at 0 .532; level over marks 2-16 .525; shift at single marks .464-.540. The look less the shift: +.260 to +.578: the look BEATS it. Cross-validated: start64 + shift .380; adding the look .883.
Caveat: MBPP's reference solutions are far from the model's own replies in style (about -3.6 nats a token), so this reads the step's effect on one foreign reply, not on what the model would write; with no passing reply of the model's own for an always-failed probe, the look's sampling is what supplies one.

## Fri 2026-12-18 17:53 EST: LeetCode base rates (development, descriptive; no forecast made)

Task: LeetCodeDataset (newfacade, Apache-2.0; train and test files), as code rows in MBPP's layout (round16/lcd_prep.py; the prompt shows the shortest assert of the problem's check(), the full check runs for scoring): 2,869 problems, 2,752 kept, 117 dropped because their reference completion fails its own tests (lcd.jsonl sha256 4bba94887de72bad). Qwen3-4B, thinking off, 8 replies, 1,024 tokens (Explorer 12711767, 2.4 h on one A100): right in one reply .444; never right .363 (998 problems), of those every reply answered .89 and at least half 1.00; cut at the limit .012; mean 259 tokens. Never right by difficulty: Easy .155 (of 671), Medium .350 (1,442), Hard .610 (639). Read: a clean task with real failures, and enough never-right problems for several hundred probes.

## Fri 2026-12-18 18:13 EST: LeetCode split, and a training check on development probes only, fixed before its run (development)

Split (round16/lcd_split.py sha256 1abe095f4792): the 994 problems never right in 8 replies with at least half answered, in an order from seed "lcd-split/0": the first 150 are development probes (split_lcd_dev.json sha256 40dced9d5b60918e), the next 400 held-out probes (split_lcd_held.json sha256 35ee19b6b1f819f7); the other 2,202 problems are trained on (the same list in both files). The 400 held-out probes are not evaluated, sampled or looked at in development: no run reads them until a protocol fixes their test.
Training check: Qwen3-4B, GRPO, LoRA, AdamW 5e-5, 16 problems of 8 replies an update, 100 updates, 1,024 tokens, seed 1; greedy replies to the 150 development probes at updates 0, 25, 50, 75, 100. Purpose: whether training solves always-failed LeetCode problems by transfer at all, and at what rate, to size the held-out test. No forecast; reported whatever it shows.

## Fri 2026-12-18 19:01 EST: a caveat on the MBPP short-run result, and the matched short run, fixed before its runs (development, exploratory; raised by the protocol v4 review)

Caveat on the entry of 09:30 (look beats the equal-cost short run): the look is scored at four weight states (marks 2, 4, 8, 16; 16 replies each) and the short run at one (update 16; 64 replies). The look's area at single marks (read now, exploratory): .664 (1), .881 (2), .905 (4), .873 (8), .764 (16). At mark 16 alone it is about the short runs' .756. So the H1 reading on MBPP rests on the look reading earlier, shorter steps that the short run was not read at; until the matched rival below is read, it stands only with that caveat.
Matched short run: the same three seeds (11, 12, 13) and settings, run for 2, 4 and 8 updates, each then sampling 16 replies a probe (--end-sample 16); with the first 16 of the 64 replies at update 16 already on record (same seeds). Score per probe: the mean share passing over updates 2, 4, 8, 16 (64 replies, as the look). Primary: the look's area (.914) less the mean over seeds of this score's area, paired bootstrap over probes (4,000 draws, 95%): above zero, the look beats the matched short run; holding zero, not shown to differ; below, loses. Runs of a seed share their first updates only up to GPU nondeterminism; reported.

## Fri 2026-12-18 20:41 EST: the LeetCode training check, read: c = 12, below F30; protocol v4 draft's fallback step 2 (development; rule fixed in protocol/v4/PROTOCOL_DRAFT.md, bbf7baa, committed while the check ran; script round16/lcd_c.py sha256 af98aeb14716, written before the result)

Check (Explorer 12714432; Qwen3-4B, 100 updates of 16 x 8, lr 5e-5, seed 1; about 2 h on one A100): greedy pass on the 133 development probes kept by deduplication (dedup_lcd.json: 17 of 150 removed; held-out 359 of 400 kept) at updates 0, 25, 50, 75, 100: .008, .030, .045, .068, .098. One passed at update 0 and is not counted. c = 12. E[m] = 12 x 359/133 x 48/62 = 25.1. F30 = 15, F16 = 8: c is in [F16, F30), so step 2: a fresh 200-update check on development probes only (seed 1, same settings, evaluations every 25), whose count at update 200 is c200; if c200 >= 15, the held-out outcome runs and Llama train for 200 updates.

## Fri 2026-12-18 20:43 EST: the look against one whole independent training run on MBPP (development, EXPLORATORY: no rule fixed before; prompted by the protocol v4 round-2 review's cost point)

The review notes that on LeetCode the look costs about 3.3 times a whole 100-update training run, so "train once" is a rival. On MBPP, for each of the three training seeds in turn: target = solved (greedy pass at update 100) in both other seeds (8, 11 and 11 of 150 positive); the look's area (gate score) against this seed's own greedy pass at updates 25, 50, 75, 100. Look .998, .918, .940; the seed's greedy pass at update 100 .867, .789, .771 (at 75: .937, .937, .862; at 25: .854, .807, .653). Read, exploratory and on few positives: a whole independent run's binary end state predicts which problems other seeds fix less well than the look does. Not tested here: a whole run read by its sampled share (as the short runs and Llama were). Protocol v4 will add the independent whole run, read both ways, as a rival fixed before the held-out runs.

## Fri 2026-12-18 21:14 EST: the matched short run on MBPP, read: the look BEATS it (development, exploratory; rule fixed in the entry before its runs; reader mbpp_matched_read.py sha256 121aa5a6a522, written before the files were opened)

Short runs read as the look is read (16 replies a probe after updates 2, 4, 8 and 16; configs checked). Areas by update (2, 4, 8, 16): seed 11 .533, .678, .786, .769; seed 12 .544, .591, .658, .718; seed 13 .557, .564, .617, .771. Matched scores .798, .745, .788 (mean .777). The look .914. PRIMARY, look less the mean of the three: +.037 to +.251: the look BEATS the matched short run. The caveat of 21:13 (look read at more weight states) is answered: read at the same updates, training's own short path ranks lower than the look's step at every update, and the look's mark 4 alone (.905) is above every short-run update.

## Fri 2026-12-18 21:28 EST: a caveat on every bootstrap reading above (development)

A null calibration of protocol v4's reader (500 synthetic sets with look and rival drawn from one distribution, 20 solved of 390, many ties at zero) found the paired percentile bootstrap reads "beats" in .056 of sets against a nominal .025. The MBPP readings above (short run, matched short run, Llama, temperatures, reference shift) used the same unstratified percentile bootstrap on 16 solved of 150, so their "beats" may be anti-conservative. They will be re-read with a paired permutation test (scores swapped within probe, 4,000 permutations) once its calibration passes; until then, read them with this caveat. Results whose interval ends far from zero (temperatures, reference shift) are unlikely to change; Llama (+.003 lower end) and the matched short run (+.037) may.

## Fri 2026-12-18 21:55 EST: the MBPP readings re-read with a calibrated test (development, not fixed before the runs)

The caveat above, resolved. Protocol v4 draft 4's one-sided paired permutation test (probes swapped alone, 4,000 permutations, seed 1, "beats" if p < .025) passed its null calibration (family rule: "beats" .032, .020 and .024 at three seeds, .025 pooled over 1,500 sets; nominal .025). Re-read with it, on the same scores (script mbpp_perm_read.py in the paper repository's private folder, sha256 2ea2a4e7c15d…), 150 probes, 16 solved, the look's area .914:

| rival | its area | look less it | p (look better) | reading |
|---|---|---|---|---|
| end-only short runs, mean of seed areas | .756 | +.157 | .035 | does not beat |
| matched short runs, mean of seed areas | .777 | +.137 | .055 | does not beat |
| Llama end share | .839 | +.075 | .077 | does not beat |
| shuffled-reward look | .828 | +.086 | .137 | does not beat |
| temperature .5 | .501 | +.413 | .003 | beats |
| temperature .7 | .572 | +.342 | .006 | beats |
| reference shift | .494 | +.420 | .0002 | beats |

(Three-seed rivals: the look is paired with each seed and a swap exchanges its score with every seed's at once. Averaging the seeds' scores first gives stronger rivals, .809 and .835, and p .109 and .164.)

So the earlier "beats" against the short runs and Llama came from an anti-conservative interval. With 16 solved, MBPP leaves them unresolved. The look's lead is positive against every rival, and it beats only the reward-free sampling rivals and the reference shift. Protocol v4's power figures were computed for the bootstrap and must be recomputed for this test before the lock.

## Fri 2026-12-18 22:50 EST: two more MBPP rivals re-read with the calibrated test (development, not fixed before the runs)

The same re-reading as the entry above (mbpp_perm_read.py, now sha256 38c4f2e45ef6…), for the two rivals it left out: the random direction (area .619; look less it +.295; p .0075) and 64 more starting replies (area .606; +.308; p .0072). The look beats both. So on MBPP at 16 solved, by this test, the look beats every rival that does not train (64 more starting replies, the random direction, temperatures .5 and .7, the reference shift) and no rival that does (the short runs, Llama), nor the shuffled-reward look.

## Sat 2026-12-19 02:41 EST: the 200-update LeetCode check, read (development probes only)

Explorer 12716272 (code math-0ca3ef6, seed 1, 200 updates, the 2,202-problem training set of draft 4) completed in 5 h 35 min. It is report-only under protocol v4 draft 5 onward (step 1: H = 100).

- **c₂₀₀ = 0** on the 137 kept development probes (0 on draft 4's 133), because **training collapsed**. The gradient norm was .05 to .16 to update 170, 3.5 at update 180, and about 0 from 190; from update 190, 97 to 100% of training replies ran to the 1,024-token limit with no answer. At update 200 only 2 of 150 development probes got a greedy answer.
- Greedy passes on the kept 137, by update: 0: 1; 25: 9; 50: 9; 75: 13; 100: 11; 125: 8; 150: 12; 175: 14; 200: 0. Its update-100 count (passed at 100, not at 0) is 11, against 12 in the 100-update check.
- **Lengthening before the horizon.** Share of the 150 development probes whose greedy reply gave an answer, by update: this check .960, .940, .873, .733, .380 (updates 0 to 100); the 100-update check (12714432, code math-5744c5a, same seed and settings) .960, .953, .947, .900, .660. Training replies cut off at the limit, mean over updates 90 to 100: .251 here, .040 in the 100-update check.
- So the two checks diverged despite the same seed and settings (GPU nondeterminism, or the code change between 5744c5a and 0ca3ef6, which bounded passes by CPU time), and at H = 100 many greedy replies may be cut off rather than wrong. "Fixed at H" then partly measures length. Protocol v4 does not yet handle this; it goes to the next draft and review before the lock.

## Sat 2026-12-19 02:45 EST: a length check on development probes, rule fixed before its run

Why: in both LeetCode checks the greedy replies lengthen before update 100, often reasoning in comments inside the code block until the 1,024-token limit (development replies read: lcd-3339, lcd-1595, lcd-1938 at update 100). MBPP's greedy replies answer in .97 to 1.00 at every update. So "fixed at H" on LeetCode may partly measure whether the reply fits in 1,024 tokens.

Run: code math-185f9b4 (adds `--eval-max-new`: the same greedy evaluation also at a longer limit, written to evals_long/; training and the ordinary evaluations unchanged, tested). Seed 1, 100 updates, draft 5's training set (1,758 problems) and its 150 development probes, evaluations at 0, 25, 50, 75 and 100, at 1,024 and 4,096 tokens; A100 80 GB.

Read, on draft 5's 137 kept development probes, at each evaluation: the share answered and the count right under each limit; c (right at 100, not at 0) under each limit.

Decision for protocol v4 (development only; no held-out probe is read):
- If at update 100 the 4,096-token evaluation answers at least .90 of the kept development probes and its c is at least the 1,024-token c, the outcome's greedy evaluation at H uses 4,096 tokens (training, the look and every rival unchanged at 1,024), and the 1,024-token outcome is reported beside it.
- Otherwise the outcome stays at 1,024 tokens, and the paper reports the answered share at H beside every result and says that on LeetCode "fixed" partly means "fits in 1,024 tokens".
- Either way, this run's c is reported as the check in the locked training regime (round 4 review B's point); H stays 100 unless its c is below F16 = 4, in which case no held-out run is made.

## Sat 2026-12-19 08:43 EST: the length check read, by the rule fixed above

Explorer 12722391, COMPLETED in 4 h 53 min (code math-185f9b4, output evid/nat/train_lcd_dev_d5_s1_long). On draft 5's 137 kept development probes, greedy, share answered / count right:

| update | 1,024 tokens | 4,096 tokens |
|---|---|---|
| 0 | .956 / 1 | .978 / 0 |
| 25 | .942 / 4 | .942 / 5 |
| 50 | .891 / 9 | .912 / 11 |
| 75 | .788 / 12 | .803 / 15 |
| 100 | .620 / 16 | .664 / 16 |

c (right at 100, not at 0) is 16 under each limit.

Decision: at update 100 the 4,096-token evaluation answers .664 of the kept development probes, below .90. So the outcome stays at 1,024 tokens. The paper reports the answered share at H beside every result and says that on LeetCode "fixed" partly means "fits in 1,024 tokens". This run's c, 16, is the check in the locked training regime. It is at least F30 = 7, so H stays 100 (step 1; order H1, H3, H2).

Also seen: four times the room barely raises the answered share at update 100 (.620 to .664). The lengthening is not only a cut at 1,024: most unanswered replies stay unanswered at 4,096. At update 0 one probe passes at 1,024 and not at 4,096. The longer evaluation runs in batches a quarter the size (eval_batch // 4), and greedy decoding is not bitwise stable across batch sizes; the probe was not read further. This run's c (16) differs from the first 100-update check's (12, code 5744c5a). The two seed-1 runs already diverged (recorded above), so c varies between runs of the same regime by at least this much.
