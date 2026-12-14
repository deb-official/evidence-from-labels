# Protocol v3

Fixed before the runs. Everything below is decided before any v3 training run and before any of v2's training runs is
read. Wording rule for every text that cites it: "fixed before the runs", never "pre-registered". Dates and times are US
Eastern.

The numbers that depend on the setting's starting-model passes (the levels, every predicted time and ratio, the trap's
levels, the mixture's weight and the chance rates) are not in this file. The code this lock names computes them from the
passes before the lock, and the lock names the files that hold them (section 10): protocol/v3/predictions/family_a.json
and sgd_rate.json, with protocol/v3/runs.tsv filled from them. Numbers quoted below as "on development" come from CodiEsp's
development passes with Qwen3-4B. They show what the rules do and are not predictions.

## 1. What is tested

**The claim: take-off is set by p, not by N·p.** The time at which GRPO training starts to collect a sparse reward's
bonus is set by the starting model's share p of the paid set per item, not by the paid replies per update N·p:
- **on the dial (family A)**, it grows sub-linearly in 1/p, with the ratios the log clock gives from the starting model
  alone (log, or the root law, which four levels cannot tell from it), not near 1/p as the count and Lyu et al.'s
  exposure law give, and not flat;
- **across the group size G at 256 replies per update (family B)**, it does not change under AdamW, while under plain
  SGD it moves as the clock's group-size factor says;
- **across the replies per update N at G = 8 (family B)**, it does not fall as 1/N, as both N·p laws say. Under SGD the
  clock is flat in N at any noise. Under AdamW it is flat when the gradient's signal dominates its noise and goes as
  N^−1/2 when the noise dominates (AdamW divides by a root mean square that falls as 1/√N); the starting model's
  measured noise scale says which, before the runs (section 4).

The paper names the predictor "the log clock" and says that the dial alone cannot tell it from a root law or another
moderate monotone delay. The pair (the dial's form, the N dial's form) names the mechanism: log or root with N flat is
the clock with its signal dominant; root with N root is a step limited by its noise.

- The log form comes from the natural-gradient view of the GRPO step (Prop. B in the paper). The expected change of a
  reply's log-probability is η·π(c)·a_G(c), with a_G GRPO's group-standardized advantage. The paid class's log-odds
  against the passing unpaid class's then rise at a rate that is nearly constant while the class is rare.
- Flat in G comes from the optimizer. In every group with mixed rewards the squared standardized advantages sum to
  G − 1, whatever the reward (with the sample standard deviation this is the identity Σ(r − r̄)² = (G − 1)·s², up to
  the 1e-4 in the denominator). An optimizer that divides by the gradient's running root mean square therefore cancels
  the clock's group-size factor, to within √((G − 1)/G) and the ratio of the shares of mixed groups. The same division
  makes AdamW feel N when the noise dominates; plain SGD divides by nothing, so it feels G and not N.

**Prior work the claim stands beside.** That a sparse reward's escape time under a softmax policy gradient grows like
1/p, and under a natural-gradient or log-space step only like log(1/p), is published theory: Mei et al. (arXiv
2005.06392), Razin et al. (arXiv 2310.20703: time growing as the reward's spread shrinks, with Adam no cure), Mei and
Osband (arXiv 2605.11908). Predictable GRPO (arXiv 2606.30789) predicts by another argument that the mean trajectory
does not change with G. Lyu, Zhao and Qin (arXiv 2611.29651) forecast, before training, when GRPO starts to exploit a
pattern, from its exposure x, the rewarded replies per step (log t = 5.64 − 1.03·log x on their setting); their N is
fixed, so p and N·p are never separated. That the best batch size and an adaptive optimizer's response to it are set
by the gradient noise scale is known outside RL (McCandlish et al., arXiv 1812.06162; the square-root scaling rule for
adaptive methods, Malladi et al., arXiv 2205.10287). What v3 tests is which of p and N·p sets the take-off of a sparse
reward on one real model, under which optimizer, with every form and the noise scale fixed from the starting model
before the runs.

**The rivals, fixed now.** Each makes its own numbers from the same passes.
- **The count** (arXiv 2611.26084, made into a time). Take-off comes when the expected number of groups that hold a
  winning reply reaches 35. That paper fits this count to predict *whether* a run takes off, not when. On the dial its
  time is close to 1/p; across group sizes it gives ratios on the other side of 1 (on development, .54 at G = 4 and
  1.84 at G = 16).
- **The clock at a plain gradient's scale.** Log on the dial, with the group-size factor not cancelled (on
  development, about 1.56 and .72).
- **Lyu et al.'s exposure law** (arXiv 2611.29651), with their slope: the time goes as x^−1.03, x = 16·8·p the
  expected paid replies per update (16 yes groups of 8), so its ratios on the dial are (p_k/p_{k_4})^−1.03, about 1/p
  (clock.family_a, ratios_exposure). Across N at G = 8 it gives T ∝ 1/N, as the count does.
- **A root law:** ratios (p_k/p_{k_4})^−1/2 on the dial (ratios_root), and √(256/N) across N: the time of a step
  normalized by its own noise. Not a rival of the claim: with N it names its mechanism.
- **The linear form** (a plain gradient on shared weights). The paid set's log-odds move at Γ(P)·P(1 − P)·(h_A + h_B),
  so the time is close to linear in 1/p.
- **Flat on the dial.** Every level at the same time.

D2c chooses the count and the exposure law as one class, "an N·p law" (their ratios differ by at most .07 on the log
scale on development), and reports which of the two is nearer. The families can refute the claim in four directions:
an N·p law on the dial, the count on G, the count on N, and the linear or flat form on the dial.

**Scope.** One task (ToxicSpans), one model (Qwen3-4B), thinking off, one optimizer setting (v2's AdamW) for family A,
with plain SGD in family B only, as the second optimizer of its two dials. The paper says so.

**What v3 runs: 63 runs.** V and family A (25), family B under AdamW (23) and under SGD (15). Families C and D and O4
(sections 5, 6 and 8) are not run in v3: their rules stay written, so that a later version can run them as they stand,
and the tally reads them only if their runs and predictions exist.

**Families and error rates.** Families A and H are each tested at .05, with their tests in a fixed order, a later
test run only if every earlier one rejected (regime.in_order). D2a, D2b, D2c, D2d, A4b, A4c, B1, BN, BN-curve,
B1-SGD and BN-SGD are criteria and choices, judged outside that order, with chance rates recorded in advance.

**Seeds and missing runs.** Family A's statistics use the seeds that every level has finished; the others are listed.
A1 to A3, D2a to D2c and c_dial need only family A's runs; A4, A4b, A4c and D2d need V's too (V's runs define the test
items, so more of V's runs leave fewer test items). Without V, A4 has no p and the order stops there.

**The joint decision, fixed now** (tally.joint, from D2a, D2c, B1, BN and B1-SGD; rows are read top down; "log or
root" is D2c's choice):

| D2c chooses | D2a | B1 (G, AdamW) | BN (N, AdamW) | B1-SGD | Called |
|---|---|---|---|---|---|
| no choice | any | any | any | any | no call |
| flat | any | any | any | any | no dial: refuted |
| linear | any | any | any | any | the linear form |
| an N·p law | any | any | any | any | an N·p law on the dial (the count or the exposure law) |
| log or root | not met | any | any | any | not supported: the ratios are not within 1.5 |
| log or root | met | clock | any | any | the optimizer does not cancel G |
| log or root | met | count | any | any | G follows the count: the flat-in-G half refuted |
| log or root | met | no choice | any | any | family B makes no call |
| log or root | met | flat | count | any | N follows N·p: the claim's N half refuted |
| log or root | met | flat | no choice | any | the N dial makes no call |
| log or root | met | flat | flat or root | clock | **supported**, with the optimizer as the cause |
| log or root | met | flat | flat or root | flat | **supported**; the cause is open |
| log or root | met | flat | flat or root | count or no choice | **supported**; the SGD control is uninformative |

A supported call carries three readings, none of which changes the row: **on time** if D2b is met; **under SGD**, p if
BN-SGD chooses flat and N·p if it chooses the count (the clock is flat in N under SGD at any noise, so this is the
reading the noise cannot confound); and **the mechanism**, the pair (D2c's form, BN's form), beside BN-curve's
prediction from the measured noise scale (section 4).

The predictions commit holds the chance that a supported row is called under each family A truth (section 9: the nulls
and each rival as the truth) crossed with a family B truth on G and one on N (clock.joint_chances: family A's chance of
D2a met with D2c choosing log or root, times B1's chance of choosing flat, times BN's chance of choosing flat or root;
the product treats the families as independent, though B's AdamW G = 8, N = 256 arm is A's k_3 cell). B1-SGD's and
BN-SGD's chances are their own tables. The paper prints them beside the call, and the same with D2b met for "on time".
On development, with G flat and N flat or root as the truth, a supported call comes .82 of the time under the clock at
13·τ, 0 under either N·p law, .57 under the root law, and .30 under the order-only null (any monotone delay; .04 with
D2b met as well). So the dial's half alone does not single out the clock among monotone delays: D2b and D2d do, and the
paper says so.

## 2. Common to every run

- **Training** as v2: GRPO with LoRA (rank 16, alpha 32), no KL penalty, AdamW, learning rate 5e-5, gradient clip 1.0,
  the loss the mean over reply tokens, the advantage (r − mean)/(sample standard deviation + 1e-4). Unless a family
  says otherwise: groups of G = 8 replies (--k 8), 32 items per update (--prompts 32), 450 updates. The setting is
  ToxicSpans with Qwen3-4B, its candidates of at most L words (v2's L for the setting, passed as --top-words).
- **Evaluations.** Update 0 is the setting's start run. Then every 2 updates to 30 (the onset comes early at the dense
  levels), every 5 to 50, every 10 to 150, and every 25 to the end (--eval-at). An evaluation decodes only the probe's yes items, begun as a yes (prompt.STARTED), greedy
  (--eval-begun), and saves those replies (--save-replies).
- **Logged at every update, training unchanged** (--shadow): per item group, the counts of gate failures, passing
  unpaid replies and paid replies under each dial arm's reward and trap hits; the mean number of words quoted; the gate
  rate; and the SHA-256 of the sampled replies.
- **Seeds are paired.** Seeds 1 to 5 (1 to 3 where a family says 3). A seed's batches of items are the same in every arm
  with the same items per update (family A, V, and family B's arms at 32 items); every comparison with verdict-only
  training is within a seed.
- **The verdict-only cell, V.** The verdict-only reward ("codes"), 5 seeds, 450 updates, the same evaluations and
  logging.
- **The runs' code** is the code this lock names (its code id), checked by slurm/runs.sbatch and scripts/ci/check_lock.py.

**Censoring.** A time not reached by the last evaluation is censored (inf). A seed median that is censored is no
value: a ratio that needs it is not met (D2a) and makes no choice (D2c, A4b, A4c, B1, BN, B1-SGD, BN-SGD) (tally.py).

## 3. Family A: the top-k dial (5 seeds per level, 450 updates)

The topk arm pays a right yes 1 more when its quotes' label reward reaches the item's k-th best candidate's (train.top_cut,
ties kept). An item whose label reward pays no candidate has no cut and is never paid.

### Levels (regime.levels, from the passes)

- For each k on the grid {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256}: F_k, the mean over the probe's
  items of the first-order term (the curve's slope); Q_k, the mean human score of the preferred set; and the pooled
  paid share at the start, the mean over the probe's items of π0's paid share among the candidates (0 without a cut).
- k_1 is the smallest k whose pooled paid share at the start is at least .005. (With a gate, the log clock is not
  expected to hold below a pooled share of about .001.)
- k_4 is the smallest k with F_k ≥ .95 × the largest F on the grid.
- k_2 and k_3 are the grid values nearest, on the log scale, to the geometric points between k_1 and k_4.
- Check: F rises and Q falls strictly across the four levels. If the check fails, the levels are 1, 4, 16 and 64, A3
  is a description, and the predictions commit says which of them lie below the floor.
- On development the rule gives 1, 4, 16, 64.

### Outcome: the paid share and take-off

- At an evaluation, a run's paid share S is the share of the probe's yes items whose greedy quote, begun as a yes,
  earns the bonus (score.reward "topk" equal to 2, with the item's cut). An item without a cut counts as unpaid. The
  predicted and observed shares are over the same items.
- S(0) is the run's own evaluation at update 0 (the starting model's greedy quotes); S_max is the share of items with a
  cut (the predictions commit's s_max).
- Take-off is the first time, by linear interpolation between evaluations (regime.first_time), at which S reaches
  (S(0) + S_max)/2; censored if not reached.
- **The second outcome, onset** (Lyu et al.'s event, tally.onset): the first evaluation at which S exceeds S(0) by at
  least .05, there and at the next evaluation; censored if never. Take-off is the outcome every criterion is judged on;
  onset is read beside it (D2c on onsets, and their absolute law) so that the two laws meet on each other's outcome.

### The predictor (clock.family_a; four forms)

Per probe item with a cut, from the passes: c^p and c^u are π0's most probable paid and unpaid candidates; the gap is
Λ_i = log π0(c^u) − log π0(c^p); the start is ℓ_i(0), the log-odds of the paid set (in log space, clock.item_inputs).
The item is predicted paid at t when its gap has closed. Ŝ_k(t) is the mean over the items (those without a cut
unpaid), and τ_k is the time it reaches (Ŝ_k(0) + S_max)/2 (clock.share_take_off). Time is in units of 1/η.

- **log:** dℓ/dt is the gated rate, the paid class's advantage less the passing unpaid class's (clock.gated_rate),
  averaged over the probe's items at each item's own gate rate g_i, the share of its sampled replies that pass the
  gate (clock.item_gate_rate). Step .01; an item not paid within 60 units (780 updates at 13 per unit, beyond the
  runs' 450) is predicted never paid. Reported beside it: no gate (the convention under which 13 updates per unit
  was fitted, for D2b) and one gate rate g_0 for every item.
- **linear:** ℓ moves at r(ℓ)·P(1 − P)·(h_A + h_B) and the gap closes at r(ℓ)·P(1 − P)·(w_p + w_u). Here r is the log
  form's rate (with the same gate table), h_A + h_B the collision probabilities, and w_p + w_u the top candidates'
  shares inside and outside the paid set, all held at π0's. The time is the integral by Simpson's rule
  (clock.linear_times), with no horizon: only its ratios enter D2c.
- **count:** the update at which the expected number of yes groups holding a paid reply reaches 35: 35/(16·w), where w
  is the mean over the probe's yes items of the share of the 8-subsets of the item's 16 sampled replies that hold a
  reply training pays (clock.win_from_samples). Reported beside it: the same at 1.5 × 35 (that paper's factor for a
  divided advantage, which GRPO's standardization is) and from π0's own mass on the paid candidates. Only its ratios
  enter D2c.
- **exposure** and **root** (section 1): from the pooled paid share at the start alone, with no constant.
- **flat:** every level at the same time.

The input checks (clock.check_candidates): each item's quotes in the passes are exactly curve.candidates(text, L); no
item is read twice; every probe item is read; every item has the same number of sampled replies.

### Tests, in order (family A at .05)

- **A1:** dev quote F1, the mean of the last three evaluations, falls as k rises. Page's test, seeds as blocks, exact
  null over 4 levels × 5 seeds (regime.page, regime.page_critical; the critical value is recorded).
- **A2:** take-off falls as k rises (Page's test).
- **A3:** dev quote F1, the mean over the evaluations from 5 to 25 updates, rises as k rises (Page's test).
- **A4:**
  - The test items are the probe's items with a cut whose quote is unpaid at update 0 in the level's runs and is never
    paid at the level in any evaluation of any run of V (tally.a4_inputs).
  - For each test item and seed, U is the first evaluation at which its greedy quote is paid and stays paid at the next
    evaluation; censored at the horizon (tally.first_paid).
  - The statistic is the mean over the levels' runs of Kendall's tau-b between the item's log-form time and U. The null
    permutes a level's predicted times over its items, the same permutation in every seed of the level: 10,000 draws
    seeded "v3/item", one-sided (regime.per_item).
  - Reported beside it: the same statistic on the items V does pay.
  - Locked sentence: a rejection says that π0's gap orders which items are paid first. It does not say which form of
    clock holds. (On development the log form's item order is the gap's order, tau-b .995 or more, and nearly the
    linear form's, .97.)

### Criteria (judged and reported with their chance rates, no p-values)

- **D2a:** met if Page's test on the take-offs has p ≤ .05, whether or not A1 rejected, and each of the three ratios of
  seed-median take-offs to the densest level's lies within a factor of 1.5 of the log form's τ_{k_j}/τ_{k_4}
  (tally.d2a). It can tell "a logarithmic clock" from the flat, linear and count forms; it cannot tell it from any
  moderate monotone delay, and the paper says so.
- **D2b, the absolute time:** met if every level's seed-median take-off is within a factor of 2 of 13·τ_k (no gate)
  (tally.d2b; a censored median is not met). It puts "when, from the starting model" at risk, where the ratios cannot.
  Said with it: "13 was fitted on four overtakings of one reward in the exploratory study; the brevity reward's there
  ask for 6 to 8". Its chance under each null is in the predictions commit.
- **D2c:** the form (log, root, linear, flat, or the class "an N·p law": the count and the exposure law) whose ratios
  to the densest level have the smallest sum of squared log errors against the observed ratios (tally.d2c; the nearest
  form inside the class is reported). **D2c-onset**, reported: the same choice on the seed-median onsets, against each
  form's onset ratios (d2c_onset_forms: the per-item log and linear clocks' own, the time their predicted share first
  rises .05, clock.share_onset, which their smallest gaps set; the pooled forms' are their take-off ratios). Beside it,
  per level, Lyu et al.'s absolute law with their constants, exp(5.64)·x^−1.03 updates, and the clock's onset at 13
  updates per unit, against the median onset (tally, exposure_absolute; their learning rate was 1e-6, v3's is 5e-5, and
  the two laws differ most at the dense levels, where the onset is earliest, so it is a description).
- **A4b:** per level and seed, the median U of the test items in the second quarter by gap, over that of the first
  quarter; the level's value is the seed median. The predictions commit holds the log form's ratio, the linear form's,
  and 1, which a pooled count implies (items flipping together). The form nearest on the log scale is reported
  (tally.a4b); a choice needs two forms scored.
- **A4c, the per-item shape:** per level, the test items in five bins by gap (quintiles); in each bin the seed median of
  the runs' median U; the ratios of bins 2 to 5 to bin 1 (a censored bin a lower bound) against each form's ratios from
  the commit's per-item times on the same items (log, linear; the count's are all 1). The nearest form is chosen
  (tally.a4c), with its chance table at the level's seeds. The log clock's U grows about linearly in the gap. The gaps
  are tens of nats, so a per-item 1/p form (U growing as e^Λ) is no live rival; the live one is items that flip
  together, which A4c and D2d test.
- **D2d, the per-item clock:** per level, the observed slope of U on the gap, the least-squares line through A4c's
  bins (each bin's seed median of the runs' median U against its median gap, over the bins with a finite median, at
  least 3; through bin medians, an item censored inside a bin does not bias it), against the log clock's per-item slope
  from the commit's per-item times on the same bins, in updates at c_dial (tally.d2d, bin_slope). Met if every level's
  slope is within a factor of 1.5 of its prediction. It tests the per-item shape and rate given family A's own
  constant, not the constant. On development the clock's slope is about 6.9 updates per nat at 13 per unit, at every
  level. Its chance under the clock and under items that flip together (each at the level's median predicted time;
  per-run and per-item log-SD .3) is simulated on the test items by the same locked code.
- **c_dial:** the geometric mean over the levels of the seed-median take-off over τ_k, in updates per unit
  (tally.c_dial). A constant fitted on family A, used to read other families' predicted times in updates, never to judge
  family A.
- Each observed ratio is reported with a seed-bootstrap interval (tally.ratio_intervals).
- Described: inside the paid set, at the last evaluation, the share of paid items whose quote is π0's most probable
  paid candidate, against the mean of 1/|A_i|; dev quote F1's own take-off against V's.

## 4. Family B: two dials under two optimizers (k_3; 38 runs)

Two dials at family A's level k_3, each under v2's AdamW and under plain SGD. The group size G at 256 replies per
update (G × items = 256) is the dial the count and the clock disagree on; the replies per update N at G = 8 is the dial
the count and Lyu et al.'s exposure (both on N·p) disagree with the clock on. G = 8 with 32 items is the base of both.

| Cell | Optimizer | G | Items per update | N | Seeds | Updates |
|---|---|---|---|---|---|---|
| b_g2, b_g4, b_g16 | AdamW | 2, 4, 16 | 128, 64, 16 | 256 | 5 | 450 |
| (base: family A's k_3 cell) | AdamW | 8 | 32 | 256 | 5 (A's seeds) | 450 |
| b_n64 | AdamW | 8 | 8 | 64 | 5 | 450 |
| b_n1024 | AdamW | 8 | 128 | 1024 | 3 | 250 |
| b_sgd_g2, g4, g8, g16 | SGD | 2, 4, 8, 16 | 128, 64, 32, 16 | 256 | 3 | 450 |
| b_sgd_n64 | SGD | 8 | 8 | 64 | 3 | 450 |

- ρ = T(·)/T(base), the ratio of seed-median take-offs. The tally checks each run's optimizer, G, items and level
  against its cell, and that every SGD run is unclipped (tally.v3).
- **The G dial's forms**, before the runs, none with a constant (the predictions commit's family_b):
  - **clock**, at a plain gradient's scale: the log form with a_G for groups of G and the gate by item
    (clock.group_ratios);
  - **count:** (8·16/G) yes groups per update, each holding a paid reply with chance w_G, so ρ_G = G·w_8/(8·w_G)
    (clock.count_ratios);
  - **flat:** all 1 (the clock under AdamW, whose normalization cancels the G factor, section 1).
- **The N dial's forms** (clock.n_forms): **flat**, the clock under SGD at any noise (the loss is a mean over the batch,
  so N sets only the noise) and under AdamW when the signal dominates; **root**, √(256/N), the clock under AdamW when the
  noise dominates; **count**, 256/N, the count and Lyu et al.'s exposure, which stand on N·p (the exposure law gives
  (256/N)^1.03, 4.17 and .24, the same choice).
- **The noise scale, measured before the lock** (clock.noise_scale, predictions/noise_scale.json). Three measuring
  runs on the starting model at G = 8 and k_3, with 8, 32 and 128 items per update (N = 64, 256, 1024), --optimizer
  sgd --clip 0 --lr 0 --steps 32, so the model never moves. Each update's gradient norm is a draw with E|g_N|² = |s|² +
  tr(Σ)/N; the least-squares line of the three runs' mean |g|² on 1/N gives |s|² and tr(Σ), and the noise scale
  b = tr(Σ)/|s|² (McCandlish et al.; b infinite if the intercept is not positive). AdamW's predicted N ratios are
  √((1 + b/N)/(1 + b/256)) (clock.noise_curve), flat for b ≪ 64 and root for b ≫ 1024. The curve assumes that the
  coordinates share one ratio of noise to signal; AdamW divides by coordinate, so the paper says so.
- **BN-curve**, a criterion: met if both of AdamW's observed N ratios lie within a factor of 1.5 of the curve's (a
  censored median is not met). Its chance when flat, root, the count or the curve itself is the truth (5 seeds at
  N = 64 and 256, 3 at 1024, per-run log-SD .3) is in noise_scale.json (clock.curve_chances). It puts the claim "from
  the starting model alone" on the N dial's form, not only on the dial's ratios.
- **B1** (AdamW's G dial), **BN** (AdamW's N dial), **B1-SGD** and **BN-SGD**: each the form with the smallest sum of
  squared log errors over its observed ratios (tally.b1). A censored median is a lower bound at its own runs' last
  update (250 for N = 1024, 450 for the rest); a censored base makes no choice. B1 and BN enter the joint call; B1-SGD
  reads its cause and BN-SGD the reading under SGD (section 1). The predictions commit records each choice's chance
  under each form, per-run log-SD .3, at the cell's seeds: B1's at 5; BN's two-ratio table at 3, the fewest of its
  cells; B1-SGD's at 3; BN-SGD's one-ratio table (N = 64 only) at 3 (n_chances_sgd).
- **The dissociation**, reported (tally.v3): the four choices together. The clock reads (flat, flat or root) under
  AdamW, by the noise scale, and (clock, flat) under SGD: the optimizer sets whether G matters, and N·p sets neither.
  The count and the exposure law read count on both N dials.
- **Repetition at N = 1024.** 128 items per update draw through the training items about four times as fast as 32, so
  items repeat sooner there. The tally reports the items each run drew by its take-off (take-off × items per update,
  tally.v3's drawn), and the paper sets them against the training split's size.
- **SGD's rate.** One rate for every SGD arm, fixed before the lock: the geometric mean, over the 32 updates of the
  32-item measuring run above, of the rate
  whose step has the norm of AdamW's first step at 5e-5 (5e-5·√n/|g|, n the entries with a gradient; grpo.matched_rate,
  clock.sgd_rate, predictions/sgd_rate.json). A rate matched per run would divide out the same G factor that AdamW's
  normalization does (|g| at the first step grows with the share of mixed groups), and so would a clip (a clipped step
  has norm lr whatever G), so SGD runs unclipped (--clip 0).
- Reported: every arm's share of clipped updates up to its take-off (AdamW's at 1.0, tally.clipped_share); μ, each
  arm's seed-mean share of mixed groups over updates 0 to 24 (grpo's mixed_groups in steps.jsonl), and the flat form's
  correction from it, √(μ_G·(G − 1)·8/(μ_8·7·G)) (tally.v3).

## 5. Family C: the trap (descriptive unless its condition holds; 3 seeds, 450 updates)

**Not run in v3** (section 1). The rules stand as written for a later version.

The trap pays the label reward plus a bonus b for replies that quote at least W words in all (score.reward "trap"). On
the starting model's sampled replies, which put a floor of 1/16 under every item's trap mass, the predicted divergence
time is a fact about limits, not about mass. The family is therefore described, with one condition that makes C1 a test.

**From the passes** (clock.family_c), on the sampled replies begun as yes, for even W from 4 to 64:
- m(W): the share of sampled replies that pass the gate and quote at least W words.
- The length pull: the mean over the probe's yes items of Cov(a_8, words quoted) on the item's 16 sampled replies, for
  the trap reward at each W (b = 1) and for the label reward alone. a_8 uses 4,096 groups with the same draws for every
  W (the generator seeded by the item, "v3/pull"). Its interval is the 95% percentile interval over 2,000 resamples of
  the items.
- Predicted: a level runs away if its interval lies above 0. It is suppressed if its interval lies below 0 and its mass
  is at least .002 (the count's 35 winning groups then come within 140 updates, so "not found" is not the count's
  slowness).
- m*: the mass at the last change of the pull from above 0 to at or below 0 as W grows (clock.threshold).
- Levels: R1, the W with the largest pull; R2, the largest W predicted to run away; S1, the smallest W predicted
  suppressed; S2, the W predicted suppressed whose mass is nearest, on the log scale, to a third of S1's, with at least
  8 trap replies.

**If S1 or S2 does not exist, family C has no test.** It runs the control (the label reward), R1, R2 and b = 4 at R2:
12 runs. It reports the trap shares, m* with its interval, and the count of sign-consistent runs, with no p. Otherwise C1 is run on
S1, S2, R1 and R2 with b = 4 at R2 (18 runs):
- **C1:** at the last evaluation, each level's run is paired with the same seed's control run, the control's trap share
  read at that level's W. A pair is sign-consistent if the run at S1 or S2 is at or below its control and the run at R1
  or R2 above it. The statistic is the count of sign-consistent pairs; its exact null swaps the two labels within each
  pair with chance 1/2, independently (tally.c1). The critical count is recorded.

On development no level is predicted suppressed, so family C has no test there.

**Outcome.** A run's trap share is the share of its greedy quotes, begun as yes, that pass the gate and quote at least
W words (regime.shares). Divergence is the first time, interpolated, at which a run's trap share exceeds the same seed's
control's by .10 at that evaluation and the next two; censored at the horizon.

**D3-b:** ρ_G = r_G(1)/r_G(4) and ρ_R = r_R(1)/r_R(4), with r(b) the trap class's rate at the start at R2. This is the
mean over the items of the trap replies' mean advantage less the other passing replies' (clock.trap_rate, seed
"v3/trap", 4,096 groups), under group-standardized advantages (G) and raw rewards (R). Met if the observed ratio of
seed-median divergence times, b = 4 to b = 1, is nearer to ρ_G on the log scale. It is a description if the two are
less than 1.5 apart or a median is censored (tally.d3b). Its chance table is in the predictions commit. On development,
ρ_G is .84 and ρ_R .25.

Described: each level's F^G (clock.start_rate) beside the label reward's; the predicted times on the candidates, where
W ≤ L, as family A's machinery gives them with the trap set as the paid set.

## 6. Family D: the same optimum, F moved (descriptive; 3 seeds, 300 updates)

**Not run in v3** (section 1).

- Arms: the label reward (family C's control, read to update 300), and the label reward mixed with brevity at the
  weight that draft rule gives: the smallest brevity weight whose F is below verdict-only training's while its
  preferred set matches the label reward's on at least 90% of the items.
- Verdict-only pays every candidate of an item alike, so its F is 0 and the rule asks for a negative F. If no weight
  qualifies (clock.family_d gives no share), family D is not run and its runs leave runs.tsv. On development (CodiEsp)
  none qualifies: every weight's F is positive, and at weight .05 the preferred set already matches on only 82% of the
  items.
- Reported (tally.family_d): dev quote F1 over updates 5 to 25 against V, and over the last three evaluations against
  the label reward, each a difference of seed means with a seed-bootstrap interval.

## 7. H4: the replication on v2's natural pairs (family H at .05)

- **Pairs** (regime.h4_pairs): in each counted setting of v2, the pairs of counted rewards on which F (the setting's
  first-order file, from v2's passes) and P (v2's locked predictions' score) make strict and opposite calls. Each is
  oriented (a, b) with a the reward that P calls better.
- At window w, A_p(w) is the share of seed pairs with a's run above b's, less the share below. T_late is the mean over
  the pairs of A_p(150); T_early is minus the mean of A_p(25).
- Null: reward names carry no information about trajectories. Names are permuted over the bundles of runs (all seeds,
  both windows) within a block: the two ToxicSpans settings form one block and HateXplain another. 100,000 draws seeded
  "v3/h4", one-sided; late, then early (regime.h4).
- Reported with the test (regime.h4_report): its smallest achievable p; the test again leaving out each reward's
  pairs; and any reward in half or more of the pairs.
- Wording: "at 25 and at 150 updates", never "late" or "converged". The abstract names any reward without which a part
  fails, and any reward in half or more of the pairs. Descriptive beside it: the separated-pair counts with the
  binomial, per setting.

## 8. O4: the mechanism of verdict-only training's lift (descriptive; 3 seeds each, 150 updates)

**Not run in v3** (section 1).

Arms:
1. answer: a right verdict, no gate (--arm answer);
2. answer with the loss on the verdict line only, the mean still over all reply tokens (--arm answer --loss-on
   verdict);
3. gate: verbatim quotes on yes items, the verdict ignored (--arm gate);
4. random: paid 1 with chance .65, about verdict-only training's gate-passing rate (--arm random --random-rate .65).

Each is compared with V at update 150 by v2's outcome rule (predict.outcome, "se"), with the difference of seed means
and its interval (tally.o4). Readings fixed now:
- arm 2 lifts: transfer of representation;
- arm 1 lifts and arm 2 does not: credit on the quote tokens;
- only arm 3 lifts: the gate;
- arm 4 lifts: an artifact.

## 9. Chance rates (in the predictions commit)

Computed by the locked code once the levels are known, with fixed seeds:
- **D2a and D2c** (clock.chance_rates, 20,000 draws, seed 20261214), each under: no dependence on the dial (every run's
  time log-normal, median 30, log-SD .35); the right order, with seed-median sizes log-uniform over 15 to 120 updates
  and per-run log-SD .3; and the predictor itself at 13·τ_k and at 20·τ_k, per-run log-SD .3, censored at 450. For each:
  the chance D2a is met, the share with a censored run, D2c's chance of choosing each form (the count and the exposure
  law as one class), D2a met with D2c choosing log or root together (and log alone), and D2b met. Also under each rival
  form as the truth (its ratios times the clock's densest time at 13·τ, per-run log-SD .3). The clock nulls use the
  gated τ_k; D2b's prediction uses τ_k with no gate, the convention 13 was fitted under, so D2b's chance under the
  clock at 13 is not 1 by construction. On development, D2a is met .82 of the time at 13·τ_k (.05 with a censored run),
  and its rate falls at 20.
- **B1, BN, B1-SGD, BN-SGD and A4b** (clock.b_chances, 200,000 draws): for each form taken as the truth, the chance
  that each is chosen, per-run log-SD .3, at the cells' seeds (section 4). A4c's and D2d's tables are computed by the
  tally on the test items, by the same locked code.
- **BN-curve** (clock.curve_chances, in noise_scale.json): under flat, root, the count and the curve as the truth.
- **The joint decision** (clock.joint_chances): under each family A null crossed with each truth on G and on N, the
  chance that the claim is called supported (section 1), and supported with D2b met.

The paper prints the rates beside each result.

## 10. Order of work

1. The ToxicSpans Qwen3-4B starting-model passes, which v2's addenda make (no training).
2. The predictions, by the code to be locked, on those passes: `python -m evidence.clock family-a`, written to
   protocol/v3/predictions/. They hold the levels, every predicted number and the chance rates, each with its provenance (the code id and the SHA-256 of the analysis files
   and of the pass files read).
2b. The measuring runs (train --arm topk --top-k k_3 --top-words L --k 8 --prompts 8, 32 and 128 --optimizer sgd
   --clip 0 --lr 0 --steps 32, by the code to be locked; no update moves the model). Then `python -m evidence.clock
   sgd-rate` on the 32-item run, written to predictions/sgd_rate.json, and `python -m evidence.clock noise-scale` on
   all three, written to predictions/noise_scale.json.
2c. Before 2b, once: a development pilot on CodiEsp, one seed each, 150 updates, unclipped SGD at the rate measured
   there the same way: G = 8 with 32 items, G = 2 with 128 items, and G = 8 with 8 items (N = 64), the slowest and the
   noisiest arms. It passes if the G = 8, 32-item run takes off by update 120, and in every run the loss stays finite
   and the gate rate stays above half its start. LoRA starts with B = 0, so under SGD the A matrices move little at
   first. If the base does not take off by 120, the rate's factor doubles; if a run fails the other two conditions, it
   halves; each at most once, then the pilot is run again. A change is written here, dated, before the lock.
3. The run list: `python scripts/v3_runs.py` fills its template's braces from the predictions into protocol/v3/runs.tsv
   (it refuses until family_a.json, sgd_rate.json and noise_scale.json all exist).
   A run that needs a value the predictions leave empty is not in it, and a --shadow that needs one is dropped.
4. The lock: this file, the analysis code (clock.py, regime.py, tally.py, dials.py, curve.py, predict.py), v3's training
   code, scripts/v3_runs.py, the predictions and runs.tsv, in one commit (scripts/ci/check_lock.py --write v3).
   check_lock refuses predictions made by other code than the code it locks, and a runs.tsv that is not the template
   filled from them (v3_runs.resolved_text, as the locked script fills it), at the lock and at every check after. The lock comes before v2's first training run and before any of v2's evals.jsonl is
   opened. v2 gains one dated line under its "Changes after the lock".
5. The runs, from runs.tsv, by the locked code (slurm/runs.sbatch checks the code id, and refuses a list whose protocol
   has no lock yet).
6. The tallies, on the finished runs only: `python -m evidence.tally --out results/v3/tally.json` reads protocol/v3's
   lock, runs.tsv and predictions (each checked against the lock's SHA-256), checks every finished run's config against
   its line of runs.tsv and the lock's code id (predict.checked_config), and computes every criterion above from the
   runs' saved replies and evaluations (tally.v3). Runs not finished and runs that failed are listed and left out.

If compute runs short, the cuts, in order: b_g2 and b_sgd_g2; b_n1024; b_sgd_g4 and b_sgd_g16 (the cause then stays
open); family A to 4 seeds; the rest of family B, with b_sgd_n64 and b_sgd_g8 last (BN-SGD, the reading of p against
N·p that the noise cannot confound). A cut is written under "Changes after the lock" before the runs it removes would have started.

## Changes after the lock
