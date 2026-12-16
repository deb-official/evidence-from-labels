# Protocol v3

Fixed before the runs. Everything below is decided before any v3 training run and before any of v2's training runs is
read. Wording rule for every text that cites it: "fixed before the runs", never "pre-registered". Dates and times are US
Eastern.

The numbers that depend on the setting's starting-model passes (the levels, every predicted time and ratio, the trap's
levels, the mixture's weight and the chance rates) are not in this file. The code this lock names computes them from the
passes before the lock, and the lock names the files that hold them (section 10): protocol/v3/predictions/family_a.json,
sgd_rate.json and noise_scale.json, with protocol/v3/runs.tsv filled from them. Numbers quoted below as "on development" come from CodiEsp's
development passes with Qwen3-4B. They show what the rules do and are not predictions.

## 1. What is tested

**The question.** GRPO training on a sparse reward first waits, then climbs. Is the wait set by how often the starting
model writes a paid reply for an item (its paid share p), or by how many paid replies each update sees (N·p, with N the
replies per update)? The exposure accounts (the count, Lyu et al.'s exposure law) stand on N·p: more replies per
update, an earlier take-off. The policy-gradient step stands on p: the loss is a mean over the batch, so at a fixed
learning rate N sets the step's noise, not its mean.

**The claim.** Take-off does not wait for a fixed number of paid replies. At a fixed learning rate, and to first order
in it, plain SGD ignores the replies per update, and AdamW feels them less steeply than N·p, as its first-order curve
read from the starting model says (about a square root where noise dominates and every update has a mixed group;
steeper when many updates have none); the exposure laws' 1/N comes back only when the rate is retuned with the batch.
The step's noise also shifts the rewarded log-odds at second order, as rate/N under SGD (its sign is measured, not
assumed): the second-order check (section 4, before the lock) measures that shift on the starting model, and if it is
material the claim is reworded before the runs. Across the paid
share p, take-off follows the clock computed from the starting model, which is sub-linear in 1/p. "A square root
where noise dominates" and "1/N with a retuned rate" are known (Hilton et al.; Li et al., arXiv 2608.29296; Wang and Aitchison, arXiv
2402.18824); they are the claim's explanation, not its findings. Under the square-root rule 1/N returns only where the
step is noise-limited; under SGD with the rate cut as the batch, at any noise. Scope: many paid replies arrive before
take-off (K, reported), though in the sparse cells most single updates hold none (on development, by the sampled
replies training pays, an update at N = 256 holds no paid reply .78 of the time at k_1, and one at N = 64 .65 of the
time at k_3; section 1's last paragraph). **p**, in this file and in the paper, is the share of the starting model's
sampled replies that training pays, averaged over the probe's yes items (clock.family_a's paid_share and per level
sampled_share); "paid replies per update" always means 16·8·p, the sampled one. The forecast's own inputs are the
starting model's probabilities of the candidates; their paid share (start_share, about twice p on development) is
printed beside p at every level and named as the candidate share.

**Three calls, each on its own evidence** (tally.calls; section 9 gives each its chance table): N, G and, since round
11, *when* (SGD's absolute times). The dial, a call until round 11, is a criterion read by the same rules: published
accounts forecast its sub-linear reading too (section 3, D2c), and 5 seeds cannot part them from the clock.
- **When** (SGD's absolute take-off times; section 4). Since round 13 the first setting's call is the calibration
  over every SGD cell with a replay (tally.when_call, calibration_met): "on time" if it is met, "missed" if not. The
  replication settings hold the N cells only, and read them: "on time" if each of SGD's N cells (64, 256, 1024) has its
  seed-median take-off within 1.5 of the forecast made from the starting model with no fitted constant; "missed"
  otherwise; no call if a cell's forecast or runs are missing. A cell forecast not to take off (a replayed velocity
  that is not positive) is as forecast if its seed median is censored; with fewer than two cells given a time, no call. Every account here needs no fitted constant for a
  *ratio* of take-offs, so this call alone puts "no fitted constant" at risk. Read beside it, in every setting: the
  fitted baselines (section 4), which a forecast that deserves the name should beat.
- **N, the headline** (BN under AdamW, BN-SGD under SGD; section 4). Supported if BN chooses a form less steep than
  the count (flat, root, or the replayed curve or a replay form, each below the count at N = 64 by more than 1.25: any
  form within 1.25 of the count is steep, velocity.steep) and BN-SGD
  chooses flat; "supported, reworded" if BN-SGD chooses its replay form (R0's pooled drag). Read beside it: BN-curve (AdamW's N ratios against the curve the measured noise predicts), K (the paid
  replies seen by take-off, which the exposure laws hold constant and the clock lets grow with N), the matched-exposure
  pairs (BM, BM-SGD) and the rate cross (B-lr, and N = 64 at half the rate).
- **G** (B1 under AdamW, B1-SGD under SGD). "The optimizer decides" if B1 chooses flat or the noise form (AdamW's
  normalization with its noise measured at each G, section 4) and B1-SGD the clock. "AdamW cancels G" is said only if
  B1 chooses flat, or the noise form with both its ratios within 1.25 of 1 (noise_scale.json's g_cancels); otherwise
  the call reads "AdamW's response to G is set by its measured noise". Predictable GRPO (arXiv
  2606.30789), where G enters as a noise temperature, predicts flat in G under any optimizer: B1-SGD is the
  head-to-head with it.
- **The dial, a criterion** (D2a, D2c; D2b for the pace; D2d per item; family A, section 3). "The clock" if D2c chooses the clock's
  class (log, root, or the clock with AdamW's measured noise factor) and D2a is met. A dial near 1/p is called "p enters
  steeply", whatever N says: the dial alone cannot tell an exposure law from a steep p law.

| Call | Rows (tally.CALLS), read top down |
|---|---|
| N | BN no choice: no call. BN-SGD count: N·p even under SGD, refuted. BN-SGD root: not predicted. BN any chosen form at or within 1.25 of the count at N = 64 (velocity.steep; a replay or the curve): AdamW not less steep than the count, as its replay forecast. BN-SGD replay (R0's pooled drag; it cannot be chosen when R0 passed): with BN count, AdamW follows N·p and SGD's noise delays take-off as replayed; otherwise **supported, reworded** ("the batch does not enter SGD's mean step; its noise delays take-off by what the replayed steps say"). BN count with BN-SGD flat: AdamW follows N·p, SGD does not. BN count, BN-SGD no choice: AdamW follows N·p, the SGD arm makes no call. BN flat, root, curve or a less steep replay with BN-SGD flat: **supported**; but if AdamW's own N forecast (BN-curve's target) lies within 1.25 of flat at N = 64 and 1024, **supported, no split**: these batches cannot tell the optimizers apart, and the paper does not say that the optimizer decides how the batch is felt (round 11; on the b-curve this is b below about 60; BJ then has little noise to read). The same, BN-SGD no choice: AdamW only. Before all of these: if only one of SGD's N = 64 and 1024 ran and its replayed form lies within 1.25 of the count there, BN-SGD choosing either is **no call between them** (round 11). |
| When | On time, missed, no call (above). |
| G | B1 no choice: no call. B1 replay reads as the noise form beyond 1.25 of 1, B1-SGD replay as the clock. B1 noise beyond 1.25 of 1 with B1-SGD clock: AdamW's response set by its noise, **the optimizer decides**; otherwise with that noise form: the SGD arm uninformative. B1 flat, or noise within 1.25, with B1-SGD clock: **the optimizer decides** (AdamW cancels G). The same with B1-SGD flat: G matters under neither. The same otherwise: the SGD arm uninformative. B1 clock: AdamW does not cancel G. B1 count: G follows the count. |
| Dial | D2c no choice: no call. noise_scale.json's dial_near_np: a description. The clock's class with D2a met: **the clock** (at development's pace if D2b is met, unless D2b is a description, section 3). The clock's class without D2a: ratios off. The N·p class: p enters steeply. Linear. Flat. |

**Why the step stands on p.**
- The log form comes from the natural-gradient view of the GRPO step (Prop. B in the paper). The expected change of a
  reply's log-probability is η·π(c)·a_G(c), with a_G GRPO's group-standardized advantage. The paid class's log-odds
  against the passing unpaid class's then rise at a rate that is nearly constant while the class is rare, so an item's
  wait is about linear in its gap and the level's wait logarithmic in the odds.
- AdamW divides each coordinate by the root mean square of its gradient: |E g|·√(1 + b/N) for a noise scale b (Hilton
  et al., arXiv 2110.00641, App. C, for policy optimization; McCandlish et al., arXiv 1812.06162). So at a fixed rate it
  feels N not at all when b ≪ N and as N^−1/2 when b ≫ N; with the rate retuned by the square-root rule (Malladi et al.,
  arXiv 2205.10287) the 1/N comes back. In the noise-limited limit with rare paid replies the step goes as
  √(N·p·(G − 1)/G): exposure with half the exponent. At N = 64, where more updates hold no group whose rewards
  differ (the gate included: grpo.update skips only those) and AdamW takes no step, its forecast is steeper than that
  root by the skip factor √((1 − q0(256))/(1 − q0(64))), with q0 from R0's replays (family_a prints an estimate
  from the passes, clock.equal_groups); the claim
  states AdamW's N curve as the replay forecasts it, not as "a square root at most".
- In every group with mixed rewards the squared standardized advantages sum to G − 1, whatever the reward (with the
  sample standard deviation this is Σ(r − r̄)² = (G − 1)·s², up to the 1e-4 in the denominator). AdamW's division
  therefore cancels the clock's group-size factor, to within √((G − 1)/G), the shares of mixed groups and the noise
  between items, which grows as G/N at a fixed N (Bansal et al., arXiv 2612.07110). With the noise measured at each G
  (b_G), AdamW's ratio is √((1 + b_G/256)/(1 + b_8/256)): B1's noise form. If the noise between items leads, it leans
  to the count's side of 1, and the G call still reads "the optimizer decides".
  Plain SGD divides by nothing: it feels G as the clock says, and not N.

**Prior work the claim stands beside.**
- Escape times: under a softmax policy gradient a sparse reward's escape grows like 1/p, under a natural-gradient or
  log-space step like log(1/p) (Mei et al., arXiv 2005.06392; Razin et al., arXiv 2310.20703; Mei and Osband, arXiv
  2605.11908). Lin and Ie (arXiv 2604.25907) put the RL pole at Ω(1/p0) under gradient flow; the clock's log form is the
  per-item normalized step's, and the dial's chosen form is the test of which holds here.
- Onset from exposure: Lyu, Zhao and Qin (arXiv 2611.29651) forecast, before training, when GRPO starts to exploit a
  pattern, from its exposure, at one N (32 × 8), so p and N·p are never separated. The count (arXiv 2611.26084)
  predicts whether a run takes off; its Sec. 4 reports that plain SGD needs 2 to 3 times the count (Appendix B).
- Batch size in LLM RL: Bansal et al. (arXiv 2612.07110, the critical batch for GRPO with a noise model, prompts and G
  moved), Li et al. (arXiv 2608.29296, Adam at a fixed rate and with the square-root rule; G = 8 and 16 at equal
  replies give the same curves), Li et al.'s Two Clocks (arXiv 2610.18853), Wang et al. (arXiv 2601.04537, linear
  dynamics in RLVR), Predictable GRPO (arXiv 2606.30789, G as a noise temperature, momentum and no second moment),
  SGD in LLM RL (arXiv 2602.07729), Wang and Aitchison (arXiv 2402.18824, the square-root rule only when the variance
  dominates). Outside RL: Goyal et al. (arXiv 1706.02677), Smith et al. (arXiv 1711.00489), Shallue et al. (arXiv
  1811.03600), Zhang et al. (arXiv 1907.04164). From the starting model before training: Hwang et al. (arXiv
  2611.11165) predict which answer a test-time RL run locks into, from a kernel probed at the start, under SGD and
  AdamW, with no fitted constant: an outcome, not a time.
- What none of them does, as far as two surveys found: an onset time with N and G moved at a fixed p, crossed with
  plain SGD, with every cell predicted from the starting model before the runs.

**The rivals, fixed now.** Each makes its own numbers from the same passes.
- **The count** (arXiv 2611.26084, made into a time): take-off when the expected number of groups holding a winning
  reply reaches 35. On the dial about 1/p; across G on the other side of 1 (on development, .30 at G = 2 and 1.84 at
  G = 16); across N, 256/N.
- **Lyu et al.'s exposure law**, with their slope: the time goes as x^−1.03, x = 16·8·p the expected paid replies per
  update (p sampled; since round 6), so its dial ratios are (p_k/p_{k_4})^−1.03 and its N ratios (256/N)^1.03. D2c
  chooses it and the count as one class, "an N·p law" (their dial ratios differ by at most .07 on the log scale on development).
- **The clock at a plain gradient's scale** across G (on development 3.18 at G = 2, .72 at G = 16): the SGD prediction.
- **A root law:** dial ratios (p_k/p_{k_4})^−1/2 and √(256/N) across N: AdamW's noise-limited face, inside the claim.
- **The linear form** (a plain gradient on shared weights), close to linear in 1/p, and **flat**.
- **An exposure law with the rate**, T ∝ 1/(rate·N·p): each paid reply pushes by the rate. It gives the clock's
  numbers on the rate cross (2 at half the rate), so B-lr reads only "the published laws carry no rate"; it parts from
  the clock on N (as the count), on the retuned arm (8, against the clock's 2 to 4) and on the linear-rule arm under
  SGD (16, against the clock's and the published law's 4).

**Scope.** The first setting is one task (ToxicSpans) and one model (Qwen3-4B); the N call is repeated on a second
dataset and a second model (section 4b). Thinking off, LoRA, one learning rate except in the rate cross. The paper says
so.

**What v3 runs: 116 runs in the first setting, 32 on HateXplain and 29 with Llama-3.1-8B-Instruct** (section 4b),
plus sixteen measuring runs at a zero rate in the first setting, fourteen on HateXplain and thirteen with Llama
(sections 4, 4b and 10). V and family A (25); family B under AdamW (40: G, N, the matched cell, half the rate, N = 64
at half the rate, the dither test, the ReDit contrast at k_3 and at k_4) and under SGD (51: G, N at 64 and 1024, the
matched cell, the rarest and the least rare level (round 12), N = 64 at a quarter of the rate, the dither test, the ReDit contrast, the binding clip); the
replication settings' N call (section 4b; and AdamW's dither on HateXplain). Round 10 dropped the second dither
level (z = .5; its forms lay within 1.25 of each other on development-like counts) for the replications' seeds; G = 4 was cut for the rate cross (round 4), twice the rate for the SGD leg (round 5). Families C and D and O4 (sections 5, 6 and 8) are not run in v3: their rules stay written, so that a later
version can run them as they stand, and the tally reads them only if their runs and predictions exist.

**Families and error rates.** Families A and H are each tested at .05, with their tests in a fixed order, a later
test run only if every earlier one rejected (regime.in_order). D2a, D2b, D2c, D2d, A4b, A4c, B1, BN, BN-curve,
B1-SGD, BN-SGD, BM, BM-SGD, B-lr, BD, BD-SGD, BR, BR-SGD, BR4, BX, BX-SGD, BJ, BC, SGD's absolute times and the replication
settings' BN, BN-SGD, BN-curve, BM-SGD and SGD absolute times, with BD and BJ on HateXplain, are criteria and choices, judged outside that order, with chance rates recorded in
advance; each of BD, BD-SGD, BR, BR-SGD, BR4, BX, BX-SGD, BJ and BC has its reading for every form fixed here
(tally.READINGS).

**Seeds and missing runs.** Family A's statistics use the seeds that every level has finished; the others are listed.
A1 to A3, D2a to D2c and c_dial need only family A's runs; A4, A4b, A4c and D2d need V's too (V's runs define the test
items, so more of V's runs leave fewer test items). Without V, A4 has no p and the order stops there.

**Chances on development** (clock.call_chances; the predictions commit holds the setting's own). The dial: under the
clock at 13·τ "the clock" is called .82 of the time, under either N·p law 0, under the root law .30, under the
order-only null .30 (.04 with D2b met as well): the dial alone does not single out the clock among monotone delays;
D2b and D2d do, and the paper says so. N (BN-SGD at N = 64 and 1024): under the clock, "supported" .99 (AdamW flat or
root, SGD flat); under an N·p truth on either optimizer, at most .008; under SGD feeling N through a root, which no
account predicts, .007 (at log-SD .45 for the SGD arms, BN-SGD chooses right .95 under flat and .90 under root). G:
"the optimizer cancels G" .99 under its truth, at most .007 under any other (before B1's noise form, whose table needs
the measuring runs). The matched pair under SGD (k_m = 2; exposure .86, the clock 1.64) chooses right .87 of the time
at 3 seeds (.78 at log-SD .45); BM under AdamW waits for the measured noise. The rate cross, with half the rate alone,
.89. The sampled paid share (p, section 1) is about half the candidate share at every level (.011 against .023 at k_1, .074 against
.133 at k_3), and an update at N = 256 holds no paid reply .78 of the time at k_1, .61 at k_m, .18 at k_3 and .01 at
k_4.

## 2. Common to every run

- **Training** as v2: GRPO with LoRA (rank 16, alpha 32), no KL penalty, AdamW, learning rate 5e-5, gradient clip 1.0,
  the loss the mean over reply tokens, the advantage (r − mean)/(sample standard deviation + 1e-4). Unless a family
  says otherwise: groups of G = 8 replies (--k 8), 32 items per update (--prompts 32), 450 updates (900 for
  b_n64_half). The setting is
  ToxicSpans with Qwen3-4B, its candidates of at most L words (v2's L for the setting, passed as --top-words).
- **Evaluations.** Update 0 is the setting's start run. Then every 2 updates to 30 (the onset comes early at the dense
  levels), every 5 to 50, every 10 to 150, and every 25 to the end (--eval-at). An evaluation decodes only the probe's yes items, begun as a yes (prompt.STARTED), greedy
  (--eval-begun), and saves those replies (--save-replies).
- **Logged at every update, training unchanged** (--shadow): per item group, the counts of gate failures, passing
  unpaid replies and paid replies under each dial arm's reward and trap hits; the mean number of words quoted; the gate
  rate; and the SHA-256 of the sampled replies. Also per update: paid_replies, the replies the trained reward paid
  (dial arms), and adam_ratio, the root mean square of AdamW's normalized step m̂/(√v̂ + ε) (AdamW runs).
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
  seed-median take-offs to the densest level's lies within a factor of 1.5 of the clock's under AdamW: τ_k times the
  level's noise factor √(1 + b_k/256), as a ratio to the densest level's (noise_scale.json's dial_clock, section 4;
  the log form's τ_{k_j}/τ_{k_4} if the noise file has no value) (tally.d2a). It can tell "a logarithmic clock" from the flat, linear and count forms; it cannot tell it from any
  moderate monotone delay, and the paper says so.
- **D2b, the absolute time:** met if every level's seed-median take-off is within a factor of 2 of 13·τ_k (no gate)
  (tally.d2b; a censored median is not met). It puts "when, from the starting model" at risk, where the ratios cannot.
  Said with it: "13 was fitted on four overtakings of one reward in the exploratory study; the brevity reward's there
  ask for 6 to 8". Its chance under each null is in the predictions commit.
- **D2c:** the form (log, root, the clock with its noise factor, linear, flat, or the class "an N·p law": the count and
  the exposure law; log, root and the clock make the class "sub-linear", the dial call's) whose ratios
  to the densest level have the smallest sum of squared log errors against the observed ratios (tally.d2c; the nearest
  form inside the class is reported). **Beside it, never scored** (round 11; clock.published_rarity, in family_a.json):
  what published accounts forecast for the same ratios. Heckel et al.'s time under their GRPO weight (arXiv 2602.11128,
  Prop. 3), run per prompt from each item's gap, and pooled on the level's sampled paid share; the pooled log-odds
  (their RLOO weight; Mroueh, arXiv 2503.06639); the pooled form with the weight of a group of 8 (Okonkwo et al., arXiv
  2609.38018, Prop. 1), whose rare limit is the clock's constant rate; and the exponent that Razin et al.'s lower bound
  allows (arXiv 2503.15477, Thm. 1), (p(1 − p))^(−1/3). On development, k_1 to k_3 against k_4: 2.72, 1.99, 1.39 for the
  clock; 1, 1, 1 per prompt and 2.04, 1.90, 1.53 pooled for the first; 3.14, 2.60, 1.75; 2.72, 2.31, 1.64; 2.46, 1.91,
  1.31. The pooled forms lie within 1.5 of the clock: D2a and D2c cannot single out the clock among them, and the paper
  says that they give the same size. The per-prompt form is D2c's flat. **D2c-onset**, reported: the same choice on the seed-median onsets, against each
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

## 4. Family B: the replies per update, the group size and the rate (81 runs)

Every cell but the matched ones is at family A's level k_3. The replies per update N at G = 8 is the headline dial
(section 1's N call): the count and Lyu et al.'s exposure stand on N·p, the clock does not. The group size G at
N = 256 is the second (the G call): AdamW's normalization cancels the clock's G factor, plain SGD keeps it. Both dials
run under v2's AdamW and under plain SGD. G = 8 with 32 items is the base of both. Two further pairs separate the
exposure laws from the clock without leaning on either dial's forms: the matched-exposure cells, and the rate cross.

| Cell | Optimizer | Level | G | Items | N | Rate | Seeds | Updates |
|---|---|---|---|---|---|---|---|---|
| (base: family A's k_3 cell) | AdamW | k_3 | 8 | 32 | 256 | 5e-5 | 5 (A's) | 450 |
| b_g2, b_g16 | AdamW | k_3 | 2, 16 | 128, 16 | 256 | 5e-5 | 5 | 450 |
| b_n64 | AdamW | k_3 | 8 | 8 | 64 | 5e-5 | 5 | 450 |
| b_n1024 | AdamW | k_3 | 8 | 128 | 1024 | 5e-5 | 3 | 250 |
| b_sgd_g2, g16 | SGD | k_3 | 2, 16 | 128, 16 | 256 | sgd_lr | 3 | 450 |
| b_sgd_g8 | SGD | k_3 | 8 | 32 | 256 | sgd_lr | 5 | 450 |
| b_sgd_n64 | SGD | k_3 | 8 | 8 | 64 | sgd_lr | 5 | 450 |
| b_sgd_n1024 | SGD | k_3 | 8 | 128 | 1024 | sgd_lr | 3 | 250 |
| b_m | AdamW | k_m | 8 | 32 | 256 | 5e-5 | 3 | 450 |
| b_sgd_m | SGD | k_m | 8 | 32 | 256 | sgd_lr | 3 | 450 |
| b_sgd_k1 | SGD | k_1 | 8 | 32 | 256 | sgd_lr | 5 | 900 |
| b_sgd_k4 | SGD | k_4 | 8 | 32 | 256 | sgd_lr | 5 | 450 |
| b_lr_half | AdamW | k_3 | 8 | 32 | 256 | 2.5e-5 | 3 | 450 |
| b_n64_half | AdamW | k_3 | 8 | 8 | 64 | 2.5e-5 | 3 | 900 |
| b_sgd_n64_quarter | SGD | k_3 | 8 | 8 | 64 | sgd_lr/4 | 3 | 1800 |
| b_dither | AdamW | k_3 | 8 | 32 | 256 | 5e-5, --dither .75 | 5 | 450 |
| b_sgd_dither | SGD | k_3 | 8 | 32 | 256 | sgd_lr, --dither .75 | 5 | 450 |
| b_redit | AdamW | k_3 | 8 | 32 | 256 | 5e-5, --reward-noise .05 | 5 | 450 |
| b_sgd_redit | SGD | k_3 | 8 | 32 | 256 | sgd_lr, --reward-noise .05 | 5 | 450 |
| b_redit_k4 | AdamW | k_4 | 8 | 32 | 256 | 5e-5, --reward-noise .05 | 3 | 450 |
| b_sgd_clip_x8, _x32 | SGD, clip sgd_clip | k_3 | 8 | 8, 32 | 64, 256 | sgd_lr_clip | 3 | 450 |

G = 4 (in the round-6 design) was cut to pay for the rate cross; the G call reads G = 2, 8 and 16. Twice the rate was
cut in round 5 to pay for the SGD leg (5 seeds at b_sgd_g8 and b_sgd_n64, and b_sgd_n1024, the bigger batch under
SGD); the rate cross reads half the rate alone.

- ρ = T(·)/T(base), the ratio of seed-median take-offs. The tally checks each run's optimizer, G, items, level and
  rate against its cell, and that every SGD run is unclipped (tally.v3).
- **The G dial's forms**, before the runs, none with a constant (the predictions commit's family_b):
  - **clock**, at a plain gradient's scale: the log form with a_G for groups of G and the gate by item
    (clock.group_ratios);
  - **count:** (8·16/G) yes groups per update, each holding a paid reply with chance w_G, so ρ_G = G·w_8/(8·w_G)
    (clock.count_ratios);
  - **flat:** all 1 (the clock under AdamW, whose normalization cancels the G factor, section 1).
  - **noise:** √((1 + b_G/256)/(1 + b_8/256)), AdamW's ratio with the noise measured at each G (below;
    noise_scale.json's g_noise). B1 chooses among the four; flat and noise both read "AdamW cancels G". Its chance
    table at 5 seeds is in noise_scale.json (b1_chances); where noise and the count cannot be told apart, B1-SGD
    carries the call.
- **The N dial's forms** (clock.n_forms): **flat**, the clock under SGD at any noise (the loss is a mean over the batch,
  so N sets only the noise) and under AdamW when the signal dominates; **root**, √(256/N), the clock under AdamW when the
  noise dominates; **count**, 256/N, the count and Lyu et al.'s exposure, which stand on N·p (the exposure law gives
  (256/N)^1.03, 4.17 and .24, the same choice).
- **The noise, measured before the lock** (clock.noise_cells, clock.pooled_noise, clock.noise_scale,
  predictions/noise_scale.json). Thirteen measuring runs on the starting model (and, for the replay only, three
  more at G = 8, 32 items: --dither z and --reward-noise .05 at k_3, and --reward-noise .05 at k_4; sgd-rate and
  noise-scale refuse them), --optimizer sgd --clip 0 --lr 0
  --steps 64 (256 at N = 64, the noisiest estimate; round 6), so the model never moves and each update's gradient is
  an independent draw at one point: at every level
  of the dial and at k_m, G = 8 with 8 and 32 items (N = 64 and 256); at k_3 also G = 8 with 128 items (N = 1024), G = 2
  with 128 and G = 16 with 16 (N = 256). Each run keeps the gradient summed over eight blocks of its updates and each
  update's |g|² (grpo.GradSums: noise.json); the blocks' sums and entrywise squares' sums in noise_sums.pt, and every
  update's gradient on LoRA's B in grads/, for the second-order check (on the cluster only, never committed). Per cell, |s|² is the mean dot product of distinct updates' gradients (unbiased, from all pairs,
  with no difference of large means) and the noise per reply c = N·(mean |g|² − |s|²), so E|g|² = |s|² + c/N. The
  noise scale b = c/|s|² (McCandlish et al.); infinite if |s|² ≤ 0, 0 if c ≤ 0. Each estimate carries a 90%
  interval from a leave-one-block-out jackknife on the log scale (Student's t with 7 degrees, 1.895). Pooled cells are
  averaged with weights in proportion to N (the N = 64 cell's |s|² is the noisiest).
  - Per level, b_k from its G = 8 cells pooled (k_3's from its three); each cell's own b is reported, which checks
    the 1/N law. At k_3, b_2 and b_16 from the G = 2 and 16 cells alone: the standardized advantage makes |s|² and the
    noise depend on G, so no fit is made across G.
  - AdamW's N ratios √((1 + b/N)/(1 + b/256)) at k_3's b (clock.noise_curve), flat for b ≪ 64 and root for b ≫ 1024,
    with the curve at b's interval. The curve assumes one ratio of noise to signal across coordinates; AdamW divides
    by coordinate, and b is LoRA's at the start (B = 0) and falls as the paid share rises; the paper says so, and
    every AdamW run logs adam_ratio, the root mean square of its normalized step m̂/(√v̂ + ε). b is also the whole
    reward's: its signal holds the gate's and the verdict's parts, the same at every level, so b_k can come out about
    equal across levels while the rewarded direction is far noisier at k_1; the second-order check's first-order
    velocity in the rewarded direction (below) is set beside the b-forms, and the paper says so.
  - Per level, AdamW's factor √(1 + b_k/256); the dial's clock under AdamW is τ_k times that factor, which is D2a's
    target and D2c's clock form (section 3). **Fallback:** if any b_k is infinite, no factor is used: D2a and D2c read
    the plain log ratios, and noise_scale.json's fallback says at which levels. If the corrected clock's k_1 ratio is
    within 1.5 of the N·p law's, the dial call is reported as a description and the claim's last clause is
    reworded before the runs.
  - The G dial's noise form (above), with g_cancels, and g_fallback naming any G whose b is infinite (B1 then has
    no noise form); the matched pair's AdamW ratio and BM's table (below); the retuned N = 64 arm's ratio.
  - D2b's target, 13·τ_k with no gate, carries neither the noise factor nor the gate. Where a level's factor times its
    gate ratio (τ_k over τ_k with no gate) exceeds 2 (noise_scale.json's d2b_factors), D2b would fail by construction
    under the corrected clock; it is then reported as a description (d2b_description) and the pace is not read.
- **The second-order check, before the lock** (round 6; evidence.velocity, predictions/velocity.json). The N forms
  above are first order in the rate. The step's noise also moves the rewarded log-odds at second order, on average by
  (rate²/2)·tr(HΣ)/N per update under SGD (H the log-odds' curvature, Σ/N the gradient's covariance): a drag that goes
  as rate/N and, at a quarter of the batch, can delay SGD's take-off where the first-order form says it does not (a
  drag of .13 of the velocity at N = 256 gives T(64)/T(256) = 1.8). It is measured on the starting model:
  - **The probe.** Per level, Λ̄_k: the mean over the level's probe yes items (a cut, both classes non-empty, a
    positive gap) of the paid class's log-odds against the rest, over the candidates that hold all but 1e-3 of each
    class's mass (at most 64 per class); q_k its gradient on LoRA's B at the measuring adapter (A's is 0 at B = 0).
  - **The replay.** Per trained cell, the cell's measuring run's per-update gradients on B (saved on the cluster
    only), fed in order to the trained cell's own optimizer (its rate, betas, ε, clip) acting on a shadow copy of B
    that starts at 0; at updates 8, 16, ..., 64 Λ̄_k is read with B set to the shadow: change(t), and its linear part
    q_k·B̃(t). The gradients are all drawn at the start, so the replay holds the optimizer's first steps, momentum,
    the clip, the updates with no mixed group (skipped, as training skips them) and the curvature along the
    accumulated step, noise included, and leaves out every change of the gradients as the model moves. **Every cell is
    read at 64 updates**: the N = 64 cell's 256 saved updates are four replays of 64, each from B = 0 with a new
    optimizer, and its numbers are their means. Per cell: L = linear(64)/64, D = (linear(64) − change(64))/64 (the
    drag), V_roll = L − D. Each with a leave-one-block-out jackknife (replicate j drops the j-th eighth of every
    replay). V1, the first-order velocity (−rate·q·m̂ under SGD, −rate·Σ q_j m̂_j/(√v̂_j + ε) under AdamW, from the
    cell's block sums), beside it; under AdamW it counts the updates AdamW skips (its step is about V1·√(1 − q0)) and
    uses unclipped sums, which the replay has exactly. The measuring runs use the adapter of seed 0; the replay refuses
    a probe made at another seed, task or model, and a measuring run whose noise.json does not hold all its updates
    (a measuring run is never resumed: GradSums refuses to write over saved gradients).
  - **R0, the scope check** (velocity.scope_check; level k_3, G = 8, the base rate, both optimizers at N = 64, 256 and
    1024; it refuses if one is missing).
    - **SGD.** L is pooled over the three cells, weights 1 : 1 : 4, the replies replayed (N = 64 holds four replays
      of 64; the first-order velocity does not depend on N). ρ_N = (L − D_256)/(L − D_N), N = 64 and 1024, against 1. Its 90% interval: block j dropped in every
      replay of every cell at once, 8 replicates, on the log scale (Student's t, 7 degrees).
    - **AdamW.** ρ_N = V_roll(256)/V_roll(N), as two factors; the cells' errors in quadrature. L(256)/L(N) is
      AdamW's first-order N forecast, read from the replay: it holds the division by coordinate, the updates AdamW
      skips, the clip and the first steps, with no premise of one noise ratio. It is BN-curve's target (below), with
      the b-curve noise_curve(b)·√((1 − q0(256))/(1 − q0(N))) printed beside it. (1 − D_256/L_256)/(1 − D_N/L_N),
      against 1, is what R0 reads. AdamW's drag per update does not fall with N while L does, so a "failed" here is a
      forecast that AdamW's N curve is steeper than its first-order one, not a defect.
    - **Passed:** the point within 1.25 of the form and its interval within 1.5 of it, at both N. **Failed:** an
      interval wholly beyond 1.25 of the form; the claim is then reworded before the runs: "the batch does not enter
      the mean step; its noise delays take-off by what the replayed steps say". Since round 8 the replay form is
      offered whatever R0's outcome (below; that rule governs the forms): under SGD it is R0's pooled ρ_N with its
      interval, so when R0 passes it lies within 1.25 of flat and merges into it, and BN-SGD can choose "replay",
      "supported, reworded" (tally.CALLS), only when R0 did not pass. When R0 adds an optimizer's replay form (failed,
      or unresolved with a far point, below), the form stays in BN or BN-SGD whatever the merge says: R0's rule governs
      (round 9). **Unresolved** otherwise: each of that optimizer's three N cells gets one measuring run of twice
      the updates at seed 0 (a run at another seed is refused by the probe; replay_cell splits the run into replays
      of 64, so the weights stay 1 : 1 : 4), and R0 is read again; if still
      unresolved, this file records "second-order check unresolved" with the intervals, and the claim says "to first
      order in the rate; on the starting model the drag lies between x and y". If, unresolved, a point lies beyond
      1.25 of its form at either N, the replay form is added as under "failed" (a large drag read loosely is still a
      large drag); otherwise the forms stand. velocity.scope_check's replay_forms records this reading; the forms
      the tally chooses among are velocity.json's choices (below).
    - **The premise.** ρ_N forecasts T(N)/T(256) if the drag's share stays what it is over the first 64 updates. The
      share at updates 16, 32 and 64 is printed, and the mean path's own share (the replay of the cell's mean
      gradient, no noise). At second order the noise's drag is a drift per update whose share does not grow with t;
      the path's own curvature does, at every N alike. Nothing in R0 or the ratio forecasts is extrapolated to the
      take-off; the absolute times (below) are the one forecast that is.
    - **The noise drag's check.** Under SGD, (D_64 − D_256)/(D_256 − D_1024) should be 4 (a drag of the form a + c/N).
      The twins (N = 64 at a quarter of the rate over 256 updates, N = 256 at the rate over 64, N = 1024 at four times
      the rate over 16; velocity replay --horizon) agree by construction under frozen gradients, up to non-Gaussian
      terms: they check the replay's arithmetic only. The test of rate/N in training is the linear-rule arm,
      b_sgd_n64_quarter.
    - **The rate.** If L − D_64 under SGD is at or below 0 at the point, or still at or below 0 at its 90% interval's
      lower end after the doubling (the jackknife's error of L − D_64 on its own scale, nats per update; a positive
      point whose lower end is at or below 0 asks for the doubling first, and the SGD leg is until then at most
      unresolved; round 9, scope --after-doubling), the SGD rate is halved (at most twice), R0 is
      read again at the new rate, and the change is dated here: `python -m evidence.clock sgd-rate ... --factor 0.5
      "<reason>" <date>` (every factor in force, repeated, in order) writes the rate in force into sgd_rate.json with
      the matched rate and the list of factors, reasons and dates (YYYY-MM-DD; an R0 halving is a factor of .5 whose
      reason names R0), and v3_runs and velocity scope read it. After two halvings, if R0 still asks for less, SGD's
      cells run at a quarter of the matched rate and the SGD leg is reported as run there, with R0's reading: scope's
      branch then says so, and sgd-rate refuses a third R0 halving. Halving the rate
      also halves the drag's share at every N, and it leaves the rate no longer matched to AdamW's first step; the
      paper says both. At a quarter of the matched rate the linear-rule arm runs at a sixteenth, and its horizon is
      checked against its forecast take-off before the runs.
    - **The candidates read (round 12, after the development dry run's first replay).** The sets kept at the start hold
      .999 of each class's starting mass, a median of 6 unpaid candidates a prompt there of about 400. That replay moved
      the log-odds by 21.4 nats on the kept sets and by 13.7 on all candidates (32 prompts, 64 updates): candidates too
      unlikely to be kept came to lead. So every replay first scores every candidate with B at the first replay's
      shadows after 16, 32 and 64 updates and adds each class's likeliest there by the same rule
      (velocity.refine_items; the shadows do not depend on what is read).
    - **Checks printed with it.** The candidates: on 32 items, the change over the sets read against all candidates at
      updates 24 and 48 of the cell's last replay, whose shadows did not choose them. The rounding: in the development dry run, marks 8 and 64 read once with
      the model in float32 as well (the probe reads B through the adapter in bfloat16, and `linear` is exact).
  - **The replay against training.** R0's trained N cells (k_3, G = 8, both optimizers at N = 64, 256 and 1024: a_k3,
    b_n64, b_n1024, b_sgd_g8, b_sgd_n64, b_sgd_n1024) keep their adapters after 16, 32 and 64 updates (train
    --save-at). Λ̄_k is read on them, and the observed change from the run's own start, its seed median, is printed beside
    the replay's change(t) at the same marks (`python -m evidence.velocity path`: velocity.observed_path per run,
    velocity.path_check per cell: the ratio of observed to replayed change, and the N ratios change(256)/change(N) on
    each side, per optimizer and mark). The trained runs start from their own seeds' A (the replay from seed 0's),
    so this checks the replay's premise, frozen gradients over 64 updates, on the path; it is reported, not a test.
  - M6 (round 7: V1's ratios against the b-forms across the dial and G) is dropped before the lock: step 2d probes
    and replays k_3 and, for BR4's pair alone, k_4, so V1 across the dial is never computed, and across G at k_3 B1's replay form (below)
    carries what V1 would.
- **Round 8: the replay's forecasts, fixed before the runs** (velocity.forecasts, in predictions/velocity.json's
  forecasts). Every k_3 measuring run (N = 64, 256, 1024 at G = 8; G = 2 and 16 at N = 256) is replayed under both
  optimizers at the base rate and clip, the dithered run and the reward-noise run under both, the k_4 G = 8,
  32-item run and its reward-noise run under AdamW (BR4), and the N = 64 and 256 runs under SGD at the binding clip
  and its rate. From them:
  - **Every ratio with its interval.** Each forecast is V_roll(base)/V_roll(x) with its 90% jackknife interval (the
    same block dropped in both cells, as R0's). A cell whose V_roll is not positive forecasts no take-off within the
    replay's reach: velocity.json records it ("velocity not positive", the cell named), scope prints it, and the tally
    reports it beside the choice; it is not a form. If such a choice's cell is then censored in most of its seeds,
    the choice reads "no take-off, as the replay forecast", a description (round 9): no form can explain a stall the
    replay forecast. scope writes nothing while a planned forecast has no replay
    (each replay's file name carries its optimizer, level, G, N, rate, clip and dither, so none overwrites another).
  - **Replay forms for N and G, always.** T(N)/T(256) and T(G)/T(8), per optimizer, are a form of BN, BN-SGD, B1 and
    B1-SGD ("replay"); under SGD the N form is R0's pooled ρ_N (one pooled L: SGD's first-order velocity does not
    depend on N). If at every size a first-order form lies within 1.25 of the replay's ratio (the point decides, round
    9), the replay confirms it and is not added (velocity.merged): "flat, as the replay confirms". A form that lies
    only inside the replay's interval is reported as not excluded ("the replay does not exclude flat"); both stay.
    **A rival's number is not a confirmation** (round 10; velocity.RIVALS): a replay nearest a form of another account
    (the count in BN, BN-SGD, B1, B1-SGD and BC; the credited forms in BD, BD-SGD, BR, BR-SGD, BR4, BX, BX-SGD and BJ)
    keeps both ("coincides with <form>"), and the tally names the two together if either is chosen.
    R0's outcome sets the wording; for BN and BN-SGD its replay_forms also keep the form (above). B1 choosing "replay" reads as AdamW's measured response (the noise form's row), B1-SGD's
    as the clock's. BM-SGD is a description when BN-SGD holds the replay form (one decision for both).
  - **The forms and their tables, built once.** velocity.final_choices writes every choice's final forms, after the
    merge, into velocity.json's choices, with how the replay entered ("confirms <form>", "none confirmed", "no
    forecast", "velocity not positive", "R0's replay form"), the forms not excluded, and its chance tables
    (clock.b_chances at the choice's fewest seeds: BN, BN-SGD, B1-SGD, BC and BR4 3, B1, BD, BD-SGD, BR, BR-SGD, BX,
    BX-SGD and BJ 5, BD, BD-SGD, BR, BR-SGD, BX, BX-SGD and BJ also at 3 for the second cut; log-SD .3 and .45), the N and G calls' chances on those forms, and the
    chance that SGD's absolute-time criterion is met when its forecasts are right. The tally chooses among exactly
    these forms.
  - **The dither test, BD and BD-SGD.** b_dither and b_sgd_dither: N = 256 at k_3, each reply's advantage zeroed with
    chance z = .75, else times 4 (grpo.dithered, --dither .75; mean 1, second moment 4), 5 seeds each. The expected
    gradient, and SGD's expected step, are unchanged; AdamW's step is not, since its normalizer grows with the noise,
    which is what BD measures. The noise grows at least fourfold (more where a group's replies share a component: the
    dithered advantages no longer sum to zero in a group; the dithered measuring run, drawing the plain run's replies,
    measures the true factor). The rewarded replies per update do not change. T(dither)/T(plain) against four forms:
    exposure, 1 (under SGD named "the mean step", which forecasts 1 as well: SGD's 1 is not credited to exposure);
    reply-level credited exposure, 4 (a reply whose advantage is zeroed is not credited, so four times the replies);
    the count's credited exposure, 1/E[1 − z^m | the group wins] over the k_3 pass samples' winning groups of 8 with
    m paid replies (clock.credited_count; between 1 and 4, near 4 when winning groups hold one paid reply; a group whose eight replies
    are all paid counts as winning here, as the count defines a win, though plain GRPO gives it no advantages); and the
    replay's V_roll(plain)/V_roll(dithered), merged as above. Under SGD the replay is near 1 and BD-SGD tests the mean
    step against both credited forms. **z's rule** (round 9): AdamW's forecast leaves 1.25 of exposure only for b
    above about 60 at z = .75 (22 at z = .875). z is set from development's b at k_3 (clock.pooled_noise on the three
    development G = 8 measuring runs, step 2c): .875 if b is below 60, else .75; the value and the date are written
    here before the lock, and the dithered measuring run and arms use it. If every mixed group's advantages are
    zeroed in an update, training still takes AdamW's step on a zero gradient (momentum moves the adapter) while the
    replay skips it; at N = 256 the chance is negligible.
  - **The ReDit contrast, BR and BR-SGD** (round 9). ReDit (arXiv 2506.18631) adds zero-mean noise to GRPO's rewards
    before the group is standardized and reports faster convergence. b_redit and b_sgd_redit: uniform noise on
    [−.05, .05] on each reward before standardizing (grpo.update's reward_noise, --reward-noise .05; draws seeded per
    update), 5 seeds under each optimizer (SGD from 3 in round 10). A group whose rewards agree now has advantages from the noise alone, so the noise
    is added where the dither of BD only rescales. The rewarded replies per update do not change, so exposure (under
    SGD the mean step) forecasts T(noise)/T(plain) = 1; the replay of the reward-noise measuring run forecasts its
    own ratio. **Round 10: the credited forms.** A group whose replies are all paid gets advantages from the noise, so
    its paid replies are credited where plain GRPO gives them none: reply-level credited exposure forecasts
    E[m·1{m < 8}]/E[m] and the count's P(1 ≤ m ≤ 7)/P(m ≥ 1), m the paid replies in a group of 8, from the k_3 pass
    samples (clock.noise_credited; below 1, ReDit's direction). BR and BR-SGD are three-way: a credited form faster,
    exposure (the mean step) 1, the noise account's replay (merged as above). A description only if the replay
    confirms 1 and every form lies within 1.25 of 1. The direction is reported (tally: "faster" if the ratio's 95%
    seed interval lies below 1, "slower" above 1, else not resolved); ReDit's speed-up is a ratio below 1, and
    exposure's sentence is not read when the direction is "faster". The direction rule's power (development's toy:
    "faster" at a true ratio of .7 about a third of the time at 5 against 5 seeds) is printed beside it, so that "not
    resolved" is never read as "no speed-up". The logged mixed-group share stays the rewards' own (grpo.update).
    With the noise every group's rewards differ, so AdamW skips no update, where the plain run skips its q0(256) of
    them: the replay carries this (it skips only zero gradients), exposure and the credited forms do not.
  - **The ReDit contrast at k_4, BR4** (round 10). ReDit's starting models already solve much of their
    tasks (test accuracy 39% to 85% before training, its Table 2), though it calls its rewards sparse and discrete; k_4,
    the design's least rare level, is the nearest here.
    b_redit_k4: AdamW at k_4, N = 256, --reward-noise .05, 3 seeds, against family A's k_4 cell (5 seeds). As BR, at
    k_4: exposure 1, the credited forms from the k_4 pass samples, and the replay of the k_4 reward-noise measuring
    run against the k_4 G = 8, 32-item run; the direction reported (its power at 3 against 5 seeds, the same
    toy at log-SD .3: "faster" at a true ratio of .7 about a third of the time, and at a true ratio of 1 about 4% of
    the time, against about 1.5% at 5 against 5). With BR it gives ReDit's lever at two rarities.
  - **The dither beside the batch, BX-SGD and BX** (round 9). At z = .75 the dithered N = 256 run has about N = 64's
    noise at N = 256's rewarded replies. Under SGD, (T(64)/T(256), T(dither)/T(256)) is one choice, BX-SGD: the
    noise account forecasts the replays' pair (R0's pooled ρ_64 and BD-SGD's replay), reply-level exposure (4, 1),
    reply-level credited exposure (4, 4). It is the design's test of a drag at fixed exposure. Under AdamW, BX reads
    T(64)/T(dither): the skip factor √((1 − q0(256))/(1 − q0(64))) with R0's q0,
    exposure 4, reply-level credited exposure 1, the count's credited 4/its factor, and the replay
    V_roll(dithered)/V_roll(64). Xia et al. (arXiv 2612.11064) used a dither
    for forgetting with Adam's second moment frozen; here the moment is live and SGD is the control. BX-SGD also
    carries the count's credited pair (4, its factor).
  - **AdamW's dither read with the batch, BJ** (round 10). As BX-SGD under SGD: (T(64)/T(256), T(dither)/T(256)) is
    one choice over b_g8, b_n64 and b_dither (5 seeds each, no new runs): exposure (4, 1), reply-level credited (4, 4),
    the count's credited (4, its factor), and the replays' pair (BN's N = 64 replay, with its skips, and BD's
    replay). Every exposure account puts the first key at 4 and the noise account near the b-curve; the second then
    parts the exposure accounts. It is AdamW's reading of the dither; BD and BX are reported beside it. On
    development-like counts BD alone names the noise account in .25 to .59 of experiments where it is true, BJ in .97
    to 1.00 (log-SD .3; a toy through clock.b_chances, to be printed from the predictions).
  - **The binding clip, BC.** b_sgd_clip_x8 and _x32: plain SGD clipped at half the k_3 N = 256 measuring run's median
    gradient norm, at twice SGD's rate in force (clock.sgd_rate's clip and clip_rate, so that a typical clipped step at
    N = 256 has the unclipped step's size), 3 seeds at N = 64 and 256. T(64)/T(256) against flat, root, the count and
    the replay at that clip (merged as above; flat, root and the count are anchors here, since they carry no skip
    factor, and the replay is the forecast); a description if the replay confirms flat. The share of clipped updates
    is reported per run, against the run's own clip. A normalized step lets the batch enter through its noise, as
    under AdamW (towards a root where the noise dominates, flat where the signal does); it does not bring the count.
  - **Absolute take-off times** (no fitted constant): per N cell at k_3 and optimizer, the take-off as the clock
    would time it with V_roll as its rate: the median of the positive gaps Λ_i at k_3 (family_a.json's item_gaps; the
    items paid at the start left out) over V_roll, in updates. Beside it: the median probe item's log-odds deficit
    (−ℓ_i(0))₊ over V_roll; the same gap over L alone (what the second-order term changes); and the implied updates per
    unit of the clock's time (the N = 256 forecast over k_3's τ, beside D2b's 13). **Under SGD a criterion** (round 9), **and since round 11 the call "when"** (section 1):
    met if each SGD N cell's seed-median take-off lies within 1.5 of its forecast, with its chance when the forecasts
    are right in velocity.json (counting the runs censored at the cells' last updates, 450, 450 and 250), and when they run
    early by 1.15, 1.3 and 1.5; within 2 is reported beside. **The baselines** (round 11; tally.baselines), fixed here:
    (a) "fit": the setting's own N = 256 median, taken as the forecast at N = 64 and 1024, which is the time of Heckel et
    al. and of Mroueh with its free step constant fitted on one run and every update counted; (b) "carried": in the replication settings, the first
    setting's updates per unit of the clock's time at N = 256, times the setting's own τ at k_3, for all three cells;
    (c) the same times the ratio of the first setting's SGD rate to this one's. The replay is "better" than a baseline
    if its summed squared log error over the cells that baseline forecasts is the smaller. If a setting's own N = 256
    median is censored it has no (a); if the first setting's is, no setting has (b) or (c). On development-like numbers a
    forecast early by more than about 1.15 loses (a) where the batch does nothing, and the paper says so if it happens.
    If the development forecast of SGD's N = 1024 take-off is beyond 170 updates, b_sgd_n1024 and its replications run to
    350 updates in all three settings, with ABSOLUTE_HORIZONS and the run lists changed before the lock (the last updates
    given as 250 for these cells elsewhere in this file then read 350). If the hours for that are not available, the
    runs keep 250 updates and the chances above, which count the censoring, are quoted with the call. **AdamW has a criterion of its own, below.**
    **Which forecast the call reads (round 12; written 2026-12-15, before any replay had been read).** The distance and
    the speed are read on one quantity, the prompt's margin: the log-probability of its likeliest paid quote less that
    of its likeliest unpaid one (velocity.item_margins), minus the gap at the start; the greedy quote turns paid where
    it crosses 0. The paid class's log-odds, read before round 12, move at another speed. Two steps:
    - *frozen* (velocity.item_take_off, "absolute_margin"): prompt i crosses at s_i, where its margin's replayed path
      passes its gap (velocity.crossing: straight lines between the marks, and past update 64 on at the mean speed so
      far, gap_i/v_i; never if it has not risen by then). The path bends within 64 updates on development, so that a
      mean speed would misplace a crossing inside them; the forecast is the median crossing over the prompts with a positive
      gap, which is what the take-off measures.
    - *with the push growing* (velocity.feedback_take_off, "absolute_feedback"): the replay holds the starting model's
      gradients, but under a plain gradient a prompt's expected push grows with the chance p of a rewarded reply, as
      p(1 - p) times the clock's rate at group size G and the starting model's pass rate. Every speed is scaled by
      R(s) = the prompts' mean push now over their mean push at the start, the prompts moving along the frozen path;
      a crossing at s falls at the integral of ds/R from 0 to s. No constant is fitted. Assumed, and stated in the
      paper: one factor for all prompts (they share LoRA's weights), and gradients whose direction stays the start's.
    Under SGD the call reads the second; the frozen one is reported beside it, with the two forecasts read before round
    12. If on development, at N = 64, 256 or 1024, a jackknife replicate of the frozen forecast lies beyond 1.25 of its
    point, every prompt takes the prompts' mean speed instead ("absolute_feedback_shared"; velocity.when_rule; the
    choice is velocity.WHEN_FORECAST, recorded in velocity.json). Under AdamW the same two steps are read, with the growth
    damped (round 13): the size AdamW divides by holds signal and noise, and at N replies an update the signal's share is
    N/b of the noise's, so a step grows as R·sqrt((1 + N/b)/(1 + R²·N/b)); at development's b/N of about 70 that is
    nearly R. It leaves A's motion out (the replay moves B only). **AdamW's times are a criterion of their own
    (tally, absolute_adamw):** met if the seed-median take-off lies within a factor of 2 of the forecast at every N the
    setting judges. The bar is wider than SGD's because the argument is an approximation; the frozen forecast stays beside it.
    **Baselines added in round 12** (tally.baselines), none with a say in the call: *naive*, half of each cell's last
    update; *first order*, the median gap over the first-order speed, no replay; *early slope*, seed 1's N = 256 run
    extrapolated from its first 64 updates as item_take_off reads the replay, at the measuring run's own compute
    (velocity.early_slope; where it falls at or before update 64 it is an observation, and marked so). An uninformed
    forecast, log-uniform over 10, 20 or 40 to 250 updates, meets the 1.5 bar at all three N with chance .11 to .26
    (per-run log-SD .3 or .45, a take-off the same at every N); a right one with .68 to .93.
    **The call's chances with the noise measured (round 12; velocity.directional_noise, absolute_chance).** Every replay
    records b_q, the noise scale along the probe's own gradient: replies times the variance over the squared mean of
    q·g_t. On development it is about 900 replies, against b = 17,878 for the whole gradient. Seed-median chances are
    given with a first passage of squared coefficient of variation b_q/(N T) at each N (exact only for a steady speed; as the
    push grows with the reward, the noise also delays the mean, in one direction, proved for one prompt alone) and the forecast's own relative
    error, one draw for the three cells (they share the gaps and SGD's first-order speed, so they are not three
    independent tests, and the paper says so), beside the chances without them.
    **The calibration, the criterion "when" (round 12, judged since round 13; tally.calibration).** Every SGD cell with a replay of its own is forecast
    the same way (velocity.forecasts' sgd_cells): N, G = 2 and 16, k_m, N = 64 at a quarter of the rate, dropout, ReDit
    and the binding clip. Read: the least-squares slope of log observed on log forecast (if the forecasts span at least
    a factor of 2) and the mean factor between the two, with 95% intervals over the seeds; 1 and 1 if the forecast is
    right. **Met** (tally.calibration_met) if the slope lies in [0.67, 1.5], the median factor between observed and
    forecast is at most 1.5, and every cell but one at most lies within a factor of 2; a cell where only one of the two
    is a time counts as a miss. Why it took the place of the three N cells: SGD's expected step does not depend on N,
    so those are three looks at nearly one number, and a guess met them with chance .11 to .26. N = 64, 256 and 1024 are
    still reported as before, as one look. The bars were set by simulation, before any confirmatory run. With a forecast
    error of .15 per cell they separate well; with development's forecasts and their measured errors (jackknife log
    standard errors of .25 to .65 per cell, from one measuring run each) a right forecast is met with chance .26 to .54
    only, one 1.5 times early with .08 to .19, published scaling from the same base with .13 to .33, and the frozen
    speed, one wait for every cell and the count with .01 or less. Runs do not limit it, the forecast's own error does:
    without that error the chance is .80 to .998 (runs of log-SD .3). **Open before the lock:** forecasts measured well enough
    to be judged (the mean gradient pooled over the measuring runs), and these chances drawn again on them; the bars are
    not widened to make up for a noisy forecast. The setting's own chances go into the predictions
    commit (tally.calibration_chance). In the replication settings, which hold the N cells only, the forecasts do not
    spread and the three N cells within 1.5 stay the reading. Two rivals are scored on the same cells by the root mean
    squared log error: the N = 256 run's time for every cell ("pilot_alone"), and, on the cells it covers, that time
    scaled by published ratios ("pilot_scaled"). Each needs a training run that the forecast does not. Beside it, on the cells it covers, the N = 256 run's time scaled by the published ratios.
    **DRAFT, to take the calibration's place (round 14; tally.curves_met; to be settled after the pilot and before the
    lock).** The calibration judges medians, and a median can lie where the curve is flat: on development about half of the prompts ever
    flip, and the median forecast moves from 69 to 88 updates with a reading choice that moves the curve by .04. So the
    main study would be judged on what the pilot is. Every cell's forecast comes from evidence.push (the measured line, the
    push matrix, the float32 slopes), at the cell's own level, group size and rate. Met if the typical cell passes the
    pilot's marks (median distance between the curves at most .15, median clock factor within 1.5) and every cell but one at
    most lies within .25 and 2. Simulated on ten cells whose waits differ 6-fold, copies of development's provisional forecast
    stretched in time, 3 seeds, for three assumed sizes of the errors (the forecast's, the runs' and the prompts'):

    | If this is the truth | Met (small, middle, large errors) |
    |---|---|
    | The forecast | 1.00, .93, .61 |
    | Every wait 1.5 times, 2 times as long | .55, .40, .28; .01, .03, .04 |
    | One wait in every cell; waits spread as the forecast's square | .07, .04, .06; .03, .02, .01 |
    | Every prompt flips in the end; who flips is unrelated | 0; 0 |

    The calibration's own chance of passing a right forecast was .26 to .54. **Still open:** these chances on each setting's own forecasts; published
    scaling as a judged rival on the same cells (the N = 256 run's observed curve stretched by the published ratio, the
    smaller mean distance wins); and the replication settings, whose three N cells share one forecast under SGD.
    **Prompt by prompt, a criterion (round 12; tally.prompt_times).** Per SGD N cell, each prompt's forecast crossing
    against the seed median of the first evaluation at which its greedy quote is paid, over the prompts unpaid at the start:
    Spearman's correlation, beside that of two orderings with no replay, the gap alone and the starting paid share. Met
    in a cell if the 95% interval over the prompts of the forecast's correlation less the gap's lies above 0. If it is
    not met, the replayed speed adds nothing to the gap prompt by prompt, and the paper says so.
    **Will it ever move (round 13; tally.stall_test), a criterion.** In the same cells: the prompts forecast not to be
    paid by the run's last update, or never, against those whose seed median was not. Read as precision, recall and
    Youden's index (recall less the share of the flipped prompts that were forecast to stall; 0 for a forecast that
    knows nothing). Met in a cell if its 95% interval over the prompts lies above 0; no reading with fewer than 10
    prompts of either kind. Beside it, the gap alone as an order (the area under the curve): it names no update, so it
    cannot say which prompts stall.
    Beside it, reported (tally.paid_curve): the whole curve of the share of prompts paid so far, forecast against
    observed (the seeds' mean): the updates at which a quarter, half and three quarters are paid, and the largest
    vertical distance between the curves.
    **Rarity under SGD, a criterion (round 12; tally.rarity_sgd).** T(k_1)/T(k_4) and T(k_3)/T(k_4) at N = 256 (b_sgd_k1,
    b_sgd_g8, b_sgd_k4; 5 seeds each) against D2c's forms at those levels, the nearest chosen as D2c chooses: the
    logarithm (development 2.72 and 1.39), the root (4.26 and 1.61), 1/p (the count 15.0 and 2.34, the exposure law
    19.8 and 2.66, one class), linear, flat. SGD's push is proportional to p(1 - p) times the clock's rate, so for one
    prompt learning alone the wait would go as 1/p at a finite group; a steady push from elsewhere, however small,
    turns the wait into the logarithm once p is low enough. So the law chosen says at which rarity the one gives way to
    the other, not whether prompts learn from themselves or from each other. b_sgd_k1 runs 900 updates, and a censored median there is a lower bound at 900. The
    forecast's own two ratios (the push growing) are printed beside the laws and are not one of them.
    **How long the speed holds (round 12):** the runs of R0's N cells keep their adapters at 128 and 192 updates too, and
    the observed margins are printed beside the two forecasts' paths.
  - **"AdamW" here is torch's AdamW with weight decay 0** (train.py; its other settings the defaults), in every run and
    replay: its step is Adam's.
- **BN-curve**, a criterion: met if both of AdamW's observed N ratios lie within a factor of 1.5 of the curve's (a
  censored median is not met). The curve is the replay's first-order forecast L(256)/L(N) (R0, above) if each of
  its 90% intervals lies within 1.25 of its point (n_forecast_tight), with the b-curve beside it; the b-curve
  otherwise. The replay's curve is also one of BN's forms, "curve", always once velocity.json exists; BN choosing
  it calls N as "supported" (AdamW feels the batch as its replay says). Its chance when flat,
  root, the count or the curve itself is the truth (5 seeds at N = 64 and 256, 3 at 1024, per-run log-SD .3) is
  clock.curve_chances on that curve (in noise_scale.json for the b-curve). It puts the claim "from
  the starting model alone" on the N dial's form, not only on the dial's ratios.
- **B1** (AdamW's G dial), **BN** (AdamW's N dial), **B1-SGD** and **BN-SGD**: each the form with the smallest sum of
  squared log errors over its observed ratios (tally.b1). A censored median is a lower bound at its own runs' last
  update (250 for N = 1024 under either optimizer, 900 for b_n64_half, 450 for the rest); a censored base makes no
  choice. BN and BN-SGD make the N call, B1 and B1-SGD the G call (section 1, tally.calls). BN-SGD reads N = 64 and
  1024. The predictions commit records each choice's chance under each form, per-run log-SD .3, at the cell's seeds
  (B1's at 5; BN's, B1-SGD's and BN-SGD's at 3, the fewest of their cells), and the SGD tables and the matched pair's
  again at log-SD .45 (unclipped SGD at N = 64 is the noisiest arm).
- **The matched-exposure pairs, BM and BM-SGD.** k_m is the grid level other than k_3 whose sampled paid share at the
  start is nearest, on the log scale, to a quarter of k_3's (clock.match_level on family_a's paid_share; the
  predictions commit's k_match; the level by the share among the candidates beside it, k_match_candidates, and if the
  two differ the paper says which is used: the sampled one, what training pays). So
  256 replies per update at k_m pay about as many replies as 64 at k_3 (on development .86 of them by the exposure law;
  by the sampled replies, 2.7 against 2.4 per update): the exposure laws put the two cells at nearly one time, the ratio
  ((256·p_m)/(64·p_3))^−1.03 (family_b's matched). The clock puts them apart by the dial under SGD, τ_m/τ_3; under AdamW
  that ratio times the noise factors, √(1 + b_m/256)/√(1 + b_3/64) (noise_scale.json's matched_adamw), which may land
  near the exposure law's number. BM is T(b_m)/T(b_n64), BM-SGD is T(b_sgd_m)/T(b_sgd_n64), each choosing between the
  two forms (tally.b1); BM's chance table is in noise_scale.json (bm), BM-SGD's in family_b's matched_chances. **BM is
  a description, not a choice, when its two forms are within a factor of 1.5** (bm's description), and the sentence
  fixed now is: "if the measured noise puts AdamW's forecast on the exposure law's number, the two agree under AdamW
  and part only under SGD". BM-SGD and BN-SGD share b_sgd_n64: BM-SGD is not a second confirmation of the N call; it
  gives SGD a second level of the dial. Reported beside them: T(b_sgd_m)/T(b_sgd_g8), SGD's own dial ratio
  (tally's sgd_dial_ratio); BM and BM-SGD on onsets too (BM_onset, BM_sgd_onset); and the paid replies per update
  each matched cell logged over its first 10 updates (paid_early). **BM-SGD is a description, not a choice, when
  BN-SGD holds its replay form** (velocity.json's choices): a drag at N = 64 lengthens b_sgd_n64 by 1/(1 − 4f) and would read as exposure, and the
  clock's form carries no drag factor. Lyu et al.'s law, its dial ratios and the matched
  ratio read the sampled share (paid_share; the candidates' versions beside them).
- **The rate cross, B-lr.** T(rate)/T(5e-5) at k_3, N = 256 under AdamW, at half the rate: the clock's time is in
  units of 1/rate (2), the published exposure laws carry no rate (1) (clock.LR_FORMS; its chance table at 3 seeds in
  family_b's lr_chances). An exposure law with the rate gives 2 too, so B-lr reads "the published laws carry no rate",
  never "exposure refuted".
- **The retuned N = 64 arm** (b_n64_half): N = 64 at half the rate, the square-root rule for a quarter of the batch,
  run to 900 updates. Reported, T(b_n64_half)/T(base) against noise_scale.json's retuned_n64: the clock's 2 × the
  curve's N = 64 ratio (4 if noise-limited, 2 if not), the published exposure law's 4, an exposure law with the rate 8.
- **The linear rule under SGD** (b_sgd_n64_quarter): N = 64 at a quarter of the SGD rate, 3 seeds, 1800 updates
  (evaluations every 100 after update 450). Under SGD the dynamics depend on N only through rate/N, the second-order
  drag included, so the clock's forecast is 4 at any noise; the published exposure law says 4, an exposure law with
  the rate 16. With b_sgd_n64 at the full rate it separates them: the clock 1 then 4, the published law 4 and 4, the
  law with the rate 4 and 16. Reported (tally's linear_rule_sgd), with the sentence "the exposure accounts' 1/N is
  the scaling rule: linear for SGD, a root for Adam". It also explains an SGD delay at N = 64 if one is seen.
- **K**, reported per run: the paid replies training paid before its take-off, and before its onset (steps.jsonl's
  paid_replies; tally.paid_seen); a censored run's K is a lower bound (K_censored), and K to onset has its ratios too
  (K_onset_ratios). Reported beside it: q0, the share of updates with no mixed group before take-off, which AdamW
  skips and the noise estimate counts as zero (no_mixed_share; material at N = 64). K is about N times the take-off, so it is BN read in the exposure laws' variable and
  a second measuring channel (training's samples, not the greedy probe), not independent evidence. Its predicted ratio
  to the base under each N form is in family_b's k_forms ((N/256) × T ratio: the count's 1; SGD's flat .25 and 4;
  root .5 and 2), set beside the observed seed-median ratios (tally's K_ratios).
- **The per-prompt slope across N**, reported (tally's slopes): D2d's observed slope of the first-paid update on the
  gap, in each family B cell at k_3, and its ratio to its optimizer's base cell: under SGD 1 at every N; under AdamW
  the curve's ratio. It reads the N claim on the probe's prompts, not on one crossing time; it removes measuring noise,
  not seed noise, and the paper says so.
- **The dissociation**, reported (tally.v3): the four dial choices together. The clock reads (flat, flat or root)
  under AdamW, by the noise scale, and (clock, flat) under SGD: the optimizer sets whether G matters, and N·p sets
  neither. The count and the exposure law read count on both N dials.
- **Repetition at N = 1024.** 128 items per update draw through the training items about four times as fast as 32, so
  items repeat sooner there. The tally reports the items each run drew by its take-off (take-off × items per update,
  tally.v3's drawn), and the paper sets them against the training split's size.
- **SGD's rate.** One rate for every SGD arm, fixed before the lock: the geometric mean, over the 64 updates of k_3's
  G = 8, 32-item measuring run, of the rate whose step has the norm of AdamW's first step at 5e-5 (5e-5·√n/|g|, n the
  entries with a gradient; grpo.matched_rate, clock.sgd_rate, predictions/sgd_rate.json). A rate matched per run
  would divide out the same G factor that AdamW's normalization does (|g| at the first step grows with the share of
  mixed groups), and so would a clip (a clipped step has norm lr whatever G), so SGD runs unclipped (--clip 0).
- Reported: every arm's share of clipped updates up to its take-off (AdamW's at 1.0, tally.clipped_share); μ, each
  arm's seed-mean share of mixed groups over updates 0 to 24 (grpo's mixed_groups in steps.jsonl), and the flat form's
  correction from it, √(μ_G·(G − 1)·8/(μ_8·7·G)) (tally.v3).

## 4b. The replication settings: the N call on a second dataset and a second model (rounds 9 and 10; 61 runs)

The N call (section 1) is made again on two settings, each changing one thing from the first:
- **a second dataset** (round 9): HateXplain with the same model, Qwen3-4B, thinking off, at L = 32 (v2's
  predictions for hatexplain-Qwen3-4B); predictions in protocol/v3/predictions/hatexplain/, runs named v3hx_;
- **a second model** (round 10): Llama-3.1-8B-Instruct on ToxicSpans, at L = 24 (v2's predictions for
  toxicspans-Llama-3.1-8B-Instruct, v2's "second model family"); predictions in protocol/v3/predictions/llama/, runs
  named v3ll_.

Their starting-model passes are v2's addenda's. In each, everything is made the same way as the first setting's, by
the same locked code (scripts/v3_runs.py's REPLICATIONS names both):

- **Predictions.** `python -m evidence.clock family-a` on the setting's passes (the levels, k_3, k_m and every
  predicted number), then its own thirteen measuring runs (clock.noise_cells on its levels; on HateXplain also the
  dithered run at k_3, G = 8, 32 items, --dither z; no reward-noise run), `sgd-rate` on its k_3 G = 8, 32-item run (the rate in force for its SGD runs; R0's halving rule
  as in section 4) and `noise-scale` on all of them.
- **Replays and R0.** The k_3 measuring runs at G = 8 with 8, 32 and 128 items, replayed under both optimizers (on
  HateXplain the dithered run under AdamW too), then `python -m evidence.velocity scope --reduced` (with
  `--with-dither` on HateXplain): R0 and the N forecasts, and AdamW's dither forecast where it is run;
  velocity.final_choices keeps BN and BN-SGD on N = 64 and 1024, and BD and BJ on HateXplain. Written to the setting's
  velocity.json, with R0's outcome recorded here; the predictions print the setting's chance tables.
- **The runs** (runs_hatexplain.tsv and runs_llama.tsv, scripts/v3_runs.py's template_second; named with the first
  setting's cells): the k_3 base under AdamW (G = 8, 32 items) and under SGD, and N = 64 (G = 8, 8 items) under both,
  5 seeds each, 450 updates; N = 1024 (G = 8, 128 items) under both, 3 seeds, 250 updates (round 10); SGD's matched
  cell at k_m (b_sgd_m), 3 seeds; on HateXplain AdamW's dither (b_dither, z as in section 4), 3 seeds (round 10).
  29 runs per setting, 32 on HateXplain.
- **What is read** (`python -m evidence.tally --setting hatexplain`, or `--setting llama`, with `--first`, the first
  setting's tally): BN and BN-SGD at N = 64
  and 1024 on their final forms (velocity.json's choices), BN-curve, and BM-SGD on family_b's matched forms, by
  section 4's rules; the N call by section 1's rule on them; on HateXplain BD and BJ (AdamW's dither, alone and with
  the batch); and **the call "when" over SGD's N = 64, 256 and 1024** (sections 1 and 4; each cell's
  seed-median take-off within 1.5 of its forecast, with its chance when the forecasts are right in velocity.json's
  absolute_sgd), beside all three baselines, the two carried ones from the first setting's tally, and AdamW's at 2. The paper reports each setting's call as a replication beside the first
  setting's; they are not pooled. G, the rate cross, SGD's dither, the ReDit contrast and the clip are not run in
  these settings.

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
- **D2a and D2c against the clock with its noise factor** (noise_scale.json's dial_chance_rates): the same nulls and
  truths as above, with that clock as D2a's target and as D2c's clock form.
- **BM-SGD and B-lr** (family_b's matched_chances and lr_chances) and **BM** (noise_scale.json's bm): each form as the
  truth, at 3 seeds; BN-SGD's and the matched pair's again at log-SD .45 (the _wide tables).
- **B1 with the noise form** (noise_scale.json's b1_chances), at 5 seeds.
- **Every family B choice with the replay's forms** (velocity.json's choices, velocity.final_choices): BN, BN-SGD, B1,
  B1-SGD, BD, BD-SGD, BR, BR-SGD, BR4, BX, BX-SGD, BJ and BC on their final forms, at log-SD .3 and .45, with the N and G calls' chances on them. Where
  these exist they replace the first-order tables above for the choices they cover.
- **The calls** (clock.call_chances; "when" in velocity.json's absolute_sgd), each on its own evidence, and the dial, a
  criterion since round 11: the dial (D2a met with D2c sub-linear, and with
  D2b as well) under each family A truth; G (B1 flat or noise with B1-SGD the clock) and N (BN flat or root with
  BN-SGD flat) under each AdamW truth crossed with each SGD truth. family_a.json's calls use the plain log target;
  noise_scale.json's calls use the corrected one D2a is judged against, and the paper quotes those.

The paper prints the rates beside each result.

## 10. Order of work

1. The starting-model passes of ToxicSpans and HateXplain with Qwen3-4B and of ToxicSpans with Llama-3.1-8B-Instruct,
   which v2's addenda make (no training).
2. The predictions, by the code to be locked, on those passes: `python -m evidence.clock family-a`, written to
   protocol/v3/predictions/. They hold the levels, every predicted number and the chance rates, each with its provenance (the code id and the SHA-256 of the analysis files
   and of the pass files read).
2b. The thirteen measuring runs of section 4, and three more at G = 8, 32 items: at k_3 --dither z (z by the rule
   of section 4; the dither test's) and --reward-noise .05, and at k_4 --reward-noise .05 (rounds 9 and 10; sgd-rate
   and noise-scale refuse all three) (clock.noise_cells: train --arm topk --top-k k --top-words L --k G
   --prompts items --optimizer sgd --clip 0 --lr 0 --steps 64, or 256 with 8 items (clock.measure_steps), --seed 0
   (the adapter the probe uses), --eval-at 0 (the model never moves, so one evaluation), by the code to be locked; no
   update moves the model). Every training and measuring run samples at most 256 replies at a time (--sample-rows 256:
   by our estimate one batch of 1024 replies would take most of an H200's memory); the development runs, whose prompts are about
   five times as long, 64.
   Then `python -m evidence.clock sgd-rate` on k_3's G = 8, 32-item run, written to predictions/sgd_rate.json, and
   `python -m evidence.clock noise-scale` on all of them, written to predictions/noise_scale.json.
2c. Before 2b, once: a development pilot on CodiEsp, one seed each, 150 updates, unclipped SGD at the rate measured
   there the same way: G = 8 with 32 items, G = 2 with 128 items, and G = 8 with 8 items (N = 64), the slowest and the
   noisiest arms. It passes if the G = 8, 32-item run takes off by update 120, and in every run the loss stays finite
   and the gate rate stays above half its start. LoRA starts with B = 0, so under SGD the A matrices move little at
   first. If the base does not take off by 120, the rate's factor doubles; if a run fails the other two conditions, it
   halves; each at most once, then the pilot is run again. A change is written here, dated, before the lock.
   **The pilot also reads the N ratio** (round 6): G = 8 with 8 and with 32 items, 3 seeds each, under SGD at that
   rate and under AdamW at 5e-5, 250 updates. If SGD's seed-median T(64)/T(256) on development is above 1.5, the
   development replay is read for the drag before the lock and the reading recorded here (R0 on ToxicSpans still
   decides the forms); the rate is not doubled again without reading the ratio again.
   **The development dry run of step 2d** (round 9): development measuring runs at G = 8 with 8, 32 and 128 items
   and the dithered and reward-noise ones, then one replay of 64 updates timed first, then step 2d on them (both
   optimizers at N = 64, 256 and 1024, which R0 and the N = 1024 forecast need; the dithered run, the reward-noise run, the clipped pair). Printed and recorded
   here: the time per probe read and step 2d's projected hours, b at k_3 (which sets z, section 4), q0 beside
   clock.equal_groups' estimate, the share of equal groups among the yes items' groups (equal_yes in steps.jsonl; the
   logged mixed_groups covers the no items too) beside its per-group chance,
   the dither's and the reward noise's noise factors, the clipped share and the drag's
   block spread. z is fixed at .75 in velocity.DITHER and scripts/v3_runs.py: if the rule gives .875, both change,
   with their tests, before the lock. The dry run has no k_4 pair: BR4's forecast is first read at step 2d.
2d. The second-order check and round 8's forecasts (section 4), after 2b and before 3: `python -m evidence.velocity
   probe` and `... replay` on the measuring runs' saved gradients (about 140 GB on the cluster's scratch; checked
   before 2b): every k_3 cell under both optimizers, the dithered run and the reward-noise run under both, k_4's
   G = 8, 32-item run and its reward-noise run under AdamW, N = 64 and 256 under SGD at the binding clip; and for
   the calibration and the rarity criterion (round 12) the G = 8, 32-item runs of k_1, k_4 and k_m under SGD, each with
   its own level's probe, and k_3's N = 64 run under SGD at a quarter of the rate; then `... scope --probe probe_k{k_3}.json` (k_3's probe at seed 0; scope refuses another; BR4's two replays read k_4's own probe), written
   to predictions/velocity.json (R0, the forecasts with their intervals, and the choices' final forms and chance
   tables), with R0's outcome recorded here.
3. The run lists: `python scripts/v3_runs.py` fills its templates' braces from the predictions into protocol/v3/runs.tsv
   and, from predictions/hatexplain/ and predictions/llama/, runs_hatexplain.tsv and runs_llama.tsv (section 4b; it
   refuses until family_a.json, sgd_rate.json and noise_scale.json all exist in all three).
   A run that needs a value the predictions leave empty is not in it, and a --shadow that needs one is dropped.
4. The lock: this file, the analysis code (clock.py, regime.py, tally.py, dials.py, curve.py, predict.py, velocity.py),
   v3's training
   code, scripts/v3_runs.py, the predictions (every setting's) and the three run lists, in one commit
   (scripts/ci/check_lock.py --write v3). check_lock refuses predictions made by other code than the code it locks,
   and a run list that is not its template filled from them (v3_runs.resolved_text, as the locked script fills it), at the lock and at every check after. The lock comes before v2's first training run and before any of v2's evals.jsonl is
   opened. v2 gains one dated line under its "Changes after the lock".
5. The runs, from runs.tsv, by the locked code (slurm/runs.sbatch checks the code id, and refuses a list whose protocol
   has no lock yet).
6. The tallies, on the finished runs only: `python -m evidence.tally --out results/v3/tally.json` reads protocol/v3's
   lock, runs.tsv and predictions (each checked against the lock's SHA-256), checks every finished run's config against
   its line of runs.tsv and the lock's code id (predict.checked_config), and computes every criterion above from the
   runs' saved replies and evaluations (tally.v3). Runs not finished and runs that failed are listed and left out.
   The replication settings': the same with `--setting hatexplain` or `--setting llama` (runs_<setting>.tsv against
   predictions/<setting>/) and `--first`, the first setting's tally (SGD's carried baselines).

If compute runs short, the cuts, in order: b_n64_half; the replication settings' b_n1024 (AdamW's); b_redit_k4; seeds 4
and 5 of b_dither, b_sgd_dither, b_redit and b_sgd_redit; seeds 4 and 5 of the replication settings' N cells; b_sgd_n64_quarter; b_n1024; the replication
settings' b_sgd_n1024 (round 11: the call "when" needs it there, and has no call without it); b_g2 and b_sgd_g2; b_sgd_g16 (the G call's cause then
stays open); b_lr_half; seeds 4 and 5 of b_sgd_g8 and b_sgd_n64; family A to 4 seeds; the rest of family B, with
b_sgd_n1024, b_sgd_n64, b_sgd_g8, b_sgd_m and b_m last (BN-SGD and BM-SGD, the readings of exposure that the noise
cannot confound). With a setting's N = 1024 cells cut, BN and BN-SGD read N = 64 alone, and BN-curve and SGD's absolute times have no verdict
there (their N = 64 and 256 values are reported). The same holds in the first setting: with b_n1024 cut and b_sgd_n1024
kept, BN reads N = 64 alone and BN-curve has no verdict, BN-SGD reads both sizes, and the N call takes the two choices as
they come. velocity.json's chance tables and the absolute times' chance are for the uncut design: when an N = 1024 cell
is cut, BN's and BN-SGD's tables on N = 64 alone (clock.b_chances on the same forms and seeds) are printed and
recorded with the cut, and those are the ones quoted. A cut is written under "Changes after the lock" before the runs it removes would have started.

## Changes after the lock
