# Protocol v7: fresh-outcome Llama confirmation

**Status: author approved on 2026-12-27, including the concurrent three-instance execution amendment and one final recovery attempt per seed after two recorded zero-GPU-time staging failures. The hard cap is 30 actual H100-hours and at most 32 aggregate billed box-hours/$156.48. Create and validate the recovery production lock before the final attempts. Any public code push requires separate approval.**

## 1. Question and evidence boundary

Test whether the frozen Llama-constructed v6 scores replicate against fresh Llama training outcomes on the same 300 problems. The predictors, comparison order, statistical rules, fresh outcome seeds, and execution design are locked before any fresh final outcome is opened.

This is a confirmatory fresh-training-run replication on a fixed problem set. It does not establish fresh-problem generalization, probe-seed stability, newly-solved or greedy transfer, reward-free learning, sharpening, practical forecasting, or a training-use benefit. No fresh problem, probe seed, or additional arm is included.

## 2. Frozen population and predictors

The population is exactly the v6 subset of 300 IDs in its original order:

- Subset file SHA-256 `c10442b37f10c8069e509d88f2efd4f5d692f1e1f66737ac3774ce8fb51f2942`.
- Canonical ID-list SHA-256 `4f07bf7ac80b16c1ce81fddaa460870233e71608cf548f34d19353aa323d1758`.
- Split SHA-256 `59a0955332c273523217bb2760a6efa3c58d67de58656134859b2d772e542067`.
- Problems SHA-256 `4bba94887de72badf2af2259aa3dec850371cdb780695531933952e8954eb0c9`.
- The unchanged 1,758 training IDs remain disjoint from every probe.

The four frozen score columns are `llama_true`, `llama_shuffled`, `llama_starting`, and `llama_negative_length`. Probe seed 611 and starting seed 612 are not changed or supplemented. The reader pins and validates:

- v6 production lock `2a8299640c7bf46e8d20a4a7e3fb0135d971fc6ba641a3b23466bf06b8ce1eab`.
- v6 reader `4dade2c02deded643b2415b88eed03281f9131093e697742858f3a5f6422599b`.
- Report `c79e526eb826af5abea445b9440e0df5cc3cb56bbeba77289339f5d00212e681`.
- Scores `4f3bee0e8567077f9c5aef2887aa3c064f5891a0c83087c68ff834020ad88688`.
- Archived validation `b6bde45bd40cb02c927bce5419fa621c3773359ab18389a5a805610be80d4cfb`.

Before reading any fresh outcome, the v7 reader must reproduce every archived v6 area and paired difference from the 300-row CSV: 32 areas and 40 differences across the majority and three archived per-seed outcomes. It also checks the v6 lock, gates, archived-validation status, subset order, and v4 ROC implementation. It does not regenerate or alter the v6 scores.

## 3. Fresh outcome runs

Use pinned `Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659`. Fresh outcome seeds are **47, 48, and 49**, run concurrently on three separate single-H100 instances, one seed per instance.

Training retains the v4 Llama recipe: 100 updates, 16 training prompts and eight replies per prompt per update, learning rate `5e-5`, clip 1.0, 1,024 maximum new tokens during training, evaluation batch 32, sample rows 64, budget 16,000, and snapshots every ten updates. Greedy evaluations are at updates 0 and 100 at 1,024 tokens; they are integrity records, not another outcome.

At update 100, save the final LoRA adapter and its configuration atomically as `final_adapter.pt` **before final sampling**. The adapter remains after successful completion and can be used only by a separately approved extension.

The fresh outcome is final sampled capability at **2,048 tokens**: 64 temperature-1 replies per probe from the final weights, saved in 64-probe checkpoint chunks. A probe is positive for a seed when at least one reply passes the verifier. The primary outcome is positive in at least two of seeds 47, 48, and 49. Each fresh seed is also reported separately as descriptive evidence.

The separate `--end-max-new 2048` option changes final sampling only. Training and greedy evaluation remain at 1,024 tokens, so this is not a changed training recipe.

## 4. Completion and useful-outcome gates

A completed seed has a matching configuration, all 100 logged updates with problem batches and reply hashes, both greedy evaluation records, a nonempty final adapter, a final end-sample file, a done marker, and a written-file record. Every end-sample row must contain 64 binary `right` and `answered` values and 64 integer token counts from 0 through 2,048.

Verifier failures, unanswered replies, empty replies, and truncated replies remain data. A missing or invalid per-probe record makes that probe incomplete for that seed. Wrong metadata, duplicate JSON keys, extra IDs, duplicate jobs, an unlocked script, an invalid scheduler record, or a manifest mismatch refuses the reading. A missing final output produces an incomplete seed rather than a fabricated failure label.

- Require at least **285** completed probes independently for every fresh seed and at least **285** in the three-seed common intersection.
- On the common intersection require at least **40 majority positives and 40 negatives**.
- For each per-seed descriptive reading independently require at least **40 positives and 40 negatives**. Withhold only a failing seed's areas and differences and record its counts.
- No replacement probe, top-up reply, outcome-dependent exclusion, or gate relaxation is allowed.
- If an integrity, yield, or majority-outcome gate fails, report validation, completion, counts, and costs but emit no fresh ROC areas, p-values, or per-problem fresh score file. A gate failure is a valid result.

## 5. Confirmatory comparisons and descriptive readings

On the common complete set, report the four frozen scores' areas and all six pairwise differences for the fresh majority outcome and each usable fresh seed. Every area carries its sample size and positive count.

The confirmatory family is a fixed sequence of one-sided paired family-cluster permutation tests on the fresh majority outcome:

1. **C1:** Llama true reward minus matched shuffled reward.
2. **C2, only confirmatory if C1 beats:** Llama true reward minus negative starting length.

C1 uses raw scores because true and shuffled pass rates share a scale. C2 uses v4's within-seed mid-ranks because negative length and pass rates have different scales; mid-ranks preserve every ROC area. Both use v4 `perm_swaps` and `perm_test`, 4,000 permutations, permutation seed 1, and strict `p < .025`. The v4 `dedup_lcd.json` family clusters are restricted to the common set. A C1 failure makes C2 exploratory; the reader still reports its numeric result when the outcome gates pass. No reverse, per-seed, or interval claim is confirmatory.

**True minus equal-readout starting sampling is always descriptive.** It is reported prominently but has no confirmatory p-value. The other pairwise differences and every per-seed reading are descriptive. A true-reward majority area below .75 cannot motivate an extension. No extension follows automatically from any result.

### Why this order was fixed

The CPU-only design analysis uses the already-opened v6 majority score/outcome pairs, stratified resampling with replacement, 1,000 draws per cell, and the same probe-level permutation approximation used for v4 planning. C2 uses the same mid-rank rule as the confirmatory reader. At 68 positives, estimated marginal rejection rates are .968 for true–shuffled, .431 for true–sampling, and 1.000 for true–length. The two-claim fixed sequence has estimated joint rejection rate .968; adding raw-score sampling as a gate would reduce it to .428. At 40 positives the corresponding two-claim rate is .823; at 100 it is .990.

These are design-only rates conditional on selected, noisy exploratory relationships. They do not simulate fresh training-run variation or family dependence and are not pilot p-values or promised power. Sampling remains a required descriptive control because the design does not support a confirmatory sampling claim at this size. Source: `design_power.py`, `confirm_spec.json`, and the pinned design output recorded with the production lock.

## 6. Runtime and budget

Use three Lambda H100 80GB SXM5 instances, one fresh seed and one job at a time per instance, through `run_outcome.py`. Each instance has an independent raw root and runner lock. The process runner records the instance ID and writes `submissions.jsonl` and headerless `sacct.psv` using job name `evidence-llama7`, node `lam1`, `gres/gpu:h100:1`, and `h100@80g`.

- Hard total: **30 actual H100-hours**, including every failed, timeout, and continuation job on all three instances.
- Per-seed total: **10 H100-hours**; per-job limit **6 hours**. The recovery amendment permits one third and final job per seed after the two recorded zero-time preflight failures; no further retry is allowed. Three independent ten-hour caps enforce the 30-hour aggregate.
- Before every launch the runner selects the whole-minute limit equal to the smallest remaining per-job and per-seed allowance. Less than 15 minutes remaining stops submission.
- A continuation resumes only the same seed's output folder on the same instance from compatible snapshots and saved final-sample chunks. No attempt resets the design.
- The seeds have no completion-order dependency. A failed seed stops after its third job or remaining allowance without cancelling the other independent seeds. No replacement seed or cross-instance continuation is allowed.
- No standalone GPU smoke run. Unused time authorizes nothing else.
- The separate billing cap is **32 aggregate box-hours/$156.48** at $4.89/hour per instance and includes setup, idle time, monitoring, and transfer on all instances. Sum each instance's launch-to-termination-request elapsed time. Terminate only the three named instances after verified transfer or at the aggregate billing cap; never use `term-all`.

The reader requires every submitted job to have a terminal scheduler state, checks instance identity, one-seed-per-instance assignment, script/GPU/node/attempt/time limits and within-instance non-overlap, and refuses a total above 30 hours or a seed above 10 hours. Concurrent intervals on distinct instances are expected. Report actual H100-hours by fresh seed and total, plus aggregate billed box time and charge. Do not form a cross-system cost or speed ratio.

## 7. Environment, raw archive, and reading

Reuse the verified standalone Python 3.11.16, 76-distribution, and Llama fingerprints from the H100 amendment. Every job checks the interpreter, distribution list, runtime source aggregate, model listing, problems, and frozen split. Models run offline with the local model folder; no token is printed or exposed.

On each instance, capture a full environment listing before its first job and after its last. Each after check passes only when no locked file is missing, every addition is a bytecode cache whose source was in that instance's baseline, and the remaining listing is byte-identical to baseline. Record instance ID, assigned seed, model, code, data, environment, and lock hashes in `instance.json` and the staging record.

Each instance's `run_manifest.json` uses schema `evidence-from-labels/llama-confirm-run-manifest-v1` and covers every file under that instance's raw root except itself. The reader accepts three `--new-root` arguments, verifies every root's hash manifest and exact path set, and maps each root to its fresh seed through `instance.json`. Reader outputs go outside every raw root so rereading never changes a raw manifest. Pull all three sets of logs, scheduler records, configs, evaluations, final samples, final adapters, environment listings, instance records, and manifests before termination; verify them locally first.

From the code repository root, after approval and staging:

```bash
python protocol/v7/read_confirm.py --lock \
  --archive V4_ARCHIVE --pilot-dir results/leetcode-heldout/llama-probe \
  --spec protocol/v7/confirm_spec.json --v4-reader protocol/v4/amend43/lcd_read.py \
  --power protocol/v7/design_power.json \
  --out CONFIRM_READING

python protocol/v7/read_confirm.py --validate \
  --archive V4_ARCHIVE --pilot-dir results/leetcode-heldout/llama-probe \
  --spec protocol/v7/confirm_spec.json --v4-reader protocol/v4/amend43/lcd_read.py \
  --power protocol/v7/design_power.json \
  --out CONFIRM_READING

python protocol/v7/read_confirm.py --run \
  --new-root FRESH_RAW_47 --new-root FRESH_RAW_48 --new-root FRESH_RAW_49 \
  --archive V4_ARCHIVE --pilot-dir results/leetcode-heldout/llama-probe \
  --spec protocol/v7/confirm_spec.json --v4-reader protocol/v4/amend43/lcd_read.py \
  --power protocol/v7/design_power.json \
  --out CONFIRM_READING > CONFIRM_READING/OUT.txt
```

Outputs are `LOCK.json`, `frozen_validation.json`, `confirm_report.json`, `OUT.txt`, and only after gates pass `confirm_scores.csv`. If v7 evidence is added to the paper, assign its result ID and update `sections/forecast/repro.tex`, result links, generated-number hashes, appendix `\supports{...}` mappings, results README, HANDOFF, SESSION_START, and ICML_WORKLOG together.
