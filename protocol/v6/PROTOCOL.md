# Draft protocol v6: exploratory Llama-constructed probe pilot

**Status: draft for author approval, not locked. No GPU job, including a smoke run, is authorized. The proposed hard cap is 16 A100-hours and also requires explicit author approval. Any public code push requires separate approval.**

The archived Llama final outcomes have already been opened. This pilot is exploratory even after its reader and inputs are hash-locked. It does not test a confirmatory hypothesis and cannot establish probe-seed stability.

## 1. Question and scope

Measure whether probes constructed from Llama-3.1-8B-Instruct itself rank its archived final sampled capability on a fixed 300-probe subset. Compare a true-reward probe, its matched shuffled-reward control, equal-readout starting sampling, and negative starting-reply length. Qwen scores on the same probes are secondary descriptive comparisons.

The outcome is final sampled capability. It is not newly-solved, greedy transfer, a 2,048-token outcome, or evidence that a practical forecast works. Shuffled rewards are verifier rewards computed before permutation; they are not reward-free. No sharpening claim, confirmatory p-value, confidence interval, or new training-use claim is allowed.

## 2. Population and frozen subset

The source population is the locked v4 Qwen analysis population: 772 of the 779 kept probes whose starting greedy reply passes in fewer than two of Qwen outcome seeds 41, 42, and 43. This population rule is unchanged. Selection within it uses no final Qwen outcome, Llama outcome, probe score, reply length, or new Llama measurement.

- Subset seed: **601**.
- For each population ID, compute SHA-256 of the UTF-8 bytes of `icml-forecast/llama-probe-v6/subset-300/v1 || NUL || 601 || NUL || problem ID`. Select the 300 smallest digests, breaking any digest tie by problem ID.
- Retain the selected IDs in the original v4 kept-split order. Preserve all 1,758 training IDs and the original problems hash.
- Canonical ID-list encoding is the IDs in that order, one UTF-8 ID per line, including the final newline. Its SHA-256 is **`4f07bf7ac80b16c1ce81fddaa460870233e71608cf548f34d19353aa323d1758`**.
- `data/subset_300.json` has SHA-256 **`c10442b37f10c8069e509d88f2efd4f5d692f1e1f66737ac3774ce8fb51f2942`**.
- `data/split_lcd_llama300.json` has SHA-256 **`59a0955332c273523217bb2760a6efa3c58d67de58656134859b2d772e542067`**.
- Source `lcd.jsonl`: SHA-256 `4bba94887de72badf2af2259aa3dec850371cdb780695531933952e8954eb0c9`.
- Source kept split: SHA-256 `cc8233d3658f6cfaab81dadd5294673dc467ff216bfb95692d9ceb9519613fd7`.

`select_subset.py` reconstructs the population only from the kept split and the three archived update-0 Qwen evaluations. It writes no reply text and refuses to replace a different frozen output. The reader regenerates and compares both production subset files at lock and run time.

## 3. Model, measuring runs, and replies

Use `Llama-3.1-8B-Instruct`, repository revision `0e9e39f249a16976918f6564b8830bc894c89659`, with v4-compatible settings:

- LoRA and GRPO code from the new v6 branch based on `0b85efe`; the only numerical-code change is logging a hash of each update's generated replies. It does not change sampling, rewards, gradients, or optimization.
- Measuring runs: learning rate zero, 16 updates, 16 training problems and eight replies per problem per update (2,048 replies), constant `--like 5e-5` for the subsequent perturbation, 1,024 maximum new tokens, temperature 1, evaluation batch 32, sample rows 64, budget 16,000, evaluation at update 0 only.
- The training batches come only from the unchanged 1,758 training problems. The 300 probes are read, never trained on.
- True arm: probe seed **611**, output `measure_true_611/` then `llama_true_611.json`.
- Shuffled arm: the same probe seed **611**, output `measure_shuffled_611/` then `llama_shuffled_611.json`. Verifier rewards are computed before shuffling and permuted across all 128 replies in each update batch. Per-update problem IDs and `replies_sha256` must equal the true arm's for all 16 updates. The hash covers the canonical JSON reply-text array, before reward permutation.
- True and shuffled readout: marks **2, 4, 8, 16**, 16 replies per mark, 64 replies per probe. The score is the mean verifier pass over all 64 replies.
- Starting controls: seed **612**, mark 0, 64 new Llama starting replies per selected probe, using the true measuring run only to satisfy the v4 look-file schema. Output `llama_start_612.json`. The sampling score is the mean verifier pass over these 64 replies; the length score is the negative mean of their reply-token counts. Both controls use exactly the same replies.
- No additional probe seed, random-direction arm, temperature arm, short run, whole run, greedy outcome, or fresh outcome seed is part of this pilot.

The runtime code and all five job scripts are hashed into `LOCK.json`. Every job checks the source tree, interpreter, distribution list, model listing, problems, and subset before loading the model. `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and the local model folder are set; no token is needed or printed.

## 4. Archived outcomes and validation

For each Llama outcome seed 44, 45, and 46, a probe is sample-solved when at least one of its 64 archived final replies passes the verifier. The primary descriptive outcome is positive in at least two of the three seeds. Each seed is also read separately.

Before any new Llama ROC reading, the reader must reproduce all eight published full-population controls within 0.00051:

| Scores | Qwen majority outcome | Llama majority outcome |
| :--- | ---: | ---: |
| Qwen true-reward ensemble | .901 | .791 |
| Qwen shuffled-reward ensemble | .931 | .761 |
| Qwen 192-reply starting-sample ensemble | .802 | .713 |
| Negative Qwen starting length | .740 | .726 |

The ROC implementation is the locked v4 `auc`, reader SHA-256 `07bcb0d4a1e0ebdacf66e877bf077239b8a4366b494bba19aa0aa27de31ee465`. `validation.json` is written only after all eight checks pass. A validation failure prevents `pilot_report.json` and `pilot_scores.csv`.

## 5. Completion, missing data, and yield gates

A true or shuffled probe is complete for an arm when it has a valid 16-reply record at every one of marks 2, 4, 8, and 16. A starting probe is complete when it has a valid 64-reply mark-0 record. A valid record has `right` and `answered` lists containing only 0/1 and a `tokens` list of integer lengths from 0 through 1,024, all of the required length.

- Verifier failures, unanswered replies, empty replies, and generation-truncated replies remain data with their in-run verifier values. There is no exclusion based on pass, answered status, length, or truncation.
- A missing or malformed per-probe record makes that probe incomplete for that arm. JSON that cannot be parsed, duplicate IDs/chunks, wrong metadata, a wrong seed/split/direction hash, or a hash mismatch refuses the reading instead.
- The reader may combine completed marks in a final look file with saved 64-probe checkpoint chunks for missing marks. It never treats a partial mark's absent rows as failures. Final and checkpoint files must have compatible `made_with` metadata and post-run manifest hashes.
- Require at least **285 of 300** complete probes independently for each of true, shuffled, and starting sampling, and at least **285** probes in the intersection of all arms. Negative length has the same completion set as starting sampling.
- On that common intersection, require at least **40 majority-outcome positives and 40 negatives**. Otherwise write only validation, yield, outcome-count, and cost summaries; emit no new ROC area or per-problem score file.
- For each per-seed reading independently, require at least **40 positives and 40 negatives**. If a seed misses its gate, withhold only that seed's areas and differences and record its counts.

These are recommended thresholds fixed in this approval draft. They are not to be relaxed after seeing outputs. There is no replacement probe or top-up sample.

## 6. Descriptive readings and continuation rule

On the common complete set, report every area with its sample size and positive count:

1. Primary: Llama true, Llama shuffled, Llama starting sampling, and negative Llama starting length.
2. Secondary: the four corresponding Qwen ensemble scores on the identical probes.
3. The six pairwise area differences among the four Llama scores: true–shuffled, true–sampling, true–length, shuffled–sampling, shuffled–length, and sampling–length.
4. Four same-method cross-model differences: Llama–Qwen for true, shuffled, sampling, and negative length.
5. Repeat 1–4 for the majority outcome and for each outcome seed that passes its useful-count gate.

There are no significance tests, intervals, or multiplicity-adjusted claims. All differences use the same probes and outcome.

The proposed descriptive rule for motivating a separately approved confirmatory study is:

- Consider true first, then shuffled. An arm is continuation-worthy when its majority area is at least **.75**, its majority area exceeds both starting controls by at least **.025**, and its area exceeds both controls in at least **two of the three** usable per-seed readings.
- If neither arm meets that rule, stop the new-probe direction. If one or both meet it, report both and design any confirmatory study separately. Fresh outcomes, retained final weights, 2,048-token evaluation, a new hypothesis order, compute, and a new public action each need separate approval. Unused pilot budget never authorizes that study.
- The true–shuffled difference and Qwen comparisons are descriptive and do not select an arm after the fact.

## 7. Runtime and 16-A100-hour budget plan

Planning uses archived Qwen measurements on 779 probes: measuring runs took 34–40 A100-minutes; true steps took 329–388 minutes and shuffled steps 331–380 minutes. The v4 Llama rehearsal measured about 140 sampled replies/minute. Reducing 779 to 300 probes gives 19,200 replies per four-mark arm and 19,200 starting replies. The larger Llama model and its completed v4 runs support a planning range of about 8–10 A100-hours, not a guaranteed runtime.

| Arm | Jobs | Expected A100-hours | Per-job hard limit |
| :--- | ---: | ---: | ---: |
| True measuring run | 1 | 0.5–0.8 | 1.5 h |
| Shuffled measuring run | 1 | 0.5–0.8 | 1.5 h |
| True four-mark step | 1 | 2.0–3.0 | 4 h |
| Shuffled four-mark step | 1 | 2.0–3.0 | 4 h |
| Starting controls | 1 | 2.0–3.0 | 4 h |
| Total initial plan | 5 | 7.0–10.6 | 15 h if every initial job reaches its limit |

No standalone GPU smoke run is planned. The true measuring run is the first runtime canary. Run the two measuring runs, verify completion and all 16 paired reply hashes on CPU, then run the three sampling arms. At most two measuring jobs or three sampling jobs run concurrently, always one A100 80GB per job.

- The total includes every GPU job, failed attempt, timeout, retry, and checkpoint continuation. Queue time and CPU jobs are excluded. A100 time is the sum of scheduler `Elapsed` seconds for every recorded pilot job; every job must request `gres/gpu:a100:1` with `a100@80g` and run on `d1028` or `d1029`.
- At most two GPU jobs per arm are allowed: the initial job and one retry or continuation. A measuring retry starts from update 0 because a learning-rate-zero measuring run has no training snapshot. A sampling continuation resumes only from compatible saved chunks. Never overlap two jobs for one arm.
- Before any submission, obtain the scheduler total and round the remaining whole minutes down. Set the new job's limit to the smaller of its arm's limit and the remaining time; submit only if used plus requested time is at most 16 A100-hours. If less than 15 minutes remains, stop. A timeout consumes its full recorded time and is not free allocation.
- If an arm cannot finish within its second job or the remaining cap, stop and read only valid completed checkpoints under section 5. Do not change the subset, seed, marks, token limit, or arms to rescue the pilot.
- After all jobs become terminal, export `sacct.psv` and `submissions.jsonl`. The reader refuses active jobs, unrecorded pilot jobs, unlocked scripts, wrong GPU/node allocations, excessive per-job limits, or total use above 16 hours.
- Report actual A100-hours by arm and in total. Keep Explorer pilot costs separate from archived Lambda outcome costs; do not form a cross-system cost ratio.

## 8. Environment and offline inputs

Carry forward the verified v4 targets and require a fresh CPU preflight to match them before the production lock:

- Interpreter: `/projects/MLIRLab/mistill/envs/mistill/bin/python`, Python 3.11.16, resolved-file SHA-256 `bba9c5269e5794349c1b3bf2bcec677315462a4419dadcc3caefd43fb24d8c94`.
- Distribution-list SHA-256: `6399b00515ecd567bda153354c42eb4c69a4efa62ff9f1b7b663d1f7792b5e99`; expected key versions include torch 2.11.0+cu128, transformers 5.16.1, numpy 2.4.6.
- Llama full-content SHA-256: `c4666171a7f1b09624ae0a748a03a119424f3ee6a20d3239c338c6d54c4d1f6f`; quick-listing SHA-256 `d9c4ef4864247fa3b2d1facfa12e04ae99be21b2d78cf24b01c9cc26edb5ded3`.
- Environment full-content SHA-256 over the locked file list: `1fc35d398656fe7184f83a8482a58ac1eb98d8b91a358d2a62111b5ddc7ddc12`. Only the v4 amendment-4.3 bytecode-cache exception is acceptable, and it must be documented again.
- Run full environment/model hashes on the `sharing` CPU partition before the first GPU job and after the last. Use login nodes only for submission and transfers. Never modify the shared environment or model directory. Stage and hash code, data, model files, and any needed packages before execution; compute nodes have no internet.
- Copy outputs off scratch promptly with per-file SHA-256 manifests. Keep all raw outputs, scheduler records, logs, locks, and reader outputs.

## 9. Files, lock, and reader commands

New raw-input layout, rooted at `/scratch/$USER/evid/llama6` during execution:

```text
subset_300.json                  # copied byte-for-byte from data/subset_300.json
split_lcd_llama300.json         # copied byte-for-byte from data/split_lcd_llama300.json
measure_true_611/{config.json,steps.jsonl,noise_sums.pt,done}
measure_shuffled_611/{config.json,steps.jsonl,noise_sums.pt,done}
llama_true_611.json[.chunks.json]
llama_shuffled_611.json[.chunks.json]
llama_start_612.json[.chunks.json]
submissions.jsonl
sacct.psv
run_manifest.json
```

`submissions.jsonl` uses the v4 fields `job`, `method`, `seed`, `part`, `out`, `tres`, `features`, `sbatch`, `script_sha256`, and `recorded`. Methods are exactly `true_measure`, `shuffled_measure`, `true_step`, `shuffled_step`, and `starting_step`; script names are those methods with `.sbatch`. `sacct.psv` is headerless output from:

```bash
sacct -P -D --format=JobID,JobName,State,Submit,Start,End,Elapsed,AllocTRES,WorkDir,NodeList,ExitCode,Timelimit
```

`run_manifest.json` has `{"schema": "evidence-from-labels/llama-probe-run-manifest-v1", "files": {relative path: SHA-256}}` and covers every input the reader opens. Reader outputs are `LOCK.json`, `validation.json`, `pilot_report.json`, and, only when the majority gates pass, `pilot_scores.csv`. The report schema is `evidence-from-labels/llama-probe-pilot-report-v1`.

From the code repository root, the intended commands after author approval are:

```bash
python protocol/v6/read_pilot.py --lock \
  --archive ARCHIVED_V4_SCORES --spec protocol/v6/pilot_spec.json \
  --subset protocol/v6/data/subset_300.json \
  --v4-reader protocol/v4/amend43/lcd_read.py --out PILOT_READING

python protocol/v6/read_pilot.py --validate \
  --archive ARCHIVED_V4_SCORES --spec protocol/v6/pilot_spec.json \
  --subset protocol/v6/data/subset_300.json \
  --v4-reader protocol/v4/amend43/lcd_read.py --out PILOT_READING

python protocol/v6/read_pilot.py --run --new-root NEW_RAW_INPUTS \
  --archive ARCHIVED_V4_SCORES --spec protocol/v6/pilot_spec.json \
  --subset protocol/v6/data/subset_300.json \
  --v4-reader protocol/v4/amend43/lcd_read.py --out PILOT_READING
```

The production lock is made only after the author approves this exact protocol and the 16-A100-hour cap. Synthetic locks and fixtures are tests, not authorization. If any production result is added to the paper, assign its result ID then and update `sections/forecast/repro.tex`, every result link, generated-number source hashes, and appendix `\supports{...}` mappings in the same change.
