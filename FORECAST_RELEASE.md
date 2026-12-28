# Gradient-probe forecast implementation

This branch preserves the implementation for **Gradient Probes of RL Learnability: Controls and Limits**, a controlled study of what gradient probes measure. It is not a validated practical forecasting tool.

## Source layers

- **v4**, commit `0b85efeaa29cacb7cfd20aa20cae111bbde11dc9`: locked Qwen held-out protocol, amendment-4.3 reader, run records, and official reading.
- **v6**, commit `9f90c5df0fba65d2e4b11c2072a7409e1f1e2e68`: exploratory Llama-constructed true/shuffled probe pilot, starting controls, reader, synthetic fixtures, and process runner.
- **v7**, commit `d88700da40bede1488d9127f6e154d5256a2a33f` plus recovery commit `46c989d0533b98ecb196ba84ce48742e76b7d553`: fresh-outcome confirmation with three independent single-H100 runs and the approved final recovery attempt per seed.

The six v7 scheduling/recovery files were copied byte-for-byte from the preserved execution worktree. `FORECAST_SOURCE_MANIFEST.json` pins their SHA-256 hashes. The original worktree remains separate.

## Evidence boundaries

Protocol v6 is exploratory. Protocol v7 is the locked fresh-outcome confirmation on the same 300 problems and one frozen Llama probe seed; it does not establish fresh-problem generalization or probe-seed stability. Its primary outcome is final sampled capability. The separate R-L3 capability/acquisition analysis is post hoc and does not alter the confirmatory R-L2 reading.

This branch contains the generation and locked-reading implementation. The paper's result readers, stored reports/scores/manifests, and portable raw-input packages live in the companion reproduction artifact. Model weights and final adapters are not GitHub contents. No model generation or training is needed for the CPU tests below.

## CPU verification

Use Python 3.11 and the hash-pinned environment:

```bash
python -m pip install --require-hashes --only-binary :all: -r requirements.lock.txt -r requirements.test.txt
python -m pip install --no-deps --no-build-isolation --editable .
python -m pytest -q tests/test_llama_probe.py tests/test_llama_confirm.py tests/test_numeric.py
```

Expected targeted result: **64 passed**. The release worktree also passes Ruff, formatting, and shell-syntax checks on the forecast implementation.

## Execution and recovery record

The v7 scientific settings remained 100 updates on the frozen 300 problems, fresh outcome seeds 47–49, 64 final samples per probe at 2,048 tokens, and final-adapter retention. Two initial jobs per seed failed in preflight with zero recorded GPU time after macOS AppleDouble files altered directory aggregates. The approved recovery amendment permitted one third and final job per seed; all three completed. No fourth job or additional arm was submitted.

The protocols, machine specifications, readers, and process runners preserve the exact gates, input hashes, cost caps, and stop rules. Fresh model sampling and GPU kernels can vary; deterministic rereads of unchanged archives must reproduce stored outputs exactly.

## Public CI record

[Forecast CI run 52390077517](https://github.com/deb-official/evidence-from-labels/actions/runs/52390077517) passes on commit `12eb6d5b60f7541b390a3a6c93893b1fc3ef0dfb`: Ruff, formatting, shell syntax, and all 64 forecast/numeric tests pass with the pinned tiny-model configuration.

The repository-wide legacy [CI run 52373760205](https://github.com/deb-official/evidence-from-labels/actions/runs/52373760205) was also dispatched on `fca11af`. All three replicate jobs passed. Its Checks and Results jobs failed on historical ShellCheck findings and the labels-v2 lock scope; its Tests job included seven tiny-model resolution failures and the three known labels lock-ID failures. The local full suite independently reproduced the recorded baseline: **547 passed, 1 skipped, 3 failed**, with only those three `test_report_v2.py` lock-ID failures. The forecast-specific workflow tests its changed implementation and explicit local-model setup directly.
