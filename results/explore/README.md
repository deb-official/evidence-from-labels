# Exploratory runs

The logs (`config.json`, `evals.jsonl`) of the exploratory training runs of 150 updates on CodiEsp with Qwen3-4B:
`brevity_s1`, `brevity_s2`, `description_s1` and `description_s2` from [wave1.tsv](../../protocol/explore/wave1.tsv), and
the twelve of [wave2.tsv](../../protocol/explore/wave2.tsv). No statement was fixed for them. With v1's 20 runs in
[runs/](../runs/), their dev quote F1 after 150 updates is protocol v2's development order,
[development.tsv](../../protocol/v2/development.tsv), written by

    python -m evidence.predict development-runs --runs results/runs/{codes,plant,permuted,human}_s1[1-5] \
        results/explore/runs/* --out protocol/v2/development.tsv

## CodiEsp's predictions

[predictions/codiesp-Qwen3-4B.json](predictions/codiesp-Qwen3-4B.json) holds the predictions of the exploratory study
for the six rewards of its table (the exact-match, label, half-corrupted-marks and verdict-only rewards, description
overlap and brevity) on CodiEsp's 500 dev probe examples with Qwen3-4B, at the locked code (code id
`fd10f2a47b846423`). It is exploratory and in sample: the score was chosen on these examples. `scripts/report_v2.py`
reads it for the exploratory study's numbers. It was made in two steps:

1. The score and agreement over all candidates, from the model-free curves (`PYTHONHASHSEED=1`):

       python -m evidence.curve --task codiesp --split dev --items probe --uniform --L 24 --caps 24 --out <dir>
       python -m evidence.predict calls --setting codiesp-Qwen3-4B --task codiesp --summaries <dir> --L 24 \
           --rewards codes,plant,brevity,exact,corrupt50,description --out <file>

2. The starting model's four methods (`start`, `rerank1024`, `rerank16`, `agreement`), added by calling
   `predict.model_values` and `predict.add` on the per-item files of a pass of the starting model that was made before
   the lock (16 sampled replies per example), not with `curve --model`. This is what `predict model` does, without
   its check of the files' settings. Those files (31 MB) are not committed. Agreement on the samples and best of 16
   read only the sampled replies. The `start` and `rerank1024` values depend on that pass's candidates, and
   `scripts/report_v2.py` reads neither.
