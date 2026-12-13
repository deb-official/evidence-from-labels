# Exploratory runs

The logs (`config.json`, `evals.jsonl`) of the exploratory training runs of 150 updates on CodiEsp with Qwen3-4B:
`brevity_s1`, `brevity_s2`, `description_s1` and `description_s2` from [wave1.tsv](../../protocol/explore/wave1.tsv), and
the twelve of [wave2.tsv](../../protocol/explore/wave2.tsv). No statement was fixed for them. With v1's 20 runs in
[runs/](../runs/), their dev quote F1 after 150 updates is protocol v2's development order,
[development.tsv](../../protocol/v2/development.tsv), written by

    python -m evidence.predict development-runs --runs results/runs/{codes,plant,permuted,human}_s1[1-5] \
        results/explore/runs/* --out protocol/v2/development.tsv
