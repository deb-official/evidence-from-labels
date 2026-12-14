# Exploratory runs

The logs (`config.json`, `evals.jsonl`) of the exploratory training runs of 150 updates on CodiEsp with Qwen3-4B:
`brevity_s1`, `brevity_s2`, `description_s1` and `description_s2` from [wave1.tsv](../../protocol/explore/wave1.tsv), and
the twelve training runs (`train`) of 150 updates in [wave2.tsv](../../protocol/explore/wave2.tsv), which also lists
three fine-tuning runs (`sft`) whose logs are not here and four training runs of 750 updates (the label and
human-marks rewards, two seeds each, quote quality read every 50 updates), whose logs are in [long/](long/). No
statement was fixed for them. With
v1's 20 runs in [runs/](../runs/), their dev quote F1 after 150 updates is protocol v2's development order,
[development.tsv](../../protocol/v2/development.tsv), written by

    python -m evidence.predict development-runs --runs results/runs/{codes,plant,permuted,human}_s1[1-5] \
        results/explore/runs/* --out protocol/v2/development.tsv

## Which code made these files

The predictions and the share below record code id `fd10f2a47b846423`, the lock's; each run's log records the code id
it ran with (`3dd8d08fc47b7878` for wave1's four runs, `01712b4f6d04f884` for wave2's). A code id covers only the files
that decide the runs and their evaluation (`evidence.code_id`), not the analysis code (`predict.py`, `curve.py`,
`pool.py`, `share.py`), so each step names its commit. No file in `src/` changed between `0edf83b` and the lock, `87d9673`; since the lock, the
only file in `src/` that changed is `share.py`, which `a68a3e2` added (`git log -- src/evidence/share.py`).

## CodiEsp's predictions

[predictions/codiesp-Qwen3-4B.json](predictions/codiesp-Qwen3-4B.json) holds the predictions of the exploratory study
for the six rewards of its table (the exact-match, label, half-corrupted-marks and verdict-only rewards, description
overlap and brevity) on CodiEsp's 500 dev probe examples with Qwen3-4B. It is exploratory and in sample: the score was
chosen on these examples. `scripts/report_v2.py` reads it for the exploratory study's numbers, and computes each
method's numbers and calls again from its values. Its SHA-256 is
`41d924be67cb682e545b8ea0feece48ffe6e6eb8ff6cefe412c217db17690d32`. It was made in three steps on a laptop's CPU, each
with `PYTHONHASHSEED=1`:

1. The score and agreement over all candidates, from the model-free curves, at `0edf83b`:

       python -m evidence.curve --task codiesp --split dev --items probe --uniform --L 24 --caps 24 --out <dir>
       python -m evidence.predict calls --setting codiesp-Qwen3-4B --task codiesp --summaries <dir> --L 24 \
           --rewards codes,plant,brevity,exact,corrupt50,description --out <file>

2. The starting model's four methods (`start`, `rerank1024`, `rerank16`, `agreement`), at `87d9673`, added by calling
   `predict.model_values` and `predict.add` on the per-item files of a pass of the starting model that was made before
   the lock, not with `curve --model`. This is what `predict model` does, without its check of the files' settings.
   That pass ran on GPUs in eight shards, with a script that is not in this repository (`score_candidates.py`, run on
   a copy of the code with code id `3dd8d08fc47b7878`). For each example it wrote the log-probability of every
   candidate (each run of 1 to 24 words of the note that holds no quotation mark, as `curve.candidates` gives them)
   and 16 replies sampled at temperature 1, each of at most 128 new tokens, with the sampler's generator seeded 1000
   plus the shard's number. Its files (29.6 MB) are not committed; their SHA-256:

       a651c447dda5b78d2327a1378d132f873ff5a70233a8dd0afc0309b9ca7251da  qwen3-4b_probe_0of8.jsonl.gz
       e92a55e6fbc0e7ef64a54985800d6c350de7fd5eba27dbeb15b677fc1678947b  qwen3-4b_probe_1of8.jsonl.gz
       cbe88c1ecedd377bdb0267140d4c1555a20666a1f09fd3b52b4015961c347625  qwen3-4b_probe_2of8.jsonl.gz
       b427eac85ebd6bb3195fd4de301d0bc093b846fa708bac74c083d36cb9adebc3  qwen3-4b_probe_3of8.jsonl.gz
       9d4dc8c85f16bd4431120c57f7f2a47ae3b33ef3ac24e2002535e67c5f06be89  qwen3-4b_probe_4of8.jsonl.gz
       86f07b1fa1a40d4e117bb8ad54b7b152d7a081fcd48d7d37a3ad00997da479a1  qwen3-4b_probe_5of8.jsonl.gz
       139c6445de4216263dda727bb9a08f4f2059d6739e24cf61275e8177fa0abfde  qwen3-4b_probe_6of8.jsonl.gz
       0d7041563d0ff6f19bef471e0bc868bf2c4e7da38d4210945fe030f91de10f04  qwen3-4b_probe_7of8.jsonl.gz

   Agreement on the samples and best of 16 read only the sampled replies, and the candidates only to leave out an
   example none of whose candidates overlaps the marks; none of the 500 was left out. The `start` and `rerank1024`
   values depend on that pass's candidates, and `scripts/report_v2.py` reads neither.

3. The bar and the pass/fail calls, at `b25f1a1`. The bar is the quote quality of the starting model's greedy reply on
   each example, from `exact_s1`'s evaluation at update 0 (`predict.started_values`). That evaluation's replies are
   the same in all 16 exploratory runs that kept their replies, and the bar's mean is the runs' starting level.
   `predict.add` added it as the method `bar`, and `predict.with_pass_fail` recorded the calls. This is what
   `predict bar` does, without its check that the run is a start run of the addenda's run list.

## The share on CodiEsp

[share_codiesp.json](share_codiesp.json) holds the share (`evidence.share`; exploratory, protocol v2 does not fix it)
for the five rewards whose exploratory runs kept their replies at updates 0 and 150 and that pay some quotes more than
others on these examples without a model: the human-marks and label rewards (their runs of 750 updates,
`human750_s1-2` and `plant750_s1-2`, read at update 150), the exact-match reward and half-corrupted marks
(`exact_s1-2`, `corrupt50_s1-2`) and brevity (`brevity_s3-6`). The runs with 50 annotated notes (`annotated50_s1-2`)
kept their replies too, but on these examples their reward is the gate alone, which pays every quote the same; the
frozen-copy reward's preferred quotes would need its model. For half-corrupted marks the file also holds, on the 252
of the 500 examples whose marks its rule moves, its replies' quote quality against the human marks and against the
moved marks. Its runs never paid for these moved marks: they moved marks on training notes only, and the rule moves
each example's marks to random places. `scripts/report_v2.py` reads the file. Its SHA-256 is
`cdc7d7a16b54b21b1b5b3734a62f53669987f07c5bea80a0cd6bf8a9a937e83d`. It was made by the last commit that changed
`share.py`:

    python -m evidence.pool preferred --task codiesp --L 24 --out preferred_codiesp.json.gz
    python -m evidence.share --preferred preferred_codiesp.json.gz --runs <the twelve run folders> --steps 0,150 \
        --out share_codiesp.json

The runs' replies (`train.py --save-replies`) and the preferred quotes are not committed.

## The runs of 750 updates

[long/](long/) holds the logs (`config.json`, `evals.jsonl`) of the four runs of 750 updates in
[wave2.tsv](../../protocol/explore/wave2.tsv), `human750_s1-2` and `plant750_s1-2`, evaluated every 50 updates. They
are kept apart from [runs/](runs/), whose runs make the development order. `scripts/report_v2.py` reads the label
reward's two at update 150, the update at which the share reads them, and the means of both rewards' runs at every
evaluation after update 0.
