# evidence-from-labels

[![CI](https://github.com/deb-official/evidence-from-labels/actions/workflows/ci.yml/badge.svg)](https://github.com/deb-official/evidence-from-labels/actions/workflows/ci.yml)
[![Protocol: fixed before the runs](https://img.shields.io/badge/protocol-fixed_before_the_runs-2f6f4f)](protocol/PROTOCOL.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25086953.svg)](https://doi.org/10.5281/zenodo.25086953)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-555555)](LICENSE)

**Can a model learn to quote its evidence when nobody has marked any? Here Qwen3-4B is trained with reinforcement learning to check a diagnosis code against a clinical case and to quote the words that support it. The reward for its quotes is computed from one thing only: which codes each training case has.**

A Spanish case report and a proposed ICD-10 code go in; a verdict and verbatim quotes come out. A reply of the trained model to a test case:

```
From the case: … e hiperuricemia; enolismo activo, fumador de 20 cigarrillos / día.
Proposed code: F17.200: Dependencia de nicotina no especificada, sin complicaciones (Nicotine dependence, unspecified, uncomplicated)

Verdict: yes  
Evidence: "fumador"
```

On the 2,699 test items whose code is right, the quotes of Qwen3-4B trained with the label-only reward match the annotated evidence with F1 0.755, against 0.550 when only the verdict is rewarded, 0.403 with the same reward computed from shuffled labels, and 0.770 when the quotes are rewarded for matching the annotated spans (means of 5 runs each; before training: 0.213).

Labels alone did nearly all that the annotated spans did: the label-only reward went 93% of the way from rewarding the verdict alone to rewarding the annotators' spans (statement 3 below). Across seeds, its runs ended within 0.02 of each other in quote F1; the verdict-only runs spread over 0.39.

The reward for the quotes comes from [PLANT](https://github.com/deb-official/plant)'s statistic: over the training cases, how much does each word's presence tell about the code's presence? The words of a case that tell the most are its peak, and quotes are scored by how well they cover it. No annotator's span is read. The same statistic on shuffled labels, which keeps the reward's form and breaks its link to the codes, is the control.

## Why it can work

A reward for evidence only has to put a model's attempts in the right order. Among the replies that Qwen3-4B samples for one case before any training, the label-only score and the score against the annotated spans agree in rank: Spearman 0.61 on average over 57 cases, against −0.06 for shuffled labels. And quoting the single highest-scoring word of a case, with no learning at all, already matches the annotated evidence with F1 0.54 on the test cases when the verdict is given (0.46 for the rarest word of the code's own description, 0.01 for a word at random).

## Results

Means over the runs of each arm on the test items, with the range over the runs in brackets. *Quote F1* is the main measure: on the cases whose code is right, the reply is begun for the model as a yes, and the quotes it writes are compared with the annotated mention, character by character. *Evidence F1* is end to end: the model's own reply counts only if its verdict is right and its quotes are verbatim, so it also rises when a model says yes more often ([why quote F1 comes first](protocol/PROTOCOL.md#what-is-measured)).

| reward for the quotes | quote F1 | evidence F1, end to end | accuracy | words quoted |
| :--- | ---: | ---: | ---: | ---: |
| none: the model before training | 0.213 | 0.147 | 0.709 | 13.0 |
| nothing (verdict only) | 0.550 (0.277–0.671) | 0.482 (0.228–0.630) | 0.792 (0.765–0.807) | 4.2 |
| shuffled labels | 0.403 (0.178–0.585) | 0.318 (0.143–0.559) | 0.794 (0.731–0.827) | 7.8 |
| **labels only** | 0.755 (0.743–0.762) | 0.690 (0.655–0.718) | 0.798 (0.741–0.821) | 1.2 |
| annotated spans | 0.770 (0.753–0.780) | 0.644 (0.519–0.728) | 0.798 (0.770–0.820) | 1.0 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/training-dark.svg">
  <img alt="Quote F1 on development items during training: one thick line per arm, the mean of its runs, and a thin line per run" src="docs/training-light.svg">
</picture>

The statements below were fixed, with the run list and the code that judges them, before the runs were made ([protocol](protocol/PROTOCOL.md)). The scheduler's records show the first of the jobs that made the runs submitted 117 seconds after the lock ([results/slurm/](results/slurm/)). CI checks that nothing the protocol names has changed since, and computes every number on this page again from the raw replies.

|  | statement | verdict | by model |
| :--- | :--- | :--- | :--- |
| 0 | human beats codes, a control | **holds** | Qwen3-4B: holds |
| 1 | plant beats codes | **holds** | Qwen3-4B: holds |
| 2 | plant beats permuted | **holds** | Qwen3-4B: holds |
| 3 | half of the human gain | **holds** | Qwen3-4B: holds |
| 4 | verdicts kept | **holds** | Qwen3-4B: holds |
| 5 | plant beats codes end to end | **holds** | Qwen3-4B: holds |

Every run, with recall, specificity and the label-only score of the quotes: [results/](results/README.md).

Protocol v2 was fixed on 13 December 2026, before any training run in its held-out settings, in commit `87d9673590948c44a96b1e517473569820807673` (not yet public). The SHA-256 of its `protocol/v2/lock.json` is `427b8b8953eee1687eed61e11cf33430f031d74813e3be6d17d1d2b77f08999c`, timestamped with OpenTimestamps.

## Try it

```bash
git clone https://github.com/deb-official/evidence-from-labels && cd evidence-from-labels && pip install -e .
python -m evidence.data                       # CodiEsp from Zenodo, checked by MD5 (CC BY 4.0)
python -m evidence.baselines --split test     # the references that learn nothing
python -m evidence.toy --seed 0               # the idea in miniature, on a laptop in a minute
python -m evidence.train --model Qwen3-4B --arm plant --seed 11 --final test --out runs/plant   # one H200
```

## Reproduce

| command | needs | gives |
| :--- | :--- | :--- |
| `python -m evidence.toy --seed 0 --check` | a laptop, a minute | a policy that quotes one word, trained with each reward from nothing. CI does this with three seeds |
| `python scripts/report.py` | a laptop, a few minutes | every number, table and figure on this page, from the raw replies in results/ |
| `RUNS=protocol/runs.tsv sbatch --array=0-3 slurm/runs.sbatch` | H200s, 10.6 GPU-hours for the 20 training runs and the untrained model | the raw replies |

Versions, model revisions and seeds are pinned. `pip install --require-hashes -r requirements.lock.txt` installs the versions that the runs used, with torch's CPU build.

Sampling is most of the cost of this kind of training. On one H200 NVL, [lm.py](src/evidence/lm.py) samples a training batch of Qwen3-4B (32 items, 8 replies to each, up to 128 tokens) in 4 to 6 seconds, where transformers' `generate()` with its defaults takes 40 to 58. Its docstring says how. With the same attention kernel, the two give the same greedy reply to 64 of 64 development items; with transformers' default kernel, to 58, because kernels round differently in bfloat16 and a near tie can go either way ([results/bench_sampling.txt](results/bench_sampling.txt), from `python scripts/bench_sampling.py`).

## Limits

- One task, one language and one coding system. CodiEsp's annotators marked one or a few short mentions per code; a task whose evidence is spread over a whole document would need another score than the peak.
- The statistic needs labels on many documents, and a code that no other training case has gets no score for its quotes.
- Quotes must match the case exactly, including case and punctuation.
- Replies are sampled without reasoning (Qwen3's thinking is switched off).
- Five runs an arm. The verdict-only and shuffled-label runs ended far apart, so their means are less certain than the others'.

## Cite

See [CITATION.cff](CITATION.cff). The archive on Zenodo, [10.5281/zenodo.25086953](https://doi.org/10.5281/zenodo.25086953), stands for every release and resolves to the latest; each release also has a DOI of its own. Code under [Apache-2.0](LICENSE). CodiEsp (Miranda-Escalada et al., 2020) is CC BY 4.0; the replies in results/ quote it.
