# Results

Written by `python scripts/report.py` from the raw replies and logs in this folder. What each column means, and which statements were fixed in advance, is in [the protocol](../protocol/PROTOCOL.md). The same tables are in `tables.json`, the named numbers and verdicts in `numbers.json`, and the points of the figure in `figures.json`.

## Verdicts

|  | statement | verdict | by model |
| :--- | :--- | :--- | :--- |
| 0 | human beats codes, a control | **holds** | Qwen3-4B: holds |
| 1 | plant beats codes | **holds** | Qwen3-4B: holds |
| 2 | plant beats permuted | **holds** | Qwen3-4B: holds |
| 3 | half of the human gain | **holds** | Qwen3-4B: holds |
| 4 | verdicts kept | **holds** | Qwen3-4B: holds |
| 5 | plant beats codes end to end | **holds** | Qwen3-4B: holds |

## Runs

Every score is on all the test items, with greedy replies, computed again from the replies in `runs/<run>/`. Over the items whose code is right: *quote F1* is the character F1 against the annotated mention of the quotes that the model writes when its reply is begun for it as a yes (`started_test.jsonl.gz`); *evidence F1* is that of the quotes of its own reply (`replies_test.jsonl.gz`) when the reply passes the gate, else 0; *peak F1* is evidence F1 against the label-only peak. *Words quoted*: the median over the replies that pass, on items whose code is right.

| run | arm | seed | quote F1 | evidence F1 | accuracy | recall | specificity | passed | evidence F1 of those that pass | peak F1 | words quoted | GPU minutes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | – | – | 0.213 | 0.147 | 0.709 | 0.641 | 0.777 | 0.646 | 0.284 | 0.099 | 13 | – |
| `codes_s11` | verdict only | 11 | 0.660 | 0.630 | 0.765 | 0.940 | 0.590 | 0.760 | 0.677 | 0.460 | 2 | 29 |
| `codes_s12` | verdict only | 12 | 0.277 | 0.228 | 0.794 | 0.771 | 0.817 | 0.785 | 0.303 | 0.160 | 11 | 41 |
| `codes_s13` | verdict only | 13 | 0.671 | 0.619 | 0.805 | 0.904 | 0.705 | 0.798 | 0.695 | 0.485 | 1 | 29 |
| `codes_s14` | verdict only | 14 | 0.529 | 0.484 | 0.807 | 0.913 | 0.701 | 0.799 | 0.540 | 0.348 | 4 | 33 |
| `codes_s15` | verdict only | 15 | 0.614 | 0.448 | 0.789 | 0.709 | 0.870 | 0.787 | 0.636 | 0.330 | 3 | 30 |
| `permuted_s11` | shuffled labels | 11 | 0.178 | 0.143 | 0.798 | 0.786 | 0.809 | 0.787 | 0.186 | 0.107 | 20 | 47 |
| `permuted_s12` | shuffled labels | 12 | 0.323 | 0.266 | 0.811 | 0.781 | 0.840 | 0.801 | 0.349 | 0.199 | 6 | 38 |
| `permuted_s13` | shuffled labels | 13 | 0.585 | 0.559 | 0.802 | 0.931 | 0.673 | 0.791 | 0.615 | 0.407 | 3 | 40 |
| `permuted_s14` | shuffled labels | 14 | 0.449 | 0.357 | 0.827 | 0.770 | 0.885 | 0.821 | 0.472 | 0.253 | 6 | 33 |
| `permuted_s15` | shuffled labels | 15 | 0.479 | 0.267 | 0.731 | 0.504 | 0.958 | 0.727 | 0.538 | 0.209 | 4 | 39 |
| `plant_s11` | labels only | 11 | 0.762 | 0.655 | 0.811 | 0.837 | 0.784 | 0.804 | 0.795 | 0.514 | 1 | 25 |
| `plant_s12` | labels only | 12 | 0.743 | 0.718 | 0.741 | 0.953 | 0.529 | 0.726 | 0.778 | 0.575 | 1 | 24 |
| `plant_s13` | labels only | 13 | 0.756 | 0.690 | 0.808 | 0.891 | 0.726 | 0.794 | 0.801 | 0.543 | 2 | 31 |
| `plant_s14` | labels only | 14 | 0.756 | 0.707 | 0.806 | 0.911 | 0.701 | 0.798 | 0.789 | 0.572 | 1 | 25 |
| `plant_s15` | labels only | 15 | 0.759 | 0.680 | 0.821 | 0.863 | 0.780 | 0.815 | 0.799 | 0.560 | 1 | 27 |
| `human_s11` | annotated spans | 11 | 0.772 | 0.519 | 0.770 | 0.609 | 0.930 | 0.767 | 0.860 | 0.396 | 1 | 26 |
| `human_s12` | annotated spans | 12 | 0.780 | 0.702 | 0.781 | 0.884 | 0.678 | 0.769 | 0.816 | 0.532 | 1 | 26 |
| `human_s13` | annotated spans | 13 | 0.753 | 0.653 | 0.820 | 0.825 | 0.814 | 0.812 | 0.807 | 0.515 | 1 | 27 |
| `human_s14` | annotated spans | 14 | 0.773 | 0.728 | 0.807 | 0.926 | 0.689 | 0.799 | 0.801 | 0.551 | 1 | 25 |
| `human_s15` | annotated spans | 15 | 0.774 | 0.616 | 0.815 | 0.738 | 0.892 | 0.804 | 0.860 | 0.491 | 1 | 27 |

## During training

Quote F1 on the same 500 development items whose code is right (of 1,000 drawn once), at each evaluation: the mean of each arm's runs, as in the README's figure.

| update | 0 | 25 | 50 | 75 | 100 | 125 | 150 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| verdict only | 0.228 | 0.389 | 0.529 | 0.534 | 0.546 | 0.556 | 0.565 |
| shuffled labels | 0.228 | 0.359 | 0.422 | 0.402 | 0.391 | 0.405 | 0.408 |
| labels only | 0.228 | 0.658 | 0.673 | 0.678 | 0.715 | 0.741 | 0.759 |
| annotated spans | 0.228 | 0.688 | 0.727 | 0.739 | 0.746 | 0.765 | 0.783 |

## Before training

The model before training sampled 8 replies (temperature 1, as in training) to each of 300 training items whose code is right (`runs/untrained/samples.jsonl.gz`). On the 57 items with at least two passing replies that the annotated spans score differently, the label-only score ranks those replies as the spans do with Spearman 0.61 on average, against −0.06 for the same score from shuffled labels. Its favourite reply scores at least the median against the spans on 91% of the items.

## References that learn nothing

Evidence F1 on the test items whose code is right, with the verdict taken to be right, for quotes picked by a fixed rule (`python -m evidence.baselines --split test`).

| quote the run of words | 1 word | 3 words | 5 words |
| :--- | ---: | ---: | ---: |
| around the word with the largest information gain about the code | 0.538 | 0.406 | 0.306 |
| around the rarest word of the code's description that the case contains | 0.459 | 0.370 | 0.291 |
| around a word at random | 0.014 | 0.008 | 0.009 |

## Jobs

The Slurm jobs that made the runs on the list, one GPU each, from the scheduler's accounting (`slurm/sacct.txt`) and the jobs' logs (`slurm/*.log`) as the cluster wrote them. The protocol was locked at 2026-12-11 02:20:09 UTC, and the first job was submitted 117 seconds later.

| job | GPU | runs | submitted (UTC) | started | ended | hours |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| `12584707` | NVIDIA H200 NVL | `untrained` | 2026-12-11 02:22:06 | 2026-12-11 02:22:12 | 2026-12-11 02:31:30 | 0.15 |
| `12584704_0` | NVIDIA H200 | `codes_s11`, `codes_s12`, `codes_s15` | 2026-12-11 02:22:06 | 2026-12-11 02:22:47 | 2026-12-11 04:04:11 | 1.69 |
| `12584704_1` | NVIDIA H200 | `plant_s11`, `plant_s12`, `plant_s15` | 2026-12-11 02:22:06 | 2026-12-11 02:26:04 | 2026-12-11 03:42:53 | 1.28 |
| `12584704_2` | NVIDIA H200 | `permuted_s11`, `permuted_s12`, `permuted_s15` | 2026-12-11 02:22:06 | 2026-12-11 02:27:10 | 2026-12-11 04:33:12 | 2.10 |
| `12584704_3` | NVIDIA H200 | `human_s11`, `human_s12`, `human_s15` | 2026-12-11 02:22:06 | 2026-12-11 02:28:16 | 2026-12-11 03:47:21 | 1.32 |
| `12584705_0` | NVIDIA H200 | `codes_s13` | 2026-12-11 02:22:06 | 2026-12-11 02:29:23 | 2026-12-11 02:58:33 | 0.49 |
| `12584705_1` | NVIDIA H200 | `plant_s13` | 2026-12-11 02:22:06 | 2026-12-11 02:33:55 | 2026-12-11 03:05:22 | 0.52 |
| `12584705_2` | NVIDIA H200 | `permuted_s13` | 2026-12-11 02:22:06 | 2026-12-11 02:59:37 | 2026-12-11 03:39:54 | 0.67 |
| `12584705_3` | NVIDIA H200 | `human_s13` | 2026-12-11 02:22:06 | 2026-12-11 03:06:16 | 2026-12-11 03:33:35 | 0.46 |
| `12584706_0` | NVIDIA H200 | `codes_s14`, `human_s14` | 2026-12-11 02:22:06 | 2026-12-11 02:44:06 | 2026-12-11 03:43:11 | 0.98 |
| `12584706_1` | NVIDIA H200 | `plant_s14` | 2026-12-11 02:22:06 | 2026-12-11 02:46:18 | 2026-12-11 03:11:46 | 0.42 |
| `12584706_2` | NVIDIA H200 | `permuted_s14` | 2026-12-11 02:22:06 | 2026-12-11 03:21:51 | 2026-12-11 03:55:07 | 0.55 |
