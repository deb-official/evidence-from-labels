# Changelog

## 0.1.0 (2026-12-11)

First version: the verification task on CodiEsp, the four reward arms, the trainer, the evaluation, the protocol and its results.

Results as data: `results/tables.json` and `results/figures.json` hold the tables of `results/README.md` and the points of the figure, and `results/numbers.json` also each arm's scores, as a mean and a range over its runs. `results/slurm/` holds the scheduler's records of the jobs that made the runs; `scripts/report.py` checks that they made every run on the list, after the lock, and takes the GPU-hours from them.
