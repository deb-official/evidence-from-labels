"""Design-only power for the fresh-outcome Llama confirmation, using the frozen exploratory v6 scores."""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

V4_READER_SHA256 = "07bcb0d4a1e0ebdacf66e877bf077239b8a4366b494bba19aa0aa27de31ee465"
PILOT_SCORES_SHA256 = "4f3bee0e8567077f9c5aef2887aa3c064f5891a0c83087c68ff834020ad88688"
COMPARISONS = (
    ("true_vs_shuffled", "llama_true", "llama_shuffled"),
    ("true_vs_starting", "llama_true", "llama_starting"),
    ("true_vs_length", "llama_true", "llama_negative_length"),
)
CONFIRMATORY = ("true_vs_shuffled", "true_vs_length")
MIDRANK = {"true_vs_length"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def load_v4(path):
    if sha256(path) != V4_READER_SHA256:
        raise ValueError("the official v4 reader differs from its pinned hash")
    sys.path[:0] = [str(path.parent), str(path.parent.parent)]
    spec = importlib.util.spec_from_file_location("v7_design_v4_lcd_read", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scores(path):
    if sha256(path) != PILOT_SCORES_SHA256:
        raise ValueError("the frozen v6 score file differs from its pinned hash")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 300 or len({row["problem"] for row in rows}) != 300:
        raise ValueError("the frozen v6 score file must contain 300 unique problems")
    names = {name for _, left, right in COMPARISONS for name in (left, right)}
    scores = {name: np.asarray([float(row[name]) for row in rows]) for name in names}
    outcome = np.asarray([int(row["llama_sample_solved"]) for row in rows], dtype=int)
    return scores, outcome


def design_power(v4, scores, outcome, positives, draws, perms, seed):
    n = len(outcome)
    pos, neg = np.flatnonzero(outcome == 1), np.flatnonzero(outcome == 0)
    swaps = v4.perm_swaps([str(index) for index in range(n)], perms=perms, seed=v4.PERM_SEED)
    rng = np.random.default_rng(seed)
    cells = {}
    for m in positives:
        if not 0 < m < n:
            raise ValueError(f"cannot resample n={n}, m={m} from the frozen outcomes")
        marginal = np.zeros(len(COMPARISONS), dtype=int)
        gated = np.zeros(len(CONFIRMATORY), dtype=int)
        all_hits = 0
        for _ in range(draws):
            chosen = np.r_[rng.choice(pos, m), rng.choice(neg, n - m)]
            y = outcome[chosen]
            passed = True
            for index, (name, left, right) in enumerate(COMPARISONS):
                _, p, _ = v4.perm_test(
                    [scores[left][chosen]], [scores[right][chosen]], y, swaps, ranked=name in MIDRANK
                )
                hit = p < v4.ALPHA
                marginal[index] += hit
                if name in CONFIRMATORY:
                    passed = passed and hit
                    gated[CONFIRMATORY.index(name)] += passed
            all_hits += passed
        cells[str(m)] = {
            "marginal_rejection": {
                name: int(hit) / draws for (name, _, _), hit in zip(COMPARISONS, marginal, strict=True)
            },
            "confirmatory_rejection_in_fixed_sequence": {
                name: int(gated[index]) / draws for index, name in enumerate(CONFIRMATORY)
            },
            "all_confirmatory": int(all_hits) / draws,
        }
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--v4-reader", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--perms", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--positives", type=lambda text: [int(x) for x in text.split(",")], default=[40, 68, 100])
    args = parser.parse_args(argv)
    if args.draws < 1 or args.perms < 1:
        raise ValueError("draws and permutations must be positive")
    v4 = load_v4(args.v4_reader)
    scores, outcome = load_scores(args.scores)
    result = {
        "schema": "evidence-from-labels/llama-confirm-design-power-v1",
        "status": "design only; archived exploratory outcomes were used, and no fresh outcome was read",
        "inputs_sha256": {"pilot_scores": sha256(args.scores), "official_v4_reader": sha256(args.v4_reader)},
        "method": (
            "For each cell, draw positives and negatives independently with replacement from the frozen v6 "
            "majority-outcome pairs, preserving n=300 and the cell's positive count. Apply v4's paired permutation "
            "test to each single-seed score vector, using raw scores except for mid-ranks against negative length. "
            "The probe-level approximation swaps probes independently."
        ),
        "claim_order": list(CONFIRMATORY),
        "descriptive_comparisons": ["true_vs_starting"],
        "midrank_comparisons": sorted(MIDRANK),
        "alpha": v4.ALPHA,
        "permutations": args.perms,
        "permutation_seed": v4.PERM_SEED,
        "draws_per_cell": args.draws,
        "design_seed": args.seed,
        "n": len(outcome),
        "source_positives": int(outcome.sum()),
        "cells": design_power(v4, scores, outcome, args.positives, args.draws, args.perms, args.seed),
        "limitations": [
            "Rates are conditional on the exploratory v6 score/outcome relationships, which may be selected or noisy.",
            "Fresh training-run variation and family-cluster dependence are not simulated.",
            "These are design rejection rates, not pilot p-values, confirmatory results, or promised fresh-study power",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(result))
    print(dump(result), end="")


if __name__ == "__main__":
    main()
