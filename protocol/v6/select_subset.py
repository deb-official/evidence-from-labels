"""Freeze an outcome-independent subset of the v4 Qwen analysis population.

The population itself is the locked v4 population: starting greedy passes in fewer than two of Qwen seeds 41, 42, 43.
Within that population, selection uses only problem IDs and the subset seed. It reads no final Qwen outcome, Llama
outcome, probe score, reply length, or new Llama measurement.
"""

import argparse
import hashlib
import json
from pathlib import Path

DOMAIN = "icml-forecast/llama-probe-v6/subset-300/v1"
INPUTS = ["split_lcd_held_kept.json", "more64_61.json", *(f"outcome_{s}/evals/0000.json" for s in (41, 42, 43))]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_sha256(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def dump(value):
    return json.dumps(value, indent=1) + "\n"


def selection_key(identifier, seed):
    message = f"{DOMAIN}\0{seed}\0{identifier}".encode()
    return hashlib.sha256(message).hexdigest(), identifier


def build(archive, seed=601, n=300):
    archive = Path(archive)
    split = json.loads((archive / "split_lcd_held_kept.json").read_text())
    split_ids = split["probe"]
    if len(split_ids) != 779 or len(set(split_ids)) != len(split_ids):
        raise ValueError("the kept split must contain 779 unique probe IDs")
    canonical = json.loads((archive / "more64_61.json").read_text())["parts"]["ids"]
    if canonical != split_ids:
        raise ValueError("the v4 score order differs from the kept split")
    starts = []
    for seed_qwen in (41, 42, 43):
        records = json.loads((archive / f"outcome_{seed_qwen}/evals/0000.json").read_text())
        if set(split_ids) - set(records):
            raise ValueError(f"outcome_{seed_qwen}/evals/0000.json is missing kept probes")
        row = []
        for identifier in split_ids:
            value = records[identifier]["right"]
            if value not in (0, 1):
                raise ValueError("a starting Qwen outcome is not 0/1")
            row.append(value)
        starts.append(row)
    population = [identifier for j, identifier in enumerate(split_ids) if sum(row[j] for row in starts) < 2]
    if len(population) != 772:
        raise ValueError(f"the v4 analysis population has {len(population)} IDs, expected 772")
    if not 1 <= n <= len(population):
        raise ValueError("subset size is outside the analysis population")
    chosen = set(sorted(population, key=lambda identifier: selection_key(identifier, seed))[:n])
    ids = [identifier for identifier in split_ids if identifier in chosen]
    pilot_split = {"problems": split["problems"], "probe": ids, "train": split["train"]}
    split_text = dump(pilot_split)
    subset = {
        "schema": "evidence-from-labels/llama-probe-subset-v1",
        "status": "frozen before any new Llama measurement; pilot protocol approval pending",
        "source_population": {
            "rule": "starting Qwen greedy passes in fewer than two of seeds 41, 42, 43",
            "n": len(population),
            "ids_sha256": ids_sha256(population),
        },
        "selection": {
            "rule": "ascending SHA-256(UTF-8(domain || NUL || decimal seed || NUL || problem ID)); ties by problem ID",
            "domain": DOMAIN,
            "seed": seed,
            "n": n,
            "order": "the locked v4 kept-split order",
            "outcomes_used_for_selection": [],
        },
        "ids_sha256": ids_sha256(ids),
        "pilot_split_sha256": hashlib.sha256(split_text.encode()).hexdigest(),
        "inputs_sha256": {name: sha256(archive / name) for name in INPUTS},
        "ids": ids,
    }
    return subset, split_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args(argv)
    subset, split_text = build(args.archive, args.seed, args.n)
    outputs = {"subset_300.json": dump(subset), "split_lcd_llama300.json": split_text}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        path = args.out / name
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"refusing to replace different frozen output: {path}")
        path.write_text(text)
    digest_path = args.out / "subset_300.json.sha256"
    digest_text = f"{sha256(args.out / 'subset_300.json')}  subset_300.json\n"
    if digest_path.exists() and digest_path.read_text() != digest_text:
        raise SystemExit(f"refusing to replace different frozen output: {digest_path}")
    digest_path.write_text(digest_text)
    print(
        json.dumps(
            {
                "n": len(subset["ids"]),
                "ids_sha256": subset["ids_sha256"],
                "subset_file_sha256": sha256(args.out / "subset_300.json"),
                "pilot_split_sha256": subset["pilot_split_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
