"""Synthetic known-answer inputs for read_pilot.py. No archived or new model outcome is used."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("true_measure", "shuffled_measure", "true_step", "shuffled_step", "starting_step")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def put(path, value, raw=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if raw else json.dumps(value, indent=1) + "\n")


def direct_area(scores, outcomes):
    positive = [score for score, outcome in zip(scores, outcomes, strict=True) if outcome]
    negative = [score for score, outcome in zip(scores, outcomes, strict=True) if not outcome]
    return sum((a > b) + 0.5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))


def record(right, tokens):
    return {
        "right": [1] * right + [0] * (len(tokens) - right),
        "answered": [1] * len(tokens),
        "tokens": tokens,
    }


def look_file(ids, levels, seed, measured, split_sha, starting=False):
    marks = [0] if starting else [2, 4, 8, 16]
    n = 64 if starting else 16
    parts = {"ids": ids}
    for mark_index, mark in enumerate(marks):
        rows = []
        for index, level in enumerate(levels):
            if starting:
                right, tokens = level, [index + 1] * 64
            else:
                right = max(0, min(16, level - 16 * mark_index))
                tokens = [100 + index] * 16
            rows.append(record(right, tokens))
        parts[f"at {mark}"] = rows
    return {
        "made_with": {
            "measured": measured,
            "rate": 1.0,
            "like": 5e-5,
            "split": split_sha,
            "random": False,
            "heat": 1.0,
            "n": n,
            "seed": seed,
            "max_new": 1024,
        },
        "parts": parts,
    }


def write_run_manifest(root):
    files = {
        str(path.relative_to(root)): sha(path)
        for path in root.rglob("*")
        if path.is_file() and path.name != "run_manifest.json"
    }
    put(root / "run_manifest.json", {"schema": "evidence-from-labels/llama-probe-run-manifest-v1", "files": files})


def write_fixture(folder, bad_validation=False):
    folder.mkdir(parents=True, exist_ok=True)
    archive, subset_dir, new = folder / "archive", folder / "subset", folder / "new"
    excluded = ["x0", "x1"]
    population = [f"p{index}" for index in range(24)]
    split_ids = [excluded[0], *population[:12], excluded[1], *population[12:]]
    selected = sorted(
        population,
        key=lambda identifier: (digest(f"icml-forecast/llama-probe-v6/subset-300/v1\0{601}\0{identifier}"), identifier),
    )[:12]
    selected = [identifier for identifier in population if identifier in selected]
    not_selected = [identifier for identifier in population if identifier not in selected]
    qwen_positive = set(selected[-3:] + not_selected[-3:])
    llama_positive = set(selected[:4] + not_selected[:4])
    llama_46_positive = set(selected[:2] + not_selected[:2])
    pilot_split = {"problems": "a" * 64, "probe": selected, "train": [f"t{index}" for index in range(1758)]}
    put(subset_dir / "split_lcd_llama300.json", pilot_split)
    split_sha = sha(subset_dir / "split_lcd_llama300.json")
    subset = {
        "schema": "evidence-from-labels/llama-probe-subset-v1",
        "status": "synthetic fixture",
        "source_population": {"rule": "synthetic", "n": 24, "ids_sha256": digest("\n".join(population) + "\n")},
        "selection": {
            "rule": "synthetic keyed SHA-256 ranking",
            "seed": 601,
            "n": 12,
            "order": "synthetic source split order",
            "outcomes_used_for_selection": [],
        },
        "ids_sha256": digest("\n".join(selected) + "\n"),
        "pilot_split_sha256": split_sha,
        "inputs_sha256": {},
        "ids": selected,
    }
    put(subset_dir / "subset_300.json", subset)
    put(archive / "split_lcd_held_kept.json", {"problems": "a" * 64, "probe": split_ids, "train": pilot_split["train"]})

    true_levels = list(range(24))
    shuffled_levels = list(reversed(true_levels))
    starting_levels = [64 if index % 2 == 0 else 0 for index in range(24)]
    levels_by_id = {
        "look": dict(zip(population, true_levels, strict=True)),
        "shuffled": dict(zip(population, shuffled_levels, strict=True)),
        "more64": dict(zip(population, starting_levels, strict=True)),
    }
    for method, prefix, seeds, starting in (
        ("look", "look", (21, 22, 23), False),
        ("shuffled", "shuffled", (21, 22, 23), False),
        ("more64", "more64", (61, 62, 63), True),
    ):
        for seed in seeds:
            levels = [levels_by_id[method].get(identifier, 0) for identifier in split_ids]
            put(archive / f"{prefix}_{seed}.json", look_file(split_ids, levels, seed, "b" * 64, "c" * 64, starting))

    for seed in (41, 42, 43):
        start = {
            identifier: {"right": int(identifier in excluded and seed != 43), "answered": 1, "reply": ""}
            for identifier in split_ids
        }
        final = {
            identifier: {"right": int(identifier in qwen_positive and seed != 43), "answered": 1, "reply": ""}
            for identifier in split_ids
        }
        put(archive / f"outcome_{seed}/evals/0000.json", start)
        put(archive / f"outcome_{seed}/evals/0100.json", final)
    for seed in (44, 45, 46):
        records = {}
        for identifier in split_ids:
            positive = identifier in (llama_46_positive if seed == 46 else llama_positive)
            records[identifier] = record(int(positive), [50] * 64)
        put(archive / f"llama_{seed}/end_sample.json", records)

    spec = json.loads((Path(__file__).with_name("pilot_spec.json")).read_text())
    spec["status"] = "synthetic fixture"
    spec["population_n"], spec["subset_n"] = 24, 12
    spec["gates"] = {
        "minimum_completed_per_arm": 10,
        "minimum_common_completed": 10,
        "minimum_majority_positives": 2,
        "minimum_per_seed_positives": 2,
        "minimum_negatives": 2,
    }
    qwen_outcome = [int(identifier in qwen_positive) for identifier in population]
    llama_outcome = [int(identifier in llama_positive) for identifier in population]
    score_map = {
        "qwen_true": true_levels,
        "qwen_shuffled": shuffled_levels,
        "qwen_starting": starting_levels,
        "qwen_negative_length": [-(index + 1) for index in range(24)],
    }
    spec["validation"]["qwen_majority_areas"] = {
        name: direct_area(scores, qwen_outcome) for name, scores in score_map.items()
    }
    spec["validation"]["llama_majority_areas"] = {
        name: direct_area(scores, llama_outcome) for name, scores in score_map.items()
    }
    if bad_validation:
        spec["validation"]["qwen_majority_areas"]["qwen_true"] += 0.1
    spec_path = folder / "pilot_spec.json"
    put(spec_path, spec)

    steps = [
        {"step": index, "problems": [f"t{j}" for j in range(16)], "replies_sha256": digest(f"replies/{index}")}
        for index in range(16)
    ]
    measured = {}
    for arm, folder_name, shuffled in (
        ("true_measure", "measure_true_611", False),
        ("shuffled_measure", "measure_shuffled_611", True),
    ):
        config = {
            "model": "Llama-3.1-8B-Instruct",
            "seed": 611,
            "steps": 16,
            "lr": 0.0,
            "max_new": 1024,
            "k": 8,
            "prompts": 16,
            "eval_batch": 32,
            "sample_rows": 64,
            "budget": 16000,
            "eval_at": [0],
            "shuffle_reward": shuffled,
            "end_sample": 0,
            "sample_at": [],
            "tiny": False,
            "split_sha256": split_sha,
        }
        put(new / folder_name / "config.json", config)
        put(new / folder_name / "steps.jsonl", "".join(json.dumps(step) + "\n" for step in steps), raw=True)
        put(new / folder_name / "noise_sums.pt", arm, raw=True)
        put(new / folder_name / "done", "", raw=True)
        measured[arm] = sha(new / folder_name / "noise_sums.pt")

    selected_indices = [population.index(identifier) for identifier in selected]
    for filename, levels, seed, measured_hash, starting in (
        (
            "llama_true_611.json",
            [true_levels[index] for index in selected_indices],
            611,
            measured["true_measure"],
            False,
        ),
        (
            "llama_shuffled_611.json",
            [shuffled_levels[index] for index in selected_indices],
            611,
            measured["shuffled_measure"],
            False,
        ),
        (
            "llama_start_612.json",
            [starting_levels[index] for index in selected_indices],
            612,
            measured["true_measure"],
            True,
        ),
    ):
        put(new / filename, look_file(selected, levels, seed, measured_hash, split_sha, starting))

    submissions = []
    sacct = []
    for index, arm in enumerate(ARMS):
        job = str(1001 + index)
        measuring = arm.endswith("measure")
        script = ROOT / f"protocol/v6/jobs/{arm}.sbatch"
        submissions.append(
            {
                "job": job,
                "method": arm,
                "seed": 612 if arm == "starting_step" else 611,
                "part": "measure" if measuring else "step",
                "out": f"/scratch/USER/evid/llama6/{arm}",
                "tres": spec["execution"]["tres"],
                "features": spec["execution"]["features"],
                "sbatch": f"sbatch --job-name=evidence-llama6 protocol/v6/jobs/{arm}.sbatch",
                "script_sha256": sha(script),
                "recorded": "2026-12-25T00:00:00-05:00",
            }
        )
        fields = [
            job,
            "evidence-llama6",
            "COMPLETED",
            "2026-12-25T00:00:00",
            "2026-12-25T00:01:00",
            "2026-12-25T00:31:00" if measuring else "2026-12-25T02:01:00",
            "00:30:00" if measuring else "02:00:00",
            "billing=1,cpu=8,gres/gpu=1,mem=64G,node=1",
            "/scratch/USER/evid/code/v6",
            spec["execution"]["nodes"][index % len(spec["execution"]["nodes"])],
            "0:0",
            "01:30:00" if measuring else "04:00:00",
        ]
        sacct.append("|".join(fields) + "\n")
    put(new / "submissions.jsonl", "".join(json.dumps(row) + "\n" for row in submissions), raw=True)
    put(new / "sacct.psv", "".join(sacct), raw=True)
    write_run_manifest(new)

    archive_files = {str(path.relative_to(archive)): sha(path) for path in archive.rglob("*") if path.is_file()}
    put(archive / "lcd_manifest.json", {"files": archive_files})
    return {
        "archive": archive,
        "subset": subset_dir / "subset_300.json",
        "new_root": new,
        "spec": spec_path,
        "v4_reader": ROOT / "protocol/v4/amend43/lcd_read.py",
        "out": folder / "reading",
        "selected": selected,
        "population": population,
    }


def partial_checkpoint(paths):
    root = paths["new_root"]
    final_path = root / "llama_true_611.json"
    final = json.loads(final_path.read_text())
    chunk = {"made_with": {**final["made_with"], "chunk": 64}, "parts": {}}
    for mark in (8, 16):
        chunk["parts"][f"at {mark} probes 0"] = final["parts"].pop(f"at {mark}")
    final["parts"].pop("ids")
    put(final_path, final)
    put(root / "llama_true_611.json.chunks.json", chunk)
    write_run_manifest(root)
