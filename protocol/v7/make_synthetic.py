"""Synthetic known-answer inputs for the v7 fresh-outcome reader. No real model outcome is used."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def put(path, value, raw=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if raw else json.dumps(value, indent=1) + "\n")


def direct_area(scores, outcomes):
    positive = [score for score, outcome in zip(scores, outcomes, strict=True) if outcome]
    negative = [score for score, outcome in zip(scores, outcomes, strict=True) if not outcome]
    return sum((a > b) + 0.5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))


def record(positive, tokens=50):
    return {
        "right": [int(positive)] + [0] * 63,
        "answered": [1] * 64,
        "tokens": [tokens] * 64,
    }


def grouped_reading(scores, outcomes, comparisons):
    areas = {name: direct_area(values, outcomes) for name, values in scores.items()}
    return {
        "n": len(outcomes),
        "positives": sum(outcomes),
        "negatives": len(outcomes) - sum(outcomes),
        "areas": areas,
        "differences": {f"{left}_minus_{right}": areas[left] - areas[right] for left, right in comparisons},
    }


def write_manifest(root):
    files = {
        str(path.relative_to(root)): sha(path)
        for path in root.rglob("*")
        if path.is_file() and path.name != "run_manifest.json"
    }
    put(root / "run_manifest.json", {"schema": "evidence-from-labels/llama-confirm-run-manifest-v1", "files": files})


def write_fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pilot, archive, raw = folder / "pilot", folder / "archive", folder / "raw"
    ids = [f"p{index}" for index in range(12)]
    comparisons = json.loads((ROOT / "protocol/v7/confirm_spec.json").read_text())["comparisons"]["all"]
    scores = {
        "llama_true": [float(index) for index in range(12)],
        "llama_shuffled": [float(11 - index) for index in range(12)],
        "llama_starting": [float(index % 2) for index in range(12)],
        "llama_negative_length": [float(-index) for index in range(12)],
    }
    old_by_seed = {
        44: [int(index >= 8) for index in range(12)],
        45: [int(index >= 8) for index in range(12)],
        46: [int(index >= 6) for index in range(12)],
    }
    old_majority = [int(sum(old_by_seed[seed][index] for seed in (44, 45, 46)) >= 2) for index in range(12)]
    subset = {"ids": ids, "ids_sha256": digest("\n".join(ids) + "\n")}
    put(pilot / "subset_300.json", subset)
    put(pilot / "split_lcd_llama300.json", {"problems": "a" * 64, "probe": ids, "train": ["train"]})
    put(pilot / "read_pilot.py", "synthetic v6 reader\n", raw=True)
    put(pilot / "LOCK.json", {"reader_sha256": sha(pilot / "read_pilot.py")})
    with (pilot / "pilot_scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["problem", "llama_sample_solved", "outcome_44", "outcome_45", "outcome_46", *scores])
        for index, identifier in enumerate(ids):
            writer.writerow(
                [identifier, old_majority[index], *(old_by_seed[seed][index] for seed in (44, 45, 46))]
                + [scores[name][index] for name in scores]
            )
    report = {
        "lock_sha256": sha(pilot / "LOCK.json"),
        "gates": {"yield_passed": True, "majority_outcome_passed": True},
        "majority": grouped_reading(scores, old_majority, comparisons),
        "by_outcome_seed": {
            str(seed): grouped_reading(scores, old_by_seed[seed], comparisons) for seed in (44, 45, 46)
        },
    }
    put(pilot / "pilot_report.json", report)
    put(
        pilot / "validation.json",
        {
            "status": "passed before any new Llama reading",
            "roc_implementation_sha256": "07bcb0d4a1e0ebdacf66e877bf077239b8a4366b494bba19aa0aa27de31ee465",
        },
    )
    clusters = {identifier: "first" if identifier in ("p0", "p1") else identifier for identifier in ids}
    put(archive / "dedup_lcd.json", {"held": {"cluster": clusters}})
    put(archive / "lcd_manifest.json", {"files": {"dedup_lcd.json": sha(archive / "dedup_lcd.json")}})

    spec = json.loads((ROOT / "protocol/v7/confirm_spec.json").read_text())
    spec["status"] = "synthetic fixture"
    spec["analysis_status"] = "synthetic fresh-outcome fixture"
    spec["population"]["n"] = len(ids)
    spec["population"]["subset_sha256"] = sha(pilot / "subset_300.json")
    spec["population"]["split_sha256"] = sha(pilot / "split_lcd_llama300.json")
    spec["population"]["ids_sha256"] = subset["ids_sha256"]
    spec["frozen_v6"].update(
        {
            "lock_sha256": sha(pilot / "LOCK.json"),
            "reader_sha256": sha(pilot / "read_pilot.py"),
            "report_sha256": sha(pilot / "pilot_report.json"),
            "scores_sha256": sha(pilot / "pilot_scores.csv"),
            "validation_sha256": sha(pilot / "validation.json"),
        }
    )
    spec["gates"] = {
        "minimum_completed_per_seed": 10,
        "minimum_common_completed": 10,
        "minimum_majority_positives": 2,
        "minimum_per_seed_positives": 2,
        "minimum_negatives": 2,
    }
    spec_path = folder / "confirm_spec.json"
    put(spec_path, spec)

    new_by_seed = {47: old_by_seed[44], 48: old_by_seed[45], 49: old_by_seed[46]}
    submissions, scheduler = [], []
    for offset, seed in enumerate((47, 48, 49)):
        folder_out = raw / f"outcome_{seed}"
        config = {
            "seed": seed,
            "model": spec["model"],
            "max_new": 1024,
            "k": 8,
            "prompts": 16,
            "steps": 100,
            "lr": 5e-5,
            "clip": 1.0,
            "eval_at": [0, 100],
            "eval_batch": 32,
            "eval_max_new": 0,
            "sample_rows": 64,
            "budget": 16000,
            "end_sample": 64,
            "end_max_new": 2048,
            "save_final": True,
            "shuffle_reward": False,
            "tiny": False,
            "split_sha256": spec["population"]["split_sha256"],
        }
        put(folder_out / "config.json", config)
        steps = [
            {
                "step": index,
                "problems": [f"train{j}" for j in range(16)],
                "replies_sha256": digest(f"{seed}/{index}"),
            }
            for index in range(100)
        ]
        put(folder_out / "steps.jsonl", "".join(json.dumps(step) + "\n" for step in steps), raw=True)
        for step in ("0000", "0100"):
            put(folder_out / f"evals/{step}.json", {identifier: {"right": 0} for identifier in ids})
        put(
            folder_out / "end_sample.json",
            {identifier: record(new_by_seed[seed][index]) for index, identifier in enumerate(ids)},
        )
        put(folder_out / "final_adapter.pt", f"synthetic adapter {seed}\n", raw=True)
        put(folder_out / "done", "", raw=True)
        put(folder_out / f"written_by_7000000{offset + 1}.sha256", "", raw=True)
        job = f"7000000{offset + 1}"
        submissions.append(
            {
                "job": job,
                "method": f"outcome_{seed}",
                "seed": seed,
                "instance": f"synthetic-{seed}",
                "part": "outcome",
                "out": str(folder_out),
                "tres": spec["execution"]["tres"],
                "features": spec["execution"]["features"],
                "sbatch": "bash protocol/v7/jobs/outcome_run.sbatch",
                "script_sha256": sha(ROOT / "protocol/v7/jobs/outcome_run.sbatch"),
            }
        )
        scheduler.append(
            "|".join(
                [
                    job,
                    "evidence-llama7",
                    "COMPLETED",
                    "2026-01-01T00:00:00",
                    "2026-01-01T00:00:00",
                    "2026-01-01T00:01:00",
                    "00:01:00",
                    "billing=1,cpu=8,gres/gpu=1,mem=64G,node=1",
                    str(ROOT),
                    "lam1",
                    "0:0",
                    "06:00:00",
                ]
            )
        )
    roots = {}
    for offset, seed in enumerate((47, 48, 49)):
        root = folder / f"raw_{seed}"
        root.mkdir()
        (raw / f"outcome_{seed}").rename(root / f"outcome_{seed}")
        submission = dict(submissions[offset])
        submission["out"] = str(root / f"outcome_{seed}")
        put(root / "submissions.jsonl", json.dumps(submission) + "\n", raw=True)
        put(root / "sacct.psv", scheduler[offset] + "\n", raw=True)
        put(
            root / "instance.json",
            {
                "schema": "evidence-from-labels/llama-confirm-instance-v1",
                "id": f"synthetic-{seed}",
                "seed": seed,
                "instance_type": spec["execution"]["instance_type"],
                "price_usd_per_hour": spec["execution"]["price_usd_per_hour"],
            },
        )
        put(root / "environment_before/env_now.sha256", "synthetic baseline\n", raw=True)
        put(
            root / "environment_after/result.json",
            {
                "passed": True,
                "missing_files": [],
                "non_bytecode_or_new_source_extras": [],
                "remaining_listing_matches_baseline": True,
                "remaining_listing_sha256": sha(root / "environment_before/env_now.sha256"),
            },
        )
        write_manifest(root)
        roots[seed] = root
    shutil.rmtree(raw)
    return {
        "archive": archive,
        "pilot": pilot,
        "new_root": roots[47],
        "new_roots": roots,
        "spec": spec_path,
        "v4_reader": ROOT / "protocol/v4/amend43/lcd_read.py",
        "out": folder / "reading",
        "ids": ids,
        "scores": scores,
        "fresh_by_seed": new_by_seed,
    }
