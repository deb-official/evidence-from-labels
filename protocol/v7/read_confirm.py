"""Hash-locked reader for fresh Llama outcomes against the frozen exploratory v6 scores."""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SEEDS = (47, 48, 49)
METHODS = tuple(f"outcome_{seed}" for seed in SEEDS)
SACCT_FIELDS = (
    "JobID",
    "JobName",
    "State",
    "Submit",
    "Start",
    "End",
    "Elapsed",
    "AllocTRES",
    "WorkDir",
    "NodeList",
    "ExitCode",
    "Timelimit",
)
TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY"}
V4_READER_SHA256 = "07bcb0d4a1e0ebdacf66e877bf077239b8a4366b494bba19aa0aa27de31ee465"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        need(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def parse_json(text):
    return json.loads(
        text,
        object_pairs_hook=no_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON number: {value}")),
    )


def load_json(path):
    return parse_json(path.read_text())


def dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_v4(path):
    need(sha256(path) == V4_READER_SHA256, "the official v4 reader differs from its pinned hash")
    sys.path[:0] = [str(path.parent), str(path.parent.parent)]
    spec = importlib.util.spec_from_file_location("v7_pinned_v4_lcd_read", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def area(v4, scores, outcomes):
    outcomes = np.asarray(outcomes, dtype=int)
    need(0 < outcomes.sum() < len(outcomes), "ROC area needs both outcome classes")
    return float(v4.auc(np.asarray(scores, dtype=float), outcomes)[0])


def pilot_paths(args):
    return {
        "lock": args.pilot_dir / "LOCK.json",
        "reader": args.pilot_dir / "read_pilot.py",
        "report": args.pilot_dir / "pilot_report.json",
        "scores": args.pilot_dir / "pilot_scores.csv",
        "validation": args.pilot_dir / "validation.json",
        "subset": args.pilot_dir / "subset_300.json",
        "split": args.pilot_dir / "split_lcd_llama300.json",
    }


def signature(args):
    spec = args.spec
    need(spec["fresh_outcome_seeds"] == list(SEEDS), "reader file layout requires fresh seeds 47, 48, and 49")
    paths = pilot_paths(args)
    expected = spec["frozen_v6"]
    for key, spec_key in (
        ("lock", "lock_sha256"),
        ("reader", "reader_sha256"),
        ("report", "report_sha256"),
        ("scores", "scores_sha256"),
        ("validation", "validation_sha256"),
    ):
        need(sha256(paths[key]) == expected[spec_key], f"frozen v6 {key} hash mismatch")
    need(sha256(paths["subset"]) == spec["population"]["subset_sha256"], "frozen subset hash mismatch")
    need(sha256(paths["split"]) == spec["population"]["split_sha256"], "frozen split hash mismatch")
    subset = load_json(paths["subset"])
    need(len(subset["ids"]) == spec["population"]["n"], "subset size differs from the specification")
    need(subset["ids_sha256"] == spec["population"]["ids_sha256"], "subset ID-list hash mismatch")
    need(load_json(paths["split"])["probe"] == subset["ids"], "frozen split and subset differ")
    need(sha256(args.v4_reader) == spec["official_v4_reader_sha256"], "official v4 reader hash mismatch")
    power = load_json(args.power)
    power_spec = spec["design_power"]
    need(sha256(args.power) == power_spec["output_sha256"], "design-power output hash mismatch")
    power_script = Path(__file__).with_name("design_power.py")
    need(sha256(power_script) == power_spec["script_sha256"], "design-power script hash mismatch")
    need(power["schema"] == "evidence-from-labels/llama-confirm-design-power-v1", "wrong design-power schema")
    need(power["claim_order"] == ["true_vs_shuffled", "true_vs_length"], "design-power claim order mismatch")
    need(power["descriptive_comparisons"] == ["true_vs_starting"], "design-power descriptive comparison mismatch")
    need(power["midrank_comparisons"] == power_spec["midrank_comparisons"], "design-power mid-rank mismatch")
    for key in ("draws_per_cell", "permutations", "design_seed"):
        need(power[key] == power_spec[key], f"design-power parameter mismatch: {key}")
    need(set(power["cells"]) == {str(value) for value in power_spec["positive_cells"]}, "design-power cells differ")
    manifest_path = args.archive / "lcd_manifest.json"
    manifest = load_json(manifest_path)["files"]
    dedup_path = args.archive / "dedup_lcd.json"
    need("dedup_lcd.json" in manifest and sha256(dedup_path) == manifest["dedup_lcd.json"], "dedup manifest mismatch")
    root = Path(__file__).resolve().parents[2]
    source_files = sorted((root / "src").rglob("*.py"))
    job_files = sorted((root / "protocol" / "v7" / "jobs").glob("*.sbatch"))
    need([path.name for path in job_files] == ["outcome_run.sbatch"], "one locked outcome job script is required")
    return {
        "schema": "evidence-from-labels/llama-confirm-lock-v1",
        "reader_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md")),
        "process_runner_sha256": sha256(Path(__file__).with_name("run_outcome.py")),
        "spec_sha256": sha256(args.spec_path),
        "official_v4_reader_sha256": sha256(args.v4_reader),
        "design_power_sha256": sha256(args.power),
        "design_power_script_sha256": sha256(power_script),
        "utility_scripts_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("make_run_manifest.py", "check_environment_after.py")
        },
        "archive_files_sha256": {"lcd_manifest.json": sha256(manifest_path), "dedup_lcd.json": sha256(dedup_path)},
        "frozen_v6_files_sha256": {path.name: sha256(path) for path in paths.values()},
        "runtime_source_sha256": {str(path.relative_to(root)): sha256(path) for path in source_files},
        "job_scripts_sha256": {str(path.relative_to(root)): sha256(path) for path in job_files},
        "spec": spec,
    }


def validate_frozen(args, v4):
    paths = pilot_paths(args)
    lock = load_json(paths["lock"])
    report = load_json(paths["report"])
    archived_validation = load_json(paths["validation"])
    need(lock["reader_sha256"] == args.spec["frozen_v6"]["reader_sha256"], "v6 lock does not bind the frozen reader")
    need(report["lock_sha256"] == sha256(paths["lock"]), "v6 report is not tied to its production lock")
    need(report["gates"] == {"yield_passed": True, "majority_outcome_passed": True}, "v6 gates did not pass")
    need(archived_validation["status"] == "passed before any new Llama reading", "v6 archived validation did not pass")
    need(
        archived_validation["roc_implementation_sha256"] == args.spec["official_v4_reader_sha256"],
        "v6 validation used a different ROC implementation",
    )
    with paths["scores"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["problem"] for row in rows]
    need(ids == load_json(paths["subset"])["ids"], "frozen v6 score order differs from the subset")
    area_checks = difference_checks = 0
    groups = [("majority", "llama_sample_solved", report["majority"])]
    groups += [(f"outcome_{seed}", f"outcome_{seed}", report["by_outcome_seed"][str(seed)]) for seed in (44, 45, 46)]
    for name, column, expected in groups:
        outcomes = np.asarray([int(row[column]) for row in rows], dtype=int)
        need(len(outcomes) == expected["n"], f"v6 {name} sample size mismatch")
        need(int(outcomes.sum()) == expected["positives"], f"v6 {name} positive count mismatch")
        for score_name, target in expected["areas"].items():
            scores = np.asarray([float(row[score_name]) for row in rows])
            need(abs(area(v4, scores, outcomes) - target) < 1e-12, f"v6 {name}/{score_name} area mismatch")
            area_checks += 1
        for key, target in expected["differences"].items():
            left, right = key.split("_minus_")
            actual = expected["areas"][left] - expected["areas"][right]
            need(abs(actual - target) < 1e-12, f"v6 {name}/{key} difference mismatch")
            difference_checks += 1
    return {
        "schema": "evidence-from-labels/llama-confirm-frozen-validation-v1",
        "status": "passed; every frozen v6 reading reproduced before any fresh outcome was read",
        "n": len(rows),
        "outcome_groups": len(groups),
        "area_checks": area_checks,
        "difference_checks": difference_checks,
        "fresh_outcomes_read": False,
    }


def verify_manifest(root):
    manifest_path = root / "run_manifest.json"
    manifest = load_json(manifest_path)
    need(manifest["schema"] == "evidence-from-labels/llama-confirm-run-manifest-v1", "wrong run-manifest schema")
    files = manifest["files"]
    for name, expected in files.items():
        path = root / name
        need(path.is_file() and sha256(path) == expected, f"run-manifest mismatch: {name}")
    actual = {
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and path.name != "run_manifest.json"
    }
    need(actual == set(files), "run outputs differ from the manifest path set")
    return sha256(manifest_path)


def verify_environment(root):
    before = root / "environment_before" / "env_now.sha256"
    result = load_json(root / "environment_after" / "result.json")
    need(result["passed"] is True, "environment-after comparison failed")
    need(not result["missing_files"], "environment files are missing after the runs")
    need(not result["non_bytecode_or_new_source_extras"], "environment has a forbidden addition")
    need(result["remaining_listing_matches_baseline"] is True, "environment remainder differs from baseline")
    need(result["remaining_listing_sha256"] == sha256(before), "environment baseline hash mismatch")


def elapsed_seconds(text):
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    need(match is not None, f"invalid scheduler elapsed time: {text!r}")
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def scheduler_cost(root, spec, job_script):
    instance = load_json(root / "instance.json")
    need(instance.get("schema") == "evidence-from-labels/llama-confirm-instance-v1", "wrong instance-record schema")
    seed = instance.get("seed")
    need(seed in SEEDS, "invalid assigned fresh seed")
    need(isinstance(instance.get("id"), str) and instance["id"], "missing instance ID")
    need(instance.get("instance_type") == spec["execution"]["instance_type"], "wrong instance type")
    need(instance.get("price_usd_per_hour") == spec["execution"]["price_usd_per_hour"], "wrong instance price")
    method = f"outcome_{seed}"
    submissions_path = root / "submissions.jsonl"
    submissions = [parse_json(line) for line in submissions_path.read_text().splitlines() if line.strip()]
    need(submissions, f"no fresh-outcome jobs were submitted for seed {seed}")
    need(len({row["job"] for row in submissions}) == len(submissions), "duplicate job in submissions.jsonl")
    for row in submissions:
        need(row["method"] == method and row["seed"] == seed, "unapproved seed on this instance")
        need(row.get("instance") == instance["id"], "job instance identity mismatch")
        need(row["part"] == "outcome", "wrong job part")
        need(row["script_sha256"] == job_script, f"job {row['job']} used an unlocked script")
        need(row["tres"] == spec["execution"]["tres"], "wrong GPU allocation")
        need(row["features"] == spec["execution"]["features"], "wrong GPU features")
    need(len(submissions) <= spec["budget"]["maximum_jobs_per_seed"], f"{method} exceeds its job cap")
    with (root / "sacct.psv").open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle, fieldnames=SACCT_FIELDS, delimiter="|") if "." not in row["JobID"]
        ]
    by_job = {}
    for row in rows:
        by_job.setdefault(row["JobID"], []).append(row)
    submitted = {row["job"] for row in submissions}
    for job_id, job_rows in by_job.items():
        if any(row["JobName"] == "evidence-llama7" for row in job_rows):
            need(job_id in submitted, f"unrecorded fresh-outcome GPU job: {job_id}")
    seconds_used = 0
    intervals = []
    for submission in submissions:
        job_id = submission["job"]
        need(job_id in by_job, f"submitted job {job_id} is absent from sacct.psv")
        job_rows = by_job[job_id]
        need(all(row["JobName"] == "evidence-llama7" for row in job_rows), f"job {job_id} has the wrong name")
        need(job_rows[-1]["State"].split()[0] in TERMINAL, f"job {job_id} is not terminal")
        for row in job_rows:
            seconds = elapsed_seconds(row["Elapsed"])
            seconds_used += seconds
            need(
                elapsed_seconds(row["Timelimit"]) <= round(spec["budget"]["per_job_hour_limit"] * 3600),
                "job limit exceeded",
            )
            if seconds:
                start, end = datetime.fromisoformat(row["Start"]), datetime.fromisoformat(row["End"])
                need(end >= start, f"job {job_id} ends before it starts")
                need(row["NodeList"] in spec["execution"]["nodes"], "unapproved node")
                need("gres/gpu=1" in row["AllocTRES"], "job did not allocate one GPU")
                intervals.append((start, end, job_id))
    intervals.sort()
    for previous, current in itertools.pairwise(intervals):
        need(current[0] >= previous[1], f"outcome jobs {previous[2]} and {current[2]} overlap on one instance")
    need(seconds_used <= round(spec["budget"]["hard_hours_per_seed"] * 3600), f"{method} exceeds its hour cap")
    return {"seed": seed, "instance": instance["id"], "seconds": seconds_used, "jobs": len(submissions)}


def combined_scheduler_cost(parts, spec):
    need({part["seed"] for part in parts} == set(SEEDS), "each fresh seed must have exactly one instance archive")
    need(len({part["instance"] for part in parts}) == len(SEEDS), "instance IDs must be distinct")
    seconds = {f"outcome_{part['seed']}": part["seconds"] for part in parts}
    total = sum(seconds.values())
    need(total <= round(spec["budget"]["hard_gpu_hours"] * 3600), "the hard GPU-hour cap was exceeded")
    return {
        "accounting": (
            "sum of sacct Elapsed for every fresh-outcome job, including failures and continuations; one H100 each"
        ),
        "seconds_by_seed": seconds,
        "gpu_hours_by_seed": {method: value / 3600 for method, value in seconds.items()},
        "total_gpu_hours": total / 3600,
        "hard_gpu_hour_cap": spec["budget"]["hard_gpu_hours"],
        "hard_billed_box_hour_cap": spec["execution"]["hard_billed_box_hours"],
        "hard_charge_cap_usd": spec["execution"]["hard_charge_usd"],
        "jobs": sum(part["jobs"] for part in parts),
        "instances": [
            {"id": part["instance"], "seed": part["seed"], "jobs": part["jobs"]}
            for part in sorted(parts, key=lambda part: part["seed"])
        ],
    }


def valid_record(record, replies, token_limit):
    if not isinstance(record, dict) or not {"right", "answered", "tokens"} <= set(record):
        return False
    if not all(
        isinstance(record[field], list) and len(record[field]) == replies for field in ("right", "answered", "tokens")
    ):
        return False
    return (
        all(value in (0, 1) for value in record["right"])
        and all(value in (0, 1) for value in record["answered"])
        and all(type(value) is int and 0 <= value <= token_limit for value in record["tokens"])
    )


def read_seed(root, seed, ids, spec):
    folder = root / f"outcome_{seed}"
    required = [
        folder / "config.json",
        folder / "steps.jsonl",
        folder / "evals" / "0000.json",
        folder / "evals" / "0100.json",
        folder / "end_sample.json",
        folder / "final_adapter.pt",
        folder / "done",
    ]
    if not all(path.is_file() for path in required) or (folder / "final_adapter.pt").stat().st_size == 0:
        return [], 0
    if not list(folder.glob("written_by_*.sha256")):
        return [], 0
    config = load_json(folder / "config.json")
    training = spec["training"]
    expected = {
        "seed": seed,
        "model": spec["model"],
        "max_new": training["training_max_new_tokens"],
        "k": training["replies_per_prompt"],
        "prompts": training["prompts_per_update"],
        "steps": training["updates"],
        "lr": training["learning_rate"],
        "clip": training["clip"],
        "eval_at": training["eval_at"],
        "eval_batch": training["eval_batch"],
        "eval_max_new": 0,
        "sample_rows": training["sample_rows"],
        "budget": training["budget"],
        "end_sample": spec["outcome"]["replies_per_probe"],
        "end_max_new": spec["outcome"]["max_new_tokens"],
        "save_final": training["save_final_adapter"],
        "shuffle_reward": False,
        "tiny": False,
        "split_sha256": spec["population"]["split_sha256"],
    }
    for key, value in expected.items():
        need(config.get(key) == value, f"outcome_{seed} config mismatch: {key}")
    steps = [parse_json(line) for line in (folder / "steps.jsonl").read_text().splitlines() if line.strip()]
    need(len(steps) == training["updates"], f"outcome_{seed} does not contain 100 updates")
    for index, step in enumerate(steps):
        need(step["step"] == index and len(step["problems"]) == training["prompts_per_update"], "invalid training step")
        need(re.fullmatch(r"[0-9a-f]{64}", step["replies_sha256"]) is not None, "missing reply hash")
    records = load_json(folder / "end_sample.json")
    need(isinstance(records, dict) and set(records) <= set(ids), f"outcome_{seed} has an invalid ID set")
    valid, invalid = [], 0
    for identifier in ids:
        if identifier not in records:
            continue
        if valid_record(records[identifier], spec["outcome"]["replies_per_probe"], spec["outcome"]["max_new_tokens"]):
            valid.append(identifier)
        else:
            invalid += 1
    return valid, invalid


def readings(v4, scores, outcome, comparisons):
    result = {"n": len(outcome), "positives": int(outcome.sum()), "negatives": len(outcome) - int(outcome.sum())}
    result["areas"] = {name: area(v4, scores[name], outcome) for name in scores}
    result["differences"] = {
        f"{left}_minus_{right}": result["areas"][left] - result["areas"][right] for left, right in comparisons
    }
    return result


def run(args, lock):
    v4 = load_v4(args.v4_reader)
    validation = validate_frozen(args, v4)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frozen_validation.json").write_text(dump(validation))
    if args.validate:
        print(dump(validation), end="")
        return
    roots = args.new_root or []
    need(len(roots) == len(SEEDS), "--run requires exactly three independent --new-root archives")
    root_by_seed, parts = {}, []
    manifest_hashes = {}
    for root in roots:
        manifest_hash = verify_manifest(root)
        verify_environment(root)
        part = scheduler_cost(root, args.spec, lock["job_scripts_sha256"]["protocol/v7/jobs/outcome_run.sbatch"])
        need(part["seed"] not in root_by_seed, "duplicate fresh-seed archive")
        root_by_seed[part["seed"]] = root
        manifest_hashes[str(part["seed"])] = manifest_hash
        parts.append(part)
    cost = combined_scheduler_cost(parts, args.spec)
    ids = load_json(args.pilot_dir / "subset_300.json")["ids"]
    with (args.pilot_dir / "pilot_scores.csv").open(newline="") as handle:
        pilot_rows = list(csv.DictReader(handle))
    scores = {
        name: np.asarray([float(row[name]) for row in pilot_rows]) for name in args.spec["frozen_v6"]["score_names"]
    }
    outcomes, yields, invalid = {}, {}, {}
    for seed in SEEDS:
        valid, bad = read_seed(root_by_seed[seed], seed, ids, args.spec)
        outcomes[seed] = set(valid)
        yields[str(seed)] = len(valid)
        invalid[str(seed)] = bad
    common = [index for index, identifier in enumerate(ids) if all(identifier in outcomes[seed] for seed in SEEDS)]
    outcome_matrix = np.zeros((len(SEEDS), len(common)), dtype=int)
    if common:
        for row, seed in enumerate(SEEDS):
            records = load_json(root_by_seed[seed] / f"outcome_{seed}" / "end_sample.json")
            outcome_matrix[row] = [int(any(records[ids[index]]["right"])) for index in common]
    majority = outcome_matrix.sum(axis=0) >= 2
    gates = args.spec["gates"]
    yield_passed = (
        all(count >= gates["minimum_completed_per_seed"] for count in yields.values())
        and len(common) >= gates["minimum_common_completed"]
    )
    majority_passed = (
        gates["minimum_majority_positives"] <= int(majority.sum()) <= len(majority) - gates["minimum_negatives"]
    )
    report = {
        "schema": args.spec["output_schema"],
        "analysis_status": args.spec["analysis_status"],
        "lock_sha256": sha256(args.out / "LOCK.json"),
        "population": {
            "n": len(ids),
            "common_completed": len(common),
            "ids_sha256": args.spec["population"]["ids_sha256"],
        },
        "completed_probes_by_seed": yields,
        "invalid_records_by_seed": invalid,
        "gates": {"yield_passed": yield_passed, "majority_outcome_passed": bool(majority_passed)},
        "fresh_outcome": {"seeds": list(SEEDS), **args.spec["outcome"]},
        "cost": cost,
        "run_manifest_sha256_by_seed": manifest_hashes,
        "scope": args.spec["scope"],
    }
    if yield_passed and majority_passed:
        common = np.asarray(common, dtype=int)
        common_scores = {name: values[common] for name, values in scores.items()}
        comparisons = args.spec["comparisons"]["all"]
        report["majority"] = readings(v4, common_scores, majority, comparisons)
        report["by_outcome_seed"] = {}
        for row, seed in enumerate(SEEDS):
            seed_outcome = outcome_matrix[row]
            useful = (
                gates["minimum_per_seed_positives"]
                <= int(seed_outcome.sum())
                <= len(seed_outcome) - gates["minimum_negatives"]
            )
            if useful:
                report["by_outcome_seed"][str(seed)] = readings(v4, common_scores, seed_outcome, comparisons)
            else:
                report["by_outcome_seed"][str(seed)] = {
                    "n": len(seed_outcome),
                    "positives": int(seed_outcome.sum()),
                    "negatives": len(seed_outcome) - int(seed_outcome.sum()),
                    "status": "withheld by the locked minimum-positive/negative gate",
                }
        dedup = load_json(args.archive / "dedup_lcd.json")
        families = [dedup["held"]["cluster"][ids[index]] for index in common]
        swaps = v4.perm_swaps(
            families,
            perms=args.spec["statistics"]["permutations"],
            seed=args.spec["statistics"]["permutation_seed"],
        )
        tests = []
        passed = True
        for index, (left, right) in enumerate(args.spec["comparisons"]["confirmatory_order"]):
            comparison = f"{left}_minus_{right}"
            difference, p, _ = v4.perm_test(
                [common_scores[left]],
                [common_scores[right]],
                majority,
                swaps,
                ranked=comparison in args.spec["statistics"]["midrank_comparisons"],
            )
            confirmatory = index == 0 or passed
            beats = p < args.spec["statistics"]["alpha"]
            tests.append(
                {
                    "comparison": f"{left}_minus_{right}",
                    "difference": difference,
                    "p_true_better": p,
                    "alpha": args.spec["statistics"]["alpha"],
                    "beats": beats,
                    "status": "confirmatory" if confirmatory else "exploratory after the first gate failure",
                }
            )
            passed = passed and beats
        report["confirmatory_tests"] = tests
        with (args.out / "confirm_scores.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            names = args.spec["frozen_v6"]["score_names"]
            writer.writerow(["problem", "llama_fresh_sample_solved", *(f"outcome_{seed}" for seed in SEEDS), *names])
            for row, index in enumerate(common):
                writer.writerow(
                    [
                        ids[index],
                        int(majority[row]),
                        *(int(value) for value in outcome_matrix[:, row]),
                        *(float(common_scores[name][row]) for name in names),
                    ]
                )
        report["status"] = (
            "fresh confirmatory readings emitted after frozen-control, integrity, yield, and outcome gates"
        )
    else:
        report["status"] = "stopped at the locked integrity/yield/useful-outcome gate; no fresh ROC readings emitted"
        report["majority_outcome"] = {
            "n": len(majority),
            "positives": int(majority.sum()),
            "negatives": len(majority) - int(majority.sum()),
        }
    (args.out / "confirm_report.json").write_text(dump(report))
    print(dump(report), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, action="append")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--v4-reader", type=Path, required=True)
    parser.add_argument("--power", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.spec_path = args.spec
        args.spec = load_json(args.spec)
        if args.lock:
            args.out.mkdir(parents=True, exist_ok=True)
            lock_path = args.out / "LOCK.json"
            if lock_path.exists():
                raise SystemExit("refusing to replace an existing lock")
            lock_path.write_text(dump(signature(args)))
            print(f"locked {lock_path}; no fresh outcomes were read")
            return
        lock = load_json(args.out / "LOCK.json")
        current = signature(args)
        if lock != current:
            raise SystemExit(
                "reader, inputs, runtime code, job script, or analysis specification differ from LOCK.json"
            )
        args.spec = lock["spec"]
        if args.run and args.new_root is None:
            parser.error("--run requires --new-root")
        run(args, lock)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"confirmatory reader refused the input: {error}") from error


if __name__ == "__main__":
    main()
