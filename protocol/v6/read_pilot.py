"""Hash-locked reader for the exploratory Llama-constructed 300-probe pilot.

--lock hashes the analysis specification, reader, subset, runtime code, job scripts, and archived inputs without reading
final outcome values. --validate reproduces the published Qwen controls only. --run additionally reads the new pilot
outputs. Both analysis modes require an existing lock and refuse to emit new readings unless archived controls pass.
"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ARCHIVE_INPUTS = [
    "split_lcd_held_kept.json",
    "more64_61.json",
    "more64_62.json",
    "more64_63.json",
    "look_21.json",
    "look_22.json",
    "look_23.json",
    "shuffled_21.json",
    "shuffled_22.json",
    "shuffled_23.json",
    *(f"outcome_{seed}/evals/{step}.json" for seed in (41, 42, 43) for step in ("0000", "0100")),
    *(f"llama_{seed}/end_sample.json" for seed in (44, 45, 46)),
]
ARMS = ("true_measure", "shuffled_measure", "true_step", "shuffled_step", "starting_step")
SCORE_FILES = {
    "llama_true": "llama_true_611.json",
    "llama_shuffled": "llama_shuffled_611.json",
    "llama_starting": "llama_start_612.json",
}
MEASUREMENT_FOLDERS = {"true_measure": "measure_true_611", "shuffled_measure": "measure_shuffled_611"}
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


def load_json(path):
    return json.loads(
        path.read_text(),
        object_pairs_hook=no_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON number: {value}")),
    )


def dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_sha256(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def load_locked_auc(path):
    need(sha256(path) == V4_READER_SHA256, "the official v4 reader differs from its pinned hash")
    sys.path[:0] = [str(path.parent), str(path.parent.parent)]
    spec = importlib.util.spec_from_file_location("v6_pinned_v4_lcd_read", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.auc


def area(auc, scores, outcomes):
    outcomes = np.asarray(outcomes, dtype=int)
    need(0 < outcomes.sum() < len(outcomes), "ROC area needs both outcome classes")
    return float(auc(np.asarray(scores, dtype=float), outcomes)[0])


def signature(args):
    spec = args.spec
    need(spec["probe_seed"] == 611 and spec["starting_seed"] == 612, "reader file layout requires seeds 611 and 612")
    need(spec["qwen_outcome_seeds"] == [41, 42, 43], "Qwen outcome seeds differ from the archived inputs")
    need(spec["llama_outcome_seeds"] == [44, 45, 46], "Llama outcome seeds differ from the archived inputs")
    need(spec["qwen_probe_seeds"] == [21, 22, 23], "Qwen probe seeds differ from the archived inputs")
    need(spec["qwen_starting_seeds"] == [61, 62, 63], "Qwen starting seeds differ from the archived inputs")
    subset = load_json(args.subset)
    need(spec["subset_n"] == subset["selection"]["n"] == len(subset["ids"]), "subset size differs from the spec")
    need(spec["subset_seed"] == subset["selection"]["seed"], "subset seed differs from the spec")
    need(spec["population_n"] == subset["source_population"]["n"], "population size differs from the spec")
    need(subset["ids_sha256"] == ids_sha256(subset["ids"]), "subset ID-list hash mismatch")
    need(len(set(subset["ids"])) == len(subset["ids"]), "subset IDs are not unique")
    split_path = args.subset.parent / "split_lcd_llama300.json"
    need(sha256(split_path) == subset["pilot_split_sha256"], "pilot split hash mismatch")
    split = load_json(split_path)
    need(split["probe"] == subset["ids"], "pilot split IDs differ from the frozen subset")
    if spec["population_n"] == 772 and spec["subset_n"] == 300:
        sys.path[:0] = [str(Path(__file__).parent)]
        from select_subset import build

        expected_subset, expected_split = build(args.archive, spec["subset_seed"], spec["subset_n"])
        need(subset == expected_subset, "the frozen subset does not regenerate from its rule")
        need(split_path.read_text() == expected_split, "the pilot split does not regenerate from its rule")
    manifest_path = args.archive / "lcd_manifest.json"
    manifest = load_json(manifest_path)["files"]
    archive_hashes = {"lcd_manifest.json": sha256(manifest_path)}
    for name in ARCHIVE_INPUTS:
        path = args.archive / name
        need(path.is_file(), f"missing archived input: {name}")
        need(name in manifest and sha256(path) == manifest[name], f"archived manifest mismatch: {name}")
        archive_hashes[name] = sha256(path)
    root = Path(__file__).resolve().parents[2]
    source_files = sorted((root / "src").rglob("*.py"))
    job_files = sorted((root / "protocol" / "v6" / "jobs").glob("*.sbatch"))
    need(len(job_files) == len(ARMS), "the five locked job scripts are required")
    amendment_path = Path(__file__).with_name("AMENDMENT_H100.md")
    need(amendment_path.is_file(), "the H100 execution amendment is required")
    return {
        "schema": "evidence-from-labels/llama-probe-pilot-lock-v1",
        "reader_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md")),
        "execution_amendment_sha256": sha256(amendment_path),
        "process_runner_sha256": sha256(Path(__file__).with_name("run_part.py")),
        "spec_sha256": sha256(args.spec_path),
        "subset_file_sha256": sha256(args.subset),
        "official_v4_reader_sha256": sha256(args.v4_reader),
        "archive_files_sha256": archive_hashes,
        "runtime_source_sha256": {str(path.relative_to(root)): sha256(path) for path in source_files},
        "job_scripts_sha256": {str(path.relative_to(root)): sha256(path) for path in job_files},
        "spec": spec,
    }


def measurement(parts, ids, keep):
    marks = sorted((key for key in parts if key != "ids"), key=lambda key: int(key.split()[-1]))
    return {
        field: np.concatenate([np.array([row[field] for row in parts[mark]]) for mark in marks], axis=1)[keep]
        for field in ("right", "answered", "tokens")
    }


def archived_readings(args, auc):
    def load(name):
        return load_json(args.archive / name)

    ids = load("more64_61.json")["parts"]["ids"]
    split_ids = load("split_lcd_held_kept.json")["probe"]
    need(ids == split_ids, "v4 score order differs from the kept split")
    start = np.array([[load(f"outcome_{seed}/evals/0000.json")[i]["right"] for i in ids] for seed in (41, 42, 43)])
    final = np.array([[load(f"outcome_{seed}/evals/0100.json")[i]["right"] for i in ids] for seed in (41, 42, 43)])
    keep = start.sum(axis=0) < 2
    need(keep.sum() == args.spec["population_n"], "archived analysis population size mismatch")
    runs = {}
    for name, seeds in (("look", (21, 22, 23)), ("shuffled", (21, 22, 23)), ("more64", (61, 62, 63))):
        runs[name] = []
        for seed in seeds:
            parts = load(f"{name}_{seed}.json")["parts"]
            need(parts["ids"] == ids, f"{name}_{seed}.json has a different probe order")
            runs[name].append(measurement(parts, ids, keep))
    per_seed = {name: [run["right"].mean(axis=1) for run in items] for name, items in runs.items()}
    scores = {name: np.mean(items, axis=0) for name, items in per_seed.items()}
    scores["negative_length"] = -np.mean([run["tokens"].mean(axis=1) for run in runs["more64"]], axis=0)
    names = {
        "look": "qwen_true",
        "shuffled": "qwen_shuffled",
        "more64": "qwen_starting",
        "negative_length": "qwen_negative_length",
    }
    scores = {names[name]: value for name, value in scores.items()}
    llama = []
    for seed in (44, 45, 46):
        records = load(f"llama_{seed}/end_sample.json")
        sample_solved = []
        for identifier in ids:
            record = records[identifier]
            need(
                len(record["right"]) == len(record["answered"]) == len(record["tokens"]) == 64,
                f"llama_{seed}/end_sample.json does not hold 64 complete replies for {identifier}",
            )
            sample_solved.append(int(any(record["right"])))
        llama.append(np.asarray(sample_solved)[keep])
    llama = np.asarray(llama)
    population_ids = np.asarray(ids)[keep].tolist()
    qwen_majority = final[:, keep].sum(axis=0) >= 2
    llama_majority = llama.sum(axis=0) >= 2
    expected = args.spec["validation"]
    qwen_areas = {name: area(auc, score, qwen_majority) for name, score in scores.items()}
    llama_areas = {name: area(auc, score, llama_majority) for name, score in scores.items()}
    for outcome_name, actual, targets in (
        ("Qwen majority", qwen_areas, expected["qwen_majority_areas"]),
        ("Llama majority", llama_areas, expected["llama_majority_areas"]),
    ):
        for name, target in targets.items():
            need(
                abs(actual[name] - target) <= expected["tolerance"],
                f"archived validation failed for {outcome_name}, {name}: {actual[name]:.6f} != {target:.3f}",
            )
    validation = {
        "schema": "evidence-from-labels/llama-probe-archived-validation-v1",
        "status": "passed before any new Llama reading",
        "analysis_status": "published archived controls; the pilot itself is exploratory",
        "roc_implementation_sha256": V4_READER_SHA256,
        "qwen_majority": {"n": int(keep.sum()), "positives": int(qwen_majority.sum()), "areas": qwen_areas},
        "llama_majority": {"n": int(keep.sum()), "positives": int(llama_majority.sum()), "areas": llama_areas},
    }
    return validation, population_ids, scores, llama


def validate_measurement(root, name, spec, shuffled, split_sha):
    folder = root / MEASUREMENT_FOLDERS[name]
    config = load_json(folder / "config.json")
    expected = spec["measurement"]
    wanted = {
        "model": spec["model"],
        "seed": spec["probe_seed"],
        "steps": expected["updates"],
        "lr": expected["learning_rate"],
        "max_new": expected["max_new_tokens"],
        "k": expected["replies_per_prompt"],
        "prompts": expected["prompts_per_update"],
        "eval_batch": expected["eval_batch"],
        "sample_rows": expected["sample_rows"],
        "budget": expected["budget"],
        "eval_at": expected["eval_at"],
        "shuffle_reward": shuffled,
        "end_sample": 0,
        "sample_at": [],
        "tiny": False,
    }
    for key, value in wanted.items():
        need(config.get(key) == value, f"{folder}: config {key} differs from the locked spec")
    need(config.get("split_sha256") == split_sha, f"{folder}: split hash differs from the frozen subset")
    need((folder / "done").is_file(), f"{folder}: measuring run is not done")
    need((folder / "noise_sums.pt").stat().st_size > 0, f"{folder}: empty noise_sums.pt")
    steps = [load_json_line(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    need(len(steps) == expected["updates"], f"{folder}: wrong number of measuring updates")
    for index, step in enumerate(steps):
        need(
            step["step"] == index and len(step["problems"]) == expected["prompts_per_update"],
            f"{folder}: malformed measuring update {index}",
        )
        need(
            re.fullmatch(r"[0-9a-f]{64}", step.get("replies_sha256", "")),
            f"{folder}: update {index} lacks the reply hash",
        )
    return steps, sha256(folder / "noise_sums.pt")


def load_json_line(line):
    return json.loads(
        line,
        object_pairs_hook=no_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON number: {value}")),
    )


def valid_record(record, replies):
    if not isinstance(record, dict) or not {"right", "answered", "tokens"} <= set(record):
        return False
    if any(
        not isinstance(record[field], list) or len(record[field]) != replies
        for field in ("right", "answered", "tokens")
    ):
        return False
    return all(value in (0, 1) for field in ("right", "answered") for value in record[field]) and all(
        isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1024 for value in record["tokens"]
    )


def score_made_with(data, chunk, spec, measured, seed, replies_per_mark, split_sha):
    made = data.get("made_with", {})
    expected_keys = {"measured", "rate", "like", "split", "random", "heat", "n", "seed", "max_new"}
    if chunk:
        expected_keys.add("chunk")
    need(set(made) == expected_keys, "score file made_with keys differ from numeric.py's schema")
    need(made["measured"] == measured and made["split"] == split_sha, "score file is bound to the wrong run or split")
    need(
        made["n"] == replies_per_mark and made["seed"] == seed and made["max_new"] == 1024,
        "score file reply count, seed, or token limit differs from the spec",
    )
    need(
        made["like"] == spec["measurement"]["like_learning_rate"] and made["random"] is False,
        "score file direction differs from the spec",
    )
    need(made["heat"] == spec["measurement"]["temperature"], "score file temperature differs from the spec")
    need(
        isinstance(made["rate"], (int, float)) and math.isfinite(made["rate"]) and made["rate"] > 0,
        "score file has an invalid perturbation rate",
    )
    if chunk:
        need(made["chunk"] == 64, "score checkpoint chunk size differs from 64")


def read_score(root, filename, ids, marks, replies, spec, measured, seed, split_sha):
    final_path = root / filename
    chunk_path = root / f"{filename}.chunks.json"
    if not final_path.exists() and not chunk_path.exists():
        return {}
    final = load_json(final_path) if final_path.exists() else {"parts": {}}
    if final_path.exists():
        score_made_with(final, False, spec, measured, seed, replies // len(marks), split_sha)
    parts = final.get("parts", {})
    need(parts.get("ids", ids) == ids, f"{filename}: IDs differ from the frozen subset order")
    chunks = load_json(chunk_path) if chunk_path.exists() else None
    if chunks is not None:
        score_made_with(chunks, True, spec, measured, seed, replies // len(marks), split_sha)
    by_mark = {}
    for mark in marks:
        key = f"at {mark}"
        rows = {}
        if key in parts:
            values = parts[key]
            need(isinstance(values, list) and len(values) == len(ids), f"{filename}: wrong row count at {key}")
            rows = dict(zip(ids, values, strict=True))
        elif chunks is not None:
            prefix = f"{key} probes "
            found = {}
            for part, values in chunks.get("parts", {}).items():
                if not part.startswith(prefix):
                    continue
                offset_text = part[len(prefix) :]
                need(offset_text.isdigit() and int(offset_text) % 64 == 0, f"{chunk_path}: bad chunk name {part}")
                offset = int(offset_text)
                need(offset < len(ids), f"{chunk_path}: chunk offset outside the subset")
                expected_n = min(64, len(ids) - offset)
                need(isinstance(values, list) and len(values) == expected_n, f"{chunk_path}: wrong row count in {part}")
                for identifier, value in zip(ids[offset : offset + expected_n], values, strict=True):
                    need(identifier not in found, f"{chunk_path}: duplicate rows for {identifier}")
                    found[identifier] = value
            rows = found
        by_mark[mark] = {
            identifier: value for identifier, value in rows.items() if valid_record(value, replies // len(marks))
        }
    complete = set(ids)
    for mark in marks:
        complete &= set(by_mark[mark])
    out = {}
    for identifier in sorted(complete, key=ids.index):
        out[identifier] = {
            field: [value for mark in marks for value in by_mark[mark][identifier][field]]
            for field in ("right", "answered", "tokens")
        }
    return out


def elapsed_seconds(text):
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    need(match is not None, f"invalid scheduler elapsed time: {text!r}")
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def scheduler_cost(root, spec, job_scripts):
    execution = spec["execution"]
    submissions = [
        load_json_line(line) for line in (root / "submissions.jsonl").read_text().splitlines() if line.strip()
    ]
    need(len({row["job"] for row in submissions}) == len(submissions), "duplicate job in submissions.jsonl")
    need({row["method"] for row in submissions} == set(ARMS), "submitted arms differ from the five approved arms")
    for arm in ARMS:
        need(sum(row["method"] == arm for row in submissions) <= 2, f"arm {arm} has more than two GPU jobs")
    for row in submissions:
        need(
            row["tres"] == execution["tres"] and row["features"] == execution["features"],
            f"job {row['job']} does not request exactly one {execution['gpu']}",
        )
        need(
            row["script_sha256"] == job_scripts[f"protocol/v6/jobs/{row['method']}.sbatch"],
            f"job {row['job']} used an unlocked script",
        )
    with (root / "sacct.psv").open(newline="") as handle:
        reader = csv.DictReader(handle, fieldnames=SACCT_FIELDS, delimiter="|")
        rows = [row for row in reader if "." not in row["JobID"]]
    by_job = {}
    for row in rows:
        by_job.setdefault(row["JobID"], []).append(row)
    for job_id, job_rows in by_job.items():
        if any(row["JobName"] == "evidence-llama6" for row in job_rows):
            need(job_id in {row["job"] for row in submissions}, f"unrecorded pilot GPU job: {job_id}")
    costs = dict.fromkeys(ARMS, 0)
    intervals = {arm: [] for arm in ARMS}
    for submission in submissions:
        job_id = submission["job"]
        need(job_id in by_job, f"submitted job {job_id} is absent from sacct.psv")
        job_rows = by_job[job_id]
        need(all(row["JobName"] == "evidence-llama6" for row in job_rows), f"job {job_id} has the wrong name")
        state = job_rows[-1]["State"].split()[0]
        need(state in TERMINAL, f"job {job_id} is not terminal: {state}")
        for row in job_rows:
            seconds = elapsed_seconds(row["Elapsed"])
            if seconds:
                start, end = datetime.fromisoformat(row["Start"]), datetime.fromisoformat(row["End"])
                need(end >= start, f"job {job_id} ends before it starts")
                intervals[submission["method"]].append((start, end, job_id))
            if seconds:
                need(
                    "gres/gpu=1" in row["AllocTRES"] or execution["tres"] in row["AllocTRES"],
                    f"job {job_id} did not allocate exactly one GPU",
                )
                need(row["NodeList"] in execution["nodes"], f"job {job_id} ran on an unapproved node")
            costs[submission["method"]] += seconds
        limit = spec["budget"][
            "measurement_job_hour_limit" if submission["method"].endswith("measure") else "sampling_job_hour_limit"
        ]
        need(
            all(elapsed_seconds(row["Timelimit"]) <= round(limit * 3600) for row in job_rows),
            f"job {job_id} exceeds its per-job time limit",
        )
    for arm, arm_intervals in intervals.items():
        arm_intervals.sort()
        for previous, current in itertools.pairwise(arm_intervals):
            need(current[0] >= previous[1], f"arm {arm} has overlapping GPU jobs {previous[2]} and {current[2]}")
    total = sum(costs.values())
    need(total <= round(spec["budget"]["hard_gpu_hours"] * 3600), "the hard GPU-hour cap was exceeded")
    return {
        "accounting": (
            "sum of sacct Elapsed for every pilot job and continuation, including failed attempts; "
            f"one {execution['gpu']} each"
        ),
        "seconds_by_arm": costs,
        "gpu_hours_by_arm": {arm: seconds / 3600 for arm, seconds in costs.items()},
        "total_gpu_hours": total / 3600,
        "hard_gpu_hour_cap": spec["budget"]["hard_gpu_hours"],
        "hard_billed_box_hour_cap": execution["hard_billed_box_hours"],
        "hard_charge_cap_usd": execution["hard_charge_usd"],
        "jobs": len(submissions),
    }


def new_scores(args, lock, subset_ids):
    root = args.new_root
    spec = args.spec
    manifest = load_json(root / "run_manifest.json")["files"]
    required = [root / "submissions.jsonl", root / "sacct.psv"]
    for folder in MEASUREMENT_FOLDERS.values():
        required.extend(root / folder / name for name in ("config.json", "steps.jsonl", "noise_sums.pt", "done"))
    for filename in SCORE_FILES.values():
        required.extend(root / name for name in (filename, f"{filename}.chunks.json") if (root / name).exists())
    for path in required:
        name = str(path.relative_to(root))
        need(path.is_file(), f"missing new input: {name}")
        need(name in manifest and sha256(path) == manifest[name], f"new-input manifest mismatch: {name}")
    split_sha = load_json(args.subset)["pilot_split_sha256"]
    true_steps, true_measured = validate_measurement(root, "true_measure", spec, False, split_sha)
    shuffled_steps, shuffled_measured = validate_measurement(root, "shuffled_measure", spec, True, split_sha)
    for index, (true, shuffled) in enumerate(zip(true_steps, shuffled_steps, strict=True)):
        need(true["problems"] == shuffled["problems"], f"true/shuffled problem batches differ at update {index}")
        need(true["replies_sha256"] == shuffled["replies_sha256"], f"true/shuffled replies differ at update {index}")
    outputs = {}
    outputs["llama_true"] = read_score(
        root,
        "llama_true_611.json",
        subset_ids,
        spec["probe"]["marks"],
        64,
        spec,
        true_measured,
        spec["probe_seed"],
        split_sha,
    )
    outputs["llama_shuffled"] = read_score(
        root,
        "llama_shuffled_611.json",
        subset_ids,
        spec["probe"]["marks"],
        64,
        spec,
        shuffled_measured,
        spec["probe_seed"],
        split_sha,
    )
    starting = read_score(
        root, "llama_start_612.json", subset_ids, [0], 64, spec, true_measured, spec["starting_seed"], split_sha
    )
    outputs["llama_starting"] = starting
    outputs["llama_negative_length"] = starting
    cost = scheduler_cost(root, spec, lock["job_scripts_sha256"])
    return outputs, cost


def readings_for_outcome(auc, scores, outcome, comparisons):
    n, positives = len(outcome), int(np.sum(outcome))
    result = {"n": n, "positives": positives, "negatives": n - positives, "areas": {}, "differences": {}}
    for name in comparisons["primary_areas"] + comparisons["secondary_areas"]:
        result["areas"][name] = area(auc, scores[name], outcome)
    for left, right in comparisons["llama_differences"] + comparisons["cross_model_differences"]:
        result["differences"][f"{left}_minus_{right}"] = result["areas"][left] - result["areas"][right]
    return result


def run(args, lock):
    auc = load_locked_auc(args.v4_reader)
    validation, population_ids, qwen_scores, llama = archived_readings(args, auc)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(dump(validation))
    if args.validate:
        print(dump(validation), end="")
        return
    subset = load_json(args.subset)
    subset_ids = subset["ids"]
    positions = {identifier: index for index, identifier in enumerate(population_ids)}
    need(set(subset_ids) <= set(positions), "a subset ID is outside the v4 analysis population")
    selected = np.asarray([positions[identifier] for identifier in subset_ids])
    outputs, cost = new_scores(args, lock, subset_ids)
    scores = {}
    for name in args.spec["comparisons"]["primary_areas"]:
        records = outputs[name]
        if name == "llama_negative_length":
            scores[name] = {identifier: -float(np.mean(record["tokens"])) for identifier, record in records.items()}
        else:
            scores[name] = {identifier: float(np.mean(record["right"])) for identifier, record in records.items()}
    for name, values in qwen_scores.items():
        scores[name] = {identifier: float(values[positions[identifier]]) for identifier in subset_ids}
    yields = {name: len(outputs[name]) for name in args.spec["comparisons"]["primary_areas"]}
    common = set(subset_ids)
    for name in args.spec["comparisons"]["primary_areas"]:
        common &= set(outputs[name])
    ordered = [identifier for identifier in subset_ids if identifier in common]
    selected_by_id = {identifier: index for index, identifier in enumerate(subset_ids)}
    common_positions = np.asarray([selected_by_id[identifier] for identifier in ordered])
    majority = llama.sum(axis=0) >= 2
    outcome = majority[selected][common_positions].astype(int)
    gates = args.spec["gates"]
    enough_yield = (
        all(count >= gates["minimum_completed_per_arm"] for count in yields.values())
        and len(ordered) >= gates["minimum_common_completed"]
    )
    enough_majority = gates["minimum_majority_positives"] <= outcome.sum() <= len(outcome) - gates["minimum_negatives"]
    report = {
        "schema": args.spec["output_schema"],
        "analysis_status": args.spec["analysis_status"],
        "lock_sha256": sha256(args.out / "LOCK.json"),
        "subset": {"n": len(subset_ids), "file_sha256": sha256(args.subset), "ids_sha256": subset["ids_sha256"]},
        "completed_probes_by_arm": yields,
        "common_completed_probes": len(ordered),
        "gates": {"yield_passed": enough_yield, "majority_outcome_passed": bool(enough_majority)},
        "cost": cost,
        "scope": [
            "one new probe seed; no seed-stability claim",
            "final sampled capability, not newly-solved or greedy transfer",
            "no confirmatory p-values, reward-free, sharpening, or practical-forecast claims",
            f"{args.spec['execution']['venue']} pilot costs only; no cross-system cost ratio",
        ],
    }
    if enough_yield and enough_majority:
        common_scores = {
            name: np.asarray([values[identifier] for identifier in ordered]) for name, values in scores.items()
        }
        report["majority"] = readings_for_outcome(auc, common_scores, outcome, args.spec["comparisons"])
        report["by_outcome_seed"] = {}
        for index, seed in enumerate(args.spec["llama_outcome_seeds"]):
            seed_outcome = llama[index][selected][common_positions].astype(int)
            positives = int(seed_outcome.sum())
            useful = gates["minimum_per_seed_positives"] <= positives <= len(seed_outcome) - gates["minimum_negatives"]
            if useful:
                report["by_outcome_seed"][str(seed)] = readings_for_outcome(
                    auc, common_scores, seed_outcome, args.spec["comparisons"]
                )
            else:
                report["by_outcome_seed"][str(seed)] = {
                    "n": len(seed_outcome),
                    "positives": positives,
                    "negatives": len(seed_outcome) - positives,
                    "status": "withheld by the locked minimum-positive/negative gate",
                }
        with (args.out / "pilot_scores.csv").open("w", newline="") as handle:
            names = args.spec["comparisons"]["primary_areas"] + args.spec["comparisons"]["secondary_areas"]
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(
                ["problem", "llama_sample_solved", *(f"outcome_{s}" for s in args.spec["llama_outcome_seeds"]), *names]
            )
            for row, identifier in enumerate(ordered):
                writer.writerow(
                    [
                        identifier,
                        int(outcome[row]),
                        *(int(llama[j][selected][common_positions][row]) for j in range(3)),
                        *(float(common_scores[name][row]) for name in names),
                    ]
                )
        report["status"] = "exploratory readings emitted after archived-control and yield checks"
    else:
        report["status"] = "stopped at the locked yield/useful-outcome gate; no new ROC readings emitted"
        report["majority_outcome"] = {
            "n": len(outcome),
            "positives": int(outcome.sum()),
            "negatives": len(outcome) - int(outcome.sum()),
        }
    (args.out / "pilot_report.json").write_text(dump(report))
    print(dump(report), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--new-root", type=Path)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--v4-reader", type=Path, required=True)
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
            current = signature(args)
            lock_path.write_text(dump(current))
            print(f"locked {lock_path}; no final outcomes or new Llama measurements were read")
            return
        lock = load_json(args.out / "LOCK.json")
        current = signature(args)
        if lock != current:
            raise SystemExit("reader, inputs, runtime code, or analysis specification differ from LOCK.json")
        args.spec = lock["spec"]
        if args.run and args.new_root is None:
            parser.error("--run requires --new-root")
        run(args, lock)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"pilot reader refused the input: {error}") from error


if __name__ == "__main__":
    main()
