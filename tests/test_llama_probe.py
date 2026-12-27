import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = load_module("v6_make_synthetic", ROOT / "protocol/v6/make_synthetic.py")
reader = load_module("v6_read_pilot", ROOT / "protocol/v6/read_pilot.py")
subsetter = load_module("v6_select_subset", ROOT / "protocol/v6/select_subset.py")


def arguments(paths, mode):
    return [
        f"--{mode}",
        "--archive",
        str(paths["archive"]),
        "--spec",
        str(paths["spec"]),
        "--subset",
        str(paths["subset"]),
        "--v4-reader",
        str(paths["v4_reader"]),
        "--out",
        str(paths["out"]),
        *(["--new-root", str(paths["new_root"])] if mode == "run" else []),
    ]


def locked_fixture(tmp_path, bad_validation=False):
    paths = fixtures.write_fixture(tmp_path, bad_validation=bad_validation)
    reader.main(arguments(paths, "lock"))
    return paths


def report(paths):
    return json.loads((paths["out"] / "pilot_report.json").read_text())


def test_known_answer_reading_and_archived_validation(tmp_path):
    paths = locked_fixture(tmp_path)
    reader.main(arguments(paths, "validate"))
    validation = json.loads((paths["out"] / "validation.json").read_text())
    assert validation["status"] == "passed before any new Llama reading"
    assert validation["qwen_majority"]["n"] == 24
    assert validation["llama_majority"]["positives"] == 8
    reader.main(arguments(paths, "run"))
    got = report(paths)
    assert got["common_completed_probes"] == 12
    assert got["cost"]["total_gpu_hours"] == 7
    assert set(got["by_outcome_seed"]) == {"44", "45", "46"}
    selected = paths["selected"]
    indices = [paths["population"].index(identifier) for identifier in selected]
    expected = fixtures.direct_area(
        indices,
        [
            int(identifier in set(selected[:4] + [x for x in paths["population"] if x not in selected][:4]))
            for identifier in selected
        ],
    )
    assert got["majority"]["areas"]["llama_true"] == pytest.approx(expected)
    assert got["majority"]["areas"]["qwen_true"] == pytest.approx(expected)
    assert got["majority"]["differences"]["llama_true_minus_qwen_true"] == 0
    assert got["majority"]["positives"] == 4
    assert len((paths["out"] / "pilot_scores.csv").read_text().splitlines()) == 13
    assert "p_value" not in (paths["out"] / "pilot_report.json").read_text()


def test_partial_checkpoint_and_truncated_reply_are_read(tmp_path):
    paths = locked_fixture(tmp_path)
    fixtures.partial_checkpoint(paths)
    true_path = paths["new_root"] / "llama_true_611.json"
    true_final = json.loads(true_path.read_text())
    chunk_path = paths["new_root"] / "llama_true_611.json.chunks.json"
    chunk = json.loads(chunk_path.read_text())
    for mark in (2, 4):
        chunk["parts"][f"at {mark} probes 0"] = true_final["parts"].pop(f"at {mark}")
    fixtures.put(chunk_path, chunk)
    true_path.unlink()
    final_path = paths["new_root"] / "llama_start_612.json"
    final = json.loads(final_path.read_text())
    row = final["parts"]["at 0"][0]
    row["right"] = [0] * 64
    row["answered"] = [0] * 64
    row["tokens"] = [1024] * 64
    fixtures.put(final_path, final)
    fixtures.write_run_manifest(paths["new_root"])
    reader.main(arguments(paths, "run"))
    got = report(paths)
    assert got["common_completed_probes"] == 12
    assert got["completed_probes_by_arm"]["llama_true"] == 12
    assert got["completed_probes_by_arm"]["llama_starting"] == 12


def test_low_common_yield_withholds_every_new_roc_reading(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_root"] / "llama_true_611.json"
    data = json.loads(path.read_text())
    for row in data["parts"]["at 16"][:3]:
        row["right"] = row["right"][:-1]
    fixtures.put(path, data)
    fixtures.write_run_manifest(paths["new_root"])
    reader.main(arguments(paths, "run"))
    got = report(paths)
    assert got["common_completed_probes"] == 9
    assert not got["gates"]["yield_passed"]
    assert "majority" not in got and not (paths["out"] / "pilot_scores.csv").exists()


def test_outcome_count_gates_are_applied_without_changing_other_readings(tmp_path):
    paths = fixtures.write_fixture(tmp_path)
    spec = json.loads(paths["spec"].read_text())
    spec["gates"]["minimum_per_seed_positives"] = 3
    fixtures.put(paths["spec"], spec)
    reader.main(arguments(paths, "lock"))
    reader.main(arguments(paths, "run"))
    got = report(paths)
    assert "areas" in got["majority"]
    assert got["by_outcome_seed"]["46"]["positives"] == 2
    assert "withheld" in got["by_outcome_seed"]["46"]["status"]


def test_majority_positive_gate_withholds_new_areas(tmp_path):
    paths = fixtures.write_fixture(tmp_path)
    spec = json.loads(paths["spec"].read_text())
    spec["gates"]["minimum_majority_positives"] = 5
    fixtures.put(paths["spec"], spec)
    reader.main(arguments(paths, "lock"))
    reader.main(arguments(paths, "run"))
    got = report(paths)
    assert not got["gates"]["majority_outcome_passed"]
    assert got["majority_outcome"]["positives"] == 4
    assert "majority" not in got


def test_archived_control_failure_emits_no_new_reading(tmp_path):
    paths = locked_fixture(tmp_path, bad_validation=True)
    with pytest.raises(SystemExit, match="archived validation failed"):
        reader.main(arguments(paths, "run"))
    assert not (paths["out"] / "pilot_report.json").exists()
    assert not (paths["out"] / "pilot_scores.csv").exists()


def test_new_input_hash_tamper_stops_after_archived_validation(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_root"] / "llama_true_611.json"
    data = json.loads(path.read_text())
    data["made_with"]["rate"] = 2.0
    fixtures.put(path, data)
    with pytest.raises(SystemExit, match="new-input manifest mismatch"):
        reader.main(arguments(paths, "run"))
    assert (paths["out"] / "validation.json").exists()
    assert not (paths["out"] / "pilot_report.json").exists()


def test_true_and_shuffled_replies_must_match(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_root"] / "measure_shuffled_611/steps.jsonl"
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    steps[0]["replies_sha256"] = "0" * 64
    fixtures.put(path, "".join(json.dumps(step) + "\n" for step in steps), raw=True)
    fixtures.write_run_manifest(paths["new_root"])
    with pytest.raises(SystemExit, match="true/shuffled replies differ"):
        reader.main(arguments(paths, "run"))
    assert not (paths["out"] / "pilot_report.json").exists()


def test_scheduler_cap_includes_every_job(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_root"] / "sacct.psv"
    rows = path.read_text().splitlines()
    fields = rows[-1].split("|")
    fields[6] = "15:00:00"
    rows[-1] = "|".join(fields)
    fixtures.put(path, "\n".join(rows) + "\n", raw=True)
    fixtures.write_run_manifest(paths["new_root"])
    with pytest.raises(SystemExit, match="hard GPU-hour cap was exceeded"):
        reader.main(arguments(paths, "run"))
    assert not (paths["out"] / "pilot_report.json").exists()


def test_overlapping_jobs_in_one_arm_are_refused(tmp_path):
    paths = locked_fixture(tmp_path)
    submission_path = paths["new_root"] / "submissions.jsonl"
    submissions = [json.loads(line) for line in submission_path.read_text().splitlines()]
    duplicate = dict(submissions[0])
    duplicate["job"] = "2001"
    fixtures.put(submission_path, "".join(json.dumps(row) + "\n" for row in [*submissions, duplicate]), raw=True)
    sacct_path = paths["new_root"] / "sacct.psv"
    rows = sacct_path.read_text().splitlines()
    duplicate_row = rows[0].split("|")
    duplicate_row[0] = "2001"
    fixtures.put(sacct_path, "\n".join([*rows, "|".join(duplicate_row)]) + "\n", raw=True)
    fixtures.write_run_manifest(paths["new_root"])
    with pytest.raises(SystemExit, match="overlapping GPU jobs"):
        reader.main(arguments(paths, "run"))


def test_more_than_two_jobs_in_one_arm_are_refused(tmp_path):
    paths = locked_fixture(tmp_path)
    submission_path = paths["new_root"] / "submissions.jsonl"
    submissions = [json.loads(line) for line in submission_path.read_text().splitlines()]
    for job in ("2001", "2002"):
        duplicate = dict(submissions[0])
        duplicate["job"] = job
        submissions.append(duplicate)
    fixtures.put(submission_path, "".join(json.dumps(row) + "\n" for row in submissions), raw=True)
    fixtures.write_run_manifest(paths["new_root"])
    with pytest.raises(SystemExit, match="more than two GPU jobs"):
        reader.main(arguments(paths, "run"))


def test_job_scripts_pin_current_source_and_subset():
    lines = []
    for path in sorted((ROOT / "src").rglob("*.py"), key=lambda item: item.as_posix()):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n")
    source_sha = hashlib.sha256("".join(lines).encode()).hexdigest()
    # v7 extends numeric.py; the unchanged v6 jobs still pin v6's source, while test_llama_confirm.py checks v7's jobs.
    v6_source = "8e9707465131d23585dada6b6137e034fb5c455414e7f7659ead392982283d97"
    expected_source = v6_source if (ROOT / "protocol/v7/confirm_spec.json").exists() else source_sha
    for arm in fixtures.ARMS:
        text = (ROOT / f"protocol/v6/jobs/{arm}.sbatch").read_text()
        assert f"CODE_SHA={expected_source}" in text
        assert "59a0955332c273523217bb2760a6efa3c58d67de58656134859b2d772e542067" in text
        assert "--model Llama-3.1-8B-Instruct" in text or "--measured $M" in text


def test_lock_binds_the_specification(tmp_path):
    paths = locked_fixture(tmp_path)
    spec = json.loads(paths["spec"].read_text())
    spec["gates"]["minimum_common_completed"] = 11
    fixtures.put(paths["spec"], spec)
    with pytest.raises(SystemExit, match=r"differ from LOCK\.json"):
        reader.main(arguments(paths, "run"))


def test_subset_rule_reconstructs_population_without_final_outcomes(tmp_path):
    ids = [f"lcd-{index}" for index in range(779)]
    split = {"problems": "a" * 64, "probe": ids, "train": ["train"]}
    fixtures.put(tmp_path / "split_lcd_held_kept.json", split)
    fixtures.put(tmp_path / "more64_61.json", {"parts": {"ids": ids}})
    excluded = set(ids[:7])
    for seed in (41, 42, 43):
        records = {identifier: {"right": int(identifier in excluded and seed != 43)} for identifier in ids}
        fixtures.put(tmp_path / f"outcome_{seed}/evals/0000.json", records)
    first, split_text = subsetter.build(tmp_path)
    second, _ = subsetter.build(tmp_path)
    assert first == second
    assert first["source_population"]["n"] == 772 and len(first["ids"]) == 300
    assert first["ids"] == [identifier for identifier in ids if identifier in set(first["ids"])]
    assert not set(first["ids"]) & excluded
    assert json.loads(split_text)["train"] == ["train"]


def test_process_runner_writes_terminal_records_and_enforces_attempt_cap(tmp_path):
    code, raw = tmp_path / "code", tmp_path / "raw"
    script = code / "protocol/v6/jobs/true_measure.sbatch"
    fixtures.put(script, "#!/bin/bash\nexit 0\n", raw=True)
    spec = json.loads((ROOT / "protocol/v6/pilot_spec.json").read_text())
    fixtures.put(raw / "pilot_spec.json", spec)
    fixtures.put(
        raw / "production_LOCK.json",
        {"job_scripts_sha256": {"protocol/v6/jobs/true_measure.sbatch": fixtures.sha(script)}},
    )
    command = [
        sys.executable,
        str(ROOT / "protocol/v6/run_part.py"),
        "true_measure",
        "--code",
        str(code),
        "--raw",
        str(raw),
    ]
    finished = subprocess.run(command, check=False, capture_output=True, text=True)
    assert finished.returncode == 0, finished.stderr
    submissions = [json.loads(line) for line in (raw / "submissions.jsonl").read_text().splitlines()]
    assert submissions[0]["job"] == "60000001"
    assert submissions[0]["tres"] == spec["execution"]["tres"]
    rows = [line.split("|") for line in (raw / "sacct.psv").read_text().splitlines()]
    assert len(rows) == 2 and rows[0][2] == "RUNNING" and rows[1][2] == "COMPLETED"
    assert rows[1][9] == "lam1" and rows[1][10] == "0:0"
    second = subprocess.run(command, check=False, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    third = subprocess.run(command, check=False, capture_output=True, text=True)
    assert third.returncode == 1 and "already has two jobs" in third.stderr
