import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = load_module("v7_make_synthetic", ROOT / "protocol/v7/make_synthetic.py")
reader = load_module("v7_read_confirm", ROOT / "protocol/v7/read_confirm.py")
power = load_module("v7_design_power", ROOT / "protocol/v7/design_power.py")


def arguments(paths, mode):
    return [
        f"--{mode}",
        "--archive",
        str(paths["archive"]),
        "--pilot-dir",
        str(paths["pilot"]),
        "--spec",
        str(paths["spec"]),
        "--v4-reader",
        str(paths["v4_reader"]),
        "--power",
        str(ROOT / "protocol/v7/design_power.json"),
        "--out",
        str(paths["out"]),
        *(
            [item for root in paths["new_roots"].values() for item in ("--new-root", str(root))]
            if mode == "run"
            else []
        ),
    ]


def locked_fixture(tmp_path):
    paths = fixtures.write_fixture(tmp_path)
    reader.main(arguments(paths, "lock"))
    return paths


def test_known_answer_fresh_reading_and_frozen_validation(tmp_path):
    paths = locked_fixture(tmp_path)
    reader.main(arguments(paths, "validate"))
    validation = json.loads((paths["out"] / "frozen_validation.json").read_text())
    assert validation["area_checks"] == 16 and validation["difference_checks"] == 24
    assert validation["fresh_outcomes_read"] is False
    reader.main(arguments(paths, "run"))
    report = json.loads((paths["out"] / "confirm_report.json").read_text())
    assert report["gates"] == {"yield_passed": True, "majority_outcome_passed": True}
    assert report["population"]["common_completed"] == 12
    assert report["majority"]["positives"] == 4
    assert report["majority"]["areas"]["llama_true"] == 1
    assert report["majority"]["areas"]["llama_shuffled"] == 0
    assert report["majority"]["areas"]["llama_negative_length"] == 0
    assert [test["status"] for test in report["confirmatory_tests"]] == ["confirmatory", "confirmatory"]
    assert [test["beats"] for test in report["confirmatory_tests"]] == [True, True]
    assert all("true_minus_llama_starting" not in test["comparison"] for test in report["confirmatory_tests"])
    v4 = reader.load_v4(paths["v4_reader"])
    dedup = json.loads((paths["archive"] / "dedup_lcd.json").read_text())
    families = [dedup["held"]["cluster"][identifier] for identifier in paths["ids"]]
    swaps = v4.perm_swaps(families, perms=4000, seed=1)
    majority = [int(sum(paths["fresh_by_seed"][seed][index] for seed in (47, 48, 49)) >= 2) for index in range(12)]
    for test, name in zip(report["confirmatory_tests"], power.CONFIRMATORY, strict=True):
        left_name = "llama_shuffled" if name == "true_vs_shuffled" else "llama_negative_length"
        difference, p, _ = v4.perm_test(
            [np.asarray(paths["scores"]["llama_true"])],
            [np.asarray(paths["scores"][left_name])],
            majority,
            swaps,
            ranked=name == "true_vs_length",
        )
        assert test["difference"] == pytest.approx(difference) and test["p_true_better"] == p
    assert len((paths["out"] / "confirm_scores.csv").read_text().splitlines()) == 13


def test_first_test_failure_makes_the_second_exploratory(tmp_path):
    paths = fixtures.write_fixture(tmp_path)
    spec = json.loads(paths["spec"].read_text())
    spec["comparisons"]["confirmatory_order"] = [
        ["llama_true", "llama_starting"],
        ["llama_true", "llama_shuffled"],
    ]
    fixtures.put(paths["spec"], spec)
    reader.main(arguments(paths, "lock"))
    reader.main(arguments(paths, "run"))
    report = json.loads((paths["out"] / "confirm_report.json").read_text())
    assert [test["beats"] for test in report["confirmatory_tests"]] == [False, True]
    assert [test["status"] for test in report["confirmatory_tests"]] == [
        "confirmatory",
        "exploratory after the first gate failure",
    ]


def test_missing_final_output_is_a_gate_failure(tmp_path):
    paths = locked_fixture(tmp_path)
    (paths["new_roots"][48] / "outcome_48/end_sample.json").unlink()
    fixtures.write_manifest(paths["new_roots"][48])
    reader.main(arguments(paths, "run"))
    report = json.loads((paths["out"] / "confirm_report.json").read_text())
    assert report["gates"]["yield_passed"] is False
    assert report["population"]["common_completed"] == 0
    assert "majority" not in report and not (paths["out"] / "confirm_scores.csv").exists()


def test_invalid_record_is_incomplete_without_excluding_others(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_roots"][47] / "outcome_47/end_sample.json"
    records = json.loads(path.read_text())
    records["p0"]["right"] = records["p0"]["right"][:-1]
    fixtures.put(path, records)
    fixtures.write_manifest(paths["new_roots"][47])
    reader.main(arguments(paths, "run"))
    report = json.loads((paths["out"] / "confirm_report.json").read_text())
    assert report["invalid_records_by_seed"] == {"47": 1, "48": 0, "49": 0}
    assert report["completed_probes_by_seed"]["47"] == 11
    assert report["population"]["common_completed"] == 11


def test_hash_tampering_is_refused(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_roots"][47] / "outcome_47/end_sample.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match="run-manifest mismatch"):
        reader.main(arguments(paths, "run"))


def test_environment_failure_is_refused(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_roots"][47] / "environment_after/result.json"
    result = json.loads(path.read_text())
    result["passed"] = False
    fixtures.put(path, result)
    fixtures.write_manifest(paths["new_roots"][47])
    with pytest.raises(SystemExit, match="environment-after comparison failed"):
        reader.main(arguments(paths, "run"))


def test_active_job_is_refused(tmp_path):
    paths = locked_fixture(tmp_path)
    path = paths["new_roots"][47] / "sacct.psv"
    rows = path.read_text().splitlines()
    first = rows[0].split("|")
    first[2] = "RUNNING"
    rows[0] = "|".join(first)
    path.write_text("\n".join(rows) + "\n")
    fixtures.write_manifest(paths["new_roots"][47])
    with pytest.raises(SystemExit, match="is not terminal"):
        reader.main(arguments(paths, "run"))


def test_lock_binds_the_specification(tmp_path):
    paths = locked_fixture(tmp_path)
    spec = json.loads(paths["spec"].read_text())
    spec["gates"]["minimum_common_completed"] = 11
    fixtures.put(paths["spec"], spec)
    with pytest.raises(SystemExit, match=r"differ from LOCK\.json"):
        reader.main(arguments(paths, "run"))


def runner_fixture(tmp_path, seed=47, instance="test-47"):
    code, raw = tmp_path / "code", tmp_path / "raw"
    script = code / "protocol/v7/jobs/outcome_run.sbatch"
    fixtures.put(script, "#!/bin/bash\nexit 0\n", raw=True)
    spec = json.loads((ROOT / "protocol/v7/confirm_spec.json").read_text())
    fixtures.put(raw / "confirm_spec.json", spec)
    fixtures.put(
        raw / "instance.json",
        {
            "schema": "evidence-from-labels/llama-confirm-instance-v1",
            "id": instance,
            "seed": seed,
            "instance_type": spec["execution"]["instance_type"],
            "price_usd_per_hour": spec["execution"]["price_usd_per_hour"],
        },
    )
    fixtures.put(
        raw / "production_LOCK.json",
        {"job_scripts_sha256": {"protocol/v7/jobs/outcome_run.sbatch": fixtures.sha(script)}},
    )
    command = [
        sys.executable,
        str(ROOT / "protocol/v7/run_outcome.py"),
        str(seed),
        "--code",
        str(code),
        "--raw",
        str(raw),
        "--instance",
        instance,
    ]
    return code, raw, spec, command


def test_process_runner_writes_records_and_enforces_attempt_cap(tmp_path):
    _, raw, spec, command = runner_fixture(tmp_path)
    finished = subprocess.run(command, check=False, capture_output=True, text=True)
    assert finished.returncode == 0, finished.stderr
    submissions = [json.loads(line) for line in (raw / "submissions.jsonl").read_text().splitlines()]
    assert submissions[0]["job"] == "70000001" and submissions[0]["tres"] == spec["execution"]["tres"]
    rows = [line.split("|") for line in (raw / "sacct.psv").read_text().splitlines()]
    assert len(rows) == 2 and rows[0][2] == "RUNNING" and rows[1][2] == "COMPLETED"
    second = subprocess.run(command, check=False, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    third = subprocess.run(command, check=False, capture_output=True, text=True)
    assert third.returncode == 0, third.stderr
    fourth = subprocess.run(command, check=False, capture_output=True, text=True)
    assert fourth.returncode == 1 and "maximum number of jobs" in fourth.stderr


def test_process_runner_allows_independent_seed_and_enforces_instance_assignment(tmp_path):
    _, raw, spec, command = runner_fixture(tmp_path / "first")
    _, _, _, independent_command = runner_fixture(tmp_path / "second", seed=48, instance="test-48")
    independent = subprocess.run(independent_command, check=False, capture_output=True, text=True)
    assert independent.returncode == 0, independent.stderr
    wrong_assignment = command.copy()
    wrong_assignment[2] = "48"
    refused = subprocess.run(wrong_assignment, check=False, capture_output=True, text=True)
    assert refused.returncode == 1 and "instance assignment differs" in refused.stderr
    spec["budget"]["hard_gpu_hours"] = 0.001
    fixtures.put(raw / "confirm_spec.json", spec)
    capped = subprocess.run(command, check=False, capture_output=True, text=True)
    assert capped.returncode == 1 and "less than 15 minutes remains" in capped.stderr


def test_job_script_pins_source_split_and_final_weight_settings():
    lines = []
    for path in sorted((ROOT / "src").rglob("*.py"), key=lambda item: item.as_posix()):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n")
    source_sha = hashlib.sha256("".join(lines).encode()).hexdigest()
    text = (ROOT / "protocol/v7/jobs/outcome_run.sbatch").read_text()
    assert f"CODE_SHA={source_sha}" in text
    assert "59a0955332c273523217bb2760a6efa3c58d67de58656134859b2d772e542067" in text
    assert "--max-new 1024" in text and "--end-max-new 2048" in text and "--save-final" in text


def test_environment_checker_allows_known_source_bytecode_only(tmp_path):
    raw = tmp_path / "raw"
    before = f"{fixtures.digest('a')}  ./a.py\n{fixtures.digest('b')}  ./sub/b.py\n"
    fixtures.put(raw / "environment_before/env_now.sha256", before, raw=True)
    after = before + f"{fixtures.digest('cache')}  ./__pycache__/a.cpython-311.pyc\n"
    fixtures.put(raw / "environment_after/env_now.sha256", after, raw=True)
    command = [sys.executable, str(ROOT / "protocol/v7/check_environment_after.py"), str(raw)]
    checked = subprocess.run(command, check=False, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    result = json.loads((raw / "environment_after/result.json").read_text())
    assert result["passed"] and result["extra_files"] == 1
    fixtures.put(
        raw / "environment_after/env_now.sha256",
        after + f"{fixtures.digest('bad')}  ./__pycache__/unknown.cpython-311.pyc\n",
        raw=True,
    )
    refused = subprocess.run(command, check=False, capture_output=True, text=True)
    assert refused.returncode == 2
    result = json.loads((raw / "environment_after/result.json").read_text())
    assert result["passed"] is False and result["non_bytecode_or_new_source_extras"]


def test_power_tracks_only_the_two_confirmatory_gates():
    assert power.CONFIRMATORY == ("true_vs_shuffled", "true_vs_length")
    assert {"true_vs_length"} == power.MIDRANK
    v4 = reader.load_v4(ROOT / "protocol/v4/amend43/lcd_read.py")
    scores = {
        "llama_true": np.arange(12, dtype=float),
        "llama_shuffled": np.arange(12, dtype=float)[::-1],
        "llama_starting": np.arange(12, dtype=float) % 2,
        "llama_negative_length": -np.arange(12, dtype=float),
    }
    outcome = np.asarray([0] * 8 + [1] * 4)
    cells = power.design_power(v4, scores, outcome, [4], 10, 100, 701)
    assert set(cells["4"]["marginal_rejection"]) == {name for name, _, _ in power.COMPARISONS}
    assert set(cells["4"]["confirmatory_rejection_in_fixed_sequence"]) == set(power.CONFIRMATORY)
    assert 0 <= cells["4"]["all_confirmatory"] <= 1
