"""Run one assigned fresh-outcome seed per H100 instance and write Slurm-compatible process records."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

SEEDS = (47, 48, 49)
TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp():
    return datetime.datetime.now().replace(tzinfo=None).isoformat(timespec="seconds")


def elapsed_text(seconds):
    hours, remainder = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def elapsed_seconds(text):
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    if match is None:
        raise ValueError(f"invalid elapsed time: {text!r}")
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def prior_jobs(raw):
    submissions_path = raw / "submissions.jsonl"
    submissions = (
        [json.loads(line) for line in submissions_path.read_text().splitlines() if line.strip()]
        if submissions_path.exists()
        else []
    )
    latest = {}
    sacct = raw / "sacct.psv"
    if sacct.exists():
        for line in sacct.read_text().splitlines():
            fields = line.split("|")
            if fields and "." not in fields[0]:
                latest[fields[0]] = fields
    return submissions, latest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9._-]+", args.instance) is None:
        raise SystemExit("invalid instance identifier")
    raw, code = args.raw, args.code
    spec = json.loads((raw / "confirm_spec.json").read_text())
    lock = json.loads((raw / "production_LOCK.json").read_text())
    script = code / "protocol/v7/jobs/outcome_run.sbatch"
    assert sha(script) == lock["job_scripts_sha256"]["protocol/v7/jobs/outcome_run.sbatch"]
    lock_file = (raw / "runner.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit("another fresh-outcome part is running") from error
    submissions, latest = prior_jobs(raw)
    for row in submissions:
        fields = latest.get(row["job"])
        if fields is None or fields[2].split()[0] not in TERMINAL:
            raise SystemExit(f"job {row['job']} has no terminal record; reconcile it before another submission")
    method = f"outcome_{args.seed}"
    attempts = [row for row in submissions if row["method"] == method]
    if len(attempts) >= spec["budget"]["maximum_jobs_per_seed"]:
        raise SystemExit(f"{method} already has its maximum number of jobs")
    if any(row.get("instance") != args.instance or row["seed"] != args.seed for row in submissions):
        raise SystemExit("each instance and raw root are assigned to exactly one seed")
    instance = json.loads((raw / "instance.json").read_text())
    if instance.get("id") != args.instance or instance.get("seed") != args.seed:
        raise SystemExit("instance assignment differs from instance.json")
    out = raw / method
    if (out / "done").exists():
        raise SystemExit(f"{method} is already complete")
    used_by_method = {f"outcome_{seed}": 0 for seed in SEEDS}
    for row in submissions:
        fields = latest[row["job"]]
        used_by_method[row["method"]] += elapsed_seconds(fields[6])
    remaining = min(
        round(spec["budget"]["per_job_hour_limit"] * 3600),
        round(spec["budget"]["hard_hours_per_seed"] * 3600) - used_by_method[method],
        round(spec["budget"]["hard_gpu_hours"] * 3600) - sum(used_by_method.values()),
    )
    limit = remaining // 60 * 60
    if limit < 900:
        raise SystemExit("less than 15 minutes remains under the per-seed or total cap")
    used_ids = {int(row["job"]) for row in submissions}
    job = str(max([70000000, *used_ids]) + 1)
    command = ["bash", "protocol/v7/jobs/outcome_run.sbatch"]
    row = {
        "job": job,
        "method": method,
        "seed": args.seed,
        "instance": args.instance,
        "part": "outcome",
        "out": str(out),
        "tres": spec["execution"]["tres"],
        "features": spec["execution"]["features"],
        "sbatch": " ".join(command),
        "script_sha256": sha(script),
        "recorded": datetime.datetime.now().astimezone().isoformat(),
    }
    with (raw / "submissions.jsonl").open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    start, started = timestamp(), time.monotonic()
    fields = [
        job,
        "evidence-llama7",
        "RUNNING",
        start,
        start,
        "Unknown",
        "00:00:00",
        "billing=1,cpu=8,gres/gpu=1,mem=64G,node=1",
        str(code),
        "lam1",
        "",
        elapsed_text(limit),
    ]
    with (raw / "sacct.psv").open("a") as handle:
        handle.write("|".join(fields) + "\n")
    (raw / "logs").mkdir(exist_ok=True)
    env = dict(
        os.environ,
        LCD_SEED=str(args.seed),
        LCD_OUT=str(out),
        PYTHON="/projects/MLIRLab/mistill/envs/mistill/bin/python",
        SLURM_JOB_ID=job,
    )
    state, returncode = "FAILED", 1
    with (raw / "logs" / f"evidence-llama7-{job}.out").open("w") as log:
        try:
            process = subprocess.Popen(
                command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                returncode = process.wait(timeout=limit)
                state = "COMPLETED" if returncode == 0 else "FAILED"
            except subprocess.TimeoutExpired:
                state = "TIMEOUT"
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                returncode = process.returncode
        except OSError:
            pass
    end = timestamp()
    fields[2:6] = [state, start, start, end]
    fields[6] = elapsed_text(time.monotonic() - started)
    fields[10] = f"{returncode if returncode >= 0 else 128 - returncode}:0"
    with (raw / "sacct.psv").open("a") as handle:
        handle.write("|".join(fields) + "\n")
    print(json.dumps({"job": job, "method": method, "state": state, "elapsed": fields[6], "exit_code": fields[10]}))
    raise SystemExit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
