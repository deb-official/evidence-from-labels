"""Run one approved part on the single-H100 box and write Slurm-compatible process records."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

OUTS = {
    "true_measure": "measure_true_611",
    "shuffled_measure": "measure_shuffled_611",
    "true_step": "llama_true_611.json",
    "shuffled_step": "llama_shuffled_611.json",
    "starting_step": "llama_start_612.json",
}
LIMITS = {"measure": 5400, "step": 14400}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp():
    return datetime.datetime.now().replace(tzinfo=None).isoformat(timespec="seconds")


def elapsed(seconds):
    hours, remainder = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=sorted(OUTS))
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    raw, code = args.raw, args.code
    spec = json.loads((raw / "pilot_spec.json").read_text())
    lock = json.loads((raw / "production_LOCK.json").read_text())
    script = code / f"protocol/v6/jobs/{args.method}.sbatch"
    assert sha(script) == lock["job_scripts_sha256"][f"protocol/v6/jobs/{args.method}.sbatch"]
    lock_file = (raw / "runner.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit("another pilot part is running") from error
    submissions_path = raw / "submissions.jsonl"
    submissions = (
        [json.loads(line) for line in submissions_path.read_text().splitlines()] if submissions_path.exists() else []
    )
    if sum(row["method"] == args.method for row in submissions) >= 2:
        raise SystemExit(f"{args.method} already has two jobs")
    used_ids = {int(row["job"]) for row in submissions}
    job = str(max([60000000, *used_ids]) + 1)
    part = "measure" if args.method.endswith("measure") else "step"
    seed = 612 if args.method == "starting_step" else 611
    out = raw / OUTS[args.method]
    command = ["bash", f"protocol/v6/jobs/{args.method}.sbatch"]
    row = {
        "job": job,
        "method": args.method,
        "seed": seed,
        "part": part,
        "out": str(out),
        "tres": spec["execution"]["tres"],
        "features": spec["execution"]["features"],
        "sbatch": " ".join(command),
        "script_sha256": sha(script),
        "recorded": datetime.datetime.now().astimezone().isoformat(),
    }
    with submissions_path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    start, started = timestamp(), time.monotonic()
    limit = LIMITS[part]
    fields = [
        job,
        "evidence-llama6",
        "RUNNING",
        start,
        start,
        "Unknown",
        "00:00:00",
        "billing=1,cpu=8,gres/gpu=1,mem=64G,node=1",
        str(code),
        "lam1",
        "",
        elapsed(limit),
    ]
    with (raw / "sacct.psv").open("a") as handle:
        handle.write("|".join(fields) + "\n")
    (raw / "logs").mkdir(exist_ok=True)
    env = dict(
        os.environ, LCD_OUT=str(out), PYTHON="/projects/MLIRLab/mistill/envs/mistill/bin/python", SLURM_JOB_ID=job
    )
    state, returncode = "FAILED", 1
    with (raw / "logs" / f"evidence-llama6-{job}.out").open("w") as log:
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
    seconds = time.monotonic() - started
    exit_code = returncode if returncode >= 0 else 128 - returncode
    fields[2:6] = [state, start, start, end]
    fields[6] = elapsed(seconds)
    fields[10] = f"{exit_code}:0"
    with (raw / "sacct.psv").open("a") as handle:
        handle.write("|".join(fields) + "\n")
    print(
        json.dumps({"job": job, "method": args.method, "state": state, "elapsed": fields[6], "exit_code": fields[10]})
    )
    raise SystemExit(0 if state == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
