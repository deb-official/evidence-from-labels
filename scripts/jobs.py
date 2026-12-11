"""When the runs on the list were made: Slurm's records of the jobs that made them, kept in results/slurm/.

    sacct.txt   the scheduler's accounting of those jobs, as it printed it with
                SLURM_TIME_FORMAT=%Y-%m-%dT%H:%M:%S%z sacct -X -P -j <jobs> -o <the fields of its first line>
    *.log       the log of each job (slurm/runs.sbatch): the GPU, a line for each run with the time at which it began,
                and the time at which the job finished

The logs give the time of day of the node that ran the job. They are read in the zone of the accounting's times, from
the day on which the job started. report.py fails unless every run on the list was made by exactly one of these jobs,
every job finished cleanly, and every job was submitted after the protocol's lock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from itertools import pairwise
from pathlib import Path

HEAD = "JobID|JobName|State|ExitCode|Submit|Start|End|Elapsed"
NOT_AN_ARRAY = "4294967294"  # the array index (%a) in a log's name when the job is not an array task
SLACK = timedelta(minutes=5)  # how far a node's clock may be from the scheduler's
STAMPED = re.compile(r"\[(\d\d):(\d\d):(\d\d)\] (\S+)")


@dataclass(frozen=True)
class Job:
    id: str  # as the accounting names it, such as 12580889_0
    state: str
    exit_code: str
    submit: datetime
    start: datetime
    end: datetime
    gpu: str  # as nvidia-smi names it on the first line of the log
    runs: dict[str, tuple[datetime, datetime]]  # run -> when it began, and when the log's next line was written
    failed: tuple[str, ...]  # the log's lines for runs that failed

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600


def when(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z")


def seconds(elapsed: str) -> int:
    """Slurm's [D-]HH:MM:SS."""
    days, _, clock = elapsed.rpartition("-")
    h, m, s = map(int, clock.split(":"))
    return ((int(days or 0) * 24 + h) * 60 + m) * 60 + s


def stamps(lines: list[str], start: datetime) -> tuple[list[tuple[datetime, str]], tuple[str, ...]]:
    """The log's stamped lines as times and what they name, and its lines for failed runs."""
    out, failed, last = [], [], start
    for line in lines:
        if line.startswith("failed: "):
            failed.append(line)
            continue
        found = STAMPED.fullmatch(line)
        if not found:
            raise SystemExit(f"a job's log has a line that slurm/runs.sbatch does not write: {line!r}")
        at = datetime.combine(last.date(), time(*map(int, found.groups()[:3])), last.tzinfo)
        if at < last - SLACK:  # past midnight
            at += timedelta(days=1)
        out.append((at, found.group(4)))
        last = at
    return out, tuple(failed)


def read(folder: Path) -> list[Job]:
    head, *lines = (folder / "sacct.txt").read_text().splitlines()
    if head != HEAD:
        raise SystemExit(f"{folder / 'sacct.txt'} does not start with {HEAD}")
    jobs = []
    for line in lines:
        job, name, state, exit_code, submit, start, end, elapsed = line.split("|")
        log = folder / (f"{name}_{job}.log" if "_" in job else f"{name}_{job}_{NOT_AN_ARRAY}.log")
        if (when(end) - when(start)).total_seconds() != seconds(elapsed):
            raise SystemExit(f"{folder / 'sacct.txt'}: job {job} did not run from its start to its end")
        first, *rest = log.read_text().splitlines()
        stamped, failed = stamps(rest, when(start))
        if not stamped or stamped[-1][1] != "finished":
            raise SystemExit(f"{log} does not end with the line that the job writes when it finishes")
        runs = {what: (at, until) for (at, what), (until, _) in pairwise(stamped)}
        gpu = first.split(",")[0]  # name, memory
        jobs.append(Job(job, state, exit_code, when(submit), when(start), when(end), gpu, runs, failed))
    return jobs


def problems(jobs: list[Job], listed: list[str], locked: datetime) -> list[str]:
    """Why these records cannot be the ones of the runs on the list, made after the lock; empty if they can."""
    made = [run for j in jobs for run in j.runs]
    bad = [f"{run} is on the list, but no job made it" for run in listed if run not in made]
    bad += [f"{run} was made by a job, but is not on the list" for run in sorted(set(made) - set(listed))]
    bad += [f"{run} was made twice" for run in sorted({run for run in made if made.count(run) > 1})]
    for j in jobs:
        if (j.state, j.exit_code) != ("COMPLETED", "0:0"):
            bad.append(f"job {j.id} ended {j.state} with exit code {j.exit_code}")
        if j.submit <= locked:
            bad.append(f"job {j.id} was submitted before the lock")
        bad += [f"job {j.id}: {line}" for line in j.failed]
        if any(not j.start - SLACK <= began <= ended <= j.end + SLACK for began, ended in j.runs.values()):
            bad.append(f"job {j.id}: the times in its log fall outside the time it ran")
    return bad
