#!/usr/bin/env python3
"""Writes README.md, results/README.md, the figures and the results as data from the raw replies and logs in results/.

    python scripts/report.py            write
    python scripts/report.py --check    fail if a committed file is not what the raw results give (CI)

README.md is docs/README.template.md with every [[name]] replaced by a number or table computed here. Every test score
is computed again from the replies themselves (replies_test.jsonl.gz) and must equal the one that the run recorded.
For other tools, results/numbers.json holds the named numbers and verdicts, results/tables.json the tables of
results/README.md, and results/figures.json the points of the figure. results/slurm/ holds the scheduler's records of
the jobs that made the runs: this script fails unless they made every run on the list, and only after the lock.
Needs CodiEsp (python -m evidence.data).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

import figures
import jobs

from evidence import baselines, data, rules, untrained
from evidence.evaluate import read_lines, score, started, summary
from evidence.items import Item, items, occurrences
from evidence.plant import Gain, words
from evidence.prompt import parse
from evidence.score import char_f1, gate

ROOT = Path(__file__).resolve().parents[1]
ARMS = {  # the order of the tables, and what each arm rewards the quotes for
    "codes": "nothing (verdict only)",
    "permuted": "shuffled labels",
    "plant": "labels only",
    "human": "annotated spans",
}
SHORT = {"codes": "verdict only", "permuted": "shuffled labels", "plant": "labels only", "human": "annotated spans"}


@dataclass
class Table:
    """A table of results/README.md, as text with Markdown's `code` and **bold**. The first `left` columns are text,
    the others numbers."""

    head: list[str]
    rows: list[list[str]]
    left: int = 1

    def __str__(self) -> str:
        """Markdown."""
        rule = [":---"] * self.left + ["---:"] * (len(self.head) - self.left)
        return "\n".join("| " + " | ".join(r) + " |" for r in [self.head, rule, *self.rows])


def f2(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def f3(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def signed(x: float) -> str:
    """Two decimals, with a minus sign rather than a hyphen."""
    return f"{x:.2f}".replace("-", "−")


def spread(xs: list[float]) -> str:
    """The mean, and the range over the runs."""
    return f"{mean(xs):.3f} ({min(xs):.3f}–{max(xs):.3f})" if len(xs) > 1 else f3(xs[0])


@dataclass
class Run:
    name: str
    arm: str
    seed: int
    config: dict
    final: dict
    evals: list[dict]
    seconds: float


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def rescored(folder: Path, xs: tuple[Item, ...], gain: Gain) -> dict:
    """The summary of a folder's test replies, computed again from their text; it must equal the recorded one."""
    rows, begun = read_lines(folder / "replies_test.jsonl.gz"), read_lines(folder / "started_test.jsonl.gz")
    gold = [x for x in xs if x.gold]
    if [tuple(r[:3]) for r in rows] != [(x.note.id, x.code, x.gold) for x in xs]:
        raise SystemExit(f"{folder}: the replies are not those of the test items, in order")
    if [tuple(r[:2]) for r in begun] != [(x.note.id, x.code) for x in gold]:
        raise SystemExit(f"{folder}: the begun replies are not those of the test items whose code is right, in order")
    again = summary(score(xs, [r[3] for r in rows], gain), started(gold, [r[2] for r in begun]))
    recorded = json.loads((folder / "final_test.json").read_text())
    differ = [k for k, v in again.items() if recorded.get(k) != v]
    if differ:
        raise SystemExit(f"{folder}: {', '.join(differ)} differ from final_test.json when computed from the replies")
    return recorded


@dataclass
class Data:
    results: Path

    def __post_init__(self) -> None:
        self.xs = items("test")
        self.gain = Gain(data.load("train"))
        self.runs: list[Run] = []
        for r in rules.runs(self.results / "runs"):
            folder = self.results / "runs" / r.name
            evals, steps = lines(folder / "evals.jsonl"), lines(folder / "steps.jsonl")
            final = rescored(folder, self.xs, self.gain)
            seconds = sum(s["seconds"] for s in steps) + sum(e["seconds"] for e in evals) + final["seconds"]
            config = json.loads((folder / "config.json").read_text())
            self.runs.append(Run(r.name, r.arm, r.seed, config, final, evals, seconds))
        self.arms = [a for a in ARMS if self.of(a)]
        self.base_folder = self.results / "runs" / "untrained"
        self.base = rescored(self.base_folder, self.xs, self.gain)
        self.agreement = untrained.agreement(self.base_folder)
        self.references = baselines.table("test")
        self.verdicts = rules.verdicts(self.results / "runs")
        self.locked = datetime.fromisoformat(json.loads((ROOT / "protocol/lock.json").read_text())["locked"])
        self.jobs = jobs.read(self.results / "slurm") if (self.results / "slurm").is_dir() else []

    def of(self, arm: str) -> list[Run]:
        return [r for r in self.runs if r.arm == arm]

    def mean(self, arm: str, key: str) -> float:
        return mean(r.final[key] for r in self.of(arm))


# -- tables ----------------------------------------------------------------------------------------------------------


def results_table(d: Data) -> Table:
    """Means over the runs of each arm, with their range."""
    keys = ("quote_f1", "evidence_f1", "accuracy")
    rows = [["none: the model before training", *(f3(d.base[k]) for k in keys), f"{d.base['quoted_words']:.1f}"]]
    for arm in d.arms:
        rs = d.of(arm)
        name = f"**{ARMS[arm]}**" if arm == "plant" else ARMS[arm]
        rows.append([name, *(spread([r.final[k] for r in rs]) for k in keys)])
        rows[-1] += [f"{mean(r.final['quoted_words'] for r in rs):.1f}"]
    head = ["reward for the quotes", "quote F1", "evidence F1, end to end", "accuracy", "words quoted"]
    return Table(head, rows)


def verdict_table(d: Data) -> Table:
    rows = []
    for v in d.verdicts:
        number, name = v.rule.split(" ", 1)
        rows.append([number, name, f"**{v.verdict}**", v.detail])
    return Table(["", "statement", "verdict", "by model"], rows, left=4)


def runs_table(d: Data) -> Table:
    keys = ["quote_f1", "evidence_f1", "accuracy", "recall", "specificity", "passed", "evidence_f1_passed", "peak_f1"]
    rows = [["untrained", "–", "–", *(f3(d.base[k]) for k in keys), f"{d.base['quoted_words']:g}", "–"]]
    for arm in d.arms:
        for r in d.of(arm):
            rows.append([f"`{r.name}`", SHORT[arm], str(r.seed), *(f3(r.final[k]) for k in keys)])
            rows[-1] += [f"{r.final['quoted_words']:g}", f"{r.seconds / 60:.0f}"]
    head = ["run", "arm", "seed", "quote F1", "evidence F1", "accuracy", "recall", "specificity", "passed"]
    head += ["evidence F1 of those that pass", "peak F1", "words quoted", "GPU minutes"]
    return Table(head, rows, left=2)


def curves_table(d: Data) -> Table:
    """The figure's thick lines, as numbers."""
    steps = [e["step"] for e in d.of(d.arms[0])[0].evals]
    rows = []
    for arm in d.arms:
        by_step = [mean(next(e["quote_f1"] for e in r.evals if e["step"] == s) for r in d.of(arm)) for s in steps]
        rows.append([SHORT[arm], *(f3(x) for x in by_step)])
    return Table(["update", *map(str, steps)], rows)


def references_table(d: Data) -> Table:
    names = {
        "information_gain": "the word with the largest information gain about the code",
        "description": "the rarest word of the code's description that the case contains",
        "random": "a word at random",
    }
    sizes = baselines.SIZES
    rows = [[f"around {names[k]}", *(f3(d.references[k][s]) for s in sizes)] for k in names]
    return Table(["quote the run of words", *(f"{s} word" + "s" * (s > 1) for s in sizes)], rows)


def utc(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def jobs_table(d: Data) -> Table:
    rows = []
    for j in d.jobs:
        runs = ", ".join(f"`{r}`" for r in j.runs)
        rows.append([f"`{j.id}`", j.gpu, runs, utc(j.submit), utc(j.start), utc(j.end), f"{j.hours:.2f}"])
    return Table(["job", "GPU", "runs", "submitted (UTC)", "started", "ended", "hours"], rows, left=6)


# -- the example at the top of the README -----------------------------------------------------------------------------


def example(d: Data) -> str:
    """The reply of the first labels-only run to one test case, chosen by a fixed rule: among the cases whose code is
    right and on which every labels-only run's reply passes and quotes exactly an annotated mention (character F1 1),
    the first, in the order of the test items, whose quotes share no word with the code's description. Shows that the
    quotes come from the case, not from the code."""
    plant = sorted(d.of("plant"), key=lambda r: r.seed)
    if not plant:
        return "(no labels-only run yet)"
    texts = [[row[3] for row in read_lines(d.results / "runs" / r.name / "replies_test.jsonl.gz")] for r in plant]
    described = data.descriptions()
    fallback = None
    for i, x in enumerate(d.xs):
        if not x.gold:
            continue
        parsed = [parse(t[i]) for t in texts]
        if not all(gate(p, x) and char_f1(p.quotes, x) == 1 for p in parsed):
            continue
        fallback = fallback if fallback is not None else i
        spanish, _ = described[x.code]
        if not set(words(" ".join(parsed[0].quotes))) & set(words(spanish)):
            return show(d.xs[i], texts[0][i])
    return show(d.xs[fallback], texts[0][fallback]) if fallback is not None else "(no case meets the rule)"


def excerpt(text: str, quote: str, most: int = 100) -> str:
    """The sentence of the case around the quote's first occurrence, cut at whole words to about `most` characters."""
    start, end = occurrences(text, quote)[0]
    dot, line = text.rfind(". ", 0, start), text.rfind("\n", 0, start)
    left = max(dot + 2 if dot != -1 else 0, line + 1)
    stops = [i + 1 for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    right = min(stops) if stops else len(text)
    before = after = ""
    if right - left > most:
        room = max(0, (most - (end - start)) // 2)
        if start - room > left:
            left, before = start - room, "… "
            while left < start and not text[left - 1].isspace():
                left += 1
        if end + room < right:
            right, after = end + room, " …"
            while right > end and not text[right].isspace():
                right -= 1
    return before + " ".join(text[left:right].split()) + after


def show(x: Item, reply: str) -> str:
    spanish, english = data.descriptions()[x.code]
    case = f"From the case: {excerpt(x.note.text, parse(reply).quotes[0])}"
    code = f"Proposed code: {x.code}: {spanish}" + (f" ({english})" if english else "")
    return f"```\n{case}\n{code}\n\n{reply.strip()}\n```"


# -- the files -------------------------------------------------------------------------------------------------------


PHRASES = {  # how the headline names the arms it compares with plant
    "codes": "when only the verdict is rewarded",
    "permuted": "with the same reward computed from shuffled labels",
    "human": "when the quotes are rewarded for matching the annotated spans",
}


def headline(d: Data) -> str:
    gold = sum(x.gold for x in d.xs)
    f = {arm: d.mean(arm, "quote_f1") for arm in d.arms}
    n = min(len(d.of(a)) for a in d.arms)
    parts = [f"{f3(f[a])} {PHRASES[a]}" for a in d.arms if a != "plant"]
    listed = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + (parts[-1] if parts else "")
    return (
        f"On the {gold:,} test items whose code is right, the quotes of Qwen3-4B trained with the label-only reward "
        f"match the annotated evidence with F1 {f3(f.get('plant'))}, against {listed} (means of {n} runs each; "
        f"before training: {f3(d.base['quote_f1'])})."
    )


def results_page(d: Data) -> str:
    a = d.agreement
    parts = [
        "# Results",
        "Written by `python scripts/report.py` from the raw replies and logs in this folder. What each column means, "
        "and which statements were fixed in advance, is in [the protocol](../protocol/PROTOCOL.md). The same tables "
        "are in `tables.json`, the named numbers and verdicts in `numbers.json`, and the points of the figure in "
        "`figures.json`.",
        "## Verdicts",
        str(verdict_table(d)),
        "## Runs",
        "Every score is on all the test items, with greedy replies, computed again from the replies in "
        "`runs/<run>/`. Over the items whose code is right: *quote F1* is the character F1 against the annotated "
        "mention of the quotes that the model writes when its reply is begun for it as a yes "
        "(`started_test.jsonl.gz`); *evidence F1* is that of the quotes of its own reply (`replies_test.jsonl.gz`) "
        "when the reply passes the gate, else 0; *peak F1* is evidence F1 against the label-only peak. *Words "
        "quoted*: the median over the replies that pass, on items whose code is right.",
        str(runs_table(d)),
        "## During training",
        f"Quote F1 on the same {d.runs[0].evals[0]['gold']:,} development items whose code is right (of "
        f"{d.runs[0].evals[0]['items']:,} drawn once), at each evaluation: the mean of each arm's runs, as in the "
        "README's figure.",
        str(curves_table(d)),
        "## Before training",
        f"The model before training sampled 8 replies (temperature 1, as in training) to each of "
        f"{len(read_lines(d.base_folder / 'samples.jsonl.gz')):,} training items whose code is right "
        f"(`runs/untrained/samples.jsonl.gz`). On the {a.items:,} items with at least two passing replies that the "
        f"annotated spans score differently, the label-only score ranks those replies as the spans do with Spearman "
        f"{signed(a.plant)} on average, against {signed(a.permuted)} for the same score from shuffled labels. Its "
        f"favourite reply scores at least the median against the spans on {a.best:.0%} of the items.",
        "## References that learn nothing",
        "Evidence F1 on the test items whose code is right, with the verdict taken to be right, for quotes picked by a "
        "fixed rule (`python -m evidence.baselines --split test`).",
        str(references_table(d)),
        "## Jobs",
        "The Slurm jobs that made the runs on the list, one GPU each, from the scheduler's accounting "
        "(`slurm/sacct.txt`) and the jobs' logs (`slurm/*.log`) as the cluster wrote them. The protocol was locked at "
        f"{utc(d.locked)} UTC, and the first job was submitted {after_lock(d)} later.",
        str(jobs_table(d)),
    ]
    return "\n\n".join(parts) + "\n"


def bench(path: Path) -> dict[str, str]:
    """The numbers in the output of scripts/bench_sampling.py, kept as results/bench_sampling.txt."""
    text = path.read_text()
    theirs = [float(x) for x in re.findall(r"^generate\(\): ([\d.]+) s", text, re.M)]
    ours = [float(x) for x in re.findall(r"^evidence\.lm: ([\d.]+) s", text, re.M)]
    same = dict(re.findall(r"cuDNN attention (on|off): (\d+) the same", text))
    found = re.search(r"greedy replies to (\d+) development items", text)
    if not (theirs and ours and found and same.keys() == {"on", "off"}):
        raise SystemExit(f"{path} is not the output of scripts/bench_sampling.py")
    return {
        "bench_gpu": text.split(" Qwen3")[0].removeprefix("NVIDIA "),
        "bench_ours": f"{min(ours):.0f} to {max(ours):.0f}",
        "bench_theirs": f"{min(theirs):.0f} to {max(theirs):.0f}",
        "bench_items": found.group(1),
        "bench_off": same["off"],
        "bench_on": same["on"],
    }


def gap_share(d: Data) -> str:
    """Statement 3's share: how much of the way from the verdict-only arm to the annotated-spans arm plant goes."""
    if not all(d.of(arm) for arm in ("plant", "codes", "human")):
        return "–"
    plant, codes, human = (d.mean(arm, "quote_f1") for arm in ("plant", "codes", "human"))
    if human <= codes:
        return "–"
    return f"{(plant - codes) / (human - codes):.0%}"


def spread_of(d: Data, arm: str) -> str:
    """How far apart the runs of an arm ended, in quote F1."""
    xs = [r.final["quote_f1"] for r in d.of(arm)]
    return f"{max(xs) - min(xs):.2f}" if xs else "–"


def arm_numbers(d: Data) -> dict[str, str]:
    """For each measure: the untrained model's score, and each arm's mean and range over its runs."""
    out = {}
    for key in ("quote_f1", "evidence_f1", "accuracy"):
        out[f"{key}_untrained"] = f3(d.base[key])
        for arm in d.arms:
            xs = [r.final[key] for r in d.of(arm)]
            out[f"{key}_{arm}"] = f3(mean(xs))
            out[f"{key}_{arm}_range"] = f"{min(xs):.3f}–{max(xs):.3f}"
    return out


def after_lock(d: Data) -> str:
    """How long after the lock the first job was submitted."""
    if not d.jobs:
        return "–"
    s = round((min(j.submit for j in d.jobs) - d.locked).total_seconds())
    return f"{s} seconds" if s < 120 else f"{s / 60:.0f} minutes"


def compute_numbers(d: Data) -> dict[str, str]:
    """GPU-hours of all the jobs, of the training runs and of the untrained model; and when the first job was
    submitted. From the scheduler's records, so model loading counts too."""
    if not d.jobs:
        return dict.fromkeys(("gpu_hours", "after_lock", "hours_training", "hours_untrained"), "–")
    hours = {run: (ended - began).total_seconds() / 3600 for j in d.jobs for run, (began, ended) in j.runs.items()}
    return {
        "gpu_hours": f"{sum(j.hours for j in d.jobs):.1f}",
        "after_lock": after_lock(d),
        "hours_training": f"{sum(h for run, h in hours.items() if run != 'untrained'):.1f}",
        "hours_untrained": f"{hours.get('untrained', 0):.1f}",
    }


def named_numbers(d: Data) -> dict[str, str]:
    a = d.agreement
    return {
        "headline": headline(d),
        "gap_share": gap_share(d),
        "plant_spread": spread_of(d, "plant"),
        "codes_spread": spread_of(d, "codes"),
        "example": example(d),
        "rank_plant": signed(a.plant),
        "rank_cases": f"{a.items:,}",
        "rank_permuted": signed(a.permuted),
        "ig_one": f2(d.references["information_gain"][1]),
        "description_one": f2(d.references["description"][1]),
        "random_one": f2(d.references["random"][1]),
        "results_table": str(results_table(d)),
        "verdicts": str(verdict_table(d)),
        "runs": str(len(d.runs)),
        **bench(d.results / "bench_sampling.txt"),
        **arm_numbers(d),
        **compute_numbers(d),
    }


def tables(d: Data) -> dict[str, Table]:
    """The tables of results/README.md, by name, as results/tables.json holds them."""
    return {
        "results": results_table(d),
        "runs": runs_table(d),
        "training": curves_table(d),
        "references": references_table(d),
        "jobs": jobs_table(d),
    }


def points(d: Data) -> dict[str, dict]:
    """The points of the figure: quote F1 on the development items whose code is right, at each evaluation of each
    run."""
    rows = [[arm, r.name, e["step"], round(e["quote_f1"], 4)] for arm in d.arms for r in d.of(arm) for e in r.evals]
    items = d.runs[0].evals[0]["gold"] if d.runs else 0
    return {"training": {"items": items, "columns": ["arm", "run", "update", "quote F1"], "rows": rows}}


def as_json(blocks: dict[str, dict]) -> str:
    """JSON with one line per row, so that a diff shows which rows changed."""
    out = []
    for name, block in blocks.items():
        fields = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in block.items() if k != "rows"]
        rows = ",\n".join(f"   {json.dumps(r, ensure_ascii=False)}" for r in block["rows"])
        out.append(f" {json.dumps(name)}: {{\n" + ",\n".join([*fields, f'  "rows": [\n{rows}\n  ]']) + "\n }")
    return "{\n" + ",\n".join(out) + "\n}\n"


def outputs(results: Path) -> dict[Path, str]:
    d = Data(results)
    listed = [x.split("\t")[0] for x in (ROOT / "protocol/runs.tsv").read_text().splitlines() if x and x[0] != "#"]
    bad = jobs.problems(d.jobs, listed, d.locked) if d.jobs else []
    if bad:
        raise SystemExit(
            "results/slurm/ is not a record of the runs on the list, made after the lock:\n" + "\n".join(bad)
        )
    template, numbers = (ROOT / "docs/README.template.md").read_text(), named_numbers(d)
    missing = set(re.findall(r"\[\[(\w+)\]\]", template)) - numbers.keys()
    if missing:
        raise SystemExit(f"docs/README.template.md asks for unknown numbers: {', '.join(sorted(missing))}")
    plain = {k: v for k, v in numbers.items() if "\n" not in v}
    plain["verdicts"] = {v.rule: v.verdict for v in d.verdicts}
    files = {
        ROOT / "README.md": re.sub(r"\[\[(\w+)\]\]", lambda m: numbers[m.group(1)], template),
        results / "README.md": results_page(d),
        results / "numbers.json": json.dumps(plain, indent=1, ensure_ascii=False) + "\n",
        results / "tables.json": as_json(
            {name: {"head": t.head, "left": t.left, "rows": t.rows} for name, t in tables(d).items()}
        ),
        results / "figures.json": as_json(points(d)),
    }
    curves = {arm: [[(e["step"], e["quote_f1"]) for e in r.evals] for r in d.of(arm)] for arm in d.arms}
    probe = d.runs[0].evals[0]["gold"] if d.runs else 0
    for theme in figures.THEMES:
        files[ROOT / f"docs/training-{theme}.svg"] = figures.curves(curves, SHORT, theme, probe)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    files = outputs(a.results)
    if a.check:
        stale = [str(p) for p, text in files.items() if not p.exists() or p.read_text() != text]
        print("\n".join(f"{p} is not what the raw results give" for p in stale) or f"{len(files)} files match")
        return int(bool(stale))
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
