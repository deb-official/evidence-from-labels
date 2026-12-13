#!/usr/bin/env python3
"""Writes protocol v2's run lists (protocol/v2/PROTOCOL.md, sections 5, 9 and 11).

    python scripts/v2_runs.py            write protocol/v2/runs.tsv and protocol/v2/addendum.tsv
    python scripts/v2_runs.py --check    fail if either file is not what this script writes

runs.tsv      every training run, in the order of work: the counted cells seed-major, H3, hotel, the reference arms,
              the 450-update runs, the should list
addendum.tsv  the passes with the starting models that come before any training run: the zero-update run (pass bar,
              starting accuracy), the 16 sampled replies and the candidates' log-probabilities, and the frozen copy's
              score of every candidate with each setting's own model
Both have one run per line: its name, a tab, and the module of the package with its arguments (slurm/runs.sbatch).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "protocol" / "v2"

QWEN, LLAMA = "Qwen3-4B", "Llama-3.1-8B-Instruct"
SHORT = {QWEN: "qwen", LLAMA: "llama"}
MEMORY = "--checkpointing --budget 32000"  # memory use only
TRAIN = f"--lr 5e-5 --eval-every 25 --eval-n 1000 --final test --save-replies --save {MEMORY}"
DEV_ONLY = TRAIN.replace(" --final test", "")  # H3's top-ups: development's evaluations only, as its other runs
ARGS = {  # a reward's name in the predictions -> the train.py arguments that make it
    "codes": "--arm codes",
    "plant": "--arm plant",
    "brevity": "--arm brevity",
    "exact": "--arm exact",
    "corrupt50": "--arm corrupt --corrupt 0.5",
    "frozen": "--arm frozen",
    "recall": "--arm recall",
    "logodds": "--arm logodds",
    "ratio": "--arm ratio",
    "sentence": "--arm sentence",
    "lead": "--arm lead",
    "description": "--arm description",
    "human": "--arm human",
    "permuted": "--arm permuted",
    "annotated990": "--arm annotated --annotated 990",  # its fixed draw holds 502 marked posts, as many as the probe
}
EIGHT = ("codes", "brevity", "frozen")  # 8 seeds; every other cell 5
L = {"toxicspans": 24, "hatexplain": 32, "hotel": 40, "codiesp": 24}
COUNTED = {  # setting -> its slate, in the protocol's order (section 4)
    ("toxicspans", QWEN): [
        "codes",
        "plant",
        "brevity",
        "exact",
        "corrupt50",
        "frozen",
        "recall",
        "logodds",
        "ratio",
        "sentence",
    ],
    ("hatexplain", QWEN): [
        "codes",
        "plant",
        "brevity",
        "exact",
        "corrupt50",
        "frozen",
        "sentence",
        "recall",
        "logodds",
        "lead",
    ],
    ("toxicspans", LLAMA): [
        "codes",
        "plant",
        "brevity",
        "exact",
        "corrupt50",
        "frozen",
        "recall",
        "logodds",
        "ratio",
        "sentence",
    ],
}
HOTEL = ("hotel", QWEN), ["codes", "plant", "sentence", "recall", "brevity", "frozen"]
TOP_UPS = {  # H3: development's cells (CodiEsp, Qwen3-4B) that a held-out slate shares -> the seeds added (the AC)
    "exact": [3, 4, 5],  # had 1-2
    "corrupt50": [3, 4, 5],  # had 1-2
    "frozen": [3, 4, 5],  # had 1-2
    "brevity": [7, 8],  # had 1-6
}
SFT = {"best": [11, 12, 13, 14, 15], "gold": [11, 12, 13]}  # the seeds of v1's arms: the same items in the same order
REFERENCE = [
    (("toxicspans", QWEN), "human"),
    (("hatexplain", QWEN), "human"),
    (("toxicspans", LLAMA), "human"),
    (("toxicspans", QWEN), "permuted"),
    (("toxicspans", QWEN), "annotated990"),
]
LONG = ("toxicspans", QWEN), ["plant", "brevity", "exact", "codes"], [1, 2, 3], 450
SHOULD = ("codiesp", LLAMA), ["codes", "plant", "description", "brevity", "exact", "corrupt50"], [1, 2, 3]
SHARDS = {("toxicspans", QWEN): 2, ("hatexplain", QWEN): 2, ("toxicspans", LLAMA): 4, ("hotel", QWEN): 2}
FROZEN_ITEMS = {("hotel", QWEN): "50"}  # the frozen copy on hotel's first 50 probe items; elsewhere every one


def seeds(reward: str) -> list[int]:
    return list(range(1, 9 if reward in EIGHT else 6))


def name(setting: tuple[str, str], what: str) -> str:
    return f"{setting[0]}_{SHORT[setting[1]]}_{what}"


def training(
    setting: tuple[str, str], reward: str, seed: int, steps: int = 150, tag: str = "", args: str = TRAIN
) -> str:
    task, model = setting
    return (
        f"{name(setting, reward + tag)}_s{seed}\ttrain --model {model} --task {task} {ARGS[reward]} --seed {seed} "
        f"--steps {steps} {args}"
    )


def seed_major(cells: list[tuple[tuple[str, str], str, list[int]]], args: str = TRAIN) -> list[str]:
    """The runs of the cells: every cell's first seed, then every cell's second, and so on, the cells in order."""
    out = []
    for i in range(max(len(s) for _, _, s in cells)):
        out += [training(setting, reward, s[i], args=args) for setting, reward, s in cells if i < len(s)]
    return out


def fine_tuning() -> list[str]:
    out = []
    for i in range(max(map(len, SFT.values()))):
        for target, ss in SFT.items():
            if i < len(ss):
                out.append(
                    f"codiesp_qwen_sft{target}_s{ss[i]}\tsft --model {QWEN} --task codiesp --target {target} "
                    f"--seed {ss[i]} --steps 150 {TRAIN}"
                )
    return out


def wrapped(text: str, width: int = 118) -> list[str]:
    lines, line = [], "#"
    for word in text.split():
        if len(line) + 1 + len(word) > width:
            lines.append(line)
            line = "#"
        line += " " + word
    return [*lines, line]


def runs() -> list[str]:
    blocks = [
        (
            "(2) The counted cells, seed-major: seeds 1-5 of every cell, then 6-8 of answer only, brevity and the "
            "frozen copy; within a seed, ToxicSpans with Qwen3-4B, then HateXplain, then ToxicSpans with "
            "Llama-3.1-8B-Instruct.",
            seed_major([(setting, r, seeds(r)) for setting, slate in COUNTED.items() for r in slate]),
        ),
        (
            "(3) H3 (CodiEsp, Qwen3-4B), 19 runs. First, fine-tuning on the label reward's best short quotes (seeds "
            "11-15) and on human marks (11-13), the seeds of v1's arms (the same items in the same order), with the "
            "test evaluation. Then 11 top-ups of development's cells that a held-out slate shares, seed-major, "
            "evaluated on development only: exact match 3-5, half-corrupted spans 3-5, the frozen copy 3-5, brevity "
            "7-8. The top-ups are descriptive and change no call.",
            fine_tuning() + seed_major([(("codiesp", QWEN), r, s) for r, s in TOP_UPS.items()], DEV_ONLY),
        ),
        (
            "(4) Hotel aspects with Qwen3-4B (pass/fail only), seed-major.",
            seed_major([(HOTEL[0], r, seeds(r)) for r in HOTEL[1]]),
        ),
        (
            "(5) The reference arms, reported and never counted, seed-major.",
            seed_major([(setting, r, seeds(r)) for setting, r in REFERENCE]),
        ),
        (
            "(6) 450 updates: ToxicSpans with Qwen3-4B, four rewards, seeds 1-3; dev every 25 updates, test at the "
            "end.",
            [training(LONG[0], r, s, LONG[3], "450") for s in LONG[2] for r in LONG[1]],
        ),
        (
            "(7) Should: CodiEsp with Llama-3.1-8B-Instruct, a replication, not counted, seed-major.",
            seed_major([(SHOULD[0], r, SHOULD[2]) for r in SHOULD[1]]),
        ),
    ]
    out = wrapped(
        "Protocol v2's training runs (protocol/v2/PROTOCOL.md, section 5), in section 11's order of work; (1) is "
        "addendum.tsv. Written by scripts/v2_runs.py. One run per line: its name, a tab, and the module of the package "
        "with its arguments; slurm/runs.sbatch runs them. --checkpointing and --budget change memory use only."
    )
    for title, rows in blocks:
        out += ["#", *wrapped(title), *rows]
    return out


def addendum() -> list[str]:
    out = wrapped(
        "Protocol v2's addendum passes (protocol/v2/PROTOCOL.md, section 9), before any training run. Written by "
        "scripts/v2_runs.py. Per setting: <setting>_start, a run with no update, not a training run (its update-0 "
        "evaluation on the development probe gives the pass bar, `predict bar`, and the starting accuracy; its test "
        "evaluation, the test quote F1 at update 0); <setting>_samples_<i>of<n>, the candidates' log-probabilities and "
        "16 sampled replies; <setting>_frozen, the frozen copy's score of every candidate with the setting's own "
        "model, among the model-free summaries (`predict add-reward` with frozen_L<L>.json). Then, on a GPU, one "
        "`predict model --rewards <slate> --extra frozen=evidence.predict:frozen_copy:<model>` per setting (on hotel "
        "with --extra-items 50) gives the starting model's methods for every reward, the frozen copy's included "
        "(protocol section 9; `predict count` stops if agreement lacks a counted reward)."
    )
    for setting in [*COUNTED, HOTEL[0]]:
        task, model = setting
        n = SHARDS[setting]
        out.append(
            f"{name(setting, 'start')}\ttrain --model {model} --task {task} --arm codes --seed 1 --steps 0 "
            f"--eval-n 1000 --final test --save-replies {MEMORY}"
        )
        out += [
            f"{name(setting, f'samples_{i}of{n}')}\tcurve --model {model} --task {task} --split dev --items probe "
            f"--L {L[task]} --samples 16 --shard {i} --shards {n}"
            for i in range(n)
        ]
        out.append(
            f"{name(setting, 'frozen')}\tcurve --uniform --task {task} --split dev --items "
            f"{FROZEN_ITEMS.get(setting, 'probe')} --L {L[task]} --caps {L[task]} "
            f"--extra frozen=evidence.predict:frozen_copy:{model}"
        )
    task, model = SHOULD[0]
    out += [
        "# Should (only if the should list runs): CodiEsp with Llama-3.1-8B-Instruct's pass bar.",
        f"{name(SHOULD[0], 'start')}\ttrain --model {model} --task {task} --arm codes --seed 1 --steps 0 --eval-n 1000 "
        f"--final test --save-replies {MEMORY}",
    ]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if a file is not what this script writes")
    ap.add_argument("--out", type=Path, default=OUT, help="the folder (default protocol/v2)")
    a = ap.parse_args(argv)
    bad = []
    for file, lines in {"runs.tsv": runs(), "addendum.tsv": addendum()}.items():
        text = "\n".join(lines) + "\n"
        path = a.out / file
        if a.check:
            if not path.exists() or path.read_text() != text:
                bad.append(file)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        print(f"{file}: {sum(1 for x in lines if not x.startswith('#'))} runs")
    if bad:
        sys.exit(f"not what scripts/v2_runs.py writes: {', '.join(bad)}")


if __name__ == "__main__":
    main()
