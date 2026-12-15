#!/usr/bin/env python3
"""Writes protocol v3's run list (protocol/v3/PROTOCOL.md, sections 2 to 4): its template filled from the predictions.

    python scripts/v3_runs.py           write protocol/v3/runs.tsv from the predictions
                                        (protocol/v3/predictions/family_a.json, sgd_rate.json; noise_scale.json
                                        must exist too)
    python scripts/v3_runs.py --check   fail if runs.tsv is not the template filled from those predictions

It writes the replication settings' lists too (template_second(), PROTOCOL.md section 4b): runs_hatexplain.tsv from
predictions/hatexplain/ and runs_llama.tsv from predictions/llama/.

The template (template()) names every run, its values in braces: {k_1} to {k_4}, family A's levels; {L}, the
setting's L; {k_m}, the matched-exposure level;
{sgd_lr}, family B's one SGD rate. A run that needs a value the predictions leave empty is not made; a
--shadow that needs one is dropped from its run. The predictions and runs.tsv are made before v3's lock, which names
both. One run per line: its name, a tab, and the module of the package with its arguments (slurm/runs.sbatch).
(Standard library only.)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "protocol" / "v3"
PLACE = re.compile(r"\{([A-Za-z0-9_]+)\}")

SETTING = "--model Qwen3-4B --task toxicspans"
REPLICATIONS = {  # section 4b's settings: (its arguments, its runs' name prefix, whether it runs the dither);
    # predictions in predictions/<name>
    "hatexplain": ("--model Qwen3-4B --task hatexplain", "v3hx", True),  # a second dataset (round 9)
    "llama": ("--model Llama-3.1-8B-Instruct --task toxicspans", "v3ll", False),  # a second model (round 10)
}
MEMORY = "--sample-rows 256 --checkpointing --budget 32000"  # memory use only, but that a batch of more than 256
# replies is sampled in parts: other draws of the same law; a smaller batch is one part, as without the option
L = 24  # the setting's L (v2's predictions for toxicspans-Qwen3-4B)


def grid(steps: int, thin: int | None = None) -> str:
    """Section 2's evaluations: 0, every 2 to 30, every 5 to 50, every 10 to 150, every 25 to the end (every 100 after
    `thin`, for the long linear-rule arm)."""
    late = (
        range(175, steps + 1, 25) if thin is None else [*range(175, thin + 1, 25), *range(thin + 100, steps + 1, 100)]
    )
    at = [*range(0, 31, 2), *range(35, 51, 5), *range(60, 151, 10), *late]
    return ",".join(str(s) for s in at if s <= steps)


SAVE_AT = " --save-at 16,32,64,128,192"  # R0's N cells: the replay against training (round 7), and past it (12)
SHADOW = " ".join(f"--shadow topk:{{k_{j}}},{{L}}" for j in (1, 2, 3, 4))


def run(
    name: str,
    arm: str,
    seed: int,
    steps: int = 450,
    extra: str = "",
    lr: str = "5e-5",
    thin: int | None = None,
    setting: str = SETTING,
) -> str:
    args = (
        f"train {setting} {arm} --seed {seed} --steps {steps} --lr {lr} --eval-at {grid(steps, thin)} --eval-n 1000"
        f" --eval-begun --save-replies {SHADOW} {MEMORY}{extra}"
    )
    return f"{name}\t{args}"


def template() -> str:
    lines = [
        "# Protocol v3's training runs (protocol/v3/PROTOCOL.md), in its order of work. Written by scripts/v3_runs.py.",
        "# A template: its braces are filled from the predictions into protocol/v3/runs.tsv before the lock.",
    ]
    topk = "--arm topk --top-k {k} --top-words {L}"
    for seed in range(1, 6):  # family A and V, seed-major
        lines.append(run(f"v3_v_s{seed}", "--arm codes", seed))
        for j in (1, 2, 3, 4):
            arm = topk.replace("{k}", f"{{k_{j}}}")
            lines.append(run(f"v3_a_k{j}_s{seed}", arm, seed, extra=SAVE_AT if j == 3 else ""))
    k3 = topk.replace("{k}", "{k_3}")
    for seed in range(1, 6):  # family B under AdamW at k_3: G at 256 replies per update, and N = 64 at G = 8
        for g, items in ((2, 128), (16, 16)):  # G = 4 cut after novelty round 4, for the rate cross
            lines.append(run(f"v3_b_g{g}_s{seed}", f"{k3} --k {g} --prompts {items}", seed))
        lines.append(run(f"v3_b_n64_s{seed}", f"{k3} --k 8 --prompts 8", seed, extra=SAVE_AT))
    for seed in range(1, 4):  # N = 1024 at G = 8 (128 items per update): 3 seeds, 250 updates
        lines.append(run(f"v3_b_n1024_s{seed}", f"{k3} --k 8 --prompts 128", seed, steps=250, extra=SAVE_AT))
    sgd = f"{k3} --optimizer sgd --clip 0"
    for seed in range(1, 6):  # family B under plain SGD, unclipped, at one rate for every arm (sgd_rate.json)
        if seed <= 3:
            for g, items in ((2, 128), (16, 16)):
                lines.append(run(f"v3_b_sgd_g{g}_s{seed}", f"{sgd} --k {g} --prompts {items}", seed, lr="{sgd_lr}"))
        # the N call's SGD leg: 5 seeds at N = 64 and its base (round 5), and N = 1024 (3 seeds, 250 updates)
        lines.append(run(f"v3_b_sgd_g8_s{seed}", f"{sgd} --k 8 --prompts 32", seed, lr="{sgd_lr}", extra=SAVE_AT))
        lines.append(run(f"v3_b_sgd_n64_s{seed}", f"{sgd} --k 8 --prompts 8", seed, lr="{sgd_lr}", extra=SAVE_AT))
        if seed <= 3:
            arm = f"{sgd} --k 8 --prompts 128"
            lines.append(run(f"v3_b_sgd_n1024_s{seed}", arm, seed, steps=250, lr="{sgd_lr}", extra=SAVE_AT))
    for seed in range(1, 4):  # the linear rule under SGD (round 6): N = 64 at a quarter of the rate, 1800 updates
        arm = f"{sgd} --k 8 --prompts 8"
        lines.append(run(f"v3_b_sgd_n64_quarter_s{seed}", arm, seed, steps=1800, lr="{sgd_lr_quarter}", thin=450))
    km = topk.replace("{k}", "{k_m}")
    for seed in range(1, 4):  # the matched-exposure cells: k_m at N = 256, whose pairs are the N = 64 cells at k_3
        lines.append(run(f"v3_b_m_s{seed}", f"{km} --k 8 --prompts 32", seed))
        arm = f"{km} --k 8 --prompts 32 --optimizer sgd --clip 0"
        lines.append(run(f"v3_b_sgd_m_s{seed}", arm, seed, lr="{sgd_lr}"))
    for seed in range(1, 6):  # round 12: rarity under SGD, the rarest and the least rare level (its k_3 is b_sgd_g8);
        # the rarest runs 900 updates, the time a wait in proportion to 1/p would need most
        for j, steps in ((1, 900), (4, 450)):
            arm = f"{topk.replace('{k}', f'{{k_{j}}}')} --k 8 --prompts 32 --optimizer sgd --clip 0"
            thin = 450 if steps > 450 else None
            lines.append(run(f"v3_b_sgd_k{j}_s{seed}", arm, seed, steps=steps, lr="{sgd_lr}", thin=thin, extra=SAVE_AT))
    for seed in range(1, 4):  # the rate cross under AdamW at k_3: half the rate (twice cut, round 5); N = 64 at half
        lines.append(run(f"v3_b_lr_half_s{seed}", f"{k3} --k 8 --prompts 32", seed, lr="2.5e-5"))
        lines.append(run(f"v3_b_n64_half_s{seed}", f"{k3} --k 8 --prompts 8", seed, steps=900, lr="2.5e-5"))
    for seed in range(1, 6):  # the dither test (round 8): N = 256 at k_3, each advantage zeroed with chance .75,
        # else times 4 (velocity.DITHER)
        lines.append(run(f"v3_b_dither_s{seed}", f"{k3} --k 8 --prompts 32 --dither 0.75", seed))
        arm = f"{sgd} --k 8 --prompts 32 --dither 0.75"
        lines.append(run(f"v3_b_sgd_dither_s{seed}", arm, seed, lr="{sgd_lr}"))
    for seed in range(1, 6):  # round 9: the ReDit contrast under both optimizers (SGD to 5 seeds, round 10; the
        # second dither level, z = .5, dropped in round 10 for the replications' seeds)
        lines.append(run(f"v3_b_redit_s{seed}", f"{k3} --k 8 --prompts 32 --reward-noise 0.05", seed))
        arm = f"{sgd} --k 8 --prompts 32 --reward-noise 0.05"
        lines.append(run(f"v3_b_sgd_redit_s{seed}", arm, seed, lr="{sgd_lr}"))
    k4 = topk.replace("{k}", "{k_4}")
    for seed in range(1, 4):  # round 10: ReDit's lever at the least rare level, k_4 (its base: family A's k_4 cell)
        lines.append(run(f"v3_b_redit_k4_s{seed}", f"{k4} --k 8 --prompts 32 --reward-noise 0.05", seed))
    clipped = f"{k3} --optimizer sgd --clip {{sgd_clip}}"
    for seed in range(1, 4):  # SGD with a clip that binds (round 8): N = 64 and 256, at the clip's rate
        for items in (8, 32):
            lines.append(
                run(f"v3_b_sgd_clip_x{items}_s{seed}", f"{clipped} --k 8 --prompts {items}", seed, lr="{sgd_lr_clip}")
            )
    # Families C and D and O4 are not run (cut after novelty round 3: descriptive, off the lead; PROTOCOL.md).
    return "\n".join(lines) + "\n"


def template_second(name: str = "hatexplain") -> str:
    """A replication setting's runs (section 4b; REPLICATIONS): the N call under both optimizers at its own k_3, N = 64
    and 256 at G = 8 with 5 seeds and 450 updates, N = 1024 with 3 seeds and 250 (round 10), SGD's matched pair at 3
    seeds, and AdamW's dither at 3 where the setting runs it (round 10); named with the setting's prefix, their cells
    as the first setting's, so that tally.v3 (--setting name) reads them with that setting's predictions."""
    setting, prefix, dither = REPLICATIONS[name]
    lines = [
        f"# Protocol v3's replication setting {name} (PROTOCOL.md section 4b). Written by scripts/v3_runs.py.",
        f"# A template: its braces are filled from predictions/{name}/ into protocol/v3/runs_{name}.tsv.",
    ]
    k3 = "--arm topk --top-k {k_3} --top-words {L}"
    sgd = f"{k3} --optimizer sgd --clip 0"
    km = "--arm topk --top-k {k_m} --top-words {L} --optimizer sgd --clip 0"
    for seed in range(1, 6):  # round 10: the four N cells at 5 seeds, the rest at 3
        lines.append(run(f"{prefix}_a_k3_s{seed}", k3, seed, extra=SAVE_AT, setting=setting))
        lines.append(run(f"{prefix}_b_n64_s{seed}", f"{k3} --k 8 --prompts 8", seed, extra=SAVE_AT, setting=setting))
        arm = f"{sgd} --k 8 --prompts 32"
        lines.append(run(f"{prefix}_b_sgd_g8_s{seed}", arm, seed, lr="{sgd_lr}", extra=SAVE_AT, setting=setting))
        arm = f"{sgd} --k 8 --prompts 8"
        lines.append(run(f"{prefix}_b_sgd_n64_s{seed}", arm, seed, lr="{sgd_lr}", extra=SAVE_AT, setting=setting))
        if seed > 3:
            continue
        lines.append(run(f"{prefix}_b_sgd_m_s{seed}", f"{km} --k 8 --prompts 32", seed, lr="{sgd_lr}", setting=setting))
        arm = f"{k3} --k 8 --prompts 128"  # round 10: N = 1024 under both optimizers, 250 updates
        lines.append(run(f"{prefix}_b_n1024_s{seed}", arm, seed, steps=250, extra=SAVE_AT, setting=setting))
        arm = f"{sgd} --k 8 --prompts 128"
        lines.append(
            run(f"{prefix}_b_sgd_n1024_s{seed}", arm, seed, steps=250, lr="{sgd_lr}", extra=SAVE_AT, setting=setting)
        )
        if dither:  # round 10: AdamW's dither on the second dataset
            lines.append(
                run(f"{prefix}_b_dither_s{seed}", f"{k3} --k 8 --prompts 32 --dither 0.75", seed, setting=setting)
            )
    return "\n".join(lines) + "\n"


def values(folder: Path, sub: str = "") -> dict[str, object] | None:
    """The placeholders' values from the predictions (family_a.json, sgd_rate.json) in folder/predictions/sub; None if
    one is missing, or if noise_scale.json (AdamW's N curve, which fills nothing but is made before the lock) is."""
    where = folder / "predictions" / sub
    fa, rate, noise = (where / f for f in ("family_a.json", "sgd_rate.json", "noise_scale.json"))
    if not (fa.exists() and rate.exists() and noise.exists()):
        return None
    a = json.loads(fa.read_text())
    out: dict[str, object] = {"L": a["L"], **{f"k_{j + 1}": k for j, k in enumerate(a["levels"])}}
    out["k_m"] = a.get("k_match")  # the matched-exposure level
    out["sgd_lr"] = f"{json.loads(rate.read_text())['rate']:.6g}"
    out["sgd_lr_quarter"] = f"{json.loads(rate.read_text())['rate'] / 4:.6g}"  # the linear-rule arm (round 6)
    got = json.loads(rate.read_text())
    out["sgd_clip"] = f"{got['clip']:.6g}" if got.get("clip") else None  # the binding-clip arm (round 8)
    out["sgd_lr_clip"] = f"{got['clip_rate']:.6g}" if got.get("clip_rate") else None
    return out


def resolve(text: str, vals: dict[str, object]) -> list[tuple[str, str]]:
    """The template's runs with the braces filled: a run that needs an empty value is left out, and a --shadow that
    needs one is dropped from its run."""
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, args = line.split("\t")
        words = args.split()
        kept = []
        i = 0
        while i < len(words):
            w = words[i]
            if w == "--shadow" and i + 1 < len(words):
                v = words[i + 1]
                if all(vals.get(p) is not None for p in PLACE.findall(v)):
                    kept += [w, v]
                i += 2
                continue
            kept.append(w)
            i += 1
        filled = " ".join(kept)
        if any(vals.get(p) is None for p in PLACE.findall(filled)):
            continue
        out.append((name, PLACE.sub(lambda m: str(vals[m.group(1)]), filled)))
    return out


def resolved_text(folder: Path, second: str | bool = False) -> str | None:
    """runs.tsv (or, second, a replication setting's list; True means hatexplain) as this script writes it from the
    predictions in folder; None if a predictions file is missing."""
    second = "hatexplain" if second is True else second
    vals = values(folder, second or "")
    if vals is None:
        return None
    rows = resolve(template_second(second) if second else template(), vals)
    where = f"predictions/{second}/" if second else "predictions/"
    head = f"# Protocol v3's training runs, the template of scripts/v3_runs.py filled from {where}.\n"
    return head + "".join(f"{n}\t{a}\n" for n, a in rows)


LISTS = {"runs.tsv": False, **{f"runs_{n}.tsv": n for n in REPLICATIONS}}  # each run list and its setting


def main(argv: list[str]) -> int:
    texts = {name: resolved_text(OUT, second) for name, second in LISTS.items()}
    if missing := [n for n, t in texts.items() if t is None]:
        raise SystemExit(f"the predictions are not complete (family_a, sgd_rate and noise_scale) for {missing}")
    if argv == ["--check"]:
        bad = [n for n, t in texts.items() if not ((OUT / n).exists() and (OUT / n).read_text() == t)]
        print(f"{', '.join(bad)} not what v3_runs.py writes" if bad else "the run lists are the templates filled")
        return int(bool(bad))
    if argv:
        raise SystemExit(__doc__)
    for name, text in texts.items():
        (OUT / name).write_text(text)
        print(f"{len(text.splitlines()) - 1} runs in protocol/v3/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
