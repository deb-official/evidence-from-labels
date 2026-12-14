#!/usr/bin/env python3
"""Writes protocol v3's run list (protocol/v3/PROTOCOL.md, sections 2 to 8) as a template, and fills it.

    python scripts/v3_runs.py              write protocol/v3/runs.tsv, the template
    python scripts/v3_runs.py --check      fail if the template is not what this script writes
    python scripts/v3_runs.py --resolve    write protocol/v3/runs_resolved.tsv from the template and the predictions
                                           commit (protocol/v3/predictions/family_a.json, family_c.json, family_d.json)

The template names every run the protocol can make. Its arguments hold placeholders in braces, which the predictions
commit fills (resolved): {k_1} to {k_4}, family A's levels; {R1}, {R2}, {S1}, {S2}, family C's levels; {mix}, family
D's brevity weight; {L}, the setting's L. A run whose arguments need a placeholder that the predictions leave empty
(S1 and S2 when C1 is no test) is not made; a --shadow whose value needs one is dropped from its run. slurm/runs.sbatch
runs the resolved list; scripts/ci/check_lock.py checks that it is the template filled from the committed predictions.
One run per line: its name, a tab, and the module of the package with its arguments. (Standard library only.)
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
MEMORY = "--checkpointing --budget 32000"  # memory use only
L = 24  # the setting's L (v2's predictions for toxicspans-Qwen3-4B)


def grid(steps: int) -> str:
    """Section 2's evaluations: 0, every 5 to 50, every 10 to 150, every 25 to the end."""
    at = [*range(0, 51, 5), *range(60, 151, 10), *range(175, 451, 25)]
    return ",".join(str(s) for s in at if s <= steps)


SHADOW = " ".join(
    [f"--shadow topk:{{k_{j}}},{{L}}" for j in (1, 2, 3, 4)]
    + [f"--shadow trap:{{{w}}},1" for w in ("R1", "R2", "S1", "S2")]
    + ["--shadow mixw:{mix}"]
)


def run(name: str, arm: str, seed: int, steps: int = 450, extra: str = "") -> str:
    args = (
        f"train {SETTING} {arm} --seed {seed} --steps {steps} --lr 5e-5 --eval-at {grid(steps)} --eval-n 1000"
        f" --eval-begun --save-replies {SHADOW} {MEMORY}{extra}"
    )
    return f"{name}\t{args}"


def template() -> str:
    lines = [
        "# Protocol v3's training runs (protocol/v3/PROTOCOL.md), in its order of work. Written by scripts/v3_runs.py.",
        "# A template: the predictions commit fills the braces (scripts/v3_runs.py --resolve -> runs_resolved.tsv).",
    ]
    topk = "--arm topk --top-k {k} --top-words {L}"
    for seed in range(1, 6):  # family A and V, seed-major
        lines.append(run(f"v3_v_s{seed}", "--arm codes", seed))
        for j in (1, 2, 3, 4):
            lines.append(run(f"v3_a_k{j}_s{seed}", topk.replace("{k}", f"{{k_{j}}}"), seed))
    for seed in range(1, 6):  # family B at k_3: 256 replies per update in each arm
        for g, items in ((4, 64), (16, 16)):
            arm = topk.replace("{k}", "{k_3}") + f" --k {g} --prompts {items}"
            lines.append(run(f"v3_b_g{g}_s{seed}", arm, seed))
    for seed in range(1, 4):  # family C: the control, the levels, b = 4 at R2
        lines.append(run(f"v3_c_control_s{seed}", "--arm plant", seed))
        for w in ("R1", "R2", "S1", "S2"):
            lines.append(run(f"v3_c_{w.lower()}_s{seed}", f"--arm trap --trap-words {{{w}}} --trap-bonus 1", seed))
        lines.append(run(f"v3_c_b4_s{seed}", "--arm trap --trap-words {R2} --trap-bonus 4", seed))
    for seed in range(1, 4):  # family D: the mixture, 300 updates (the label reward is C's control)
        lines.append(run(f"v3_d_mix_s{seed}", "--arm mixw --mix-share {mix}", seed, steps=300))
    o4 = {
        "answer": "--arm answer",
        "answer_verdict_loss": "--arm answer --loss-on verdict",
        "gate": "--arm gate",
        "random": "--arm random --random-rate 0.65",
    }
    for seed in range(1, 4):  # O4, 150 updates
        for name, arm in o4.items():
            lines.append(run(f"v3_o4_{name}_s{seed}", arm, seed, steps=150))
    return "\n".join(lines) + "\n"


def values(folder: Path) -> dict[str, object] | None:
    """The placeholders' values from the predictions commit; None if a predictions file is missing."""
    files = {f: folder / "predictions" / f"family_{f}.json" for f in "acd"}
    if not all(p.exists() for p in files.values()):
        return None
    a, c, d = (json.loads(files[f].read_text()) for f in "acd")
    out: dict[str, object] = {"L": a["L"], **{f"k_{j + 1}": k for j, k in enumerate(a["levels"])}}
    for w in ("R1", "R2", "S1", "S2"):
        out[w] = c["levels"].get(w)
    out["mix"] = d["share"]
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


def resolved_text(folder: Path) -> str | None:
    vals = values(folder)
    if vals is None:
        return None
    rows = resolve((folder / "runs.tsv").read_text(), vals)
    head = "# Protocol v3's runs, the template (runs.tsv) filled from predictions/ by scripts/v3_runs.py --resolve.\n"
    return head + "".join(f"{n}\t{a}\n" for n, a in rows)


def main(argv: list[str]) -> int:
    path = OUT / "runs.tsv"
    if argv == ["--check"]:
        ok = path.exists() and path.read_text() == template()
        print("runs.tsv is the template" if ok else "runs.tsv is not what scripts/v3_runs.py writes")
        return int(not ok)
    if argv == ["--resolve"]:
        text = resolved_text(OUT)
        if text is None:
            raise SystemExit("the predictions commit is not complete (family_a, family_c and family_d)")
        (OUT / "runs_resolved.tsv").write_text(text)
        print(f"{len(text.splitlines()) - 1} runs in protocol/v3/runs_resolved.tsv")
        return 0
    if argv:
        raise SystemExit(__doc__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template())
    print(f"{len(template().splitlines()) - 2} runs in the template")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
