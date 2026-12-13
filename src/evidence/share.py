"""The share (exploratory: protocol v2 does not fix it): on a task's development probe, of the examples where a reward
has a preference, the share whose greedy quote is one passage among the reward's preferred quotes.

    python -m evidence.share --preferred FILE.json.gz --runs RUN [RUN ...] [--steps 0,150] [--reward NAME] --out FILE

The preferred quotes are those of pool.preferred's file: the example's candidates (curve.candidates, runs of 1 to L
words) within curve.TIE of the reward's best; the reward has a preference on an example when they are not every
candidate. A run's replies are the "started" rows of its evaluation at an update (train.py --save-replies), as
predict.started_values reads them: the greedy reply to an example whose answer is yes, begun as a yes. A reply counts
when it holds exactly one quote and that quote, its spaces collapsed, is the text of a preferred candidate (the same
text may occur at several places in a document; any of them counts). The reward is the run's own (predict.reward_of,
from its config.json), unless --reward names one for every run. Every run must be on the preferred sets' task, and
every update asked for must be in every run's evaluations.

Written, per reward: its examples with a preference; per update, each run's examples with a preference and a reply,
those that count and their share, and the share over the runs together (their examples pooled); with the preferred
sets' SHA-256 (of their JSON, as pool select records it) and this code's id.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from evidence import code_id, curve, predict
from evidence.evaluate import read_lines
from evidence.prompt import STARTED, parse

Key = tuple[str, str]  # note id, label


def preferred_texts(pref: dict, reward: str) -> dict[Key, frozenset[str]]:
    """Per example where the reward has a preference, the texts of its preferred candidates. Stops unless every example
    of the file is one of the task's development probe with as many candidates as the file says."""
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", pref["task"])}
    out = {}
    for row in pref["rows"]:
        key = (row["note"], row["label"])
        got = row["rewards"].get(reward)
        if got is None or "best" not in got:
            raise ValueError(f"the preferred sets have no set for {reward}")
        if key not in xs:
            raise ValueError(f"{key[0]}, {key[1]}: not an example of {pref['task']}'s development probe")
        quotes = [q for _, _, q in curve.candidates(xs[key].note.text, pref["L"])]
        if len(quotes) != row["n"]:
            raise ValueError(f"{key[0]}, {key[1]}: {len(quotes)} candidates, {row['n']} in the preferred sets' file")
        if got["best"] is not None:
            out[key] = frozenset(quotes[i] for i in got["best"])
    return out


def one_quote(text: str) -> str | None:
    """The reply's quote, its spaces collapsed, when it holds exactly one."""
    quotes = parse(STARTED + text).quotes
    return " ".join(quotes[0].split()) if len(quotes) == 1 else None


def run_share(texts: dict[Key, frozenset[str]], run: Path, step: int) -> dict:
    """One run's share at an update (module docstring)."""
    path = run / "evals" / f"step_{step:04d}.jsonl.gz"
    if not path.exists():
        raise ValueError(f"{run}: no saved replies at update {step} ({path.name})")
    replies = {(note, label): text for kind, note, label, text in read_lines(path) if kind == "started"}
    keys = [k for k in texts if k in replies]
    hits = sum(one_quote(replies[k]) in texts[k] for k in keys)
    return {"examples": len(keys), "count": hits, "share": hits / len(keys) if keys else None}


def reward_of(run: Path, task: str) -> str:
    """A run's reward, as the predictions name it; stops unless the run is on the task."""
    config = json.loads((run / "config.json").read_text())
    if config.get("task", "codiesp") != task:  # the first runs' configs have no task: CodiEsp
        raise ValueError(f"{run}: a run on {config.get('task')}, not {task}")
    return predict.reward_of(argparse.Namespace(arm=config["arm"], corrupt=config.get("corrupt")))


def shares(pref: dict, runs: Sequence[Path], steps: Sequence[int], reward: str | None = None) -> dict:
    """Per reward of the runs, its share at each update (module docstring)."""
    by_reward: dict[str, list[Path]] = {}
    for run in runs:
        by_reward.setdefault(reward or reward_of(run, pref["task"]), []).append(run)
    out = {}
    for name, mine in sorted(by_reward.items()):
        texts = preferred_texts(pref, name)
        at = {}
        for step in steps:
            each = {run.name: run_share(texts, run, step) for run in mine}
            n, k = sum(v["examples"] for v in each.values()), sum(v["count"] for v in each.values())
            at[str(step)] = {"runs": each, "examples": n, "count": k, "share": k / n if n else None}
        out[name] = {"examples_with_a_preference": len(texts), "of": len(pref["rows"]), "updates": at}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preferred", type=Path, required=True, help="pool preferred's file")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--steps", default="0,150", help="the updates, comma-separated")
    ap.add_argument("--reward", help="the reward of every run, instead of each run's own")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    raw = gzip.decompress(a.preferred.read_bytes())
    pref = json.loads(raw)
    steps = [int(s) for s in a.steps.split(",")]
    try:
        got = shares(pref, a.runs, steps, a.reward)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    record = {
        "task": pref["task"],
        "L": pref["L"],
        "preferred": {"file": a.preferred.name, "sha256_json": hashlib.sha256(raw).hexdigest(), "code": pref["code"]},
        "code": code_id(),
        "rewards": got,
    }
    a.out.write_text(json.dumps(record, indent=1) + "\n")
    for name, v in got.items():
        line = ", ".join(f"update {s} {u['share']:.3f}" for s, u in v["updates"].items() if u["share"] is not None)
        print(f"{name}: {v['examples_with_a_preference']} of {v['of']} examples with a preference; {line}")


if __name__ == "__main__":
    main()
