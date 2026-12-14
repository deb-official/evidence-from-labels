"""The example note (exploratory; CodiEsp with Qwen3-4B): the rule that picks it, fixed here before it is drawn, and
what each of two rewards quotes on it before and after training.

    python scripts/example_note.py --preferred FILE.json.gz --runs RUN RUN --out FILE.json

The note is the first of the development probe's examples (curve.chosen, in the order drawn) whose shortest marked
mention is 2 to 4 words and on which each run's reward has a preference. One-word marks are left out: brevity's
preferred quotes, every one-word quote, would then hold the mark itself, and its strip would hide how far those quotes
fall on average. A reward without a preference pays every candidate the same, so it has no quotes that it pays most:
the exact-match reward has none where no candidate matches a mark exactly. The output says how many examples before the
note had the length but not the preferences. The script also gives the share of the
probe's examples, and of all the validation split's marked examples whose answer is yes, by their shortest mention: 1,
2 to 4, and 5 or more words.

For each run (one per reward; the figure uses each reward's lowest seed that saved replies at update 150): the
starting model's quote (the run's greedy reply at update 0, begun as a yes, as share.py reads replies), the reward's
preferred quotes on the note (pool preferred's file: the candidates within curve.TIE of the reward's best), and the
trained quote (update 150), each with the reward's pay (curve.Rewards; for a reply, that of its one quote) and its
quality (character F1 against the human marks: the human reward). The preferred quotes are given in full when there
are at most SHOWN, else by their number, their mean quality, and the best and the worst by quality. The runs must
agree on the starting model's reply.

The output holds the note's text and quotes from it: CodiEsp is CC BY 4.0 (tasks/codiesp.py), so whoever shows them
credits the corpus.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from evidence import code_id, curve, plant
from evidence.evaluate import read_lines
from evidence.items import items
from evidence.prompt import STARTED, parse
from evidence.share import preferred_texts, reward_of

TASK = "codiesp"
SHORTEST = (2, 4)  # the note's shortest marked mention, in words
SHOWN = 6  # preferred quotes given in full up to this many
STEPS = (0, 150)


def shortest(x) -> int:
    """An example's shortest marked mention, in words (a mention may have several spans)."""
    return min(sum(len(plant.words(x.note.text[a:b])) for a, b in m) for m in x.mentions)


def shares(xs) -> dict[str, float]:
    """Of the examples, the share by their shortest marked mention."""
    sizes = Counter(shortest(x) for x in xs)
    n = sum(sizes.values())
    return {
        "examples": n,
        "1": sizes[1] / n,
        "2-4": sum(sizes[k] for k in (2, 3, 4)) / n,
        "5+": sum(v for k, v in sizes.items() if k >= 5) / n,
    }


def pick(probe, prefers: dict[str, dict]) -> tuple:
    """The note by the rule (module docstring), and how many examples before it had the length but not the
    preferences. prefers: per reward, the examples where it has a preference (share.preferred_texts)."""
    sized = [x for x in probe if SHORTEST[0] <= shortest(x) <= SHORTEST[1]]
    both = [x for x in sized if all((x.note.id, x.label) in t for t in prefers.values())]
    if not both:
        raise SystemExit("no example of the probe meets the rule")
    return both[0], sized.index(both[0])


def reply(run: Path, step: int, key: tuple[str, str]) -> str:
    """The run's greedy reply to the example at an update, begun as a yes."""
    path = run / "evals" / f"step_{step:04d}.jsonl.gz"
    found = [text for kind, note, label, text in read_lines(path) if kind == "started" and (note, label) == key]
    if len(found) != 1:
        raise SystemExit(f"{path}: {len(found)} replies to {key}")
    return found[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preferred", type=Path, required=True, help="pool preferred's file for CodiEsp (L 24)")
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="one run folder per reward")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    pref = json.loads(gzip.decompress(a.preferred.read_bytes()))
    if pref["task"] != TASK:
        raise SystemExit(f"{a.preferred}: not {TASK}'s preferred quotes")
    probe = [x for x in curve.chosen("dev", "probe", TASK) if x.mentions]
    names = {run: reward_of(run, TASK) for run in a.runs}
    if len(set(names.values())) != len(names):
        raise SystemExit("give one run per reward")
    prefers = {name: preferred_texts(pref, name) for name in names.values()}
    note, skipped = pick(probe, prefers)
    key = (note.note.id, note.label)
    rewards = curve.Rewards(TASK, "dev")

    def scored(quotes: list[str], reward: str) -> list[dict]:
        got = rewards(note, quotes)
        return [
            {"quote": q, "pay": float(p), "quality": float(s)}
            for q, p, s in zip(quotes, got[reward][0], got["human"][0], strict=True)
        ]

    out = {
        "task": TASK,
        "code": code_id(),
        "rule": {"shortest_mention_words": list(SHORTEST), "shown": SHOWN},
        "share_probe": shares(probe),
        "share_dev": shares([x for x in items("dev", task=TASK) if x.gold and x.mentions]),
        "note": {
            "id": note.note.id,
            "label": note.label,
            "rank_in_probe": probe.index(note) + 1,
            "skipped_without_preferences": skipped,
            "shortest_mention_words": shortest(note),
            "text": note.note.text,
            "marks": [[list(span) for span in m] for m in note.mentions],
        },
        "rewards": {},
    }
    starts = set()
    for run, name in names.items():
        texts = sorted(prefers[name][key])
        quotes = {}
        for step in STEPS:
            text = reply(run, step, key)
            found = parse(STARTED + text).quotes
            quotes[str(step)] = {
                "reply": text,
                "quotes": [" ".join(q.split()) for q in found],
                "scored": scored([" ".join(found[0].split())], name)[0] if len(found) == 1 else None,
            }
        starts.add(quotes["0"]["reply"])
        best = scored(texts, name)
        by_quality = sorted(best, key=lambda q: (-q["quality"], q["quote"]))
        out["rewards"][name] = {
            "run": run.name,
            "preferred": {
                "count": len(best),
                "mean_quality": sum(q["quality"] for q in best) / len(best),
                "best": by_quality[0],
                "worst": by_quality[-1],
                "all": by_quality if len(best) <= SHOWN else None,
            },
            "updates": quotes,
        }
    if len(starts) != 1:
        raise SystemExit("the runs disagree on the starting model's reply to the note")
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.out}: the note {key[0]} ({key[1]}), {out['note']['rank_in_probe']} in the probe")


if __name__ == "__main__":
    main()
