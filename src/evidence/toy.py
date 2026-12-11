"""The idea in miniature, on the CPU in a few minutes: a policy that picks one word of a note to quote, trained from
nothing with REINFORCE on each arm's score of that word.

    python -m evidence.toy --seed 0 --check
    python -m evidence.toy --seed 0 --task movies

For a label c and a word w of the note, the policy's logit is a learned number t[c, w], 0 at the start. On each training
item whose answer is yes, it draws k of the note's words, scores each with the arm's q (plant and permuted: the soft F1
against the peak of their weights; human: the character F1 against the human evidence; none: nothing), and takes one
REINFORCE step with the mean score of the k draws as the baseline. On the development notes it quotes its most likely
word (the first in the note on a tie), and the score is the evidence F1 of that quote.

Its verdict is taken to be right, so the arms differ only in what tells the policy which word to quote. --check exits
with an error unless plant beats both permuted and none by at least 0.05 on the development notes.
"""

from __future__ import annotations

import argparse
import collections
import math
import random
from statistics import mean

from evidence import tasks
from evidence.items import Item, items
from evidence.plant import WORD, norm, peak_f1
from evidence.score import char_f1

ARMS = ("none", "permuted", "plant", "human")


def candidates(text: str) -> tuple[list[str], list[str]]:
    """The note's word types in order of first appearance, and the text of each at that first appearance."""
    types, surface = [], []
    seen = set()
    for m in WORD.finditer(text):
        w = norm(m.group())
        if w not in seen:
            seen.add(w)
            types.append(w)
            surface.append(m.group())
    return types, surface


def train(
    arm: str, seed: int, epochs: int = 3, k: int = 8, lr: float = 2.0, task: str = tasks.DEFAULT
) -> dict[str, dict[str, float]]:
    source = tasks.get(task)
    notes = source.load("train")
    gain = source.statistic() if arm == "plant" else source.statistic(permute=seed) if arm == "permuted" else None
    pool = [x for x in items("train", task=task) if x.gold]
    weights = {(x.note.id, x.label): gain.weights(x.note, x.label, leave_out=True) for x in pool} if gain else {}
    words = {n.id: candidates(n.text) for n in notes}
    t: dict[str, dict[str, float]] = collections.defaultdict(dict)
    rng = random.Random(f"toy/{arm}/{seed}")
    for _ in range(epochs):
        rng.shuffle(pool)
        for x in pool:
            types, surface = words[x.note.id]
            row = t[x.label]
            logits = [row.get(w, 0.0) for w in types]
            top = max(logits)
            p = [math.exp(v - top) for v in logits]
            total = sum(p)
            p = [v / total for v in p]
            picks = rng.choices(range(len(types)), weights=p, k=k)
            scores = [score(arm, x, surface[i], weights.get((x.note.id, x.label))) for i in picks]
            base = mean(scores)
            if all(s == base for s in scores):
                continue
            step = [-lr * sum(s - base for s in scores) / k * q for q in p]  # the -p(w) part, for every word
            for i, s in zip(picks, scores, strict=True):
                step[i] += lr * (s - base) / k
            for w, d in zip(types, step, strict=True):
                if d:
                    row[w] = row.get(w, 0.0) + d
    return t


def score(arm: str, x: Item, quote: str, weights: dict[str, float] | None) -> float:
    if arm == "human":
        return char_f1([quote], x)
    if arm in ("plant", "permuted"):
        return peak_f1([quote], weights) if weights else 0.0
    return 0.0


def evaluate(t: dict[str, dict[str, float]], split: str = "dev", task: str = tasks.DEFAULT) -> float:
    """Evidence F1 of the policy's most likely word, over the split's items whose answer is yes."""
    out = []
    for x in items(split, task=task):
        if not x.gold:
            continue
        types, surface = candidates(x.note.text)
        row = t.get(x.label, {})
        best = max(range(len(types)), key=lambda i: (row.get(types[i], 0.0), -i))
        out.append(char_f1([surface[best]], x))
    return mean(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    ap.add_argument("--check", action="store_true", help="fail unless plant beats permuted and none by 0.05")
    a = ap.parse_args(argv)
    f1 = {arm: evaluate(train(arm, a.seed, task=a.task), task=a.task) for arm in ARMS}
    print(f"{a.task}: evidence F1 on the development notes after training, seed {a.seed}")
    for arm, v in f1.items():
        print(f"  {arm:9s} {v:.3f}")
    if a.check:
        good = f1["plant"] >= max(f1["permuted"], f1["none"]) + 0.05
        print("plant beats permuted and none by at least 0.05:", "yes" if good else "NO")
        return 0 if good else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
