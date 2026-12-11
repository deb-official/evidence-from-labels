"""The model before any training, as the reference for the trained ones.

    python -m evidence.untrained --model Qwen3-4B --out results/runs/untrained

Writes to the output folder:
    config.json               every setting, the versions and the device
    final_test.json           the summary of its evaluation on every test item, as a trained run's (train.evaluation)
    replies_test.jsonl.gz     its greedy replies: note id, label, gold, text
    started_test.jsonl.gz     its greedy quotes after the reply was begun as a yes: note id, label, text
    samples.jsonl.gz          K sampled replies to each of N training items that have their label: note id, label, texts
    done                      written last

The samples are drawn as in training (same prompt, temperature 1). They answer one question before any training:
among the replies to one item that pass the gate, does the label-only score rank them as the score against the human
mentions does? agreement() gives the answer, for the weights of the plant arm and for those of the permuted arm.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from evidence import __version__, code_id, tasks
from evidence.evaluate import read_lines, write_lines
from evidence.items import Item, items
from evidence.plant import Gain, peak_f1
from evidence.prompt import messages, parse
from evidence.score import char_f1, gate

PERMUTATIONS = (11, 12, 13, 14, 15)  # those of the permuted runs (protocol/runs.tsv)


def chosen(n: int, task: str = tasks.DEFAULT) -> list[Item]:
    """n training items that have their label, the same every time."""
    return random.Random("untrained").sample([x for x in items("train", task=task) if x.gold], n)


def ranks(v: Sequence[float]) -> np.ndarray:
    """Ranks, ties given their mean rank."""
    v = np.asarray(v, dtype=float)
    order = v.argsort(kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for value in np.unique(v):
        tied = v == value
        r[tied] = r[tied].mean()
    return r


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Spearman's rank correlation; None if either side is constant."""
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass(frozen=True)
class Agreement:
    items: int  # items with at least two passing replies whose human scores differ and whose weights exist
    plant: float  # mean Spearman, over those items, between the plant arm's score and the human score
    permuted: float  # the same for the permuted arm's weights, averaged over PERMUTATIONS
    best: float  # how often the plant arm's favourite reply scores at least the median human score


def agreement(folder: Path, task: str = tasks.DEFAULT) -> Agreement:
    """Read samples.jsonl.gz; within each item, compare peak_f1 under each arm's weights with char_f1."""
    notes = tasks.get(task).load("train")
    real = Gain(notes)
    shuffled = [Gain(notes, permute=s) for s in PERMUTATIONS]
    known = {(x.note.id, x.label): x for x in items("train", task=task) if x.gold}
    plant, permuted, best = [], [], []
    for note_id, label, texts in read_lines(folder / "samples.jsonl.gz"):
        x = known[note_id, label]
        passing = [r for r in map(parse, texts) if gate(r, x)]
        human = [char_f1(r.quotes, x) for r in passing]
        w = real.weights(x.note, x.label, leave_out=True)
        if len(passing) < 2 or len(set(human)) < 2 or w is None:
            continue
        q = [peak_f1(r.quotes, w) for r in passing]
        rho = spearman(q, human)
        plant.append(0.0 if rho is None else rho)  # a score that ranks nothing agrees with nothing
        top = max(range(len(q)), key=q.__getitem__)
        best.append(human[top] >= float(np.median(human)))
        rhos = []
        for g in shuffled:
            wp = g.weights(x.note, x.label, leave_out=True)
            r = spearman([peak_f1(p.quotes, wp) for p in passing], human) if wp else None
            rhos.append(0.0 if r is None else r)
        permuted.append(mean(rhos))
    if not plant:
        raise ValueError(f"no item in {folder} has two passing replies with different human scores")
    return Agreement(len(plant), mean(plant), mean(permuted), mean(best))


def main(argv: list[str] | None = None) -> None:
    import torch
    import transformers

    from evidence.lm import Policy
    from evidence.models import REVISIONS, resolve
    from evidence.train import SHOWN, evaluation, show

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from models.py, or a folder")
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    ap.add_argument("--seed", type=int, default=0, help="the sampling")
    ap.add_argument("--n", type=int, default=300, help="training items to sample replies to")
    ap.add_argument("--k", type=int, default=8, help="replies per item")
    ap.add_argument("--prompts", type=int, default=32, help="items per sampling batch, as in training")
    ap.add_argument("--max-new", type=int, default=128, help="most tokens in a reply")
    ap.add_argument("--eval-batch", type=int, default=128, help="prompts per batch in the evaluation (memory only)")
    ap.add_argument("--split", default="test", help="the split to evaluate in full")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true", help="a small random model, to test the code")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    policy = Policy.load(resolve(a.model), tiny=a.tiny)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "out"}
    cfg |= {
        "code": code_id(),
        "revision": REVISIONS.get(a.model, (None, None))[1],
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else policy.device.type,
        "versions": {
            "evidence": __version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")

    start = time.time()
    generator = torch.Generator(device=policy.device).manual_seed(a.seed)
    xs, rows = chosen(a.n, a.task), []
    for i in range(0, len(xs), a.prompts):
        batch = xs[i : i + a.prompts]
        replies = policy.sample([policy.render(messages(x)) for x in batch], a.max_new, n=a.k, generator=generator)
        rows += [[x.note.id, x.label, ts] for x, ts in zip(batch, replies.texts, strict=True)]
    write_lines(a.out / "samples.jsonl.gz", rows)
    print(f"sampled {a.k} replies to {len(xs)} training items in {time.time() - start:.0f} s", flush=True)

    start = time.time()
    xs = list(items(a.split, task=a.task))
    summ, texts, begun = evaluation(policy, xs, Gain(tasks.get(a.task).load("train")), a.max_new, a.eval_batch)
    rec = {"split": a.split, **summ, "seconds": round(time.time() - start, 1)}
    (a.out / f"final_{a.split}.json").write_text(json.dumps(rec, indent=1) + "\n")
    rows = ([x.note.id, x.label, x.gold, t] for x, t in zip(xs, texts, strict=True))
    write_lines(a.out / f"replies_{a.split}.jsonl.gz", rows)
    gold = [x for x in xs if x.gold]
    write_lines(
        a.out / f"started_{a.split}.jsonl.gz", ([x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True))
    )
    print(f"{a.split}: " + " ".join(f"{k.replace('_f1', ' F1')} {show(rec[k])}" for k in SHOWN), flush=True)
    (a.out / "done").write_text("")


if __name__ == "__main__":
    main()
