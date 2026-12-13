"""Measures computed after the runs, from the quotes they saved. They decide nothing that a run does, so they are not
in the code id (evidence.DECIDES).

- char_precision_recall: the character precision and recall behind score.char_f1, for the mention and the occurrences
  that char_f1 takes, so that their F1 is char_f1.
- ceiling: the single-run ceiling of an item, the best char_f1 of one quote of 1 to L words that holds no quotation
  mark (curve.candidates): what a reply of one quote can reach at best.
- A run's outcome is its quote F1 over the split's items whose answer is yes and that have marks, as items are defined:
  the mean char_f1 of its greedy quotes begun as a yes. train.py's quote_f1 counts the yes items without marks too, at 0
  for every run (quote_f1_every_yes here). Precision, recall and the ceiling average over the same items as the outcome,
  and the quote F1 over the single-run ceiling is a ratio of means: the outcome over the mean ceiling.
- The yes items without marks, reported apart: how many there are, and the share of a run's replies to them that say
  yes. ToxicSpans leaves its posts without marks out of the items: train.py --final gives their numbers in the task's
  official measure (final_<split>.json's official), copied here.

    python -m evidence.measures --task hotel --split test --L 40 --runs RUN [RUN ...] --out FILE

reads each run's greedy quotes begun as a yes (started_<split>.jsonl.gz, written by train.py --final), and its replies
(replies_<split>.jsonl.gz) where there are yes items without marks, and writes, per run, these measures; and the
ceiling of each item with marks. A run's quote_f1_every_yes must equal the quote_f1 that its final_<split>.json
recorded.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from evidence import code_id, tasks
from evidence.curve import candidates
from evidence.data import SPLITS
from evidence.evaluate import read_lines
from evidence.items import Item, items, occurrences
from evidence.prompt import STARTED, parse
from evidence.score import char_f1

AGREE = 1e-9  # how close a run's quote F1 here must be to the one it recorded


def matched(quotes: Sequence[str], item: Item) -> tuple[int, int, int] | None:
    """The characters quoted and marked, quoted, and marked, for the mention that char_f1 finds best (the first, on a
    tie), each quote taken at the occurrence that char_f1 takes. None where char_f1 is 0 for want of quotes, of
    mentions, or of a quote in the note."""
    found = [occurrences(item.note.text, q) for q in quotes]
    if not item.mentions or not found or not all(found):
        return None
    best, out = -1.0, None
    for mention in item.mentions:
        gold = {c for start, end in mention for c in range(start, end)}
        got: set[int] = set()
        for spans in found:
            got |= max(({*range(s, e)} for s, e in spans), key=lambda x: len((x & gold) - got))
        both = len(got & gold)
        f1 = 2 * both / (len(got) + len(gold))
        if f1 > best:
            best, out = f1, (both, len(got), len(gold))
    return out


def char_precision_recall(quotes: Sequence[str], item: Item) -> tuple[float, float]:
    """The share of the quoted characters that are marked, and of the marked characters that are quoted, for the
    mention and the occurrences that char_f1 takes; (0, 0) where char_f1 is 0 for want of quotes, of mentions, or of a
    quote in the note."""
    m = matched(quotes, item)
    if m is None:
        return 0.0, 0.0
    both, got, gold = m
    return both / got, both / gold if gold else 0.0


def ceiling(item: Item, L: int) -> float:
    """The best char_f1 of a single quote of 1 to L words without a quotation mark; 0 for an item without marks."""
    if not item.mentions:
        return 0.0
    return max((char_f1([q], item) for _, _, q in candidates(item.note.text, L)), default=0.0)


def yes_items(split: str, task: str) -> list[Item]:
    """The split's items whose answer is yes, in order, with marks or without: the items of train.py's quote_f1
    (evaluate.summary)."""
    xs = [x for x in items(split, task=task) if x.gold]
    if len({(x.note.id, x.label) for x in xs}) != len(xs):
        raise ValueError(f"{task} {split}: two items share a note and a label")
    return xs


def run_measures(run: Path, split: str, task: str, xs: Sequence[Item], ceilings: Sequence[float] | None) -> dict:
    """A run's measures (module docstring). xs: the split's yes items (yes_items); ceilings: the ceiling of each of them
    that has marks, in order, or None for no ratio over the ceiling. The run must be on the task and have quoted on
    every yes item, and nothing else."""
    config = json.loads((run / "config.json").read_text())
    if config.get("task", "codiesp") != task:
        raise ValueError(f"{run}: a run on {config.get('task')}, not {task}")
    said = {(note, label): text for note, label, text in read_lines(run / f"started_{split}.jsonl.gz")}
    keys = [(x.note.id, x.label) for x in xs]
    if set(said) != set(keys):
        raise ValueError(f"{run}: its quotes are not those of the {len(keys)} yes items of {task} {split}")
    f1, precision, recall = [], [], []
    for x, k in zip(xs, keys, strict=True):
        quotes = parse(STARTED + said[k]).quotes
        f1.append(char_f1(quotes, x))
        p, r = char_precision_recall(quotes, x)
        precision.append(p)
        recall.append(r)
    kept = [i for i, x in enumerate(xs) if x.mentions]
    if ceilings is not None and len(kept) != len(ceilings):
        raise ValueError(f"{len(ceilings)} ceilings for {len(kept)} items with marks")
    outcome = mean(f1[i] for i in kept)
    out: dict = {
        "run": str(run),
        "quote_f1": outcome,
        "precision": mean(precision[i] for i in kept),
        "recall": mean(recall[i] for i in kept),
    }
    if ceilings is not None:
        out["over_ceiling"] = outcome / mean(ceilings)
    out["quote_f1_every_yes"] = mean(f1)
    bare = [k for x, k in zip(xs, keys, strict=True) if not x.mentions]
    if bare:
        replies = {(note, label): text for note, label, _, text in read_lines(run / f"replies_{split}.jsonl.gz")}
        out["unmarked"] = {"items": len(bare), "said_yes": mean(parse(replies[k]).verdict is True for k in bare)}
    final = run / f"final_{split}.json"
    if final.exists():
        recorded = json.loads(final.read_text())
        if recorded.get("quote_f1") is None or abs(recorded["quote_f1"] - out["quote_f1_every_yes"]) > AGREE:
            raise ValueError(
                f"{run}: quote F1 {out['quote_f1_every_yes']} here, {recorded.get('quote_f1')} in {final.name}"
            )
        if "official" in recorded:
            out["official"] = recorded["official"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=tasks.TASKS)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--L", type=int, required=True, help="the most words in a single quote (the task's cap)")
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="run folders (train.py --out) with --final SPLIT")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.L < 1:
        ap.error("a quote has at least one word")
    xs = yes_items(a.split, a.task)
    marked = [x for x in xs if x.mentions]
    if not marked:
        ap.error(f"{a.task} {a.split} has no item whose answer is yes and that has marks")
    ceilings = [ceiling(x, a.L) for x in marked]
    out = {
        "task": a.task,
        "split": a.split,
        "L": a.L,
        "code": code_id(),
        "items": len(marked),
        "unmarked": len(xs) - len(marked),
        "ceiling": mean(ceilings),
        "runs": [run_measures(r, a.split, a.task, xs, ceilings) for r in a.runs],
        "ceilings": [[x.note.id, x.label, c] for x, c in zip(marked, ceilings, strict=True)],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(
        f"{a.task} {a.split}: {len(marked)} yes items with marks ({out['unmarked']} without), single-run ceiling "
        f"(L {a.L}) {out['ceiling']:.4f}"
    )
    for r in out["runs"]:
        print(
            f"{r['run']}: quote F1 {r['quote_f1']:.4f}, precision {r['precision']:.4f}, recall {r['recall']:.4f}, "
            f"over the ceiling {r['over_ceiling']:.4f}"
        )


if __name__ == "__main__":
    main()
