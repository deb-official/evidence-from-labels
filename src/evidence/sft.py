"""Supervised fine-tuning on fixed target replies: a baseline for the reward arms, with the model, adapter, optimizer,
items and order of train.py.

    python -m evidence.sft --model Qwen3-4B --target best --seed 1 --out runs/sft_best

Each update takes the next --prompts training items in train.py's order for the seed, so a run sees the same prompts in
the same order as a GRPO run of the same seed and length, with one target reply to each in place of --k sampled ones.
The loss is the mean negative log-likelihood of the targets' tokens, end token included, over all of them in the batch;
the adapter, AdamW and the clipping of the gradient are train.py's.

Targets: `Verdict: no` for an item whose answer is no. For one whose answer is yes, `Verdict: yes` and the evidence:
    best   the quote that the label statistic likes best: of the runs of 1 to LONGEST words of the note (plant.WORD),
           the one with the highest peak F1 against the item's label-only weights, as the plant arm computes them; on a
           tie, the earliest, then the shortest
    gold   the first annotated mention, each of its pieces a quote
An item without such a quote (the statistic has no weights for it, or it has no mention) is taught its verdict line
alone. A quote is written with its white space as single spaces, and split at quotation marks, which a quote cannot
hold (prompt.QUOTE); either way it still occurs in the note.

Writes what train.py writes, with `sft-best` or `sft-gold` as the arm in config.json and the loss in steps.jsonl.
"""

from __future__ import annotations

import argparse
import re
import time
from collections.abc import Sequence

import torch
from torch import nn

from evidence import tasks
from evidence.items import Item
from evidence.lm import Policy, slices
from evidence.plant import WORD, norm, peak_of, soft_f1
from evidence.prompt import messages
from evidence.train import Run, common, finished

LONGEST = 5  # most words in the best quote
TARGETS = ("best", "gold")
MARKS = re.compile(r"[\"“”«»]")  # what a quote cannot hold (prompt.QUOTE)


def best_quote(text: str, weights: dict[str, float], longest: int = LONGEST) -> str | None:
    """Of the runs of 1 to `longest` words of the text, from the first character of the first word to the last of the
    last, the one with the highest plant.peak_f1 against the weights; on a tie the earliest, then the shortest. None if
    every run scores 0."""
    found = list(WORD.finditer(text))
    said = [norm(m.group()) for m in found]  # what plant.words reads in any run of them
    peak = peak_of(weights)
    best, where = 0.0, None
    for i in range(len(found)):
        for n in range(1, min(longest, len(found) - i) + 1):
            f = soft_f1(said[i : i + n], weights, peak)
            if f > best:
                best, where = f, (found[i].start(), found[i + n - 1].end())
    return None if where is None else text[where[0] : where[1]]


def quotable(piece: str) -> list[str]:
    """A piece of the note as the quotes of a reply: white space as single spaces, split at quotation marks."""
    return [q for q in (" ".join(part.split()) for part in MARKS.split(piece)) if q]


def target(x: Item, kind: str, weights: dict[str, float] | None) -> tuple[str, bool]:
    """The target reply to the item, and whether it is a whole reply (one taught only its verdict line is not)."""
    if not x.gold:
        return "Verdict: no", True
    if kind == "best":
        quote = best_quote(x.note.text, weights) if weights else None
        pieces = [quote] if quote else []
    else:
        pieces = [x.note.text[a:b] for a, b in x.mentions[0]] if x.mentions else []
    quotes = [q for piece in pieces for q in quotable(piece)]
    if not quotes:
        return "Verdict: yes", False
    return "Verdict: yes\nEvidence: " + " | ".join(f'"{q}"' for q in quotes), True


def update(
    policy: Policy,
    optimizer: torch.optim.Optimizer,
    params: list[nn.Parameter],
    prompts: Sequence[str],
    targets: Sequence[list[int]],
    *,
    max_norm: float = 1.0,
    budget: int = 16000,
) -> dict[str, float]:
    """One optimizer step on the mean negative log-likelihood of the target tokens after each prompt. `budget` bounds
    the tokens (with padding) in each forward pass, not the gradient."""
    ids, att = policy.encode(list(prompts))
    reply = torch.full((len(targets), max(map(len, targets))), policy.stop, dtype=torch.long)
    mask = torch.zeros(reply.shape, dtype=torch.bool)
    for i, t in enumerate(targets):
        reply[i, : len(t)], mask[i, : len(t)] = torch.tensor(t), True
    reply, mask = reply.to(policy.device), mask.to(policy.device)
    tokens, width, loss = mask.sum(), ids.shape[1], 0.0
    optimizer.zero_grad(set_to_none=True)
    policy.model.train()  # only so that gradient checkpointing, if it is on, is used: these models have no dropout
    try:
        rows = torch.arange(len(targets), device=policy.device)
        for part, a, b in slices(rows, att.sum(1), mask.sum(1), budget):
            logp = policy.logprobs(ids[part, width - a :], att[part, width - a :], reply[part, :b], mask[part, :b])
            nll = -logp.sum() / tokens
            nll.backward()
            loss += float(nll.detach())
    finally:
        policy.model.eval()
    grad_norm = float(nn.utils.clip_grad_norm_(params, max_norm))
    optimizer.step()
    return {"loss": loss, "grad_norm": grad_norm}


def arguments() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from models.py, or a folder")
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    ap.add_argument("--target", required=True, choices=TARGETS, help="the evidence that a target reply quotes")
    ap.add_argument("--seed", type=int, default=0, help="the adapter and the order of the items")
    common(ap)
    return ap


def main(argv: list[str] | None = None) -> None:
    a = arguments().parse_args(argv)
    if finished(a):
        return
    run = Run(a, {"arm": f"sft-{a.target}"})
    policy = run.policy
    made: dict[tuple[str, str], tuple[list[int], int]] = {}

    def tokens(x: Item) -> list[int]:
        """The target's tokens, with the end token if it is a whole reply."""
        if (x.note.id, x.label) not in made:
            weights = run.gain.weights(x.note, x.label, leave_out=True) if x.gold and a.target == "best" else None
            text, whole = target(x, a.target, weights)
            ids = policy.tok.encode(text, add_special_tokens=False) + [policy.stop] * whole
            made[x.note.id, x.label] = ids, whole
        return made[x.note.id, x.label][0]

    def step(_: int, batch: list[Item]) -> dict:
        start = time.time()
        targets = [tokens(x) for x in batch]
        info = update(
            policy,
            run.optimizer,
            run.params,
            [policy.render(messages(x)) for x in batch],
            targets,
            budget=a.budget,
        )
        return {
            "loss": round(info["loss"], 4),
            "tokens": round(sum(map(len, targets)) / len(targets), 1),
            "whole": round(sum(made[x.note.id, x.label][1] for x in batch) / len(batch), 4),
            "grad_norm": round(info["grad_norm"], 4),
            "memory": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
            "update": round(time.time() - start, 2),
        }

    run.run(step)


if __name__ == "__main__":
    main()
