"""GRPO on the verification task with one arm's reward, and greedy evaluations at fixed steps.

    python -m evidence.train --model Qwen3-1.7B --arm plant --seed 1 --out runs/example
    python -m evidence.train --model Qwen3-1.7B --task movies --arm plant --seed 1 --out runs/movies

Writes to the output folder:
    config.json              every setting, the versions and the device
    steps.jsonl              one line per update
    evals.jsonl              one line per evaluation on the dev subset (evaluate.summary)
    final_<split>.json       the summary of the final evaluation on the whole split
    replies_<split>.jsonl.gz the final greedy replies: note id, label, gold, text
    started_<split>.jsonl.gz the final greedy quotes to the items whose label is right, after the reply was begun as a
                             yes (prompt.STARTED): note id, label, text
    adapter.pt               the final adapter, with --save
    done                     written last
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

import torch
import transformers

from evidence import __version__, code_id, grpo, tasks
from evidence.evaluate import score, started, summary, write_lines
from evidence.items import Item, items
from evidence.lm import Policy
from evidence.models import REVISIONS, resolve
from evidence.plant import Statistic, peak_f1
from evidence.prompt import STARTED, messages, parse
from evidence.score import ARMS, char_f1, gate, reward

SHOWN = ("accuracy", "quote_f1", "evidence_f1", "peak_f1")  # in the log, at each evaluation


def show(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def evaluation(
    policy: Policy, xs: Sequence[Item], gain: Statistic, max_new: int, batch: int
) -> tuple[dict[str, float | int | None], list[str], list[str]]:
    """Greedy replies to the items, and greedy quotes to those whose label is right after the reply was begun as a yes;
    their summary (evaluate.summary), the replies and the quotes."""
    texts = policy.greedy([policy.render(messages(x)) for x in xs], max_new, batch)
    gold = [x for x in xs if x.gold]
    begun = policy.greedy([policy.render(messages(x)) + STARTED for x in gold], max_new, batch)
    return summary(score(xs, texts, gain), started(gold, begun)), texts, begun


def numbers(text: str) -> set[int]:
    return {int(x) for x in text.split(",") if x}


def arguments() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from models.py, or a folder")
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the adapter, the order of the items, the sampling, and the permutation of the permuted arm",
    )
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts", type=int, default=32, help="items per update")
    ap.add_argument("--k", type=int, default=8, help="replies per item")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-new", type=int, default=128, help="most tokens in a reply")
    ap.add_argument("--eval-at", type=numbers, default=numbers("0,25,50,75,100,125,150"))
    ap.add_argument("--eval-n", type=int, default=1000, help="dev items in each evaluation along the way")
    ap.add_argument("--eval-batch", type=int, default=128, help="prompts per batch in evaluations (memory only)")
    ap.add_argument("--final", default="", help="the splits to evaluate in full at the end, joined by commas")
    ap.add_argument("--save", action="store_true", help="keep the final adapter")
    ap.add_argument("--budget", type=int, default=16000, help="tokens per forward pass in the update (memory only)")
    ap.add_argument("--checkpointing", action="store_true", help="recompute activations in the update (memory only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true", help="a small random model, to test the code")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = arguments().parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    policy = Policy.load(resolve(a.model), tiny=a.tiny)
    cfg = {
        k: sorted(v) if isinstance(v, set) else str(v) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k != "out"
    }
    cfg["code"] = code_id()
    cfg["revision"] = REVISIONS.get(a.model, (None, None))[1]
    cfg["device"] = torch.cuda.get_device_name() if torch.cuda.is_available() else policy.device.type
    cfg["versions"] = {
        "evidence": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")

    if a.checkpointing:
        policy.model.gradient_checkpointing_enable({"use_reentrant": False})
    params = [p.requires_grad_(True) for p in policy.add_lora(seed=a.seed)]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    task = tasks.get(a.task)
    gain = task.statistic()  # for the plant arm, and for every evaluation
    arm_gain = gain if a.arm == "plant" else task.statistic(permute=a.seed) if a.arm == "permuted" else None
    weights: dict[tuple[str, str], dict[str, float] | None] = {}

    def weights_of(x: Item) -> dict[str, float] | None:
        if arm_gain is None or not x.gold:
            return None
        if (x.note.id, x.label) not in weights:
            weights[x.note.id, x.label] = arm_gain.weights(x.note, x.label, leave_out=True)
        return weights[x.note.id, x.label]

    pool = list(items("train", task=a.task))
    rng = random.Random(f"train/{a.seed}")
    order: list[Item] = []
    dev = list(items("dev", task=a.task))
    probe = random.Random("probe").sample(dev, min(a.eval_n, len(dev)))
    generator = torch.Generator(device=policy.device).manual_seed(a.seed)
    torch.manual_seed(a.seed)

    with (a.out / "evals.jsonl").open("w") as f_eval, (a.out / "steps.jsonl").open("w") as f_step:
        for step in range(a.steps + 1):
            if step in a.eval_at:
                start = time.time()
                rec = {"step": step, "split": "dev", **evaluation(policy, probe, gain, a.max_new, a.eval_batch)[0]}
                f_eval.write(json.dumps({**rec, "seconds": round(time.time() - start, 1)}) + "\n")
                f_eval.flush()
                shown = " ".join(f"{k.replace('_f1', ' F1')} {show(rec[k])}" for k in SHOWN)
                print(f"step {step:3d} {shown}", flush=True)
            if step == a.steps:
                break
            start = time.time()
            if len(order) < a.prompts:
                rng.shuffle(pool)
                order += pool
            batch, order = order[: a.prompts], order[a.prompts :]
            replies = policy.sample([policy.render(messages(x)) for x in batch], a.max_new, n=a.k, generator=generator)
            sampled = time.time()
            rewards = torch.tensor(
                [[reward(a.arm, x, t, weights_of(x)) for t in ts] for x, ts in zip(batch, replies.texts, strict=True)]
            )
            scored = time.time()
            info = grpo.update(policy, optimizer, params, replies, rewards, budget=a.budget)
            updated = time.time()
            parsed = [(x, parse(t)) for x, ts in zip(batch, replies.texts, strict=True) for t in ts]
            right = [(x, r) for x, r in parsed if x.gold and gate(r, x)]
            peak = [peak_f1(r.quotes, w) for x, r in right if (w := weights_of(x))]  # the arm's own weights
            rec = {
                "step": step,
                "reward": round(float(rewards.mean()), 4),
                "accuracy": round(mean(r.verdict == x.gold for x, r in parsed), 4),
                "passed": round(mean(gate(r, x) for x, r in parsed), 4),
                "evidence_f1": round(mean(char_f1(r.quotes, x) for x, r in right), 4) if right else None,
                "peak_f1": round(mean(peak), 4) if peak else None,
                "tokens": round(float(replies.reply_mask.sum(1).float().mean()), 1),
                "cut": round(float((~replies.ended).float().mean()), 4),
                "gap": None,
                **{k: round(v, 4) for k, v in info.items()},
                "memory": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
            }
            times = {"sampling": sampled - start, "scoring": scored - sampled, "update": updated - scored}
            rec |= {k: round(v, 2) for k, v in times.items()} | {"seconds": round(time.time() - start, 2)}
            f_step.write(json.dumps(rec) + "\n")
            f_step.flush()

    for split in filter(None, a.final.split(",")):
        start = time.time()
        xs = list(items(split, task=a.task))
        summ, texts, begun = evaluation(policy, xs, gain, a.max_new, a.eval_batch)
        rec = {"split": split, **summ, "seconds": round(time.time() - start, 1)}
        (a.out / f"final_{split}.json").write_text(json.dumps(rec, indent=1) + "\n")
        write_lines(
            a.out / f"replies_{split}.jsonl.gz",
            ([x.note.id, x.label, x.gold, t] for x, t in zip(xs, texts, strict=True)),
        )
        gold = [x for x in xs if x.gold]
        write_lines(
            a.out / f"started_{split}.jsonl.gz", ([x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True))
        )
        print(f"final {split}: " + " ".join(f"{k.replace('_f1', ' F1')} {show(rec[k])}" for k in SHOWN), flush=True)
    if a.save:
        torch.save(policy.lora_state(), a.out / "adapter.pt")
    (a.out / "done").write_text("")


if __name__ == "__main__":
    main()
