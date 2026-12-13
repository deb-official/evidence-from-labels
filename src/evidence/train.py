"""GRPO on the verification task with one arm's reward, and greedy evaluations at fixed steps.

    python -m evidence.train --model Qwen3-1.7B --arm plant --seed 1 --out runs/example
    python -m evidence.train --model Qwen3-1.7B --task movies --arm plant --seed 1 --out runs/movies
    python -m evidence.train --model Qwen3-4B --arm corrupt --corrupt 0.5 --steps 750 --eval-every 50 --out runs/c

Writes to the output folder:
    config.json              every setting, the versions and the device, and the step and device of each resumption
    steps.jsonl              one line per update
    evals.jsonl              one line per evaluation on the dev subset (evaluate.summary)
    evals/step_<step>.jsonl.gz
                             with --save-replies, at each evaluation (the step in 4 digits): the dev subset's greedy
                             replies, then the greedy quotes to its items whose label is right after the reply was begun
                             as a yes (prompt.STARTED), as rows of kind ("reply" or "started"), note id, label, text
    final_<split>.json       the summary of the final evaluation on the whole split
    replies_<split>.jsonl.gz the final greedy replies: note id, label, gold, text
    started_<split>.jsonl.gz the final greedy quotes to the items whose label is right, after the reply was begun as a
                             yes (prompt.STARTED): note id, label, text
    replies_<split>_unmarked.jsonl.gz
                             for a task with posts that have no marks (ToxicSpans), the final greedy replies to them:
                             note id, label, text; final_<split>.json then holds the task's official measure over every
                             post ("official")
    adapter.pt               the final adapter, with --save, written when training ends
    snapshot.pt              while the run is on: what it needs to resume
    done                     written last

Resuming: every --snapshot-every updates, and after the last one, a run saves its adapter, the optimizer's state, the
state of every random number generator, the order of the items, what its arm keeps (the frozen arm's verdicts on whole
notes) and the step to snapshot.pt. The same command on the same output folder then resumes from there: the logs keep
their lines from before that step, and the run goes on as it would have. So a job that is killed can be submitted
again. Only settings that change memory use alone may differ in the new command. The snapshot is removed when the run
is done, and a run that is done is not run again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

import torch
import transformers

from evidence import __version__, code_id, grpo, tasks
from evidence.evaluate import score, started, summary, write_lines
from evidence.frozen import Frozen
from evidence.items import Item, items
from evidence.lm import Policy
from evidence.models import REVISIONS, resolve
from evidence.plant import Statistic, peak_f1
from evidence.prompt import STARTED, messages, parse
from evidence.score import (
    ARMS,
    STATISTIC_OF,
    annotated_notes,
    char_f1,
    corrupt_choice,
    corrupted,
    gate,
    read_silver,
    reward,
    silvered,
    with_mentions,
)

SHOWN = ("accuracy", "quote_f1", "evidence_f1", "peak_f1")  # in the log, at each evaluation
SNAPSHOT = "snapshot.pt"
FREE = ("budget", "eval_batch", "checkpointing", "snapshot_every", "device")  # may change when a run is resumed
ANNOTATED = 50  # notes whose annotations the annotated arm reads, unless --annotated says otherwise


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


def common(ap: argparse.ArgumentParser) -> None:
    """The settings of a training run that train.py and sft.py share."""
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts", type=int, default=32, help="items per update")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-new", type=int, default=128, help="most tokens in a reply")
    when = ap.add_mutually_exclusive_group()
    when.add_argument("--eval-at", type=numbers, help="the steps to evaluate at, joined by commas")
    when.add_argument("--eval-every", type=int, default=25, help="evaluate every this many updates, and at the end")
    ap.add_argument("--eval-n", type=int, default=1000, help="dev items in each evaluation along the way")
    ap.add_argument("--eval-batch", type=int, default=128, help="prompts per batch in evaluations (memory only)")
    ap.add_argument("--final", default="", help="the splits to evaluate in full at the end, joined by commas")
    ap.add_argument("--save", action="store_true", help="keep the final adapter")
    ap.add_argument("--save-replies", action="store_true", help="keep the replies of every evaluation along the way")
    ap.add_argument("--budget", type=int, default=16000, help="tokens per forward pass in the update (memory only)")
    ap.add_argument("--checkpointing", action="store_true", help="recompute activations in the update (memory only)")
    ap.add_argument(
        "--snapshot-every", type=int, default=50, help="save what resuming needs every this many updates (0: never)"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true", help="a small random model, to test the code")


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
    ap.add_argument("--k", type=int, default=8, help="replies per item")
    ap.add_argument("--corrupt", type=float, help="corrupt arm: the share of training items whose evidence is random")
    ap.add_argument("--annotated", type=int, help=f"annotated arm: training notes with annotations ({ANNOTATED})")
    ap.add_argument("--silver", type=Path, help="silver arm: a JSON-lines file of silver evidence (score.read_silver)")
    common(ap)
    return ap


def evaluated_at(a: argparse.Namespace) -> set[int]:
    """The steps to evaluate at: --eval-at, or every --eval-every updates and after the last."""
    if a.eval_at is not None:
        a.eval_every = None
        return a.eval_at
    return {*range(0, a.steps + 1, a.eval_every), a.steps}


def finished(a: argparse.Namespace) -> bool:
    """The run in the output folder is done: there is nothing to resume."""
    if (a.out / "done").exists():
        print(f"{a.out} is done already", flush=True)
        return True
    return False


def kept_lines(path: Path, below: int) -> None:
    """Keeps the lines of a JSON-lines log whose step is below `below`; a line cut short by a kill goes too."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("step", below) < below:
            kept.append(line + "\n")
    path.write_text("".join(kept))


class Run:
    """What every training run does around its updates (train.py and sft.py): its settings, the model with a new adapter
    and its optimizer, the order of the training items, the evaluations, the snapshots that it resumes from, and the
    final evaluations.

    settings: what the module adds to config.json. keep: what else a snapshot holds, as a function that gives it and
    one that takes it back."""

    def __init__(self, a: argparse.Namespace, settings: dict):
        self.a = a
        a.out.mkdir(parents=True, exist_ok=True)
        self.policy = Policy.load(resolve(a.model), tiny=a.tiny)
        a.eval_at = evaluated_at(a)
        self.config = {
            k: sorted(v) if isinstance(v, set) else str(v) if isinstance(v, Path) else v
            for k, v in vars(a).items()
            if k != "out"
        }
        self.config |= settings
        self.config["code"] = code_id()
        self.config["revision"] = REVISIONS.get(a.model, (None, None))[1]
        cuda = torch.cuda.is_available()
        self.config["device"] = torch.cuda.get_device_name() if cuda else self.policy.device.type
        self.config["versions"] = {
            "evidence": __version__,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
        }
        if a.checkpointing:
            self.policy.model.gradient_checkpointing_enable({"use_reentrant": False})
        self.params = [p.requires_grad_(True) for p in self.policy.add_lora(seed=a.seed)]
        self.optimizer = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.task = tasks.get(a.task)
        self.notes = self.task.load("train")
        self.gain = self.task.statistic()  # for every evaluation, and for the plant arm
        self.train = items("train", task=a.task)
        self.pool = list(range(len(self.train)))  # the items by place, in the order of the last shuffle
        self.order: list[int] = []  # what is left of the items to take, by place
        self.rng = random.Random(f"train/{a.seed}")
        dev = list(items("dev", task=a.task))
        self.probe = random.Random("probe").sample(dev, min(a.eval_n, len(dev)))
        self.generator = torch.Generator(device=self.policy.device).manual_seed(a.seed)
        torch.manual_seed(a.seed)
        self.start = 0
        self.keep: tuple[Callable[[], dict], Callable[[dict], None]] | None = None

    def batch(self) -> list[Item]:
        """The next --prompts training items: in an order drawn from the seed, a new one for each pass."""
        if len(self.order) < self.a.prompts:
            self.rng.shuffle(self.pool)
            self.order += self.pool
        taken, self.order = self.order[: self.a.prompts], self.order[self.a.prompts :]
        return [self.train[i] for i in taken]

    def run(self, update: Callable[[int, list[Item]], dict]) -> None:
        """Trains with update(step, items) -> the step's record, evaluating along the way, then evaluates in full."""
        a = self.a
        resumed = self.resume()
        mode = "a" if resumed else "w"
        with (a.out / "evals.jsonl").open(mode) as f_eval, (a.out / "steps.jsonl").open(mode) as f_step:
            for step in range(self.start, a.steps + 1):
                if step in a.eval_at:
                    self.evaluate(step, f_eval)
                if step == a.steps:
                    break
                start = time.time()
                rec = {"step": step, **update(step, self.batch())}
                f_step.write(json.dumps(rec | {"seconds": round(time.time() - start, 2)}) + "\n")
                f_step.flush()
                if a.snapshot_every > 0 and ((step + 1) % a.snapshot_every == 0 or step + 1 == a.steps):
                    self.snapshot(step + 1)
        if a.save:
            torch.save(self.policy.lora_state(), a.out / "adapter.pt")
        self.final()
        (a.out / "done").write_text("")
        (a.out / SNAPSHOT).unlink(missing_ok=True)

    def evaluate(self, step: int, log) -> None:
        a = self.a
        start = time.time()
        summ, texts, begun = evaluation(self.policy, self.probe, self.gain, a.max_new, a.eval_batch)
        rec = {"step": step, "split": "dev", **summ}
        log.write(json.dumps({**rec, "seconds": round(time.time() - start, 1)}) + "\n")
        log.flush()
        if a.save_replies:
            (a.out / "evals").mkdir(exist_ok=True)
            gold = [x for x in self.probe if x.gold]
            rows = [["reply", x.note.id, x.label, t] for x, t in zip(self.probe, texts, strict=True)]
            rows += [["started", x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True)]
            write_lines(a.out / "evals" / f"step_{step:04d}.jsonl.gz", rows)
        shown = " ".join(f"{k.replace('_f1', ' F1')} {show(rec[k])}" for k in SHOWN)
        print(f"step {step:3d} {shown}", flush=True)

    def final(self) -> None:
        a = self.a
        for split in filter(None, a.final.split(",")):
            start = time.time()
            xs = list(items(split, task=a.task))
            summ, texts, begun = evaluation(self.policy, xs, self.gain, a.max_new, a.eval_batch)
            rec = {"split": split, **summ, "seconds": round(time.time() - start, 1)}
            (a.out / f"final_{split}.json").write_text(json.dumps(rec, indent=1) + "\n")
            write_lines(
                a.out / f"replies_{split}.jsonl.gz",
                ([x.note.id, x.label, x.gold, t] for x, t in zip(xs, texts, strict=True)),
            )
            gold = [x for x in xs if x.gold]
            write_lines(
                a.out / f"started_{split}.jsonl.gz",
                ([x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True)),
            )
            source = tasks.get(a.task)
            if hasattr(source, "unmarked"):  # ToxicSpans: the posts without marks, for the official measure
                bare = [
                    Item(n, label, gold_, a.task)
                    for n in source.unmarked(split)
                    for label, gold_ in source.proposed(n, 0)
                ]
                said = self.policy.greedy([self.policy.render(messages(x)) for x in bare], a.max_new, a.eval_batch)
                write_lines(
                    a.out / f"replies_{split}_unmarked.jsonl.gz",
                    ([x.note.id, x.label, t] for x, t in zip(bare, said, strict=True)),
                )
                replies = {x.note.id: t for x, t in zip(xs, texts, strict=True) if x.gold}
                replies |= {x.note.id: t for x, t in zip(bare, said, strict=True)}
                rec["official"] = source.official(split, replies)
                (a.out / f"final_{split}.json").write_text(json.dumps(rec, indent=1) + "\n")
            shown = " ".join(f"{k.replace('_f1', ' F1')} {show(rec[k])}" for k in SHOWN)
            print(f"final {split}: {shown}", flush=True)

    def snapshot(self, step: int) -> None:
        """What resuming at `step` needs, written whole or not at all."""
        state = {
            "step": step,
            "config": json.loads(json.dumps(self.config)),  # plain values, which torch.load reads without trusting
            "adapter": self.policy.lora_state(),
            "optimizer": self.optimizer.state_dict(),
            "pool": self.pool,
            "order": self.order,
            "rng": self.rng.getstate(),
            "generator": self.generator.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "kept": self.keep[0]() if self.keep else {},
        }
        part = self.a.out / f"{SNAPSHOT}.part"
        torch.save(state, part)
        part.replace(self.a.out / SNAPSHOT)

    def resume(self) -> bool:
        """Takes up the run where its snapshot left it, if there is one; else writes config.json. Whether it resumed."""
        a = self.a
        path = a.out / SNAPSHOT
        if not path.exists():
            (a.out / "config.json").write_text(json.dumps(self.config, indent=1) + "\n")
            return False
        state = torch.load(path, map_location="cpu", weights_only=True)
        before = state["config"]
        keys = (self.config.keys() | before.keys()) - set(FREE)
        differ = sorted(k for k in keys if self.config.get(k) != before.get(k))
        if differ:
            raise SystemExit(f"{a.out} holds a run with other settings ({', '.join(differ)}): give another --out")
        self.policy.set_lora(state["adapter"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.pool, self.order = list(state["pool"]), list(state["order"])
        self.rng.setstate(state["rng"])
        self.generator.set_state(state["generator"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        if self.keep:
            self.keep[1](state["kept"])
        self.start = state["step"]
        config = json.loads((a.out / "config.json").read_text())
        config.setdefault("resumed", []).append({"step": self.start, "device": self.config["device"]})
        (a.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        kept_lines(a.out / "evals.jsonl", self.start)
        kept_lines(a.out / "steps.jsonl", self.start)
        print(f"resumed at step {self.start}", flush=True)
        return True


def referee(a: argparse.Namespace, run: Run) -> Callable[[Item], Item]:
    """The item as the arm's reward reads it: for corrupt, annotated and silver, with the mentions that the arm scores
    against in place of the annotations (score.py); for the other arms, the item itself. Records in config.json how
    many training items whose label is right have such mentions."""
    gold = [x for x in run.train if x.gold]
    if a.arm == "corrupt":
        chosen = corrupt_choice(gold, a.corrupt)
        made = {(x.note.id, x.label): corrupted(x) if (x.note.id, x.label) in chosen else x for x in gold}
        run.config["corrupted"] = len(chosen)
    elif a.arm == "annotated":
        notes = annotated_notes(run.notes, a.annotated)
        made = {(x.note.id, x.label): x if x.note.id in notes else with_mentions(x, ()) for x in gold}
        run.config["annotated_items"] = sum(bool(x.mentions) for x in made.values())
    elif a.arm == "silver":
        silver = read_silver(a.silver)
        made = {(x.note.id, x.label): silvered(x, silver) for x in gold}
        run.config["silver_items"] = sum(bool(x.mentions) for x in made.values())
        run.config["silver_sha256"] = hashlib.sha256(a.silver.read_bytes()).hexdigest()
    else:
        return lambda x: x
    run.config["gold_items"] = len(gold)
    return lambda x: made.get((x.note.id, x.label), x)


def checked(ap: argparse.ArgumentParser, a: argparse.Namespace) -> argparse.Namespace:
    """The arm's own settings: given for that arm only, with their defaults filled in."""
    for name, arm in (("corrupt", "corrupt"), ("annotated", "annotated"), ("silver", "silver")):
        if getattr(a, name) is not None and a.arm != arm:
            ap.error(f"--{name} is a setting of the {arm} arm")
    if a.arm == "corrupt" and (a.corrupt is None or not 0 <= a.corrupt <= 1):
        ap.error("the corrupt arm needs --corrupt, a share between 0 and 1")
    if a.arm == "annotated":
        a.annotated = ANNOTATED if a.annotated is None else a.annotated
        if a.annotated < 0:
            ap.error("--annotated is a number of notes")
    if a.arm == "silver" and (a.silver is None or not a.silver.is_file()):
        ap.error("the silver arm needs --silver, a file of silver evidence")
    return a


def main(argv: list[str] | None = None) -> None:
    ap = arguments()
    a = checked(ap, ap.parse_args(argv))
    if finished(a):
        return
    run = Run(a, {})
    policy = run.policy
    if a.arm == "permuted":
        arm_gain = run.task.statistic(permute=a.seed)
    elif STATISTIC_OF.get(a.arm) == "gain":
        arm_gain = run.gain
    elif a.arm in STATISTIC_OF:
        arm_gain = run.task.statistic(kind=STATISTIC_OF[a.arm])
    else:
        arm_gain = None
    weights: dict[tuple[str, str], dict[str, float] | None] = {}

    def weights_of(x: Item) -> dict[str, float] | None:
        if arm_gain is None or not x.gold:
            return None
        if (x.note.id, x.label) not in weights:
            weights[x.note.id, x.label] = arm_gain.weights(x.note, x.label, leave_out=True)
        return weights[x.note.id, x.label]

    reference = referee(a, run)
    frozen = Frozen(policy, a.budget) if a.arm == "frozen" else None
    if frozen is not None:
        run.keep = (frozen.state, frozen.load)

    def update(step: int, batch: list[Item]) -> dict:
        start = time.time()
        replies = policy.sample([policy.render(messages(x)) for x in batch], a.max_new, n=a.k, generator=run.generator)
        sampled = time.time()
        parsed = [[parse(t) for t in ts] for ts in replies.texts]
        q: list[list[float | None]] = [[None] * len(ts) for ts in replies.texts]
        judged = {}
        if frozen is not None:
            right = [(i, j) for i, x in enumerate(batch) for j, r in enumerate(parsed[i]) if x.gold and gate(r, x)]
            begun = time.time()
            got = frozen.scores([(batch[i], parsed[i][j].quotes) for i, j in right])
            for (i, j), (value, _, _) in zip(right, got, strict=True):
                q[i][j] = value
            judged = {
                "frozen": round(time.time() - begun, 2),
                "frozen_prompts": frozen.calls,
                "sufficiency": round(mean(s for _, s, _ in got), 4) if got else None,
                "necessity": round(mean(n for _, _, n in got), 4) if got else None,
            }
        rewards = torch.tensor(
            [
                [reward(a.arm, reference(x), t, weights_of(x), q[i][j]) for j, t in enumerate(ts)]
                for i, (x, ts) in enumerate(zip(batch, replies.texts, strict=True))
            ]
        )
        scored = time.time()
        info = grpo.update(policy, run.optimizer, run.params, replies, rewards, budget=a.budget)
        updated = time.time()
        flat = [(x, r) for x, rs in zip(batch, parsed, strict=True) for r in rs]
        right = [(x, r) for x, r in flat if x.gold and gate(r, x)]
        peak = [peak_f1(r.quotes, w) for x, r in right if (w := weights_of(x))]  # the arm's own weights
        rec = {
            "reward": round(float(rewards.mean()), 4),
            "accuracy": round(mean(r.verdict == x.gold for x, r in flat), 4),
            "passed": round(mean(gate(r, x) for x, r in flat), 4),
            "evidence_f1": round(mean(char_f1(r.quotes, x) for x, r in right), 4) if right else None,
            "peak_f1": round(mean(peak), 4) if peak else None,
            "tokens": round(float(replies.reply_mask.sum(1).float().mean()), 1),
            "cut": round(float((~replies.ended).float().mean()), 4),
            "gap": None,
            **{k: round(v, 4) for k, v in info.items()},
            "memory": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
        }
        times = {"sampling": sampled - start, "scoring": scored - sampled, "update": updated - scored}
        return rec | {k: round(v, 2) for k, v in times.items()} | judged

    run.run(update)


if __name__ == "__main__":
    main()
