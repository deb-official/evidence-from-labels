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
    adapters/<step>.pt       with --save-at, the adapter after that many updates (the step in 4 digits): the replay's
                             check against training (protocol v3, section 4)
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
import math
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
from evidence.plant import Statistic, peak_f1, words
from evidence.prompt import STARTED, messages, parse
from evidence.score import (
    ARMS,
    DIALS,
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
    ap.add_argument("--clip", type=float, default=1.0, help="the gradient's largest norm (0: not clipped)")
    ap.add_argument(
        "--dither",
        type=float,
        default=None,  # absent from the configs of runs made before it: None reads as 0 and matches them
        help="each reply's advantage zeroed with this chance z, else times 1/(1 - z) (protocol v3's dither test)",
    )
    ap.add_argument(
        "--reward-noise",
        type=float,
        default=None,  # absent from older configs: None reads as 0
        help="uniform noise on [-a, a] on each reward before standardizing (ReDit's lever; protocol v3's contrast)",
    )
    ap.add_argument(
        "--optimizer",
        choices=("adamw", "sgd"),
        default="adamw",
        help="sgd: plain SGD at --lr, logging the rate that matches AdamW's first step (grpo.matched_rate)",
    )
    ap.add_argument("--max-new", type=int, default=128, help="most tokens in a reply")
    when = ap.add_mutually_exclusive_group()
    when.add_argument("--eval-at", type=numbers, help="the steps to evaluate at, joined by commas")
    when.add_argument("--eval-every", type=int, default=25, help="evaluate every this many updates, and at the end")
    ap.add_argument("--eval-n", type=int, default=1000, help="dev items in each evaluation along the way")
    ap.add_argument("--eval-batch", type=int, default=128, help="prompts per batch in evaluations (memory only)")
    ap.add_argument("--final", default="", help="the splits to evaluate in full at the end, joined by commas")
    ap.add_argument("--save", action="store_true", help="keep the final adapter")
    ap.add_argument(
        "--save-at",
        type=numbers,
        default=None,  # absent from the configs of runs made before it: None reads as none and matches them
        help="keep the adapter after these many updates, joined by commas (adapters/<step>.pt)",
    )
    ap.add_argument("--save-replies", action="store_true", help="keep the replies of every evaluation along the way")
    ap.add_argument(
        "--eval-begun",
        action="store_true",
        default=None,  # absent from the configs of runs made before it (v2's): None reads as off and matches them
        help="evaluations along the way decode only the dev subset's yes items, begun as a yes (quote F1 alone)",
    )
    ap.add_argument(
        "--sample-rows",
        type=int,
        default=None,  # absent from the configs of runs made before it: None reads as one batch and matches them
        help="sample at most this many of an update's replies at a time (less memory; other draws of the same law)",
    )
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
    # protocol v3b's settings; each defaults to None, so that the runs of earlier lists read the same
    ap.add_argument("--top-k", type=int, help="topk arm: how many of the item's best candidates are paid")
    ap.add_argument("--top-words", type=int, help="topk arm: the most words in a candidate (the task's L)")
    ap.add_argument("--power", type=float, help="power arm: the power of the label reward")
    ap.add_argument("--trap-words", type=int, help="trap arm: the fewest words quoted that earn the bonus")
    ap.add_argument("--trap-bonus", type=float, help="trap arm: the bonus")
    ap.add_argument("--mix-share", type=float, help="mixw arm: the weight of brevity, against the label reward's")
    ap.add_argument("--random-rate", type=float, help="random arm: the chance that a reply is paid 1")
    ap.add_argument(
        "--loss-on", choices=("verdict",), help="verdict: the loss on the verdict line's tokens only (default: all)"
    )
    ap.add_argument(
        "--shadow",
        action="append",
        default=None,  # as text, so that a snapshot's copy from JSON matches; parsed where it is used (shadow_spec)
        type=checked_shadow,
        help="ARM:VALUES, a dial arm (topk:K,L, power:P, trap:W,B, mixw:S) whose rewards of the sampled replies to the"
        " yes items are logged at each update, training unchanged; may be given again",
    )
    common(ap)
    return ap


SHADOW_KINDS = {"topk": (int, int), "power": (float,), "trap": (int, float), "mixw": (float,)}


def shadow_spec(text: str) -> tuple[str, dict]:
    """A --shadow value: the dial arm and its settings (score.DIALS' names), checked as the arm's own are."""
    arm, _, values = text.partition(":")
    if arm not in SHADOW_KINDS:
        raise argparse.ArgumentTypeError(f"{text!r}: the arm is one of {', '.join(SHADOW_KINDS)}")
    parts = values.split(",")
    if len(parts) != len(SHADOW_KINDS[arm]):
        raise argparse.ArgumentTypeError(f"{text!r}: {arm} takes {len(SHADOW_KINDS[arm])} value(s), joined by commas")
    try:
        got = {n: kind(v) for n, kind, v in zip(DIALS[arm], SHADOW_KINDS[arm], parts, strict=True)}
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r}: {e}") from e
    if min(got.values()) <= 0 or (arm == "mixw" and got["mix_share"] > 1):
        raise argparse.ArgumentTypeError(f"{text!r}: the values are above 0 (and a share at most 1)")
    return arm, got


def checked_shadow(text: str) -> str:
    """A --shadow value, checked by shadow_spec and kept as text."""
    shadow_spec(text)
    return text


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
        if a.optimizer == "sgd":
            self.optimizer = torch.optim.SGD(self.params, lr=a.lr)
            self.before_step = grpo.matched_rate()
        else:
            self.optimizer = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
            self.before_step = None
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
                if step in (a.save_at or ()):
                    (a.out / "adapters").mkdir(exist_ok=True)
                    torch.save(self.policy.lora_state(), a.out / "adapters" / f"{step:04d}.pt")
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
        gold = [x for x in self.probe if x.gold]
        if a.eval_begun:  # the begun quotes alone: quote F1 is all that v3's outcomes read
            texts = []
            begun = self.policy.greedy(
                [self.policy.render(messages(x)) + STARTED for x in gold], a.max_new, a.eval_batch
            )
            quotes = started(gold, begun)
            summ = {"items": len(self.probe), "gold": len(gold), "quote_f1": mean(quotes) if quotes else None}
        else:
            summ, texts, begun = evaluation(self.policy, self.probe, self.gain, a.max_new, a.eval_batch)
        rec = {"step": step, "split": "dev", **summ}
        log.write(json.dumps({**rec, "seconds": round(time.time() - start, 1)}) + "\n")
        log.flush()
        if a.save_replies:
            (a.out / "evals").mkdir(exist_ok=True)
            rows = [["reply", x.note.id, x.label, t] for x, t in zip(self.probe, texts, strict=False)]
            rows += [["started", x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True)]
            write_lines(a.out / "evals" / f"step_{step:04d}.jsonl.gz", rows)
        shown = " ".join(f"{k.replace('_f1', ' F1')} {show(rec.get(k))}" for k in SHOWN)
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
    owners = {name: arm for arm, names in DIALS.items() for name in names} | {"random_rate": "random"}
    for name, arm in owners.items():
        given = getattr(a, name) is not None
        if given and a.arm != arm:
            ap.error(f"--{name.replace('_', '-')} is a setting of the {arm} arm")
        if not given and a.arm == arm:
            ap.error(f"the {arm} arm needs --{name.replace('_', '-')}")
    if a.arm == "topk" and (a.top_k < 1 or a.top_words < 1):
        ap.error("--top-k and --top-words are at least 1")
    if a.arm == "power" and a.power <= 0:
        ap.error("--power is above 0")
    if a.arm == "trap" and (a.trap_words < 1 or a.trap_bonus <= 0):
        ap.error("--trap-words is at least 1 and --trap-bonus above 0")
    if a.arm == "mixw" and not 0 <= a.mix_share <= 1:
        ap.error("--mix-share is between 0 and 1")
    if a.arm == "random" and not 0 < a.random_rate < 1:
        ap.error("--random-rate is between 0 and 1")
    return a


def top_cut(x: Item, weights: dict[str, float] | None, k: int, L: int) -> float | None:
    """The topk arm's cut on an item: the label reward of its k-th best candidate of at most L words (ties kept, as
    curve's preferred set keeps them); None when the label reward pays no candidate."""
    from evidence.curve import candidates

    if not weights:
        return None
    values = sorted((peak_f1([q], weights) for _, _, q in candidates(x.note.text, L)), reverse=True)
    if not values or values[0] <= 0:
        return None
    return values[min(k, len(values)) - 1]


def drawn(seed: int, step: int, x: Item, j: int, rate: float) -> float:
    """The random arm's reward of reply j to an item at an update: 1 with chance rate, the same in every process and
    after a resume, whatever the reply says."""
    h = hashlib.sha256(f"random/{seed}/{step}/{x.note.id}/{x.label}/{j}".encode()).digest()
    return float(int.from_bytes(h[:8], "little") / 2**64 < rate)


_BREAKS: dict[int, torch.Tensor] = {}


def line_breaks(tok) -> torch.Tensor:
    """Which of the tokenizer's tokens hold a line break, decoded one by one; computed once per tokenizer."""
    if id(tok) not in _BREAKS:
        _BREAKS[id(tok)] = torch.tensor(["\n" in tok.decode([t]) for t in range(len(tok))], dtype=torch.bool)
    return _BREAKS[id(tok)]


def verdict_lines(tok, reply: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """For --loss-on verdict: the reply tokens up to and including the first that holds a line break (all of them if
    none does), as a mask of reply's shape."""
    breaks = line_breaks(tok)
    ids = reply.clamp(0, len(breaks) - 1)
    hit = breaks[ids.cpu()].to(reply.device) & mask
    first = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(hit[:, 0], reply.shape[1], dtype=torch.long))
    keep = torch.arange(reply.shape[1], device=reply.device)[None, :] <= first[:, None]
    return keep & mask


def main(argv: list[str] | None = None) -> None:
    ap = arguments()
    a = checked(ap, ap.parse_args(argv))
    if finished(a):
        return
    run = Run(a, {})
    policy = run.policy
    if a.arm == "permuted":
        arm_gain = run.task.statistic(permute=a.seed)
    elif STATISTIC_OF.get(a.arm) == "gain" or a.arm in DIALS:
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

    setting = {name: getattr(a, name) for name in DIALS.get(a.arm, ())}
    cuts: dict[tuple[str, str], float | None] = {}

    def cut_of(x: Item) -> float | None:
        if a.arm != "topk" or not x.gold:
            return None
        if (x.note.id, x.label) not in cuts:
            cuts[x.note.id, x.label] = top_cut(x, weights_of(x), a.top_k, a.top_words)
        return cuts[x.note.id, x.label]

    shadow_cuts: dict[tuple[int, str, str], float | None] = {}

    def shadowed(batch: list[Item], texts: list[list[str]]) -> dict:
        """The --shadow arms' rewards of the sampled replies to the batch's yes items (rows in the batch's order), the
        weights from the label statistic as the dial arms read them; and a hash of every sampled reply."""
        out: dict = {"replies_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest()}
        for n, (arm, values) in enumerate(map(shadow_spec, a.shadow or ())):
            rows = []
            for x, ts in zip(batch, texts, strict=True):
                if not x.gold:
                    continue
                w = run.gain.weights(x.note, x.label, leave_out=True)
                cut = None
                if arm == "topk":
                    if (n, x.note.id, x.label) not in shadow_cuts:
                        shadow_cuts[n, x.note.id, x.label] = top_cut(x, w, values["top_k"], values["top_words"])
                    cut = shadow_cuts[n, x.note.id, x.label]
                rows.append([round(reward(arm, x, t, w, None, values, cut), 4) for t in ts])
            out[f"shadow_{arm}_" + "_".join(str(v) for v in values.values())] = rows
        return out

    # a measuring run (protocol v3's noise): 8 blocks of updates at its 64 updates; fewer when the updates do not split
    # round 6: each update's gradient on LoRA's B (the parameters that start at 0) saved for the replay
    b_index = [i for i, p in enumerate(run.params) if not p.detach().any()]
    sums = grpo.GradSums(run.params, a.steps, math.gcd(a.steps, 8), keep=b_index, folder=a.out) if a.lr == 0 else None

    def update(step: int, batch: list[Item]) -> dict:
        start = time.time()
        replies = policy.sample(
            [policy.render(messages(x)) for x in batch],
            a.max_new,
            n=a.k,
            generator=run.generator,
            rows=a.sample_rows or 0,
        )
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
        if a.arm == "random":
            rewards = torch.tensor(
                [
                    [drawn(a.seed, step, x, j, a.random_rate) for j in range(len(ts))]
                    for x, ts in zip(batch, replies.texts, strict=True)
                ]
            )
        else:
            rewards = torch.tensor(
                [
                    [
                        reward(a.arm, reference(x), t, weights_of(x), q[i][j], setting, cut_of(x))
                        for j, t in enumerate(ts)
                    ]
                    for i, (x, ts) in enumerate(zip(batch, replies.texts, strict=True))
                ]
            )
        scored = time.time()
        keep = verdict_lines(policy.tok, replies.reply, replies.reply_mask) if a.loss_on == "verdict" else None
        info = grpo.update(
            policy,
            run.optimizer,
            run.params,
            replies,
            rewards,
            max_norm=a.clip if a.clip > 0 else math.inf,
            budget=a.budget,
            keep=keep,
            before_step=run.before_step,
            dither=a.dither or 0.0,
            reward_noise=a.reward_noise or 0.0,
            generator=torch.Generator().manual_seed(a.seed * 1_000_003 + step),  # the same draws on a resumed run
        )
        updated = time.time()
        if sums is not None:  # "gap" is there only if the batch had a mixed group, so a gradient
            info["grad_sq"] = sums.add(run.params, present="gap" in info)
        if a.arm == "topk":  # protocol v3's K: the replies training paid (reward 2: gate passed, cut met), per update
            info["paid_replies"] = int((rewards >= 2).sum())
            # and the yes items' groups whose rewards all agree (before any reward noise): what clock.equal_groups
            # forecasts from the passes; mixed_groups covers the no items too
            yes = rewards[[i for i, x in enumerate(batch) if x.gold]]
            info["equal_yes"] = float((yes.amax(1) == yes.amin(1)).float().mean()) if len(yes) else None
        if (ratio := grpo.adam_ratio(run.optimizer, run.params)) is not None:
            info["adam_ratio"] = ratio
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
            # unrounded: the matched rate, |g|^2 and the norm (the binding clip is half the median norm)
            **{
                k: v if v is None or k in ("matched_rate", "grad_sq", "grad_norm") else round(v, 4)
                for k, v in info.items()
            },
            "memory": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
        }
        times = {"sampling": sampled - start, "scoring": scored - sampled, "update": updated - scored}
        if a.shadow:
            rec |= shadowed(batch, replies.texts)
            quoted = [sum(len(words(q)) for q in r.quotes) for x, r in right]
            rec["quoted_words_mean"] = round(mean(quoted), 2) if quoted else None
        return rec | {k: round(v, 2) for k, v in times.items()} | judged

    run.run(update)
    if sums is not None:
        (a.out / "noise.json").write_text(json.dumps(sums.summary()) + "\n")
        torch.save(sums.tensors(), a.out / "noise_sums.pt")


if __name__ == "__main__":
    main()
