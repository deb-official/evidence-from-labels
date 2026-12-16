"""Math word problems with a whole-number answer: a natural, exactly checked reward (plan v3 of the ICML study).

A problem's rewarded replies cannot be listed, so the forecast of which failed problems training will solve reads them
by sampling: the weights move along the starting model's mean gradient (push.along) and the moved model answers.

  rates    n replies to each of some problems from the starting model; with --among, only to those that an earlier
           file's replies never got right (a cheap first pass, then more replies to what is left)
  split    the probe problems (not trained on) and the training problems, drawn from a seed; with --rates, the probes
           are problems that the starting model got wrong every time
  train    GRPO with reward 1 for the right answer, the greedy replies to the probes saved at each evaluation; with
           --lr 0 the model never moves and the mean gradient is saved instead (grpo.GradSums)
  look     replies to the probes from the model moved --at updates of --rate along a saved mean gradient
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from evidence import grpo, push
from evidence.lm import Policy
from evidence.models import resolve

ASK = "Solve the problem. Reason step by step, and end with the final answer as \\boxed{{number}}.\n\n{}"
SNAPSHOT = "snapshot.pt"


def boxed(text: str) -> str | None:
    """What the last \\boxed{...} holds, its braces matched; None without a closed one."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth = 0
    for j in range(i + 6, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[i + 7 : j]
    return None


def whole(answer: str | None) -> int | None:
    """The whole number that an answer writes, or None. Dollar signs, spaces, thousands commas, a unit in \\text at the
    end, a percent sign and a final .0 or full stop are dropped; nothing else is."""
    if answer is None:
        return None
    s = re.sub(r"\\[,!;]|\\\$|\$|\s", "", answer.replace("{,}", ",")).rstrip(".")
    s = re.sub(r"\\text\{[^}]*\}$|\\?%$|\.0+$", "", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    return int(s) if re.fullmatch(r"-?[0-9]+", s) else None


def right(reply: str, answer: int) -> bool:
    return whole(boxed(reply)) == answer


def read(path: Path) -> list[dict]:
    """Problems as JSON lines: id, problem, answer (a whole number)."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: an id twice")
    return rows


def save(path: Path, value: object) -> None:
    """Written whole or not at all."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value) + "\n")
    part.replace(path)


def render(policy: Policy, rows: Sequence[dict]) -> list[str]:
    return [policy.render([{"role": "user", "content": ASK.format(r["problem"])}]) for r in rows]


def sampled(policy: Policy, rows: Sequence[dict], n: int, max_new: int, seed: int, heat: float = 1.0, at_once=128):
    """Per problem, for each of n replies: 1 if right; 1 if it gave any final answer; its tokens."""
    prompts = render(policy, rows)
    order = sorted(range(len(rows)), key=lambda i: (len(prompts[i]), i))
    gen, out = torch.Generator(policy.device).manual_seed(seed), [None] * len(rows)
    step = max(1, at_once // n)
    for a in range(0, len(order), step):
        part = order[a : a + step]
        with torch.no_grad():
            y = policy.sample([prompts[i] for i in part], max_new, n, temperature=heat, generator=gen)
        sizes = y.reply_mask.sum(1).view(len(part), n).tolist()
        for i, texts, size in zip(part, y.texts, sizes, strict=True):
            out[i] = {
                "right": [int(right(t, rows[i]["answer"])) for t in texts],
                "answered": [int(boxed(t) is not None) for t in texts],
                "tokens": size,
            }
    return out


def never(path: Path, problems: str, answered: float = 0.0) -> set[str]:
    """The problems that a rates file's replies never got right; answered: only those where at least this share of the
    replies gave a final answer, so that replies cut off at the limit do not pass for failures."""
    got = json.loads(path.read_text())
    if got["made_with"]["problems"] != problems:
        raise ValueError(f"{path} was made from another problems file")
    return {
        i
        for part in got["parts"].values()
        for i, x in part.items()
        if not any(x["right"]) and sum(x["answered"]) >= answered * len(x["answered"])
    }


def split(a: argparse.Namespace) -> None:
    rows = read(a.problems)
    random.Random(f"split/{a.seed}").shuffle(rows)
    may = {r["id"] for r in rows}
    digest = hashlib.sha256(a.problems.read_bytes()).hexdigest()
    if a.rates:
        may = never(a.rates, digest, a.answered)
    probe = [r["id"] for r in rows if r["id"] in may][: a.probes]
    if len(probe) < a.probes:
        raise ValueError(f"only {len(probe)} problems can be probes, not {a.probes}")
    held = set(probe)
    save(
        a.out,
        {"problems": digest, "seed": a.seed, "probe": probe, "train": [r["id"] for r in rows if r["id"] not in held]},
    )


def rates(a: argparse.Namespace) -> None:
    rows = read(a.problems)
    random.Random(f"rates/{a.seed}").shuffle(rows)
    rows = rows[: a.first] if a.first else rows
    made = {"problems": hashlib.sha256(a.problems.read_bytes()).hexdigest(), "model": a.model, "seed": a.seed}
    if a.among:
        left = never(a.among, made["problems"])
        rows = [r for r in rows if r["id"] in left]
        made["among"] = hashlib.sha256(a.among.read_bytes()).hexdigest()
    policy = Policy.load(resolve(a.model), tiny=a.tiny)
    parts = push.Parts(a.out, {**made, "n": a.n, "max_new": a.max_new, "first": a.first})
    for i in range(0, len(rows), a.part):  # saved part by part, so that a job cut off goes on
        some = rows[i : i + a.part]

        def one(some=some, i=i) -> dict:
            got = sampled(policy, some, a.n, a.max_new, a.seed * 1_000_003 + i, at_once=a.rows)
            return {r["id"]: x for r, x in zip(some, got, strict=True)}

        got = parts.get(f"from {i}", one)
        print(f"from {i}: never right {sum(not any(x['right']) for x in got.values()) / len(got):.3f}", flush=True)


def chosen(a: argparse.Namespace, part: str) -> list[dict]:
    plan = json.loads(a.split.read_text())
    if plan["problems"] != hashlib.sha256(a.problems.read_bytes()).hexdigest():
        raise ValueError(f"{a.split} was made from another problems file")
    if set(plan["probe"]) & set(plan["train"]):
        raise ValueError(f"{a.split}: a probe problem is trained on")
    by = {r["id"]: r for r in read(a.problems)}
    return [by[i] for i in plan[part]]


def train(a: argparse.Namespace) -> None:
    if (a.out / "done").exists():
        print(f"{a.out} is done already")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    policy = Policy.load(resolve(a.model), tiny=a.tiny)
    policy.model.gradient_checkpointing_enable({"use_reentrant": False})
    params = [p.requires_grad_(True) for p in policy.add_lora(seed=a.seed)]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    pool, probes = chosen(a, "train"), chosen(a, "probe")
    rng, gen = random.Random(f"train/{a.seed}"), torch.Generator(policy.device).manual_seed(a.seed)
    order: list[int] = []
    start = 0
    free = ("out", "run", "snapshot_every")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in free}
    config["split_sha256"] = hashlib.sha256(a.split.read_bytes()).hexdigest()
    config = json.loads(json.dumps(config))
    if (a.out / SNAPSHOT).exists():
        s = torch.load(a.out / SNAPSHOT, map_location="cpu", weights_only=True)
        if s["config"] != config:
            raise SystemExit(f"{a.out} holds a run with other settings")
        policy.set_lora(s["adapter"])
        optimizer.load_state_dict(s["optimizer"])
        order, start = list(s["order"]), s["step"]
        rng.setstate(s["rng"])
        gen.set_state(s["generator"])
        log = a.out / "steps.jsonl"
        log.write_text("".join(x + "\n" for x in log.read_text().splitlines()[:start]))
    else:
        save(a.out / "config.json", config)
        (a.out / "steps.jsonl").write_text("")
    still = a.lr == 0
    b_index = [i for i, p in enumerate(params) if not p.detach().any()]  # LoRA's B, the only ones with a gradient at 0
    sums = grpo.GradSums(params, a.steps, min(8, a.steps), keep=b_index, folder=a.out) if still else None
    (a.out / "evals").mkdir(exist_ok=True)
    for step in range(start, a.steps + 1):
        if step in a.eval_at and not (a.out / "evals" / f"{step:04d}.json").exists():
            replies = policy.greedy(render(policy, probes), a.max_new, a.eval_batch)
            got = {
                r["id"]: {"right": int(right(t, r["answer"])), "answered": int(boxed(t) is not None), "reply": t}
                for r, t in zip(probes, replies, strict=True)
            }
            save(a.out / "evals" / f"{step:04d}.json", got)
            print(f"step {step} probes solved {sum(v['right'] for v in got.values()) / len(got):.3f}", flush=True)
        if step == a.steps:
            break
        t0 = time.time()
        if len(order) < a.prompts:
            new = list(range(len(pool)))
            rng.shuffle(new)
            order += new
        taken, order = order[: a.prompts], order[a.prompts :]
        batch = [pool[i] for i in taken]
        replies = policy.sample(render(policy, batch), a.max_new, n=a.k, generator=gen, rows=a.sample_rows)
        hits = [[float(right(t, r["answer"])) for t in ts] for r, ts in zip(batch, replies.texts, strict=True)]
        t1 = time.time()
        clip = float("inf") if still else a.clip
        info = grpo.update(policy, optimizer, params, replies, torch.tensor(hits), max_norm=clip, budget=a.budget)
        if sums is not None:
            info["grad_sq"] = sums.add(params, present="gap" in info)
        info |= {
            "step": step,
            "reward": sum(map(sum, hits)) / (a.prompts * a.k),
            "answered": sum(boxed(t) is not None for ts in replies.texts for t in ts) / (a.prompts * a.k),
            "tokens": float(replies.reply_mask.sum(1).float().mean()),
            "cut": float((~replies.ended).float().mean()),
            "sampling": round(t1 - t0, 2),
            "seconds": round(time.time() - t0, 2),
        }
        with (a.out / "steps.jsonl").open("a") as f:
            f.write(json.dumps(info) + "\n")
        if not still and a.snapshot_every and (step + 1) % a.snapshot_every == 0:
            state = {
                "config": config,
                "step": step + 1,
                "adapter": policy.lora_state(),
                "optimizer": optimizer.state_dict(),
                "order": order,
                "rng": rng.getstate(),
                "generator": gen.get_state().cpu(),
            }
            torch.save(state, a.out / f"{SNAPSHOT}.part")
            (a.out / f"{SNAPSHOT}.part").replace(a.out / SNAPSHOT)
    if sums is not None:
        torch.save(sums.tensors(), a.out / "noise_sums.pt")
    (a.out / "done").write_text("")
    (a.out / SNAPSHOT).unlink(missing_ok=True)


def look(a: argparse.Namespace) -> None:
    cfg = json.loads((a.measured / "config.json").read_text())
    if cfg["lr"] != 0 or not (a.measured / "done").exists():
        raise ValueError(f"{a.measured} is not a finished measuring run")
    sums = torch.load(a.measured / "noise_sums.pt")
    mean = [x / cfg["steps"] for x in sums["sum"]]
    policy = Policy.load(resolve(cfg["model"]), tiny=cfg["tiny"])
    params = policy.add_lora(seed=cfg["seed"])
    for p in params:
        p.requires_grad_(False)
    probes = chosen(a, "probe")
    norm = sum(float(mean[i].double().square().sum()) for i in sums["keep"]) ** 0.5
    rate = a.rate or a.like * sum(mean[i].numel() for i in sums["keep"]) ** 0.5 / norm
    if a.random:  # a random direction, each matrix as long as the mean gradient's
        g = torch.Generator().manual_seed(a.seed)
        for i in sums["keep"]:
            z = torch.randn(mean[i].shape, generator=g, dtype=torch.float32)
            mean[i] = z * (mean[i].double().norm().item() / z.double().norm().item())
    made = {"measured": hashlib.sha256((a.measured / "noise_sums.pt").read_bytes()).hexdigest(), "rate": rate}
    made |= {"split": hashlib.sha256(a.split.read_bytes()).hexdigest(), "random": a.random, "heat": a.heat}
    parts = push.Parts(a.out, {**made, "n": a.n, "seed": a.seed, "max_new": cfg["max_new"]})
    for at in a.at:
        with torch.no_grad():
            for i in sums["keep"]:
                params[i].copy_(push.along([mean[i]], rate, at, params[i].device)[0].to(params[i].dtype))
        got = parts.get(
            f"at {at:g}", lambda at=at: sampled(policy, probes, a.n, cfg["max_new"], a.seed + int(at), a.heat)
        )
        print(f"at {at:g}: share right {sum(sum(x['right']) for x in got) / len(got) / a.n:.4f}", flush=True)
    parts.get("ids", lambda: [r["id"] for r in probes])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def numbers(s: str) -> list[int]:
        return sorted({int(x) for x in s.split(",")})

    for name, run in (("rates", rates), ("split", split), ("train", train), ("look", look)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--problems", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seed", type=int, default=0)
        if name in ("train", "look"):
            p.add_argument("--split", type=Path, required=True)
        if name == "split":
            p.add_argument("--probes", type=int, default=400)
            p.add_argument("--rates", type=Path)
            p.add_argument("--answered", type=float, default=0.0)
        if name in ("rates", "train"):
            p.add_argument("--model", required=True)
            p.add_argument("--tiny", action="store_true")
            p.add_argument("--max-new", type=int, default=768)
        if name == "rates":
            p.add_argument("--n", type=int, default=64)
            p.add_argument(
                "--first", type=int, default=0, help="only so many problems, in an order drawn from the seed"
            )
            p.add_argument("--part", type=int, default=100)
            p.add_argument("--among", type=Path)
            p.add_argument("--rows", type=int, default=512, help="replies written at once")
        if name == "train":
            p.add_argument("--k", type=int, default=8)
            p.add_argument("--prompts", type=int, default=32)
            p.add_argument("--steps", type=int, default=250)
            p.add_argument("--lr", type=float, default=5e-5)
            p.add_argument("--clip", type=float, default=1.0)
            p.add_argument("--eval-at", type=numbers, default=[0])
            p.add_argument("--eval-batch", type=int, default=128)
            p.add_argument("--sample-rows", type=int, default=128)
            p.add_argument("--budget", type=int, default=32000)
            p.add_argument("--snapshot-every", type=int, default=10)
        if name == "look":
            p.add_argument("--measured", type=Path, required=True)
            p.add_argument("--rate", type=float, help="without it, one update moves as far as AdamW's first at --like")
            p.add_argument("--like", type=float, default=5e-5)
            p.add_argument("--random", action="store_true", help="a random direction of the same length")
            p.add_argument("--heat", type=float, default=1.0, help="the temperature of the replies")
            p.add_argument("--at", type=lambda s: [float(x) for x in s.split(",")], required=True)
            p.add_argument("--n", type=int, default=32)
    a = ap.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
