"""Problems with an exactly checked, natural reward (plan v3 of the ICML study). A problem row names its kind:
  number     a math word problem with a whole-number answer (the default)
  countdown  make a target from given numbers with + - * / and parentheses, each number used once
  code       write a Python function that passes the problem's unit tests (MBPP's layout: tests, setup)

A problem's rewarded replies cannot be listed, so the forecast of which failed problems training will solve reads them
by sampling: the weights move along the starting model's mean gradient (push.along) and the moved model answers.

  rates    n replies to each of some problems from the starting model; with --among, only to those that an earlier
           file's replies never got right (a cheap first pass, then more replies to what is left)
  split    the probe problems (not trained on) and the training problems, drawn from a seed; with --rates, the probes
           are problems that the starting model got wrong every time
  train    GRPO with reward 1 for the right answer, the greedy replies to the probes saved at each evaluation; with
           --lr 0 the model never moves and the mean gradient is saved instead (grpo.GradSums)
  look     replies to the probes from the model moved --at updates of --rate along a saved mean gradient
  countdown  writes countdown problems, each made from a random expression over its numbers, so each has a solution
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import torch

from evidence import grpo, push
from evidence.lm import Policy
from evidence.models import resolve

ASK = "Solve the problem. Reason step by step, and end with the final answer as \\boxed{{number}}.\n\n{}"
ASK_COUNTDOWN = (
    "Using the numbers {numbers}, each exactly once, and only +, -, *, / and parentheses, write an expression that"
    " equals {target}. Reason step by step, and end with the expression alone as \\boxed{{expression}}."
)
ASK_CODE = (
    "{problem}\n\nYour code should pass this test:\n{test}\n\nWrite the complete Python code, and end with it in one"
    " ```python block."
)
CODE_SECONDS = 10  # CPU seconds a test run may use (RLIMIT_CPU)
WALL_SECONDS = 60  # only against a program that waits without computing
SNAPSHOT = "snapshot.pt"
END_CHUNK = 64  # probes in each saved part of the end sample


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


def kind(row: dict) -> str:
    return row.get("kind", "number")


def ask(row: dict) -> str:
    if kind(row) == "countdown":
        return ASK_COUNTDOWN.format(numbers=", ".join(map(str, row["numbers"])), target=row["target"])
    if kind(row) == "code":
        return ASK_CODE.format(problem=row["problem"], test=row["tests"][0])
    return ASK.format(row["problem"])


def made_by(expr: str | None, numbers: Sequence[int]) -> Fraction | None:
    """The value of a countdown expression that uses each of the numbers exactly once, with + - * / and parentheses
    only; None for anything else (another number, a number twice or left out, a sign in front, division by zero).
    A trailing "= value" is dropped; LaTeX's times, cdot and div are read as * and /."""
    if expr is None or len(expr) > 200:
        return None
    for a, b in (("\\times", "*"), ("\\cdot", "*"), ("\\div", "/"), ("×", "*"), ("÷", "/"), ("−", "-")):
        expr = expr.replace(a, b)
    expr = re.sub(r"\\left|\\right", "", expr).replace("{", "(").replace("}", ")").split("=")[0]
    if not re.fullmatch(r"[0-9\s+\-*/().]+", expr):
        return None
    try:
        tree = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None
    used: list[int] = []
    ops = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y}

    def value(n: ast.AST) -> Fraction:
        if isinstance(n, ast.Constant) and type(n.value) is int:
            used.append(n.value)
            return Fraction(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](value(n.left), value(n.right))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            x, y = value(n.left), value(n.right)
            if y == 0:
                raise ZeroDivisionError
            return x / y
        raise ValueError(ast.dump(n))

    try:
        v = value(tree)
    except (ValueError, ZeroDivisionError):
        return None
    return v if sorted(used) == sorted(numbers) else None


def code_of(reply: str) -> str | None:
    """The last fenced code block of a reply (```python or a bare ```), or None."""
    found = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
    return found[-1] if found else None


def _limits() -> None:  # in the child: memory and CPU time bounded
    import resource

    for which, cap in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_CPU, CODE_SECONDS)):
        with contextlib.suppress(ValueError, OSError):  # macOS refuses RLIMIT_AS; Linux, where the runs are, takes both
            resource.setrlimit(which, (cap, cap))


def passes(code: str | None, tests: Sequence[str], setup: str = "") -> bool:
    """Whether the code, run in a fresh isolated interpreter in an empty folder with bounded time and memory, passes
    every test (assert statements). Not a security sandbox: for benchmark code on a machine of our own."""
    if code is None:
        return False
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.py"
        path.write_text(setup + "\n" + code + "\n\n" + "\n".join(tests) + "\n")
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=d,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=WALL_SECONDS,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
                preexec_fn=_limits,
            )
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def paid(reply: str, row: dict) -> bool:
    if kind(row) == "countdown":
        return made_by(boxed(reply), row["numbers"]) == row["target"]
    if kind(row) == "code":
        return passes(code_of(reply), row["tests"], row.get("setup", ""))
    return right(reply, row["answer"])


def answered(reply: str, row: dict) -> bool:
    return (code_of(reply) if kind(row) == "code" else boxed(reply)) is not None


def scores(texts: Sequence[Sequence[str]], rows: Sequence[dict]) -> list[list[int]]:
    """paid() for each reply of each row; code is run in parallel."""
    jobs = [(t, r) for ts, r in zip(texts, rows, strict=True) for t in ts]
    if any(kind(r) == "code" for r in rows):
        with ThreadPoolExecutor(max(1, min(16, (os.cpu_count() or 2)))) as pool:
            flat = list(pool.map(lambda x: int(paid(*x)), jobs))
    else:
        flat = [int(paid(*x)) for x in jobs]
    out, i = [], 0
    for ts in texts:
        out.append(flat[i : i + len(ts)])
        i += len(ts)
    return out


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
    return [policy.render([{"role": "user", "content": ask(r)}]) for r in rows]


def sampled(
    policy: Policy,
    rows: Sequence[dict],
    n: int,
    max_new: int,
    seed: int,
    heat: float = 1.0,
    at_once=128,
    texts: bool = False,
):
    """Per problem, for each of n replies: 1 if right; 1 if it gave any final answer; its tokens; with texts, the
    replies themselves (so that they can be scored again)."""
    prompts = render(policy, rows)
    order = sorted(range(len(rows)), key=lambda i: (len(prompts[i]), i))
    gen, out = torch.Generator(policy.device).manual_seed(seed), [None] * len(rows)
    step = max(1, at_once // n)
    for a in range(0, len(order), step):
        part = order[a : a + step]
        with torch.no_grad():
            y = policy.sample([prompts[i] for i in part], max_new, n, temperature=heat, generator=gen)
        sizes = y.reply_mask.sum(1).view(len(part), n).tolist()
        hits = scores(y.texts, [rows[i] for i in part])
        for i, said, size, h in zip(part, y.texts, sizes, hits, strict=True):
            out[i] = {"right": h, "answered": [int(answered(t, rows[i])) for t in said], "tokens": size}
            if texts:
                out[i]["texts"] = said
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
    shuffler = random.Random(f"shuffle/{a.seed}")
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
        for folder in ("evals", "evals_long", "samples"):  # written after the snapshot: the cut-off trajectory's
            for f in (a.out / folder).glob("*.json"):
                if f.stem.isdigit() and int(f.stem) > start:
                    f.unlink()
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
            hits = scores([[t] for t in replies], probes)
            got = {
                r["id"]: {"right": h[0], "answered": int(answered(t, r)), "reply": t}
                for r, t, h in zip(probes, replies, hits, strict=True)
            }
            save(a.out / "evals" / f"{step:04d}.json", got)
            print(f"step {step} probes solved {sum(v['right'] for v in got.values()) / len(got):.3f}", flush=True)
        long = a.out / "evals_long" / f"{step:04d}.json"
        if a.eval_max_new and step in a.eval_at and not long.exists():  # the same greedy replies, a longer limit
            long.parent.mkdir(exist_ok=True)
            replies = policy.greedy(render(policy, probes), a.eval_max_new, max(1, a.eval_batch // 4))
            hits = scores([[t] for t in replies], probes)
            got = {
                r["id"]: {"right": h[0], "answered": int(answered(t, r)), "reply": t}
                for r, t, h in zip(probes, replies, hits, strict=True)
            }
            save(long, got)
            share = sum(v["right"] for v in got.values()) / len(got)
            print(f"step {step} probes solved at {a.eval_max_new} tokens {share:.3f}", flush=True)
        if step in a.sample_at and not (a.out / "samples" / f"{step:04d}.json").exists():
            (a.out / "samples").mkdir(exist_ok=True)  # replies to each probe after `step` updates, texts kept
            seed = a.seed * 1_000_003 + 1_000 + step
            got = sampled(policy, probes, a.sample_n, a.max_new, seed, at_once=a.sample_rows, texts=True)
            save(a.out / "samples" / f"{step:04d}.json", {r["id"]: x for r, x in zip(probes, got, strict=True)})
        if step == a.steps:
            if a.save_final:
                final = {"config": config, "adapter": policy.lora_state()}
                torch.save(final, a.out / "final_adapter.pt.part")
                (a.out / "final_adapter.pt.part").replace(a.out / "final_adapter.pt")
            break
        t0 = time.time()
        if len(order) < a.prompts:
            new = list(range(len(pool)))
            rng.shuffle(new)
            order += new
        taken, order = order[: a.prompts], order[a.prompts :]
        batch = [pool[i] for i in taken]
        replies = policy.sample(render(policy, batch), a.max_new, n=a.k, generator=gen, rows=a.sample_rows)
        hits = [[float(x) for x in h] for h in scores(replies.texts, batch)]
        if (
            a.shuffle_reward
        ):  # the same rewards, dealt to the batch's replies at random: a control without the reward's signal
            flat = [x for h in hits for x in h]
            shuffler.shuffle(flat)
            hits = [flat[i * a.k : (i + 1) * a.k] for i in range(len(hits))]
        t1 = time.time()
        clip = float("inf") if still else a.clip
        info = grpo.update(policy, optimizer, params, replies, torch.tensor(hits), max_norm=clip, budget=a.budget)
        if sums is not None:
            info["grad_sq"] = sums.add(params, present="gap" in info)
        info |= {
            "step": step,
            "problems": [r["id"] for r in batch],
            "replies_sha256": hashlib.sha256(
                json.dumps(replies.texts, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest(),
            "reward": sum(map(sum, hits)) / (a.prompts * a.k),
            "answered": sum(answered(t, r) for r, ts in zip(batch, replies.texts, strict=True) for t in ts)
            / (a.prompts * a.k),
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
    if a.end_sample and not (a.out / "end_sample.json").exists():  # n replies to each probe from the final weights
        # saved END_CHUNK probes at a time, each chunk with its own seed, so that a job cut off (a time limit) goes
        # on from the last saved chunk; the snapshot of the final weights is kept until the whole sample is saved
        parts = push.Parts(a.out / "end_sample.parts.json", {"config": config, "chunk": END_CHUNK})
        got = []
        for c in range(0, len(probes), END_CHUNK):
            seed = a.seed * 1_000_003 + 17 + c
            got += parts.get(
                f"probes {c}",
                lambda c=c, seed=seed: sampled(
                    policy,
                    probes[c : c + END_CHUNK],
                    a.end_sample,
                    a.end_max_new or a.max_new,
                    seed,
                    at_once=a.sample_rows,
                ),
            )
        save(a.out / "end_sample.json", {r["id"]: x for r, x in zip(probes, got, strict=True)})
        (a.out / "end_sample.parts.json").unlink()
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
    made["like"] = a.like  # protocol v4 checks the look's --like here
    made |= {"split": hashlib.sha256(a.split.read_bytes()).hexdigest(), "random": a.random, "heat": a.heat}
    parts = push.Parts(a.out, {**made, "n": a.n, "seed": a.seed, "max_new": cfg["max_new"]})
    # each mark is sampled END_CHUNK probes at a time, each chunk with its own seed, saved in a file of its own, so
    # that a job cut off (a time limit) goes on from its last saved chunk; the output file keeps one part a mark
    chunk_file = a.out.with_name(a.out.name + ".chunks.json")
    chunks = push.Parts(chunk_file, {**made, "n": a.n, "seed": a.seed, "max_new": cfg["max_new"], "chunk": END_CHUNK})

    def mark(at: float) -> list:
        got = []
        for c in range(0, len(probes), END_CHUNK):
            seed = (a.seed + int(at)) * 1_000_003 + c
            got += chunks.get(
                f"at {at:g} probes {c}",
                lambda c=c, seed=seed: sampled(policy, probes[c : c + END_CHUNK], a.n, cfg["max_new"], seed, a.heat),
            )
        return got

    for at in a.at:
        with torch.no_grad():
            for i in sums["keep"]:
                params[i].copy_(push.along([mean[i]], rate, at, params[i].device)[0].to(params[i].dtype))
        got = parts.get(f"at {at:g}", lambda at=at: mark(at))
        print(f"at {at:g}: share right {sum(sum(x['right']) for x in got) / len(got) / a.n:.4f}", flush=True)
    parts.get("ids", lambda: [r["id"] for r in probes])
    chunk_file.unlink(missing_ok=True)


def countdown(a: argparse.Namespace) -> None:
    """--n problems of --sizes numbers (3 or 4 by default) from 1 to 99; the target is the value of a random expression
    over all of them, a whole number from 10 to 999 that none of the numbers equals, with no fraction on the way."""
    rng, rows, seen = random.Random(f"countdown/{a.seed}"), [], set()
    while len(rows) < a.n:
        numbers = [rng.randint(1, 99) for _ in range(rng.choice(a.sizes))]
        items = [Fraction(x) for x in numbers]
        while len(items) > 1:
            x, y = (items.pop(rng.randrange(len(items))) for _ in range(2))
            op = rng.choice("+-*/")
            if (op == "-" and x < y) or (op == "/" and y and x < y):
                x, y = y, x
            if op == "/" and (y == 0 or x % y):
                op = "+"
            items.append({"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else x + y}[op])
        target = items[0]
        key = (tuple(sorted(numbers)), target)
        if target.denominator != 1 or not 10 <= target <= 999 or target in numbers or key in seen:
            continue
        seen.add(key)
        name = hashlib.sha256(json.dumps([sorted(numbers), int(target)]).encode()).hexdigest()[:16]
        rows.append({"id": f"cd-{name}", "kind": "countdown", "numbers": numbers, "target": int(target)})
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def numbers(s: str) -> list[int]:
        return sorted({int(x) for x in s.split(",")})

    p = sub.add_parser("countdown")
    p.set_defaults(run=countdown)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[3, 4])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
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
            p.add_argument("--eval-max-new", type=int, default=0, help="also evaluate greedily at this token limit")
            p.add_argument("--sample-rows", type=int, default=128)
            p.add_argument("--budget", type=int, default=32000)
            p.add_argument("--snapshot-every", type=int, default=10)
            p.add_argument("--end-sample", type=int, default=0, help="replies to each probe after the last update")
            p.add_argument("--end-max-new", type=int, default=0, help="final-sample token limit; 0 uses --max-new")
            p.add_argument("--save-final", action="store_true", help="retain the final LoRA adapter and configuration")
            p.add_argument("--sample-at", type=numbers, default=[], help="updates after which the probes are sampled")
            p.add_argument("--sample-n", type=int, default=16, help="replies to each probe at each --sample-at")
            p.add_argument(
                "--shuffle-reward", action="store_true", help="deal the batch's rewards to its replies at random"
            )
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
