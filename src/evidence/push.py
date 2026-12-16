"""The take-off forecast from the starting model's mean push (round 13; exploratory until a protocol version names it).

velocity.py replays a measuring run's gradients one by one, so a batch's noise bends the path it reads. Under plain SGD
the expected path at frozen gradients is a straight line along the mean gradient, so here every measuring run's
gradients are pooled into one mean and the probe is read along that line, at any number of updates (mean_path).

The push grows as the policy moves. Two ways to let it:
  common: every prompt's push grows by one factor (velocity.feedback_take_off's assumption);
  kernel: each prompt's push on each other is measured at the start, from per-prompt gradients (grams), and a prompt's
  speed grows by what the others' pushes gain (take_off).
Nothing is fitted on a training run. Nothing here is in the code id."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from evidence import clock
from evidence.velocity import ProbeItem, load_items, model_reader, refine_items, sequence_logps

PATH_AT = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)  # updates at which the line is read
JACK_AT = (4, 8, 16, 32, 64, 128, 256)  # and for the jackknife's replicates
CHECK, CHECK_AT = 32, (16, 48, 96, 192)  # the kept candidates' check: items, and updates away from SCORE_AT
BLOCKS = 8  # grpo.GradSums'
SCORE_AT = (8, 24, 64, 128, 256)  # where every candidate is scored, so that one that comes to lead is kept


def pooled_mean(cells: Sequence[tuple[dict, int, int]], drop: Sequence[int] = ()) -> list[torch.Tensor]:
    """The mean gradient of one update on B over several measuring runs, weighted by their replies; drop: blocks left
    out of every run (the jackknife, the halves). cells: (noise_sums.pt, the run's updates, its replies an update)."""
    total, replies = None, 0.0
    for sums, updates, n in cells:
        blocks = sums["block_sum"]
        if len(blocks) != BLOCKS:
            raise ValueError(f"a run of {len(blocks)} blocks, not {BLOCKS}")
        for j in range(BLOCKS):
            if j in drop:
                continue
            total = total or [torch.zeros_like(x, dtype=torch.float32) for x in blocks[j]]
            for t, x in zip(total, blocks[j], strict=True):
                t.add_(x, alpha=n)
            replies += n * updates / BLOCKS
    return [t / replies for t in total]


def fewer(cells: Sequence[tuple[dict, int, int]], n: int = 256) -> dict[str, list[torch.Tensor]]:
    """The cost curve's mean gradients, from the run of n replies an update alone: its first and its last eighth,
    quarter and half of the updates, and all of them. Key: updates, then "a" (first) or "b" (last)."""
    (cell,) = [c for c in cells if c[2] == n]
    out = {}
    for blocks in (1, 2, 4, 8):
        name = cell[1] * blocks // BLOCKS
        out[f"{name}a"] = pooled_mean([cell], range(blocks, BLOCKS))
        if blocks < BLOCKS:
            out[f"{name}b"] = pooled_mean([cell], range(BLOCKS - blocks))
    return out


def along(direction: Sequence[torch.Tensor], lr: float, at: float, device=None) -> list[torch.Tensor]:
    """B after `at` updates of plain SGD at rate lr on one unchanging gradient."""
    return [(-lr * at) * x.to(device or x.device) for x in direction]


def read_line(read: Callable, direction, lr: float, marks: Sequence[int], start: np.ndarray, device=None) -> dict:
    """The items' change in log-odds and margin at each mark of the line (items by marks)."""
    moved = np.stack([read(along(direction, lr, m, device)) - start for m in marks], axis=1)
    return {"marks": list(marks), "lr": lr, "items": moved[..., 0].tolist(), "margins": moved[..., 1].tolist()}


class Parts:
    """What main has finished so far, in one JSON file written again (whole, then renamed) after every part, so a job
    that is cut off goes on where it stopped. `made_with` must be the same in both jobs; a file made with anything
    else is refused, never mixed in."""

    def __init__(self, path: Path, made_with: dict):
        self.path, made_with = path, json.loads(json.dumps(made_with))
        self.data = json.loads(path.read_text()) if path.exists() else {"made_with": made_with, "parts": {}}
        if odd := [k for k, v in made_with.items() if self.data["made_with"].get(k) != v]:
            raise ValueError(f"{path}: saved by a job whose {', '.join(odd)} differ; move it away to start again")

    def get(self, name: str, make: Callable):
        """The part if it is saved, else make() saved under the name; as JSON gives it back, either way."""
        if name not in self.data["parts"]:
            self.data["parts"][name] = json.loads(json.dumps(make()))
            half = self.path.with_suffix(".tmp")
            half.write_text(json.dumps(self.data))
            half.replace(self.path)
            print(f"saved: {name}", flush=True)
        return self.data["parts"][name]


def saved_line(
    parts: Parts, name: str, read: Callable, direction, lr: float, marks: Sequence[int], start: np.ndarray, device
) -> dict:
    """read_line, each mark saved as its own part, so that a job cut off loses one reading and not the line."""
    if name in parts.data["parts"]:
        return parts.data["parts"][name]
    one = [parts.get(f"{name}@{m}", lambda m=m: read_line(read, direction, lr, [m], start, device)) for m in marks]
    moved = {w: [[x[0] for x in row] for row in zip(*(o[w] for o in one), strict=True)] for w in ("items", "margins")}
    return parts.get(name, lambda: {"marks": list(marks), "lr": lr, **moved})


def item_grads(policy, params: Sequence[torch.nn.Parameter], items: Sequence[ProbeItem], rows: int = 128):
    """Per item, at the current weights: (log-odds, margin) and the gradients of both on params, as two lists of
    matrices, one per parameter, a row per item, in half precision with each row divided by its scale."""
    device = params[0].device
    values, scales = np.empty((len(items), 2)), torch.ones(2, len(items), device=device)
    made = [[torch.empty(len(items), p.numel(), dtype=torch.float16, device=device) for p in params] for _ in range(2)]
    for i, x in enumerate(items):
        s = sequence_logps(policy, x.prompt, x.paid + x.unpaid, rows)
        n = len(x.paid)
        both = (torch.logsumexp(s[:n], 0) - torch.logsumexp(s[n:], 0), s[:n].max() - s[n:].max())
        for w, value in enumerate(both):
            values[i, w] = float(value.detach())
            g = torch.autograd.grad(value, params, retain_graph=w == 0)
            scale = max(float(max(a.abs().max() for a in g)), 1e-30)
            scales[w, i] = scale
            for m, a in zip(made[w], g, strict=True):
                m[i] = (a.float() / scale).flatten().half()
    return values, made, scales


def dots(a: Sequence[torch.Tensor], a_scale, b: Sequence[torch.Tensor], b_scale) -> np.ndarray:
    """The rows' dot products over all parameters, one parameter at a time."""
    total = sum((x.float() @ y.float().T).double() for x, y in zip(a, b, strict=True))
    return (total * a_scale.double()[:, None] * b_scale.double()[None]).cpu().numpy()


def grams(policy, params, items: Sequence[ProbeItem], means: Sequence[Sequence[torch.Tensor]], rows: int = 128) -> dict:
    """What take_off needs: ql[i, j], the margin of item i against the log-odds of item j; ll, log-odds against
    log-odds; and per mean gradient m (the pooled one, then its replicates) -g_m against each (q_push, l_push), the
    first-order speed per unit of rate."""
    values, (l_rows, q_rows), (l_scale, q_scale) = item_grads(policy, params, items, rows)
    flat = [torch.stack([-m[i].flatten().to(p.device) for m in means]) for i, p in enumerate(params)]
    one = torch.ones(len(means), device=params[0].device)
    return {
        "start": values,
        "ql": dots(q_rows, q_scale, l_rows, l_scale),
        "ll": dots(l_rows, l_scale, l_rows, l_scale),
        "q_push": dots(flat, one, q_rows, q_scale),
        "l_push": dots(flat, one, l_rows, l_scale),
    }


@functools.lru_cache(maxsize=64)
def rate_table(gate: float, g: int) -> np.ndarray:
    """clock.gated_rate, kept: take_off reads it at every step."""
    return clock.gated_rate(gate, g)


def push_of(logodds: np.ndarray, gate: float, g: int) -> np.ndarray:
    """Each prompt's push along its log-odds' gradient, per reply: with a share `gate` of the replies passing the base
    reward and P = sigmoid(log-odds) of those paid, gate P(1 - P) times the advantage of a paid reply over a passing
    unpaid one (clock.gated_rate)."""
    e = np.exp(-np.abs(logodds))
    return gate * np.interp(logodds, clock.LOGITS, rate_table(round(gate, 3), g)) * e / (1 + e) ** 2


def line_at(marks: Sequence[int], change: np.ndarray, s: float) -> np.ndarray:
    """The items' change after s updates along the line: straight between marks, and past the last at the mean speed."""
    t = np.array([0, *marks], dtype=float)
    if s >= t[-1]:
        return change[:, -1] * s / t[-1]
    y = np.concatenate([np.zeros((len(change), 1)), change], axis=1)
    j = int(np.searchsorted(t, s, side="right"))
    return y[:, j - 1] + (y[:, j] - y[:, j - 1]) * (s - t[j - 1]) / (t[j] - t[j - 1])


def slope_at(marks: Sequence[float], change: np.ndarray, s: float) -> np.ndarray:
    """The items' slope on the line at s: the changes between marks, joined at the marks' midpoints so that it does not
    jump; before the first midpoint the first one, and past the last mark the last."""
    t = np.array([0, *marks], dtype=float)
    y = np.concatenate([np.zeros((len(change), 1)), change], axis=1)
    slopes, mid = np.diff(y, axis=1) / np.diff(t), (t[1:] + t[:-1]) / 2
    j = int(np.clip(np.searchsorted(mid, s), 1, len(mid) - 1))
    w = float(np.clip((s - mid[j - 1]) / (mid[j] - mid[j - 1]), 0, 1))
    return (1 - w) * slopes[:, j - 1] + w * slopes[:, j]


def take_off(
    gram: dict,
    path: dict,
    lr: float,
    share: float,
    tokens: float,
    gate: float,
    g: int,
    rule: str = "kernel",
    horizon: float = 900.0,
    step: float = 0.1,
    which: int = 0,
) -> dict:
    """When each unpaid item's margin crosses 0, at rate lr, and the median over them.

    To first order item i's margin moves at v_i + lr·share/tokens · mean_j ql[i, j] (b_j(t) - b_j(0)): v_i is measured
    (gram's q_push, every source of push in it), and only the growth of the paid replies' push b (push_of) is modelled.
    The probe's items stand for the training prompts, share of all prompts have replies of both kinds, and the loss
    divides by the batch's reply tokens (`tokens` a reply). An item is not a training prompt, so j = i is left out.
    The log-odds move the same way with ll.

    The line's bend enters twice. Reading: with S = sum u / sum v over the items that rise at the start (u: first-order
    change so far; items with v <= 0 would make the sums meaningless), the change is line(S) + (u - v S)·bend(S),
    bend(S) the rising items' mean change on the line over its first-order size. Pushing: the log-odds' gradients carry
    the push, and where the line bends they have changed by its slope there over its slope at the start, so every speed
    is multiplied by that ratio (at least 0). If the gradient keeps its direction, "common" is exactly the change of
    time R = sum b_j(S) y_j'(S) / sum b_j(0) y_j'(0), y_j the log-odds on the line.

    Two precisions: the model runs in bfloat16, where a change too small to move a rounded activation does not show, so
    that near the start the line reads far less change than there is. The gradients do not lose it: they pass through
    the rounding. So the slopes that scale the push come from path["slopes"], the same line read in float32 (items'
    log-odds at its own marks), and its slope at the start is the gradients' own, l_push. What is read, the log-odds and
    the margins, stays the line's in the dtype the model runs in. Without "slopes" the line's own are used, which is
    right only for a line read without rounding.

    rule: "frozen" (no growth), "common" (every item's speed times the prompts' mean push over its start's), "row"
    (the kernel's row means: what a prompt gains depends on the batch's total push only) or "kernel". which: the mean
    gradient's index in gram (0 the pooled one)."""
    start = np.asarray(gram["start"])
    x0, m0 = start[:, 0], start[:, 1]
    n = len(x0)
    vq, vl = lr * np.asarray(gram["q_push"])[which], lr * np.asarray(gram["l_push"])[which]
    qs, xs = np.asarray(path["margins"]), np.asarray(path["items"])
    off = (1 - np.eye(n)) * n / (n - 1)
    # "row": what an item gains depends on the batch's total push alone, its own left out of it as in "kernel"
    kq, kl = (lr * share / tokens * np.asarray(gram[k]) * off for k in ("ql", "ll"))
    if rule == "row":
        kq, kl = (np.repeat(k.sum(1, keepdims=True) / (n - 1), n, axis=1) * (1 - np.eye(n)) for k in (kq, kl))
    marks = np.asarray(path["marks"], dtype=float) * path.get("lr", lr) / lr  # the line was read at its own rate
    b0 = push_of(x0, gate, g)
    uq, ul = np.zeros(n), np.zeros(n)
    need = -m0
    crossed = np.where(need <= 0, 0.0, np.inf)
    before, t, speed_up = np.zeros(n), 0.0, []
    common = rule in ("frozen", "common")
    upq, upx = vq > 0, vl > 0  # the items that rise at the start: the progress S and the bend are read on them
    if not upq.any() or not upx.any():
        raise ValueError("no item rises at the start")

    def along_line(u: np.ndarray, v: np.ndarray, up: np.ndarray, s: float, change: np.ndarray) -> np.ndarray:
        y = line_at(marks, change, s)
        if common or s <= 0:
            return y if common else u
        return y + (u - v * s) * float(y[up].mean() / (v[up].mean() * s))

    exact = path.get("slopes")
    sx = np.asarray(exact["items"]) if exact else xs
    sm = np.asarray(exact["marks"], dtype=float) * exact.get("lr", lr) / lr if exact else marks
    slope0 = vl if exact else slope_at(sm, sx, 0.0)
    s, b = 0.0, b0
    while t < horizon and np.isinf(crossed).any():
        slope = slope_at(sm, sx, s) if s > 0 else slope0
        if common:  # F1's ratio: the gradient along the line over its start's
            grown = max(float((b * slope).sum() / (b0 * slope0).sum()), 0.0)
            s += step * (grown if rule == "common" else 1.0)
            speed_up.append(grown if rule == "common" else 1.0)
        else:
            bent = max(float(slope[upx].mean() / slope0[upx].mean()), 0.0)
            dq, dl = bent * (vq + kq @ (b - b0) / n), bent * (vl + kl @ (b - b0) / n)
            uq, ul = uq + step * dq, ul + step * dl
            s = max(float(uq[upq].sum() / vq[upq].sum()), 0.0)
            speed_up.append(float(dq[upq].sum() / vq[upq].sum()))
        now = along_line(uq, vq, upq, s, qs)
        b = push_of(x0 + along_line(ul, vl, upx, s, xs), gate, g)
        hit = np.isinf(crossed) & (now >= need)
        crossed[hit] = t + step * ((need - before) / np.where(now > before, now - before, 1.0))[hit].clip(0, 1)
        before, t = now, t + step
    unpaid = need > 0
    mid = float(np.median(crossed[unpaid]))
    at = min(int((mid if math.isfinite(mid) else horizon) / step), len(speed_up) - 1) if speed_up else None
    return {
        "updates": mid if math.isfinite(mid) else "no take-off",
        "items": [float(c) if math.isfinite(c) else None for c in crossed],
        "speed_up": speed_up[at] if at is not None else None,
    }


def structure(gram: dict, share: float, tokens: float, gate: float, g: int) -> dict:
    """How near the measured kernel is to one common factor. modelled: the mean first-order speed the paid push gives
    at the start over the measured one (the rest is the base reward's and the other prompts'); own: the share of a
    prompt's push on itself if it is trained on, against one batch-mean push of the others; rank_one: the share of
    ql's squared entries (off the diagonal) in its best rank-one fit; row: the share in its row means."""
    ql, v = np.asarray(gram["ql"]), np.asarray(gram["q_push"])[0]
    b0 = push_of(np.asarray(gram["start"])[:, 0], gate, g)
    n = len(b0)
    off = ql * (1 - np.eye(n))
    pred = share / tokens * off @ b0 / (n - 1)
    total = float((off**2).sum())
    values = np.linalg.svd(off, compute_uv=False)
    return {
        "modelled": float(pred.mean() / v.mean()),
        "correlation": float(np.corrcoef(pred, v)[0, 1]),
        "mean_diagonal_over_off": float(np.diag(ql).mean() / (off.sum() / (n * (n - 1)))),
        "rank_one": float(values[0] ** 2 / total),
        "row": float((off.sum(1) ** 2).sum() / (n - 1) / total),
        "effective_rank": float((values**2).sum() ** 2 / (values**4).sum()),
        "negative": float((off < 0).sum() / (n * (n - 1))),
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    from evidence import curve
    from evidence.lm import Policy
    from evidence.models import resolve
    from evidence.prompt import STARTED, messages

    ap = argparse.ArgumentParser(prog="python -m evidence.push", description="the starting model's push, measured")
    ap.add_argument("--task", required=True)
    ap.add_argument("--files", required=True, help="the setting's pass files (a glob)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--cells", nargs="+", required=True, help="the level's measuring runs' folders (the base reward)")
    ap.add_argument("--items", required=True, help="velocity's items --paid-too file, every candidate kept")
    ap.add_argument("--lr", type=float, required=True, help="the plain SGD rate the line's marks are counted at")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True, help="a folder")
    a = ap.parse_args(argv)
    pattern = Path(a.files)
    files = sorted(pattern.parent.glob(pattern.name))
    if not json.loads(Path(a.items).read_text()).get("paid_too"):
        raise ValueError(f"{a.items}: made without --paid-too")
    cells, tokens, seeds = [], [], set()
    for folder in map(Path, a.cells):
        config = json.loads((folder / "config.json").read_text())
        want = {"task": a.task, "model": a.model, "top_k": a.level, "lr": 0.0}
        if odd := [k for k, v in want.items() if config.get(k) != v]:
            raise ValueError(f"{folder}: its {', '.join(odd)} differ")
        if config.get("dither") or config.get("reward_noise"):
            raise ValueError(f"{folder}: not the base reward")
        n, updates = config["k"] * config["prompts"], json.loads((folder / "noise.json").read_text())["updates"]
        steps = [json.loads(x) for x in (folder / "steps.jsonl").read_text().splitlines()]
        tokens += [(n, x["tokens"]) for x in steps]
        seeds.add(config["seed"])
        sums = torch.load(folder / "noise_sums.pt")
        cells.append(({"block_sum": sums["block_sum"], "keep": sums["keep"]}, updates, n))
    if len(seeds) != 1 or len({tuple(c[0]["keep"]) for c in cells}) != 1:
        raise ValueError("the measuring runs hold different adapters")
    seed, keep = seeds.pop(), cells[0][0]["keep"]
    policy = Policy.load(resolve(a.model), dtype=getattr(torch, a.dtype))
    params = [p.requires_grad_(False) for p in policy.add_lora(seed=seed)]
    b_params = [params[i] for i in keep]
    render = lambda x: policy.render(messages(x)) + STARTED  # noqa: E731
    items, every = load_items(a.items, a.task, files, a.level, render)
    mean, left_out = pooled_mean(cells), [pooled_mean(cells, [j]) for j in range(BLOCKS)]
    few = fewer(cells)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last = time.time()

    def lap(what: str) -> None:
        nonlocal last
        print(f"{what}: {time.time() - last:.0f} s", flush=True)
        last = time.time()

    made_with = {
        **{k: getattr(a, k) for k in ("task", "model", "level", "lr", "dtype")},
        "cells": [[str(c), u, n] for c, (_, u, n) in zip(a.cells, cells, strict=True)],
        "items": hashlib.sha256(Path(a.items).read_bytes()).hexdigest(),
        "marks": [PATH_AT, JACK_AT, CHECK_AT, SCORE_AT],
    }
    parts = Parts(out / f"push_k{a.level}.parts.json", made_with)

    # the push matrix first: it reads the candidates likely at the start, and needs no line
    def matrix() -> bool:
        for p in b_params:
            p.requires_grad_(True)
        gram = grams(policy, b_params, items, [mean, *left_out, *few.values()], a.rows)
        for p in b_params:
            p.requires_grad_(False)
        torch.cuda.empty_cache()
        np.savez(out / f"grams_k{a.level}.npz", keys=np.array([x.key for x in items]), **gram)
        return True

    if not (out / f"grams_k{a.level}.npz").exists():
        parts.data["parts"].pop("matrix", None)
    parts.get("matrix", matrix)
    lap("the push matrix")

    def refined() -> list:
        shadows = [along(mean, a.lr, m, policy.device) for m in SCORE_AT]
        return [[x.paid, x.unpaid] for x in refine_items(policy, b_params, items, every, shadows, a.rows)]

    kept = parts.get("candidates_kept", refined)
    items = [ProbeItem(x.key, x.prompt, paid, unpaid, x.logit) for x, (paid, unpaid) in zip(items, kept, strict=True)]
    lap(f"every candidate scored at {len(SCORE_AT)} points")
    read = model_reader(policy, b_params, items, a.rows)
    start = np.array(parts.get("start", lambda: read([torch.zeros_like(p) for p in b_params]).tolist()))

    def line(name: str, direction, marks: Sequence[int]) -> dict:
        return saved_line(parts, name, read, direction, a.lr, marks, start, policy.device)

    result = {
        "task": a.task,
        "model": a.model,
        "dtype": a.dtype,
        "level": a.level,
        "lr": a.lr,
        "cells": [str(c) for c in a.cells],
        "replies": sum(u * n for _, u, n in cells),
        "tokens": float(sum(n * t for n, t in tokens) / sum(n for n, _ in tokens)),
        "share": len(items) / curve.PROBE,
        "keys": [x.key for x in items],
        "start_items": start[:, 0].tolist(),
        "start_margins": start[:, 1].tolist(),
    }
    target = out / f"push_k{a.level}.json"
    partial = out / f"push_k{a.level}.partial.json"  # readable by itself as soon as the pooled line is in
    result["path"] = line("path", mean, PATH_AT)
    partial.write_text(json.dumps(result, indent=1) + "\n")
    result["path_jack"] = [line(f"path_jack_{j}", m, JACK_AT) for j, m in enumerate(left_out)]
    # what is left of the noise in the pooled mean bends the line too: the line on each half of the updates shows by
    # how much (twice the noise)
    result["path_halves"] = [line(f"path_half_{k}", pooled_mean(cells, range(k, BLOCKS, 2)), JACK_AT) for k in (0, 1)]
    # the cost curve: the line from fewer batches (gram's q_push rows after the pooled mean and its replicates)
    result["path_few"] = {k: line(f"path_few_{k}", m, JACK_AT) for k, m in few.items()}

    # the kept candidates' check, at points that did not choose them
    def check(x: Sequence[ProbeItem]) -> dict:
        r = model_reader(policy, b_params, x[:CHECK], a.rows)
        return read_line(r, mean, a.lr, CHECK_AT, r([torch.zeros_like(p) for p in b_params]), policy.device)

    result["candidates"] = {
        name: parts.get(f"check_{name}", lambda x=x: check(x)) for name, x in (("kept", items), ("all", every))
    }
    lap("the line and its replicates")
    # the slopes that scale the push, without the rounding (take_off): the pooled line and its halves in float32
    if a.dtype != "float32":
        del policy, params, b_params, read
        torch.cuda.empty_cache()
        policy = Policy.load(resolve(a.model), dtype=torch.float32)
        params = [p.requires_grad_(False) for p in policy.add_lora(seed=seed)]
        read = model_reader(policy, [params[i] for i in keep], items, a.rows)
        zero = np.array(parts.get("start_float32", lambda: read([torch.zeros_like(params[i]) for i in keep]).tolist()))
        lines = {"slopes": (mean, PATH_AT)} | {
            f"slopes_half_{k}": (pooled_mean(cells, range(k, BLOCKS, 2)), JACK_AT) for k in (0, 1)
        }
        for name, (m, marks) in lines.items():
            result[name] = saved_line(parts, name, read, m, a.lr, marks, zero, policy.device)
            lap(f"float32: {name}")
    target.write_text(json.dumps(result, indent=1) + "\n")
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
