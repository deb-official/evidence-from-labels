"""Protocol v3's second-order check (round 6; PROTOCOL.md section 4): the rewarded log-odds' velocity on the starting
model, read before the lock.

The probe: per level k, the mean over the level's probe yes items (a cut, both classes non-empty, a positive gap) of the
paid class's log-odds against the rest, over each class's most probable candidates (kept_candidates); q_k, its gradient
on LoRA's B at the measuring adapter (A's is exactly 0 at B = 0).

The replay: a measuring run's per-update gradients on B (grpo.GradSums, grads/), fed in order to a trained cell's own
optimizer acting on a shadow copy of B that starts at 0; at eight marks the probe is read with B set to the shadow. The
gradients are all drawn at the start: the replay holds the optimizer's first steps, momentum, the clip and the curvature
along the accumulated step, noise included, and leaves out every change of the gradients as the model moves.

V1, the first-order velocity, from the measuring run's block sums; and R0, the scope check, on the replays' N ratios
(no model). Nothing here is in the code id: the measuring runs and the training runs do not import it."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

KEEP, CAP = 1e-3, 64  # each class's kept candidates hold all but KEEP of its mass, at most CAP of them
MARKS = 8  # the replay reads the probe at MARKS evenly spaced updates
SCOPE_FACTOR = 1.25  # R0: the replay's N ratios within this factor of the first-order form


def logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.exp(a - m).sum()))


def kept_candidates(lp: np.ndarray, paid: np.ndarray, keep: float = KEEP, cap: int = CAP) -> tuple[np.ndarray, ...]:
    """The indices kept in the paid class and in the unpaid class: each class's most probable candidates (ties by
    index), as few as hold at least 1 - keep of the class's mass, at most cap."""
    out = []
    for mask in (paid, ~paid):
        idx = np.flatnonzero(mask)
        if not len(idx):
            raise ValueError("a class with no candidate")
        order = idx[np.lexsort((idx, -lp[idx]))]
        w = np.exp(lp[order] - logsumexp(lp[order]))
        n = int(np.searchsorted(np.cumsum(w), 1 - keep - 1e-12)) + 1
        out.append(order[: min(n, cap, len(order))])
    return tuple(out)


@dataclass
class ProbeItem:
    """One probe yes item at one level: its prompt (up to the reply, STARTED included), its kept paid and unpaid
    quotes, and the starting log-odds over all its candidates (clock.item_inputs' logit)."""

    key: str
    prompt: str
    paid: list[str]
    unpaid: list[str]
    logit: float


def probe_items(
    task: str, files: Sequence, levels: Sequence[int], render: Callable[[object], str]
) -> dict[int, list[ProbeItem]]:
    """Per level, the probe items the clock integrates (clock.family_a's reading of the passes): an item read by
    regime.read_candidates, its paid set at k (clock.paid_sets on the label reward), a cut with both classes non-empty
    and a positive gap. render(item) gives the prompt up to the reply (the passes': policy.render(messages(x)) +
    STARTED)."""
    import gzip

    from evidence import clock, curve, regime

    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", task)}
    cand = curve.Rewards(task, "dev")
    out: dict[int, list[ProbeItem]] = {k: [] for k in levels}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                x = xs.get((d["note"], d.get("label", d.get("code"))))
                if x is None:
                    raise ValueError(f"{f}: an item the probe does not hold")
                got = regime.read_candidates(d, x, cand)
                if got is None:
                    continue
                lp, scored = got
                quotes = list(dict.fromkeys(" ".join(x.note.text[a:b].split()) for a, b in d["spans"]))
                if len(quotes) != len(lp):
                    raise ValueError(f"{f}: {len(quotes)} quotes for {len(lp)} log-probabilities")
                sets = clock.paid_sets(scored["plant"][0], levels)
                prompt = render(x)
                for k in levels:
                    r = clock.item_inputs(lp, sets[k])
                    if r is None or r["gap"] <= 0:
                        continue
                    kp, ku = kept_candidates(lp, sets[k])
                    key = f"{x.note.id}\t{x.label}"
                    out[k].append(ProbeItem(key, prompt, [quotes[i] for i in kp], [quotes[i] for i in ku], r["logit"]))
    return out


def sequence_logps(policy, prompt: str, quotes: Sequence[str], rows: int = 32) -> torch.Tensor:
    """Each quote's log-probability as the whole reply after the prompt (' "<quote>"' and the end token, as
    curve.logprobs scores it), with a graph if grad is on; rows quotes per forward pass."""
    ids, att = policy.encode([prompt])
    replies = policy.tok([' "' + q + '"' for q in quotes], add_special_tokens=False).input_ids
    seqs = [[*r, policy.stop] for r in replies]
    out = []
    for i in range(0, len(seqs), rows):
        part = seqs[i : i + rows]
        width = max(len(s) for s in part)
        reply = torch.tensor([s + [policy.stop] * (width - len(s)) for s in part], device=policy.device)
        mask = torch.tensor([[j < len(s) for j in range(width)] for s in part], device=policy.device)
        n = len(part)
        flat = policy.logprobs(ids.expand(n, -1), att.expand(n, -1), reply, mask).float()
        out += [p.sum() for p in flat.split(mask.sum(1).tolist())]
    return torch.stack(out)


def class_logodds(policy, item: ProbeItem, rows: int = 32) -> float:
    """The item's paid class's log-odds against the rest over its kept candidates, at the current weights."""
    with torch.no_grad():
        s = sequence_logps(policy, item.prompt, item.paid + item.unpaid, rows)
    n = len(item.paid)
    return float(torch.logsumexp(s[:n], 0) - torch.logsumexp(s[n:], 0))


def probe_scalar(policy, items: Sequence[ProbeItem], rows: int = 32) -> float:
    """The level's mean log-odds over its items, forward only."""
    return float(np.mean([class_logodds(policy, x, rows) for x in items]))


def probe_grad(policy, params: Sequence[torch.nn.Parameter], items: Sequence[ProbeItem], rows: int = 32):
    """The level's mean log-odds and its gradient on params (LoRA's B). The log-odds' gradient is the paid class's
    softmax-weighted gradients less the unpaid class's, so the weights come from a forward pass and the backward runs
    over rows quotes at a time. Gives (value, [gradient per param])."""
    for p in params:
        p.grad = None
    values = []
    policy.model.train()  # only so that gradient checkpointing, if it is on, is used
    try:
        for x in items:
            with torch.no_grad():
                s = sequence_logps(policy, x.prompt, x.paid + x.unpaid, rows)
            n = len(x.paid)
            values.append(float(torch.logsumexp(s[:n], 0) - torch.logsumexp(s[n:], 0)))
            coef = torch.cat([torch.softmax(s[:n], 0), -torch.softmax(s[n:], 0)]) / len(items)
            quotes = x.paid + x.unpaid
            for i in range(0, len(quotes), rows):
                part = sequence_logps(policy, x.prompt, quotes[i : i + rows], rows)
                (coef[i : i + rows] * part).sum().backward()
    finally:
        policy.model.eval()
    grads = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    for p in params:
        p.grad = None
    return float(np.mean(values)), grads


def marks_of(updates: int, marks: int = MARKS) -> list[int]:
    """The replay's marks: updates/marks, 2·updates/marks, ..., updates."""
    if updates % marks:
        raise ValueError(f"{updates} updates do not split into {marks} marks")
    return [updates * j // marks for j in range(1, marks + 1)]


def load_grads(folder: object) -> list[Path]:
    """A measuring run's saved per-update gradients, in order (grads/0000.pt, ...)."""
    files = sorted((Path(folder) / "grads").glob("*.pt"))
    if not files or [int(f.stem) for f in files] != list(range(len(files))):
        raise ValueError(f"{folder}: grads/ does not hold updates 0 to {len(files) - 1} in order")
    return files


def make_optimizer(shadow: Sequence[torch.nn.Parameter], optimizer: str, lr: float) -> torch.optim.Optimizer:
    """As train.py builds it: plain SGD at lr, or AdamW at lr with no weight decay (torch's betas and eps)."""
    if optimizer == "sgd":
        return torch.optim.SGD(shadow, lr=lr)
    if optimizer == "adamw":
        return torch.optim.AdamW(shadow, lr=lr, weight_decay=0.0)
    raise ValueError(f"optimizer {optimizer}")


def rollout(
    read: Callable[[list[torch.Tensor]], float],
    shapes: Sequence[torch.Tensor],
    files: Sequence,
    optimizer: str,
    lr: float,
    clip: float,
    q: Sequence[torch.Tensor],
    marks: Sequence[int] | None = None,
    skip_block: int | None = None,
    blocks: int = 8,
) -> dict:
    """The replay: the saved per-update gradients (files, one list of tensors per update, in the order of shapes) fed
    to the optimizer on a shadow of B that starts at 0; an update whose gradient is all zero (no mixed group) is skipped
    as grpo.update skips it, and still counts as an update. clip > 0 clips the gradient's norm as grpo.update does. At
    each mark (an update count; all of them by default) read(shadow) gives the probe at B = shadow, and the linear part
    is q·shadow. skip_block drops one of `blocks` blocks of consecutive updates (the jackknife; the marks are then
    counted in updates replayed). Gives {"marks", "change", "linear", "start", "steps_taken"}."""
    dev = q[0].device
    shadow = [torch.nn.Parameter(torch.zeros_like(s, dtype=torch.float32, device=dev)) for s in shapes]
    opt = make_optimizer(shadow, optimizer, lr)
    per = len(files) // blocks
    order = [t for t in range(len(files)) if skip_block is None or t // per != skip_block]
    marks = list(marks) if marks is not None else [len(order)]
    start = read([torch.zeros_like(s) for s in shadow])
    out: dict = {"marks": marks, "change": [], "linear": [], "start": start, "steps_taken": 0}
    for n, t in enumerate(order, 1):
        g = torch.load(files[t])
        if any(bool(x.any()) for x in g):
            for s, x in zip(shadow, g, strict=True):
                s.grad = x.to(dev, torch.float32)
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(shadow, clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            out["steps_taken"] += 1
        if n in marks:
            now = [s.detach() for s in shadow]
            out["change"].append(read(now) - start)
            out["linear"].append(float(sum((a * b).sum() for a, b in zip(q, now, strict=True))))
    return out


def model_reader(policy, b_params: Sequence[torch.nn.Parameter], items: Sequence[ProbeItem], rows: int = 32):
    """read(shadow) for rollout: the probe with LoRA's B set to the shadow, B put back to 0 afterwards."""

    def read(shadow: list[torch.Tensor]) -> float:
        with torch.no_grad():
            for p, s in zip(b_params, shadow, strict=True):
                p.copy_(s.to(p.dtype))
        try:
            return probe_scalar(policy, items, rows)
        finally:
            with torch.no_grad():
                for p in b_params:
                    p.zero_()

    return read


def first_order_velocity(
    q: Sequence[torch.Tensor],
    sums: dict,
    optimizer: str,
    lr: float,
    eps: float = 1e-8,
    drop: int | None = None,
) -> float:
    """V1, nats per update: −lr·Σ q·m̂ under SGD, −lr·Σ q_j m̂_j/(√v̂_j + eps) under AdamW, with m̂ = S/T and v̂ = Q/T
    from a measuring run's block sums on B (noise_sums.pt's block_sum, block_sum_sq at its keep indices); drop leaves
    one block out (the jackknife)."""
    keep, blocks = sums["keep"], len(sums["block_sum"])
    use = [j for j in range(blocks) if j != drop]
    per = sums["updates"] // blocks
    t = per * len(use)
    total = 0.0
    for qi, i in zip(q, keep, strict=True):
        s = sum(sums["block_sum"][j][i] for j in use).to(qi.device, torch.float32)
        m = s / t
        if optimizer == "sgd":
            total += float((qi * m).sum())
        else:
            v = sum(sums["block_sum_sq"][j][i] for j in use).to(qi.device, torch.float32) / t
            total += float((qi * m / (v.sqrt() + eps)).sum())
    return -lr * total


def jackknife(values: Sequence[float], full: float) -> dict:
    """The leave-one-block-out jackknife of a positive estimate on the log scale: se_log, a 90% interval (Student's t
    with blocks − 1 degrees, clock.JACK_Z), and whether every replicate is positive."""
    from evidence.clock import JACK_Z

    positive = all(v > 0 for v in values) and full > 0
    if not positive:
        return {"se_log": None, "interval": None, "all_positive": False}
    logs = np.log(values)
    n = len(values)
    se = math.sqrt((n - 1) / n * float(((logs - logs.mean()) ** 2).sum()))
    return {
        "se_log": se,
        "interval": [full * math.exp(-JACK_Z * se), full * math.exp(JACK_Z * se)],
        "all_positive": True,
    }


def scope_check(cells: dict, b: float) -> dict:
    """R0 (PROTOCOL.md section 4), with no model. cells: per optimizer ("sgd", "adamw") and N (64, 256, 1024) the
    replay's velocity "v" (change at the last mark over the updates) and its jackknife "se_log". The replay's N ratio
    T(N)/T(256) = V(256)/V(N) against the first-order form (SGD 1; AdamW clock.noise_curve at b): within SCOPE_FACTOR
    at both N for both optimizers, "passed"; otherwise that optimizer's replay ratios are its fourth N form. Under SGD,
    a velocity at N = 64 not above 0 in every jackknife replicate asks for a lower rate."""
    from evidence.clock import JACK_Z, N_SIZES, noise_curve

    forms = {
        "sgd": dict.fromkeys((f"N{n}" for n in N_SIZES), 1.0),
        "adamw": noise_curve(b) if math.isfinite(b) else None,
    }
    out: dict = {"factor": SCOPE_FACTOR}
    for opt, by_n in cells.items():
        base = by_n.get(256) or {}
        rows = {}
        for n in N_SIZES:
            c = by_n.get(n) or {}
            ok = (base.get("v") or 0) > 0 and (c.get("v") or 0) > 0
            ratio = base["v"] / c["v"] if ok else None
            se = math.hypot(base.get("se_log") or 0.0, c.get("se_log") or 0.0) if ok else None
            want = (forms.get(opt) or {}).get(f"N{n}")
            rows[f"N{n}"] = {
                "ratio": ratio,
                "interval": [ratio * math.exp(-JACK_Z * se), ratio * math.exp(JACK_Z * se)] if ok else None,
                "first_order": want,
                "within": ok and want is not None and abs(math.log(ratio / want)) <= math.log(SCOPE_FACTOR),
            }
        out[opt] = {"ratios": rows, "passed": all(r["within"] for r in rows.values())}
        if opt == "sgd":
            out[opt]["lower_rate"] = not (by_n.get(64) or {}).get("all_positive", False)
    out["passed"] = all(out[o]["passed"] for o in cells) and not (out.get("sgd") or {}).get("lower_rate", False)
    out["branch"] = "second-order check passed" if out["passed"] else "replay form"
    return out


def drag(change: float, linear: float) -> float | None:
    """The drag's share at a mark: 1 − change/linear (the curvature's share of the linear velocity, signed)."""
    return 1 - change / linear if linear else None


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m evidence.velocity", description="protocol v3's second-order check")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("probe", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--files", required=True, help="the setting's pass files (a glob)")
        p.add_argument("--model", required=True)
        p.add_argument("--rows", type=int, default=32)
        p.add_argument("--checkpointing", action="store_true")
        p.add_argument("--out", required=True)
    probe = sub.choices["probe"]
    probe.add_argument("--levels", required=True, help="comma-separated levels")
    probe.add_argument("--seed", type=int, required=True, help="the measuring runs' adapter seed")
    replay = sub.choices["replay"]
    replay.add_argument("--level", type=int, required=True)
    replay.add_argument("--cell", required=True, help="the measuring run's folder")
    replay.add_argument("--q", required=True, help="the probe's q file for the level")
    replay.add_argument("--optimizer", choices=("sgd", "adamw"), required=True)
    replay.add_argument("--lr", type=float, required=True)
    replay.add_argument("--clip", type=float, required=True)
    scope = sub.add_parser("scope", help="R0 from the replays' files (no model)")
    scope.add_argument("--replays", nargs="+", required=True)
    scope.add_argument("--noise", required=True, help="noise_scale.json")
    scope.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.command == "scope":
        cells: dict = {}
        for f in a.replays:
            r = json.loads(Path(f).read_text())
            cells.setdefault(r["optimizer"], {})[r["n"]] = {
                "v": r["v_roll"],
                "se_log": r["jackknife"]["se_log"],
                "all_positive": r["jackknife"]["all_positive"],
            }
        noise = json.loads(Path(a.noise).read_text())
        Path(a.out).write_text(json.dumps(scope_check(cells, noise["b"]), indent=1) + "\n")
        return
    from evidence.lm import Policy
    from evidence.models import resolve
    from evidence.prompt import STARTED, messages

    pattern = Path(a.files)
    files = sorted(pattern.parent.glob(pattern.name))
    policy = Policy.load(resolve(a.model))
    if a.checkpointing:
        policy.model.gradient_checkpointing_enable({"use_reentrant": False})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def render(x) -> str:
        return policy.render(messages(x)) + STARTED

    if a.command == "probe":
        levels = [int(k) for k in a.levels.split(",")]
        params = [p.requires_grad_(True) for p in policy.add_lora(seed=a.seed)]
        b_params = [p for p in params if not p.detach().any()]
        items = probe_items(a.task, files, levels, render)
        for k in levels:
            value, q = probe_grad(policy, b_params, items[k], a.rows)
            torch.save([x.cpu() for x in q], out / f"q_k{k}.pt")
            info = {"level": k, "items": len(items[k]), "value": value, "seed": a.seed}
            info["clock_logit"] = float(np.mean([x.logit for x in items[k]])) if items[k] else None
            info["kept"] = int(sum(len(x.paid) + len(x.unpaid) for x in items[k]))
            (out / f"probe_k{k}.json").write_text(json.dumps(info, indent=1) + "\n")
        return
    cell = Path(a.cell)
    config = json.loads((cell / "config.json").read_text())
    if config.get("top_k") != a.level or config.get("lr") != 0.0:
        raise ValueError(f"{cell}: not a measuring run at level {a.level}")
    params = [p.requires_grad_(False) for p in policy.add_lora(seed=config["seed"])]
    sums = torch.load(cell / "noise_sums.pt")
    sums["updates"] = json.loads((cell / "noise.json").read_text())["updates"]
    b_params = [params[i] for i in sums["keep"]]
    q = [x.to(policy.device) for x in torch.load(a.q)]
    items = probe_items(a.task, files, [a.level], render)[a.level]
    read = model_reader(policy, b_params, items, a.rows)
    grads = load_grads(cell)
    if len(grads) != sums["updates"]:
        raise ValueError(f"{cell}: {len(grads)} saved gradients for {sums['updates']} updates")
    full = rollout(read, b_params, grads, a.optimizer, a.lr, a.clip, q, marks_of(len(grads)))
    blocks = len(sums["block_sum"])
    per = len(grads) // blocks
    jack = [
        rollout(read, b_params, grads, a.optimizer, a.lr, a.clip, q, skip_block=j, blocks=blocks)["change"][-1]
        / (len(grads) - per)
        for j in range(blocks)
    ]
    v_roll = full["change"][-1] / len(grads)
    v1 = first_order_velocity(q, sums, a.optimizer, a.lr)
    v1_jack = [first_order_velocity(q, sums, a.optimizer, a.lr, drop=j) for j in range(blocks)]
    result = {
        "cell": str(cell),
        "level": a.level,
        "n": config["k"] * config["prompts"],
        "g": config["k"],
        "optimizer": a.optimizer,
        "lr": a.lr,
        "clip": a.clip,
        "items": len(items),
        "replay": full,
        "v_roll": v_roll,
        "v_lin": full["linear"][-1] / len(grads),
        "v1": v1,
        "drag": drag(full["change"][-1], full["linear"][-1]),
        "jackknife": jackknife(jack, v_roll) | {"values": jack},
        "v1_jackknife": jackknife(v1_jack, v1) | {"values": v1_jack},
    }
    (out / f"replay_{a.optimizer}_k{a.level}_g{config['k']}_n{result['n']}_lr{a.lr:g}.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
