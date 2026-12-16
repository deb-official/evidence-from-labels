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
import time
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
    task: str,
    files: Sequence,
    levels: Sequence[int],
    render: Callable[[object], str],
    keep: float = KEEP,
    cap: int = CAP,
    only: set[str] | None = None,
    paid_too: bool = False,
) -> dict[int, list[ProbeItem]]:
    """Per level, the probe items the clock integrates (clock.family_a's reading of the passes): an item read by
    regime.read_candidates, its paid set at k (clock.paid_sets on the label reward), a cut with both classes non-empty
    and a positive gap (paid_too: any gap, so also the items whose greedy quote is paid at the start); only: these
    items' keys alone. render(item) gives the prompt up to the reply (the passes':
    policy.render(messages(x)) +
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
                if only is not None and f"{x.note.id}\t{x.label}" not in only:
                    continue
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
                    if r is None or (r["gap"] <= 0 and not paid_too):
                        continue
                    kp, ku = kept_candidates(lp, sets[k], keep, cap)
                    key = f"{x.note.id}\t{x.label}"
                    out[k].append(ProbeItem(key, prompt, [quotes[i] for i in kp], [quotes[i] for i in ku], r["logit"]))
    return out


def store_items(
    task: str, files: Sequence, levels: Sequence[int], out: object, full: int = 32, paid_too: bool = False
) -> dict:
    """probe_items written once for every later step (it reads each pass's candidates on the CPU, minutes per setting):
    per level the items with their kept candidates, and the first `full` items with all of theirs (the pruning check),
    without the prompts, which load_items renders; with what it was made from."""
    from evidence.clock import provenance

    kept = probe_items(task, files, levels, lambda x: "", paid_too=paid_too)
    every = {k: {x.key for x in v[:full]} for k, v in kept.items()}
    wanted = set().union(*every.values()) if every else set()
    whole = probe_items(task, files, levels, lambda x: "", keep=0.0, cap=10**9, only=wanted, paid_too=paid_too)

    def rows(items: Sequence[ProbeItem]) -> list[dict]:
        return [{"key": x.key, "paid": x.paid, "unpaid": x.unpaid, "logit": x.logit} for x in items]

    result = {
        "task": task,
        "keep": KEEP,
        "cap": CAP,
        "paid_too": paid_too,
        "files": provenance(files)["files"],
        "levels": {str(k): rows(kept[k]) for k in levels},
        "full": {str(k): rows([x for x in whole[k] if x.key in every[k]]) for k in levels},
    }
    Path(out).write_text(json.dumps(result) + "\n")
    return result


def load_items(
    path: object, task: str, files: Sequence, level: int, render: Callable[[object], str]
) -> tuple[list[ProbeItem], list[ProbeItem]]:
    """One level of store_items' file, with the prompts rendered: (the items, the first ones with every candidate).
    Refused if it was made from another task, other pass files or another pruning rule."""
    from evidence import curve
    from evidence.clock import provenance

    d = json.loads(Path(path).read_text())
    now = {"task": task, "keep": KEEP, "cap": CAP, "files": provenance(files)["files"]}
    if odd := [k for k, v in now.items() if d.get(k) != v]:
        raise ValueError(f"{path}: made from another {', '.join(odd)}")
    xs = {f"{x.note.id}\t{x.label}": x for x in curve.chosen("dev", "probe", task)}

    def items(rows: Sequence[dict]) -> list[ProbeItem]:
        return [ProbeItem(r["key"], render(xs[r["key"]]), r["paid"], r["unpaid"], r["logit"]) for r in rows]

    return items(d["levels"][str(level)]), items(d["full"][str(level)])


def sequence_logps(policy, prompt: str, quotes: Sequence[str], rows: int = 128) -> torch.Tensor:
    """Each quote's log-probability as the whole reply after the prompt (' "<quote>"' and the end token, as
    curve.logprobs scores it), with a graph if grad is on. The prompt is read once per `rows` quotes: one sequence
    holds the prompt and then the replies one after another, each at the positions right after the prompt, under a mask
    that lets a reply's token see the prompt and its own reply alone."""
    ids, _ = policy.encode([prompt])
    n_prompt = ids.shape[1]
    dev = policy.device
    replies = policy.tok([' "' + q + '"' for q in quotes], add_special_tokens=False).input_ids
    seqs = [[*r, policy.stop] for r in replies]
    out = []
    for i in range(0, len(seqs), rows):
        part = seqs[i : i + rows]
        flat = torch.tensor([t for s in part for t in s], device=dev)
        owner = torch.tensor([k for k, s in enumerate(part) for _ in s], device=dev)
        place = torch.tensor([j for s in part for j in range(len(s))], device=dev)
        # whose a token is (-1: the prompt): it sees the prompt and its own reply, up to itself
        whose = torch.cat([torch.full((n_prompt,), -1, device=dev), owner])
        sees = ((whose[None] == -1) | (whose[None] == whose[:, None])).tril()
        pos = torch.cat([torch.arange(n_prompt, device=dev), n_prompt + place])
        h = policy.model.model(
            input_ids=torch.cat([ids[0], flat])[None],
            attention_mask=sees[None, None],
            position_ids=pos[None],
            use_cache=False,
        ).last_hidden_state[0]
        at = torch.arange(n_prompt, n_prompt + len(flat), device=dev) - 1  # the token before, which predicts this one
        at = torch.where(place == 0, n_prompt - 1, at)  # a reply's first: the prompt's last token
        logp = policy.head(h[at]).log_softmax(-1).gather(-1, flat[:, None])[:, 0]
        out.append(torch.zeros(len(part), device=dev, dtype=logp.dtype).index_add(0, owner, logp))
    return torch.cat(out)


def class_logodds(policy, item: ProbeItem, rows: int = 128) -> float:
    """The item's paid class's log-odds against the rest over its kept candidates, at the current weights."""
    with torch.no_grad():
        s = sequence_logps(policy, item.prompt, item.paid + item.unpaid, rows)
    n = len(item.paid)
    return float(torch.logsumexp(s[:n], 0) - torch.logsumexp(s[n:], 0))


def probe_values(policy, items: Sequence[ProbeItem], rows: int = 128) -> np.ndarray:
    """Each item's log-odds, in the items' order, forward only."""
    return np.array([class_logodds(policy, x, rows) for x in items])


def item_margins(policy, items: Sequence[ProbeItem], rows: int = 128) -> np.ndarray:
    """Per item two readings of the same scores: the paid class's log-odds (class_logodds), and the margin, the
    likeliest paid quote's log-probability less the likeliest unpaid one's. At the start the margin is minus the
    item's gap (clock.item_inputs), and the greedy quote turns paid where it crosses 0 (round 12: the forecast's
    distance and its speed read on one quantity)."""
    out = []
    for x in items:
        with torch.no_grad():
            s = sequence_logps(policy, x.prompt, x.paid + x.unpaid, rows)
        n = len(x.paid)
        out.append([float(torch.logsumexp(s[:n], 0) - torch.logsumexp(s[n:], 0)), float(s[:n].max() - s[n:].max())])
    return np.array(out)


def probe_scalar(policy, items: Sequence[ProbeItem], rows: int = 128) -> float:
    """The level's mean log-odds over its items, forward only."""
    return float(np.mean(probe_values(policy, items, rows)))


def probe_grad(policy, params: Sequence[torch.nn.Parameter], items: Sequence[ProbeItem], rows: int = 128):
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


def fetch(g: object) -> list[torch.Tensor]:
    """One update's gradient: a saved file (grads/NNNN.pt) or the tensors themselves."""
    return g if isinstance(g, list) else torch.load(g)


def rollout(
    read: Callable[[list[torch.Tensor]], float | np.ndarray],
    shapes: Sequence[torch.Tensor],
    grads: Sequence,
    optimizer: str,
    lr: float,
    clip: float,
    q: Sequence[torch.Tensor],
    marks: Sequence[int] | None = None,
    skip: Sequence[int] = (),
    start: float | np.ndarray | None = None,
) -> dict:
    """The replay: the per-update gradients (grads: files or lists of tensors in the order of shapes) fed in order to
    the optimizer, built afresh, on a shadow of B that starts at 0; an update whose gradient is all zero (no mixed
    group) is skipped as grpo.update skips it, and still counts as an update. clip > 0 clips the gradient's norm as
    grpo.update does. skip: updates left out (the jackknife). At each mark (a count of updates replayed; all of them by
    default) read(shadow) gives the probe at B = shadow, one value per item (or their mean alone); the change is the
    mean over the items, and the linear part is q·shadow. Gives {"marks", "change", "linear", "start", "steps_taken",
    "items", "final"} (items: each item's change at the last mark; with a read of two columns, item_margins', the first
    gives all of these, and the second "margins", each item's change at the last mark, and "margin_change", their mean
    per mark; "items_at" and "margins_at", every mark's; final: the shadow at the last update, not for
    JSON)."""
    dev = q[0].device
    shadow = [torch.nn.Parameter(torch.zeros_like(s, dtype=torch.float32, device=dev)) for s in shapes]
    opt = make_optimizer(shadow, optimizer, lr)
    dropped = set(skip)
    order = [t for t in range(len(grads)) if t not in dropped]
    marks = list(marks) if marks is not None else [len(order)]
    at0 = np.atleast_1d(read([torch.zeros_like(s) for s in shadow]) if start is None else start)
    both = at0.ndim == 2  # item_margins' rows: the log-odds, then the margin
    out: dict = {"marks": marks, "change": [], "linear": [], "steps_taken": 0}
    out["start"] = float(np.mean(at0[:, 0] if both else at0))
    for n, t in enumerate(order, 1):
        g = fetch(grads[t])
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
            moved = np.atleast_1d(read(now)) - at0
            if both:
                out["margins"] = moved[:, 1].tolist()
                out.setdefault("margins_at", []).append(out["margins"])
                out.setdefault("margin_change", []).append(float(np.mean(moved[:, 1])))
                moved = moved[:, 0]
            out["change"].append(float(np.mean(moved)))
            out["items"] = moved.tolist()
            out.setdefault("items_at", []).append(out["items"])
            out["linear"].append(float(sum((a * b).sum() for a, b in zip(q, now, strict=True))))
    out["final"] = [s.detach().clone() for s in shadow]
    return out


SEGMENT = 64  # every cell is read at 64 updates; a 256-update cell is four replays of 64 (round 6's check)
JACK_MARKS = 4  # the jackknife's replicates read the items' paths at this many marks
SHARE_MARKS = (16, 32, 64)  # the drag's share is printed at these counts (the premise)


def replay_cell(
    read: Callable[[list[torch.Tensor]], float | np.ndarray],
    shapes: Sequence[torch.Tensor],
    grads: Sequence,
    optimizer: str,
    lr: float,
    clip: float,
    q: Sequence[torch.Tensor],
    blocks: int = MARKS,
) -> dict:
    """One cell's replay at SEGMENT updates: its saved updates split into runs of SEGMENT (four for a 256-update cell),
    each replayed from B = 0 with a new optimizer, marks every SEGMENT/blocks. Per run L = linear(64)/64, C =
    change(64)/64, D = L − C (the drag); the cell's numbers are the runs' means. The jackknife's replicate j drops the
    j-th of `blocks` equal parts of every run and reads at the rest (56 of 64). Also the drag's share 1 − change/linear
    at SHARE_MARKS, and q0, the share of updates with no gradient. v_items: each item's own change(64)/64, the runs'
    mean (v_roll is their mean over the items), and v_items_jack its replicates (the per-item take-off
    forecast). Gives the
    numbers, "final" (the first run's last shadow, for the pruning check) and "start_items" (the reads at B = 0)."""
    if len(grads) % SEGMENT:
        raise ValueError(f"{len(grads)} updates do not split into runs of {SEGMENT}")
    runs = [grads[i : i + SEGMENT] for i in range(0, len(grads), SEGMENT)]
    per = SEGMENT // blocks
    start = read([torch.zeros_like(s, dtype=torch.float32, device=q[0].device) for s in shapes])
    full = [rollout(read, shapes, g, optimizer, lr, clip, q, marks_of(SEGMENT, blocks), start=start) for g in runs]
    rep_marks = marks_of(SEGMENT - per, JACK_MARKS)
    reps = [
        [
            rollout(read, shapes, g, optimizer, lr, clip, q, rep_marks, range(j * per, (j + 1) * per), start)
            for g in runs
        ]
        for j in range(blocks)
    ]
    n_left = SEGMENT - per

    def each(rolled: list[dict], updates: int, what: str = "items") -> list[float]:
        return (np.mean([r[what] for r in rolled], axis=0) / updates).tolist()

    both = np.ndim(start) == 2
    margins = {}

    def path(rolled: list[dict], marks: Sequence[int], *what: str) -> dict:  # per item, the change at each mark
        return {"marks": list(marks)} | {
            w: np.mean([r[f"{w}_at"] for r in rolled], axis=0).T.tolist() for w in what if f"{w}_at" in rolled[0]
        }

    if both:  # each item's margin, its velocity and replicates, as v_items
        margins = {
            "v_margins": each(full, SEGMENT, "margins"),
            "v_margins_jack": [each(rep, n_left, "margins") for rep in reps],
            "start_margins": np.asarray(start)[:, 1],
            "path": path(full, marks_of(SEGMENT, blocks), "items", "margins"),
            "path_jack": [path(rep, rep_marks, "margins") for rep in reps],
        }

    def mean(xs) -> float:
        return float(np.mean(xs))

    L = mean([r["linear"][-1] for r in full]) / SEGMENT
    C = mean([r["change"][-1] for r in full]) / SEGMENT
    L_j = [mean([r["linear"][-1] for r in rep]) / n_left for rep in reps]
    C_j = [mean([r["change"][-1] for r in rep]) / n_left for rep in reps]
    marks = marks_of(SEGMENT, blocks)
    shares = {}
    for m in SHARE_MARKS:
        i = marks.index(m)
        lin, ch = mean([r["linear"][i] for r in full]), mean([r["change"][i] for r in full])
        shares[str(m)] = drag(ch, lin)
    taken = sum(r["steps_taken"] for r in full)
    return {
        "runs": len(runs),
        "L": L,
        "D": L - C,
        "v_roll": C,
        "L_jack": L_j,
        "D_jack": [a - b for a, b in zip(L_j, C_j, strict=True)],
        "v_roll_jack": C_j,
        "v_items": each(full, SEGMENT),
        "v_items_jack": [each(rep, n_left) for rep in reps],
        **margins,
        "shares": shares,
        "q0": 1 - taken / len(grads),
        "start": float(np.mean(np.asarray(start)[:, 0] if both else start)),
        "replay": [
            {k: v for k, v in r.items() if k not in ("final", "items", "margins", "items_at", "margins_at")}
            for r in full
        ],
        "final": full[0]["final"],
        "start_items": np.asarray(start)[:, 0] if both else start,
    }


def refine_items(
    policy,
    b_params: Sequence[torch.nn.Parameter],
    items: Sequence[ProbeItem],
    everything: Sequence[ProbeItem],
    shadows: Sequence[list[torch.Tensor]],
    rows: int = 128,
) -> list[ProbeItem]:
    """The items with the candidates that a replay makes likely added to those kept at the start (round 12): every
    candidate is scored with B at each of `shadows`, and each class's likeliest there (kept_candidates) join. A replay
    moves the model tens of nats, and an unpaid candidate too unlikely to be kept at the start can come to lead; the
    shadows are the optimizer's on saved gradients and do not depend on what is read, so they are known beforehand."""
    if [x.key for x in items] != [x.key for x in everything]:
        raise ValueError("every item needs all of its candidates (items --full)")
    paid, unpaid = [list(x.paid) for x in items], [list(x.unpaid) for x in items]
    for shadow in shadows:
        with torch.no_grad():
            for p, s in zip(b_params, shadow, strict=True):
                p.copy_(s.to(p.dtype))
            try:
                for i, x in enumerate(everything):
                    lp = sequence_logps(policy, x.prompt, x.paid + x.unpaid, rows).float().cpu().numpy().astype(float)
                    n = len(x.paid)
                    kp, ku = kept_candidates(lp, np.arange(len(lp)) < n)
                    paid[i] += [x.paid[j] for j in kp]
                    unpaid[i] += [x.unpaid[j - n] for j in ku]
            finally:
                for p in b_params:
                    p.zero_()
    return [
        ProbeItem(x.key, x.prompt, list(dict.fromkeys(a)), list(dict.fromkeys(b)), x.logit)
        for x, a, b in zip(items, paid, unpaid, strict=True)
    ]


def shadows_at(shapes, grads, optimizer: str, lr: float, clip: float, q, marks: Sequence[int]) -> list[list]:
    """The replay's shadows of B after each of `marks` updates, with nothing read."""
    kept: list = []

    def keep(now: list[torch.Tensor]) -> float:
        kept.append([x.clone() for x in now])
        return 0.0

    rollout(keep, shapes, grads[: max(marks)], optimizer, lr, clip, q, marks, start=0.0)
    return kept


REFINE_AT, CHECK_AT = (16, 32, 64), (24, 48)  # updates where every candidate is scored; where the sets are checked


def model_reader(policy, b_params: Sequence[torch.nn.Parameter], items: Sequence[ProbeItem], rows: int = 128):
    """read(shadow) for rollout: item_margins with LoRA's B set to the shadow, B put back to 0 afterwards."""

    def read(shadow: list[torch.Tensor]) -> np.ndarray:
        with torch.no_grad():
            for p, s in zip(b_params, shadow, strict=True):
                p.copy_(s.to(p.dtype))
        try:
            return item_margins(policy, items, rows)
        finally:
            with torch.no_grad():
                for p in b_params:
                    p.zero_()

    return read


def directional_noise(q: Sequence[torch.Tensor], grads: Sequence, n: int) -> dict:
    """The noise along the probe's gradient (round 12): x_t = q·g_t over a measuring run's updates of n replies, and
    b_q = n var(x)/mean(x)^2, the replies whose mean gradient moves the probe as much as its noise does (the whole
    gradient's b counts every direction; only this one delays or hastens the probe). relative_se: the first-order
    speed's own standard error over its size, from these updates."""
    x = np.array(
        [
            float(sum((a.float() * b.to(a.device, torch.float32)).sum() for a, b in zip(q, fetch(g), strict=True)))
            for g in grads
        ]
    )
    mean, var = float(x.mean()), float(x.var(ddof=1))
    return {
        "updates": len(x),
        "mean": mean,
        "var_per_reply": n * var,
        "b_q": n * var / mean**2 if mean else None,
        "relative_se": math.sqrt(var / len(x)) / abs(mean) if mean else None,
    }


def pooled_direction(cells: Sequence[tuple[dict, int]]) -> dict | None:
    """directional_noise over several SGD measuring cells of one level and G: the mean by replies, the noise per reply
    by updates."""
    if not cells:
        return None
    replies = [d["updates"] * n for d, n in cells]
    mean = float(np.average([d["mean"] for d, _ in cells], weights=replies))
    per = float(np.average([d["var_per_reply"] for d, _ in cells], weights=[d["updates"] for d, _ in cells]))
    return {"b_q": per / mean**2, "relative_se": math.sqrt(per / sum(replies)) / abs(mean)} if mean else None


def first_order_velocity(
    q: Sequence[torch.Tensor],
    sums: dict,
    optimizer: str,
    lr: float,
    eps: float = 1e-8,
    drop: int | None = None,
) -> float:
    """V1, nats per update: −lr·Σ q·m̂ under SGD, −lr·Σ q_j m̂_j/(√v̂_j + eps) under AdamW, with m̂ = S/T and v̂ = Q/T
    from a measuring run's block sums on B (noise_sums.pt's block_sum and block_sum_sq, one list per block in the
    order of its keep indices); drop leaves one block out (the jackknife). Under AdamW it counts the updates AdamW skips
    (no mixed group: its step is about V1·√(1 − q0)) and uses unclipped sums; the replay has both exactly."""
    blocks = len(sums["block_sum"])
    use = [j for j in range(blocks) if j != drop]
    per = sums["updates"] // blocks
    t = per * len(use)
    total = 0.0
    for pos, qi in enumerate(q):
        s = sum(sums["block_sum"][j][pos] for j in use).to(qi.device, torch.float32)
        m = s / t
        if optimizer == "sgd":
            total += float((qi * m).sum())
        else:
            v = sum(sums["block_sum_sq"][j][pos] for j in use).to(qi.device, torch.float32) / t
            total += float((qi * m / (v.sqrt() + eps)).sum())
    return -lr * total


def jack_se(values: Sequence[float]) -> float | None:
    """The leave-one-block-out jackknife's standard error of the log of a positive estimate; None if a replicate is
    not positive."""
    if not values or any(v <= 0 for v in values):
        return None
    logs = np.log(values)
    n = len(values)
    return math.sqrt((n - 1) / n * float(((logs - logs.mean()) ** 2).sum()))


def lin_se(values: Sequence[float]) -> float:
    """The leave-one-block-out jackknife's standard error on the values' own scale (for a quantity that may be at or
    below 0, such as L − D_64)."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    return math.sqrt((n - 1) / n * float(((x - x.mean()) ** 2).sum()))


def jackknife(values: Sequence[float], full: float) -> dict:
    """The jackknife of a positive estimate on the log scale: se_log, a 90% interval (Student's t with blocks − 1
    degrees, clock.JACK_Z), and whether every replicate is positive."""
    from evidence.clock import JACK_Z

    se = jack_se(values) if full > 0 else None
    if se is None:
        return {"se_log": None, "interval": None, "all_positive": False}
    return {
        "se_log": se,
        "interval": [full * math.exp(-JACK_Z * se), full * math.exp(JACK_Z * se)],
        "all_positive": True,
    }


INTERVAL_FACTOR = 1.5  # R0's "passed": the interval within this factor of the form as well


def classify(point: float | None, interval: list[float] | None, form: float) -> str:
    """R0's three outcomes for one ratio: passed (the point within SCOPE_FACTOR of the form and the interval within
    INTERVAL_FACTOR of it), failed (the interval wholly beyond SCOPE_FACTOR of the form, on one side), unresolved
    otherwise (and whenever the point or the interval cannot be computed)."""
    if point is None or interval is None:
        return "unresolved"
    if interval[0] > form * SCOPE_FACTOR or interval[1] < form / SCOPE_FACTOR:
        return "failed"
    near = abs(math.log(point / form)) <= math.log(SCOPE_FACTOR)
    tight = interval[0] >= form / INTERVAL_FACTOR and interval[1] <= form * INTERVAL_FACTOR
    return "passed" if near and tight else "unresolved"


def ratio_row(point: float | None, se: float | None, form: float) -> dict:
    from evidence.clock import JACK_Z

    ok = point is not None and point > 0 and se is not None
    interval = [point * math.exp(-JACK_Z * se), point * math.exp(JACK_Z * se)] if ok else None
    return {
        "ratio": point,
        "interval": interval,
        "form": form,
        "outcome": classify(point if ok else None, interval, form),
    }


def scope_check(cells: dict, b: float, halvings: int = 0, after_doubling: bool = False) -> dict:
    """R0 (PROTOCOL.md section 4), with no model. cells: {(optimizer, N): replay_cell's numbers} for level k_3, G = 8
    and the base rate, both optimizers at N = 64, 256 and 1024 (raises otherwise). Every cell is read at 64 updates.
    SGD: L pooled over the three cells (weights 1 : 1 : 4, the replies replayed: N = 64 holds four replays of 64; the
    first-order velocity does not depend on N), ρ_N = (L − D_256)/(L − D_N), its interval from the same block dropped
    in every cell at once; form 1. AdamW: ρ_N = V(256)/V(N) as two factors. L(256)/L(N) is AdamW's first-order N
    forecast read from the replay (it holds the division by coordinate, the skipped updates, the clip and the first
    steps); BN-curve's target, with the b-curve noise_curve(b)·√((1 − q0(256))/(1 − q0(N))) beside it. (1 − D_256/
    L_256)/(1 − D_N/L_N) against 1 is what R0 reads; AdamW's drag per update does not fall with N while L does, so a
    "failed" here forecasts an N curve steeper than the first-order one, not a defect. The cells' errors in
    quadrature. Outcomes per classify; an optimizer fails if any N fails, passes if both pass, else is unresolved. An
    optimizer's replay form is added when it fails, and also when it is unresolved with a point beyond SCOPE_FACTOR of
    the form at some N (a large drag read loosely is still a large drag). Under SGD, L − D_64 at or below 0 at the
    point or at its interval's lower end asks for a lower rate. Also the noise drag's check (D_64 − D_256)/(D_256 −
    D_1024), 4 if the drag goes as 1/N. halvings: R0's halvings of the SGD rate already in force (sgd_rate.json); at
    clock.R0_HALVINGS the lower-rate branch no longer halves: the cells run at a quarter and R0 is reported as read.
    Round 9: a positive L − D_64 whose interval's lower end is at or below 0 asks for the doubling first (the SGD leg
    is then at most unresolved); the lower rate is asked for on that case only after_doubling."""
    from evidence.clock import JACK_Z, N_SIZES, R0_HALVINGS, noise_curve

    need = [(o, n) for o in ("sgd", "adamw") for n in (64, 256, 1024)]
    if missing := [c for c in need if c not in cells]:
        raise ValueError(f"R0 needs a replay at every N under both optimizers; missing {missing}")
    out: dict = {"factor": SCOPE_FACTOR, "interval_factor": INTERVAL_FACTOR, "b": b}
    sgd = {n: cells[("sgd", n)] for n in (64, 256, 1024)}
    weights = {64: 1.0, 256: 1.0, 1024: 4.0}  # replies x updates replayed (four replays of 64 at N = 64)
    total = sum(weights.values())
    pooled = sum(weights[n] * sgd[n]["L"] for n in sgd) / total
    blocks = len(sgd[256]["L_jack"])
    pooled_j = [sum(weights[n] * sgd[n]["L_jack"][j] for n in sgd) / total for j in range(blocks)]

    def rho(lp: float, d_base: float, d_n: float) -> float | None:
        top, low = lp - d_base, lp - d_n
        return top / low if top > 0 and low > 0 else None

    rows = {}
    for n in N_SIZES:
        point = rho(pooled, sgd[256]["D"], sgd[n]["D"])
        reps = [rho(pooled_j[j], sgd[256]["D_jack"][j], sgd[n]["D_jack"][j]) for j in range(blocks)]
        se = jack_se(reps) if None not in reps else None
        rows[f"N{n}"] = ratio_row(point, se, 1.0)
    low = pooled - sgd[64]["D"]  # nats per update; its error on its own scale (round 8: never the log's)
    low_end = low - JACK_Z * lin_se([pooled_j[j] - sgd[64]["D_jack"][j] for j in range(blocks)])
    out["sgd"] = {"pooled_L": pooled, "cell_L": {f"N{n}": sgd[n]["L"] for n in sgd}, "ratios": rows}
    pending = low > 0 and low_end <= 0 and not after_doubling
    out["sgd"] |= {"net_64": [low, low_end], "lower_rate": low <= 0 or (low_end <= 0 and after_doubling)}
    out["sgd"]["lower_rate_pending"] = pending
    span = sgd[256]["D"] - sgd[1024]["D"]
    out["sgd"]["drag_check"] = {"observed": (sgd[64]["D"] - sgd[256]["D"]) / span if span else None, "if_1_over_N": 4.0}
    adam = {n: cells[("adamw", n)] for n in (64, 256, 1024)}
    curve = noise_curve(b)
    rows, premise = {}, {}
    for n in N_SIZES:
        base, c = adam[256], adam[n]
        f1 = base["L"] / c["L"] if c["L"] and base["L"] > 0 and c["L"] > 0 else None
        want1 = curve[f"N{n}"] * math.sqrt((1 - base["q0"]) / (1 - c["q0"]))
        se1 = math.hypot(jack_se(base["L_jack"]) or math.nan, jack_se(c["L_jack"]) or math.nan)
        premise[f"N{n}"] = ratio_row(f1, se1 if math.isfinite(se1) else None, want1) | {"b_curve": curve[f"N{n}"]}

        def kept(x: dict) -> tuple[float | None, list[float | None]]:
            s0 = 1 - x["D"] / x["L"] if x["L"] else None
            return s0, [1 - d / ell if ell else None for d, ell in zip(x["D_jack"], x["L_jack"], strict=True)]

        (sb, sbj), (sn, snj) = kept(base), kept(c)
        f2 = sb / sn if sb and sn and sb > 0 and sn > 0 else None
        seb = jack_se(sbj) if None not in sbj else None
        sen = jack_se(snj) if None not in snj else None
        se2 = math.hypot(seb, sen) if seb is not None and sen is not None else None
        rows[f"N{n}"] = ratio_row(f2, se2, 1.0)
        rows[f"N{n}"]["v_ratio"] = base["v_roll"] / c["v_roll"] if base["v_roll"] > 0 and c["v_roll"] > 0 else None
    out["adamw"] = {"ratios": rows, "b_curve_premise": premise}
    out["adamw"]["q0"] = {f"N{n}": adam[n].get("q0") for n in (64, 256, 1024)}  # BX's skip factor (round 9)
    out["adamw"]["n_forecast"] = {k: v["ratio"] for k, v in premise.items()}  # BN's "curve" form (rounds 7-8)
    out["adamw"]["n_forecast_tight"] = all(  # BN-curve's target only if every interval is within 1.25 of its point
        v["interval"] is not None
        and v["interval"][0] >= v["ratio"] / SCOPE_FACTOR
        and v["interval"][1] <= v["ratio"] * SCOPE_FACTOR
        for v in premise.values()
    )
    for opt in ("sgd", "adamw"):
        got = [r["outcome"] for r in out[opt]["ratios"].values()]
        out[opt]["outcome"] = (
            "failed" if "failed" in got else "passed" if all(g == "passed" for g in got) else "unresolved"
        )
        if opt == "sgd" and pending and out[opt]["outcome"] == "passed":
            out[opt]["outcome"] = "unresolved"  # the doubling first (round 9)
        far = [
            r["ratio"] is not None and abs(math.log(r["ratio"] / r["form"])) > math.log(SCOPE_FACTOR)
            for r in out[opt]["ratios"].values()
        ]
        out[opt]["replay_form"] = out[opt]["outcome"] == "failed" or (out[opt]["outcome"] == "unresolved" and any(far))
    outcomes = {out[o]["outcome"] for o in ("sgd", "adamw")}
    out["outcome"] = (
        "lower the SGD rate"
        if out["sgd"]["lower_rate"]
        else "failed"
        if "failed" in outcomes
        else "passed"
        if outcomes == {"passed"}
        else "unresolved"
    )
    out["replay_forms"] = [o for o in ("sgd", "adamw") if out[o]["replay_form"]]
    out["halvings"] = halvings
    out["branch"] = {
        "passed": "second-order check passed",
        "failed": "replay form",
        "unresolved": "double the unresolved cells' measuring runs once, then read again",
        "lower the SGD rate": "halve the SGD rate (at most twice), then read again"
        if halvings < R0_HALVINGS
        else "run SGD's cells at a quarter of the matched rate (two halvings made); R0 reported as read",
    }[out["outcome"]]
    return out


PATH_MARKS = (16, 32, 64)  # the trained runs' adapters after these updates (train --save-at), beside the replay's
LONG_MARKS = (128, 192)  # and these, past the replay's reach (round 12): how long the early speed holds


def observed_path(policy, items: Sequence[ProbeItem], run: object, marks=PATH_MARKS, rows: int = 128) -> dict:
    """One trained run's path, read with the probe: Λ̄_k at the start (B = 0, so the adapter adds nothing whatever A
    is) and at the adapters it kept after `marks` updates; change(t) = Λ̄_k(t) − Λ̄_k(0). The policy must hold an
    adapter already (add_lora); each saved state replaces its A and B. Round 12: LONG_MARKS too where the run kept them,
    and per item the margin at the start and its change at each mark (item_margins)."""
    import json
    from pathlib import Path

    folder = Path(run)
    config = json.loads((folder / "config.json").read_text())
    marks = [*marks, *(m for m in LONG_MARKS if (folder / "adapters" / f"{m:04d}.pt").exists())]
    states = {m: torch.load(folder / "adapters" / f"{m:04d}.pt") for m in marks}
    zero = {n: (torch.zeros_like(t) if n.endswith(".B") else t) for n, t in states[marks[0]].items()}
    policy.set_lora(zero)
    keys = [x.key for x in items]
    start = item_margins(policy, items, rows)
    change, margins = {}, {}
    for m in marks:
        policy.set_lora(states[m])
        moved = item_margins(policy, items, rows) - start
        change[str(m)] = float(np.mean(moved[:, 0]))
        margins[str(m)] = dict(zip(keys, moved[:, 1].tolist(), strict=True))
    return {
        "run": folder.name,
        "seed": config["seed"],
        "optimizer": config.get("optimizer", "adamw"),
        "n": config["k"] * config["prompts"],
        "level": config.get("top_k"),
        "start": float(np.mean(start[:, 0])),
        "change": change,
        "start_margins": dict(zip(keys, start[:, 1].tolist(), strict=True)),
        "margins": margins,
    }


def early_slope(observed: Sequence[dict], n: int = 256) -> dict:
    """The rival at the replay's own cost (round 12): the take-off extrapolated from a trained SGD run's first updates.
    Per run of the N cell and per mark m, each item's gap (minus its starting margin) over its margin's observed
    change(m)/m, and the median crossing, exactly as item_take_off reads the replay. {seed: {mark: updates}}; a
    crossing before its own mark is an observation, not a forecast, and the tally says so."""
    out = {}
    for r in observed:
        if r["optimizer"] != "sgd" or r["n"] != n or "margins" not in r:
            continue
        gaps = {k: -x for k, x in r["start_margins"].items()}
        out[str(r["seed"])] = {
            m: item_take_off(
                gaps, {"v_margins": {k: c / int(m) for k, c in moved.items() if gaps[k] > 0}}, "v_margins"
            )["updates"]
            for m, moved in r["margins"].items()
        }
    return out


def path_check(observed: Sequence[dict], cells: dict, marks=PATH_MARKS) -> dict:
    """The replay against training (PROTOCOL.md section 4; reported, not a test). observed: observed_path's rows of
    the trained N cells; cells: {(optimizer, N): replay_cell's numbers}. Per cell and mark: the seed median of the
    observed change beside the replay's (the mean over its replays of 64), and their ratio; per optimizer and mark,
    the N ratios change(256)/change(N) on each side (a ratio of velocities at the same t, so T(N)/T(256))."""
    out: dict = {}
    for key, cell in sorted(cells.items()):
        opt, n = key
        rows = [r for r in observed if (r["optimizer"], r["n"]) == key]
        replayed = {}
        for m in marks:
            i = marks_of(SEGMENT).index(m)
            replayed[str(m)] = float(np.mean([r["change"][i] for r in cell["replay"]]))
        seen = {str(m): float(np.median([r["change"][str(m)] for r in rows])) if rows else None for m in marks}
        out[f"{opt}_N{n}"] = {
            "seeds": len(rows),
            "observed": seen,
            "replay": replayed,
            "ratio": {m: (seen[m] / replayed[m] if seen[m] is not None and replayed[m] else None) for m in seen},
        }

    def n_ratio(side: str, opt: str, n: int, m: str) -> float | None:
        base, other = out.get(f"{opt}_N256"), out.get(f"{opt}_N{n}")
        if not base or not other or base[side][m] is None or not other[side][m]:
            return None
        return base[side][m] / other[side][m]

    out["n_ratios"] = {
        opt: {
            f"N{n}": {str(m): {s: n_ratio(s, opt, n, str(m)) for s in ("observed", "replay")} for m in marks}
            for n in (64, 1024)
        }
        for opt in ("sgd", "adamw")
    }
    return out


MERGE_FACTOR = 1.25  # a first-order form within this factor of the replay's ratio, or inside its interval, at every
# size: the replay confirms it (round 8; the interval since the code check)
REL_TOL = 1e-5  # a replay's rate or clip against the one in force (the run lists print six significant digits)


def nearest_within(forms: dict, replay: dict) -> str | None:
    """The form nearest the replay's ratio by the largest log gap over the sizes, if within MERGE_FACTOR at every
    size; else None."""
    if not replay or None in replay.values():
        return None
    gaps = {
        f: max(abs(math.log(replay[k] / v[k])) for k in replay)
        for f, v in forms.items()
        if all(v.get(k) and v[k] > 0 for k in replay)
    }
    near = {f: g for f, g in gaps.items() if g <= math.log(MERGE_FACTOR)}
    return min(near, key=near.get) if near else None


def merged(
    forms: dict, replay: dict, intervals: dict | None = None, rivals: Sequence[str] = ()
) -> tuple[dict, str | None]:
    """The choice's forms with the replay's added (round 8: always). Round 9: the point decides. If at every size a
    first-order form lies within MERGE_FACTOR of the replay's ratio, the replay confirms it and is not added (of
    several, the nearest by the largest log gap); returns (forms, the confirmed form or None). A form that lies only
    inside the replay's interval is not excluded, which is not a confirmation: both stay (not_excluded lists it).
    Round 10: a replay nearest a rival account's form (rivals: an exposure account's credited forms, the count) does
    not confirm it, a coincidence of numbers: both stay, and final_choices records that they coincide. `intervals`
    is accepted for the caller's symmetry and not read here."""
    if not replay or None in replay.values():
        return forms, None
    near = nearest_within(forms, replay)
    if near and near not in rivals:
        return forms, near
    return {**forms, "replay": replay}, None


def not_excluded(forms: dict, intervals: dict | None) -> list[str]:
    """The forms inside the replay's jackknife interval at every size: the replay "does not exclude" them (reported)."""
    if not intervals or None in intervals.values():
        return []
    return [
        f
        for f, v in forms.items()
        if f != "replay" and all(v.get(k) and intervals[k][0] <= v[k] <= intervals[k][1] for k in intervals)
    ]


def base_cell(r: dict, level: int, rates: dict | None = None) -> bool:
    """A replay of a base cell: at `level`, no dither, the base clip (AdamW 1.0, SGD unclipped) and, if rates are
    given, the base rate. R0 and path read only these, at G = 8 (one filter, so that no clipped or dithered replay
    stands in for a base cell)."""
    base_clip = 1.0 if r["optimizer"] == "adamw" else 0.0
    return (
        r["level"] == level
        and not r.get("dither", 0.0)
        and not r.get("reward_noise", 0.0)
        and math.isclose(r["clip"], base_clip, rel_tol=REL_TOL)
        and (rates is None or math.isclose(r["lr"], rates[r["optimizer"]], rel_tol=REL_TOL))
    )


def ratio_of(base: dict | None, other: dict | None, label: str) -> dict:
    """A forecast T(other)/T(base) = V_roll(base)/V_roll(other), with its jackknife interval (the same block dropped
    in both cells, as R0's). why: None; "no forecast" (a replay missing); or "velocity not positive" (a cell's drag at
    least its push over 64 updates: it forecasts no take-off within the replay's reach; no_take_off names it)."""
    from evidence.clock import JACK_Z

    if base is None or other is None:
        return {"ratio": None, "interval": None, "why": "no forecast", "label": label}
    if stalled := [x for x, c in (("base", base), (label, other)) if c["v_roll"] <= 0]:
        return {"ratio": None, "interval": None, "why": "velocity not positive", "label": label, "no_take_off": stalled}
    point = base["v_roll"] / other["v_roll"]
    bj, oj = base.get("v_roll_jack") or [], other.get("v_roll_jack") or []
    se = None
    if bj and len(bj) == len(oj) and all(y > 0 for y in oj):
        se = jack_se([x / y for x, y in zip(bj, oj, strict=True)])
    interval = [point * math.exp(-JACK_Z * se), point * math.exp(JACK_Z * se)] if se is not None else None
    return {"ratio": point, "interval": interval, "why": None, "label": label}


def in_updates(x: float | None, cell: dict | None) -> float | str | None:
    """A log-odds distance over a cell's V_roll, in updates; "no take-off" if the velocity is not positive."""
    if x is None or cell is None:
        return None
    return x / cell["v_roll"] if cell["v_roll"] > 0 else "no take-off"


def crossing(need: np.ndarray, marks: Sequence[int], change: np.ndarray) -> np.ndarray:
    """Per item the update at which its path reaches `need` > 0: the path goes from 0 through its change at each mark
    (change: items by marks) in straight lines, and past the last mark goes on at its mean speed so far, so that an
    item still short of `need` there crosses at need over change/mark, the rule before round 12; inf if never."""
    t = np.array([0, *marks], dtype=float)
    out = np.full(len(need), np.inf)
    for i, (g, c) in enumerate(zip(need, change, strict=True)):
        y = np.array([0.0, *c])
        if len(hit := np.flatnonzero(y >= g)):
            j = int(hit[0])
            out[i] = t[j - 1] + (t[j] - t[j - 1]) * (g - y[j - 1]) / (y[j] - y[j - 1])
        elif y[-1] > 0:
            out[i] = t[-1] * g / y[-1]
    return out


def item_take_off(gaps: dict[str, float], cell: dict | None, speed: str = "v_items") -> dict | None:
    """The per-item take-off forecast (PROTOCOL.md section 4): each item crosses at its own gap over its own replayed
    velocity, gap_i/v_i, never if v_i <= 0; the forecast is the median crossing over the items not paid at the start
    (gap > 0), the update at which half of them are paid, "no take-off" if half never cross (an even count's two
    middle items: no finite mean, no take-off). With its jackknife replicates and the share of items whose velocity is
    not positive. speed: "v_items", the paid class's log-odds, or "v_margins", the gap's own closing speed (round 12).
    With the margin's speed and a replay that kept the items' paths, the crossing is read off the path (crossing): the
    replayed path bends within 64 updates, and a take-off inside them is where it passes the gap, not where its mean
    speed would. None if the replay kept no per-item velocities."""
    if cell is None or cell.get(speed) is None:
        return None
    want = sorted(k for k, g in gaps.items() if g > 0)
    if sorted(cell[speed]) != want:
        raise ValueError(f"the replay's {len(cell['v_items'])} items are not the {len(want)} with a positive gap")
    gap = np.array([gaps[k] for k in want])

    def times(velocity: dict, path: dict | None) -> np.ndarray:
        if path:
            return crossing(gap, path["marks"], np.array([path["margins"][k] for k in want]))
        v = np.array([velocity[k] for k in want])
        at = np.full(len(v), np.inf)
        np.divide(gap, v, out=at, where=v > 0)
        return at

    def half(at: np.ndarray) -> float | str:
        mid = float(np.median(at))
        return mid if math.isfinite(mid) else "no take-off"

    on_path = speed == "v_margins"
    at = times(cell[speed], cell.get("path") if on_path else None)
    jack = cell.get(f"{speed}_jack") or []
    paths = (cell.get("path_jack") if on_path else None) or [None] * len(jack)
    each = {k: float(t) if math.isfinite(t) else None for k, t in zip(want, at, strict=True)}
    return {
        "items": each,  # each prompt's own forecast update, None if it never crosses (tally.prompt_times)
        "gaps": {k: gaps[k] for k in want},
        "start": {k: cell["start_items"][k] for k in want} if cell.get("start_items") else None,
        "updates": half(at),
        "jackknife": [half(times(v, p)) for v, p in zip(jack, paths, strict=True)],
        "not_rising": float(np.mean([cell[speed][k] <= 0 for k in want])),
    }


def one_speed(cell: dict | None) -> dict | None:
    """A replay's cell with every prompt at the prompts' mean speeds (the margin's and the log-odds')."""
    if cell is None or cell.get("v_margins") is None:
        return cell
    out = dict(cell)
    for k in ("v_margins", "v_items"):
        out[k] = dict.fromkeys(cell[k], float(np.mean(list(cell[k].values()))))
        jack = cell.get(f"{k}_jack") or []
        out[f"{k}_jack"] = [dict.fromkeys(v, float(np.mean(list(v.values())))) for v in jack]

    def level(path: dict) -> dict:
        return {"marks": path["marks"]} | {
            w: dict.fromkeys(path[w], np.mean(list(path[w].values()), axis=0).tolist())
            for w in ("items", "margins")
            if w in path
        }

    if cell.get("path"):
        out |= {"path": level(cell["path"]), "path_jack": [level(x) for x in cell.get("path_jack") or []]}
    return out


def feedback_take_off(forecast: dict | None, cell: dict | None, gate: float, g: int, damp: float = 0.0) -> dict | None:
    """The take-off forecast with the speed following the policy (round 12). The replay holds the starting model's
    gradients, so its speeds are frozen; but under a plain gradient a prompt's expected push grows with the chance p
    of a rewarded reply, as E[sqrt(m(G - m))]/G (clock.group_weight times p(1 - p)), here with the replies that fail
    the base reward (clock.gated_rate at the pass rate `gate`). Every speed is scaled by one factor, R = the prompts'
    mean push now over their mean push at the start: the prompts share LoRA's weights, so one prompt's rewards move
    the others (an assumption, stated; with it no kernel between prompts is needed). Each prompt's log-odds then pass
    through the frozen path x_i + v_i s at a later or earlier update, and a crossing the frozen forecast puts at s
    falls at the integral of ds/R up to s. Nothing is fitted. AdamW divides the step by the gradient's size, signal
    and noise together (round 13): with damp = N/b, the signal's share of the noise at the start, a step grows as
    R sqrt((1 + damp)/(1 + R^2 damp)), which is R while the noise leads and stops growing once the signal does. damp 0
    is plain SGD.
    forecast: item_take_off's; cell: the same replay. Gives the updates (the median, "no take-off" if half never
    cross), each prompt's, and R at the frozen forecast's median."""
    from evidence import clock

    if forecast is None or cell is None or cell.get("v_items") is None or not cell.get("start_items"):
        return None
    keys = sorted(cell["v_items"])
    x0 = np.array([cell["start_items"][k] for k in keys])
    v = np.array([cell["v_items"][k] for k in keys])
    table = clock.gated_rate(round(gate, 3), g)
    bends = [0, *cell["path"]["marks"]] if cell.get("path") else None  # the log-odds' own path, where kept
    ys = np.array([[0.0, *cell["path"]["items"][k]] for k in keys]) if bends else None

    def moved(s: float) -> np.ndarray:
        if bends is None or s >= bends[-1]:
            return v * s
        j = int(np.searchsorted(bends, s, side="right"))
        return ys[:, j - 1] + (ys[:, j] - ys[:, j - 1]) * (s - bends[j - 1]) / (bends[j] - bends[j - 1])

    def push(s: float) -> float:
        x = x0 + moved(s)
        return float(np.mean(np.interp(x, clock.LOGITS, table) * np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))) ** 2))

    at = {k: t for k, t in forecast["items"].items() if t is not None}
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1e-2, max(at.values(), default=1.0), 2000)]))
    speed = np.array([push(s) for s in grid]) / push(0.0)
    speed = speed * np.sqrt((1 + damp) / (1 + speed**2 * damp))
    with np.errstate(divide="ignore"):
        slow = np.where(speed > 0, 1 / speed, np.inf)
    passed = np.concatenate([[0.0], np.cumsum((slow[1:] + slow[:-1]) / 2 * np.diff(grid))])
    items = {k: float(np.interp(at[k], grid, passed)) if k in at else None for k in forecast["items"]}
    mid = float(np.median([math.inf if t is None else t for t in items.values()]))
    frozen = forecast["updates"]
    return {
        "updates": mid if math.isfinite(mid) else "no take-off",
        "items": items,
        "gaps": forecast["gaps"],
        "start": forecast["start"],
        "speed_up": None if isinstance(frozen, str) else float(np.interp(frozen, grid, speed)),
    }


def forecasts(
    replays: Sequence[dict],
    level: int,
    rates: dict,
    sgd_clip: dict | None,
    deficit: float | None,
    gaps: Sequence[float] | None = None,
    sgd_n: dict | None = None,
    k4: int | None = None,
    item_gaps: dict[str, float] | None = None,
    gate: float | None = None,
    other: dict[str, tuple[int, dict[str, float]]] | None = None,
    b: float | None = None,
) -> dict:
    """Round 8's forecasts from the replays at level k_3, all read before the runs (PROTOCOL.md section 4), each a
    ratio_of row (the point, its jackknife interval, why). rates: {"sgd": the rate in force, "adamw": 5e-5}; sgd_clip:
    {"clip": c, "rate": r} for the binding-clip arm.
    - n, g: per optimizer, T(N)/T(256) = V_roll(256)/V_roll(N) (N = 64, 1024 at G = 8) and T(G)/T(8) = V_roll(8)/
      V_roll(G) (G = 2, 16 at N = 256), at the base rate and clip, no dither. SGD's n is R0's pooled ρ_N with its
      interval when sgd_n (R0's rows) is given: under SGD the first-order velocity does not depend on N, so one pooled
      L serves every cell (the code check: per-cell L made a drag form in no-drag worlds); the per-cell ratios stay
      beside it, reported;
    - dither: per optimizer T(dithered)/T(plain) at N = 256, G = 8 (key M1);
    - clip: SGD at the binding clip, T(64)/T(256);
    - redit_k4 (round 10; when k4 is given): AdamW's T(reward noise)/T(plain) at the least rare level k_4;
    - absolute: per base cell, the take-off as the clock would time it with V_roll as its rate: the median of the
      positive gaps at the level (family_a's item_gaps) over V_roll, in updates; beside it the median probe item's
      log-odds deficit over V_roll. The one forecast that extrapolates (64 updates' velocity carried to the take-off),
      and AdamW's leaves A's motion out (the replay moves B only);
    - absolute_item: the same with each item's own velocity (item_take_off; when item_gaps is given);
    - sgd_cells: every SGD cell's take-off, each cell from its own replay (round 12; tally.calibration): the frozen
      forecast on the margin and the one with the push growing. other: the cells at another level, (the level, its
      item_gaps): k_m, and k_1 and k_4 in the first setting;
    - absolute_margin: the same with the gap's own closing speed, so that distance and speed are one quantity;
    - absolute_feedback: absolute_margin with the push growing as the reward gets common (feedback_take_off; gate: the
      share of the starting model's replies that earn the base reward); under AdamW only when b, the noise scale in
      replies, is given."""

    def find(
        opt: str,
        n: int,
        g: int,
        dither: float = 0.0,
        clip: float | None = None,
        lr: float | None = None,
        noise: float = 0.0,
        at: int | None = None,
    ):
        want_clip = (1.0 if opt == "adamw" else 0.0) if clip is None else clip
        want_lr = rates[opt] if lr is None else lr
        got = [
            r
            for r in replays
            if r["level"] == (level if at is None else at)
            and r["optimizer"] == opt
            and r["n"] == n
            and r["g"] == g
            and math.isclose(r.get("dither", 0.0), dither)
            and math.isclose(r.get("reward_noise", 0.0), noise)
            and math.isclose(r["clip"], want_clip, rel_tol=REL_TOL)
            and math.isclose(r["lr"], want_lr, rel_tol=REL_TOL)
        ]
        if len(got) > 1:
            raise ValueError(f"two replays for {opt}, N {n}, G {g}, dither {dither}, clip {want_clip}")
        return got[0] if got else None

    def grown(opt: str, n: int, c: dict | None) -> dict | None:
        if not item_gaps or not gate or (opt == "adamw" and not b):
            return None
        damp = n / b if opt == "adamw" else 0.0
        return feedback_take_off(item_take_off(item_gaps, c, "v_margins"), c, gate, 8, damp)

    positive = [x for x in (gaps or ()) if x > 0]
    gap = float(np.median(positive)) if positive else None
    out: dict = {"level": level, "rates": rates, "sgd_clip": sgd_clip, "median_deficit": deficit, "median_gap": gap}
    for opt in ("sgd", "adamw"):
        base = find(opt, 256, 8)
        out[opt] = {
            "n": {f"N{n}": ratio_of(base, find(opt, n, 8), f"{opt} N{n}") for n in (64, 1024)},
            "g": {f"G{g}": ratio_of(base, find(opt, 256, g), f"{opt} G{g}") for g in (2, 16)},
            "dither": {"M1": ratio_of(base, find(opt, 256, 8, dither=DITHER), f"{opt} dithered")},
            "redit": {"M1": ratio_of(base, find(opt, 256, 8, noise=REWARD_NOISE), f"{opt} reward noise")},
            "absolute": {f"N{n}": in_updates(gap, find(opt, n, 8)) for n in (64, 256, 1024)},
            "absolute_deficit": {f"N{n}": in_updates(deficit, find(opt, n, 8)) for n in (64, 256, 1024)},
            "absolute_item": {
                f"N{n}": item_take_off(item_gaps, find(opt, n, 8)) if item_gaps else None for n in (64, 256, 1024)
            },
            "absolute_margin": {  # round 12: the distance and the speed on one quantity, the gap itself
                f"N{n}": item_take_off(item_gaps, find(opt, n, 8), "v_margins") if item_gaps else None
                for n in (64, 256, 1024)
            },
            "absolute_feedback": {  # round 12: the margin's forecast with the push growing
                f"N{n}": grown(opt, n, find(opt, n, 8)) for n in (64, 256, 1024)
            },
            "absolute_feedback_shared": {  # the same with one speed, the prompts' mean, for every prompt
                f"N{n}": grown(opt, n, one_speed(find(opt, n, 8))) for n in (64, 256, 1024)
            },
            "absolute_first_order": {  # the same gap over L alone: what the second-order term changes (round 9)
                f"N{n}": in_updates(gap, {"v_roll": c["L"]} if c and "L" in c else None)
                for n in (64, 256, 1024)
                for c in [find(opt, n, 8)]
            },
        }
    cells = [(c["direction"], n) for n in (64, 256, 1024) if (c := find("sgd", n, 8)) and c.get("direction")]
    out["direction_sgd"] = pooled_direction(cells)
    if item_gaps:
        rate = rates["sgd"]
        plan = {  # cell -> (N, G, what else differs from the base cell)
            "b_sgd_g8": (256, 8, {}),
            "b_sgd_n64": (64, 8, {}),
            "b_sgd_n1024": (1024, 8, {}),
            "b_sgd_g2": (256, 2, {}),
            "b_sgd_g16": (256, 16, {}),
            "b_sgd_n64_quarter": (64, 8, {"lr": rate / 4}),
            "b_sgd_dither": (256, 8, {"dither": DITHER}),
            "b_sgd_redit": (256, 8, {"noise": REWARD_NOISE}),
        }
        if sgd_clip:
            binding = {"clip": sgd_clip["clip"], "lr": sgd_clip["rate"]}
            plan |= {"b_sgd_clip_x8": (64, 8, binding), "b_sgd_clip_x32": (256, 8, binding)}
        other = other or {}
        plan |= {name: (256, 8, {"at": k}) for name, (k, _) in other.items()}
        out["sgd_cells"] = {}
        for name, (n, g, more) in plan.items():
            cell = find("sgd", n, g, **more)
            own = other[name][1] if name in other else item_gaps
            frozen = item_take_off(own, cell, "v_margins")
            if frozen:
                row = {"frozen": frozen["updates"]}
                for kind, c in (("feedback", cell), ("feedback_shared", one_speed(cell))):
                    got = feedback_take_off(item_take_off(own, c, "v_margins"), c, gate, g) if gate else None
                    row[kind] = (got or {}).get("updates")
                out["sgd_cells"][name] = row
    if k4 is not None:  # BR4 (round 10): ReDit's lever at k_4, against family A's k_4 cell
        noisy = find("adamw", 256, 8, noise=REWARD_NOISE, at=k4)
        out["adamw"]["redit_k4"] = {"M1": ratio_of(find("adamw", 256, 8, at=k4), noisy, "adamw reward noise at k_4")}
    out["adamw"]["x"] = {  # BX (round 9): AdamW's T(64)/T(dithered) = V_roll(dithered)/V_roll(64)
        "X1": ratio_of(find("adamw", 256, 8, dither=DITHER), find("adamw", 64, 8), "adamw N64 over dithered")
    }
    if sgd_n is not None:
        out["sgd"]["n_per_cell"] = out["sgd"]["n"]
        out["sgd"]["n"] = {
            k: {
                "ratio": r["ratio"],
                "interval": r["interval"],
                "why": None if r["ratio"] else "velocity not positive",
                "label": f"sgd {k} (R0's pooled ρ)",
            }
            for k, r in sgd_n.items()
        }
    if sgd_clip:
        at = {n: find("sgd", n, 8, clip=sgd_clip["clip"], lr=sgd_clip["rate"]) for n in (64, 256)}
        out["sgd"]["clip"] = {"N64": ratio_of(at[256], at[64], "sgd N64 at the binding clip")}
    return out


def missing_forecasts(fc: dict, reduced: bool = False, dither: bool = False) -> list[str]:
    """The planned forecasts with no replay behind them, or not finite (scope writes nothing while any is). reduced: a
    replication setting's plan, N only, and AdamW's dither if it runs it (dither; round 10)."""
    keys = ("n",) if reduced else ("n", "g", "dither", "redit")
    rows = [r for opt in ("sgd", "adamw") for key in keys for r in fc[opt][key].values()]
    if reduced and dither:
        rows += list(fc["adamw"]["dither"].values())
    if not reduced:
        rows += list(
            (
                fc["adamw"].get("redit_k4")
                or {"M1": {"label": "adamw reward noise at k_4", "why": "no forecast", "ratio": None}}
            ).values()
        )
        rows += list((fc["sgd"].get("clip") or {}).values())
    return [
        r["label"]
        for r in rows
        if r["why"] == "no forecast" or (r["ratio"] is not None and not math.isfinite(r["ratio"]))
    ]


DITHER = 0.75  # the dither test's zero share z: each advantage zeroed with chance z, else times 1/(1 − z): mean 1,
# second moment 1/(1 − z) = 4 (the code check: δ = 1's doubling left AdamW's forecast under 1.25 for b below about 330)


REWARD_NOISE = 0.05  # the ReDit contrast (round 9): uniform reward noise on [−a, a], ReDit's own setting


def credited(zero_share: float) -> float:
    """Credited exposure's forecast for the dither test: a reply whose advantage is zeroed is not credited, so 1/(1 − z)
    times as many replies are needed, T(dithered)/T(plain) = 1/(1 − z). The mean step forecasts 1 under SGD."""
    return 1 / (1 - zero_share)


CHOICE_SEEDS = {"BN": 3, "BN_sgd": 3, "B1": 5, "B1_sgd": 3, "BD": 5, "BD_sgd": 5, "BC": 3, "BX": 5, "BX_sgd": 5}
CHOICE_SEEDS |= {"BR": 5, "BR_sgd": 5, "BJ": 5, "BR4": 3}  # round 10: BD2 dropped, BR-SGD to 5, BR4
# the fewest seeds of a choice's arms (scripts/v3_runs.py): its chance tables are drawn at these; the dither's choices
# also at 3 (seeds 4 and 5 of the dither cells are the second cut)
CUT_SEEDS = {"BD": 3, "BD_sgd": 3, "BX": 3, "BX_sgd": 3, "BJ": 3, "BR": 3, "BR_sgd": 3}
CREDITED = ("credited_reply", "credited_count")
RIVALS = {  # round 10: forms of an account other than the replay's, which a replay near them does not confirm
    **dict.fromkeys(("BN", "BN_sgd", "B1", "B1_sgd", "BC"), ("count",)),
    **dict.fromkeys(("BD", "BD_sgd", "BR", "BR_sgd", "BR4", "BX", "BX_sgd", "BJ"), CREDITED),
}


def steep(form: dict) -> bool:
    """A form at least as steep in N as the count at N = 64, or within MERGE_FACTOR of it: the N call cannot then say
    that AdamW feels the batch less steeply than N·p."""
    from evidence.clock import N_BASE

    return bool(form.get("N64")) and form["N64"] >= (N_BASE / 64) / MERGE_FACTOR


ABSOLUTE_FACTOR = 1.5  # SGD's absolute times, a criterion since round 9: each N cell within this factor


WHEN_FORECAST = "absolute_feedback"  # the call "when" reads this one, or "absolute_feedback_shared"; when_rule picks
# between the two after the development dry run, before the lock


def when_rule(sgd: dict) -> str:
    """The rule of PROTOCOL.md section 4 (round 12, written before any replay was read), on a development
    velocity.json's forecasts["sgd"]: "absolute_feedback", each prompt at its own gap's speed, if at N = 64, 256 and
    1024 the frozen forecast on the margin is a time and each jackknife replicate lies within MERGE_FACTOR of it; else
    "absolute_feedback_shared", the same with the prompts' mean speed for every prompt."""
    rows = [(sgd.get("absolute_margin") or {}).get(f"N{n}") or {} for n in (64, 256, 1024)]
    for row in rows:
        point, reps = row.get("updates"), row.get("jackknife")
        if not isinstance(point, float) or not reps:
            return "absolute_feedback_shared"
        if any(isinstance(x, str) or abs(math.log(x / point)) > math.log(MERGE_FACTOR) for x in reps):
            return "absolute_feedback_shared"
    return "absolute_feedback"


def when_time(fc_opt: dict | None, n: int, which: str | None = None) -> float | str | None:
    """One optimizer's absolute take-off forecast at N = n, of the kind `which` (WHEN_FORECAST if None): updates,
    "no take-off", or None if not read."""
    which = which or WHEN_FORECAST
    got = ((fc_opt or {}).get(which) or {}).get(f"N{n}")
    return got.get("updates") if isinstance(got, dict) else got


ABSOLUTE_HORIZONS = (450, 450, 250)  # the last updates of the N = 64, 256 and 1024 cells, in every setting


def absolute_chance(
    seeds: Sequence[int] = (5, 5, 3),
    sd: float = 0.3,
    sims: int = 200_000,
    seed: int = 20261214,
    forecasts: Sequence[float] | None = None,
    horizons: Sequence[float] = ABSOLUTE_HORIZONS,
    ns: Sequence[int] = (64, 256, 1024),
    late: float = 1.0,
    b_q: float | None = None,
    own_sd: float = 0.0,
) -> float:
    """The chance that SGD's absolute times are met: every N cell's seed-median take-off within ABSOLUTE_FACTOR of its
    forecast, each run log-normal about `late` times the forecast with log-SD sd (N = 64, 256 and 1024 at their
    seeds). late 1: the forecasts are right; above 1: they run early by that factor (round 11). forecasts, in
    updates: a run past its cell's horizon is censored, and a censored median does not meet the bar; None leaves the
    censoring out. Round 12: b_q (directional_noise) adds the batch's noise along the probe, which the replies consumed
    by the take-off T average: a first passage, inverse Gaussian of mean T and squared coefficient of variation
    b_q/(N T), so a small N is both noisier and, in the median, earlier (forecasts needed); own_sd, the log-SD of the
    forecast itself, one draw for the three cells, which share the gaps and, under SGD, the first-order speed."""
    rng = np.random.default_rng(seed)
    ok = np.ones(sims, dtype=bool)
    off = rng.normal(0, own_sd, sims) if own_sd else 0.0
    for i, s in enumerate(seeds):
        z = math.log(late) + rng.normal(0, sd, (sims, s))
        if b_q and forecasts is not None:
            z = z + np.log(rng.wald(1.0, ns[i] * forecasts[i] / b_q, (sims, s)))
        if forecasts is not None:
            z = np.where(z > math.log(horizons[i] / forecasts[i]), np.inf, z)
        ok &= np.abs(np.median(z, axis=1) - off) <= math.log(ABSOLUTE_FACTOR)
    return float(ok.mean())


def final_choices(
    scope: dict,
    family_b: dict,
    noise: dict | None,
    credited_count: float | None = None,
    reduced: bool = False,
    noise_credit: dict | None = None,
    noise_credit_k4: dict | None = None,
) -> dict:
    """Every family B choice's final forms, after the merge, and their chance tables (clock.b_chances at the choice's
    seeds, log-SD .3 and .45; the dither's choices at 3 seeds too), built once here and written by scope; the tally
    chooses among exactly these forms.
    - BN: flat, root, count, AdamW's replayed first-order curve and its replay; BN-SGD: flat, root, count and R0's
      pooled ρ_N. Round 9: for an optimizer in R0's replay_forms the replay form stays whatever the merge says (R0's
      far-point rule governs).
    - B1: clock, count, flat, AdamW's noise form (noise_scale) and its replay; B1-SGD: clock, count, flat and its
      replay.
    - BD (AdamW) and BD-SGD, T(dithered)/T(plain): exposure (under SGD named the mean step, which forecasts 1 as well),
      reply-level credited exposure (credited(DITHER)), the count's credited exposure (clock.credited_count, from the
      k_3 pass samples) and the replay.
    - BX-SGD (round 9), the dither beside the batch under SGD: (T(64)/T(256), T(dithered)/T(256)), keys X1 and X2.
      The noise account forecasts the replays' pair (the dithered run has about N = 64's noise at N = 256's rewarded
      replies); reply-level exposure (4, 1); reply-level credited exposure (4, credited(DITHER)).
    - BX (round 9), AdamW's T(64)/T(dithered): the skip factor √((1 − q0(256))/(1 − q0(64))) (R0's q0), exposure 4,
      reply-level credited exposure 4/credited(DITHER), the count's 4/credited_count, and the replay.
    - BC: flat, root and count at N = 64 (anchors: they carry no skip factor) and the clipped replay; a description if
      the replay confirms flat.
    - BR4 (round 10): AdamW's ReDit contrast at k_4, as BR (noise_credit_k4 its credited forms there).
    - BR and BR-SGD (round 9), the ReDit contrast, T(reward noise)/T(plain): exposure (under SGD the mean step), 1, and
      the replay (the direction against ReDit's speed-up is reported; round 10 below).
    - reduced (section 4b's settings): BN and BN-SGD, and BD and BJ where AdamW's dither is run (HateXplain).
    - BJ (round 10), AdamW's dither read jointly with the batch, as BX-SGD reads SGD's: (T(64)/T(256),
      T(dither)/T(256)) against exposure (4, 1), reply-level credited (4, credited(DITHER)), the count's credited
      (4, credited_count) and the replays' pair. BX-SGD gains the count's credited pair.
    - BR and BR-SGD (round 10) also carry the credited forms of noise_credit (clock.noise_credited: the noise credits
      all-paid groups, a speed-up); a description only when every form lies within MERGE_FACTOR of 1.
    - A replay nearest a rival account's form (RIVALS) keeps both: "coincides with <form>" (round 10).
    why: how the replay entered ("confirms <form>", "none confirmed", "R0's replay form", "no forecast", "velocity not
    positive"); not_excluded: forms inside the replay's interval. Also the N and G calls' chances (call_chances) and
    the chance of SGD's absolute-time criterion when its forecasts are right."""
    from evidence.clock import B_SD, N_BASE, WIDE_SD, b_chances, n_forms

    fc = scope["forecasts"]
    nf = n_forms()
    count64 = N_BASE / 64
    curve = (scope.get("adamw") or {}).get("n_forecast") or {}
    g_first = {f: family_b[f] for f in ("clock", "count", "flat") if family_b.get(f)}
    g_noise = (noise or {}).get("g_noise")
    reply = credited(DITHER)

    def dither_forms(one: str, z: float = DITHER, count: float | None = credited_count) -> dict:
        out = {one: {"M1": 1.0}, "credited_reply": {"M1": credited(z)}}
        return out | ({"credited_count": {"M1": count}} if count else {})

    ad, sg = fc["adamw"], fc["sgd"]
    redit_forms = {f: {"M1": v} for f, v in (noise_credit or {}).items() if f in CREDITED and v}
    redit_k4 = {f: {"M1": v} for f, v in (noise_credit_k4 or {}).items() if f in CREDITED and v}
    plan = {  # a choice whose forecast rows are absent (the reduced second setting; missing_forecasts refuses that
        # otherwise) is left out
        "BN": (nf | ({"curve": curve} if curve and None not in curve.values() else {}), ad.get("n")),
        "BN_sgd": (nf, sg.get("n")),
        "B1": (g_first | ({"noise": g_noise} if g_noise else {}), ad.get("g")),
        "B1_sgd": (g_first, sg.get("g")),
        "BD": (dither_forms("exposure"), ad.get("dither")),
        "BD_sgd": (dither_forms("mean_step"), sg.get("dither")),
        "BR": ({"exposure": {"M1": 1.0}} | redit_forms, ad.get("redit")),
        "BR_sgd": ({"mean_step": {"M1": 1.0}} | redit_forms, sg.get("redit")),
        "BR4": ({"exposure": {"M1": 1.0}} | redit_k4, ad.get("redit_k4")),
    }
    joint = {"exposure": {"X1": count64, "X2": 1.0}, "credited_reply": {"X1": count64, "X2": reply}}
    if credited_count:
        joint["credited_count"] = {"X1": count64, "X2": credited_count}
    for name, opt in (("BX_sgd", sg), ("BJ", ad)):
        if (opt.get("n") or {}).get("N64") and (opt.get("dither") or {}).get("M1"):
            plan[name] = (joint, {"X1": opt["n"]["N64"], "X2": opt["dither"]["M1"]})
    plan = {name: (first, rows) for name, (first, rows) in plan.items() if rows}
    q0 = (scope.get("adamw") or {}).get("q0") or {}
    if fc["adamw"].get("x"):
        bx = {"exposure": {"X1": count64}, "credited_reply": {"X1": count64 / reply}}
        if credited_count:
            bx["credited_count"] = {"X1": count64 / credited_count}
        if q0.get("N64") is not None and q0.get("N256") is not None and q0["N64"] < 1:
            bx["skip"] = {"X1": math.sqrt((1 - q0["N256"]) / (1 - q0["N64"]))}
        plan["BX"] = (bx, fc["adamw"]["x"])
    if fc["sgd"].get("clip"):
        plan["BC"] = ({f: {"N64": v["N64"]} for f, v in nf.items()}, fc["sgd"]["clip"])
    if reduced:  # section 4b: the N call (N = 64 and 1024, round 10), and AdamW's dither where it is run
        # (a stalled dither replay, "velocity not positive", was run: its choices stay, as in the first setting)
        ran = (ad.get("dither") or {}).get("M1", {}).get("why") != "no forecast"
        keep = ("BN", "BN_sgd") + (("BD", "BJ") if ran else ())
        plan = {name: plan[name] for name in keep if name in plan}
    forced = {"BN": "adamw", "BN_sgd": "sgd"}
    out: dict = {}
    for name, (first, rows) in plan.items():
        keys = list(rows)
        forms = {f: v for f, v in first.items() if all(v.get(k) and v[k] > 0 for k in keys)}
        points = {k: r["ratio"] for k, r in rows.items()}
        intervals = {k: r["interval"] for k, r in rows.items()}
        near = None
        if whys := sorted({r["why"] for r in rows.values() if r["why"]}):
            got, confirmed, why = forms, None, whys[-1]  # "velocity not positive" before "no forecast"
        elif forced.get(name) in (scope.get("replay_forms") or ()):
            got, confirmed, why = {**forms, "replay": points}, None, "R0's replay form"
        else:
            got, confirmed = merged(forms, points, rivals=RIVALS.get(name, ()))
            near = nearest_within(forms, points)
            why = f"confirms {confirmed}" if confirmed else f"coincides with {near}" if near else "none confirmed"
        table = {f: [v[k] for k in keys] for f, v in got.items()}
        cut = CUT_SEEDS.get(name)
        seeds = cut if reduced and cut else CHOICE_SEEDS[name]  # 4b: HateXplain's dither runs 3 seeds
        sds = [(str(sd), seeds, sd) for sd in (B_SD, WIDE_SD)]
        sds += [(f"{sd}_{cut}seeds", cut, sd) for sd in (B_SD, WIDE_SD) if cut and cut != seeds]
        out[name] = {
            "keys": keys,
            "forms": got,
            "why": why,
            "confirms": confirmed,
            "not_excluded": not_excluded(forms, None if whys else intervals),
            "no_take_off": sorted({x for r in rows.values() for x in r.get("no_take_off", [])}),
            "seeds": seeds,
            "coincides": near if why.startswith("coincides") else None,  # the replay and a rival form: one class
            "description": (name == "BC" and confirmed == "flat")
            or (
                name in ("BR", "BR_sgd", "BR4")
                and bool(confirmed)
                and all(abs(math.log(v["M1"])) <= math.log(MERGE_FACTOR) for f, v in forms.items())
            ),
            "chances": {label: b_chances(table, seeds=s, sd=sd) if len(table) > 1 else None for label, s, sd in sds},
        }
    out["calls"] = call_chances(out)
    stated = [when_time(sg, n) for n in (64, 256, 1024)]
    if None in stated:  # a forecast not read: the chance without censoring
        kept: dict | None = {"forecasts": None}
    else:  # a cell forecast to stall has no time to miss: the chance is over the others, and "when" needs two
        on = [i for i, t in enumerate(stated) if not isinstance(t, str)]
        kept = {
            "forecasts": [stated[i] for i in on],
            "seeds": [(5, 5, 3)[i] for i in on],
            "horizons": [ABSOLUTE_HORIZONS[i] for i in on],
            "ns": [(64, 256, 1024)[i] for i in on],
        }
        kept = kept if len(on) >= 2 else None

    direction = fc.get("direction_sgd")

    def chance(**kw) -> float | None:
        return absolute_chance(**kept, **kw) if kept else None

    out["absolute_sgd"] = {  # every setting: N = 64 and 256 at 5 seeds, 1024 at 3 (section 4b from round 10)
        "factor": ABSOLUTE_FACTOR,
        "forecast": WHEN_FORECAST,
        "cells": [64, 256, 1024],
        "horizons": list(ABSOLUTE_HORIZONS),
        "chance_if_right": {str(sd): chance(sd=sd) for sd in (B_SD, WIDE_SD)},
        "direction": direction,
        # round 12: with the batch's noise along the probe and the forecast's own error; sd is what is left to the seeds
        "chance_with_noise": {
            str(sd): chance(sd=sd, b_q=direction["b_q"], own_sd=direction["relative_se"]) if direction else None
            for sd in (B_SD, WIDE_SD)
        },
        "chance_if_early": {  # round 11: the forecasts early by these factors (the median-gap form may be, by 1.5)
            str(late): {str(sd): chance(sd=sd, late=late) for sd in (B_SD, WIDE_SD)} for late in (1.15, 1.3, 1.5)
        },
    }
    return out


def call_chances(choices: dict) -> dict:
    """The N and G calls' chances from the final tables, per log-SD, under each AdamW truth crossed with each SGD
    truth. N, "supported": BN picks a form less steep than the count (not count, not a steep replay) and BN-SGD picks
    flat; "reworded": the same with BN-SGD picking its replay. G, "optimizer decides": B1 picks flat, the noise form
    or its replay, and B1-SGD the clock or its replay."""
    from evidence.clock import B_SD, WIDE_SD

    out: dict = {}
    for sd in (str(B_SD), str(WIDE_SD)):
        bn, bs = choices["BN"]["chances"][sd], choices["BN_sgd"]["chances"][sd]
        b1 = (choices.get("B1") or {}).get("chances", {}).get(sd)
        b1s = (choices.get("B1_sgd") or {}).get("chances", {}).get(sd)
        less = [f for f, v in choices["BN"]["forms"].items() if f != "count" and not steep(v)]
        row: dict = {"N": None, "G": None}
        if bn and bs:
            row["N"] = {
                f"adamw_{x}_sgd_{y}": {
                    "supported": sum(bn[x].get(f, 0.0) for f in less) * bs[y].get("flat", 0.0),
                    "reworded": sum(bn[x].get(f, 0.0) for f in less) * bs[y].get("replay", 0.0),
                }
                for x in bn
                for y in bs
            }
        if b1 and b1s:
            row["G"] = {
                f"adamw_{x}_sgd_{y}": sum(b1[x].get(f, 0.0) for f in ("flat", "noise", "replay"))
                * sum(b1s[y].get(f, 0.0) for f in ("clock", "replay"))
                for x in b1
                for y in b1s
            }
        out[sd] = row
    return out


def drag(change: float, linear: float) -> float | None:
    """The drag's share at a mark: 1 − change/linear (the curvature's share of the linear velocity, signed)."""
    return 1 - change / linear if linear else None


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m evidence.velocity", description="protocol v3's second-order check")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("probe", "replay", "path"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--files", required=True, help="the setting's pass files (a glob)")
        p.add_argument("--model", required=True)
        p.add_argument("--rows", type=int, default=128, help="quotes per forward pass (memory only)")
        p.add_argument("--checkpointing", action="store_true")
        p.add_argument("--dtype", default="bfloat16", help="float32 for the development run's rounding check")
        p.add_argument("--out", required=True)
    probe = sub.choices["probe"]
    probe.add_argument("--levels", required=True, help="comma-separated levels")
    probe.add_argument("--seed", type=int, required=True, help="the measuring runs' adapter seed")
    replay = sub.choices["replay"]
    replay.add_argument("--level", type=int, required=True)
    replay.add_argument("--cell", required=True, help="the measuring run's folder")
    replay.add_argument("--q", required=True, help="the probe's q file for the level (probe_k*.json beside it)")
    replay.add_argument("--optimizer", choices=("sgd", "adamw"), required=True)
    replay.add_argument("--lr", type=float, required=True)
    replay.add_argument("--clip", type=float, required=True)
    replay.add_argument("--horizon", type=int, default=0, help="also one replay over this many updates (the twins)")
    replay.add_argument("--pruning-items", type=int, default=32, help="items for the pruning check")
    path = sub.choices["path"]
    path.add_argument("--level", type=int, required=True)
    path.add_argument("--runs", nargs="+", required=True, help="the trained N cells' run folders (adapters/ kept)")
    path.add_argument("--replays", nargs="+", required=True, help="the same cells' replay files")
    for name in ("probe", "replay", "path"):
        sub.choices[name].add_argument("--items", help="the items command's file; without it the passes are read again")
    stored = sub.add_parser("items", help="the probe's items, read from the passes once (no model)")
    stored.add_argument("--task", required=True)
    stored.add_argument("--files", required=True, help="the setting's pass files (a glob)")
    stored.add_argument("--levels", required=True, help="comma-separated levels")
    stored.add_argument("--full", type=int, default=32, help="items kept with every candidate, for the pruning check")
    stored.add_argument("--paid-too", action="store_true", help="also the items already paid at the start (push.py)")
    stored.add_argument("--out", required=True, help="the file to write")
    scope = sub.add_parser("scope", help="R0 from the replays' files (no model)")
    scope.add_argument("--replays", nargs="+", required=True)
    scope.add_argument("--noise", required=True, help="noise_scale.json")
    scope.add_argument("--family-a", required=True, help="family_a.json (k_3)")
    scope.add_argument("--sgd-rate", required=True, help="sgd_rate.json")
    scope.add_argument("--probe", required=True, help="the probe's probe_k{k_3}.json (its median deficit)")
    scope.add_argument("--after-doubling", action="store_true", help="R0 read again after the doubling (round 9)")
    scope.add_argument("--reduced", action="store_true", help="a replication setting: R0 and the N forecasts only")
    scope.add_argument(
        "--with-dither", action="store_true", help="with --reduced: the setting runs AdamW's dither (HateXplain)"
    )
    scope.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.command == "items":
        pattern = Path(a.files)
        levels = [int(k) for k in a.levels.split(",")]
        got = store_items(a.task, sorted(pattern.parent.glob(pattern.name)), levels, a.out, a.full, a.paid_too)
        print({k: len(v) for k, v in got["levels"].items()})
        return
    if a.command == "scope":
        from evidence.clock import halvings, provenance

        fa = json.loads(Path(a.family_a).read_text())
        k3 = fa["family_b"]["level"]
        rate_file = json.loads(Path(a.sgd_rate).read_text())
        rates = {"sgd": rate_file["rate"], "adamw": 5e-5}
        cells: dict = {}
        replays = [json.loads(Path(f).read_text()) for f in a.replays]
        for f, r in zip(a.replays, replays, strict=True):
            if r["g"] != 8 or not base_cell(r, k3, rates):
                continue  # R0 reads k_3, G = 8 at the base rate and clip, no dither
            key = (r["optimizer"], r["n"])
            if key in cells:
                raise ValueError(f"{f}: a second replay for {key}")
            cells[key] = r
        probe = json.loads(Path(a.probe).read_text())
        if probe.get("level") != k3 or probe.get("seed") != 0:
            raise ValueError(
                f"{a.probe}: the probe of level {probe.get('level')} at seed {probe.get('seed')}, not k_3's"
            )
        if odd := sorted({k for r in replays for k in ("task", "model") if k in r and r[k] != probe.get(k)}):
            raise ValueError(f"{a.probe}: its {', '.join(odd)} differ from the replays'")
        noise = json.loads(Path(a.noise).read_text())
        inputs = [Path(f) for f in (*a.replays, a.noise, a.family_a, a.sgd_rate, a.probe)]
        sgd_clip = {"clip": rate_file["clip"], "rate": rate_file["clip_rate"]} if rate_file.get("clip") else None
        got = scope_check(cells, noise["b"], halvings(rate_file), a.after_doubling)
        got |= {"sgd_rate": rates["sgd"], "provenance": provenance(inputs)}
        level = fa["per_level"].get(str(k3)) or fa["per_level"].get(k3)
        by_item = level["item_gaps"]
        gaps = list(by_item.values())
        k4 = None if a.reduced else fa["levels"][3]  # BR4 (round 10): ReDit's lever at k_4, the first setting only
        elsewhere = {"b_sgd_m": fa.get("k_match"), "b_sgd_k1": fa["levels"][0], "b_sgd_k4": fa["levels"][3]}
        other = {
            c: (k, fa["per_level"][str(k)]["item_gaps"])
            for c, k in elsewhere.items()
            if str(k) in fa["per_level"] and (c == "b_sgd_m" or not a.reduced)
        }
        fc = forecasts(
            replays,
            k3,
            rates,
            sgd_clip,
            probe.get("median_deficit"),
            gaps,
            got["sgd"]["ratios"],
            k4,
            by_item,
            fa.get("g0"),
            other,
            noise["b"],
        )
        if missing := missing_forecasts(fc, a.reduced, a.with_dither):
            raise ValueError(f"no replay, or no finite ratio, for the planned forecasts: {', '.join(missing)}")
        units = {"tau_log": level.get("tau_log"), "tau_log_no_gate": level.get("tau_log_no_gate")}
        fc["implied_updates_per_unit"] = {  # beside D2b's 13 (round 9): the absolute N = 256 forecast over k_3's τ
            opt: {
                u: fc[opt]["absolute"]["N256"] / t
                for u, t in units.items()
                if t and isinstance(fc[opt]["absolute"]["N256"], float)
            }
            for opt in ("sgd", "adamw")
        }
        got["forecasts"] = fc
        counts = level.get("credited_count") or {}
        got["reduced"] = a.reduced
        got["choices"] = final_choices(
            got,
            fa["family_b"],
            noise,
            counts.get(str(DITHER)),
            a.reduced,
            level.get("credited_noise"),  # round 10: BR's credited forms
            ((fa["per_level"].get(str(k4)) or {}).get("credited_noise")) if k4 is not None else None,  # BR4's
        )
        Path(a.out).write_text(json.dumps(got, indent=1) + "\n")
        return
    from evidence.lm import Policy
    from evidence.models import resolve
    from evidence.prompt import STARTED, messages

    pattern = Path(a.files)
    files = sorted(pattern.parent.glob(pattern.name))
    policy = Policy.load(resolve(a.model), dtype=getattr(torch, a.dtype))
    if a.checkpointing:
        policy.model.gradient_checkpointing_enable({"use_reentrant": False})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def render(x) -> str:
        return policy.render(messages(x)) + STARTED

    def read_items(level: int, full: int = 0) -> tuple[list[ProbeItem], list[ProbeItem]]:
        """The level's items, and the first `full` of them with every candidate."""
        if a.items:
            kept, every = load_items(a.items, a.task, files, level, render)
            if len(every) < min(full, len(kept)):
                raise ValueError(f"{a.items}: {len(every)} items with every candidate, not {full}")
            return kept, every[:full]
        kept = probe_items(a.task, files, [level], render)[level]
        first = {x.key for x in kept[:full]}
        if not first:
            return kept, []
        return kept, probe_items(a.task, files, [level], render, keep=0.0, cap=10**9, only=first)[level]

    if a.command == "path":
        items = read_items(a.level)[0]
        policy.add_lora()  # its A and B are replaced by each saved state
        observed = [observed_path(policy, items, run, rows=a.rows) for run in a.runs]
        cells = {}
        for f in a.replays:
            r = json.loads(Path(f).read_text())
            if r["g"] != 8 or not base_cell(r, a.level):
                continue  # the trained N cells' own replays: G = 8, the base clip, no dither (R0's filter)
            key = (r["optimizer"], r["n"])
            if key in cells:
                raise ValueError(f"{f}: a second replay for {key}")
            cells[key] = r
        (out / "path.json").write_text(
            json.dumps(path_check(observed, cells) | {"runs": observed, "early_slope": early_slope(observed)}, indent=1)
            + "\n"
        )
        return
    if a.command == "probe":
        levels = [int(k) for k in a.levels.split(",")]
        params = policy.add_lora(seed=a.seed)
        b_params = [p.requires_grad_(True) for p in params if not p.detach().any()]
        items = {k: read_items(k)[0] for k in levels}
        for k in levels:
            value, q = probe_grad(policy, b_params, items[k], a.rows)
            torch.save([x.cpu() for x in q], out / f"q_k{k}.pt")
            info = {"level": k, "items": len(items[k]), "value": value, "seed": a.seed}
            info |= {"task": a.task, "model": a.model, "dtype": a.dtype}
            info["clock_logit"] = float(np.mean([x.logit for x in items[k]])) if items[k] else None
            info["median_deficit"] = float(np.median([max(0.0, -x.logit) for x in items[k]])) if items[k] else None
            info["kept"] = int(sum(len(x.paid) + len(x.unpaid) for x in items[k]))
            (out / f"probe_k{k}.json").write_text(json.dumps(info, indent=1) + "\n")
        return
    cell = Path(a.cell)
    config = json.loads((cell / "config.json").read_text())
    if config.get("top_k") != a.level or config.get("lr") != 0.0:
        raise ValueError(f"{cell}: not a measuring run at level {a.level}")
    info = json.loads(Path(a.q).with_name(f"probe_k{a.level}.json").read_text())
    same = {"seed": config.get("seed"), "task": a.task, "model": a.model, "level": a.level}
    if odd := [k for k, v in same.items() if info.get(k) != v]:
        raise ValueError(f"{a.q}: the probe's {', '.join(odd)} differ from this cell's")
    if config.get("task") != a.task or config.get("model") != a.model:
        raise ValueError(f"{cell}: ran {config.get('task')} on {config.get('model')}")
    updates = json.loads((cell / "noise.json").read_text())["updates"]
    if updates != config.get("steps"):
        raise ValueError(f"{cell}: noise.json holds {updates} updates of {config.get('steps')} (a resumed run?)")
    params = [p.requires_grad_(False) for p in policy.add_lora(seed=config["seed"])]
    sums = torch.load(cell / "noise_sums.pt")
    sums["updates"] = updates
    b_params = [params[i] for i in sums["keep"]]
    q = [x.to(policy.device) for x in torch.load(a.q)]
    items, full_items = read_items(a.level, 10**9)
    grads = load_grads(cell)
    if len(grads) != updates:
        raise ValueError(f"{cell}: {len(grads)} saved gradients for {updates} updates")
    rule = (a.optimizer, a.lr, a.clip, q)
    clock_at = [time.time()]

    def lap(what: str) -> None:
        clock_at.append(time.time())
        print(f"{what}: {clock_at[-1] - clock_at[-2]:.0f} s", flush=True)

    items = refine_items(
        policy, b_params, items, full_items, shadows_at(b_params, grads[:SEGMENT], *rule, REFINE_AT), a.rows
    )
    read = model_reader(policy, b_params, items, a.rows)
    lap(f"every candidate scored at {len(REFINE_AT)} shadows")
    got = replay_cell(read, b_params, grads, *rule)
    lap("the replays")
    final, start = got.pop("final"), got.pop("start_items")
    from_start = np.stack([start, got.pop("start_margins")], axis=1)  # the two columns the later rollouts start from
    keys = [x.key for x in items]
    got["v_items"] = dict(zip(keys, got["v_items"], strict=True))
    got["v_items_jack"] = [dict(zip(keys, v, strict=True)) for v in got["v_items_jack"]]
    got["v_margins"] = dict(zip(keys, got["v_margins"], strict=True))
    got["v_margins_jack"] = [dict(zip(keys, v, strict=True)) for v in got["v_margins_jack"]]
    for path in (got["path"], *got["path_jack"]):
        for w in ("items", "margins"):
            if w in path:
                path[w] = dict(zip(keys, path[w], strict=True))
    got["start_margins"] = dict(zip(keys, from_start[:, 1].tolist(), strict=True))
    got["start_items"] = dict(zip(keys, (float(x) for x in start), strict=True))
    # the kept sets' check: on the first items, the margins' change over the kept candidates and over all of them, at
    # updates whose shadows did not choose the sets; in a cell of several replays, the last one's
    n_check = min(a.pruning_items, len(items))
    sub_read = model_reader(policy, b_params, items[:n_check], a.rows)
    all_read = model_reader(policy, b_params, full_items[:n_check], a.rows)
    pruning = {"items": n_check, "candidates": int(sum(len(x.paid) + len(x.unpaid) for x in items)), "at": {}}
    zero = [torch.zeros_like(x) for x in final]
    sub0, all0 = sub_read(zero), all_read(zero)
    for m, shadow in zip(CHECK_AT, shadows_at(b_params, grads[-SEGMENT:], *rule, CHECK_AT), strict=True):
        some, every = sub_read(shadow) - sub0, all_read(shadow) - all0
        pruning["at"][str(m)] = {
            "kept": np.mean(some, axis=0).tolist(),  # the log-odds' mean change, then the margin's
            "all": np.mean(every, axis=0).tolist(),
            "largest": np.max(np.abs(some - every), axis=0).tolist(),
        }
    lap("the candidates' check")
    # the path's own share: the replay of the cell's mean gradient, no noise
    mean = [sum(sums["block_sum"][j][pos] for j in range(len(sums["block_sum"]))) / updates for pos in range(len(q))]
    path = rollout(read, b_params, [mean] * SEGMENT, a.optimizer, a.lr, a.clip, q, SHARE_MARKS, start=from_start)
    v1 = first_order_velocity(q, sums, a.optimizer, a.lr)
    v1_jack = [first_order_velocity(q, sums, a.optimizer, a.lr, drop=j) for j in range(len(sums["block_sum"]))]
    result = {
        "cell": str(cell),
        "level": a.level,
        "n": config["k"] * config["prompts"],
        "g": config["k"],
        "optimizer": a.optimizer,
        "lr": a.lr,
        "clip": a.clip,
        "dither": config.get("dither") or 0.0,
        "reward_noise": config.get("reward_noise") or 0.0,
        "seed": config["seed"],
        "task": a.task,
        "model": a.model,
        "dtype": a.dtype,
        "items": len(items),
        **got,
        "path_shares": {
            str(m): drag(c, ell) for m, c, ell in zip(SHARE_MARKS, path["change"], path["linear"], strict=True)
        },
        "pruning": pruning,
        "direction": directional_noise(q, grads, config["k"] * config["prompts"]),
        "v1": v1,
        "v1_jackknife": jackknife(v1_jack, v1) | {"values": v1_jack},
        "jackknife": jackknife(got["v_roll_jack"], got["v_roll"]),
    }
    if a.horizon:
        h = rollout(read, b_params, grads[: a.horizon], a.optimizer, a.lr, a.clip, q, start=from_start)
        result["horizon"] = {"updates": a.horizon, "change": h["change"][-1], "linear": h["linear"][-1]}
    name = f"replay_{a.optimizer}_k{a.level}_g{config['k']}_n{result['n']}_lr{a.lr:g}_clip{a.clip:g}"
    # every key forecasts reads, so that no replay overwrites another
    name += f"_dither{result['dither']:g}_noise{result['reward_noise']:g}_{a.dtype}.json"
    (out / name).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
