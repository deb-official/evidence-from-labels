"""One GRPO update, written out.

Each prompt has a group of k sampled replies with rewards r. The advantage of a reply is (r - group mean) / (group std +
1e-4), and the loss is the mean over all reply tokens of -advantage * log-probability. Each batch is used for one
update, so the sampling policy and the updated policy are the same and no importance ratio or clipping is needed (the
first inner step of PPO-style GRPO is exactly this).

The sampler reads with a cache and one token at a time, the update reads whole replies at once, and in bfloat16 the
two give slightly different log-probabilities. The update reports the mean gap per token ("gap"), so it can be watched.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn

from evidence.lm import Policy, Replies, slices


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """rewards (prompts, k) -> advantages of the same shape. A group with equal rewards gets zeros."""
    return (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)


def dithered(adv: torch.Tensor, dither: float, generator: torch.Generator) -> torch.Tensor:
    """Protocol v3's dither test (round 8; its law since the code check): each reply's advantage zeroed with chance
    `dither` (z), else times 1/(1 − z). The multiplier has mean 1, so the expected gradient and SGD's expected step
    are unchanged, and second moment 1/(1 − z): the noise grows at least that much (more where the group's replies
    share a component, since the dithered advantages no longer sum to zero in a group). Credited exposure, which
    counts only the replies whose advantage is kept, forecasts a take-off 1/(1 − z) times later (the protocol's own
    construction, section 4)."""
    if not 0 < dither < 1:
        raise ValueError(f"the dither's zero share must lie in (0, 1), not {dither}")
    kept = (torch.rand(adv.shape, generator=generator) >= dither).to(adv)
    return adv * kept / (1 - dither)


def update(
    policy: Policy,
    optimizer: torch.optim.Optimizer,
    params: list[nn.Parameter],
    replies: Replies,
    rewards: torch.Tensor,
    *,
    max_norm: float = 1.0,
    budget: int = 16000,
    keep: torch.Tensor | None = None,
    before_step: Callable[[list[nn.Parameter]], dict[str, float]] | None = None,
    dither: float = 0.0,
    reward_noise: float = 0.0,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """One optimizer step on one batch. `budget` bounds the tokens (with padding) in each forward pass, not the
    gradient. keep: if given, a mask of the reply tokens that the loss reads (protocol v3b's --loss-on verdict); the
    mean is still over every reply token, so a reply's weight does not grow when fewer of its tokens are kept.
    before_step: if given, called on the clipped gradient just before the step (match_first_step); what it gives is
    logged. dither: if above 0, the advantages are dithered (`dithered`, draws from `generator`). reward_noise: if
    above 0, ReDit's lever (arXiv 2506.18631; protocol v3, round 9): uniform noise on [−a, a] added to each
    reward before the group is standardized, so that a group of equal rewards gives advantages from the noise alone
    (draws from `generator`); the logged mixed_groups is still the share of groups whose own rewards differ."""
    clean = (rewards.amax(1) > rewards.amin(1)).float().mean()
    if reward_noise > 0:
        rewards = rewards + (torch.rand(rewards.shape, generator=generator) * 2 - 1).to(rewards) * reward_noise
    adv = advantages(rewards).flatten()
    if dither > 0:
        adv = dithered(adv, dither, generator)
    adv = adv.to(policy.device)
    mixed = (rewards.amax(1) > rewards.amin(1)).repeat_interleave(rewards.shape[1]).to(policy.device)
    info = {"mixed_groups": float(clean), "grad_norm": 0.0}
    if not bool(mixed.any()):  # every group agrees with itself: there is nothing to learn from this batch
        return info
    tokens = replies.reply_mask.sum()
    optimizer.zero_grad(set_to_none=True)
    width, gap, seen = replies.prompt.shape[1], 0.0, 0
    policy.model.train()  # only so that gradient checkpointing, if it is on, is used: these models have no dropout
    try:
        for rows, a, b in slices(mixed.nonzero()[:, 0], replies.prompt_mask.sum(1), replies.reply_mask.sum(1), budget):
            mask = replies.reply_mask[rows, :b]
            logp = policy.logprobs(
                replies.prompt[rows, width - a :], replies.prompt_mask[rows, width - a :], replies.reply[rows, :b], mask
            )
            weight = adv[rows][:, None].expand(-1, b)[mask]
            if keep is not None:
                weight = weight * keep[rows, :b][mask].to(weight.dtype)
            (-(weight * logp).sum() / tokens).backward()
            gap += float((logp.detach() - replies.logp[rows, :b][mask]).abs().sum())
            seen += int(mask.sum())
    finally:
        policy.model.eval()
    info["gap"] = gap / seen
    info["grad_norm"] = float(nn.utils.clip_grad_norm_(params, max_norm))
    if before_step is not None:
        info |= before_step(params)
    optimizer.step()
    return info


class GradSums:
    """Protocol v3's measuring runs (--lr 0, so the model never moves and every update's gradient is an independent
    draw at one point): the gradients summed over `groups` blocks of consecutive updates, and their entrywise squares
    summed over all updates. From the blocks' Gram matrix and each update's |g|^2 the squared signal |E g|^2 is
    estimated without bias from the pairs of distinct updates, and dropping one block at a time gives a jackknife
    (clock.cell_noise). An update with no mixed group has a zero gradient: add(params, present=False). Round 6: the
    entrywise squares are summed per block too (the first-order velocity's jackknife), and if `keep` is given, each
    update's gradient of the parameters it names (indices into params: LoRA's B, the only ones with a gradient at
    B = 0) is saved to folder/grads/NNNN.pt, in order, for the replay (evidence.velocity)."""

    def __init__(
        self,
        params: list[nn.Parameter],
        updates: int,
        groups: int = 8,
        keep: list[int] | None = None,
        folder: object = None,
    ):
        if updates % groups:
            raise ValueError(f"{updates} updates do not split into {groups} blocks")
        self.per, self.t, self.sq = updates // groups, 0, []
        self.blocks = [[torch.zeros_like(p, dtype=torch.float32) for p in params] for _ in range(groups)]
        self.block_squares = [[torch.zeros_like(p, dtype=torch.float32) for p in params] for _ in range(groups)]
        self.keep, self.folder = keep, folder
        if keep is not None:
            from pathlib import Path

            self.folder = Path(folder) / "grads"
            if self.folder.exists() and any(self.folder.iterdir()):  # a resumed run would restart at 0 over them
                raise ValueError(f"{self.folder} already holds gradients: a measuring run is not resumed")
            self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, params: list[nn.Parameter], present: bool = True) -> float:
        """Adds this update's gradient (zero if not present); returns its |g|^2."""
        total = 0.0
        if present:
            block, squares = self.blocks[self.t // self.per], self.block_squares[self.t // self.per]
            for p, s, q in zip(params, block, squares, strict=True):
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                s.add_(g)
                q.add_(g * g)
                total += float((g * g).sum())
        if self.keep is not None:  # a zero gradient is saved as zeros, so the replay sees every update in order
            saved = [
                params[i].grad.detach().float().cpu()
                if present and params[i].grad is not None
                else torch.zeros_like(params[i], dtype=torch.float32, device="cpu")
                for i in self.keep
            ]
            torch.save(saved, self.folder / f"{self.t:04d}.pt")
        self.t += 1
        self.sq.append(total)
        return total

    def gram(self) -> list[list[float]]:
        """The blocks' sums' dot products."""
        n = len(self.blocks)
        return [
            [sum(float((a * b).sum()) for a, b in zip(self.blocks[i], self.blocks[j], strict=True)) for j in range(n)]
            for i in range(n)
        ]

    def summary(self) -> dict:
        return {"updates": self.t, "per_block": self.per, "sq_norms": self.sq, "gram": self.gram()}

    def tensors(self) -> dict:
        """The gradients' sum and their entrywise squares' sum, per parameter; per block, for the parameters in keep
        only, in its order (the first-order velocity and its jackknife; all if keep is None); "keep", the indices whose
        per-update gradients are in grads/."""
        n = len(self.blocks[0])
        total = [sum(b[i] for b in self.blocks) for i in range(n)]
        squares = [sum(b[i] for b in self.block_squares) for i in range(n)]
        idx = self.keep if self.keep is not None else list(range(n))
        return {
            "sum": [x.cpu() for x in total],
            "sum_sq": [x.cpu() for x in squares],
            "block_sum": [[b[i].cpu() for i in idx] for b in self.blocks],
            "block_sum_sq": [[b[i].cpu() for i in idx] for b in self.block_squares],
            "keep": self.keep,
        }


MATCH_LR = 5e-5  # v2's AdamW rate: the SGD arm's rate is matched to AdamW's first step at it


def matched_rate(lr: float = MATCH_LR) -> Callable[[list[nn.Parameter]], dict[str, float]]:
    """Protocol v3's SGD arm, measured: the plain-SGD rate whose step on this (clipped) gradient has the norm of AdamW's
    first step at lr (each parameter with a gradient moved by lr): lr * sqrt(n) / |g|. A run with --optimizer sgd logs
    it at every update as "matched_rate"; the measuring run (--lr 0, so the model never moves) gives the starting
    model's, whose geometric mean over its batches is the one rate every SGD run uses (clock.sgd_rate)."""

    def hook(params: list[nn.Parameter]) -> dict[str, float]:
        grads = [p.grad for p in params if p.grad is not None]
        n = sum(int((g != 0).sum()) for g in grads)
        norm = math.sqrt(sum(float(g.float().pow(2).sum()) for g in grads))
        return {"matched_rate": lr * math.sqrt(n) / norm if n and norm > 0 else None}

    return hook


def adam_ratio(optimizer: torch.optim.Optimizer, params: list[nn.Parameter]) -> float | None:
    """AdamW's last update over its largest: |m_hat / (sqrt(v_hat) + eps)| / sqrt(n), over the n entries with state.
    1 when every coordinate's signal dominates its noise (sign descent), small when the noise does (protocol v3: the
    regime during the run, beside the noise scale measured at the start). None for another optimizer or before a
    step."""
    if not isinstance(optimizer, torch.optim.AdamW):
        return None
    group = optimizer.param_groups[0]
    (b1, b2), eps = group["betas"], group["eps"]
    total, n = 0.0, 0
    for p in params:
        state = optimizer.state.get(p)
        if not state or "exp_avg" not in state:
            continue
        t = float(state["step"])
        m = state["exp_avg"].float() / (1 - b1**t)
        v = state["exp_avg_sq"].float() / (1 - b2**t)
        total += float((m / (v.sqrt() + eps)).pow(2).sum())
        n += m.numel()
    return math.sqrt(total / n) if n else None
