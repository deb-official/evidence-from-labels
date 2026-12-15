import pytest
import torch

from evidence import grpo
from evidence.lm import Policy

PROMPTS = ["Is the sky green?", "Name a prime number between ten and twenty."]


def batch(policy: Policy, n: int = 3):
    prompts = [policy.render([{"role": "user", "content": t}]) for t in PROMPTS]
    return policy.sample(prompts, max_new=10, n=n, generator=torch.Generator().manual_seed(2))


def test_advantages():
    a = grpo.advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0]]))
    # mean 0.5; the sample standard deviation is (1/3) ** 0.5
    assert torch.allclose(a[0], torch.tensor([0.5, -0.5, -0.5, 0.5]) / ((1 / 3) ** 0.5 + 1e-4))
    assert torch.equal(a[1], torch.zeros(4))


def adapter(policy: Policy) -> tuple[list[torch.nn.Parameter], torch.optim.Optimizer]:
    params = [p for n, p in policy.model.named_parameters() if n.endswith((".A", ".B"))]
    for p in params:
        p.requires_grad_(True)
    return params, torch.optim.SGD(params, lr=0.1)


def test_groups_that_agree_teach_nothing(policy):
    params, opt = adapter(policy)
    before = [p.detach().clone() for p in params]
    info = grpo.update(policy, opt, params, batch(policy), torch.ones(2, 3))
    assert info["mixed_groups"] == 0 and info["grad_norm"] == 0
    assert all(torch.equal(a, b) for a, b in zip(before, params, strict=True))


def test_reward_noise_teaches_from_groups_that_agree_and_is_seeded(policy):
    params, opt = adapter(policy)
    before = [p.detach().clone() for p in params]
    info = grpo.update(
        policy,
        opt,
        params,
        batch(policy),
        torch.ones(2, 3),
        reward_noise=0.05,
        generator=torch.Generator().manual_seed(3),
    )
    assert info["mixed_groups"] == 0 and info["grad_norm"] > 0  # the share is the rewards' own; the noise moves it
    assert not all(torch.equal(a, b) for a, b in zip(before, params, strict=True))


def test_a_rewarded_reply_becomes_likelier(policy):
    params, opt = adapter(policy)
    r = batch(policy)
    rewards = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    before = policy.logprobs(r.prompt, r.prompt_mask, r.reply, r.reply_mask).detach()
    info = grpo.update(policy, opt, params, r, rewards, budget=10_000)
    assert info["mixed_groups"] == 0.5 and info["gap"] < 1e-4
    after = policy.logprobs(r.prompt, r.prompt_mask, r.reply, r.reply_mask).detach()
    ends = r.reply_mask.sum(1).cumsum(0).tolist()
    change = [float(x.sum()) for x in (after - before).tensor_split(ends[:-1])]
    assert change[0] > 0 > max(change[1], change[2])  # the rewarded reply against the other two of its group


@pytest.mark.parametrize("budget", [40, 10_000])
def test_checkpointing_and_budget_change_nothing(tokenizer_dir, budget):
    """Recomputing activations, and splitting the batch into passes, give the same gradient."""
    grads = []
    for checkpointing in (False, True):
        torch.manual_seed(0)
        p = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
        if checkpointing:
            p.model.gradient_checkpointing_enable({"use_reentrant": False})
        params = p.add_lora(seed=0)
        with torch.no_grad():
            for x in params:
                x.add_(0.05 * torch.randn_like(x))
        params, opt = adapter(p)
        r = batch(p)
        grpo.update(p, opt, params, r, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]), budget=budget, max_norm=1e9)
        grads.append([x.grad.clone() for x in params])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads, strict=True))


def test_sgd_at_the_matched_rate_steps_as_far_as_adamw_s_first_step():
    import math

    from evidence import grpo

    torch.manual_seed(0)
    shapes = [(16, 64), (64, 16)]
    start = [torch.randn(s) for s in shapes]
    grads = [torch.randn(s) * 1e-3 for s in shapes]
    grads[0][:4] = 0.0  # LoRA's A gets no gradient at the first step while B is zero: such entries do not move

    def stepped(opt_of):
        ps = [torch.nn.Parameter(p.clone()) for p in start]
        for p, g in zip(ps, grads, strict=True):
            p.grad = g.clone()
        rate = grpo.matched_rate()(ps)["matched_rate"]
        opt_of(ps, rate).step()
        return math.sqrt(sum(float((p.detach() - s).pow(2).sum()) for p, s in zip(ps, start, strict=True))), rate

    adam, rate = stepped(lambda ps, r: torch.optim.AdamW(ps, lr=grpo.MATCH_LR, weight_decay=0.0))
    sgd, same = stepped(lambda ps, r: torch.optim.SGD(ps, lr=r))
    assert sgd == pytest.approx(adam, rel=1e-3) and rate == same
    ps = [torch.nn.Parameter(p.clone()) for p in start]
    assert grpo.matched_rate()(ps) == {"matched_rate": None}  # no gradient: no rate


def test_adam_ratio_is_one_for_a_steady_gradient_and_none_for_sgd():
    p = torch.nn.Parameter(torch.zeros(10))
    opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=0.0)
    assert grpo.adam_ratio(opt, [p]) is None  # no step yet
    for _ in range(3):
        p.grad = torch.full((10,), 0.5)
        opt.step()
    assert grpo.adam_ratio(opt, [p]) == pytest.approx(1.0, abs=1e-3)
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):  # pure noise: m_hat small against sqrt(v_hat)
        p.grad = torch.randn(10, generator=gen)
        opt.step()
    assert grpo.adam_ratio(opt, [p]) < 0.5
    assert grpo.adam_ratio(torch.optim.SGD([p], lr=0.1), [p]) is None


def test_the_dither_keeps_the_expected_advantage_and_is_seeded():
    import torch

    adv = torch.tensor([1.0, -1.0, 0.5, 0.0] * 4000)
    g = torch.Generator().manual_seed(7)
    got = grpo.dithered(adv, 0.75, g)
    factor = got / adv.where(adv != 0, torch.ones_like(adv))
    assert set(torch.unique(factor).tolist()) <= {0.0, 4.0}  # zeroed with chance .75, else times 4
    assert float((factor[adv != 0] == 0).float().mean()) == pytest.approx(0.75, abs=0.02)
    assert float(got.mean()) == pytest.approx(float(adv.mean()), abs=0.05)
    again = grpo.dithered(adv, 0.75, torch.Generator().manual_seed(7))
    assert torch.equal(got, again)
    with pytest.raises(ValueError, match="zero share"):
        grpo.dithered(adv, 1.0, g)
