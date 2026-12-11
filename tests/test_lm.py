import torch

from evidence.lm import ATTENTION, Policy, slices

PROMPTS = ["Is the sky green?", "Name a prime number between ten and twenty, and say why it is prime."]


def chat(policy: Policy, texts: list[str]) -> list[str]:
    return [policy.render([{"role": "user", "content": t}]) for t in texts]


def test_frame(policy):
    """Qwen3's reply follows the generation prompt directly and ends with <|im_end|>."""
    assert policy.opening == ""
    assert policy.tok.decode([policy.stop]) == "<|im_end|>"
    assert policy.stop in policy.stops.tolist()


def test_adapter_starts_as_nothing(tokenizer_dir):
    p = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    ids, att = p.encode(chat(p, PROMPTS))
    before = p.model(input_ids=ids, attention_mask=att).logits
    p.add_lora(seed=3)
    assert torch.equal(before, p.model(input_ids=ids, attention_mask=att).logits)


def test_adapter_state_round_trip(policy):
    state = policy.lora_state()
    with torch.no_grad():
        for _, x in policy.model.named_parameters():
            x.zero_() if x.requires_grad else None
    policy.set_lora(state)
    assert all(torch.equal(state[n], x) for n, x in policy.lora_state().items())


def test_sampled_log_probabilities_match_a_full_pass(policy):
    """What the sampler records for each token (one token at a time, with a cache) is what the update computes from the
    whole reply at once, padding included."""
    g = torch.Generator().manual_seed(1)
    r = policy.sample(chat(policy, PROMPTS), max_new=12, n=3, generator=g)
    assert r.reply.shape[0] == 6 and len(r.texts) == 2 and all(len(t) == 3 for t in r.texts)
    full = policy.logprobs(r.prompt, r.prompt_mask, r.reply, r.reply_mask)
    assert torch.allclose(full, r.logp[r.reply_mask], atol=1e-4)
    assert torch.equal(r.logp[~r.reply_mask], torch.zeros(int((~r.reply_mask).sum())))


def test_sampling_is_seeded(policy):
    prompts = chat(policy, PROMPTS)
    a, b = (policy.sample(prompts, 8, n=2, generator=torch.Generator().manual_seed(5)) for _ in range(2))
    assert a.texts == b.texts and torch.equal(a.reply, b.reply)


def test_greedy_does_not_depend_on_the_batch(policy):
    prompts = chat(policy, [*PROMPTS, "Hola"])
    together = policy.greedy(prompts, max_new=10, batch=3)
    alone = [policy.greedy([p], max_new=10)[0] for p in prompts]
    assert together == alone
    assert policy.greedy(prompts, max_new=10, batch=2) == together


def test_reply_masks(policy):
    """A reply's mask runs up to and including its first end token; a reply without one was cut."""
    s, x = policy.stop, policy.tok.encode("hi", add_special_tokens=False)[0]
    y = torch.tensor([[x, x, s, s], [x, x, x, x], [s, s, s, s]])
    texts, mask, ended = policy.texts(y)
    assert texts == ["hihi", "hihihihi", ""]
    assert mask.tolist() == [[True, True, True, False], [True] * 4, [True, False, False, False]]
    assert ended.tolist() == [True, False, True]


def test_slices_respect_the_budget():
    p, r = torch.tensor([5, 9, 3, 7, 1]), torch.tensor([2, 1, 4, 2, 2])
    seen = []
    for rows, a, b in slices(torch.arange(5), p, r, budget=20):
        assert len(rows) * (a + b) <= 20 or len(rows) == 1
        assert a == int(p[rows].max()) and b == int(r[rows].max())
        seen += rows.tolist()
    assert sorted(seen) == list(range(5))


def test_merged_weights_sample_the_same_and_come_back(policy):
    """Adding the adapter into the weights changes how a pass is computed, not what it gives; afterwards the weights
    are the original ones again."""
    prompts = chat(policy, PROMPTS)
    before = {n: x.detach().clone() for n, x in policy.model.named_parameters()}
    ids, att = policy.encode(prompts)
    plain = policy.decode(ids, att, 10, temperature=0)  # through the adapter
    merged = policy.greedy(prompts, max_new=10)  # through merged weights
    assert merged == policy.texts(plain[0])[0]
    with policy.merged():
        assert all(m.merged for m in policy.model.modules() if hasattr(m, "merged"))
        x = policy.model(input_ids=ids, attention_mask=att).logits
    y = policy.model(input_ids=ids, attention_mask=att).logits
    assert torch.allclose(x, y, atol=1e-5)
    after = dict(policy.model.named_parameters())
    assert all(torch.equal(before[n], after[n]) for n in before)
    assert not any(m.merged for m in policy.model.modules() if hasattr(m, "merged"))


def test_grouped_attention_is_transformers_attention(policy):
    """Decoding with the query heads of a group stacked gives what transformers' own attention gives, padding and
    all."""
    cfg = policy.model.config
    assert cfg.num_attention_heads == 2 * cfg.num_key_value_heads and cfg._attn_implementation == ATTENTION
    ids, att = policy.encode(chat(policy, PROMPTS))
    assert not bool(att.all())  # one prompt is padded
    grouped = policy.decode(ids, att, 10, temperature=0)
    policy.model.set_attn_implementation("sdpa")
    try:
        plain = policy.decode(ids, att, 10, temperature=0)
    finally:
        policy.model.set_attn_implementation(ATTENTION)
    assert torch.equal(grouped[0], plain[0])
    assert torch.allclose(grouped[1], plain[1], atol=1e-5)
