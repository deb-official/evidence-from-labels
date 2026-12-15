import contextlib
import os
from pathlib import Path

import pytest
import torch

from evidence import frozen
from evidence.lm import ATTENTION, Policy, slices
from evidence.models import REVISIONS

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


def test_sampling_in_parts_keeps_the_log_probabilities_and_one_part_is_the_batch(policy):
    prompts = chat(policy, [*PROMPTS, "Hola"])

    def draw(rows):
        return policy.sample(prompts, 8, n=2, generator=torch.Generator().manual_seed(5), rows=rows)

    whole, parts = draw(0), draw(3)  # three replies at a time: one prompt of two
    assert torch.equal(whole.reply, draw(6).reply) and torch.equal(whole.logp, draw(6).logp)
    assert (
        parts.reply.shape[0] == 6
        and torch.equal(parts.prompt, whole.prompt)
        and [len(t) for t in parts.texts] == [2] * 3
    )
    full = policy.logprobs(parts.prompt, parts.prompt_mask, parts.reply, parts.reply_mask)
    assert torch.allclose(full, parts.logp[parts.reply_mask], atol=1e-4)  # each part's padding left out, no effect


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


def test_without_the_adapter_is_the_model_before_training(tokenizer_dir, policy):
    plain = Policy.load(tokenizer_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    ids, att = policy.encode(chat(policy, PROMPTS))
    with policy.without_adapter():
        off = policy.model(input_ids=ids, attention_mask=att).logits
    assert torch.equal(off, plain.model(input_ids=ids, attention_mask=att).logits)
    assert not torch.allclose(off, policy.model(input_ids=ids, attention_mask=att).logits)  # on again afterwards
    with policy.merged(), pytest.raises(RuntimeError, match="merged"), policy.without_adapter():
        pass


def test_next_logits_are_those_of_a_whole_pass(policy):
    prompts = chat(policy, [*PROMPTS, "Hola"])
    tokens = [0, 5, 100]
    got = policy.next_logits(prompts, tokens, budget=10_000)
    for i, prompt in enumerate(prompts):
        ids, att = policy.encode([prompt])
        want = policy.model(input_ids=ids, attention_mask=att).logits[0, -1, tokens].float()
        assert torch.allclose(got[i], want, atol=1e-4)
    assert torch.allclose(policy.next_logits(prompts, tokens, budget=1), got, atol=1e-5)  # one prompt at a time
    assert policy.next_logits([], tokens).shape == (0, 3)


@pytest.fixture(scope="session")
def llama_dir() -> str:
    """Llama-3.1-8B-Instruct's tokenizer and config, if this machine has them: in the folder that EVIDENCE_LLAMA names,
    in a copy under EVIDENCE_MODELS, or in the Hugging Face cache at the pinned revision. Never downloaded: the
    repository is gated."""
    repo, revision = REVISIONS["Llama-3.1-8B-Instruct"]
    places = [os.environ.get("EVIDENCE_LLAMA"), os.environ.get("EVIDENCE_MODELS", "") + "/Llama-3.1-8B-Instruct"]
    with contextlib.suppress(Exception):
        from huggingface_hub import snapshot_download

        places.append(snapshot_download(repo, revision=revision, local_files_only=True))
    for place in places:
        if place and all(
            (Path(place) / f).is_file() for f in ("config.json", "tokenizer.json", "tokenizer_config.json")
        ):
            return place
    pytest.skip("Llama-3.1-8B-Instruct's tokenizer is not on this machine (EVIDENCE_LLAMA)")


def test_llama_s_chat_format(llama_dir):
    """Llama-3.1-8B-Instruct's reply follows the generation prompt directly and ends with <|eot_id|>, and its two other
    end tokens stop a reply too. A prompt has one beginning-of-text token, the template's own, and a reply is decoded
    as it was written."""
    p = Policy.load(llama_dir, tiny=True, dtype=torch.float32, device=torch.device("cpu"))
    assert p.opening == "" and p.tok.decode([p.stop]) == "<|eot_id|>"
    assert set(p.tok.convert_tokens_to_ids(["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"])) <= set(p.stops.tolist())
    prompt = p.render([{"role": "system", "content": "Check codes."}, {"role": "user", "content": PROMPTS[0]}])
    assert prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    ids, _ = p.encode([prompt])
    assert ids[0].tolist().count(p.tok.bos_token_id) == 1 and int(ids[0, 0]) == p.tok.bos_token_id
    reply = 'Verdict: yes\nEvidence: "fiebre , tos ." | "Neumonía"'
    texts, _, ended = p.texts(torch.tensor([[*p.tok.encode(reply, add_special_tokens=False), p.stop, p.stop]]))
    assert texts == [reply] and ended.tolist() == [True]
    assert [p.tok.decode([t]) for t in frozen.verdict_tokens(p.tok)] == [" yes", " no"]
    p.add_lora(seed=0)
    r = p.sample(chat(p, PROMPTS), max_new=6, n=2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(p.logprobs(r.prompt, r.prompt_mask, r.reply, r.reply_mask), r.logp[r.reply_mask], atol=1e-4)
