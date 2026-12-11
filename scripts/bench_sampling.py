#!/usr/bin/env python3
"""How long one training batch takes to sample (32 training items, 8 replies to each, at most 128 tokens, temperature 1
over the whole vocabulary): transformers' generate() with its defaults, against evidence.lm. And whether the two give
the same greedy replies to the first 64 development items, with transformers' default attention kernel and with the one
evidence.lm uses (cuDNN's switched off).

    python scripts/bench_sampling.py --model Qwen3-4B          (one GPU, a few minutes; --task for another dataset)

The model is loaded twice: as transformers loads it by default, and as evidence.lm does. Each sampler does one batch to
warm up, then the same three batches. In bfloat16 the attention kernels round differently, and a greedy reply that
meets a near tie can go another way.
"""

from __future__ import annotations

import argparse
import time

import torch
import transformers
from transformers import AutoModelForCausalLM

from evidence import tasks
from evidence.items import items
from evidence.lm import Policy
from evidence.models import resolve
from evidence.prompt import messages


def timed(f) -> tuple[float, object]:
    torch.cuda.synchronize()
    start = time.time()
    out = f()
    torch.cuda.synchronize()
    return time.time() - start, out


def transformers_side(
    path: str, policy: Policy, batches: list[list[str]], greedy_prompts: list[str]
) -> dict[str, list[str]]:
    """Times generate() on the batches, as transformers loads the model by default; gives its greedy replies with
    cuDNN's attention on (the default) and off."""
    torch.backends.cuda.enable_cudnn_sdp(True)  # torch's default, which Policy.load switched off
    plain = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    print(f"transformers' defaults: attention {plain.config._attn_implementation}, cuDNN attention on", flush=True)
    options = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 128}
    options |= {"num_return_sequences": 8, "pad_token_id": policy.tok.pad_token_id}
    for i, prompts in enumerate(batches):
        ids, att = policy.encode(prompts)
        seconds, out = timed(lambda ids=ids, att=att: plain.generate(input_ids=ids, attention_mask=att, **options))
        if i:
            print(f"generate(): {seconds:.1f} s, reply {out.shape[1] - ids.shape[1]} tokens", flush=True)
    ids, att = policy.encode(greedy_prompts)
    greedy = {"do_sample": False, "max_new_tokens": 128, "pad_token_id": policy.tok.pad_token_id}
    replies = {}
    for cudnn in (True, False):
        torch.backends.cuda.enable_cudnn_sdp(cudnn)
        out = plain.generate(input_ids=ids, attention_mask=att, **greedy)[:, ids.shape[1] :]
        replies["on" if cudnn else "off"] = policy.texts(out)[0]
    return replies


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3-4B")
    ap.add_argument("--task", default=tasks.DEFAULT, choices=tasks.TASKS, help="the dataset that the items come from")
    a = ap.parse_args()
    path = resolve(a.model)
    policy = Policy.load(path)
    train, dev = items("train", task=a.task), items("dev", task=a.task)
    batches = [[policy.render(messages(x)) for x in train[i * 32 : (i + 1) * 32]] for i in range(4)]
    greedy_prompts = [policy.render(messages(x)) for x in dev[:64]]
    print(
        torch.cuda.get_device_name(),
        a.model,
        f"torch {torch.__version__}",
        f"transformers {transformers.__version__}",
        flush=True,
    )

    theirs = transformers_side(path, policy, batches, greedy_prompts)
    torch.cuda.empty_cache()

    torch.backends.cuda.enable_cudnn_sdp(False)  # as Policy.load does
    g = torch.Generator(device="cuda").manual_seed(0)
    for i, prompts in enumerate(batches):
        seconds, r = timed(lambda prompts=prompts: policy.sample(prompts, 128, n=8, generator=g))
        if i:
            print(f"evidence.lm: {seconds:.1f} s, reply {r.reply.shape[1]} tokens", flush=True)
    ours = policy.greedy(greedy_prompts, 128, batch=64)
    for cudnn, replies in theirs.items():
        same = sum(x == y for x, y in zip(replies, ours, strict=True))
        print(
            f"greedy replies to {len(ours)} development items, generate() with cuDNN attention {cudnn}: {same} the same"
        )


if __name__ == "__main__":
    main()
