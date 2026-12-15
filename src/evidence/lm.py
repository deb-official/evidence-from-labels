"""A causal language model with a small LoRA, replying in free text: loading, sampling, and the log-probabilities of
replies. One device.

Weights are bfloat16. The adapter is float32 and its product is added in the weights' dtype, as in mixed-precision
training. Log-probabilities are float32 and taken over the tokenizer's own vocabulary: the output layer of some models
has a few padding rows more, which are never sampled. A prompt is read once and its replies share it.

Sampling is the slow part, one token at a time. Four things make it several times faster on an H200 than transformers'
defaults, and with the same attention kernel its greedy replies are those of transformers' generate()
(scripts/bench_sampling.py measures both):
- With a padding mask, transformers' attention copies every cached key and value once for each query head that shares
  them (Qwen3-4B: 4 per key-value head), at every layer and every token. grouped_sdpa stacks the query heads of a group
  instead, as if they were successive tokens, and reads the cache as it is.
- cuDNN's attention is switched off: it plans every new sequence length anew, and while decoding every step is one.
- The keys and values go into a cache allocated once for the whole reply, rather than one that is copied into a larger
  block at every token.
- Each adapter is added into a copy of the weight it adapts while sampling, so a step costs what a step of the plain
  model does. The update reads replies through the adapter itself. The two ways give slightly different
  log-probabilities in bfloat16, and grpo.update reports the gap.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    AttentionInterface,
    AttentionMaskInterface,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    StaticCache,
)
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTENTION = "grouped_sdpa"


def grouped_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """transformers' SDPA attention, except for one new token with a mask: there the query heads that share a key-value
    head are stacked as if they were successive tokens, so the cache is read in place rather than copied once for each
    of them. The heads of a group are adjacent, as in transformers' repeat_kv."""
    groups = getattr(module, "num_key_value_groups", 1)
    b, h, q, d = query.shape
    if q != 1 or groups == 1 or attention_mask is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    out = F.scaled_dot_product_attention(
        query.reshape(b, h // groups, groups, d), key, value, attn_mask=attention_mask, dropout_p=dropout, scale=scaling
    )
    return out.reshape(b, h, 1, d).transpose(1, 2).contiguous(), None


AttentionInterface.register(ATTENTION, grouped_sdpa)
AttentionMaskInterface.register(ATTENTION, sdpa_mask)  # the masks of SDPA


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class LoRA(nn.Module):
    """y = W x + (alpha / r) B A x, with W frozen and B = 0 at the start, so the adapter first changes nothing."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, generator: torch.Generator):
        super().__init__()
        self.base, self.scale = base, alpha / r
        bound = 1 / math.sqrt(base.in_features)
        # drawn on the CPU, so that it is the same on every device
        a = torch.empty(r, base.in_features).uniform_(-bound, bound, generator=generator)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.merged = False  # the adapter is in base.weight for now (Policy.merged)
        self.off = False  # the adapter is skipped for now (Policy.without_adapter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged or self.off:
            return self.base(x)
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


@dataclass
class Replies:
    """n replies to each of P prompts. Rows of the tensors are ordered prompt by prompt."""

    texts: list[list[str]]  # [P][n], without the end token
    prompt: torch.Tensor  # (P * n, L) left-padded prompt ids
    prompt_mask: torch.Tensor  # (P * n, L)
    reply: torch.Tensor  # (P * n, T)
    reply_mask: torch.Tensor  # (P * n, T), true up to and including the end token
    logp: torch.Tensor  # (P * n, T) float32: the sampler's log-probability of each reply token, 0 past the end
    ended: torch.Tensor  # (P * n,) the reply has an end token, rather than being cut at the length limit


class Policy:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.device = next(model.parameters()).device
        self.opening, self.stop = self.frame()
        eos = model.generation_config.eos_token_id if model.generation_config is not None else None
        eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
        self.stops = torch.tensor(sorted({self.stop, *eos}), device=self.device)
        if tok.pad_token_id is None:
            tok.pad_token_id = self.stop
        self.vocab = len(tok)  # rows of the output layer past this one are padding

    @classmethod
    def load(
        cls, path: str, *, tiny: bool = False, dtype: torch.dtype = torch.bfloat16, device: torch.device | None = None
    ) -> Policy:
        """tiny: the real tokenizer with a small random model of the same architecture, to test the code without the
        weights."""
        if torch.cuda.is_available():
            torch.backends.cuda.enable_cudnn_sdp(False)
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if tiny:
            cfg = AutoConfig.from_pretrained(path)
            cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = 2, 64, 128
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
            if getattr(cfg, "layer_types", None):
                cfg.layer_types = cfg.layer_types[:2]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model = AutoModelForCausalLM.from_config(cfg, attn_implementation=ATTENTION).to(dtype)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=ATTENTION)
        model.requires_grad_(False)
        return cls(tok, model.to(device or best_device()).eval())

    # -- adapter -------------------------------------------------------------------------------------------------------

    def add_lora(self, r: int = 16, alpha: float = 32.0, seed: int = 0) -> list[nn.Parameter]:
        g, params = torch.Generator().manual_seed(seed), []
        for block in self.model.model.layers:
            for part in (block.self_attn, block.mlp):
                for name in LORA_TARGETS:
                    if isinstance(getattr(part, name, None), nn.Linear):
                        lora = LoRA(getattr(part, name), r, alpha, g)
                        setattr(part, name, lora)
                        params += [lora.A, lora.B]
        return params

    @contextmanager
    def merged(self) -> Iterator[None]:
        """Within: each adapter added into a copy of the weight it adapts (W + (alpha / r) B A, rounded to W's dtype),
        and the original weights kept aside. For sampling only: nothing may train in between."""
        loras = [m for m in self.model.modules() if isinstance(m, LoRA)]
        kept = []
        with torch.no_grad():
            for m in loras:
                w = m.base.weight
                kept.append(w.data)
                w.data = (w.float() + m.scale * (m.B @ m.A)).to(w.dtype)
                m.merged = True
        try:
            yield
        finally:
            for m, w in zip(loras, kept, strict=True):
                m.base.weight.data, m.merged = w, False

    @contextmanager
    def without_adapter(self) -> Iterator[None]:
        """Within: the model that training started from, every adapter skipped. Not within merged()."""
        loras = [m for m in self.model.modules() if isinstance(m, LoRA)]
        if any(m.merged for m in loras):
            raise RuntimeError("the adapters are merged into the weights")
        for m in loras:
            m.off = True
        try:
            yield
        finally:
            for m in loras:
                m.off = False

    def lora_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if n.endswith((".A", ".B"))}

    def set_lora(self, state: dict[str, torch.Tensor]) -> None:
        own = {n: p for n, p in self.model.named_parameters() if n.endswith((".A", ".B"))}
        if own.keys() != state.keys():
            raise ValueError("the checkpoint's adapter does not match this model")
        with torch.no_grad():
            for n, p in own.items():
                p.copy_(state[n])

    # -- prompts -------------------------------------------------------------------------------------------------------

    def template(self, messages: list[dict[str, str]], prompt: bool = True) -> str:
        """The model's own chat format, with the reasoning phase switched off."""
        options = {"add_generation_prompt": prompt, "enable_thinking": False}
        return self.tok.apply_chat_template(messages, tokenize=False, **options)

    def frame(self) -> tuple[str, int]:
        """What the chat format puts in front of a reply, and the token that ends one."""
        ask, reply = {"role": "user", "content": "?"}, {"role": "assistant", "content": "7315"}
        prompt = self.template([ask])
        before, after = self.template([ask, reply], prompt=False).split("7315")
        opening = before[len(prompt) :] if before.startswith(prompt) else ""
        return opening, self.tok.encode(after, add_special_tokens=False)[0]

    def render(self, messages: list[dict[str, str]]) -> str:
        """The chat prompt, up to where the reply starts."""
        return self.template(messages) + self.opening

    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc.input_ids.to(self.device), enc.attention_mask.to(self.device)

    # -- replies -------------------------------------------------------------------------------------------------------

    def head(self, hidden: torch.Tensor) -> torch.Tensor:
        """float32 logits over the tokenizer's vocabulary."""
        return self.model.lm_head(hidden)[..., : self.vocab].float()

    @torch.no_grad()
    def decode(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        max_new: int,
        n: int = 1,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """n replies to each of the left-padded prompts x (mask m), by plain ancestral sampling over the whole
        vocabulary; temperature 0 is greedy. Gives the tokens (B * n, T), with end tokens after the end, and the model's
        log-probability of each at temperature 1 (0 after the end). T <= max_new."""
        pos = (m.cumsum(1) - 1).clamp_min(0)
        cache = StaticCache(config=self.model.config, max_cache_len=x.shape[1] + max_new)
        h = self.model.model(
            input_ids=x, attention_mask=m, position_ids=pos, past_key_values=cache, use_cache=True
        ).last_hidden_state
        logits, last = self.head(h[:, -1]), pos[:, -1:]
        if n > 1:
            repeat_rows(cache, n)
            logits, m, last = (t.repeat_interleave(n, 0) for t in (logits, m, last))
        done = torch.zeros(len(m), dtype=torch.bool, device=self.device)
        new, logps = [], []
        while True:
            if temperature == 0:
                pick = logits.argmax(-1)
            else:
                probs = (logits / temperature).softmax(-1)
                pick = torch.multinomial(probs, 1, generator=generator)[:, 0]
            logp = logits.log_softmax(-1).gather(-1, pick[:, None])[:, 0]
            nxt = torch.where(done, self.stop, pick)
            new.append(nxt)
            logps.append(torch.where(done, 0.0, logp))
            done |= torch.isin(nxt, self.stops)
            if len(new) == max_new or bool(done.all()):
                break
            m, last = torch.cat([m, m.new_ones(len(m), 1)], 1), last + 1
            h = self.model.model(
                input_ids=nxt[:, None], attention_mask=m, position_ids=last, past_key_values=cache, use_cache=True
            ).last_hidden_state
            logits = self.head(h[:, -1])
        return torch.stack(new, 1), torch.stack(logps, 1)

    def texts(self, y: torch.Tensor) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Reply tokens -> their texts without the end token, the mask of each reply up to and including it, and whether
        there is one."""
        end = torch.isin(y, self.stops)
        mask = (end.long().cumsum(1) - end.long()) == 0
        keep = (mask & ~end).cpu()
        return [self.tok.decode(row[k]) for row, k in zip(y.cpu(), keep, strict=True)], mask, end.any(1)

    def sample(
        self,
        prompts: list[str],
        max_new: int,
        n: int = 1,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        rows: int = 0,
    ) -> Replies:
        """n replies to each prompt (for training): all in one batch, or, with rows > 0, whole prompts in order, at most
        `rows` replies at a time (at least one prompt), which bounds the cache's memory. The draws come from one
        generator in turn, so a different split gives different replies of the same law; a split that holds every
        prompt is the one batch."""
        ids, att = self.encode(prompts)
        step = max(1, rows // n) if rows > 0 else len(prompts)
        with self.merged():
            if step >= len(prompts):
                y, logp = self.decode(ids, att, max_new, n, temperature, generator)
            else:
                parts = []
                for i in range(0, len(prompts), step):
                    a = att[i : i + step]
                    pad = a.shape[1] - int(a.sum(1).max())  # the padding on the left that this part does not need
                    parts.append(self.decode(ids[i : i + step, pad:], a[:, pad:], max_new, n, temperature, generator))
                width = max(y.shape[1] for y, _ in parts)
                more = [width - y.shape[1] for y, _ in parts]
                y = torch.cat([F.pad(p[0], (0, k), value=self.stop) for p, k in zip(parts, more, strict=True)])
                logp = torch.cat([F.pad(p[1], (0, k)) for p, k in zip(parts, more, strict=True)])
        texts, mask, ended = self.texts(y)
        return Replies(
            [texts[j * n : (j + 1) * n] for j in range(len(prompts))],
            ids.repeat_interleave(n, 0),
            att.repeat_interleave(n, 0),
            y,
            mask,
            logp * mask,
            ended,
        )

    def greedy(self, prompts: list[str], max_new: int, batch: int = 64) -> list[str]:
        """The greedy reply to each prompt (for evaluation). Prompts are taken in batches of similar length, longest
        first; the batches depend only on the prompts, so a rerun gives the same replies on the same hardware."""
        if not prompts:
            return []
        size = [len(x) for x in self.tok(prompts, add_special_tokens=False).input_ids]
        order = sorted(range(len(prompts)), key=lambda i: (-size[i], i))
        out: list[str] = [""] * len(prompts)
        with self.merged():
            for i in range(0, len(order), batch):
                rows = order[i : i + batch]
                ids, att = self.encode([prompts[j] for j in rows])
                texts = self.texts(self.decode(ids, att, max_new, temperature=0)[0])[0]
                for j, t in zip(rows, texts, strict=True):
                    out[j] = t
        return out

    @torch.no_grad()
    def next_logits(self, prompts: list[str], tokens: list[int], budget: int = 16000) -> torch.Tensor:
        """float32 logits of the given tokens as the token after each prompt: (len(prompts), len(tokens)), on the CPU.
        Prompts are read in batches of similar length, of at most `budget` tokens with padding (memory only), which
        depend only on the prompts."""
        if not prompts:
            return torch.zeros(0, len(tokens))
        size = torch.tensor([len(x) for x in self.tok(prompts, add_special_tokens=False).input_ids], dtype=torch.long)
        out = torch.zeros(len(prompts), len(tokens))
        for rows, _, _ in slices(torch.arange(len(prompts)), size, torch.zeros_like(size), budget):
            ids, att = self.encode([prompts[i] for i in rows.tolist()])
            pos = (att.cumsum(1) - 1).clamp_min(0)
            h = self.model.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).last_hidden_state
            out[rows] = self.head(h[:, -1])[:, tokens].cpu()
        return out

    def logprobs(
        self, prompt: torch.Tensor, prompt_mask: torch.Tensor, reply: torch.Tensor, reply_mask: torch.Tensor
    ) -> torch.Tensor:
        """Log-probabilities of the reply tokens as one vector, in the order of reply_mask's true entries."""
        x, m = torch.cat([prompt, reply], 1), torch.cat([prompt_mask, reply_mask.to(prompt_mask.dtype)], 1)
        pos = (m.cumsum(1) - 1).clamp_min(0)
        h = self.model.model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False).last_hidden_state
        logp = self.head(h[:, -reply.shape[1] - 1 : -1][reply_mask]).log_softmax(-1)
        return logp.gather(-1, reply[reply_mask][:, None])[:, 0]


def repeat_rows(cache: StaticCache, n: int) -> None:
    """Each row of a filled cache n times over, in place (a static cache has no batch_repeat_interleave of its own)."""
    for layer in cache.layers:
        layer.keys = layer.keys.repeat_interleave(n, 0)
        layer.values = layer.values.repeat_interleave(n, 0)
        layer.batch_size *= n


def slices(
    rows: torch.Tensor, prompt_len: torch.Tensor, reply_len: torch.Tensor, budget: int
) -> Iterator[tuple[torch.Tensor, int, int]]:
    """Split rows into groups of similar length whose padded size stays within `budget` tokens. Gives (rows, longest
    prompt, longest reply)."""
    rows = rows[(prompt_len[rows] + reply_len[rows]).argsort(descending=True, stable=True)]
    p, r = prompt_len[rows].tolist(), reply_len[rows].tolist()
    i = 0
    while i < len(rows):
        a, b, j = p[i], r[i], i + 1
        while j < len(rows) and (j - i + 1) * (max(a, p[j]) + max(b, r[j])) <= budget:
            a, b, j = max(a, p[j]), max(b, r[j]), j + 1
        yield rows[i:j], a, b
        i = j
