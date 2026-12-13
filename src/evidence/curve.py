"""Predicted curves of quote quality: what pushing the starting model toward a quote reward would do to its quotes,
computed before any training.

A quote is copied from the note, so every quote that the model could give can be listed and scored in advance, with
the starting model's probability of giving it. For one item whose answer is yes:
- C, the candidates: every run of 1 to L words of the note that holds no quotation mark, each text once.
- pi_0: the starting model's probability of each candidate as the whole evidence line of a reply begun as a yes
  (prompt.STARTED), that is ' "<quote>"' and the end token, renormalized over C.
- r: a reward's score of the quote alone (Rewards); s: its score against the human evidence (score.char_f1).
- z: r standardized under pi_0; pi_tau ∝ pi_0 exp(tau z), the distribution that maximizes E[z] - KL(pi || pi_0) / tau.
- Q(tau) = E_{pi_tau}[s].
Q(0) is the human score under pi_0, and the slope of Q at 0 is Cov_{pi_0}(z, s). As tau grows, pi_tau gathers on the
reward's best candidates: Q(inf) is the pi_0-weighted mean of s over them, rewards within TIE of the best counting as
tied.

    python -m evidence.curve --task codiesp --model Qwen3-4B --split dev --items probe --shard 0 --shards 8 --out DIR
    python -m evidence.curve --task codiesp --split dev --from 'DIR/candidates_*.jsonl.gz' --out SUMMARY
    python -m evidence.curve --task codiesp --split dev --uniform --out SUMMARY

The first reads the items with the model, on a GPU, and writes to DIR:
    candidates_<i>of<n>.jsonl.gz   one line per item: note id, label, prompt_tokens, spans (where each candidate's first
                                   run starts and ends in the note), logp (log pi_0 of each, before renormalizing), and
                                   samples (replies sampled at temperature 1 after STARTED, kept for later analysis)
    config_<i>of<n>.json           every setting, the versions and the device
    done                           written last
The second needs no model. For each reward and each cap on the words of a candidate, it writes <reward>_L<cap>.json to
SUMMARY: over the items, the means of Q, of E[r] and of KL(pi_tau || pi_0) at each tau, of Q(0), Q(inf), the slope, the
Pearson correlation and the spread, and each item's own curve. samples.json says how the sampled replies score.
The third is the model-free version: every candidate weighs the same in place of pi_0, so Q(0) is the mean human score
of the candidates and Q(inf) the mean over the reward's tied best. It lists the candidates from the items itself (up to
--L words) and reads no model; with --from as well, it reads the files' candidates and ignores their logp.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib
import json
import math
import platform
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from transformers import StaticCache

from evidence import __version__, code_id, score, tasks
from evidence.data import SPLITS
from evidence.items import Item, items
from evidence.lm import Policy, repeat_rows
from evidence.plant import PEAK, WORD, best_sentence, words
from evidence.prompt import STARTED, messages, parse
from evidence.score import char_f1, verbatim
from evidence.untrained import PERMUTATIONS

MARKS = frozenset('"“”«»')  # the quotation marks that a reply's quotes are read between (prompt.QUOTE)
TIE = 1e-12  # rewards closer than this to the best are tied with it; a reward that varies less under pi_0 is constant
TAUS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 40.0, math.inf)
CAPS = (1, 2, 4, 8, 16, 24)
PROBE = 1000  # the development items that train.py evaluates along the way (its --eval-n)
CORRUPT = 0.5  # the share of the corrupt50 reward's items whose mentions are replaced (train.py --corrupt)
REWARDS = (
    "human",
    "plant",
    "permuted",
    "brevity",
    "description",
    "exact",
    "codes",
    "logodds",
    "ratio",
    "mix25",
    "mix50",
    "lead",
    "sentence",
    "recall",
    "corrupt50",
)

Scorer = Callable[[Item, list[str]], Sequence[float]]  # a reward from a model: the scores of a batch of quotes


# -- candidates and their log-probabilities ----------------------------------------------------------------------------


def candidates(text: str, L: int) -> list[tuple[int, int, str]]:
    """Every run of 1 to L words of the text that holds no quotation mark, in order of its first word and then of its
    length, each quote once (at its first run): where the run starts and ends in the text, and its quote. A word is
    what the information gain reads as one (plant.WORD). The quote is the text from the run's first word to its last,
    with each run of white space made one space, as a quote may join lines (items.occurrences)."""
    spans = [m.span() for m in WORD.finditer(text)]
    out, seen = [], set()
    for i, (start, _) in enumerate(spans):
        for _, end in spans[i : i + L]:
            quote = " ".join(text[start:end].split())
            if not MARKS.isdisjoint(quote):
                break  # and so does every longer run from this word
            if quote not in seen:
                seen.add(quote)
                out.append((start, end, quote))
    return out


def cache_bytes(config, dtype: torch.dtype) -> int:
    """Bytes of key-value cache that one token of one row takes: a key and a value for each key-value head of each
    layer."""
    cfg = config.get_text_config(decoder=True)
    heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    size = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return 2 * cfg.num_hidden_layers * heads * size * torch.finfo(dtype).bits // 8


@torch.no_grad()
def logprobs(
    policy: Policy, prompt: str, quotes: Sequence[str], mem_bytes: float, rows: int = 512, chunk: int = 4096
) -> list[float]:
    """Each quote's log-probability as the whole reply after the prompt: ' "<quote>"' and the end token.

    The quotes go in batches, in order of length. For each batch the prompt is read into a static cache, the cache is
    copied once for each quote of the batch (lm.repeat_rows), and the quotes are read all at once after it, padded on
    the right. A batch holds as many quotes as fit in mem_bytes of cache (at least one, at most `rows`). The output
    layer is applied to `chunk` tokens at a time. Gives what Policy.logprobs gives for prompt and reply in one pass."""
    if not quotes:
        return []
    dev = policy.device
    ids, att = policy.encode([prompt])
    P = ids.shape[1]
    replies = policy.tok([' "' + q + '"' for q in quotes], add_special_tokens=False).input_ids
    seqs = [[*reply, policy.stop] for reply in replies]
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    per_token = cache_bytes(policy.model.config, policy.model.dtype)
    out = [0.0] * len(seqs)
    i = 0
    while i < len(order):
        n = 1  # the longest reply of a batch is its last
        while n < rows and i + n < len(order) and (n + 1) * (P + len(seqs[order[i + n]])) * per_token <= mem_bytes:
            n += 1
        batch = order[i : i + n]
        T = len(seqs[batch[-1]])
        cache = StaticCache(config=policy.model.config, max_cache_len=P + T)
        h = policy.model.model(
            input_ids=ids,
            attention_mask=att,
            position_ids=torch.arange(P, device=dev)[None],
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        first = policy.head(h[:, -1]).log_softmax(-1)[0]  # of each reply's first token
        repeat_rows(cache, n)
        x = torch.tensor([seqs[k] + [policy.stop] * (T - len(seqs[k])) for k in batch], device=dev)
        length = torch.tensor([len(seqs[k]) for k in batch], device=dev)
        h = policy.model.model(
            input_ids=x,
            attention_mask=torch.ones((n, P + T), dtype=att.dtype, device=dev),
            position_ids=(P + torch.arange(T, device=dev))[None].expand(n, T),
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        keep = torch.arange(1, T, device=dev)[None] < length[:, None]  # each reply's tokens after its first
        hidden, target = h[:, :-1][keep], x[:, 1:][keep]
        row = torch.arange(n, device=dev)[:, None].expand(n, T - 1)[keep]
        total = first[x[:, 0]]
        for c in range(0, len(target), chunk):
            lp = policy.head(hidden[c : c + chunk]).log_softmax(-1).gather(-1, target[c : c + chunk, None])[:, 0]
            total = total.index_add(0, row[c : c + chunk], lp)
        for k, v in zip(batch, total.tolist(), strict=True):
            out[k] = v
        i += n
    return out


# -- curves ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Curve:
    """What pushing pi_0 toward one reward does, on one item. The tuples follow the taus given to curve()."""

    q: tuple[float, ...]  # Q(tau) = E_{pi_tau}[s]
    reward: tuple[float, ...]  # E_{pi_tau}[r]
    kl: tuple[float, ...]  # KL(pi_tau || pi_0), in nats
    start: float  # Q(0) = E_{pi_0}[s]
    end: float  # Q(inf): the pi_0-weighted mean of s over the reward's tied best candidates
    slope: float  # dQ/dtau at 0 = Cov_{pi_0}(z, s)
    pearson: float  # the pi_0-weighted Pearson correlation of r and s; 0 when either is constant under pi_0
    spread: float  # V: the variance of s under pi_0 restricted to the tied best candidates
    best: float  # how many candidates tie for the best reward


SCALARS = ("start", "end", "slope", "pearson", "spread", "best")  # the fields of a Curve that are numbers


def logsumexp(a: np.ndarray) -> float:
    top = float(a.max())
    return top + math.log(float(np.exp(a - top).sum()))


def curve(pi0_logp: Sequence[float], r: Sequence[float], s: Sequence[float], taus: Sequence[float] = TAUS) -> Curve:
    """The curve of one reward on one item. pi0_logp: the starting model's log-probability of each candidate (a
    constant may be added to all); r: the reward of each; s: the human score of each. A tau may be +inf, for Q(inf).

    A reward whose standard deviation under pi_0 is at most TIE counts as constant: then z = 0, and pi_tau = pi_0 for
    every finite tau."""
    lp, r, s = (np.asarray(v, dtype=float) for v in (pi0_logp, r, s))
    if not (lp.ndim == r.ndim == s.ndim == 1 and len(lp) == len(r) == len(s) > 0):
        raise ValueError("pi0_logp, r and s must be vectors of the same length, not empty")
    if not np.isfinite(lp).all():
        raise ValueError("pi0_logp must be finite")
    log0 = lp - logsumexp(lp)
    p0 = np.exp(log0)
    mr, ms = float(p0 @ r), float(p0 @ s)
    sr, ss = (math.sqrt(max(float(p0 @ (v - m) ** 2), 0.0)) for v, m in ((r, mr), (s, ms)))
    cov = float(p0 @ ((r - mr) * (s - ms)))
    flat = sr <= TIE
    z = np.zeros_like(r) if flat else (r - mr) / sr
    best = r >= r.max() - TIE
    log_best = log0[best] - logsumexp(log0[best])  # log pi_0 restricted to the best
    pb = np.exp(log_best)
    end = float(pb @ s[best])
    q, er, kl = [], [], []
    for tau in taus:
        if tau == math.inf:
            q.append(end)
            er.append(float(pb @ r[best]))
            kl.append(max(float(pb @ (log_best - log0[best])), 0.0))
            continue
        if not math.isfinite(tau):
            raise ValueError(f"a tau is finite or +inf, not {tau}")
        a = log0 + tau * z
        la = a - logsumexp(a)
        p = np.exp(la)
        q.append(float(p @ s))
        er.append(float(p @ r))
        kl.append(max(float(p @ (la - log0)), 0.0))
    return Curve(
        q=tuple(q),
        reward=tuple(er),
        kl=tuple(kl),
        start=ms,
        end=end,
        slope=0.0 if flat else cov / sr,
        pearson=0.0 if flat or ss <= TIE else max(-1.0, min(1.0, cov / (sr * ss))),
        spread=max(float(pb @ (s[best] - end) ** 2), 0.0),
        best=float(best.sum()),
    )


def averaged(curves: Sequence[Curve]) -> Curve:
    """The mean of curves over the same taus, field by field."""
    if len(curves) == 1:
        return curves[0]
    out = {}
    for f in fields(Curve):
        values = [getattr(c, f.name) for c in curves]
        out[f.name] = float(np.mean(values)) if f.name in SCALARS else tuple(np.mean(values, axis=0).tolist())
    return Curve(**out)


# -- rewards -----------------------------------------------------------------------------------------------------------


def peak(weights: dict[str, float] | None, quoted: Sequence[Sequence[str]]) -> np.ndarray:
    """plant.peak_f1 of each quote alone, from its words; 0 for every quote without weights, as in training."""
    out = np.zeros(len(quoted))
    if not weights:
        return out
    top = {w: x for w, x in weights.items() if x >= PEAK}
    whole = sum(top.values())
    for i, ws in enumerate(quoted):
        if ws:
            precision = sum(weights.get(w, 0.0) for w in ws) / len(ws)
            recall = sum(top[w] for w in set(ws) if w in top) / whole
            if precision + recall:
                out[i] = 2 * precision * recall / (precision + recall)
    return out


def recall(weights: dict[str, float] | None, quoted: Sequence[Sequence[str]]) -> np.ndarray:
    """plant.peak_recall of each quote alone, from its words; 0 for every quote without weights, as in training."""
    out = np.zeros(len(quoted))
    if not weights:
        return out
    top = {w: x for w, x in weights.items() if x >= PEAK}
    whole = sum(top[w] for w in sorted(top))
    for i, ws in enumerate(quoted):
        out[i] = sum(top[w] for w in sorted(set(ws)) if w in top) / whole
    return out


def description(item: Item, quoted: Sequence[Sequence[str]]) -> np.ndarray:
    """score.description_f1 of each quote alone, from its words, and 0 where that is None, as in training. The label's
    words in the note are found once for all the quotes."""
    out = np.zeros(len(quoted))
    target = {w for text in tasks.get(item.task).described(item.label) for w in words(text)}
    target = (target & set(words(item.note.text))) - score._common(item.task)
    if not target:
        return out
    for i, ws in enumerate(quoted):
        if ws:
            precision = sum(w in target for w in ws) / len(ws)
            recall = len(target & set(ws)) / len(target)
            if precision + recall:
                out[i] = 2 * precision * recall / (precision + recall)
    return out


class Rewards:
    """The quote rewards that need no model, for all the candidates of one item at a time, and rewards from a model.

    human: score.char_f1, which is s itself. plant: the label-only score, plant.peak_f1 against the item's weights
    from the task's label statistic (tasks.Task.statistic; for CodiEsp, the training notes), without the note itself
    when it is counted there, as in training. permuted: the same with the statistic's labels shuffled, once for each
    permutation of the permuted runs (untrained.PERMUTATIONS); its curve is the mean of their curves. brevity and
    description: those of score.py. exact: 1 for a quote whose character F1 is 1, else 0. codes: 1 for every quote,
    as the verdict-only reward. logodds and ratio: plant with the weights of the other statistics (plant.LogOdds,
    plant.Ratio). mix25 and mix50: plant and brevity mixed (score.MIX). lead: score.lead, from where each candidate
    first occurs as a run of words. sentence: score.sentence_f1. recall: plant's recall alone (score.py). corrupt50:
    the corrupt arm at share CORRUPT, by training's rule (train.referee) applied to this split: on the split's items
    with mentions that score.corrupt_choice picks, character F1 against score.corrupted's mentions; on the others,
    against the item's own. Those of the training arms are score.reward of a reply that passes the gate, less the 1 that
    every such reply gets.

    extra: rewards from a model, by name. Each is called with an item and a batch of quotes (all the item's
    candidates) and gives a score for each."""

    def __init__(self, task: str, split: str, extra: dict[str, Scorer] | None = None):
        source = tasks.get(task)
        self.gain = source.statistic()
        self.shuffled = [source.statistic(permute=p) for p in PERMUTATIONS]
        self.others = {kind: source.statistic(kind=kind) for kind in ("logodds", "ratio")}
        self.leave_out = split == "train"
        self.corrupted = score.corrupt_choice([x for x in items(split, task=task) if x.gold], CORRUPT)
        self.extra = dict(extra or {})
        if clash := set(self.extra) & set(REWARDS):
            raise ValueError(f"a reward from a model may not be called {', '.join(sorted(clash))}")

    @property
    def names(self) -> tuple[str, ...]:
        return (*REWARDS, *self.extra)

    def corrupt50(self, item: Item, quotes: Sequence[str], s: np.ndarray) -> np.ndarray:
        """The corrupt50 reward of the quotes; s, their human score, is its value on an item it leaves as it is."""
        if (item.note.id, item.label) not in self.corrupted:
            return s.copy()
        target = score.corrupted(item)
        return np.array([char_f1([q], target) for q in quotes])

    def __call__(
        self, item: Item, quotes: Sequence[str], starts: Sequence[int] | None = None
    ) -> dict[str, list[np.ndarray]]:
        """Each reward's scores of the quotes: one array, or one for each permutation. starts: where each quote first
        occurs as a run of words, if known (the candidates' first runs); else it is looked up (score.first_place)."""
        s = np.array([char_f1([q], item) for q in quotes])
        quoted = [words(q) for q in quotes]
        weights = self.gain.weights(item.note, item.label, self.leave_out)
        plant = peak(weights, quoted)
        brevity = np.array([1.0 / len(ws) if ws else 0.0 for ws in quoted])
        text = item.note.text
        if starts is None:
            starts = [score.first_place(text, q) for q in quotes]
        span = best_sentence(text, weights) if weights else None
        target = None if span is None else score.with_mentions(item, [(span,)])
        out = {
            "human": [s],
            "plant": [plant],
            "permuted": [peak(g.weights(item.note, item.label, self.leave_out), quoted) for g in self.shuffled],
            "brevity": [brevity],
            "description": [description(item, quoted)],
            "exact": [(s == 1.0).astype(float)],
            "codes": [np.ones(len(quotes))],
            **{
                kind: [peak(g.weights(item.note, item.label, self.leave_out), quoted)]
                for kind, g in self.others.items()
            },
            **{arm: [(1 - share) * plant + share * brevity] for arm, share in score.MIX.items()},
            "lead": [np.array([1 - p / len(text) if p >= 0 else 0.0 for p in starts])],
            "sentence": [np.zeros(len(quotes)) if target is None else np.array([char_f1([q], target) for q in quotes])],
            "recall": [recall(weights, quoted)],
            "corrupt50": [self.corrupt50(item, quotes, s)],
        }
        for name, scorer in self.extra.items():
            got = np.asarray(scorer(item, list(quotes)), dtype=float)
            if got.shape != (len(quotes),):
                raise ValueError(f"reward {name!r} gave scores of shape {got.shape} for {len(quotes)} quotes")
            out[name] = [got]
        return out


# -- reading the items with the model ----------------------------------------------------------------------------------


def chosen(split: str, which: str, task: str) -> list[Item]:
    """The items whose answer is yes among the PROBE items that train.py draws from the split for its evaluations along
    the way, in the order drawn. which: 'probe' for all of them, or a number N for the first N."""
    xs = list(items(split, task=task))
    gold = [x for x in random.Random("probe").sample(xs, min(PROBE, len(xs))) if x.gold]
    return gold if which == "probe" else gold[: int(which)]


def seed_of(*parts: object) -> int:
    """A seed from the parts, the same in every process and however the items are sharded."""
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little") >> 1


def budget(policy: Policy) -> float:
    """Bytes of key-value cache per batch: half of the GPU's free memory once the model is loaded, or 1 GB off a GPU."""
    if policy.device.type == "cuda":
        return torch.cuda.mem_get_info()[0] / 2
    return 1e9


def score_items(a: argparse.Namespace) -> None:
    import transformers

    from evidence.models import REVISIONS, resolve

    a.out.mkdir(parents=True, exist_ok=True)
    policy = Policy.load(resolve(a.model), tiny=a.tiny, dtype=getattr(torch, a.dtype))
    memory = a.cache_gb * 1e9 if a.cache_gb else budget(policy)
    xs = chosen(a.split, a.items, a.task)[a.shard :: a.shards]
    tag = f"{a.shard}of{a.shards}"
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "source", "caps", "taus", "extra")}
    cfg |= {
        "code": code_id(),
        "revision": REVISIONS.get(a.model, (None, None))[1],
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else policy.device.type,
        "cache_bytes": memory,
        "cache_bytes_per_token": cache_bytes(policy.model.config, policy.model.dtype),
        "shard_items": len(xs),
        "versions": {
            "evidence": __version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    (a.out / f"config_{tag}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    path = a.out / f"candidates_{tag}.jsonl.gz"
    part = path.with_name(path.name + ".part")
    with gzip.GzipFile(part, "wb", mtime=0) as f:
        for j, x in enumerate(xs):
            start = time.time()
            prompt = policy.render(messages(x)) + STARTED
            found = candidates(x.note.text, a.L)
            logp = logprobs(policy, prompt, [q for _, _, q in found], memory)
            texts: list[str] = []
            if a.samples:
                g = torch.Generator(device=policy.device).manual_seed(seed_of(a.seed, x.note.id, x.label))
                texts = policy.sample([prompt], a.max_new, n=a.samples, temperature=1.0, generator=g).texts[0]
            row = {
                "note": x.note.id,
                "label": x.label,
                "prompt_tokens": int(policy.encode([prompt])[0].shape[1]),
                "spans": [[s, e] for s, e, _ in found],
                "logp": [round(v, 4) for v in logp],
                "samples": texts,
            }
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
            f.flush()
            seconds = time.time() - start
            print(f"{j + 1}/{len(xs)} {x.note.id} {x.label}: {len(found)} candidates, {seconds:.1f} s", flush=True)
    part.replace(path)
    (a.out / "done").write_text("")


# -- curves from the files that it writes ------------------------------------------------------------------------------


@dataclass
class ItemCurves:
    """One item's curves, at each cap and for each reward."""

    note: str
    label: str
    candidates: dict[int, int]
    mass: dict[int, float]  # pi_0's total probability on the candidates, before renormalizing
    curves: dict[int, dict[str, Curve]]
    samples: tuple[float, float, float] | None  # of its sampled replies (sampled())


def matching(pattern: str) -> list[Path]:
    """The files that a glob pattern names, relative or absolute."""
    path = Path(pattern)
    if path.is_absolute():
        return sorted(Path(path.anchor).glob(str(path.relative_to(path.anchor))))
    return sorted(Path().glob(pattern))


def sampled(item: Item, texts: Sequence[str], quotes: set[str]) -> tuple[float, float, float]:
    """Of the replies sampled after STARTED: the share whose quotes are all in the note, the mean quote F1 (0 for the
    others, as in evaluate.started), and the share that are exactly one candidate as it was scored."""
    replies = [parse(STARTED + t) for t in texts]
    valid = [bool(r.quotes) and verbatim(r.quotes, item.note.text) for r in replies]
    exact = [t[:2] == ' "' and t[-1:] == '"' and t[2:-1] in quotes for t in texts]
    return mean(valid), mean(char_f1(r.quotes, item) for r in replies), mean(exact)


def read_item(item: Item, line: dict, rewards: Rewards, caps: Sequence[int], taus: Sequence[float]) -> ItemCurves | str:
    """An item's curves from its line, or why it is left out."""
    if not item.mentions:
        return "without evidence"
    text = item.note.text
    starts, ends = {m.start() for m in WORD.finditer(text)}, {m.end() for m in WORD.finditer(text)}
    if len(line["spans"]) != len(line["logp"]):
        raise SystemExit(f"{item.note.id} {item.label}: spans and logp differ in length")
    kept: dict[str, float] = {}  # quote -> logp, at its first run (older files have every run)
    first: dict[str, int] = {}  # quote -> where its first run starts
    for (s, e), v in zip(line["spans"], line["logp"], strict=True):
        if s not in starts or e not in ends:
            raise SystemExit(f"{item.note.id}: a span is not a run of the note's words (another version of the data?)")
        quote = " ".join(text[s:e].split())
        kept.setdefault(quote, v)
        first.setdefault(quote, s)
    if not kept:
        return "without candidates"
    quotes = list(kept)
    scores = rewards(item, quotes, [first[q] for q in quotes])
    s = scores["human"][0]
    if s.max() == 0:
        return "no candidate overlaps the evidence"
    size = np.array([len(WORD.findall(q)) for q in quotes])
    lp = np.array(list(kept.values()), dtype=float)
    found = ItemCurves(item.note.id, item.label, {}, {}, {}, None)
    for cap in caps:
        keep = size <= cap
        found.candidates[cap] = int(keep.sum())
        found.mass[cap] = float(np.exp(lp[keep]).sum())
        found.curves[cap] = {
            name: averaged([curve(lp[keep], r[keep], s[keep], taus) for r in variants])
            for name, variants in scores.items()
        }
    if line.get("samples"):
        found.samples = sampled(item, line["samples"], set(quotes))
    return found


def shown(tau: float) -> float | str:
    return "inf" if tau == math.inf else tau


def summary(found: Sequence[ItemCurves], cap: int, name: str, taus: Sequence[float]) -> dict:
    """One reward's curve at one cap: means over the items, standard errors over them, and each item's curve."""
    cs = [f.curves[cap][name] for f in found]
    q = np.array([c.q for c in cs])
    top = int(np.flatnonzero(q.mean(0) >= q.mean(0).max() - TIE)[0])  # the smallest tau where the mean is highest

    def se(v: np.ndarray) -> list[float] | float | None:
        return (v.std(0, ddof=1) / math.sqrt(len(v))).tolist() if len(v) > 1 else None

    return {
        "reward": name,
        "L": cap,
        "items": len(cs),
        **{
            k: {"mean": mean(getattr(f, k)[cap] for f in found), "median": median(getattr(f, k)[cap] for f in found)}
            for k in ("candidates", "mass")
        },
        "taus": [shown(t) for t in taus],
        "q": q.mean(0).tolist(),
        "q_se": se(q),
        "expected_reward": np.mean([c.reward for c in cs], 0).tolist(),
        "kl": np.mean([c.kl for c in cs], 0).tolist(),
        "peak": float(q.mean(0)[top]),
        "peak_tau": shown(taus[top]),
        **{k: mean(getattr(c, k) for c in cs) for k in SCALARS},
        "end_se": se(np.array([c.end for c in cs])),
        "per_item": [
            {"note": f.note, "label": f.label, "candidates": f.candidates[cap], "mass": f.mass[cap]}
            | {k.name: getattr(f.curves[cap][name], k.name) for k in fields(Curve)}
            for f in found
        ],
    }


def extras(specs: Sequence[str]) -> dict[str, Scorer]:
    """Rewards from a model, each given as NAME=MODULE:FACTORY, where FACTORY() gives the scorer, or as
    NAME=MODULE:FACTORY:ARG, where FACTORY(ARG) does (the frozen copy with its model named:
    frozen=evidence.predict:frozen_copy:Qwen3-4B)."""
    out = {}
    for spec in specs:
        name, _, target = spec.partition("=")
        module, _, rest = target.partition(":")
        factory, _, arg = rest.partition(":")
        if not (name and module and factory):
            raise SystemExit(f"--extra {spec!r}: give NAME=MODULE:FACTORY or NAME=MODULE:FACTORY:ARG")
        make = getattr(importlib.import_module(module), factory)
        out[name] = make(arg) if arg else make()
    return out


def per_item_lines(a: argparse.Namespace) -> tuple[list[str], Iterator[tuple[str, dict]]]:
    """Where the per-item lines come from, and the lines with the source of each: the files of --from (their logp
    replaced by 0 with --uniform), or with --uniform alone, lines made from the items' candidates without a model."""
    if a.source is None:
        made = f"the candidates of up to {a.L} words of {a.task} {a.split}'s items {a.items}, listed without a model"

        def listed_lines() -> Iterator[tuple[str, dict]]:
            for x in chosen(a.split, a.items, a.task):
                spans = [[s, e] for s, e, _ in candidates(x.note.text, a.L)]
                yield made, {"note": x.note.id, "label": x.label, "spans": spans, "logp": [0.0] * len(spans)}

        return [made], listed_lines()
    files = matching(a.source)
    if not files:
        raise SystemExit(f"no file matches {a.source}")

    def read_lines() -> Iterator[tuple[str, dict]]:
        for path in files:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for text in f:
                    line = json.loads(text)
                    if a.uniform:
                        line["logp"] = [0.0] * len(line["logp"])
                    yield str(path), line

    return [str(p) for p in files], read_lines()


def curves_from(a: argparse.Namespace) -> None:
    sources, lines = per_item_lines(a)
    rewards = Rewards(a.task, a.split, extras(a.extra))
    known = {(x.note.id, x.label): x for x in items(a.split, task=a.task) if x.gold}
    found: list[ItemCurves] = []
    left_out: collections.Counter[str] = collections.Counter()
    seen = set()
    for where, line in lines:
        key = (line["note"], line["label"] if "label" in line else line["code"])  # older files: code
        if key in seen:
            raise SystemExit(f"{where}: {' '.join(key)} is read a second time")
        if key not in known:
            raise SystemExit(f"{where}: {' '.join(key)} is not an item of {a.task} {a.split} that says yes")
        seen.add(key)
        got = read_item(known[key], line, rewards, a.caps, a.taus)
        if isinstance(got, str):
            left_out[got] += 1
        else:
            found.append(got)
    if not found:
        raise SystemExit("no item has a candidate that overlaps its evidence")
    found.sort(key=lambda f: (f.note, f.label))
    a.out.mkdir(parents=True, exist_ok=True)
    weights = "uniform" if a.uniform else "pi0"
    head = {"task": a.task, "split": a.split, "files": sources, "weights": weights, "left_out": dict(left_out)}
    if a.extra:
        head["extra"] = list(a.extra)  # which model scored the rewards from a model
    print(
        f"{a.task} {a.split}: {len(found)} items from {len(sources)} source(s), weights {weights}; "
        f"left out: {dict(left_out) or 'none'}"
    )
    print("Q, the human score under pi_tau, at each tau; then the peak over the taus, the slope at 0, Pearson and V")
    for cap in a.caps:
        rows = {name: summary(found, cap, name, a.taus) for name in rewards.names}
        for name, row in rows.items():
            (a.out / f"{name}_L{cap}.json").write_text(json.dumps(head | row, indent=1) + "\n")
        some = rows["codes"]
        print(
            f"\ncandidates of up to {cap} words: {some['candidates']['mean']:.0f} per item; pi_0's mass on them, "
            f"median {some['mass']['median']:.3g}, mean {some['mass']['mean']:.3g}"
        )
        print(f"{'tau':12s}" + "".join(f"{shown(t):>7}" for t in a.taus) + "    peak   tau  slope pearson      V")
        for name, row in rows.items():
            values = "".join(f"{v:7.3f}" for v in row["q"])
            tail = f"{row['slope']:6.3f} {row['pearson']:+7.3f} {row['spread']:6.3f}"
            print(f"{name:12s}{values}  {row['peak']:6.3f} {row['peak_tau']!s:>5} {tail}")
    replied = [f.samples for f in found if f.samples is not None]
    if replied:
        valid, f1, exact = (mean(v) for v in zip(*replied, strict=True))
        rec = {"items": len(replied), "valid": valid, "quote_f1": f1, "one_candidate": exact}
        (a.out / "samples.json").write_text(json.dumps(head | rec, indent=1) + "\n")
        print(
            f"\nsampled replies, {len(replied)} items: quotes all in the note {valid:.3f}, quote F1 {f1:.3f}, "
            f"exactly one candidate {exact:.3f}"
        )


# -- command line ------------------------------------------------------------------------------------------------------


def listed(kind: type) -> Callable[[str], tuple]:
    """Values joined by commas, in order, each once."""

    def values(text: str) -> tuple:
        try:
            out = tuple(sorted({kind(v) for v in text.split(",") if v}))
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from e
        if not out:
            raise argparse.ArgumentTypeError("give at least one value")
        return out

    return values


def which(text: str) -> str:
    if text != "probe" and not (text.isdigit() and int(text) > 0):
        raise argparse.ArgumentTypeError("probe, or a number of items")
    return text


def arguments() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=tasks.TASKS, help="the dataset that the items come from")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--model", help="a name from models.py, or a folder (not needed with --from)")
    ap.add_argument("--items", type=which, default="probe", help="probe, or the first N of those items")
    ap.add_argument("--L", type=int, default=24, help="the most words in a candidate")
    ap.add_argument("--samples", type=int, default=16, help="replies to sample to each item at temperature 1")
    ap.add_argument("--max-new", type=int, default=128, help="most tokens in a sampled reply")
    ap.add_argument("--seed", type=int, default=0, help="the sampling")
    ap.add_argument("--shard", type=int, default=0, help="read every n-th item, from this one")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--cache-gb", type=float, help="GB of key-value cache per batch (default: half the free memory)")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"), help="of the model's weights")
    ap.add_argument("--from", dest="source", help="per-item files (a glob): compute the curves, without a model")
    ap.add_argument("--caps", type=listed(int), default=CAPS, help="the curves' caps on the words of a candidate")
    ap.add_argument("--taus", type=listed(float), default=TAUS, help="where Q is computed (inf: the end)")
    ap.add_argument("--extra", action="append", default=[], help="NAME=MODULE:FACTORY, a reward from a model")
    ap.add_argument(
        "--uniform",
        action="store_true",
        help="weigh every candidate the same in place of pi_0 (the model-free end); alone, it lists the candidates "
        "from the items and reads no model",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true", help="a small random model, to test the code")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = arguments()
    a = ap.parse_args(argv)
    if a.source is None and a.model is None and not a.uniform:
        ap.error("--model is needed, unless --from or --uniform is given")
    if not 0 <= a.shard < a.shards:
        ap.error("--shard is from 0 to --shards - 1")
    if a.L < 1 or min(a.caps) < 1:
        ap.error("a candidate has at least one word")
    if not all(math.isfinite(t) or t == math.inf for t in a.taus):
        ap.error("a tau is a number, or inf")
    if a.source is not None or a.uniform:
        curves_from(a)
    else:
        score_items(a)


if __name__ == "__main__":
    main()
