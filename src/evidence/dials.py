"""Protocol v3b's dial arms as rewards for curve.py's --extra and regime.py (protocol/v3/PROTOCOL.md).

Each factory gives a scorer, scorer(item, quotes) -> one number per quote: score.dial of the quote alone, with the
item's weights from the task's label statistic (the gain statistic, as training's dial arms read it). A candidate's
value is therefore the training reward of a reply that quotes it and passes the gate, less the 1 that every such reply
gets: the convention of curve's training arms. The scorers are for items whose note the statistic did not count (dev
and test): on a training note the weights would differ from training's, which leaves the note out, so they refuse one.

Specs for --extra, one value or two joined by a comma:
- topk=evidence.dials:topk:K,L   the topk arm with train.py's --top-k K and --top-words L
- power=evidence.dials:power:P   --power P
- trap=evidence.dials:trap:W,B   --trap-words W and --trap-bonus B
- mixw=evidence.dials:mixw:S     --mix-share S
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from evidence import score, tasks

Scorer = Callable[[object, Sequence[str]], np.ndarray]
_STATISTICS: dict[str, object] = {}


def weights(item) -> dict[str, float] | None:
    """The item's evidence weights from its task's gain statistic, which never saw the item's note."""
    if item.task not in _STATISTICS:
        _STATISTICS[item.task] = tasks.get(item.task).statistic()
    stat = _STATISTICS[item.task]
    if item.note.id in getattr(stat, "index", {}):
        raise ValueError(
            f"note {item.note.id} was counted by the label statistic: the dial scorers are for dev and test"
        )
    return stat.weights(item.note, item.label, False)


def _values(text: str, kinds: Sequence[type]) -> tuple:
    parts = text.split(",")
    if len(parts) != len(kinds):
        raise ValueError(f"{text!r}: give {len(kinds)} value(s) joined by commas")
    return tuple(kind(p) for kind, p in zip(kinds, parts, strict=True))


def _scorer(arm: str, setting: dict, cut_of: Callable | None = None) -> Scorer:
    def f(item, quotes: Sequence[str]) -> np.ndarray:
        w = weights(item)
        cut = cut_of(item, w) if cut_of else None
        return np.array([score.dial(arm, [q], w, setting, cut) for q in quotes], dtype=float)

    return f


def topk(arg: str) -> Scorer:
    k, L = _values(arg, (int, int))
    if k < 1 or L < 1:
        raise ValueError(f"topk {arg!r}: K and L are at least 1")
    from evidence.train import top_cut  # the cut as training computes it, from the item's candidates of L words

    return _scorer("topk", {"top_k": k, "top_words": L}, lambda item, w: top_cut(item, w, k, L))


def power(arg: str) -> Scorer:
    (p,) = _values(arg, (float,))
    if p <= 0:
        raise ValueError(f"power {arg!r}: the power is above 0")
    return _scorer("power", {"power": p})


def trap(arg: str) -> Scorer:
    w, b = _values(arg, (int, float))
    if w < 1 or b <= 0:
        raise ValueError(f"trap {arg!r}: W is at least 1 and the bonus above 0")
    return _scorer("trap", {"trap_words": w, "trap_bonus": b})


def mixw(arg: str) -> Scorer:
    (s,) = _values(arg, (float,))
    if not 0 <= s <= 1:
        raise ValueError(f"mixw {arg!r}: the share is in [0, 1]")
    return _scorer("mixw", {"mix_share": s})
