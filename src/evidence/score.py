"""How a reply is scored: against the human evidence, and as a reward in each training arm.

Every arm gives 1 for a reply that passes the gate (a right verdict, and for a yes, quotes that are all in the note) and
0 otherwise. For a reply that passes on an item whose answer is yes, it adds a score q of the quotes, in [0, 1]:

    codes        none: the verdict only
    plant        soft F1 of the quotes against the peak of the item's label-only weights (plant.py)
    permuted     the same, with weights computed after the training notes' labels were shuffled among them
    human        character F1 against the annotated mentions (char_f1)
    brevity      1 over the number of words quoted: reads nothing about the evidence (a control)
    description  F1 of the quoted words against the words of the label's text that the note contains
    exact        1 when the quotes are exactly an annotated mention, else 0: a sparse reward (exact)
    corrupt      human, except that a fixed share of the training items have random runs of words of their note in
                 place of their mentions (corrupt_choice, corrupted)
    annotated    human on the items of a few training notes, the gate alone on the others (annotated_notes)
    frozen       how much the quotes alone, and their absence, sway the verdict of the model before training
                 (frozen.py, which computes q with the model)
    silver       character F1 against silver mentions read from a file, the gate alone where it has none (read_silver)
    logodds      plant, with the weights of the log-odds ratio with an informative prior (plant.LogOdds)
    ratio        plant, with Rusert's frequency ratio: weight 1 for each word whose ratio reaches 5 (plant.Ratio)
    mix25        plant and brevity mixed: 0.75 plant + 0.25 brevity
    mix50        0.5 plant + 0.5 brevity
    lead         how early the quotes come in the note (lead): reads nothing about the label or the evidence (a control)
    sentence     character F1 against the note's sentence that the label-only weights prefer (plant.best_sentence)
    recall       the recall of plant alone: the share of the peak's weight that the quotes hold, whatever their length
                 (plant.peak_recall), as a check that the evidence contains the key words

corrupt, annotated and silver score quotes as human does, against the mentions that the item is given in their place
(with_mentions). Only their rewards read those: the evaluations, and what a run logs, read the annotations.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path

from evidence import tasks
from evidence.data import Note, Span
from evidence.items import Item, occurrences
from evidence.plant import WORD, best_sentence, peak_f1, peak_recall, words
from evidence.prompt import Reply, parse

ARMS = (  # codes: the verdict only, in every task
    "codes",
    "plant",
    "permuted",
    "human",
    "brevity",
    "description",
    "exact",
    "corrupt",
    "annotated",
    "frozen",
    "silver",
    "logodds",
    "ratio",
    "mix25",
    "mix50",
    "lead",
    "sentence",
    "recall",
    # protocol v3b's arms (dial settings in DIALS; train.py's --top-k, --power, --trap-words, --trap-bonus, --mix-share)
    "answer",  # the verdict only, with no gate on the quotes: 1 for a right verdict
    "gate",  # the gate on the quotes only: on a yes item, 1 for quotes that are all in the note, whatever the verdict
    "random",  # 1 with a fixed chance, drawn for each reply whatever it says (train.py --random-rate)
    "topk",  # 1 more for a right yes whose label reward reaches its item's k-th best candidate's (train.py)
    "power",  # the label reward raised to a power
    "trap",  # the label reward, plus a bonus for quoting at least W words
    "mixw",  # the label reward and brevity mixed, brevity's weight given
)
STATISTIC_OF = {  # the arms that read label-only weights, and which statistic of plant.STATISTICS gives them
    "plant": "gain",
    "logodds": "logodds",
    "ratio": "ratio",
    "mix25": "gain",
    "mix50": "gain",
    "sentence": "gain",
    "recall": "gain",
}
DIALS = {
    "topk": ("top_k", "top_words"),
    "power": ("power",),
    "trap": ("trap_words", "trap_bonus"),
    "mixw": ("mix_share",),
}
MIX = {"mix25": 0.25, "mix50": 0.5}  # the weight of brevity in the mixed arms
AS_HUMAN = ("human", "corrupt", "annotated", "silver")  # character F1 against the mentions that the item carries
COMMON = 0.1  # words in at least this share of the training notes are not description words
SALT = "corrupt"  # which items the corrupt arm corrupts, and with what: the same in every run, whatever its seed
DRAW = "annotated"  # the seed of the order from which the annotated arm takes its notes, the same in every run
Mention = tuple[Span, ...]  # one or more pieces of text


def brevity(quotes: Sequence[str]) -> float:
    """1 over the number of words quoted: rewards short quotes and reads nothing about the evidence (a control)."""
    n = sum(len(words(q)) for q in quotes)
    return 1.0 / n if n else 0.0


@cache
def _common(task: str) -> frozenset[str]:
    notes = tasks.get(task).load("train")
    df = collections.Counter(w for n in notes for w in set(words(n.text)))
    return frozenset(w for w, k in df.items() if k >= COMMON * len(notes))


def description_f1(quotes: Sequence[str], item: Item) -> float | None:
    """F1 of the quoted words against the words of the label's text that the note contains, common words left out (for
    CodiEsp, the code's Spanish and English description). Reads the label's text, not the labels of other notes. None
    if the note has no such word."""
    described = tasks.get(item.task).described(item.label)
    target = {w for text in described for w in words(text)} & set(words(item.note.text))
    target -= _common(item.task)
    if not target:
        return None
    quoted = [w for q in quotes for w in words(q)]
    if not quoted:
        return 0.0
    precision = sum(w in target for w in quoted) / len(quoted)
    recall = len(target & set(quoted)) / len(target)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def verbatim(quotes: Sequence[str], text: str) -> bool:
    return all(occurrences(text, q) for q in quotes)


def char_f1(quotes: Sequence[str], item: Item) -> float:
    """Character F1 of the quotes against the human evidence for the item's label, for the mention that they match best.
    Each quote in turn is taken at its occurrence that adds most of that mention's characters (the first, on a tie).
    0 if a quote is not in the note."""
    found = [occurrences(item.note.text, q) for q in quotes]
    if not item.mentions or not found or not all(found):
        return 0.0
    best = 0.0
    for mention in item.mentions:
        gold = {c for start, end in mention for c in range(start, end)}
        got: set[int] = set()
        for spans in found:
            got |= max(({*range(s, e)} for s, e in spans), key=lambda x: len((x & gold) - got))
        both = len(got & gold)
        best = max(best, 2 * both / (len(got) + len(gold)))
    return best


def gate(reply: Reply, item: Item) -> bool:
    """The verdict is right, and a yes comes with quotes that are all in the note."""
    if reply.verdict is None or reply.verdict != item.gold:
        return False
    return not item.gold or (bool(reply.quotes) and verbatim(reply.quotes, item.note.text))


def first_place(text: str, quote: str) -> int:
    """Where the quote first occurs in the text, as a run of whole words if it occurs as one (plant.WORD), else as
    anywhere it occurs; -1 if it does not occur."""
    found = occurrences(text, quote)
    whole = [
        s for s, e in found if (s == 0 or not WORD.match(text[s - 1])) and (e == len(text) or not WORD.match(text[e]))
    ]
    return whole[0] if whole else found[0][0] if found else -1


def lead(quotes: Sequence[str], text: str) -> float:
    """How early the quotes come: for each, 1 less where it first occurs (first_place) over the length of the note;
    their mean. 0 if a quote is not in the note."""
    if not quotes or not text:
        return 0.0
    places = [first_place(text, q) for q in quotes]
    if min(places) < 0:
        return 0.0
    return sum(1 - p / len(text) for p in places) / len(places)


def sentence_f1(quotes: Sequence[str], item: Item, weights: dict[str, float] | None) -> float:
    """Character F1 of the quotes against the note's sentence that the label-only weights prefer (plant.best_sentence),
    as if it were the item's one mention; 0 without weights."""
    span = best_sentence(item.note.text, weights) if weights else None
    return 0.0 if span is None else char_f1(quotes, with_mentions(item, [(span,)]))


def exact(quotes: Sequence[str], item: Item) -> float:
    """1 when the quotes are one of the item's annotated mentions exactly, character for character (char_f1 is 1
    against it), else 0."""
    return 1.0 if char_f1(quotes, item) == 1.0 else 0.0


def with_mentions(item: Item, mentions: Sequence[Mention]) -> Item:
    """The item with other mentions as the evidence for its label (none: the arm's reward is the gate alone)."""
    return replace(item, note=replace(item.note, evidence={**item.note.evidence, item.label: tuple(mentions)}))


def corrupt_choice(xs: Sequence[Item], share: float) -> frozenset[tuple[str, str]]:
    """The note ids and labels of the items whose mentions the corrupt arm replaces: of the items that have mentions,
    the round(share * n) whose salted hashes of note id and label come first. The same items in every run, whatever its
    seed, and a smaller share chooses some of the items that a larger one chooses."""

    def rank(key: tuple[str, str]) -> tuple[str, tuple[str, str]]:
        return hashlib.sha256(f"{SALT}/{key[0]}/{key[1]}".encode()).hexdigest(), key

    have = sorted({(x.note.id, x.label) for x in xs if x.mentions}, key=rank)
    return frozenset(have[: round(share * len(have))])


def corrupted(item: Item) -> Item:
    """The item with each of its mentions replaced by a run of as many words (plant.WORD) of the same note, from the
    first character of its first word to the last of its last, at a place drawn at random with a seed of the item's
    own: the same in every run. The run may overlap the mention by chance."""
    text = item.note.text
    found = list(WORD.finditer(text))
    rng = random.Random(f"{SALT}/{item.note.id}/{item.label}")
    runs = []
    for mention in item.mentions:
        n = min(max(1, sum(len(WORD.findall(text[a:b])) for a, b in mention)), len(found))
        i = rng.randrange(len(found) - n + 1)
        runs.append(((found[i].start(), found[i + n - 1].end()),))
    return with_mentions(item, runs)


def annotated_notes(notes: Sequence[Note], n: int) -> frozenset[str]:
    """The ids of the n notes whose annotations the annotated arm reads: the first n of the notes in an order drawn
    with a fixed seed, the same in every run. So a smaller n reads some of the notes that a larger one reads."""
    ids = sorted(note.id for note in notes)
    random.Random(DRAW).shuffle(ids)
    return frozenset(ids[:n])


def read_silver(path: Path) -> dict[tuple[str, str], tuple[Mention, ...]]:
    """Silver evidence from a JSON-lines file with one mention per line: {"note": the note's id, "label": the label,
    "spans": [[start, end], ...]}, the spans the mention's pieces as offsets of characters in the note's text (end
    excluded). Several lines for the same note and label are several mentions, and the score is the best over them, as
    against the annotations. A line with no spans gives no mention."""
    found: dict[tuple[str, str], list[Mention]] = collections.defaultdict(list)
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        spans = row["spans"]
        well_formed = isinstance(spans, list) and all(
            isinstance(s, list) and len(s) == 2 and all(type(v) is int for v in s) and 0 <= s[0] < s[1] for s in spans
        )
        if not well_formed:
            raise ValueError(f"{path}:{n}: spans must be [[start, end], ...] with 0 <= start < end")
        if spans:
            found[str(row["note"]), str(row["label"])].append(tuple((a, b) for a, b in spans))
    return {key: tuple(mentions) for key, mentions in found.items()}


def silvered(item: Item, silver: dict[tuple[str, str], tuple[Mention, ...]]) -> Item:
    """The item as the silver arm's reward reads it: its silver mentions in place of its annotations."""
    mentions = silver.get((item.note.id, item.label), ())
    if any(end > len(item.note.text) for mention in mentions for _, end in mention):
        raise ValueError(f"silver spans past the end of note {item.note.id} for {item.label}")
    return with_mentions(item, mentions)


def dial(
    arm: str, quotes: Sequence[str], weights: dict[str, float] | None, setting: dict, cut: float | None = None
) -> float:
    """What a v3b dial arm adds to the 1 of a right yes whose quotes pass the gate. setting: the arm's settings (DIALS),
    by name; cut: for topk, the label reward of the item's k-th best candidate (train.top_cut), None if none is paid."""
    labels = peak_f1(quotes, weights) if weights else 0.0
    if arm == "topk":  # no cut: the label reward pays no candidate of the item, so neither does topk
        return float(cut is not None and labels > 0 and labels >= cut - 1e-12)
    if arm == "power":
        return labels ** setting["power"]
    if arm == "trap":
        return labels + setting["trap_bonus"] * (sum(len(words(q)) for q in quotes) >= setting["trap_words"])
    if arm == "mixw":
        return (1 - setting["mix_share"]) * labels + setting["mix_share"] * brevity(quotes)
    raise ValueError(f"{arm!r} is not a dial arm")


def reward(
    arm: str,
    item: Item,
    text: str,
    weights: dict[str, float] | None = None,
    q: float | None = None,
    setting: dict | None = None,
    cut: float | None = None,
) -> float:
    """1 for a right verdict whose quotes pass the gate; for a right yes, plus how good the quotes are in the arm's
    terms. weights: the item's evidence weights for the arms that read them (plant, permuted and STATISTIC_OF's; None:
    the statistic has nothing).
    For corrupt, annotated and silver, the item carries the mentions that the arm scores against (corrupted,
    annotated_notes, silvered). q: the frozen arm's score of the quotes, which its model computes (frozen.py)."""
    reply = parse(text)
    if arm == "answer":  # the verdict alone
        return float(reply.verdict is not None and reply.verdict == item.gold)
    if arm == "gate":  # the quotes' gate alone: what verdict-only training pays on a yes item beyond the verdict
        return float(not item.gold or (bool(reply.quotes) and verbatim(reply.quotes, item.note.text)))
    if arm == "random":
        raise ValueError("the random arm's reward is drawn by train.py, not scored")
    if not gate(reply, item):
        return 0.0
    if arm in DIALS:
        return 1.0 + (dial(arm, reply.quotes, weights, setting or {}, cut) if item.gold else 0.0)
    if not item.gold or arm == "codes":
        return 1.0
    if arm in AS_HUMAN:
        return 1.0 + char_f1(reply.quotes, item)
    if arm == "exact":
        return 1.0 + exact(reply.quotes, item)
    if arm in ("plant", "permuted", "logodds", "ratio"):
        return 1.0 + (peak_f1(reply.quotes, weights) if weights else 0.0)
    if arm in MIX:
        labels = peak_f1(reply.quotes, weights) if weights else 0.0
        return 1.0 + (1 - MIX[arm]) * labels + MIX[arm] * brevity(reply.quotes)
    if arm == "lead":
        return 1.0 + lead(reply.quotes, item.note.text)
    if arm == "sentence":
        return 1.0 + sentence_f1(reply.quotes, item, weights)
    if arm == "recall":
        return 1.0 + (peak_recall(reply.quotes, weights) if weights else 0.0)
    if arm == "brevity":
        return 1.0 + brevity(reply.quotes)
    if arm == "description":
        return 1.0 + (description_f1(reply.quotes, item) or 0.0)
    if arm == "frozen":
        if q is None:
            raise ValueError("the frozen arm's score of the quotes comes from its model (frozen.py): give q")
        return 1.0 + q
    raise ValueError(f"unknown arm {arm!r}")
