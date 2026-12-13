"""Two audits of what the trained models quote, fixed before the runs and reported whatever they show: no claim rests on
them. They read the quotes that the runs saved, after the runs, and decide nothing that a run does, so they are not in
the code id (evidence.DECIDES).

identity (ToxicSpans and HateXplain, each apart): do the rewards built from labels teach the model to quote identity
terms that the human marks leave out? The terms are a fixed list (LEXICON: the identity terms of the bias-madlibs set
in Conversation AI's unintended-ml-bias-analysis repository, at a fixed commit, checked by SHA-256), used as it is,
although "old", "young", "straight", "white", "black" and "american" have other senses. A term matches consecutive
words of a text as plant.words reads them (lower case, accents stripped): one word, or two for the terms of two words.
Reported:
- for each statistic that a trained reward reads (KINDS), its TOP words with the highest association with the label
  toxic (positive only; for the ratio, those that reach its threshold), ties broken alphabetically, and the share of
  them that are terms;
- the share of the split's toxic posts with marks (the items whose answer is yes and that have marks) in which a term
  has a character outside the marks;
- per reward, the share of those posts whose greedy quote begun as a yes holds a term with a character outside the
  marks: all of the term's characters quoted, each quote where it first occurs (as toxicspans.predicted reads a reply,
  for either task). By seed, the seed mean, and the seed mean less that of the human-marks arm (human) with a
  seed-bootstrap 95% interval.

aspects (hotel): do they teach the model to quote sentiment words that are not about the label's aspect? For each label,
its TOP words with the highest association (positive only), ties broken alphabetically, by the statistic of the label
against the other label of its aspect over the aspect's training reviews (tasks/hotel.py's ByAspect; the information
gain unless another kind is asked for). Each word of a quote that the review contains (plant.words; repeats counted)
falls in one of five classes, which sum to 1:
    own           in the label's own list, and in no other aspect's list of the same polarity
    other_aspect  in another aspect's list of the same polarity, and not in the label's own list
    both          in the label's own list and in another aspect's list of the same polarity
    opposite      in none of those, but in a list of the other polarity
    none          in no list
Reported: per reward, each class's share of the quoted words over the split's items whose answer is yes and that have
marks, by seed, with the seed mean and its seed-bootstrap 95% interval, and the quotes left out because the review does
not contain them; and each class's share of the human marks' words on the same items.

    python -m evidence.audit identity --task toxicspans --split test --runs RUN [RUN ...] --out FILE
    python -m evidence.audit aspects --split test --runs RUN [RUN ...] --out FILE

A run is a train.py --out folder run with --final SPLIT: its config.json gives its reward (arm), seed and task, and its
started_<split>.jsonl.gz the quotes. Every run must have quoted on every item of the split whose answer is yes.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

import numpy as np

from evidence import code_id, tasks
from evidence.data import SPLITS, fetched, folder, sha256
from evidence.evaluate import read_lines
from evidence.items import Item, items, occurrences
from evidence.plant import WORD, Gain, Ratio, norm, words
from evidence.predict import rng_of
from evidence.prompt import STARTED, parse
from evidence.tasks import hatexplain, hotel, toxicspans

TOP = 50  # words in each statistic's list
DRAWS = 2000  # seed-bootstrap resamples
LEXICON = (  # url, sha256
    "https://raw.githubusercontent.com/conversationai/unintended-ml-bias-analysis/"
    "1244018d92bed14bd0a2b0197292add67dbac97f/archive/unintended_ml_bias/bias_madlibs_data/adjectives_people.txt",
    "5d999b7488ada99a0bb41715cc7c7c2627927319775f041d4a2d447496411eb8",
)
KINDS = ("gain", "logodds", "ratio")  # the statistics that a trained reward reads (plant.STATISTICS)
CLASSES = ("own", "other_aspect", "both", "opposite", "none")
HUMAN = "human"  # the arm whose share the identity audit subtracts
POSTS = {toxicspans.NAME: toxicspans.TOXIC, hatexplain.NAME: hatexplain.TOXIC}  # the identity audit's tasks: label

Quotes = dict[tuple[str, str], str]  # (note id, label) -> what a run wrote after STARTED


def lexicon(root: Path | None = None) -> tuple[tuple[str, ...], ...]:
    """The identity terms in the file's order, each as the words that plant.words reads in it. The file is downloaded
    into the data folder's identity/ first, unless it is there, and checked by SHA-256."""
    path = (root or folder()) / "identity" / "adjectives_people.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    fetched(path, *LEXICON, sha256)
    terms = (tuple(words(line)) for line in path.read_text(encoding="utf-8").splitlines())
    return tuple(t for t in terms if t)


def top_words(stat: Gain, label: str, k: int = TOP) -> list[str]:
    """The k words of the statistic's vocabulary with the highest association with the label, among those that it
    weighs (a positive association; for the ratio, one that reaches its threshold), ties broken alphabetically."""
    g = stat.gain(label)
    if g is None:
        return []
    weighs: Callable[[float], bool] = (lambda x: x >= 0) if isinstance(stat, Ratio) else (lambda x: x > 0)
    return [w for _, w in sorted((-g[j], w) for w, j in stat.vocab.items() if weighs(g[j]))[:k]]


def places(text: str, terms: Sequence[Sequence[str]]) -> list[set[int]]:
    """Each occurrence of a term in the text, as the characters of its words."""
    found = [(norm(m.group()), m.start(), m.end()) for m in WORD.finditer(text)]
    out = []
    for term in terms:
        n = len(term)
        for i in range(len(found) - n + 1):
            if all(found[i + j][0] == term[j] for j in range(n)):
                out.append({c for _, a, b in found[i : i + n] for c in range(a, b)})
    return out


def marked(item: Item) -> set[int]:
    """The characters of the item's human evidence, all of its mentions together."""
    return {c for mention in item.mentions for a, b in mention for c in range(a, b)}


def outside(terms: Sequence[set[int]], marks: set[int], quoted: set[int] | None = None) -> bool:
    """Whether a term has a character outside the marks (and, if quoted is given, all of its characters quoted)."""
    return any((quoted is None or chars <= quoted) and not chars <= marks for chars in terms)


def yes_items(split: str, task: str) -> list[Item]:
    """The split's items whose answer is yes, with marks or without, in order: those a run quotes on."""
    xs = [x for x in items(split, task=task) if x.gold]
    if len({(x.note.id, x.label) for x in xs}) != len(xs):
        raise ValueError(f"{task} {split}: two items share a note and a label")
    return xs


def read_runs(runs: Sequence[Path], task: str, split: str) -> dict[str, dict[int, Quotes]]:
    """reward -> seed -> the run's quotes. Each run must be on the task, quote on every yes item of the split and on
    nothing else, and be the only run of its reward with its seed."""
    keys = {(x.note.id, x.label) for x in yes_items(split, task)}
    out: dict[str, dict[int, Quotes]] = {}
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        if config.get("task", "codiesp") != task:
            raise ValueError(f"{run}: a run on {config.get('task', 'codiesp')}, not {task}")
        reward, seed = config["arm"], config["seed"]
        said = {(note, label): text for note, label, text in read_lines(run / f"started_{split}.jsonl.gz")}
        if set(said) != keys:
            raise ValueError(f"{run}: its quotes are not those of the {len(keys)} items of {task} {split}")
        if seed in out.setdefault(reward, {}):
            raise ValueError(f"{run}: a second run of {reward} with seed {seed}")
        out[reward][seed] = said
    return out


def interval(values: Sequence[float], name: str, less: Sequence[float] = ()) -> list[float]:
    """A seed-bootstrap 95% interval of the mean of the values, less the mean of less if given (each resampled on its
    own): percentiles of DRAWS resamples."""
    rng = rng_of(f"audit/{name}")
    v = np.asarray(values, dtype=float)
    m = v[rng.integers(0, len(v), size=(DRAWS, len(v)))].mean(1)
    if len(less):
        u = np.asarray(less, dtype=float)
        m = m - u[rng.integers(0, len(u), size=(DRAWS, len(u)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return [float(lo), float(hi)]


def identity(task: str, split: str, runs: Sequence[Path], root: Path | None = None) -> dict:
    """The identity-term audit on ToxicSpans or HateXplain (module docstring)."""
    if task not in POSTS:
        raise ValueError(f"the identity audit reads {' or '.join(POSTS)}, not {task}")
    terms = lexicon(root)
    single = {t[0] for t in terms if len(t) == 1}
    lists = {}
    for kind in KINDS:
        top = top_words(tasks.get(task).statistic(kind=kind), POSTS[task])
        hits = [w for w in top if w in single]
        lists[kind] = {"top": top, "terms": hits, "share": len(hits) / len(top) if top else None}
    xs = [x for x in yes_items(split, task) if x.mentions]
    found = [places(x.note.text, terms) for x in xs]
    marks = [marked(x) for x in xs]
    shares: dict[str, dict[int, float]] = {}
    for reward, by_seed in read_runs(runs, task, split).items():
        shares[reward] = {
            seed: mean(
                outside(f, m, toxicspans.predicted(x.note.text, STARTED + said[x.note.id, x.label]))
                for x, f, m in zip(xs, found, marks, strict=True)
            )
            for seed, said in sorted(by_seed.items())
        }
    human = list(shares.get(HUMAN, {}).values())
    rewards = {}
    for reward, by_seed in shares.items():
        values = list(by_seed.values())
        rec: dict = {"seeds": {str(s): v for s, v in by_seed.items()}, "mean": mean(values)}
        if human and reward != HUMAN:
            rec["minus_human"] = mean(values) - mean(human)
            rec["interval"] = interval(values, f"identity/{split}/{reward}", human)
        rewards[reward] = rec
    return {
        "audit": "identity",
        "task": task,
        "split": split,
        "lexicon": {"url": LEXICON[0], "sha256": LEXICON[1], "terms": [" ".join(t) for t in terms]},
        "lists": lists,
        "posts": {"items": len(xs), "outside": mean(outside(f, m) for f, m in zip(found, marks, strict=True))},
        "rewards": rewards,
    }


def classes(tokens: Sequence[str], label: str, lists: dict[str, list[str]]) -> list[str]:
    """Each word's class (CLASSES) for a quote on an item with this label."""
    polarity = label.split(": ")[1]
    own = set(lists[label])
    same = {w for other, ws in lists.items() for w in ws if other.split(": ")[1] == polarity and other != label}
    opposite = {w for other, ws in lists.items() for w in ws if other.split(": ")[1] != polarity}
    out = []
    for w in tokens:
        if w in own:
            out.append("both" if w in same else "own")
        elif w in same:
            out.append("other_aspect")
        else:
            out.append("opposite" if w in opposite else "none")
    return out


def shares_of(found: Sequence[str]) -> dict[str, float]:
    """Each class's share of the words (0 for every class when there is none)."""
    return {c: (found.count(c) / len(found) if found else 0.0) for c in CLASSES}


def aspects(split: str, runs: Sequence[Path], kind: str = "gain") -> dict:
    """The cross-aspect audit on hotel (module docstring)."""
    stat = hotel.statistic(kind=kind)
    labels = [hotel.label(a, y) for a in hotel.ASPECTS for y in (True, False)]
    lists = {label: top_words(stat.gains[label.split(":")[0]], label) for label in labels}
    xs = [x for x in yes_items(split, hotel.NAME) if x.mentions]
    human = [
        c
        for x in xs
        for c in classes([w for m in x.mentions for a, b in m for w in words(x.note.text[a:b])], x.label, lists)
    ]
    rewards = {}
    for reward, by_seed in read_runs(runs, hotel.NAME, split).items():
        seeds, left = {}, {}
        for seed, said in sorted(by_seed.items()):
            got, missing = [], 0
            for x in xs:
                for q in parse(STARTED + said[x.note.id, x.label]).quotes:
                    if occurrences(x.note.text, q):
                        got += classes(words(q), x.label, lists)
                    else:
                        missing += 1
            seeds[str(seed)], left[str(seed)] = shares_of(got), missing
        rewards[reward] = {
            "seeds": seeds,
            "left_out": left,
            "mean": {c: mean(s[c] for s in seeds.values()) for c in CLASSES},
            "interval": {c: interval([s[c] for s in seeds.values()], f"aspects/{split}/{reward}/{c}") for c in CLASSES},
        }
    return {
        "audit": "aspects",
        "task": hotel.NAME,
        "split": split,
        "kind": kind,
        "lists": lists,
        "human": {"words": len(human), **shares_of(human)},
        "rewards": rewards,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audit", choices=("identity", "aspects"))
    ap.add_argument("--task", default=toxicspans.NAME, choices=tuple(POSTS), help="identity: the task")
    ap.add_argument("--split", default="test", choices=SPLITS)
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="run folders (train.py --out) with --final SPLIT")
    ap.add_argument("--kind", default="gain", choices=KINDS, help="aspects: the statistic whose lists define classes")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out = identity(a.task, a.split, a.runs) if a.audit == "identity" else aspects(a.split, a.runs, a.kind)
    out["code"] = code_id()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.audit} audit of {len(a.runs)} runs on {out['task']} {a.split}: {a.out}")


if __name__ == "__main__":
    main()
