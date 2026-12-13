"""ToxicSpans and Civil Comments, on made-up posts and comments written here, and how they are fetched and converted
(no network: file://)."""

import csv
import gzip
import hashlib
import json
import sys

import pytest

from evidence import baselines, data, toy, train
from evidence.evaluate import read_lines
from evidence.items import items, statistics
from evidence.prompt import FORMAT, messages
from evidence.tasks import toxicspans
from tests.conftest import caches

# ToxicSpans' form: file -> (text, the marked characters). Made up.
POSTS = {
    "tsd_train.csv": [
        ("you are an idiot", [11, 12, 13, 14, 15]),
        ("What a lovely day", []),  # nothing marked: left out
        ("Shut up you moron", [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16]),  # the first run ends with a space
        ("Stupid people everywhere", [0, 1, 2, 3, 4, 5]),
    ],
    "tsd_trial.csv": [("go away loser", [8, 9, 10, 11, 12])],
    "tsd_test.csv": [("what trash", [5, 6, 7, 8, 9]), ("fine", [])],
}
# Civil Comments' split -> (toxicity, text), in order. Made up.
COMMENTS = {
    "train": [
        (0.0, "what a  LOVELY day"),  # a post's text, normalized: neither drawn nor counted
        (0.0, "it is sunny today"),  # 17 characters, as the third post
        (0.0, "It is sunny  today"),  # the same text, normalized: counted, not drawn
        (0.2, "nice to meet you"),  # 16 characters, as the first post, but someone found it toxic
        (0.0, "see you tomorrow!"),  # 17
        (0.0, "good morning all"),  # 16
        (0.9, "stupid people  everywhere"),  # a post's text
        (0.6, "what an idiot you are"),
        (0.0, "a lovely morning walk today"),  # 27: the nearest to 24 that is left
        (0.5, "idiot"),
        (0.0, "well said"),
    ],
    "validation": [(0.0, "have a nice day"), (0.0, "thanks a lot!"), (0.8, "loser")],
    "test": [(0.0, "well done!"), (0.0, "what trash")],
}


def write_posts(folder, posts):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in posts.items():
        with (folder / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["spans", "text"])
            w.writerows([json.dumps(spans), text] for text, spans in rows)


def lines(rows) -> bytes:
    return "".join(json.dumps([x, text], ensure_ascii=False) + "\n" for x, text in rows).encode()


@pytest.fixture
def toxicspans_data(tmp_path, monkeypatch):
    """ToxicSpans' three files and Civil Comments converted, with a few made-up posts and comments, in EVIDENCE_DATA."""
    base = tmp_path / "toxicspans"
    write_posts(base, POSTS)
    (base / "civil_comments").mkdir()
    for split, rows in COMMENTS.items():
        with gzip.GzipFile(base / "civil_comments" / f"{split}.jsonl.gz", "wb", mtime=0) as f:
            f.write(lines(rows))
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


def texts(notes):
    return [n.text for n in notes]


def test_mention():
    text = "Shut up you moron"
    assert [text[a:b] for a, b in toxicspans.mention(text, [12, 13, 14, 15, 16, 0, 1, 2, 3, 4, 5, 6, 7])] == [
        "Shut up",  # the space after it is not evidence
        "moron",
    ]
    assert toxicspans.mention(text, [7]) == ()  # white space alone
    assert toxicspans.mention(text, []) == ()


def test_official_f1():
    assert toxicspans.f1([0, 1, 4, 5], [0, 1, 6]) == pytest.approx(4 / 7)  # the example of the task's code
    assert toxicspans.f1([], []) == 1.0  # nothing marked, nothing predicted
    assert toxicspans.f1([3], []) == 0.0
    assert toxicspans.f1([], [3]) == 0.0
    assert toxicspans.f1([1, 2], [3, 4]) == 0.0
    assert toxicspans.f1([4, 3, 3], [3, 4]) == 1.0  # offsets as sets


def test_nearest():
    pool = {5: [(0, "a")], 9: [(1, "b")], 7: [], 11: [(2, "c")]}
    assert toxicspans.nearest(pool, 5) == [(0, "a")]
    assert toxicspans.nearest(pool, 7) == [(0, "a")]  # 5 and 9 are as near, and 7 has none left: the shorter
    assert toxicspans.nearest(pool, 10) == [(1, "b")]
    assert toxicspans.nearest(pool, 40) == [(2, "c")]
    with pytest.raises(SystemExit, match="no comment"):
        toxicspans.nearest({3: []}, 3)


def test_posts(toxicspans_data):
    train_posts = toxicspans.posts("train")
    assert [p.id for p in train_posts] == ["tsd_train_0000", "tsd_train_0001", "tsd_train_0002", "tsd_train_0003"]
    assert train_posts[1].offsets == ()  # kept here, for the official measure
    assert [p.id for p in toxicspans.posts("dev")] == ["tsd_trial_0000"]  # the trial file is the dev split
    assert "what a lovely day" in toxicspans.known() and "what trash" in toxicspans.known()


def test_load_pairs_each_toxic_post_with_a_comment_of_its_length(toxicspans_data):
    notes = toxicspans.load("train")
    posts, comments = notes[::2], notes[1::2]
    assert [p.id for p in posts] == ["tsd_train_0000", "tsd_train_0002", "tsd_train_0003"]  # the second: no mark
    assert all(p.labels == {"toxic"} for p in posts) and all(not c.labels and not c.evidence for c in comments)

    def evidence(note):
        return [[note.text[a:b] for a, b in m] for m in note.evidence["toxic"]]

    assert [evidence(p) for p in posts] == [[["idiot"]], [["Shut up", "moron"]], [["Stupid"]]]
    first, second, third = comments
    assert (first.id, first.text) == ("civil_train_0000005", "good morning all")  # the only one of 16 left
    assert second.text in ("it is sunny today", "see you tomorrow!")  # one of the two of 17, drawn
    assert (third.id, third.text) == ("civil_train_0000008", "a lovely morning walk today")  # none of 24: nearest
    toxicspans.load.cache_clear()
    toxicspans.negatives.cache_clear()
    assert toxicspans.load("train") == notes  # drawn with a fixed seed
    assert texts(toxicspans.load("dev")) == ["go away loser", "thanks a lot!"]  # from Civil Comments' validation
    assert texts(toxicspans.load("test")) == ["what trash", "well done!"]  # not the comment with the post's text


def test_items(toxicspans_data):
    xs = items("train", task="toxicspans")
    assert [(x.note.id, x.label, x.gold) for x in xs][:2] == [
        ("tsd_train_0000", "toxic", True),
        ("civil_train_0000005", "toxic", False),
    ]
    assert [x.gold for x in xs] == [True, False] * 3 and all(bool(x.mentions) == x.gold for x in xs)
    assert statistics("train", "toxicspans") | {"words": None} == {
        "notes": 6,
        "yes": 3,
        "no": 3,
        "words": None,
        "evidence": 1,  # idiot, Shut up + moron, Stupid
        "without": 0,
    }
    system, user = messages(xs[0])
    assert system["content"] == toxicspans.SYSTEM
    want = "Comment:\nyou are an idiot\n\nProposed label: toxic: insults, threats, obscenity or attacks on people"
    assert user["content"].startswith(want) and user["content"].endswith(FORMAT)


def test_the_label_corpus(toxicspans_data, monkeypatch):
    corpus = toxicspans.corpus()
    assert [n.id for n in corpus] == [f"civil_train_{i:07d}" for i in (1, 2, 3, 4, 5, 7, 8, 9, 10)]  # not 0 or 6
    assert [n.id for n in corpus if n.labels == {"toxic"}] == ["civil_train_0000007", "civil_train_0000009"]  # >= 0.5
    monkeypatch.setattr(toxicspans, "SAMPLE", 4)
    toxicspans.corpus.cache_clear()
    sample = toxicspans.corpus()
    ids = [n.id for n in sample]
    assert len(ids) == 4 and set(ids) < {n.id for n in corpus} and ids == sorted(ids)
    toxicspans.corpus.cache_clear()
    assert toxicspans.corpus() == sample  # a fixed sample


def test_the_statistic_is_computed_over_the_label_corpus(toxicspans_data):
    gain = toxicspans.statistic()
    assert set(gain.index) == {n.id for n in toxicspans.corpus()}
    post = toxicspans.load("train")[0]  # you are an idiot: not in the corpus, so leaving it out changes nothing
    w = gain.weights(post, "toxic", leave_out=True)
    assert w == gain.weights(post, "toxic") and max(w, key=w.get) == "idiot" and w["idiot"] == 1.0
    shuffled = toxicspans.statistic(permute=3)
    assert sorted(map(sorted, shuffled.labels)) == sorted(map(sorted, gain.labels))


def test_every_entry_point_runs(toxicspans_data, tokenizer_dir, tmp_path):
    t = toy.train("plant", seed=0, epochs=2, task="toxicspans")
    assert 0.0 <= toy.evaluate(t, "dev", task="toxicspans") <= 1.0
    assert set(baselines.table("dev", "toxicspans")) == {"information_gain", "description", "random"}
    out = tmp_path / "run"
    args = ["--model", tokenizer_dir, "--tiny", "--task", "toxicspans", "--arm", "permuted", "--seed", "1"]
    args += ["--steps", "1", "--prompts", "2", "--k", "2", "--max-new", "3", "--eval-at", "1", "--eval-n", "2"]
    train.main([*args, "--final", "test", "--out", str(out)])
    assert json.loads((out / "config.json").read_text())["task"] == "toxicspans"
    assert [r[:3] for r in read_lines(out / "replies_test.jsonl.gz")] == [
        ["tsd_test_0000", "toxic", True],
        ["civil_test_0000000", "toxic", False],
    ]
    assert [r[:2] for r in read_lines(out / "replies_test_unmarked.jsonl.gz")] == [["tsd_test_0001", "toxic"]]
    official = json.loads((out / "final_test.json").read_text())["official"]
    assert (official["posts"], official["unmarked"]) == (2, 1) and 0.0 <= official["f1"] <= 1.0


def test_unmarked_posts_and_the_official_measure(toxicspans_data):
    bare = toxicspans.unmarked("test")
    assert [(n.id, n.text) for n in bare] == [("tsd_test_0001", "fine")]
    assert bare[0].labels == {"toxic"} and bare[0].evidence == {"toxic": ()}
    text = "what trash"
    assert toxicspans.predicted(text, 'Verdict: yes\nEvidence: "trash"') == set(range(5, 10))
    assert toxicspans.predicted(text, "Verdict: no") == set()
    assert toxicspans.predicted(text, 'Verdict: yes\nEvidence: "gone"') == set()  # not in the post
    assert toxicspans.predicted("trashy trash", 'Verdict: yes\nEvidence: "trash"') == set(range(7, 12))  # whole words
    perfect = {"tsd_test_0000": 'Verdict: yes\nEvidence: "trash"', "tsd_test_0001": "Verdict: no"}
    got = toxicspans.official("test", perfect)
    assert got == {"posts": 2, "f1": 1.0, "f1_marked": 1.0, "f1_unmarked": 1.0, "unmarked": 1, "unmarked_yes": 0.0}
    eager = dict(perfect, tsd_test_0001='Verdict: yes\nEvidence: "fine"')  # a quote where nothing is marked
    assert toxicspans.official("test", eager)["f1"] == 0.5
    with pytest.raises(ValueError, match="no reply"):
        toxicspans.official("test", {"tsd_test_0000": "Verdict: no"})


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def test_fetch_converts_civil_comments_once(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source"
    write_posts(source, POSTS)
    sources = {name: ((source / name).as_uri(), sha256((source / name).read_bytes())) for name in POSTS}
    rows = {  # Civil Comments' split: its parquet files' rows
        "train": [[(0.0, "one"), (0.75, "two")], [(0.5, "three\nlines")]],
        "validation": [[(0.0, "café")]],
        "test": [[(0.125, 'a "quote"')]],
    }
    converted = {}
    for split, parts in rows.items():
        for i, part in enumerate(parts):
            name = f"civil_comments/{split}/{i:04d}.parquet"
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            table = {"text": [t for _, t in part], "toxicity": pa.array([x for x, _ in part], pa.float32())}
            pq.write_table(pa.table(table), source / name)
            sources[name] = ((source / name).as_uri(), sha256((source / name).read_bytes()))
        converted[split] = sha256(lines(x for part in parts for x in part))
    monkeypatch.setattr(toxicspans, "SOURCES", sources)
    monkeypatch.setattr(toxicspans, "CONVERTED", converted)
    root = toxicspans.fetch(tmp_path / "data")
    assert list(toxicspans.comments("train", root)) == [(0.0, "one"), (0.75, "two"), (0.5, "three\nlines")]
    assert list(toxicspans.comments("validation", root)) == [(0.0, "café")]

    def offline(*args):
        raise AssertionError("downloaded or converted again")

    monkeypatch.setattr(data, "download", offline)
    monkeypatch.setattr(toxicspans, "convert", offline)
    toxicspans.fetch(root)  # there already, with the pinned digests
    for part in (root / "toxicspans" / "civil_comments").rglob("*.parquet"):
        part.unlink()
    toxicspans.fetch(root)  # the converted files are enough
    monkeypatch.setitem(toxicspans.CONVERTED, "test", sha256(b"other"))
    with pytest.raises(AssertionError, match="again"):  # a conversion that is not the pinned one is made again
        toxicspans.fetch(root)


def test_converting_needs_pyarrow(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # as if it were not installed
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(SystemExit, match="needs pyarrow"):
        toxicspans.convert([tmp_path / "0000.parquet"], tmp_path / "train.jsonl.gz")


def test_comments_split_lines_at_newlines_alone(tmp_path):
    path = toxicspans.converted(tmp_path, "test")
    path.parent.mkdir(parents=True)
    body = lines([(0.0, "a\u2028b\rc\x85d"), (1.0, "e")])  # separators that str.splitlines would split at
    path.write_bytes(gzip.compress(body))
    assert list(toxicspans.comments("test", tmp_path)) == [(0.0, "a\u2028b\rc\x85d"), (1.0, "e")]
    assert gzip.decompress(path.read_bytes()).count(b"\n") == 2
