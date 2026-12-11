"""The tasks other than CodiEsp, on the made-up files of conftest.py, and how the data is fetched (no network: file://).
ToxicSpans and the hotel reviews have files of their own (test_toxicspans.py, test_hotel.py)."""

import hashlib
import io
import json
import tarfile

import pytest

from evidence import data, tasks
from evidence.items import items, statistics
from evidence.tasks import hatexplain, movies


def test_every_task_is_registered_under_its_name():
    assert list(tasks.TASKS) == ["codiesp", "hatexplain", "movies", "toxicspans", "hotel"]
    assert all(name == t.NAME for name, t in tasks.TASKS.items())
    with pytest.raises(ValueError, match="unknown task"):
        tasks.get("imdb")


def test_joined_and_pieces():
    text, spans = data.joined([["a", "bb"], [], ["c", "march 4"]])
    assert text == "a bb\n\nc march 4"
    assert [text[a:b] for a, b in spans] == ["a", "bb", "c", "march 4"]
    assert [text[a:b] for a, b in data.pieces(spans, [3, 0, 1, 1])] == ["a bb", "march 4"]  # runs, and a gap
    assert [text[a:b] for a, b in data.pieces(spans, [1, 2])] == ["bb\n\nc"]  # a run may cross lines
    assert data.pieces(spans, []) == ()


def test_majority_and_marked():
    assert hatexplain.majority(["offensive", "normal", "offensive"]) == "offensive"
    assert hatexplain.majority(["hatespeech", "offensive", "normal"]) is None
    assert hatexplain.marked([[1, 1, 0], [0, 1, 1]], 3) == [0, 1, 2]  # two annotators: either
    assert hatexplain.marked([[1, 1, 0], [0, 1, 1], [1, 0, 0]], 3) == [0, 1]  # three: two of them
    assert hatexplain.marked([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 3) == []  # three, each alone: none
    assert hatexplain.marked([[1, 0], [1, 0], [0, 1], [0, 0]], 2) == [0]  # four: two of them is half
    assert hatexplain.marked([[0, 1], [0, 1, 1]], 2) == [1]  # entries past the last token are not read
    assert hatexplain.marked([], 2) == []  # nobody marked a token


def test_hatexplain_posts(hatexplain_data):
    train = {n.id: n for n in hatexplain.load("train")}
    assert list(train) == [
        "10_twitter",
        "11_twitter",
        "12_gab",
        "14_twitter",
        "15_gab",
        "16_twitter",
        "17_gab",
    ]  # 13: no majority
    assert train["10_twitter"].text == "you are all rats and liars"
    assert train["10_twitter"].labels == {"toxic"} and train["11_twitter"].labels == set()

    def evidence(note):
        return [[note.text[a:b] for a, b in m] for m in note.evidence["toxic"]]

    assert evidence(train["10_twitter"]) == [["all rats", "liars"]]  # marked by either of the two who marked words
    assert evidence(train["12_gab"]) == [["vermin go home"]]  # by two of three, one run
    assert evidence(train["14_twitter"]) == [["you", "again"]]  # two annotators, on other tokens: both
    assert evidence(train["15_gab"]) == [["stupid idiots"]]
    assert evidence(train["16_twitter"]) == [["march 4 losers"]]  # a token with a space in it
    assert evidence(train["17_gab"]) == []  # three, each on another token: none has half, so no evidence
    assert train["11_twitter"].evidence == {}
    assert [n.id for n in hatexplain.load("dev")] == ["20_gab", "21_twitter"]  # the division's val
    assert evidence(hatexplain.load("test")[0]) == [["fool"]]


def test_hatexplain_items(hatexplain_data):
    xs = items("train", task="hatexplain")
    assert [(x.note.id, x.label, x.gold) for x in xs] == [
        ("10_twitter", "toxic", True),
        ("11_twitter", "toxic", False),
        ("12_gab", "toxic", True),
        ("14_twitter", "toxic", True),
        ("15_gab", "toxic", True),
        ("16_twitter", "toxic", True),
        ("17_gab", "toxic", True),
    ]
    assert all(x.task == "hatexplain" for x in xs) and not xs[1].mentions
    assert statistics("train", "hatexplain") | {"words": None} == {
        "notes": 7,
        "yes": 6,
        "no": 1,
        "words": None,
        "evidence": 3,  # the median of all rats + liars, vermin go home, you + again, stupid idiots, march 4 losers
        "without": 1,  # 17_gab
    }


def test_movie_reviews(movies_data):
    train = {n.id: n for n in movies.load("train")}
    assert list(train) == ["negR_000.txt", "posR_000.txt"]
    neg = train["negR_000.txt"]
    assert neg.text == "this film is a mess .\nthe plot makes no sense , and the acting is wooden ."  # ERASER's tokens
    assert neg.labels == {"NEG"}
    ((first, second),) = neg.evidence["NEG"]  # one mention: the union of the spans, in runs of tokens
    assert (neg.text[slice(*first)], neg.text[slice(*second)]) == ("a mess .\nthe plot", "is wooden")
    pos = train["posR_000.txt"]
    assert [[pos.text[a:b] for a, b in m] for m in pos.evidence["POS"]] == [["a joy", "loved"]]
    (dev,) = movies.load("dev")
    assert [dev.text[a:b] for a, b in dev.evidence["NEG"][0]] == ["boring", "slow"]
    (test,) = movies.load("test")
    assert test.evidence == {"POS": ()}  # no evidence


def test_movie_items(movies_data):
    xs = items("train", task="movies")
    assert [(x.note.id, x.label, x.gold) for x in xs] == [
        ("negR_000.txt", "NEG", True),
        ("negR_000.txt", "POS", False),
        ("posR_000.txt", "POS", True),
        ("posR_000.txt", "NEG", False),
    ]
    assert all(bool(x.mentions) == x.gold for x in xs)


def test_needed_members():
    assert movies.needed("movies/docs/negR_000.txt") and movies.needed("movies/val.jsonl")
    for member in ("movies/test.jsonl.bak", "movies/movies_union_human_perf.jsonl", "movies/docs/..", "../evil.txt"):
        assert not movies.needed(member)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_download_checks_the_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    data.download(source.as_uri(), sha256(b"{}"), tmp_path / "got.json", data.sha256)
    assert (tmp_path / "got.json").read_bytes() == b"{}"
    with pytest.raises(SystemExit, match="pinned SHA256"):
        data.download(source.as_uri(), sha256(b"[]"), tmp_path / "bad.json", data.sha256)
    assert not (tmp_path / "bad.json").exists()


def test_hatexplain_fetch(tmp_path, monkeypatch):
    sources = {}
    for name, body in (("dataset.json", b"{}"), ("post_id_divisions.json", b'{"train": []}')):
        (tmp_path / name).write_bytes(body)
        sources[name] = ((tmp_path / name).as_uri(), sha256(body))
    monkeypatch.setattr(hatexplain, "SOURCES", sources)
    root = hatexplain.fetch(tmp_path / "data")
    assert (root / "hatexplain" / "post_id_divisions.json").read_bytes() == b'{"train": []}'

    def offline(*args):
        raise AssertionError("downloaded a file that was there")

    monkeypatch.setattr(data, "download", offline)
    hatexplain.fetch(tmp_path / "data")  # there already, with the pinned digest


def test_movies_fetch_unpacks_only_what_is_read(tmp_path, monkeypatch):
    members = {
        "movies/docs/negR_000.txt": b"a mess .\n",
        "movies/train.jsonl": json.dumps({"annotation_id": "negR_000.txt", "classification": "NEG", "evidences": []}),
        "movies/val.jsonl": "",
        "movies/test.jsonl": "",
        "movies/test.jsonl.bak": "",
        "movies/movies_union_human_perf.jsonl": "",
        "../outside.txt": "",
    }
    archive = tmp_path / "movies.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, body in members.items():
            body = body if isinstance(body, bytes) else body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    monkeypatch.setattr(movies, "SOURCE", (archive.as_uri(), sha256(archive.read_bytes())))
    root = movies.fetch(tmp_path / "data")
    unpacked = root / "movies" / "extracted"
    assert sorted(p.relative_to(unpacked).as_posix() for p in unpacked.rglob("*") if p.is_file()) == [
        "movies/docs/negR_000.txt",
        "movies/test.jsonl",
        "movies/train.jsonl",
        "movies/val.jsonl",
    ]
    assert not (tmp_path / "data" / "outside.txt").exists() and not (tmp_path / "outside.txt").exists()
    monkeypatch.setenv("EVIDENCE_DATA", str(root))
    movies.load.cache_clear()
    try:
        (note,) = movies.load("train")
    finally:
        movies.load.cache_clear()
    assert (note.text, note.labels, note.evidence) == ("a mess .", {"NEG"}, {"NEG": ()})
