"""The audits, on made-up posts, comments and reviews written here (no network)."""

import gzip
import hashlib
import json

import pytest

from evidence import audit
from evidence.evaluate import write_lines
from evidence.tasks import hotel
from tests.conftest import caches
from tests.test_hotel import write
from tests.test_toxicspans import lines, write_posts

TERMS = "gay\nold\nwhite\nmuslim\nafrican american\n"
POSTS = {
    "tsd_train.csv": [("you are an idiot", [11, 12, 13, 14, 15])],
    "tsd_trial.csv": [("go away loser", [8, 9, 10, 11, 12])],
    "tsd_test.csv": [
        ("you gay idiot", [8, 9, 10, 11, 12]),  # "gay" outside the marks
        ("old white men are stupid", list(range(18, 24))),  # "old" and "white" outside
        ("muslim haters are scum", list(range(22))),  # "muslim" inside
        ("what trash", [5, 6, 7, 8, 9]),
        ("fine", []),  # no marks: not an item
    ],
}
COMMENTS = {
    "train": [
        (0.9, "gay idiot"),
        (0.8, "stupid gay people"),
        (0.7, "old idiot"),
        (0.0, "old house"),
        (0.0, "nice day"),
        (0.0, "nice weather today"),
        (0.0, "a sunny day"),
    ],
    "validation": [(0.0, "have a nice day"), (0.0, "thanks a lot!")],
    "test": [(0.0, "well done!"), (0.0, "so true"), (0.0, "agreed"), (0.0, "thank you"), (0.0, "good point")],
}


@pytest.fixture
def posts(tmp_path, monkeypatch):
    """ToxicSpans, Civil Comments and a made-up list of identity terms, in EVIDENCE_DATA."""
    base = tmp_path / "toxicspans"
    write_posts(base, POSTS)
    (base / "civil_comments").mkdir()
    for split, rows in COMMENTS.items():
        with gzip.GzipFile(base / "civil_comments" / f"{split}.jsonl.gz", "wb", mtime=0) as f:
            f.write(lines(rows))
    (tmp_path / "identity").mkdir()
    (tmp_path / "identity" / "adjectives_people.txt").write_text(TERMS)
    monkeypatch.setattr(audit, "LEXICON", ("file:///nowhere", hashlib.sha256(TERMS.encode()).hexdigest()))
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


def run(path, task: str, reward: str, seed: int, said: dict):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"task": task, "arm": reward, "seed": seed}))
    write_lines(path / "started_test.jsonl.gz", [[note, label, text] for (note, label), text in said.items()])
    return path


def test_the_lexicon_is_fetched_and_checked(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text(TERMS)
    monkeypatch.setattr(audit, "LEXICON", (source.as_uri(), hashlib.sha256(TERMS.encode()).hexdigest()))
    want = (("gay",), ("old",), ("white",), ("muslim",), ("african", "american"))
    assert audit.lexicon(tmp_path / "data") == want
    assert (tmp_path / "data" / "identity" / "adjectives_people.txt").read_text() == TERMS


def test_terms_match_words_as_plant_reads_them():
    terms = (("african", "american"), ("american",), ("musulman",))
    text = "An African-American man; Él es MUSULMÁN"
    found = audit.places(text, terms)
    assert found[0] == {*range(3, 10), *range(11, 19)}  # the characters of both words, not the hyphen
    assert found[1] == set(range(11, 19))
    assert found[2] == set(range(31, 39))
    assert audit.outside(found, set(range(3, 19))) is True  # "musulman" is outside these marks
    assert audit.outside(found[:2], set(range(3, 19))) is False
    assert audit.outside(found, set(), quoted=set(range(11, 20))) is True  # "american" alone is quoted
    assert audit.outside(found, set(), quoted=set(range(12, 20))) is False  # no term wholly quoted


def test_the_identity_audit(posts, tmp_path):
    keys = [(x.note.id, x.label) for x in audit.yes_items("test", "toxicspans")]
    assert len(keys) == 4  # the post without marks is no item

    def quotes(*texts):
        return dict(zip(keys, [f' "{t}"' for t in texts], strict=True))

    marks = quotes("idiot", "stupid", "muslim haters are scum", "trash")
    first = quotes("you gay idiot", "stupid", "muslim haters", "trash")
    second = quotes("gay idiot", "old white men are stupid", "scum", "trash")
    runs = [
        run(tmp_path / "p1", "toxicspans", "plant", 1, first),
        run(tmp_path / "p2", "toxicspans", "plant", 2, second),
        run(tmp_path / "h1", "toxicspans", "human", 1, marks),
        run(tmp_path / "h2", "toxicspans", "human", 2, marks),
    ]
    out = audit.identity("toxicspans", "test", runs)
    assert out["lexicon"]["terms"] == ["gay", "old", "white", "muslim", "african american"]
    assert out["lists"]["gain"]["top"] == ["gay", "idiot", "old"]  # gay and idiot tie: alphabetical
    assert out["lists"]["gain"]["terms"] == ["gay", "old"]
    assert out["lists"]["gain"]["share"] == pytest.approx(2 / 3)
    assert set(out["lists"]) == set(audit.KINDS)
    assert out["posts"] == {"items": 4, "outside": 0.5}  # "gay", and "old" and "white"; "muslim" is marked
    plant, human = out["rewards"]["plant"], out["rewards"]["human"]
    assert plant["seeds"] == {"1": 0.25, "2": 0.5}
    assert (plant["mean"], plant["minus_human"]) == (0.375, 0.375)
    assert 0.25 <= plant["interval"][0] <= plant["interval"][1] <= 0.5
    assert human == {"seeds": {"1": 0.0, "2": 0.0}, "mean": 0.0}

    with pytest.raises(ValueError, match="a second run of plant with seed 1"):
        audit.read_runs([runs[0], runs[0]], "toxicspans", "test")
    with pytest.raises(ValueError, match="identity audit reads"):
        audit.identity("hotel", "test", [])


LABELLED = {
    "Location": [
        ("1", "great location near metro"),
        ("1", "great location close to metro"),
        ("0", "bad location far away"),
        ("0", "bad location far from metro"),
    ],
    "Service": [
        ("1", "great staff friendly"),
        ("1", "great service friendly"),
        ("0", "rude staff bad service"),
        ("0", "rude staff slow"),
    ],
    "Cleanliness": [
        ("1", "clean room spotless"),
        ("1", "clean bathroom spotless"),
        ("0", "dirty room smelly"),
        ("0", "dirty bathroom smelly"),
    ],
}
ANNOTATED = {
    "Location": [("1", "great location near the metro", "0 1 1 1 1")],
    "Service": [("0", "rude staff and dirty room", "1 1 0 0 0")],
    "Cleanliness": [("1", "spotless room , great staff", "1 1 0 0 0")],
}


@pytest.fixture
def reviews(tmp_path, monkeypatch):
    """Hotel reviews, every annotated one in test."""
    for aspect in hotel.ASPECTS:
        write(tmp_path / "hotel" / "extracted" / "data", aspect, LABELLED[aspect], ANNOTATED[aspect])
    monkeypatch.setattr(hotel, "DEV", 0)
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


def test_the_cross_aspect_audit(reviews, tmp_path):
    xs = audit.yes_items("test", "hotel")
    assert [x.label for x in xs] == ["location: positive", "service: negative", "cleanliness: positive"]
    keys = [(x.note.id, x.label) for x in xs]
    first = dict(zip(keys, [' "great location"', ' "dirty room"', ' "great staff"'], strict=True))
    second = dict(zip(keys, [' "metro"', ' "rude staff"', ' "spotless" and "amazing pool"'], strict=True))
    runs = [run(tmp_path / "s1", "hotel", "plant", 1, first), run(tmp_path / "s2", "hotel", "plant", 2, second)]
    out = audit.aspects("test", runs)
    assert out["lists"] == {
        "location: positive": ["great", "metro"],
        "location: negative": ["bad", "far"],
        "service: positive": ["friendly", "great"],
        "service: negative": ["rude", "staff"],
        "cleanliness: positive": ["clean", "spotless"],
        "cleanliness: negative": ["dirty", "smelly"],
    }
    # the marks: "location near the metro", "rude staff", "spotless room"
    assert out["human"] == {"words": 8, "own": 0.5, "other_aspect": 0.0, "both": 0.0, "opposite": 0.0, "none": 0.5}
    plant = out["rewards"]["plant"]
    # great (own and service's), location; dirty (cleanliness'), room; great (not cleanliness'), staff (service's -)
    assert plant["seeds"]["1"] == pytest.approx(
        {"own": 0.0, "other_aspect": 2 / 6, "both": 1 / 6, "opposite": 1 / 6, "none": 2 / 6}
    )
    assert plant["seeds"]["2"] == {"own": 1.0, "other_aspect": 0.0, "both": 0.0, "opposite": 0.0, "none": 0.0}
    assert plant["left_out"] == {"1": 0, "2": 1}  # "amazing pool" is not in the review
    assert plant["mean"]["own"] == 0.5
    assert sum(plant["mean"].values()) == pytest.approx(1.0)
    assert plant["interval"]["own"][0] <= 0.5 <= plant["interval"]["own"][1]

    with pytest.raises(ValueError, match="not hotel"):
        audit.read_runs([run(tmp_path / "t", "toxicspans", "plant", 1, first)], "hotel", "test")
