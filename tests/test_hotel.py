"""The hotel reviews, on made-up reviews written here, and how the archive is fetched (no network: file://)."""

import hashlib
import json
import math
import zipfile

import pytest

from evidence import baselines, toy, train
from evidence.data import Note
from evidence.evaluate import read_lines
from evidence.items import items, statistics
from evidence.prompt import FORMAT, messages
from evidence.tasks import hotel
from tests.conftest import caches

# The archive's form: aspect -> labelled reviews (label, text), and annotated ones (label, text, rationale). Made up.
LABELLED = {
    "Location": [
        ("1", "great location , close to the metro ."),  # an annotated review's text: left out
        ("1", "perfect location near the park"),
        ("0", "the location is far from everything"),
        ("1", "perfect  location near the park"),  # a repeat, but for a space: left out
        ("0", "the staff were very helpful ."),  # another aspect's annotated review: left out
        ("0", "terrible location , far from the beach"),
    ],
    "Service": [
        ("1", "helpful staff and great service"),
        ("0", "rude staff and slow service"),
        ("1", "friendly staff , great service"),
    ],
    "Cleanliness": [("1", "clean room and clean bathroom"), ("0", "dirty room and dirty bathroom")],
}
ANNOTATED = {
    "Location": [
        ("1", "great location , close to the metro .", "1 1 0 1 1 1 1 0"),
        ("0", "far from  everything", "1 1 0 1"),  # two spaces: an empty token, flagged too
        ("1", "nice area", "0 0 0"),  # a flag too many: left out
        ("0", "noisy street outside", "0 0 0"),  # nothing flagged: no evidence
    ],
    "Service": [("1", "the staff were very helpful .", "0 1 0 0 1 0")],
    "Cleanliness": [("0", "dirty carpet and dusty shelves", "1 0 0 1 0")],
}


def write(folder, aspect, labelled, annotated):
    (folder / "oracle").mkdir(parents=True, exist_ok=True)
    (folder / "target").mkdir(parents=True, exist_ok=True)
    rows = [f"hotel_{aspect}\t{y}\t{text}" for y, text in labelled]
    (folder / "oracle" / f"hotel_{aspect}.train").write_text("task\tlabel\ttext\n" + "\n".join(rows) + "\n")
    head = "task\tlabel\ttext\trationale\tpred_att\tgold_att\trat_frequency\n"
    rows = [f"hotel_{aspect}\t{y}\t{text}\t{flags}\t0\t0\t0" for y, text, flags in annotated]
    (folder / "target" / f"hotel_{aspect}.train").write_text(head + "\n".join(rows) + "\n")


@pytest.fixture
def hotel_data(tmp_path, monkeypatch):
    """The archive's files for each aspect, unpacked, with a few made-up reviews, in EVIDENCE_DATA. One annotated
    review of each aspect goes to dev, and at most two labelled reviews of each aspect to train."""
    for aspect in hotel.ASPECTS:
        write(tmp_path / "hotel" / "extracted" / "data", aspect, LABELLED[aspect], ANNOTATED[aspect])
    monkeypatch.setattr(hotel, "DEV", 1)
    monkeypatch.setattr(hotel, "TRAIN", 2)
    monkeypatch.setenv("EVIDENCE_DATA", str(tmp_path))
    for f in caches():
        f.cache_clear()
    yield tmp_path
    for f in caches():
        f.cache_clear()


def h(p: float) -> float:
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def evidence(note):
    return [[note.text[a:b] for a, b in m] for label in note.labels for m in note.evidence[label]]


def test_annotated(hotel_data):
    location = {n.id: n for n in hotel.annotated("Location")}
    assert list(location) == ["location_annotated_000", "location_annotated_001", "location_annotated_003"]
    first = location["location_annotated_000"]
    assert first.labels == {"location: positive"} and first.text == "great location , close to the metro ."
    assert evidence(first) == [["great location", "close to the metro"]]
    assert evidence(location["location_annotated_001"]) == [["far from  everything"]]  # one run across two spaces
    assert location["location_annotated_003"].evidence == {"location: negative": ()}
    (service,) = hotel.annotated("Service")
    assert evidence(service) == [["staff", "helpful"]]


def test_labelled(hotel_data):
    location = hotel.labelled("Location")
    assert [n.id for n in location] == ["location_000001", "location_000002", "location_000005"]
    labels = ["location: positive", "location: negative", "location: negative"]
    assert [n.labels for n in location] == [{x} for x in labels]
    assert [n.evidence for n in location] == [{x: ()} for x in labels]
    assert len(hotel.labelled("Service")) == 3


def test_splits(hotel_data):
    dev, test = hotel.load("dev"), hotel.load("test")
    annotated = [n for a in hotel.ASPECTS for n in hotel.annotated(a)]
    assert len(dev) == 3 and sorted(n.id for n in dev + test) == sorted(n.id for n in annotated)  # one per aspect
    assert [n.id.split("_")[0] for n in dev] == ["location", "service", "cleanliness"]
    train_notes = hotel.load("train")
    assert [n.id.split("_")[0] for n in train_notes] == ["location"] * 2 + ["service"] * 2 + ["cleanliness"] * 2
    assert {n.id for n in train_notes} <= {n.id for a in hotel.ASPECTS for n in hotel.labelled(a)}
    for f in caches():
        f.cache_clear()
    assert hotel.load("train") == train_notes and hotel.load("dev") == dev  # drawn with fixed seeds


def test_items(hotel_data):
    xs = items("test", task="hotel")
    first, second = xs[:2]
    assert first.note is second.note and (first.gold, second.gold) == (True, False)
    assert first.note.labels == {first.label} and second.label == hotel.OTHER[first.label]
    assert all(x.label.split(":")[0] == x.note.id.split("_")[0] for x in xs)  # the labels of the review's aspect
    assert not any(x.mentions for x in items("train", task="hotel"))
    s = statistics("train", "hotel")
    assert (s["notes"], s["yes"], s["no"], s["evidence"], s["without"]) == (6, 6, 6, None, 6)
    system, user = messages(xs[0])
    assert system["content"] == hotel.SYSTEM
    assert user["content"].startswith(f"Review:\n{xs[0].note.text}\n\nProposed label: {xs[0].label} (the reviewer ")
    assert user["content"].endswith(FORMAT)


def test_labels():
    assert hotel.shown("location: positive") == "location: positive (the reviewer likes the hotel's location)"
    assert hotel.described("cleanliness: negative") == ("cleanliness: negative (the reviewer finds the hotel dirty)",)
    assert sorted(hotel.OTHER) == sorted(hotel.MEANING) and hotel.OTHER["service: negative"] == "service: positive"
    assert hotel.label("Cleanliness", True) == "cleanliness: positive"


def test_the_statistic_is_computed_for_each_aspect_apart(hotel_data):
    gain = hotel.statistic()
    assert set(gain.gains) == {"location", "service", "cleanliness"}
    location = gain.gains["location"]
    assert set(location.index) == {n.id for n in hotel.labelled("Location")} and "staff" not in location.vocab

    def peak(weights):
        return {w for w, x in weights.items() if x >= 0.5}

    far = hotel.labelled("Location")[1]  # the location is far from everything: negative
    assert peak(gain.weights(far, "location: negative")) == {"far", "from"}
    left = location.gain("location: negative", far.id)  # a review that the statistic counts is left out
    assert left[location.vocab["far"]] == pytest.approx(1.0)  # far is in the one negative review left, alone
    assert location.gain("location: negative")[location.vocab["far"]] == pytest.approx(h(2 / 3))
    review = Note("x", "great service", frozenset(), {})
    assert peak(gain.weights(review, "service: positive")) == {"great"}  # among the service reviews
    assert gain.weights(review, "location: positive") is None  # neither word is in two location reviews
    shuffled = hotel.statistic(permute=2)
    assert sorted(map(sorted, shuffled.gains["service"].labels)) == sorted(map(sorted, gain.gains["service"].labels))


def test_every_entry_point_runs(hotel_data, tokenizer_dir, tmp_path):
    t = toy.train("plant", seed=0, epochs=2, task="hotel")
    assert 0.0 <= toy.evaluate(t, "test", task="hotel") <= 1.0
    assert set(baselines.table("dev", "hotel")) == {"information_gain", "description", "random"}
    out = tmp_path / "run"
    args = ["--model", tokenizer_dir, "--tiny", "--task", "hotel", "--arm", "plant", "--seed", "1", "--steps", "1"]
    args += ["--prompts", "2", "--k", "2", "--max-new", "3", "--eval-at", "1", "--eval-n", "2", "--final", "dev"]
    train.main([*args, "--out", str(out)])
    assert json.loads((out / "config.json").read_text())["task"] == "hotel"
    assert len(read_lines(out / "replies_dev.jsonl.gz")) == 6  # a yes and a no item for each of 3 reviews


def test_needed_members():
    assert hotel.needed("data/oracle/hotel_Service.train") and hotel.needed("data/target/hotel_Location.train")
    for member in (
        "data/oracle/hotel_Service.dev",
        "data/target/hotel_Location.test",
        "data/target/hotel_Location.pred_att.gold_att.train",
        "data/target/hotel_unlabeled.train",
        "data/oracle/beer0.train",
        "../data/oracle/hotel_Service.train",
    ):
        assert not hotel.needed(member)


def test_fetch_unpacks_only_what_is_read(tmp_path, monkeypatch):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for aspect in hotel.ASPECTS:
            z.writestr(f"data/oracle/hotel_{aspect}.train", "task\tlabel\ttext\n")
            z.writestr(f"data/oracle/hotel_{aspect}.dev", "")
            z.writestr(f"data/target/hotel_{aspect}.train", "task\tlabel\ttext\trationale\n")
            z.writestr(f"data/target/hotel_{aspect}.test", "")
        z.writestr("data/source/beer0.train", "")
        z.writestr("../outside.txt", "")
    monkeypatch.setattr(hotel, "SOURCE", (archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest()))
    root = hotel.fetch(tmp_path / "data")
    unpacked = root / "hotel" / "extracted"
    assert sorted(p.relative_to(unpacked).as_posix() for p in unpacked.rglob("*") if p.is_file()) == sorted(
        f"data/{kind}/hotel_{aspect}.train" for kind in ("oracle", "target") for aspect in hotel.ASPECTS
    )
    assert not (tmp_path / "outside.txt").exists() and not (tmp_path / "data" / "outside.txt").exists()
    monkeypatch.setenv("EVIDENCE_DATA", str(root))
    for f in caches():
        f.cache_clear()
    try:
        assert hotel.load("train") == () and hotel.load("test") == ()
    finally:
        for f in caches():
            f.cache_clear()
