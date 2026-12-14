"""evidence.share on the made-up notes of conftest.py: pool.preferred's sets, and runs whose saved replies quote a
preferred candidate, another candidate, two quotes or none."""

import gzip
import hashlib
import json

import pytest

from evidence import code_id, curve, pool, share
from evidence.evaluate import write_lines

L = 3


def run_folder(root, name, arm, replies, task="codiesp", corrupt=None):
    """A run with saved replies: per update, the "started" text of each example given (a "reply" row for each too)."""
    run = root / name
    (run / "evals").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"task": task, "arm": arm, "corrupt": corrupt, "seed": 1}))
    for step, texts in replies.items():
        rows = [["reply", k[0], k[1], "Verdict: no"] for k in texts]
        rows += [["started", k[0], k[1], t] for k, t in texts.items()]
        write_lines(run / "evals" / f"step_{step:04d}.jsonl.gz", rows)
    return run


@pytest.fixture
def made(corpus):
    pref = pool.preferred("codiesp", L)
    xs = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", "codiesp")}
    quotes = {k: [q for _, _, q in curve.candidates(x.note.text, L)] for k, x in xs.items()}
    best = {(r["note"], r["label"]): r["rewards"]["human"]["best"] for r in pref["rows"]}
    keys = [k for k in best if best[k] is not None]
    assert len(keys) == len(pref["rows"]) == 2  # the made-up notes: two examples, both with a preference
    return pref, quotes, best, keys


def test_a_reply_counts_when_it_quotes_one_preferred_candidate(made, tmp_path):
    pref, quotes, best, keys = made
    texts = share.preferred_texts(pref, "human")
    assert set(texts) == set(keys) and all(texts[k] == {quotes[k][i] for i in best[k]} for k in keys)
    assert share.preferred_texts(pref, "codes") == {}  # the verdict-only reward has no preference anywhere
    other = {k: next(q for q in quotes[k] if q not in texts[k]) for k in keys}  # a candidate it does not prefer
    first = {k: quotes[k][best[k][0]] for k in keys}
    a, b = keys
    one = {  # both count, the second with its spaces doubled
        a: f' "{first[a]}"',
        b: f' "{"  ".join(first[b].split())}" ',
    }
    two = {a: f' "{first[a]}" "{other[a]}"', b: f' "{other[b]}"'}  # two quotes; a candidate it does not prefer
    start = {k: f' "{other[k]}"' for k in keys}
    runs = [
        run_folder(tmp_path, "human_s1", "human", {0: start, 150: one}),
        run_folder(tmp_path, "human_s2", "human", {0: start, 150: two}),
        run_folder(tmp_path, "human_s3", "human", {0: start, 150: {a: one[a]}}),  # no reply to b
    ]
    got = share.shares(pref, runs, [0, 150])
    assert list(got) == ["human"] and got["human"]["examples_with_a_preference"] == 2
    assert got["human"]["of"] == len(pref["rows"])
    at = got["human"]["updates"]
    assert (at["0"]["examples"], at["0"]["count"], at["0"]["share"]) == (6, 0, 0.0)
    assert at["150"]["runs"] == {
        "human_s1": {"examples": 2, "count": 2, "share": 1.0},
        "human_s2": {"examples": 2, "count": 0, "share": 0.0},
        "human_s3": {"examples": 1, "count": 1, "share": 1.0},
    }
    assert (at["150"]["examples"], at["150"]["count"], at["150"]["share"]) == (5, 3, 0.6)


def test_runs_are_pooled_per_reward_and_named_by_their_arm(made, tmp_path):
    pref, quotes, best, keys = made
    hit = {k: f' "{quotes[k][best[k][0]]}"' for k in keys}
    a = run_folder(tmp_path, "human_s1", "human", {150: hit})
    b = run_folder(tmp_path, "human_s2", "human", {150: dict(list(hit.items())[:1])})
    c = run_folder(tmp_path, "corrupt_s1", "corrupt", {150: hit}, corrupt=curve.CORRUPT)
    got = share.shares(pref, [a, b, c], [150])
    assert list(got) == ["corrupt50", "human"]  # the corrupt arm at curve.CORRUPT is corrupt50
    assert got["human"]["updates"]["150"] == {
        "runs": {
            "human_s1": {"examples": len(keys), "count": len(keys), "share": 1.0},
            "human_s2": {"examples": 1, "count": 1, "share": 1.0},
        },
        "examples": len(keys) + 1,
        "count": len(keys) + 1,
        "share": 1.0,
    }
    assert set(share.shares(pref, [a, c], [150], reward="human")) == {"human"}  # --reward for every run


def test_what_the_share_refuses(made, tmp_path):
    pref, _, _, keys = made
    run = run_folder(tmp_path, "human_s1", "human", {150: {keys[0]: ' "x"'}})
    with pytest.raises(ValueError, match="no saved replies at update 0"):
        share.shares(pref, [run], [0, 150])
    with pytest.raises(ValueError, match="not toxicspans"):
        share.reward_of(run, "toxicspans")
    with pytest.raises(ValueError, match="no set for permuted"):
        share.preferred_texts(pref, "permuted")  # several statistics: no set
    bad = json.loads(json.dumps(pref))
    bad["rows"][0]["n"] += 1
    with pytest.raises(ValueError, match="candidates"):
        share.preferred_texts(bad, "human")
    bad["rows"][0]["note"] = "absent"
    with pytest.raises(ValueError, match="not an example"):
        share.preferred_texts(bad, "human")


def test_the_command_line(made, tmp_path, capsys):
    pref, quotes, best, keys = made
    path = tmp_path / "preferred.json.gz"
    raw = json.dumps(pref).encode()
    path.write_bytes(gzip.compress(raw))
    run = run_folder(tmp_path, "exact_s1", "exact", {0: {}, 150: {k: f' "{quotes[k][best[k][0]]}"' for k in keys}})
    out = tmp_path / "share.json"
    share.main(["--preferred", str(path), "--runs", str(run), "--out", str(out)])
    got = json.loads(out.read_text())
    assert (got["task"], got["L"], got["code"]) == ("codiesp", L, code_id())
    assert got["preferred"] == {"file": path.name, "sha256_json": hashlib.sha256(raw).hexdigest(), "code": pref["code"]}
    assert got["rewards"]["exact"]["updates"]["0"]["share"] is None  # no reply at update 0
    assert "exact:" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no saved replies at update 50"):
        share.main(["--preferred", str(path), "--runs", str(run), "--steps", "50", "--out", str(out)])


def test_where_the_half_corrupted_reward_moves_its_marks(made, tmp_path):
    """On the probe's examples whose marks the half-corrupted reward's rule moves: its replies' quote quality against
    the human marks and against the moved ones, per run and over the runs; only its runs get it."""
    from evidence import score
    from evidence.items import items

    pref, quotes, best, _ = made
    probe = {(x.note.id, x.label): x for x in curve.chosen("dev", "probe", "codiesp")}
    chosen = score.corrupt_choice([x for x in items("dev", task="codiesp") if x.gold], curve.CORRUPT)
    (k,) = [k for k in probe if k in chosen]  # of the two made-up examples, the rule moves one's marks
    (other,) = [j for j in probe if j != k]
    x, target = probe[k], score.corrupted(probe[k])

    def reply(item):
        """A reply that quotes each piece of the item's first mention."""
        return "".join(f' "{item.note.text[a:b]}"' for a, b in item.mentions[0])

    hit = {other: f' "{quotes[other][best[other][0]]}"'}  # a reply where no mark is moved: not counted here
    runs = [
        run_folder(
            tmp_path,
            f"corrupt_s{s}",
            "corrupt",
            {0: {k: reply(x), **hit}, 150: {k: reply(target), **hit}},
            corrupt=curve.CORRUPT,
        )
        for s in (1, 2)
    ]
    got = share.shares(pref, runs, [0, 150])["corrupt50"]["moved"]
    assert (got["examples_moved"], got["of"]) == (1, 2)
    start, end = got["updates"]["0"], got["updates"]["150"]
    assert start["runs"]["corrupt_s1"] == {
        "examples": 1,
        "human": 1.0,
        "moved": score.char_f1([x.note.text[a:b] for a, b in x.mentions[0]], target),
    }
    assert end["runs"]["corrupt_s2"]["moved"] == 1.0 and end["examples"] == 2  # the two runs' examples pooled
    assert (start["human"], end["moved"]) == (1.0, 1.0)
    human = run_folder(tmp_path, "human_s1", "human", {150: hit})
    assert "moved" not in share.shares(pref, [human], [150])["human"]
