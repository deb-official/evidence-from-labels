"""scripts/report.py on made-up runs over the made-up notes of conftest.py."""

import json
import sys
from pathlib import Path

import pytest

from evidence.evaluate import score, started, summary, write_lines
from evidence.items import items
from evidence.plant import Gain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report


def reply(x, good: bool) -> str:
    if not x.gold:
        return "Verdict: no"
    word = {"J18.9": "neumonía", "R50.9": "fiebre", "J45.909": "asma"}.get(x.label, "y")
    return f'Verdict: yes\nEvidence: "{word if good else "y"}"'


def make_run(folder: Path, arm: str, seed: int, good: bool) -> None:
    from evidence.tasks import codiesp

    folder.mkdir(parents=True)
    xs = items("test")
    texts = [reply(x, good) for x in xs]
    gold = [x for x in xs if x.gold]
    begun = [reply(x, good).split("Evidence:")[1] for x in gold]
    summ = summary(score(xs, texts, Gain(codiesp.load("train"))), started(gold, begun))
    (folder / "final_test.json").write_text(json.dumps({"split": "test", **summ, "seconds": 60.0}))
    write_lines(
        folder / "replies_test.jsonl.gz", ([x.note.id, x.label, x.gold, t] for x, t in zip(xs, texts, strict=True))
    )
    write_lines(folder / "started_test.jsonl.gz", ([x.note.id, x.label, t] for x, t in zip(gold, begun, strict=True)))
    cfg = {"model": "Qwen3-4B", "seed": seed, "code": "x"} | ({"arm": arm} if arm else {})
    (folder / "config.json").write_text(json.dumps(cfg))
    evals = [{"step": s, "items": 2, "gold": 1, "quote_f1": f, "seconds": 1.0} for s, f in ((0, 0.1), (25, 0.3 + good))]
    (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    (folder / "steps.jsonl").write_text(json.dumps({"step": 0, "seconds": 2.0}) + "\n")
    (folder / "done").write_text("")


BENCH = """NVIDIA H200 Qwen3-4B torch 2 transformers 5
transformers' defaults: attention sdpa, cuDNN attention on
generate(): 40.0 s, reply 128 tokens
generate(): 50.4 s, reply 128 tokens
evidence.lm: 5.0 s, reply 128 tokens
evidence.lm: 6.6 s, reply 128 tokens
greedy replies to 64 development items, generate() with cuDNN attention on: 60 the same
greedy replies to 64 development items, generate() with cuDNN attention off: 64 the same
"""


@pytest.fixture
def results(corpus, tmp_path):
    root = tmp_path / "results"
    for arm in ("codes", "permuted", "plant", "human"):
        for seed in (11, 12):
            make_run(root / "runs" / f"{arm}_s{seed}", arm, seed, good=arm in ("plant", "human"))
    make_run(root / "runs" / "untrained", "", 0, good=False)
    x = next(x for x in items("train") if (x.note.id, x.label, x.gold) == ("S1", "R50.9", True))
    texts = ['Verdict: yes\nEvidence: "fiebre"', 'Verdict: yes\nEvidence: "tos"']
    write_lines(root / "runs" / "untrained" / "samples.jsonl.gz", [[x.note.id, x.label, texts]])
    (root / "bench_sampling.txt").write_text(BENCH)
    return root


def test_every_number_is_filled_in(results):
    files = report.outputs(results)
    readme = files[report.ROOT / "README.md"]
    assert "[[" not in readme and "Proposed code: J45.909" in readme
    assert "| **labels only** |" in readme and "| 1 | plant beats codes |" in readme
    page = files[results / "README.md"]
    assert "`plant_s11`" in page and "## References that learn nothing" in page
    numbers = json.loads(files[results / "numbers.json"])
    assert numbers["runs"] == "8" and numbers["bench_ours"] == "5 to 7" and numbers["bench_off"] == "64"
    assert numbers["bench_gpu"] == "H200"
    svg = files[report.ROOT / "docs/training-dark.svg"]
    assert svg.startswith("<svg") and svg.count("<circle") == 4 * 2 + 4  # 4 arms x 2 evaluations, and the key


def test_a_score_that_the_replies_do_not_give_is_refused(results):
    path = results / "runs" / "plant_s11" / "final_test.json"
    final = json.loads(path.read_text())
    path.write_text(json.dumps({**final, "quote_f1": final["quote_f1"] + 0.1}))
    with pytest.raises(SystemExit, match="quote_f1 differ"):
        report.outputs(results)


def test_the_example_shows_the_sentence_that_it_quotes():
    text = "Mujer de 54 años. Fumadora de 20 cigarrillos al día desde hace años.\nNiega alergias."
    assert report.excerpt(text, "Fumadora") == "Fumadora de 20 cigarrillos al día desde hace años."
    long = "palabra " * 40 + "fiebre alta " + "palabra " * 40
    cut = report.excerpt(long, "fiebre", most=40)
    assert cut.startswith("… palabra ") and cut.endswith(" palabra …") and "fiebre alta" in cut and len(cut) <= 44
