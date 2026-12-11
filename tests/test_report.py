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
    word = {"J18.9": "neumonía", "R50.9": "fiebre", "J45.909": "asma"}.get(x.code, "y")
    return f'Verdict: yes\nEvidence: "{word if good else "y"}"'


def make_run(folder: Path, arm: str, seed: int, good: bool) -> None:
    from evidence import data

    folder.mkdir(parents=True)
    xs = items("test")
    texts = [reply(x, good) for x in xs]
    gold = [x for x in xs if x.gold]
    begun = [reply(x, good).split("Evidence:")[1] for x in gold]
    summ = summary(score(xs, texts, Gain(data.load("train"))), started(gold, begun))
    (folder / "final_test.json").write_text(json.dumps({"split": "test", **summ, "seconds": 60.0}))
    write_lines(
        folder / "replies_test.jsonl.gz", ([x.note.id, x.code, x.gold, t] for x, t in zip(xs, texts, strict=True))
    )
    write_lines(folder / "started_test.jsonl.gz", ([x.note.id, x.code, t] for x, t in zip(gold, begun, strict=True)))
    cfg = {"model": "Qwen3-4B", "seed": seed, "code": "x"} | ({"arm": arm} if arm else {})
    (folder / "config.json").write_text(json.dumps(cfg))
    evals = [{"step": s, "items": 2, "gold": 1, "quote_f1": f, "seconds": 1.0} for s, f in ((0, 0.1), (25, 0.3 + good))]
    (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    (folder / "steps.jsonl").write_text(json.dumps({"step": 0, "seconds": 2.0}) + "\n")
    (folder / "done").write_text("")


@pytest.fixture
def results(corpus, tmp_path):
    root = tmp_path / "results"
    for arm in ("codes", "permuted", "plant", "human"):
        for seed in (11, 12):
            make_run(root / "runs" / f"{arm}_s{seed}", arm, seed, good=arm in ("plant", "human"))
    make_run(root / "runs" / "untrained", "", 0, good=False)
    x = next(x for x in items("train") if (x.note.id, x.code, x.gold) == ("S1", "R50.9", True))
    texts = ['Verdict: yes\nEvidence: "fiebre"', 'Verdict: yes\nEvidence: "tos"']
    write_lines(root / "runs" / "untrained" / "samples.jsonl.gz", [[x.note.id, x.code, texts]])
    return root


def test_every_number_is_filled_in(results):
    files = report.outputs(results)
    readme = files[report.ROOT / "README.md"]
    assert "[[" not in readme and "Proposed code: J45.909" in readme
    assert "| **labels only** |" in readme and "| 1 | plant beats codes |" in readme
    page = files[results / "README.md"]
    assert "`plant_s11`" in page and "## References that learn nothing" in page
    assert json.loads(files[results / "numbers.json"])["runs"] == "8"
    svg = files[report.ROOT / "docs/training-dark.svg"]
    assert svg.startswith("<svg") and svg.count("<circle") == 4 * 2 + 4  # 4 arms x 2 evaluations, and the key


def test_a_score_that_the_replies_do_not_give_is_refused(results):
    path = results / "runs" / "plant_s11" / "final_test.json"
    final = json.loads(path.read_text())
    path.write_text(json.dumps({**final, "quote_f1": final["quote_f1"] + 0.1}))
    with pytest.raises(SystemExit, match="quote_f1 differ"):
        report.outputs(results)
