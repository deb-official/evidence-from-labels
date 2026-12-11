import importlib
from pathlib import Path

import pytest

from evidence import sft, train

ROOT = Path(__file__).resolve().parents[1]
LISTS = sorted((ROOT / "protocol").rglob("*.tsv"))


def lines(path: Path) -> dict[str, list[str]]:
    """A run list's runs: name -> the module and its arguments (slurm/runs.sbatch)."""
    rows = [line.split("\t") for line in path.read_text().splitlines() if line and not line.startswith("#")]
    assert all(len(row) == 2 for row in rows) and len({name for name, _ in rows}) == len(rows)
    return {name: args.split() for name, args in rows}


@pytest.mark.parametrize("path", LISTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_run_of_a_run_list_parses(path, tmp_path):
    for name, (module, *args) in lines(path).items():
        assert hasattr(importlib.import_module(f"evidence.{module}"), "main")
        argv = [*args, "--out", str(tmp_path / name)]
        if module == "train":
            ap = train.arguments()
            train.checked(ap, ap.parse_args(argv))
        elif module == "sft":
            sft.arguments().parse_args(argv)


def test_the_second_wave(tmp_path):
    runs = lines(ROOT / "protocol/explore/wave2.tsv")
    names = {f"brevity_s{s}" for s in range(3, 7)} | {"sftgold_s1"}
    arms = ("exact", "corrupt50", "annotated50", "frozen", "plant750", "human750", "sftbest")
    assert runs.keys() == names | {f"{arm}_s{s}" for arm in arms for s in (1, 2)}
    for name, (module, *args) in runs.items():
        a = (sft if module == "sft" else train).arguments().parse_args([*args, "--out", str(tmp_path)])
        assert (a.model, a.task, a.checkpointing, a.save_replies, a.final) == ("Qwen3-4B", "codiesp", True, True, "")
        assert name.endswith(f"_s{a.seed}") and (a.steps, a.eval_every) == ((750, 50) if "750" in name else (150, 25))
        if module == "sft":
            assert name.startswith(f"sft{a.target}")
        else:
            assert name.startswith(a.arm) and (a.corrupt, a.annotated) == (
                0.5 if a.arm == "corrupt" else None,
                50 if a.arm == "annotated" else None,
            )
