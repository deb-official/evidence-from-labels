import importlib
import importlib.util
from pathlib import Path

import pytest

from evidence import curve, predict, sft, train

ROOT = Path(__file__).resolve().parents[1]
LISTS = sorted((ROOT / "protocol").rglob("*.tsv"))


def test_protocol_v2_s_run_lists(capsys):
    """protocol/v2's run lists are what scripts/v2_runs.py writes; every counted cell has its planned seeds, and the
    counted cells come first, seed-major."""
    spec = importlib.util.spec_from_file_location("v2_runs", ROOT / "scripts" / "v2_runs.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    v2.main(["--check"])  # exits with the files' names if either differs
    assert "runs.tsv: 296 runs" in capsys.readouterr().out
    plan = predict.planned_runs(ROOT / "protocol" / "v2" / "runs.tsv")
    for (task, model), slate in v2.COUNTED.items():
        for r in slate:
            assert plan[f"{task}-{model}", r] == list(range(1, 9 if r in ("codes", "brevity", "frozen") else 6))
    runs = list(lines(ROOT / "protocol" / "v2" / "runs.tsv").items())
    cells = sum(map(len, v2.COUNTED.values()))
    assert all(name.endswith("_s1") for name, _ in runs[:cells])  # seed 1 of every counted cell first
    assert all(name.endswith("_s2") for name, _ in runs[cells : 2 * cells])
    for name, (module, *args) in lines(ROOT / "protocol" / "v2" / "addendum.tsv").items():
        a = (train.arguments() if module == "train" else curve.arguments()).parse_args([*args, "--out", "x"])
        assert module == "curve" or (a.steps, a.save_replies, a.final) == (0, True, "test"), name
        if name.endswith("_frozen"):  # the frozen copy with the setting's own model, on every probe item but hotel's
            assert a.extra == [f"frozen=evidence.predict:frozen_copy:{name_model(name)}"] and a.model is None
            assert a.uniform and a.items == ("50" if a.task == "hotel" else "probe") and a.caps == (a.L,)


def name_model(name: str) -> str:
    return {"qwen": "Qwen3-4B", "llama": "Llama-3.1-8B-Instruct"}[name.split("_")[1]]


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
