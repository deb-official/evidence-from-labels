import csv
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

from evidence import curve, predict, sft, train

ROOT = Path(__file__).resolve().parents[1]
NOT_RUN_LISTS = ("development.tsv", "not_run.tsv", "codes.tsv", "amended.tsv")  # development's outcomes; runs
# dropped; allowed ids; files changed by amendments
LISTS = sorted(p for p in (ROOT / "protocol").rglob("*.tsv") if p.name not in NOT_RUN_LISTS)


def test_protocol_v2_s_run_lists(capsys):
    """protocol/v2's run lists are what scripts/v2_runs.py writes; every counted cell has its planned seeds, and the
    counted cells come first, seed-major."""
    spec = importlib.util.spec_from_file_location("v2_runs", ROOT / "scripts" / "v2_runs.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    v2.main(["--check"])  # exits with the files' names if either differs
    assert "runs.tsv: 290 runs" in capsys.readouterr().out
    plan = predict.planned_runs(ROOT / "protocol" / "v2" / "runs.tsv")
    for (task, model), slate in v2.COUNTED.items():
        for r in slate:
            assert plan[f"{task}-{model}", r] == list(range(1, 9 if r in ("codes", "brevity", "frozen") else 6))
    runs = list(lines(ROOT / "protocol" / "v2" / "runs.tsv").items())
    cells = sum(map(len, v2.COUNTED.values()))
    assert all(name.endswith("_s1") for name, _ in runs[:cells])  # seed 1 of every counted cell first
    assert all(name.endswith("_s2") for name, _ in runs[cells : 2 * cells])
    h3 = [(name, args) for name, args in runs if name.startswith("codiesp_qwen_")]
    assert len(h3) == 19 and all(module == "sft" for _, (module, *_) in h3[:8])  # fine-tuning first, with its test
    assert all("--final test" in " ".join(args) for _, args in h3[:8])
    top_ups = [("exact", 3), ("corrupt50", 3), ("frozen", 3), ("brevity", 7), ("exact", 4), ("corrupt50", 4)]
    top_ups += [("frozen", 4), ("brevity", 8), ("exact", 5), ("corrupt50", 5), ("frozen", 5)]
    assert [name for name, _ in h3[8:]] == [f"codiesp_qwen_{r}_s{s}" for r, s in top_ups]  # seed-major
    for name, (module, *args) in h3[8:]:  # development only, as development's other runs
        assert module == "train", name
        a = train.arguments().parse_args([*args, "--out", "x"])
        assert (a.final, a.save_replies, a.eval_every, a.eval_n) == ("", True, 25, 1000), name
    for name, (module, *args) in lines(ROOT / "protocol" / "v2" / "addendum.tsv").items():
        a = (train.arguments() if module == "train" else curve.arguments()).parse_args([*args, "--out", "x"])
        assert module == "curve" or (a.steps, a.save_replies, a.final) == (0, True, "test"), name
        if name.endswith("_frozen"):  # the frozen copy with the setting's own model, on every probe item but hotel's
            assert a.extra == [f"frozen=evidence.predict:frozen_copy:{name_model(name)}"] and a.model is None
            assert a.uniform and a.items == ("50" if a.task == "hotel" else "probe") and a.caps == (a.L,)


def test_the_development_order_s_outcomes():
    """protocol/v2/development.tsv is what predict development-runs writes from the 36 development runs: v1's 20 and
    the exploratory runs of 150 updates of wave 1 and wave 2, whose logs are in results/explore/runs/."""
    explore = ROOT / "results" / "explore" / "runs"
    waves = {**lines(ROOT / "protocol/explore/wave1.tsv"), **lines(ROOT / "protocol/explore/wave2.tsv")}
    trained = {name for name, (module, *args) in waves.items() if module == "train" and "750" not in name}
    assert {p.name for p in explore.iterdir()} == trained and len(trained) == 16
    folders = [
        ROOT / "results" / "runs" / f"{arm}_s{s}"
        for arm in ("codes", "plant", "permuted", "human")
        for s in range(11, 16)
    ]
    rows = predict.development_runs([*folders, *sorted(explore.iterdir())])
    with (ROOT / "protocol" / "v2" / "development.tsv").open(newline="") as f:
        written = list(csv.DictReader(f, delimiter="\t"))
    want = [(r["reward"], r["seed"], r["value"], r["run"], r["code"]) for r in rows]
    assert [(r["reward"], int(r["seed"]), float(r["value"]), r["run"], r["code"]) for r in written] == want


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


def test_the_addenda_job_knows_the_run_list_s_settings():
    """slurm/addenda.sbatch names each setting of addendum.tsv with its passes' prefix and L, and hotel's list, as
    scripts/v2_runs.py has them."""
    spec = importlib.util.spec_from_file_location("v2_runs", ROOT / "scripts" / "v2_runs.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    text = (ROOT / "slurm" / "addenda.sbatch").read_text()
    found = re.findall(r"^  ([\w.-]+)\) passes=(\w+) L=(\d+)(?: slate=([\w,]+))?", text, re.MULTILINE)
    cases = {m[0]: m[1:] for m in found}
    hotel = v2.HOTEL[0]
    assert cases == {
        f"{task}-{model}": (
            v2.name((task, model), "")[:-1],
            str(v2.L[task]),
            ",".join(v2.HOTEL[1]) if (task, model) == hotel else "",
        )
        for task, model in [*v2.COUNTED, hotel]
    }
    listed = set(lines(ROOT / "protocol" / "v2" / "addendum.tsv"))
    for passes, _, _ in cases.values():
        assert {f"{passes}_start", f"{passes}_frozen"} <= listed
        assert any(n.startswith(f"{passes}_samples_") for n in listed)


def test_v3_s_run_template_parses_filled(tmp_path):
    spec = importlib.util.spec_from_file_location("v3_runs", ROOT / "scripts" / "v3_runs.py")
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)
    levels = {"L": 24, "k_1": 1, "k_2": 4, "k_3": 16, "k_4": 64, "k_m": 2, "sgd_lr": "0.8", "sgd_lr_quarter": "0.2"}
    levels |= {"sgd_clip": "0.05", "sgd_lr_clip": "1.6"}
    rows = v3.resolve(v3.template(), levels)
    for name, args in rows:
        _, *argv = args.split()
        ap = train.arguments()
        a = train.checked(ap, ap.parse_args([*argv, "--out", str(tmp_path / name)]))
        assert a.k * a.prompts in (64, 256, 1024) and (a.optimizer == "adamw" or a.clip == 0 or "_clip_" in name)
    from evidence.tally import NAME

    second = v3.resolve(v3.template_second(), levels | {"L": 32})  # the second dataset's list
    third = v3.resolve(v3.template_second("llama"), levels)  # the second model's (round 10)
    for (name, args), task, model in [
        *((r, "hatexplain", "Qwen3-4B") for r in second),
        *((r, "toxicspans", "Llama-3.1-8B-Instruct") for r in third),
    ]:
        _, *argv = args.split()
        ap = train.arguments()
        a = train.checked(ap, ap.parse_args([*argv, "--out", str(tmp_path / name)]))
        assert (a.task, a.model) == (task, model) and name.startswith("v3hx_" if task == "hatexplain" else "v3ll_")
    assert a.top_words == 24 and (len(second), len(third)) == (32, 29)  # round 10: seeds 4-5, N = 1024, the dither
    assert all(NAME.fullmatch(n) for n, _ in [*rows, *second, *third])  # tally reads every run of every list
    # round 8: dither (10), clip (6); 9: ReDit (13); 10: -z = .5, +k_4, +SGD seeds; 12: rarity under SGD (10)
    assert len(rows) == 116
    saved = {re.sub(r"_s\d$", "", n) for n, args in rows if "--save-at 16,32,64" in args}  # R0's N cells (round 7)
    assert saved == {"v3_a_k3", "v3_b_n64", "v3_b_n1024", "v3_b_sgd_g8", "v3_b_sgd_n64", "v3_b_sgd_n1024"} | {
        f"v3_b_sgd_k{j}" for j in (1, 4)
    }
