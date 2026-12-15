import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("check_lock", ROOT / "scripts" / "ci" / "check_lock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True, capture_output=True
    )


def put(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_a_later_lock_may_change_what_an_earlier_one_names(tmp_path, capsys):
    lock = load()
    v1 = ["protocol/PROTOCOL.md", "protocol/runs.tsv", "src/evidence/train.py"]
    put(
        tmp_path, {"protocol/PROTOCOL.md": "v1\n", "protocol/runs.tsv": "r1\ttrain --x\n", "src/evidence/train.py": "1"}
    )
    lock.write_lock(tmp_path, "v1", v1, "c1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v1")
    assert lock.main([], tmp_path) == 0 and "v1 lock of" in capsys.readouterr().out
    put(tmp_path, {"results/runs/r1/config.json": json.dumps({"code": "c1"}), "results/runs/r1/done": ""})
    assert lock.main([], tmp_path) == 0  # the run was made by the locked code and finished
    (tmp_path / "src/evidence/train.py").write_text("2")
    assert lock.main([], tmp_path) == 1 and "train.py has changed since the v1 lock" in capsys.readouterr().out
    v2 = {"protocol/v2/PROTOCOL.md": "v2\n\n## Changes after the lock\n", "protocol/v2/runs.tsv": "r2\ttrain --y\n"}
    put(tmp_path, v2)
    lock.write_lock(tmp_path, "v2", [*v2, "src/evidence/train.py"], "c2")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v2")
    assert lock.main([], tmp_path) == 0  # v1's train.py is checked as it stands in v1's commit
    assert "1 of them as in its commit" in capsys.readouterr().out
    put(tmp_path, {"protocol/v2/PROTOCOL.md": v2["protocol/v2/PROTOCOL.md"] + "An amendment.\n"})
    assert lock.main([], tmp_path) == 0  # added under the last heading: not a change
    put(tmp_path, {"protocol/v2/runs.tsv": "r2\ttrain --z\n"})
    assert lock.main([], tmp_path) == 1 and "runs.tsv has changed since the v2 lock" in capsys.readouterr().out
    put(tmp_path, {"protocol/v2/runs.tsv": v2["protocol/v2/runs.tsv"], "results/v2/runs/r0/done": ""})
    assert lock.main([], tmp_path) == 1 and "results/v2/runs/r2 is missing" in capsys.readouterr().out
    put(tmp_path, {"protocol/v2/not_run.tsv": "r2\tdropped from the end under a shortage\n"})
    assert lock.main([], tmp_path) == 0  # a run the order of work dropped, with its reason
    put(tmp_path, {"results/runs/r1/config.json": json.dumps({"code": "c9"})})
    assert lock.main([], tmp_path) == 1 and "results/runs/r1 was made by other code" in capsys.readouterr().out
    put(tmp_path, {"protocol/codes.tsv": "# code\tdate\tamendment\nc9\t2027-01-02\tamendment 1\n"})
    assert lock.main([], tmp_path) == 1  # v1, whose runs are all made, takes no amendment
    assert "protocol/codes.tsv: the v1 protocol takes no amendments" in capsys.readouterr().out
    (tmp_path / "protocol/codes.tsv").unlink()
    put(tmp_path, {"results/runs/r1/config.json": json.dumps({"code": "c1"})})
    assert lock.main([], tmp_path) == 0
    put(tmp_path, {"protocol/v2/predictions/s.json": "{}"})
    assert lock.main([], tmp_path) == 1 and "predictions/s.json is not named by the v2 lock" in capsys.readouterr().out
    (tmp_path / "protocol/v2/predictions/s.json").unlink()
    (tmp_path / "src/evidence/train.py").write_text("3")  # a fix after the v2 lock
    assert lock.main([], tmp_path) == 1 and "train.py has changed since the v2 lock" in capsys.readouterr().out
    new = lock.digest("src/evidence/train.py", b"3")
    put(
        tmp_path,
        {
            "protocol/v2/amended.tsv": "# path\tsha256\tdate\tamendment\n"
            f"src/evidence/train.py\t{new}\t2027-01-02\tamendment 1\n"
        },
    )
    assert (
        lock.main([], tmp_path) == 0
        and "changed by amendments: src/evidence/train.py (amendment 1)" in capsys.readouterr().out
    )
    (tmp_path / "src/evidence/train.py").write_text("4")  # a change that no amendment names
    assert lock.main([], tmp_path) == 1 and "train.py has changed since the v2 lock" in capsys.readouterr().out


def test_a_new_lock_names_the_protocol_its_lists_predictions_and_code(tmp_path):
    lock = load()
    names = lock.to_lock("v2", tmp_path)
    folder = ["PROTOCOL.md", "runs.tsv", "addendum.tsv", "development.tsv"]
    assert names[:4] == [f"protocol/v2/{f}" for f in folder]  # the development order's outcomes are locked too
    assert {"src/evidence/train.py", "src/evidence/predict.py", "src/evidence/measures.py"} <= set(names)
    assert "src/evidence/pool.py" in names  # the selection rule, which gives the slates
    put(tmp_path, {"protocol/v2/predictions/toxicspans-Qwen3-4B.json": "{}"})
    put(tmp_path, {"protocol/v2/selection/toxicspans-Qwen3-4B.json": "{}"})
    names = lock.to_lock("v2", tmp_path)
    assert names[4:6] == [f"protocol/v2/{d}/toxicspans-Qwen3-4B.json" for d in ("predictions", "selection")]
    assert "protocol/v2/count_preview.json" not in names
    put(tmp_path, {"protocol/v2/count_preview.json": "{}"})  # a preview of agreement's count, made before the lock
    assert lock.to_lock("v2", tmp_path)[6] == "protocol/v2/count_preview.json"
    put(tmp_path, {"protocol/v2/codes.tsv": "c1\tdate\n   \n  # indented\n"})
    assert lock.listed(tmp_path / "protocol/v2/codes.tsv") == ["c1"]  # as predict.read_codes reads it
    assert "src/evidence/__init__.py" in names  # the list of the files behind the code id
    with pytest.raises(SystemExit, match=r"selection/toxicspans-Qwen3-4B\.json was made from another"):
        lock.write_lock(tmp_path, "v2", names, "c1")  # the slate records no hash of these predictions: stale
    made = {"file": "toxicspans-Qwen3-4B.json", "sha256": hashlib.sha256(b"{}").hexdigest()}
    put(tmp_path, {"protocol/v2/selection/toxicspans-Qwen3-4B.json": json.dumps({"predictions": made})})
    seen = {"protocol/v2/predictions/toxicspans-Qwen3-4B.json": hashlib.sha256(b"[]").hexdigest()}
    put(tmp_path, {"protocol/v2/count_preview.json": json.dumps({"provenance": {"locked": seen}})})
    with pytest.raises(SystemExit, match=r"count_preview\.json was made from another"):
        lock.write_lock(tmp_path, "v2", names[4:6], "c1")  # a preview of other predictions than these
    seen = dict.fromkeys(seen, hashlib.sha256(b"{}").hexdigest())
    put(tmp_path, {"protocol/v2/count_preview.json": json.dumps({"provenance": {"locked": seen}})})
    assert lock.write_lock(tmp_path, "v2", names[4:6], "c1").exists()  # both made from the file beside them


def test_only_v2_takes_amendments_and_they_change_code_only(tmp_path, capsys):
    lock = load()
    v2 = {"protocol/v2/PROTOCOL.md": "v2\n", "protocol/v2/runs.tsv": "r2\ttrain --y\n", "src/evidence/train.py": "1"}
    put(tmp_path, {**v2, "results/v2/runs/r2/config.json": json.dumps({"code": "c9"}), "results/v2/runs/r2/done": ""})
    lock.write_lock(tmp_path, "v2", list(v2), "c2")
    assert lock.main([], tmp_path) == 1 and "results/v2/runs/r2 was made by other code" in capsys.readouterr().out
    put(tmp_path, {"protocol/v2/codes.tsv": "c9\t2027-01-02\tamendment 1\n"})
    assert lock.main([], tmp_path) == 0  # an id that a v2 amendment allows
    changed = "r2\ttrain --z\n"
    line = f"protocol/v2/runs.tsv\t{lock.digest('protocol/v2/runs.tsv', changed.encode())}\t2027-01-02\tamendment 2\n"
    put(tmp_path, {"protocol/v2/runs.tsv": changed, "protocol/v2/amended.tsv": line})
    assert lock.main([], tmp_path) == 1
    out = capsys.readouterr().out
    assert "protocol/v2/amended.tsv names protocol/v2/runs.tsv: an amendment changes code (src/evidence/) only" in out
    assert "runs.tsv has changed since the v2 lock" in out  # and the change stands refused
    put(tmp_path, {"protocol/v2/runs.tsv": v2["protocol/v2/runs.tsv"], "protocol/v2/amended.tsv": "# none\n"})
    assert lock.main([], tmp_path) == 0
    put(tmp_path, {"protocol/v2/count_preview.json": "{}"})  # a preview made after the lock
    assert lock.main([], tmp_path) == 1 and "count_preview.json is not named by the v2 lock" in capsys.readouterr().out
    (tmp_path / "protocol/v2/count_preview.json").unlink()
    put(tmp_path, {"protocol/v2/selection/s.json": json.dumps({"predictions": {"file": "s.json", "sha256": "0"}})})
    assert lock.main([], tmp_path) == 1
    out = capsys.readouterr().out
    assert "selection/s.json is not named by the v2 lock" in out
    assert "selection/s.json was made from another protocol/v2/predictions/s.json" in out


def v3_runs():
    spec = importlib.util.spec_from_file_location("v3_runs", ROOT / "scripts" / "v3_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v3_s_lock_names_its_predictions_made_by_the_locked_code_and_the_runs_filled_from_them(tmp_path, capsys):
    lock = load()
    code = {f"src/evidence/{f}": "code" for f in lock.ANALYSIS}
    script = (ROOT / "scripts" / "v3_runs.py").read_text()
    put(tmp_path, {"protocol/v3/PROTOCOL.md": "v3\n", **code, "scripts/v3_runs.py": script})
    sha = hashlib.sha256(b"code").hexdigest()
    prov = {"code": "c3", "analysis": dict.fromkeys(lock.ANALYSIS, sha)}
    made = {
        "a": {"provenance": prov, "L": 24, "levels": [1, 4, 16, 64], "k_match": 2},
        "c": {"provenance": prov, "levels": {"R1": 20, "R2": 42}},
        "d": {"provenance": prov, "share": 0.35},
    }
    put(tmp_path, {f"protocol/v3/predictions/family_{f}.json": json.dumps(v) for f, v in made.items()})
    put(
        tmp_path,
        {
            "protocol/v3/predictions/sgd_rate.json": json.dumps(
                {"provenance": prov, "rate": 0.8, "clip": 0.05, "clip_rate": 1.6}
            )
        },
    )
    assert v3_runs().resolved_text(tmp_path / "protocol" / "v3") is None  # noise_scale.json is needed too
    put(tmp_path, {"protocol/v3/predictions/noise_scale.json": json.dumps({"provenance": prov, "b": 100.0})})
    runs = v3_runs().resolved_text(tmp_path / "protocol" / "v3")
    second = {  # the second setting's predictions (round 9): HateXplain's L and levels
        "family_a": {"provenance": prov, "L": 32, "levels": [1, 4, 16, 64], "k_match": 4},
        "sgd_rate": {"provenance": prov, "rate": 0.4},
        "noise_scale": {"provenance": prov, "b": 80.0},
    }
    put(tmp_path, {f"protocol/v3/predictions/hatexplain/{f}.json": json.dumps(v) for f, v in second.items()})
    runs_hx = v3_runs().resolved_text(tmp_path / "protocol" / "v3", second=True)
    assert runs_hx.count("\n") == 33 and "--task hatexplain" in runs_hx and "--top-words 32" in runs_hx
    put(tmp_path, {"protocol/v3/runs_hatexplain.tsv": runs_hx})
    llama = second | {"family_a": {"provenance": prov, "L": 24, "levels": [1, 4, 16, 64], "k_match": 2}}  # round 10
    put(tmp_path, {f"protocol/v3/predictions/llama/{f}.json": json.dumps(v) for f, v in llama.items()})
    runs_ll = v3_runs().resolved_text(tmp_path / "protocol" / "v3", second="llama")
    assert "--model Llama-3.1-8B-Instruct --task toxicspans" in runs_ll and "v3ll_b_sgd_m_s3" in runs_ll
    put(tmp_path, {"protocol/v3/runs_llama.tsv": runs_ll})
    assert "v3_c_" not in runs and "v3_b_n1024_s3" in runs and "--top-k 16" in runs and "{" not in runs
    assert "--optimizer sgd --clip 0 --seed 1 --steps 450 --lr 0.8 " in runs
    put(tmp_path, {"protocol/v3/runs.tsv": runs.replace(" --optimizer sgd", "")})  # edited by hand: SGD made AdamW
    names = lock.to_lock("v3", tmp_path)
    lists = ["runs.tsv", "runs_hatexplain.tsv", "runs_llama.tsv"]
    assert names[:4] == ["protocol/v3/PROTOCOL.md", *(f"protocol/v3/{n}" for n in lists)]
    assert names[4:15] == [
        *(f"protocol/v3/predictions/family_{f}.json" for f in "acd"),
        *(
            f"protocol/v3/predictions/{s}/{f}.json"
            for s in ("hatexplain", "llama")
            for f in ("family_a", "noise_scale", "sgd_rate")
        ),
        "protocol/v3/predictions/noise_scale.json",
        "protocol/v3/predictions/sgd_rate.json",
    ]
    assert {f"src/evidence/{f}" for f in ("clock.py", "regime.py", "tally.py", "train.py")} <= set(names)
    assert names[-1] == "scripts/v3_runs.py"
    put(tmp_path, {f: "code" for f in names[15:-1] if f not in code})
    with pytest.raises(SystemExit, match=r"runs\.tsv is not the template filled from the predictions"):
        lock.write_lock(tmp_path, "v3", names, "c3")
    put(tmp_path, {"protocol/v3/runs.tsv": runs})
    with pytest.raises(SystemExit, match=r"family_a\.json was not made by the code being locked"):
        lock.write_lock(tmp_path, "v3", names, "c4")  # another code id than the predictions record
    lock.write_lock(tmp_path, "v3", names, "c3")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v3")
    assert lock.main([], tmp_path) == 0 and "177 runs on the list" in capsys.readouterr().out
    put(tmp_path, {"protocol/v3/predictions/family_a.json": json.dumps(dict(made["a"], levels=[1, 2, 8, 64]))})
    assert lock.main([], tmp_path) == 1 and "family_a.json has changed since the v3 lock" in capsys.readouterr().out
    put(tmp_path, {"protocol/v3/predictions/family_a.json": json.dumps(made["a"])})
    put(tmp_path, {"protocol/v3/predictions/family_b.json": "{}"})
    assert lock.main([], tmp_path) == 1 and "family_b.json is not named by the v3 lock" in capsys.readouterr().out
    (tmp_path / "protocol/v3/predictions/family_b.json").unlink()
    put(tmp_path, {"src/evidence/tally.py": "changed"})
    assert lock.main([], tmp_path) == 1 and "tally.py has changed since the v3 lock" in capsys.readouterr().out
