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


def test_v3_s_lock_names_its_predictions_and_the_code_that_judges(tmp_path, capsys):
    lock = load()
    put(tmp_path, {"protocol/v3/PROTOCOL.md": "v3\n", "protocol/v3/runs.tsv": "a1\ttrain --top-k 1\n"})
    put(tmp_path, {"protocol/v3/predictions/family_a.json": "{}", "protocol/v3/predictions/family_c.json": "{}"})
    names = lock.to_lock("v3", tmp_path)
    assert names[:2] == ["protocol/v3/PROTOCOL.md", "protocol/v3/runs.tsv"]
    assert names[2:4] == [f"protocol/v3/predictions/family_{f}.json" for f in "ac"]
    assert {f"src/evidence/{f}" for f in ("clock.py", "regime.py", "tally.py", "train.py")} <= set(names)
    put(tmp_path, dict.fromkeys(names[4:], "code"))
    lock.write_lock(tmp_path, "v3", names, "c3")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v3")
    assert lock.main([], tmp_path) == 0 and "v3 lock of" in capsys.readouterr().out
    put(tmp_path, {"protocol/v3/predictions/family_b.json": "{}"})
    assert (
        lock.main([], tmp_path) == 1 and "family_b.json was not made by the v3 lock's code" in capsys.readouterr().out
    )
    (tmp_path / "protocol/v3/predictions/family_b.json").unlink()
    put(tmp_path, {"src/evidence/tally.py": "changed"})
    assert lock.main([], tmp_path) == 1 and "tally.py has changed since the v3 lock" in capsys.readouterr().out


def test_v3_s_predictions_come_after_the_lock_from_its_code_and_fill_the_run_list(tmp_path, capsys):
    lock = load()
    template = (ROOT / "protocol" / "v3" / "runs.tsv").read_text()
    put(tmp_path, {"protocol/v3/PROTOCOL.md": "v3\n", "protocol/v3/runs.tsv": template})
    names = lock.to_lock("v3", tmp_path)
    put(tmp_path, dict.fromkeys(names[2:], "code"))
    lock.write_lock(tmp_path, "v3", names, "c3")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "v3")
    assert lock.main([], tmp_path) == 0 and ", 0 runs on the list" in capsys.readouterr().out
    sha = hashlib.sha256(b"code").hexdigest()
    prov = {"code": "c3", "analysis": {"clock.py": sha, "regime.py": sha, "tally.py": sha}}
    made = {
        "a": {"provenance": prov, "L": 24, "levels": [1, 4, 16, 64]},
        "c": {"provenance": prov, "levels": {"R1": 20, "R2": 42}},
        "d": {"provenance": prov, "share": 0.35},
    }
    put(tmp_path, {f"protocol/v3/predictions/family_{f}.json": json.dumps(v) for f, v in made.items()})
    assert lock.main([], tmp_path) == 1 and "runs_resolved.tsv is not runs.tsv filled" in capsys.readouterr().out
    want = lock.resolved(tmp_path, "protocol/v3")
    put(tmp_path, {"protocol/v3/runs_resolved.tsv": want})
    assert lock.main([], tmp_path) == 0 and ", 62 runs on the list" in capsys.readouterr().out
    (tmp_path / "results/v3/runs").mkdir(parents=True)
    assert lock.main([], tmp_path) == 1 and "results/v3/runs/v3_v_s1 is missing" in capsys.readouterr().out
    assert "v3_c_s1_s1" not in want and "v3_c_r2_s1" in want and "--top-k 16" in want and "trap:{S1}" not in want
    other = dict(made["d"], provenance={**prov, "code": "c4"})
    put(tmp_path, {"protocol/v3/predictions/family_d.json": json.dumps(other)})
    assert "family_d.json was not made by the v3 lock's code" in (lock.main([], tmp_path), capsys.readouterr().out)[1]


def test_v3_s_run_list_is_what_its_script_writes():
    spec = importlib.util.spec_from_file_location("v3_runs", ROOT / "scripts" / "v3_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "protocol" / "v3" / "runs.tsv").read_text() == module.template()
