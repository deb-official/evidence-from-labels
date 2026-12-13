"""Protocol v2's text against the code: its command lines name the run list's slates, the selection files' slates (from
the lock on) are the run list's, and the file ends with the heading under which amendments go, where the lock's digest
of it stops."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol" / "v2" / "PROTOCOL.md"


def v2_runs():
    spec = importlib.util.spec_from_file_location("v2_runs", ROOT / "scripts" / "v2_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setting(key) -> str:
    task, model = key
    return f"{task}-{model}"


def test_the_protocol_s_counted_lists_are_the_run_list_s():
    runs, text = v2_runs(), PROTOCOL.read_text()
    named = dict(re.findall(r"--counted ([\w.-]+)=([\w,]+)", text))
    slates = {setting(k): v for k, v in runs.COUNTED.items()} | {setting(runs.HOTEL[0]): runs.HOTEL[1]}
    assert {s: named.get(s, "").split(",") for s in slates} == slates
    should = setting(runs.SHOULD[0])
    assert f"--setting {should}" in text
    unnamed = re.findall(r"--counted ([\w,]+) --out results/v2/codiesp_llama\.json", " ".join(text.split()))
    assert unnamed == [",".join(runs.SHOULD[1])]  # CodiEsp with Llama's pass-fail record
    calls = re.findall(r"--setting " + re.escape(should) + r".*?--rewards ([\w,]+)", " ".join(text.split()))
    assert calls == [",".join(runs.SHOULD[1])]
    assert re.findall(r"--L (\d+) --rewards " + re.escape(",".join(runs.SHOULD[1])), " ".join(text.split())) == [
        str(runs.L[runs.SHOULD[0][0]])
    ]


def test_the_selection_files_slates_are_the_run_list_s():
    runs = v2_runs()
    folder = ROOT / "protocol" / "v2" / "selection"
    if not any(folder.glob("*.json")):
        pytest.skip("no selection files before the lock")
    for key, slate in runs.COUNTED.items():
        got = json.loads((folder / f"{setting(key)}.json").read_text())
        assert set(got["slate"]) == set(slate), setting(key)  # the order of a slate carries no meaning
        assert got["L"] == runs.L[key[0]]


def test_the_protocol_ends_with_the_heading_for_amendments():
    text = PROTOCOL.read_text()
    assert text.count("\n## Changes after the lock\n") == 1  # scripts/ci/check_lock.py's digest stops there
    assert text.index("\n## Changes after the lock\n") > text.index("\n## 11. Order of work and dates\n")
