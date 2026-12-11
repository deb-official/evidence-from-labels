import re

import huggingface_hub
import pytest

from evidence.models import REVISIONS, resolve


def test_every_model_is_pinned_to_a_commit():
    assert {"Qwen3-4B", "Qwen3-8B", "Llama-3.1-8B-Instruct"} <= REVISIONS.keys()
    for name, (repo, revision) in REVISIONS.items():
        assert repo.endswith("/" + name) and re.fullmatch(r"[0-9a-f]{40}", revision)


def test_resolve(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: asked.append((repo, kw)) or "hub")
    monkeypatch.delenv("EVIDENCE_MODELS", raising=False)
    assert resolve(str(tmp_path)) == str(tmp_path)  # a folder is itself
    assert resolve("Llama-3.1-8B-Instruct") == "hub" and asked[0][0] == "meta-llama/Llama-3.1-8B-Instruct"
    assert asked[0][1]["revision"] == REVISIONS["Llama-3.1-8B-Instruct"][1]
    (tmp_path / "Qwen3-8B").mkdir()
    monkeypatch.setenv("EVIDENCE_MODELS", str(tmp_path))
    assert resolve("Qwen3-8B") == str(tmp_path / "Qwen3-8B")  # the local copy, without the network
    assert resolve("Qwen3-4B") == "hub" and len(asked) == 2  # no copy of this one there
    with pytest.raises(ValueError, match="unknown model"):
        resolve("Llama-2")
