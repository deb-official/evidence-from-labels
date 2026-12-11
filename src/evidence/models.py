"""The models used here, pinned to a revision of their Hugging Face repository.

Set EVIDENCE_MODELS to a folder that holds local copies (one subfolder per name) to run without a network.

Qwen3-8B and Llama-3.1-8B-Instruct are pinned to the revisions that one cluster's local copies were checked against,
file by file (by Git blob id). Both are their repositories' latest revisions on the Hub as of 2026-12-12.
TODO: check the other cluster's local copies against these revisions before running there.

Every prompt is tokenized without the tokenizer's own special tokens (Policy.encode): the chat template writes the
beginning-of-text token itself. So a copy of Llama-3.1-8B-Instruct whose tokenizer.json no longer adds that token
gives the same tokens.
"""

from __future__ import annotations

import os
from pathlib import Path

REVISIONS = {
    "Qwen3-1.7B": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "Qwen3-4B": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "Qwen3-8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "Llama-3.1-8B-Instruct": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
}


def resolve(name: str) -> str:
    """A local folder for the model: the path itself, a copy under EVIDENCE_MODELS, or the pinned revision from the
    Hub."""
    if Path(name).is_dir():
        return name
    if name not in REVISIONS:
        raise ValueError(f"unknown model {name!r}: give a folder or one of {', '.join(REVISIONS)}")
    root = os.environ.get("EVIDENCE_MODELS")
    if root and (Path(root) / name).is_dir():
        return str(Path(root) / name)
    from huggingface_hub import snapshot_download

    repo, revision = REVISIONS[name]
    return snapshot_download(
        repo, revision=revision, allow_patterns=["*.json", "*.jinja", "*.txt", "model*.safetensors"]
    )
