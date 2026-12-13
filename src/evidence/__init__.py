"""Evidence rewards from labels alone: PLANT's information gain as the reward for quoting evidence, in RL."""

import hashlib
from pathlib import Path

__version__ = "0.2.0"

# the files that decide what a run does
DECIDES = (
    "data.py",
    "evaluate.py",
    "frozen.py",
    "grpo.py",
    "items.py",
    "lm.py",
    "models.py",
    "plant.py",
    "prompt.py",
    "score.py",
    "sft.py",
    "tasks/__init__.py",
    "tasks/codiesp.py",
    "tasks/hatexplain.py",
    "tasks/hotel.py",
    "tasks/movies.py",
    "tasks/toxicspans.py",
    "train.py",
    "untrained.py",
)


def code_id() -> str:
    """A fingerprint of everything in the package that decides what a run does. Every run records it, and the protocol's
    lock names it."""
    here = Path(__file__).parent
    h = hashlib.sha256()
    for name in DECIDES:
        h.update(f"{name}\0".encode() + (here / name).read_bytes() + b"\0")
    return h.hexdigest()[:16]
