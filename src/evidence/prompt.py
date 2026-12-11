"""What the model is asked, and how its reply is read.

The system prompt, what the user message calls a note and a label, and how a label is shown are the task's (tasks/).
The user message's layout, the reply's format and how it is read are the same for every task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidence import tasks
from evidence.items import Item

FORMAT = 'Answer in two lines:\nVerdict: yes or no\nEvidence: "a quote" | "another quote" (only if yes)'
STARTED = "Verdict: yes\nEvidence:"  # how a reply that says yes begins; written for the model to score its quotes alone

VERDICT = re.compile(r"verdict\s*:\s*\**\s*(yes|no|s[ií])\b", re.IGNORECASE)
EVIDENCE = re.compile(r"evidence\s*:", re.IGNORECASE)
QUOTE = re.compile(r"[\"“”«»]([^\"“”«»\n]+)[\"“”«»]")


def messages(item: Item) -> list[dict[str, str]]:
    task = tasks.get(item.task)
    proposed = f"Proposed {task.NOUN}: {task.shown(item.label)}"
    user = f"{task.DOCUMENT}:\n{item.note.text.strip()}\n\n{proposed}\n\n{FORMAT}"
    return [{"role": "system", "content": task.SYSTEM}, {"role": "user", "content": user}]


@dataclass(frozen=True)
class Reply:
    verdict: bool | None  # None: no verdict line
    quotes: tuple[str, ...]


def parse(text: str) -> Reply:
    """The first verdict, and the quotes after the first `Evidence:`."""
    found = VERDICT.search(text)
    verdict = None if found is None else found.group(1).lower() != "no"
    after = EVIDENCE.search(text)
    quotes = () if after is None else tuple(q.strip() for q in QUOTE.findall(text[after.end() :]) if q.strip())
    return Reply(verdict, quotes)
