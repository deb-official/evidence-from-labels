"""What the model is asked, and how its reply is read."""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidence.data import descriptions
from evidence.items import Item

SYSTEM = (
    "You check diagnosis codes against clinical notes. Read the case, written in Spanish, and the proposed ICD-10 "
    "code. Say whether the case supports the code. If it does, quote the words of the case that show it, exactly as "
    "they are written."
)
FORMAT = 'Answer in two lines:\nVerdict: yes or no\nEvidence: "a quote" | "another quote" (only if yes)'
STARTED = "Verdict: yes\nEvidence:"  # how a reply that says yes begins; written for the model to score its quotes alone

VERDICT = re.compile(r"verdict\s*:\s*\**\s*(yes|no|s[ií])\b", re.IGNORECASE)
EVIDENCE = re.compile(r"evidence\s*:", re.IGNORECASE)
QUOTE = re.compile(r"[\"“”«»]([^\"“”«»\n]+)[\"“”«»]")


def messages(item: Item) -> list[dict[str, str]]:
    spanish, english = descriptions()[item.code]
    code = f"{item.code}: {spanish}" + (f" ({english})" if english else "")
    user = f"Case:\n{item.note.text.strip()}\n\nProposed code: {code}\n\n{FORMAT}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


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
