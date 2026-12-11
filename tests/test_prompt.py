import pytest

from evidence.items import Item
from evidence.prompt import Reply, messages, parse


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ('Verdict: yes\nEvidence: "fiebre alta" | "tos"', Reply(True, ("fiebre alta", "tos"))),
        ("Verdict: no", Reply(False, ())),
        ("**Verdict:** Sí\n**Evidence:** “neumonía basal”", Reply(True, ("neumonía basal",))),
        ("verdict: YES\nEvidence: «asma»", Reply(True, ("asma",))),
        ('Verdict: yes\n"not evidence" Evidence: "tos" | " "', Reply(True, ("tos",))),
        ('The answer is "yes".', Reply(None, ())),
        ("Verdict: noted", Reply(None, ())),
    ],
)
def test_parse(text, want):
    assert parse(text) == want


def test_messages(corpus):
    from evidence.data import load

    note = load("dev")[0]
    system, user = messages(Item(note, "R50.9", True))
    assert system["role"] == "system" and user["role"] == "user"
    assert note.text.strip() in user["content"]
    assert "Proposed code: R50.9: Fiebre, no especificada (Fever, unspecified)" in user["content"]
