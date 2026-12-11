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
    from evidence.tasks.codiesp import load

    note = load("dev")[0]
    system, user = messages(Item(note, "R50.9", True))
    assert system["role"] == "system" and user["role"] == "user"
    assert note.text.strip() in user["content"]
    assert "Proposed code: R50.9: Fiebre, no especificada (Fever, unspecified)" in user["content"]


def test_messages_of_the_other_tasks(hatexplain_data, movies_data):
    from evidence import tasks
    from evidence.items import items
    from evidence.prompt import FORMAT

    post = items("train", task="hatexplain")[0]
    system, user = messages(post)
    assert system["content"] == tasks.get("hatexplain").SYSTEM
    want = f"Post:\n{post.note.text}\n\nProposed label: hateful or offensive\n\n{FORMAT}"
    assert user["content"] == want
    review, other = items("train", task="movies")[:2]
    assert messages(review)[1]["content"].startswith(f"Review:\n{review.note.text}\n\nProposed label: negative: ")
    assert "Proposed label: positive: the reviewer likes the film\n\n" in messages(other)[1]["content"]
    for task in tasks.TASKS.values():  # every system prompt asks whether the text supports the label, for exact quotes
        assert "supports the" in task.SYSTEM and task.SYSTEM.endswith("exactly as they are written.")
