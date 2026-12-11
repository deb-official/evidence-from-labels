from evidence import items as it


def test_items(corpus):
    xs = it.items("train")
    gold = [x for x in xs if x.gold]
    wrong = [x for x in xs if not x.gold]
    assert {(x.note.id, x.label) for x in gold} == {
        ("S1", "J18.9"),
        ("S1", "R50.9"),
        ("S2", "R50.9"),
        ("S3", "J45.909"),
        ("S4", "S52.509A"),
    }
    for x in wrong:
        assert x.label not in x.note.labels
    # a sibling in the same category when there is one; S52.509A has none and no other code of its block exists
    assert {(x.note.id, x.label) for x in wrong} == {
        ("S1", "J18.1"),
        ("S1", "R50.2"),
        ("S2", "R50.2"),
        ("S3", "J45.901"),
    }
    assert it.items("train") is xs  # cached, and the same every time
    assert all(x.mentions for x in gold) and not any(x.mentions for x in wrong)


def test_occurrences():
    text = "Tos seca.\nFiebre  alta y fiebre."
    assert it.occurrences(text, "fiebre") == [(25, 31)]  # case matters
    assert it.occurrences(text, "seca. Fiebre alta") == [(4, 22)]  # any run of white space
    assert it.occurrences(text, "  ") == []
