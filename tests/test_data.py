from evidence.tasks import codiesp


def test_load(corpus):
    notes = {n.id: n for n in codiesp.load("train")}
    assert list(notes) == ["S1", "S2", "S3", "S4"]
    s1 = notes["S1"]
    assert s1.labels == {"J18.9", "R50.9"}  # upper case, as in the code list
    ((piece,),) = s1.evidence["J18.9"]
    assert s1.text[slice(*piece)] == "Neumonía"
    (one, two) = notes["S3"].evidence["J45.909"]  # two mentions, the second in two pieces
    assert [notes["S3"].text[slice(*p)] for p in two] == ["tos", "Asma"] and len(one) == 1


def test_descriptions(corpus):
    d = codiesp.descriptions()
    assert d["R50.9"] == ("Fiebre, no especificada", "Fever, unspecified")
    assert d["S52.509A"] == ("Fractura de radio", "")


def test_trim():
    text = "  fiebre \n"
    assert codiesp.trim(text, 0, len(text)) == (2, 8)
    assert codiesp.trim(text, 0, 2) == (2, 2)  # nothing left


def test_needed():
    assert codiesp.needed("codiesp-D_codes.tsv") and not codiesp.needed("codiesp-P_codes.tsv")
    assert codiesp.needed("final_dataset_v4_to_publish/dev/devD.tsv")
    assert codiesp.needed("final_dataset_v4_to_publish/test/text_files/S0001.txt")
    assert not codiesp.needed("final_dataset_v4_to_publish/background/text_files/S0001.txt")
    assert not codiesp.needed("final_dataset_v4_to_publish/train/text_files_en/S0001.txt")
