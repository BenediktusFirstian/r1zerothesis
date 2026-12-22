from minithesis import thesis_numbers as tn


def test_accuracy_matches_figure_3_1():
    assert {k: v.value for k, v in tn.ACCURACY.items()} == {
        "base": 21.5, "default": 48.4, "cosine": 22.8, "complete": 29.9}


def test_every_number_has_a_source():
    tables = [tn.ACCURACY, tn.RESPONSE_LENGTH, *tn.USAGE.values(), *tn.CONDITIONAL_ACCURACY.values()]
    for table in tables:
        for number in table.values():
            assert "section" in number.source or "Figure" in number.source
