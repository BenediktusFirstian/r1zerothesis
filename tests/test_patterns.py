import pytest

from minithesis.patterns import detect, summarise

GOOD = "<think> First, 12 + 5 = 17 . </think> <answer> 14 </answer>"


def test_tags_need_both_halves():
    assert detect(GOOD) == {"think_tag": True, "answer_tag": True, "step": True, "verify": False, "correct": False}
    assert not any(detect("<think> a <answer> 1").values())


@pytest.mark.parametrize("text", ["Step 1: a", "Next, b", "First, a", "1. a\n2. b"])
def test_step(text):
    assert detect(text)["step"]


@pytest.mark.parametrize("text", ["Let me verify this", "Check: 1 + 1", "re-evaluate", "recalculating", "double-check"])
def test_verify(text):
    assert detect(text)["verify"]


@pytest.mark.parametrize("text", ["Let me try again", "Actually, that's incorrect", "that\u2019s wrong", "I made a mistake"])
def test_correct(text):
    assert detect(text)["correct"]


def test_no_false_hits():
    assert not any(detect("the checkers player tries the first step and is correct").values())


def test_summarise():
    out = summarise([GOOD, "<answer> 3 </answer>", "nothing here", GOOD], ["14", "3", "1", "15"])
    assert out["accuracy"] == 0.5
    assert out["mean_words"] == pytest.approx((12 + 3 + 2 + 12) / 4)
    assert out["usage"] == {"think_tag": 0.5, "answer_tag": 0.75, "step": 0.5, "verify": 0.0, "correct": 0.0}
    assert out["accuracy_given"]["answer_tag"] == pytest.approx(2 / 3)
    assert out["accuracy_given"]["step"] == 0.5
    assert out["accuracy_given"]["verify"] is None


@pytest.mark.parametrize("texts, golds", [([], []), ([GOOD], [])])
def test_summarise_rejects_bad_input(texts, golds):
    with pytest.raises(ValueError):
        summarise(texts, golds)
