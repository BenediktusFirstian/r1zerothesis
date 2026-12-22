import pytest

from minithesis.rewards import (
    CONFIGS, accuracy, cosine, extract_answer, format_ok, reasoning, repetition, score,
)

GOOD = "<think> First, 12 + 5 = 17 . Next, 17 - 3 = 14 . </think> <answer> 14 </answer>"


def wrap(answer: str) -> str:
    return f"<think>x</think><answer>{answer}</answer>"


def test_extract_answer():
    assert extract_answer(GOOD) == "14"
    assert extract_answer("no tags 14") is None
    assert extract_answer("<answer> 14") is None
    assert extract_answer("<answer></answer>") == ""
    assert extract_answer("<answer>1</answer> <answer>2</answer>") == "2"  # last one wins
    assert extract_answer("<answer> <answer> 5 </answer>") == "5"


@pytest.mark.parametrize("answer, gold", [
    ("1,000", "1000"), ("1000", "1,000"), ("42.0", "42"), ("42", "42.0"), ("42.", "42"), (" 42 ", "42"),
    ("$42", "42"), ("50%", "50"), ("-3", "-3"), ("- 3", "-3"), ("-$3", "-3"), ("$1,234,567.50", "1234567.5"),
    (".5", "0.5"), ("007", "7"), ("42", " 42 "),
])
def test_accuracy_equal_numbers(answer, gold):
    assert accuracy(wrap(answer), gold) == 1.0


@pytest.mark.parametrize("answer", ["", "41", "-42", "42 apples", "x = 42", "4 2", "4,2", "42 42", "42.01", ".", "1/2"])
def test_accuracy_wrong(answer):
    assert accuracy(wrap(answer), "42") == 0.0


def test_accuracy_needs_answer_tag_but_not_format():
    assert accuracy("the answer is 42", "42") == 0.0
    assert accuracy("junk <answer>42</answer> junk", "42") == 1.0
    assert accuracy("<answer>42</answer><answer>41</answer>", "42") == 0.0


def test_bad_gold_raises():
    with pytest.raises(ValueError):
        accuracy(GOOD, "fourteen")


@pytest.mark.parametrize("text, expected", [
    (GOOD, 1.0),
    ("\n" + GOOD + "\n", 1.0),
    ("<think>a\nb</think>\n\n<answer>1</answer>", 1.0),
    ("<think></think><answer></answer>", 1.0),
    ("", 0.0),
    ("<answer>1</answer>", 0.0),
    ("<think>a</think>", 0.0),
    ("<answer>1</answer><think>a</think>", 0.0),
    ("Sure. " + GOOD, 0.0),
    (GOOD + " Done.", 0.0),
    ("<think>a</think> so <answer>1</answer>", 0.0),
    (GOOD + " <answer> 15 </answer>", 0.0),
    ("<think>a <answer>1</answer>", 0.0),
    ("<think>a <think>b</think><answer>1</answer>", 0.0),
])
def test_format(text, expected):
    assert format_ok(text) == expected


def test_cosine_matches_eq_2_6():
    # p = 0, 0.5, 1, and past the cap
    assert [cosine(True, n) for n in (0, 250, 500, 5000)] == pytest.approx([1.0, 0.9, 0.8, 0.8])
    assert [cosine(False, n) for n in (0, 250, 500, 5000)] == pytest.approx([-0.9, -0.5, -0.1, -0.1])
    assert cosine(True, 30, max_len=60) == pytest.approx(0.9)


def test_cosine_favours_short_correct_and_long_wrong_answers():
    lengths = range(0, 501, 50)
    right, wrong = [cosine(True, n) for n in lengths], [cosine(False, n) for n in lengths]
    assert right == sorted(right, reverse=True) and right[0] > right[-1]
    assert wrong == sorted(wrong) and wrong[0] < wrong[-1]


def test_repetition():
    assert repetition("a b c d") == 1.0
    assert repetition("a a a a a") == pytest.approx(1 / 3)
    assert repetition("A b c a B c") == pytest.approx(3 / 4)  # case-insensitive
    assert repetition("a b") == repetition("") == 1.0


def test_reasoning():
    assert reasoning("nothing") == 0.0
    assert reasoning(GOOD) == pytest.approx(2 / 3)
    assert reasoning("Step 1: a\nStep 2: b\nStep 3: c\nStep 4: d") == 1.0
    assert reasoning("1. a\n2. b") == pytest.approx(2 / 3)
    assert reasoning("first, next") == 0.0  # case-sensitive, as in the older code


@pytest.mark.parametrize("config", CONFIGS)
def test_weights_sum_to_one(config):
    assert sum(CONFIGS[config].values()) == pytest.approx(1.0)


def test_score_totals():
    n = len(GOOD.split())
    c = cosine(True, n)
    assert score(GOOD, "14", "default")["total"] == pytest.approx(1.0)
    assert score(GOOD, "14", "cosine")["total"] == pytest.approx(0.8 + 0.05 + 0.1 * c + 0.05)
    assert score(GOOD, "14", "complete")["total"] == pytest.approx(0.7 + 0.05 + 0.1 * c + 0.05 + 0.1 * 2 / 3)
    assert score(GOOD, "15", "default")["total"] == pytest.approx(0.2)
    assert score(GOOD, "14", "cosine", length=500)["cosine"] == pytest.approx(0.8)
    assert set(score(GOOD, "14", "default")) == {"accuracy", "format", "cosine", "repetition", "reasoning", "total"}


@pytest.mark.parametrize("config", CONFIGS)
def test_format_gate_zeroes_total_only(config):
    parts = score("First, <answer> 14 </answer>", "14", config)
    assert parts["total"] == 0.0
    assert parts["accuracy"] == 1.0 and parts["format"] == 0.0


def test_gate_can_beat_a_formatted_answer():
    """A well-formatted, short, repetitive wrong answer scores below the gate's 0 (from eq 2.5-2.7)."""
    text = "<think> " + "a " * 40 + "</think> <answer> 1 </answer>"
    assert score(text, "2", "cosine")["total"] < 0 < score(text, "2", "default")["total"]


def test_unknown_config():
    with pytest.raises(KeyError):
        score(GOOD, "14", "nope")
