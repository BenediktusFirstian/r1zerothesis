"""The five reward components and three reward configurations (thesis section 2.3).

A reimplementation from the text of the thesis. Pure Python, so the toy experiment and the
full-scale script share it. Where the thesis is silent, the choice made here is noted.
"""

import math
import re
from fractions import Fraction

# Component weights: eq 2.4 (default), eq 2.5 (cosine), eq 2.8 (complete).
CONFIGS: dict[str, dict[str, float]] = {
    "default": {"accuracy": 0.8, "format": 0.2},
    "cosine": {"accuracy": 0.8, "format": 0.05, "cosine": 0.1, "repetition": 0.05},
    "complete": {"accuracy": 0.7, "format": 0.05, "cosine": 0.1, "repetition": 0.05, "reasoning": 0.1},
}

# The thesis names "Step 1:", "First," and "Next," as examples (sec 2.5.2). The full list comes from
# the earlier public repository BenediktusFirstian/R1zeroTest.
STEP_MARKERS = re.compile(r"Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,", re.MULTILINE)

_TAGS = ("<think>", "</think>", "<answer>", "</answer>")
_FORMAT = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)
_ANSWER = re.compile(r"<answer>((?:(?!<answer>).)*?)</answer>", re.DOTALL)
_NUMBER = re.compile(  # optional $ and %, thousands commas, a final full stop
    r"(-?)\s*\$?\s*((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)\s*%?\s*\.?"
)


def extract_answer(text: str) -> str | None:
    """Content of the last complete <answer> pair, stripped; None if there is none."""
    found = _ANSWER.findall(text)
    return found[-1].strip() if found else None


def _to_number(text: str) -> Fraction | None:
    """Parse a string that is one number and nothing else, e.g. "1,000", "$42.0" or "- 3"."""
    match = _NUMBER.fullmatch(text.strip())
    if match is None:
        return None
    sign, digits = match.groups()
    return Fraction(sign + digits.replace(",", ""))


def accuracy(text: str, gold: str) -> float:
    """1.0 if the tagged answer equals gold as a number, else 0.0 (sec 2.3.1).

    The system prompt asks for the number ONLY, so extra words inside the tag count as wrong.
    """
    target = _to_number(gold)
    if target is None:
        raise ValueError(f"gold answer is not a number: {gold!r}")
    answer = extract_answer(text)
    return float(answer is not None and _to_number(answer) == target)


def format_ok(text: str) -> float:
    """1.0 for exactly one <think> block then one <answer> block and nothing else (sec 2.3.1)."""
    one_of_each = all(text.count(tag) == 1 for tag in _TAGS)
    return float(one_of_each and _FORMAT.fullmatch(text.strip()) is not None)


def cosine(correct: bool, length: int, max_len: int = 500) -> float:
    """Length-scaled reward, eq 2.6 with a misprint corrected, and p = min(length / max_len, 1).

    Correct answers fall from 1.0 (short) to 0.8 (at the cap); wrong ones rise from -0.9 to -0.1.
    The thesis prints the correct branch as 0.8 + 1/2 (1 - cos(pi p)), which rises to 1.8.
    That is a typo; the form used here matches the earlier public repository BenediktusFirstian/R1zeroTest.
    The wrong branch is as printed.
    """
    p = min(length / max_len, 1.0)
    if correct:
        return 0.8 + 0.1 * (1 + math.cos(math.pi * p))
    return -0.1 - 0.4 * (1 + math.cos(math.pi * p))


def repetition(text: str, n: int = 3) -> float:
    """Unique n-grams / total n-grams over lower-cased words, eq 2.7. 1.0 if under n words."""
    words = text.lower().split()
    ngrams = list(zip(*(words[i:] for i in range(n))))
    return len(set(ngrams)) / len(ngrams) if ngrams else 1.0


def reasoning(text: str) -> float:
    """min(1, step markers / 3), eq 2.9. Repeats of the same marker all count."""
    return min(1.0, len(STEP_MARKERS.findall(text)) / 3)


def score(text: str, gold: str, config: str, max_len: int = 500, length: int | None = None) -> dict[str, float]:
    """Every raw component plus the weighted "total" for one configuration.

    Format gating (sec 2.3.1): if the format fails, the total is 0. The components are still
    reported ungated, for logging. `length` defaults to the word count; pass tokens if known.
    """
    weights = CONFIGS[config]
    correct = accuracy(text, gold)
    parts = {
        "accuracy": correct,
        "format": format_ok(text),
        "cosine": cosine(correct == 1.0, len(text.split()) if length is None else length, max_len),
        "repetition": repetition(text),
        "reasoning": reasoning(text),
    }
    total = sum(w * parts[name] for name, w in weights.items()) if parts["format"] else 0.0
    return {**parts, "total": total}
