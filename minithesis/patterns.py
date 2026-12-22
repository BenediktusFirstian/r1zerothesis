"""Keyword detection of reasoning patterns (thesis sections 2.5.2 and 2.5.3).

The thesis gives example phrases, not its full keyword lists, so these regexes are a
reconstruction. Like any keyword match they misfire (e.g. "a check for $50").
"""

import re

from .rewards import STEP_MARKERS, accuracy

# The same markers the reasoning reward pays for, so usage measures what is being rewarded.
STEP = STEP_MARKERS
# "verify", "check", "re-evaluate" and recalculation.
VERIFY = re.compile(
    r"\b(?:verif(?:y|ies|ied|ying|ication)|(?:re-?)?check(?:s|ed|ing)?"
    r"|re-?evaluat(?:e|es|ed|ing)|re-?calculat(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
# "Let me try again", "Actually, that's incorrect" and close variants.
CORRECT = re.compile(
    r"\btry again\b|\bmade (?:a mistake|an error)\b"
    r"|\b(?:that|this|it)(?:\s*['\u2019]\s*s| is| was) (?:incorrect|wrong|not (?:right|correct))\b",
    re.IGNORECASE,
)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER = re.compile(r"<answer>.*?</answer>", re.DOTALL)

PATTERNS = {"think_tag": _THINK, "answer_tag": _ANSWER, "step": STEP, "verify": VERIFY, "correct": CORRECT}


def detect(text: str) -> dict[str, bool]:
    """Which patterns occur at least once. Tags need an opening and a closing half."""
    return {name: regex.search(text) is not None for name, regex in PATTERNS.items()}


def summarise(texts: list[str], golds: list[str]) -> dict:
    """Accuracy, mean word count, usage rate per pattern and accuracy given each pattern.

    Returns {"accuracy", "mean_words", "usage": {pattern: rate},
    "accuracy_given": {pattern: accuracy, or None if the pattern never occurs}}.
    Accuracy is not format-gated: it needs only a correct <answer> tag.
    """
    if not texts or len(texts) != len(golds):
        raise ValueError("texts and golds must be non-empty and of equal length")
    correct = [accuracy(t, g) for t, g in zip(texts, golds)]
    found = [detect(t) for t in texts]
    usage, given = {}, {}
    for name in PATTERNS:
        hits = [c for c, f in zip(correct, found) if f[name]]
        usage[name] = len(hits) / len(texts)
        given[name] = sum(hits) / len(hits) if hits else None
    return {
        "accuracy": sum(correct) / len(texts),
        "mean_words": sum(len(t.split()) for t in texts) / len(texts),
        "usage": usage,
        "accuracy_given": given,
    }
