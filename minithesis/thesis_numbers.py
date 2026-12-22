"""Numbers reported in the thesis (Qwen2.5-1.5B on GSM8K), for side-by-side comparison only.

Nothing in the mini experiment reads these values except the plots, which label them as thesis values.
Included: numbers printed in the text or as a bar label, each with its section or figure.
Only a selection is included, and no bar heights without a printed label. All values are percentages unless noted.

The thesis calls its Default configuration "baseline"; the untrained model is the "base model" ("base" here).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ThesisNumber:
    value: float
    source: str
    exact: bool = True  # False: the thesis only says "near" this value
    std: float | None = None


# Pass@1 accuracy, mean of 5 runs. The error bars in Figure 3.1 carry no printed values.
ACCURACY: dict[str, ThesisNumber] = {
    "base": ThesisNumber(21.5, "Figure 3.1"),
    "default": ThesisNumber(48.4, "Figure 3.1, section 4.1"),
    "cosine": ThesisNumber(22.8, "Figure 3.1, section 4.1"),
    "complete": ThesisNumber(29.9, "Figure 3.1, section 4.1"),
}

_NEAR_100 = ThesisNumber(100.0, "section 3.2 ('near 100%')", exact=False)

# Share of outputs that use each pattern: USAGE[pattern][config].
USAGE: dict[str, dict[str, ThesisNumber]] = {
    "think_tag": {"default": _NEAR_100, "cosine": _NEAR_100, "complete": _NEAR_100},
    "answer_tag": {"default": _NEAR_100, "cosine": _NEAR_100, "complete": _NEAR_100},
    "step": {"default": ThesisNumber(64.9, "section 3.2, Figure 3.2 caption"), "complete": _NEAR_100},
    "verify": {},
    "correct": {"complete": ThesisNumber(5.8, "section 3.2")},
}

# Accuracy among the outputs that use a pattern: CONDITIONAL_ACCURACY[pattern][config].
CONDITIONAL_ACCURACY: dict[str, dict[str, ThesisNumber]] = {
    "verify": {"default": ThesisNumber(35.7, "section 3.3")},
    "correct": {"complete": ThesisNumber(51.0, "section 3.3, Figure 3.3 caption")},
}

# Mean response length in tokens (not a percentage), with the printed spread.
RESPONSE_LENGTH: dict[str, ThesisNumber] = {
    "default": ThesisNumber(287, "section 3.4", std=89),
    "cosine": ThesisNumber(412, "section 3.4", std=156),
    "complete": ThesisNumber(385, "section 3.4", std=134),
}
