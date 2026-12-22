"""Synthetic word problems and a closed-vocabulary tokenizer: the toy's stand-in for GSM8K (thesis sec 2.1).

A problem is a start quantity followed by one to three operations, told as a tiny story. Whole numbers are single
tokens, so a very small transformer can learn the arithmetic.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

MAX_NUMBER = 99
TRAIN_SIZE = 1000  # the thesis trains on 1000 GSM8K questions (sec 2.1, stage 3)
TEST_SIZE = 500    # the thesis tests on about 1300; fewer here to save time

NAMES = "Tom Anna Ben Lisa Omar Mia".split()
ITEMS = "apples books coins pens cards eggs".split()
GAINS = "buys finds gets".split()
LOSSES = "loses sells drops".split()

# Every word a prompt or a response can contain. Punctuation that a reward regex needs is glued on ("First,", "1:").
WORDS = (
    NAMES + ITEMS + GAINS + LOSSES
    + "has bags with each more How many now ? .".split()
    + "+ - * =".split()
    + "<think> </think> <answer> </answer>".split()
    + "Step 1: 2: 3: 4: First, Second, Next, Then Finally,".split()
    + "Let me check verify again: try again, Actually, that's incorrect The answer is So".split()
    + "Hmm, think about this Okay, we need to count the".split()
)
SPECIALS = ["<pad>", "<bos>", "<eos>"]


class Tokenizer:
    """Word-level tokenizer; decode() joins with spaces, so token count equals word count."""

    def __init__(self) -> None:
        self.vocab = SPECIALS + list(dict.fromkeys(WORDS)) + [str(i) for i in range(MAX_NUMBER + 1)]
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.pad, self.bos, self.eos = 0, 1, 2

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.index[word] for word in text.split()]

    def decode(self, ids: list[int]) -> str:
        """Text up to the end token, without special tokens."""
        words = []
        for i in ids:
            if i == self.eos:
                break
            if i >= len(SPECIALS):
                words.append(self.vocab[i])
        return " ".join(words)


@dataclass(frozen=True)
class Problem:
    prompt: str
    gold: str
    start: int = 0
    steps: tuple[tuple[str, int], ...] = ()  # (operator, operand), applied left to right


def apply(value: int, op: str, operand: int) -> int:
    return {"+": value + operand, "-": value - operand, "*": value * operand}[op]


def is_test(start: int, steps: tuple[tuple[str, int], ...]) -> bool:
    """Split on the arithmetic itself, so a test problem never appears in training under another name or item."""
    return zlib.crc32(repr((start, steps)).encode()) % 5 == 0


def _draw(rng: random.Random) -> Problem:
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    steps: list[tuple[str, int]] = []
    if rng.random() < 0.25:
        start, per_bag = rng.randint(2, 5), rng.randint(2, 5)
        steps.append(("*", per_bag))
        value = start * per_bag
        story = [f"{name} has {start} bags with {per_bag} {item} each ."]
    else:
        start = value = rng.randint(3, 20)
        story = [f"{name} has {start} {item} ."]
    for _ in range(rng.randint(1, 2) if steps else rng.randint(2, 3)):
        operand = rng.randint(2, 9)
        op = "-" if value > operand and rng.random() < 0.5 else "+"
        steps.append((op, operand))
        value = apply(value, op, operand)
        story.append(f"{name} {rng.choice(GAINS)} {operand} more ." if op == "+"
                     else f"{name} {rng.choice(LOSSES)} {operand} .")
    story.append(f"How many {item} now ?")
    return Problem(" ".join(story), str(value), start, tuple(steps))


def sample_problems(n: int, seed: int, split: str = "train") -> list[Problem]:
    """n random problems from one side of the split ("train" or "test"); the two sides never overlap."""
    if split not in ("train", "test"):
        raise ValueError(f"unknown split: {split}")
    rng = random.Random(seed)
    problems: list[Problem] = []
    while len(problems) < n:
        problem = _draw(rng)
        if is_test(problem.start, problem.steps) == (split == "test"):
            problems.append(problem)
    return problems


def train_problems() -> list[Problem]:
    """The fixed training set."""
    return sample_problems(TRAIN_SIZE, seed=1, split="train")


def test_problems() -> list[Problem]:
    """The fixed held-out set."""
    return sample_problems(TEST_SIZE, seed=2, split="test")


test_problems.__test__ = False  # not a pytest test, despite the name
