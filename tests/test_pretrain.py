import random

from minithesis.patterns import detect
from minithesis.pretrain import pretrain, write_response
from minithesis.rewards import accuracy
from minithesis.task import sample_problems


def test_error_rate_does_not_depend_on_style():
    """Among tagged answers to problems of one length, every reasoning style must be right equally often."""
    rng = random.Random(0)
    problems = [p for p in sample_problems(60000, seed=5) if len(p.steps) == 2]
    rows = [(write_response(p, rng), p.gold) for p in problems]
    rows = [(detect(text), accuracy(text, gold)) for text, gold in rows if "</answer>" in text]
    overall = sum(right for _, right in rows) / len(rows)
    for style in ("think_tag", "step", "verify", "correct"):
        for used in (True, False):
            hits = [right for found, right in rows if found[style] == used]
            assert len(hits) > 300
            assert abs(sum(hits) / len(hits) - overall) < 4 * (0.25 / len(hits)) ** 0.5, (style, used)


def test_no_slips_means_every_answer_is_right():
    rng = random.Random(1)
    for p in sample_problems(500, seed=6):
        text = write_response(p, rng, slip_rate=0.0)
        if "</answer>" in text:
            assert accuracy(text, p.gold) == 1.0


def test_pretrain_runs_and_is_seeded():
    (a, _), (b, _) = (pretrain(seed=3, steps=2, use_cache=False) for _ in range(2))
    assert all((x == y).all() for x, y in zip(a.parameters(), b.parameters()))
