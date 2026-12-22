import random

from minithesis.pretrain import write_response
from minithesis.task import Tokenizer, sample_problems, test_problems, train_problems


def test_train_and_test_share_no_arithmetic():
    train = {(p.start, p.steps) for p in train_problems() + sample_problems(5000, seed=9)}
    test = {(p.start, p.steps) for p in test_problems()}
    assert not train & test


def test_splits_are_fixed_and_seeded():
    assert train_problems() == train_problems()
    assert sample_problems(20, seed=1) != sample_problems(20, seed=2)


def test_gold_follows_from_the_steps():
    for p in sample_problems(500, seed=3):
        value = p.start
        for op, operand in p.steps:
            value = {"+": value + operand, "-": value - operand, "*": value * operand}[op]
        assert p.gold == str(value) and 0 <= value <= 99


def test_everything_the_corpus_says_is_in_the_vocabulary():
    tokenizer, rng = Tokenizer(), random.Random(0)
    for p in sample_problems(2000, seed=4):
        for text in (p.prompt, write_response(p, rng)):
            assert tokenizer.decode(tokenizer.encode(text)) == text


def test_decode_stops_at_the_end_token():
    t = Tokenizer()
    assert t.decode([t.bos] + t.encode("The answer") + [t.eos] + t.encode("is")) == "The answer"
