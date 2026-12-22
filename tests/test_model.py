import pytest
import torch

from minithesis.model import TinyLM, pad_prompts, respond, response_logprobs, sample, top_p_filter
from minithesis.task import Tokenizer, sample_problems


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    tokenizer = Tokenizer()
    model = TinyLM(len(tokenizer), dim=32, layers=2)
    with torch.no_grad():
        model.token.weight[tokenizer.eos] *= 6  # makes some responses end early, so padding is exercised
    prompts = pad_prompts(tokenizer, [p.prompt for p in sample_problems(32, seed=0)])
    return model, tokenizer, prompts


def test_cached_sampling_matches_full_forward(setup):
    model, tokenizer, prompts = setup
    assert (prompts == tokenizer.pad).any()  # prompts of different length, so left padding is exercised
    ids, logps = sample(model, tokenizer, prompts, torch.Generator().manual_seed(0), max_new=20)
    assert (ids == tokenizer.pad).any()
    torch.testing.assert_close(response_logprobs(model, tokenizer, prompts, ids), logps, atol=1e-4, rtol=1e-4)


def test_left_padding_does_not_change_the_result(setup):
    model, tokenizer, prompts = setup
    row = prompts[(prompts == tokenizer.pad).any(1)][:1]
    bare = row[row != tokenizer.pad][None]
    response = torch.tensor([tokenizer.encode("The answer is 7 .")])
    torch.testing.assert_close(response_logprobs(model, tokenizer, row, response),
                               response_logprobs(model, tokenizer, bare, response), atol=1e-4, rtol=1e-4)


def test_nothing_follows_the_end_token(setup):
    model, tokenizer, prompts = setup
    ids, _ = sample(model, tokenizer, prompts, torch.Generator().manual_seed(1), max_new=20)
    for row in ids.tolist():
        if tokenizer.eos in row:
            assert set(row[row.index(tokenizer.eos) + 1:]) <= {tokenizer.pad}


def test_top_p_keeps_the_smallest_sufficient_set():
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    assert top_p_filter(logits, 0.7).isfinite().tolist() == [[True, True, False, False]]
    assert top_p_filter(logits, 0.9).isfinite().tolist() == [[True, True, True, False]]


def test_respond_is_seeded(setup):
    model, tokenizer, _ = setup
    prompts = [p.prompt for p in sample_problems(3, seed=1)]
    assert respond(model, tokenizer, prompts, seed=0) == respond(model, tokenizer, prompts, seed=0)
