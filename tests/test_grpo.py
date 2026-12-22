import pytest
import torch

from minithesis.grpo import advantages, grpo_loss, kl_estimate, train
from minithesis.model import TinyLM
from minithesis.rewards import CONFIGS
from minithesis.task import Tokenizer


def test_advantages_are_standardised_within_each_group():
    adv = advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0], [5.0, 5.0, 5.0, 5.0], [10.0, 0.0, 0.0, 0.0]]))
    assert adv[0].tolist() == [1.0, -1.0, -1.0, 1.0]
    assert adv[1].tolist() == [0.0] * 4  # nothing to learn from a group with equal rewards
    assert adv[2].mean().abs() < 1e-6 and adv[2].std(unbiased=False) == pytest.approx(1.0)


def test_kl_is_zero_when_equal_and_positive_otherwise():
    logp = torch.tensor([-0.1, -2.0, -5.0])
    assert kl_estimate(logp, logp).abs().max() == 0
    assert (kl_estimate(logp, logp + torch.tensor([0.3, -0.3, 1.0])) > 0).all()


def test_kl_estimate_is_unbiased():
    """Averaged over the policy's own distribution, eq 2.3 is exactly KL(policy || reference)."""
    p, q = torch.tensor([0.7, 0.2, 0.1]), torch.tensor([0.3, 0.3, 0.4])
    assert (p * kl_estimate(p.log(), q.log())).sum() == pytest.approx((p * (p / q).log()).sum().item())


def _gradient(ratio: float, advantage: float) -> float:
    logp = torch.tensor([[ratio]]).log().requires_grad_()
    zero, one = torch.zeros(1, 1), torch.ones(1, 1)
    grpo_loss(logp, zero, zero, torch.tensor([advantage]), one, clip=0.2, kl_weight=0.0)[0].backward()
    return logp.grad.item()


def test_clipping_stops_updates_that_already_went_far_enough():
    assert _gradient(1.5, 1.0) == 0 and _gradient(0.5, -1.0) == 0
    # but never blocks a step back towards the old policy
    assert _gradient(0.5, 1.0) == pytest.approx(-0.5) and _gradient(1.5, -1.0) == pytest.approx(1.5)
    assert _gradient(1.0, 1.0) == pytest.approx(-1.0)


def test_clipped_objective_value():
    zero, one = torch.zeros(1, 1), torch.ones(1, 1)
    loss, _ = grpo_loss(torch.tensor([[1.5]]).log(), zero, zero, torch.tensor([2.0]), one, clip=0.2, kl_weight=0.0)
    assert loss.item() == pytest.approx(-2.4)


def test_padding_does_not_affect_loss_or_gradient():
    logp = torch.tensor([[-1.0, -2.0, -3.0]], requires_grad=True)
    old, ref, adv = torch.full((1, 3), -1.5), torch.full((1, 3), -1.2), torch.ones(1)
    loss, kl = grpo_loss(logp, old, ref, adv, torch.tensor([[1.0, 1.0, 0.0]]))
    loss.backward()
    assert logp.grad[0, 2] == 0 and logp.grad[0, 0] != 0
    short, short_kl = grpo_loss(logp[:, :2], old[:, :2], ref[:, :2], adv, torch.ones(1, 2))
    assert loss.item() == pytest.approx(short.item()) and kl.item() == pytest.approx(short_kl.item())


@pytest.mark.parametrize("config", CONFIGS)
def test_train_runs_and_leaves_the_base_alone(config):
    torch.manual_seed(0)
    tokenizer = Tokenizer()
    base = TinyLM(len(tokenizer), dim=16, layers=1)
    before = [p.clone() for p in base.parameters()]
    policy, history = train(config, seed=0, steps=2, base=(base, tokenizer), log_every=1)
    assert [h["step"] for h in history] == [1, 2]
    assert {"accuracy", "format", "total", "length", "loss", "kl"} <= set(history[0])
    assert all((a == b).all() for a, b in zip(before, base.parameters()))
    assert all(p.isfinite().all() for p in policy.parameters())
