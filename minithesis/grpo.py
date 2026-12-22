"""Group Relative Policy Optimization by hand (thesis sec 2.2, eq 2.1-2.3)."""

from __future__ import annotations

import copy
import random

import torch
from torch import Tensor

from minithesis.model import MAX_RESPONSE, TinyLM, pad_prompts, response_logprobs, sample
from minithesis.rewards import score
from minithesis.task import Tokenizer, train_problems

# As in the thesis (sec 2.4.2)
GROUP_SIZE = 6
WEIGHT_DECAY = 0.01
# Changed for the toy, chosen by checking that `default` learns, never by comparing configurations
LEARNING_RATE = 3e-4    # thesis 5e-5: a 1.5B pretrained model needs far smaller updates than one trained from scratch
                        # (1e-3 collapsed in a trial on `default`)
PROMPTS_PER_STEP = 16   # thesis: device batch 6, accumulation 3; more prompts per update give a less noisy signal
MAX_LEN = MAX_RESPONSE  # Lmax of eq 2.6; thesis 500
# Not stated in the thesis
CLIP = 0.2              # epsilon in eq 2.1
KL_WEIGHT = 0.04        # beta in eq 2.1
UPDATES_PER_BATCH = 2   # with a single update the ratio is always 1 and clipping never acts
MAX_GRAD_NORM = 1.0


def advantages(rewards: Tensor) -> Tensor:
    """Eq 2.2: rewards [groups, G] standardised within each group. A group with equal rewards gives zeros."""
    centred = rewards - rewards.mean(1, keepdim=True)
    std = rewards.std(1, unbiased=False, keepdim=True)
    return torch.where(std > 1e-6, centred / std.clamp(min=1e-6), torch.zeros_like(centred))


def kl_estimate(logp: Tensor, ref_logp: Tensor) -> Tensor:
    """Eq 2.3, per token: ref/pi - log(ref/pi) - 1. Never negative, and 0 when the policies agree."""
    log_ratio = ref_logp - logp
    return log_ratio.exp() - log_ratio - 1


def grpo_loss(logp: Tensor, old_logp: Tensor, ref_logp: Tensor, advantage: Tensor, mask: Tensor,
              clip: float = CLIP, kl_weight: float = KL_WEIGHT) -> tuple[Tensor, Tensor]:
    """Negative of eq 2.1 and the mean KL. Log-probs and mask are [B, R], advantage is [B].

    Eq 2.1 is written per output; like the usual implementations, the ratio is taken per token and averaged over
    each response's real tokens."""
    ratio = (logp - old_logp).exp()
    adv = advantage[:, None]
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    kl = kl_estimate(logp, ref_logp)
    lengths = mask.sum(1).clamp(min=1)
    objective = ((surrogate - kl_weight * kl) * mask).sum(1) / lengths
    return -objective.mean(), ((kl * mask).sum(1) / lengths).mean().detach()


def train(config: str, seed: int, steps: int, base: tuple[TinyLM, Tokenizer],
          log_every: int = 10) -> tuple[TinyLM, list[dict]]:
    """Train a copy of the base model with one reward configuration.

    History has one entry per `log_every` steps, averaged over them: every reward component, "total", "accuracy",
    "length", "loss" and "kl". These describe temperature-1 training samples, not the held-out evaluation."""
    reference, tokenizer = base
    reference = copy.deepcopy(reference).eval().requires_grad_(False)
    policy = copy.deepcopy(reference).requires_grad_(True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator, rng = torch.Generator().manual_seed(seed), random.Random(seed)
    problems, queue = train_problems(), []
    history: list[dict] = []
    window: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        if len(queue) < PROMPTS_PER_STEP:  # a new pass over the training set
            queue = rng.sample(problems, len(problems))
        batch = [queue.pop() for _ in range(PROMPTS_PER_STEP)]
        group = [p for p in batch for _ in range(GROUP_SIZE)]
        prompts = pad_prompts(tokenizer, [p.prompt for p in group])

        responses, old_logp = sample(policy, tokenizer, prompts, generator)
        mask = (responses != tokenizer.pad).float()  # the end token counts, padding after it does not
        texts = [tokenizer.decode(row) for row in responses.tolist()]
        scores = [score(text, p.gold, config, max_len=MAX_LEN) for text, p in zip(texts, group)]
        rewards = torch.tensor([s["total"] for s in scores], dtype=torch.float32)
        advantage = advantages(rewards.view(-1, GROUP_SIZE)).flatten()
        with torch.no_grad():
            ref_logp = response_logprobs(reference, tokenizer, prompts, responses)

        losses, kls = [], []
        for _ in range(UPDATES_PER_BATCH):
            logp = response_logprobs(policy, tokenizer, prompts, responses)
            loss, kl = grpo_loss(logp, old_logp, ref_logp, advantage, mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            losses.append(loss.item())
            kls.append(kl.item())

        entry = {key: sum(s[key] for s in scores) / len(scores) for key in scores[0]}
        entry |= {"length": sum(len(t.split()) for t in texts) / len(texts),
                  "loss": sum(losses) / len(losses), "kl": sum(kls) / len(kls)}
        window.append(entry)
        if step % log_every == 0 or step == steps:
            history.append({"step": step} | {k: sum(e[k] for e in window) / len(window) for k in window[0]})
            window = []
    return policy.eval(), history
