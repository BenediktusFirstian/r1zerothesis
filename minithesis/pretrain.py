"""The toy "base model": supervised training on a deliberately messy corpus.

The thesis starts from pretrained Qwen2.5-1.5B. This corpus gives a tiny model comparable bad habits: missing tags,
filler, wrong answers. Tags, reasoning style and correctness are drawn INDEPENDENTLY of each other, so no style is
more often right in the corpus. (The style mix itself can still suit one reward configuration better than another.)

Training has two phases with the same mix of styles: first with correct arithmetic, then with frequent slips. The
model ends up knowing the arithmetic but using it carelessly, which leaves reinforcement learning something to find.
"""

from __future__ import annotations

import math
import random
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

from minithesis.model import TinyLM, pad_prompts
from minithesis.task import Problem, Tokenizer, apply, sample_problems

CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"
SLIP_RATE = 0.6    # chance that a calculation step goes wrong in the second phase, whatever the style
DIRECT_SHARE = 0.15  # responses that answer without showing the calculation
CLEAN_SHARE = 0.6  # share of training spent in the first phase
STEPS, BATCH, PEAK_LR = 1500, 64, 2e-3

FILLERS = ["Hmm, Let me think about this .", "Okay, we need to count the {item} .", "Let me think ."]


def _chain(problem: Problem, slip_rate: float, rng: random.Random) -> list[tuple[int, str, int, int]]:
    """The worked steps (left, op, right, result). Each may slip by 1 to 3; the error carries on to the next."""
    value, chain = problem.start, []
    for op, operand in problem.steps:
        result = apply(value, op, operand)
        if rng.random() < slip_rate:
            result = max(0, result + rng.choice([-3, -2, -1, 1, 2, 3]))
        chain.append((value, op, operand, result))
        value = result
    return chain


def _equations(chain: list[tuple[int, str, int, int]], markers: str) -> str:
    """Write out the steps, optionally with ordinal ("First,") or numbered ("Step 1:") markers."""
    parts = []
    for i, (left, op, right, result) in enumerate(chain):
        if markers == "ordinal":
            parts.append("First," if i == 0 else "Finally," if i == len(chain) - 1 else "Next,")
        elif markers == "numbered":
            parts.append(f"Step {i + 1}:")
        parts.append(f"{left} {op} {right} = {result} .")
    return " ".join(parts)


def write_response(problem: Problem, rng: random.Random, slip_rate: float = SLIP_RATE) -> str:
    """One messy corpus response. The calculation is drawn first and never influences tags or style."""
    while True:  # redraw the rare chain in which a slip makes a later step negative
        chain = _chain(problem, slip_rate, rng)
        if all(apply(*step[:3]) >= 0 for step in chain):
            break
    answer = chain[-1][3]

    parts = []
    if rng.random() < 0.3:
        parts.append(rng.choice(FILLERS).format(item=problem.prompt.split()[-3]))
    if rng.random() < DIRECT_SHARE:  # straight to the answer, no working shown
        parts.append(f"The answer is {answer} .")
    else:
        markers = rng.choices(["none", "ordinal", "numbered"], [0.71, 0.16, 0.13])[0]
        if rng.random() < 0.03:  # self-correction: a slip is noticed, then the steps are redone
            left, op, right, result = chain[0]
            parts.append(f"{left} {op} {right} = {result + rng.randint(1, 3)} . "
                         "Actually, that's incorrect . Let me try again:")
        parts.append(_equations(chain, markers))
        if rng.random() < 0.03:  # verification: undo or repeat the last step
            left, op, right, result = chain[-1]
            check = {"+": f"{result} - {right} = {left}", "-": f"{result} + {right} = {left}",
                     "*": f"{right} * {left} = {result}"}[op]
            parts.append(f"Let me {rng.choice(['check', 'verify'])} again: {check} .")
    body = " ".join(parts)

    layout = rng.choices(["full", "no_answer_tag", "no_think_tag", "no_tags", "unclosed"],
                         [0.34, 0.05, 0.36, 0.20, 0.05])[0]
    return {
        "full": f"<think> {body} </think> <answer> {answer} </answer>",
        "no_answer_tag": f"<think> {body} </think> The answer is {answer} .",
        "no_think_tag": f"{body} <answer> {answer} </answer>",
        "no_tags": f"{body} So the answer is {answer} .",
        "unclosed": f"<think> {body} <answer> {answer} </answer>",
    }[layout]


def _checkpoint_path(seed: int, steps: int) -> Path:
    """The name includes a hash of the code that shapes the base model, so an outdated checkpoint is never loaded."""
    folder = Path(__file__).parent
    code = "".join((folder / f"{name}.py").read_text(encoding="utf-8") for name in ("task", "model", "pretrain"))
    return CHECKPOINTS / f"base-seed{seed}-steps{steps}-{zlib.crc32(code.encode()):08x}.pt"


def pretrain(seed: int = 0, steps: int = STEPS, use_cache: bool = True) -> tuple[TinyLM, Tokenizer]:
    """Train the base model, or load it from checkpoints/ if this seed was trained before."""
    tokenizer = Tokenizer()
    torch.manual_seed(seed)
    model = TinyLM(len(tokenizer))
    path = _checkpoint_path(seed, steps)
    if use_cache and path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model.eval(), tokenizer

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    for step in range(steps):
        problems = sample_problems(BATCH, seed=rng.getrandbits(48))  # training side of the split only
        prompts = pad_prompts(tokenizer, [p.prompt for p in problems])
        slip_rate = 0.0 if step < CLEAN_SHARE * steps else SLIP_RATE
        rows = [tokenizer.encode(write_response(p, rng, slip_rate)) + [tokenizer.eos] for p in problems]
        width = max(map(len, rows))
        responses = torch.tensor([r + [tokenizer.pad] * (width - len(r)) for r in rows])
        ids = torch.cat([prompts, responses], 1)
        logits = model(ids[:, :-1], ids[:, :-1] != tokenizer.pad)[:, prompts.shape[1] - 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), responses.flatten(), ignore_index=tokenizer.pad)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % 250 == 0:
            print(f"  pretraining step {step + 1}/{steps}, loss {loss.item():.3f}", flush=True)
    if use_cache:
        CHECKPOINTS.mkdir(exist_ok=True)
        torch.save(model.state_dict(), path)
    return model.eval(), tokenizer
