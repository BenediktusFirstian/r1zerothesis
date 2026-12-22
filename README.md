# Shaping Reasoning Through Rewards

**When you train a small language model to reason using rewards alone, how much should the reward spell out?**

A mini version of my bachelor's thesis in Artificial Intelligence (University of Groningen, 2025).

**[Read the original thesis (PDF)](https://fse.studenttheses.ub.rug.nl/36723/1/bAI2025BenediktusFP.pdf)** · [Project page](https://benediktusfirstian.github.io/r1zerothesis/) · [How to run the code](#run-it)

![Thesis results: Default 48.4%, Complete 29.9%, Cosine 22.8%, base model 21.5%](figures/thesis_accuracy.png)

> **What this repository is.** A small reimplementation, written from the thesis. The original training code is not
> included. Two details the thesis leaves out or misprints come from my earlier public experiment,
> [R1zeroTest](https://github.com/BenediktusFirstian/R1zeroTest): the list of step markers and the cosine formula. The charts and results tables show **the thesis's results**, not output of this code. The three-way
> mini experiment and the full-size training script have not been run.

## Abstract

Large reasoning models show that reinforcement learning alone can improve mathematical reasoning, but it is unclear what
makes a good reward. The thesis compares three reward structures of increasing complexity by training Qwen2.5-1.5B on
GSM8K with GRPO, five runs each. The minimal reward (accuracy and format) reached 48.4% pass@1 accuracy. Adding length and
repetition rewards gave 22.8%, and adding a reasoning reward on top gave 29.9%. With the minimal reward, 64.9% of answers
used step-by-step reasoning although nothing rewarded it. For this model and task, less was more.

## Research questions

1. **Components:** what does each reward component contribute to reasoning quality?
2. **Complexity:** do complex rewards produce better reasoning than simple ones?
3. **Emergence:** which rewards lead to reasoning behaviour that nobody asked for?

## Method

### Three reward designs

Each answer earns a weighted sum of up to five rewards. If it does not use the `<think>` and `<answer>` tags properly,
the total is zero.

| Reward | What it pays for | Default | Cosine-Penalty | Complete |
|---|---|---:|---:|---:|
| Accuracy | The final number is right | 0.8 | 0.8 | 0.7 |
| Format | Reasoning and answer are in their tags | 0.2 | 0.05 | 0.05 |
| Cosine length | Short correct answers and long wrong ones score higher | | 0.1 | 0.1 |
| Repetition | Share of three-word sequences that are unique | | 0.05 | 0.05 |
| Reasoning | Step markers such as "Step 1:" or "First,", up to three | | | 0.1 |

The cosine length reward, with $p = \min(\ell / 500, 1)$ for an answer of length $\ell$:

```math
r_{\text{cosine}} =
\begin{cases}
0.8 + \tfrac{1}{10}(1 + \cos \pi p) & \text{if correct} \\
-0.1 - \tfrac{2}{5}(1 + \cos \pi p) & \text{otherwise}
\end{cases}
```

> **Correction to the thesis.** Equation 2.6 is misprinted in the correct case, as $0.8 + \tfrac{1}{2}(1 - \cos \pi p)$.
> The form above is the intended one, and the one this code uses.

![The cosine length reward for correct and wrong answers](figures/reward_shapes.png)

### Training with GRPO

Group Relative Policy Optimization samples a group of answers to each question and scores each answer against its own
group, so it needs no separate critic model:

```math
\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}
```

| Setting | Thesis |
|---|---|
| Model | Qwen2.5-1.5B, no supervised fine-tuning |
| Training data | 1,000 random GSM8K training questions, 2 epochs |
| Group size | 6 answers per question |
| Learning rate, weight decay | 5e-5, 0.01 |
| Batch size, gradient accumulation | 6, 3 |
| Evaluation | GSM8K test set, one attempt, temperature 0.6, top-p 0.95 |
| Runs | 5 seeds for each design, 15 models |
| Hardware | NVIDIA A100 40GB |

## Results from the thesis

| | Base model | Default | Cosine-Penalty | Complete |
|---|---:|---:|---:|---:|
| Pass@1 accuracy | 21.5% | **48.4%** | 22.8% | 29.9% |
| Mean answer length (tokens) | | 287 ± 89 | 412 ± 156 | 385 ± 134 |

- **The simplest reward gave the best accuracy.** Cosine-Penalty ended close to the untrained model.
- **Step-by-step reasoning appeared by itself.** 64.9% of Default's answers used step markers without being paid to.
- **Cosine-Penalty was unstable.** The thesis reports that 3 of 5 Cosine-Penalty runs collapsed into long answers that
  were no more accurate.

![Mean answer length per design](figures/thesis_length.png)

## Discussion

My reading of these results is that every extra reward gives the model something else to optimise. GRPO divides by the
spread within a group, so when all six answers to a question are wrong but well formatted, small differences in the extra
rewards, such as length, become the whole training signal. The model can then earn more by padding wrong answers. Accuracy
and format alone leave no such shortcut.

**Limitations.** One 1.5B model, one dataset of grade-school maths, and six samples per question. Reasoning patterns were
found by keyword matching. The reward weights were fixed, and components were not tested one at a time.

## Run it

The mini version keeps the rewards and the algorithm and shrinks everything else: a tiny transformer, made-up maths word
problems and a laptop CPU. It needs Python 3.10 or later.

```bash
git clone https://github.com/BenediktusFirstian/r1zerothesis.git
cd r1zerothesis
pip install -r requirements.txt

python -m pytest                                 # check that everything works
python -m minithesis.experiment --quick          # a short run through every step; far too short to learn anything
```

The full mini experiment trains 3 designs x 5 seeds, then draws the figures. The first run also trains the starting model,
which takes about five minutes:

```bash
python -m minithesis.experiment --configs default cosine complete --seeds 5 --steps 120 --workers 3
python -m minithesis.plots                       # after --quick, add: --results results/quick --out results/quick
```

### What has been checked so far

Only the Default reward has been trained, to confirm that the tiny model learns. Over 120 steps, accuracy on 500 held-out
made-up problems went from about 26% to 63% (seed 0) and 75% (seed 1), at about two minutes per run on a laptop. Exact
numbers vary a little between machines, because the starting model is trained on yours.
**This says nothing about which reward is best**, and there are good reasons to be careful with a full run:

- The learning rate, the pretraining data and the number of steps were chosen so that Default learns. The other two designs
  got no such tuning, which could favour Default.
- Those two seeds and the test problems were also used while tuning, so the numbers are somewhat optimistic.
- Runs vary a lot between seeds, so small differences are not a ranking.
- The step-by-step habit from the thesis did not appear here: step markers stayed rare under Default (1% and 5%).

`full_scale/` holds a training and an evaluation script for the thesis's own setup, using Hugging Face TRL. It needs a large
GPU and Python 3.11 or later. **It has not been run.** Settings the thesis does not state are marked in the code.

## What's inside

| Path | What it does |
|---|---|
| `minithesis/rewards.py` | The five rewards and three designs |
| `minithesis/grpo.py` | GRPO, written out by hand in PyTorch |
| `minithesis/task.py`, `model.py`, `pretrain.py` | The made-up maths problems, the tiny transformer and its starting point |
| `minithesis/patterns.py` | Finds step markers, checking and self-correction in answers |
| `minithesis/experiment.py`, `plots.py` | Runs the mini experiment and draws its figures |
| `minithesis/thesis_numbers.py`, `thesis_figures.py` | The numbers printed in the thesis, with their sources, and their charts |
| `full_scale/` | The thesis setup for a GPU (not run) |
| `docs/` | The project page |

## Cite

```bibtex
@thesis{pradipta2025shaping,
  author = {Pradipta, Benediktus Firstian},
  title  = {Shaping Reasoning Through Rewards: Investigating Reward Structures in
            Post-Training LLMs with Pure Reinforcement Learning},
  school = {University of Groningen},
  type   = {Bachelor's thesis},
  year   = {2025},
  url    = {https://fse.studenttheses.ub.rug.nl/36723/}
}
```

The code is under the [MIT License](LICENSE). The thesis itself is not covered by it. Supervisor: Rafael Fernandes Cunha.
