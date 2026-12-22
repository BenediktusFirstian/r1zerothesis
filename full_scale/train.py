"""GRPO on Qwen2.5-1.5B and GSM8K with the thesis's settings (sections 2.1 and 2.4).

NOT RUN: this needs a large CUDA GPU (the thesis used A100 40GB cards) and was only
syntax-checked, with argument names compared against TRL 1.20.0. Treat it as a starting point.
It is a reimplementation from the text of the thesis, not the script behind its numbers.

    python -m full_scale.train --config default --seed 0
"""

import argparse

from datasets import Dataset, load_dataset

from minithesis.rewards import CONFIGS, score

MODEL = "Qwen/Qwen2.5-1.5B"
LENGTH_CAP = 500  # L_max in eq 2.6

SYSTEM_PROMPT = (  # sec 2.4.1, verbatim
    "You are a helpful assistant. The assistant first thinks about the reasoning process in the mind "
    "and then provides the user with the answer. The reasoning process should be enclosed within "
    "<think> </think> tags. The final numerical answer ONLY should be enclosed within "
    "<answer> </answer> tags with no additional text, e.g., <answer>42</answer>."
)


def load_gsm8k(split: str) -> Dataset:
    """GSM8K as chat prompts plus a "gold" column (the number after "####")."""

    def convert(row: dict) -> dict:
        prompt = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}]
        return {"prompt": prompt, "gold": row["answer"].split("####")[-1].strip()}

    data = load_dataset("openai/gsm8k", "main", split=split)
    return data.map(convert, remove_columns=data.column_names)


def make_reward(config: str):
    """One TRL reward function returning the gated total; the components are only logged.

    The gate zeroes the whole sum, so TRL's separate reward_funcs + reward_weights cannot express it.
    """

    def reward(completions, completion_ids, gold, log_metric=None, **kwargs) -> list[float]:
        scores = [
            score(completion[0]["content"], answer, config, LENGTH_CAP, length=len(ids))
            for completion, ids, answer in zip(completions, completion_ids, gold)
        ]
        if log_metric:
            for name in ("accuracy", "format", "cosine", "repetition", "reasoning"):
                log_metric(f"component/{name}", sum(s[name] for s in scores) / len(scores))
        return [s["total"] for s in scores]

    return reward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(CONFIGS), required=True)
    parser.add_argument("--seed", type=int, default=0)  # thesis: 5 consecutive seeds; the first is not stated
    parser.add_argument("--output", default="checkpoints/full")
    args = parser.parse_args()

    from trl import GRPOConfig, GRPOTrainer  # imported here so evaluate.py does not need TRL

    # Sec 2.1: 1000 random training questions.
    # The same subset for every run: not stated in the thesis.
    train_set = load_gsm8k("train").shuffle(seed=0).select(range(1000))

    training_args = GRPOConfig(
        output_dir=f"{args.output}/{args.config}-{args.seed}",
        seed=args.seed,
        # Stated in sec 2.4.2, 2.6 and 3.1
        learning_rate=5e-5,
        per_device_train_batch_size=6,  # TRL counts completions, so this is one question x 6
        per_device_eval_batch_size=12,  # unused here: evaluation is a separate script
        num_generations=6,
        gradient_accumulation_steps=3,
        weight_decay=0.01,
        num_train_epochs=2,
        logging_steps=10,
        # Implied by eq 2.1 and 2.2, set because TRL's current defaults differ or may change
        loss_type="grpo",
        scale_rewards="group",
        beta=0.04,  # KL weight; not stated in the thesis (TRL's default of 0 would drop the KL term)
        epsilon=0.2,  # clip range; not stated in the thesis
        max_completion_length=512,  # not stated in the thesis (must exceed the 500 cap)
        temperature=1.0,  # sampling while training; not stated in the thesis
        top_p=1.0,  # sampling while training; not stated in the thesis
        lr_scheduler_type="linear",  # not stated in the thesis
        max_grad_norm=1.0,  # not stated in the thesis
        bf16=True,  # not stated in the thesis
        gradient_checkpointing=True,  # not stated in the thesis
        # Weights stay in float32 (TRL's default): in bfloat16 many updates at this learning rate round away
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=MODEL,
        reward_funcs=make_reward(args.config),
        args=training_args,
        train_dataset=train_set,
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)
    trainer.processing_class.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
