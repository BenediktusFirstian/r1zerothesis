"""Pass@1 on the GSM8K test set, temperature 0.6 and top-p 0.95 (thesis sections 2.1 and 2.5).

NOT RUN: like train.py this needs a CUDA GPU and was only syntax-checked.

    python -m full_scale.evaluate --model checkpoints/full/default-0
    python -m full_scale.evaluate --model Qwen/Qwen2.5-1.5B        # untrained base model
"""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from full_scale.train import load_gsm8k
from minithesis.patterns import summarise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=12)  # sec 2.4.2
    parser.add_argument("--limit", type=int, default=None, help="only the first N test questions")
    parser.add_argument("--seed", type=int, default=0)  # not stated in the thesis
    parser.add_argument("--output", default=None, help="optional JSON file for metrics and responses")
    args = parser.parse_args()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    # The base model may end a reply with either token.
    # Training ends answers at the tokenizer's own end token only; the chat end token is accepted here too
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")]

    # The thesis says 1300 questions; the public GSM8K test split has 1319 and all are used here.
    test_set = load_gsm8k("test")
    if args.limit:
        test_set = test_set.select(range(min(args.limit, len(test_set))))

    texts: list[str] = []
    token_counts: list[int] = []
    for start in range(0, len(test_set), args.batch_size):
        prompts = test_set[start : start + args.batch_size]["prompt"]
        chats = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
        inputs = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=0,  # off; transformers would otherwise apply top-k 50
                max_new_tokens=512,  # not stated in the thesis
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        for ids in output[:, inputs["input_ids"].shape[1] :].tolist():
            ends = [i for i, token in enumerate(ids) if token in stop_ids]
            ids = ids[: ends[0]] if ends else ids
            token_counts.append(len(ids))
            texts.append(tokenizer.decode(ids, skip_special_tokens=True))

    metrics = summarise(texts, list(test_set["gold"]))
    metrics["mean_tokens"] = sum(token_counts) / len(token_counts)
    metrics["questions"] = len(texts)
    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "metrics": metrics, "responses": texts}, f, indent=2)


if __name__ == "__main__":
    main()
