"""Stage 3 (optional): GRPO with verifiable rewards.

Rewards come from the verifier, not a learned reward model:
  * correctness: 1.0 if the final answer matches the expert label,
  * format: +0.2 if the output ends with a clean ``Answer: <label>`` line.
This is reinforcement learning with verifiable rewards (RLVR) on a small model.

Usage:
    python -m cpt.train_grpo --model Qwen/Qwen2.5-1.5B-Instruct --sft-adapter outputs/sft --out outputs/grpo
"""

from __future__ import annotations

import argparse

from trl import GRPOConfig, GRPOTrainer

from .data import load_split, rl_dataset
from .modeling import load_model, load_tokenizer, lora_config, pick_dtype
from .verifier import correctness_reward, format_reward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sft-adapter", default="outputs/sft")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="outputs/grpo")
    ap.add_argument("--n-questions", type=int, default=1500)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the SFT reference")
    ap.add_argument("--batch-size", type=int, default=8, help="must be a multiple of num-generations")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.sft_adapter)
    rows = list({r["pubid"]: r for r in load_split(args.splits, "train")}.values())[: args.n_questions]
    train = rl_dataset(rows)

    dtype = pick_dtype()
    cfg = GRPOConfig(
        output_dir=args.out,
        learning_rate=args.lr,
        beta=args.beta,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        max_steps=args.max_steps,
        num_train_epochs=1,
        logging_steps=5,
        save_strategy="no",
        bf16=str(dtype) == "torch.bfloat16",
        fp16=str(dtype) == "torch.float16",
        seed=args.seed,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[correctness_reward, format_reward],
        args=cfg,
        train_dataset=train,
        processing_class=tok,
        peft_config=lora_config(r=args.lora_r, alpha=2 * args.lora_r),
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved GRPO adapter to {args.out}")


if __name__ == "__main__":
    main()
