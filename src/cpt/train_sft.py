"""Stage 1: supervised fine-tuning with LoRA (optionally QLoRA).

The model learns to write a short rationale and end with ``Answer: <label>``.
Loss is computed on the completion only (TRL prompt-completion format).

Usage:
    python -m cpt.train_sft --model Qwen/Qwen2.5-1.5B-Instruct --out outputs/sft
"""

from __future__ import annotations

import argparse

from trl import SFTConfig, SFTTrainer

from .data import load_split, sft_dataset
from .modeling import load_model, load_tokenizer, lora_config, pick_dtype, warmup_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="outputs/sft")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    tok.padding_side = "right"  # training pads on the right
    model = load_model(args.model, load_in_4bit=args.load_in_4bit)
    train = sft_dataset(load_split(args.splits, "train", args.limit))
    dev = sft_dataset(load_split(args.splits, "dev"))

    dtype = pick_dtype()
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        **warmup_kwargs(SFTConfig, 0.03),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        max_length=args.max_length,
        eval_strategy="steps",
        eval_steps=100,
        logging_steps=10,
        save_strategy="no",
        bf16=str(dtype) == "torch.bfloat16",
        fp16=str(dtype) == "torch.float16",
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train,
        eval_dataset=dev,
        processing_class=tok,
        peft_config=lora_config(r=args.lora_r, alpha=2 * args.lora_r),
    )
    trainer.train()
    trainer.save_model(args.out)  # saves the LoRA adapter only
    tok.save_pretrained(args.out)
    print(f"Saved SFT adapter to {args.out}")


if __name__ == "__main__":
    main()
