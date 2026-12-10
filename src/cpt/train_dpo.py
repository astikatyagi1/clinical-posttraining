"""Stage 2b: Direct Preference Optimization on top of the SFT model.

The SFT adapter is merged into the base weights; DPO then trains a fresh LoRA
adapter. With PEFT, the frozen merged SFT model acts as the reference policy.

Usage:
    python -m cpt.train_dpo --model Qwen/Qwen2.5-1.5B-Instruct --sft-adapter outputs/sft --out outputs/dpo
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

from .modeling import load_model, load_tokenizer, lora_config, pick_dtype, warmup_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sft-adapter", default="outputs/sft")
    ap.add_argument("--prefs", default="data/preferences.jsonl")
    ap.add_argument("--out", default="outputs/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=1280)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    tok.padding_side = "right"
    model = load_model(args.model, adapter=args.sft_adapter)
    prefs = load_dataset("json", data_files=args.prefs, split="train").select_columns(["prompt", "chosen", "rejected"])
    split = prefs.train_test_split(test_size=min(100, max(1, len(prefs) // 10)), seed=args.seed)

    dtype = pick_dtype()
    cfg = DPOConfig(
        output_dir=args.out,
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        **warmup_kwargs(DPOConfig, 0.1),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        max_length=args.max_length,
        eval_strategy="steps",
        eval_steps=50,
        logging_steps=10,
        save_strategy="no",
        bf16=str(dtype) == "torch.bfloat16",
        fp16=str(dtype) == "torch.float16",
        seed=args.seed,
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,
        args=cfg,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        processing_class=tok,
        peft_config=lora_config(r=args.lora_r, alpha=2 * args.lora_r),
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved DPO adapter to {args.out}")


if __name__ == "__main__":
    main()
