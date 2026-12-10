"""Stage 2a: build on-policy preference pairs for DPO.

For each training question the SFT model samples ``k`` answers. The verifier marks
each one right or wrong against the gold label. A pair is kept when at least one
sample is wrong:  chosen = a correct sample (or the gold reference if none were
correct), rejected = a wrong sample. Questions the model always gets right carry
no preference signal and are skipped.

Usage:
    python -m cpt.build_preferences --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/sft
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from .data import gold_completion, load_split, prompt_messages
from .evaluate import generate
from .modeling import load_model, load_tokenizer
from .verifier import follows_format, parse_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="outputs/sft")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="data/preferences.jsonl")
    ap.add_argument("--n-questions", type=int, default=2000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    rows = load_split(args.splits, "train")
    # de-duplicate (labelled questions are upsampled in train) before sampling
    rows = list({r["pubid"]: r for r in rows}.values())
    rng.shuffle(rows)
    rows = rows[: args.n_questions]

    tok = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.adapter).eval()
    samples = generate(
        model, tok, rows, args.batch_size, args.max_new_tokens, temperature=args.temperature, num_return_sequences=args.k
    )

    stats = {"questions": len(rows), "all_correct": 0, "all_wrong": 0, "mixed": 0, "pairs": 0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row, outs in zip(rows, samples):
            good = [o for o in outs if parse_answer(o) == row["label"] and follows_format(o)]
            bad = [o for o in outs if parse_answer(o) != row["label"]]
            if not bad:
                stats["all_correct"] += 1
                continue
            stats["mixed" if good else "all_wrong"] += 1
            chosen = rng.choice(good) if good else gold_completion(row)
            rec = {
                "pubid": row["pubid"],
                "label": row["label"],
                "prompt": prompt_messages(row),
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rng.choice(bad)}],
                "chosen_source": "policy" if good else "gold",
            }
            f.write(json.dumps(rec) + "\n")
            stats["pairs"] += 1
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
