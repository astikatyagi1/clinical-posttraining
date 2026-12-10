"""Evaluate a model on a PubMedQA split.

Reports, with 95% bootstrap confidence intervals:
* accuracy and macro-F1 of the generated final answer,
* format adherence (does the output end with a clean ``Answer: <label>`` line),
* expected calibration error (ECE) of the model's direct-answer probabilities.

Usage:
    python -m cpt.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --name base
    python -m cpt.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/sft --name sft
    python -m cpt.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/sft outputs/dpo --name dpo
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from .data import load_split, prompt_messages
from .modeling import load_model, load_tokenizer
from .verifier import LABELS, follows_format, parse_answer


@torch.no_grad()
def generate(model, tok, rows, batch_size=8, max_new_tokens=256, temperature=0.0, num_return_sequences=1):
    """Return a list (one per row) of lists of generated strings."""
    outputs = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(prompt_messages(r), tokenize=False, add_generation_prompt=True) for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        sampling = temperature > 0
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=sampling,
            temperature=temperature if sampling else None,
            top_p=0.95 if sampling else None,
            top_k=None,
            num_return_sequences=num_return_sequences,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for j in range(len(batch)):
            outputs.append(texts[j * num_return_sequences : (j + 1) * num_return_sequences])
    return outputs


def _label_token_ids(tok) -> list[int]:
    ids = [tok.encode(" " + lab, add_special_tokens=False)[0] for lab in LABELS]
    assert len(set(ids)) == len(ids), "label words must start with distinct tokens"
    return ids


@torch.no_grad()
def answer_probabilities(model, tok, rows, batch_size=8) -> np.ndarray:
    """P(yes/no/maybe) when the model is made to answer immediately ("Answer:")."""
    label_ids = _label_token_ids(tok)
    probs = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(prompt_messages(r), tokenize=False, add_generation_prompt=True) + "Answer:"
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()  # left padding: last position is the next token
        probs.append(torch.softmax(logits[:, label_ids], dim=-1).cpu().numpy())
    return np.concatenate(probs)


def expected_calibration_error(probs: np.ndarray, gold: np.ndarray, n_bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == gold).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(rows, generations, probs) -> dict:
    gold = [r["label"] for r in rows]
    pred = [parse_answer(g[0]) for g in generations]
    correct = np.array([p == y for p, y in zip(pred, gold)], dtype=float)
    fmt = np.array([follows_format(g[0]) for g in generations], dtype=float)
    gold_idx = np.array([LABELS.index(y) for y in gold])
    metrics = {
        "n": len(rows),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": bootstrap_ci(correct),
        "macro_f1": float(f1_score(gold, [p or "invalid" for p in pred], labels=list(LABELS), average="macro")),
        "format_adherence": float(fmt.mean()),
        "unparseable": int(sum(p is None for p in pred)),
        "per_class_accuracy": {
            lab: float(correct[[y == lab for y in gold]].mean()) if lab in gold else None for lab in LABELS
        },
        "pred_distribution": {lab: int(sum(p == lab for p in pred)) for lab in LABELS},
    }
    if probs is not None:
        metrics["direct_answer_accuracy"] = float((probs.argmax(1) == gold_idx).mean())
        metrics["ece"] = expected_calibration_error(probs, gold_idx)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", nargs="*", default=None, help="LoRA adapters merged in order")
    ap.add_argument("--name", required=True, help="label for this run, e.g. base / sft / dpo")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-calibration", action="store_true")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_split(args.splits, args.split, args.limit)
    tok = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.adapter).eval()

    generations = generate(model, tok, rows, args.batch_size, args.max_new_tokens)
    probs = None if args.no_calibration else answer_probabilities(model, tok, rows, args.batch_size)
    metrics = {"name": args.name, "model": args.model, "adapter": args.adapter, "split": args.split}
    metrics.update(score(rows, generations, probs))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}_{args.split}_predictions.jsonl", "w") as f:
        for i, (r, g) in enumerate(zip(rows, generations)):
            rec = {"pubid": r["pubid"], "gold": r["label"], "pred": parse_answer(g[0]), "output": g[0]}
            if probs is not None:
                rec["probs"] = dict(zip(LABELS, map(float, probs[i])))
            f.write(json.dumps(rec) + "\n")
    (out / f"{args.name}_{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
