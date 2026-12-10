"""Compare evaluated runs: results table plus paired bootstrap tests.

Usage:
    python -m cpt.compare --runs base sft dpo grpo --baseline base
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(results_dir: Path, name: str, split: str):
    metrics = json.loads((results_dir / f"{name}_{split}_metrics.json").read_text())
    preds = {}
    for line in (results_dir / f"{name}_{split}_predictions.jsonl").read_text().splitlines():
        rec = json.loads(line)
        preds[rec["pubid"]] = rec["pred"] == rec["gold"]
    return metrics, preds


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Accuracy difference b - a with a 95% CI and a one-sided p-value for b <= a."""
    rng = np.random.default_rng(seed)
    diff = b.astype(float) - a.astype(float)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(1)
    return float(diff.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), float(
        (boots <= 0).mean()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    rdir = Path(args.results_dir)
    loaded = {name: _load(rdir, name, args.split) for name in args.runs}

    lines = [
        "| Run | Accuracy (95% CI) | Macro-F1 | Format adherence | ECE |",
        "|---|---|---|---|---|",
    ]
    for name, (m, _) in loaded.items():
        lo, hi = m["accuracy_ci95"]
        ece = f"{m['ece']:.3f}" if "ece" in m else "–"
        lines.append(
            f"| {name} | {m['accuracy']:.3f} ({lo:.3f}–{hi:.3f}) | {m['macro_f1']:.3f} | "
            f"{m['format_adherence']:.1%} | {ece} |"
        )

    if args.baseline:
        _, base = loaded[args.baseline]
        lines += ["", f"Paired bootstrap vs `{args.baseline}` (questions both runs answered):", ""]
        lines += ["| Run | n | Δ accuracy | 95% CI | p (Δ ≤ 0) |", "|---|---|---|---|---|"]
        for name, (_, preds) in loaded.items():
            if name == args.baseline:
                continue
            ids = sorted(set(base) & set(preds))
            d, (lo, hi), p = paired_bootstrap(np.array([base[i] for i in ids]), np.array([preds[i] for i in ids]))
            lines.append(f"| {name} | {len(ids)} | {d:+.3f} | {lo:+.3f} to {hi:+.3f} | {p:.4f} |")

    table = "\n".join(lines)
    (rdir / f"comparison_{args.split}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
