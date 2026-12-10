"""Download PubMedQA and write leakage-safe splits to data/splits.json.

Usage:
    python -m cpt.prepare_data
"""

from __future__ import annotations

import argparse
import json

from .data import build_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-dev", type=int, default=50)
    ap.add_argument("--n-artificial-per-class", type=int, default=4000)
    ap.add_argument("--labeled-upsample", type=int, default=3)
    ap.add_argument("--local-dir", default=None, help="read <config>.jsonl files instead of the Hub")
    args = ap.parse_args()
    summary = build_splits(
        args.out,
        seed=args.seed,
        n_test=args.n_test,
        n_dev=args.n_dev,
        n_artificial_per_class=args.n_artificial_per_class,
        labeled_upsample=args.labeled_upsample,
        local_dir=args.local_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
