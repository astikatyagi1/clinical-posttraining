"""PubMedQA loading, leakage-safe splits, and prompt formatting.

Splits
------
* ``test`` (500) and ``dev`` (50) come from the expert-labelled ``pqa_labeled`` set.
* ``train`` mixes the remaining 450 expert-labelled questions with a class-balanced
  sample of the automatically labelled ``pqa_artificial`` set.
* Split membership is written to ``splits.json`` and any PubMed ID that appears in
  test/dev is removed from training, so the held-out numbers stay honest.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import Dataset, load_dataset

from .verifier import LABELS

HF_DATASET = "qiaojin/PubMedQA"

SYSTEM_PROMPT = (
    "You are a careful biomedical research assistant. Answer research questions "
    "using only the abstract you are given."
)
INSTRUCTION = (
    "Explain your reasoning in two or three sentences, then finish with a final line "
    "that is exactly 'Answer: yes', 'Answer: no', or 'Answer: maybe'."
)


def _normalise(row: dict) -> dict:
    ctx = row["context"]
    contexts = ctx["contexts"] if isinstance(ctx, dict) else ctx
    return {
        "pubid": str(row["pubid"]),
        "question": row["question"].strip(),
        "context": "\n".join(c.strip() for c in contexts),
        "long_answer": (row.get("long_answer") or "").strip(),
        "label": row["final_decision"].strip().lower(),
    }


def _load_config(name: str, local_dir: str | None) -> list[dict]:
    """Load one PubMedQA config from the Hub, or from ``<local_dir>/<name>.jsonl``."""
    if local_dir:
        path = Path(local_dir) / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = list(load_dataset(HF_DATASET, name, split="train"))
    return [_normalise(r) for r in rows]


def build_splits(
    out_path: str,
    seed: int = 42,
    n_test: int = 500,
    n_dev: int = 50,
    n_artificial_per_class: int = 4000,
    labeled_upsample: int = 3,
    local_dir: str | None = None,
) -> dict:
    """Create train/dev/test splits and save them (with ID lists) to ``out_path``."""
    rng = random.Random(seed)
    labeled = _load_config("pqa_labeled", local_dir)
    rng.shuffle(labeled)
    test, dev, lab_train = labeled[:n_test], labeled[n_test : n_test + n_dev], labeled[n_test + n_dev :]
    held_out = {r["pubid"] for r in test + dev}

    artificial = [r for r in _load_config("pqa_artificial", local_dir) if r["pubid"] not in held_out]
    by_label: dict[str, list[dict]] = {}
    for r in artificial:
        by_label.setdefault(r["label"], []).append(r)
    art_train = []
    for label, rows in sorted(by_label.items()):
        rng.shuffle(rows)
        art_train.extend(rows[:n_artificial_per_class])

    train = art_train + lab_train * labeled_upsample
    rng.shuffle(train)

    leaked = {r["pubid"] for r in train} & held_out
    assert not leaked, f"{len(leaked)} held-out PubMed IDs leaked into training"

    splits = {"train": train, "dev": dev, "test": test}
    summary = {
        name: {"n": len(rows), **{lab: sum(r["label"] == lab for r in rows) for lab in LABELS}}
        for name, rows in splits.items()
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"seed": seed, "summary": summary, **splits}, indent=1))
    return summary


def load_split(splits_path: str, name: str, limit: int | None = None) -> list[dict]:
    rows = json.loads(Path(splits_path).read_text())[name]
    return rows[:limit] if limit else rows


def prompt_messages(row: dict, max_context_chars: int = 3000) -> list[dict]:
    context = row["context"][:max_context_chars]
    user = f"Abstract:\n{context}\n\nQuestion: {row['question']}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def gold_completion(row: dict) -> str:
    """Reference answer: the authors' own conclusion followed by the label line."""
    reasoning = row["long_answer"] or "The abstract does not give a clear conclusion."
    return f"{reasoning}\nAnswer: {row['label']}"


def sft_dataset(rows: list[dict]) -> Dataset:
    """Prompt-completion format, so TRL computes the loss on the answer only."""
    return Dataset.from_list(
        [
            {
                "prompt": prompt_messages(r),
                "completion": [{"role": "assistant", "content": gold_completion(r)}],
            }
            for r in rows
        ]
    )


def rl_dataset(rows: list[dict]) -> Dataset:
    """Prompt plus gold label; the label column is passed to the reward functions."""
    return Dataset.from_list([{"prompt": prompt_messages(r), "label": r["label"]} for r in rows])
