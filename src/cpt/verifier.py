"""Answer parsing and verifiable rewards.

Every model output is expected to end with a line like ``Answer: yes``.
These functions are pure Python so they can be unit-tested without a GPU,
and they are shared by evaluation, preference building and GRPO training.
"""

from __future__ import annotations

import re

LABELS = ("yes", "no", "maybe")

# Last "Answer: <label>" in the text wins; tolerant of case, markdown bold and trailing punctuation.
_ANSWER_RE = re.compile(r"answer\s*[:\-]\s*\**\s*(yes|no|maybe)\b", re.IGNORECASE)
_STRICT_LAST_LINE_RE = re.compile(r"^\s*Answer:\s*(yes|no|maybe)\s*\.?\s*$", re.IGNORECASE)


def _as_text(completion) -> str:
    """TRL passes completions either as plain strings or as chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):  # [{"role": "assistant", "content": "..."}]
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict))
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)


def parse_answer(text) -> str | None:
    """Return the final yes/no/maybe label in ``text``, or None if there is none."""
    matches = _ANSWER_RE.findall(_as_text(text))
    return matches[-1].lower() if matches else None


def follows_format(text) -> bool:
    """True if the last non-empty line is exactly ``Answer: <label>``."""
    lines = [ln for ln in _as_text(text).strip().splitlines() if ln.strip()]
    return bool(lines) and bool(_STRICT_LAST_LINE_RE.match(lines[-1]))


def correctness_reward(completions, label, **kwargs) -> list[float]:
    """GRPO reward: 1.0 if the parsed answer matches the gold label, else 0.0."""
    return [1.0 if parse_answer(c) == gold else 0.0 for c, gold in zip(completions, label)]


def format_reward(completions, **kwargs) -> list[float]:
    """GRPO reward: small bonus for ending with a well-formed answer line."""
    return [0.2 if follows_format(c) else 0.0 for c in completions]
