"""Model and tokenizer loading shared by every stage."""

from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(name_or_path: str):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # needed for batched generation
    return tok


def load_model(name_or_path: str, adapter: str | list[str] | None = None, load_in_4bit: bool = False):
    """Load a causal LM and merge LoRA adapters into it, in order.

    ``adapter`` may be one path or a list, e.g. ``["outputs/sft", "outputs/dpo"]``:
    the DPO and GRPO adapters were trained on top of the merged SFT model.
    Merging is not supported together with 4-bit loading.
    """
    kwargs = {"dtype": pick_dtype()}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=pick_dtype(),
            bnb_4bit_use_double_quant=True,
        )
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    adapters = [adapter] if isinstance(adapter, str) else list(adapter or [])
    if adapters and load_in_4bit:
        raise ValueError("load adapters into a full-precision model, not a 4-bit one")
    for path in adapters:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    return model


def lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )


def warmup_kwargs(config_cls, ratio: float) -> dict:
    """``warmup_ratio`` was folded into ``warmup_steps`` (as a float) in transformers 5."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(config_cls)}
    return {"warmup_ratio": ratio} if "warmup_ratio" in names else {"warmup_steps": ratio}
