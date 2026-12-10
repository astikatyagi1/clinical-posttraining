"""Create a tiny random Qwen2 model, tokenizer and fake PubMedQA files for offline smoke tests."""

import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

WORDS = "the trial cohort patients risk outcome therapy dose mortality increase decrease associated not significant".split()


def fake_row(i, label, rng):
    ctx = [" ".join(rng.choices(WORDS, k=25)) + "." for _ in range(2)]
    return {
        "pubid": 1000 + i,
        "question": "Is " + " ".join(rng.choices(WORDS, k=6)) + "?",
        "context": {"contexts": ctx, "labels": ["A", "B"], "meshes": []},
        "long_answer": " ".join(rng.choices(WORDS, k=15)) + ".",
        "final_decision": label,
    }


def main(out: str):
    out = Path(out)
    rng = random.Random(0)
    data = out / "data_raw"
    data.mkdir(parents=True, exist_ok=True)
    labeled = [fake_row(i, rng.choice(["yes", "no", "maybe"]), rng) for i in range(80)]
    artificial = [fake_row(100 + i, rng.choice(["yes", "no"]), rng) for i in range(80)]
    artificial.append(dict(labeled[0]))  # deliberate overlap: must be dropped by the leakage filter
    (data / "pqa_labeled.jsonl").write_text("\n".join(json.dumps(r) for r in labeled))
    (data / "pqa_artificial.jsonl").write_text("\n".join(json.dumps(r) for r in artificial))

    corpus = [json.dumps(r) for r in labeled + artificial] + [
        "Answer: yes Answer: no Answer: maybe system user assistant Abstract Question Explain reasoning"
    ] * 50
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>", unk_token="<unk>"
    )
    tok.chat_template = CHAT_TEMPLATE
    model_dir = out / "tiny-model"
    tok.save_pretrained(model_dir)
    cfg = Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True,
    )
    Qwen2ForCausalLM(cfg).save_pretrained(model_dir)
    print(model_dir, data)


if __name__ == "__main__":
    main(sys.argv[1])
