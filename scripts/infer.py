#!/usr/bin/env python3
"""Run the fine-tuned SmolLM2 checkpoint on one sentence or in a loop (CUDA).

Prompt format must match training:

    Gujarati: these are the products
    Hindi: these are the products
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from chat_format import MODEL_ID, to_messages  # noqa: E402
from runtime import configure_cuda, inference_dtype, load_causal_lm  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "smollm2-135m-romanised-natural"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.exists() else MODEL_ID),
        help="Local checkpoint directory or Hugging Face model id",
    )
    parser.add_argument("--language", choices=["gujarati", "hindi"], default="gujarati")
    parser.add_argument("--text", default=None, help="English sentence. Omit for interactive mode.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    return parser.parse_args()


def load_model(model_id: str):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This GPU pack requires an NVIDIA GPU.")
    configure_cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = inference_dtype(force_cpu=False)
    model = load_causal_lm(model_id, dtype, torch.device("cuda"))
    model.eval()
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, model


def generate(tokenizer, model, language: str, english: str, max_new_tokens: int) -> str:
    messages = to_messages(language, english)
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()
    print(f"Loading {args.model}")
    tokenizer, model = load_model(args.model)

    if args.text is not None:
        print(generate(tokenizer, model, args.language, args.text, args.max_new_tokens))
        return

    print("Interactive mode. Type an English sentence, or 'quit'.")
    print("Prefix with 'hindi:' or 'gujarati:' to switch language for one line.")
    language = args.language
    while True:
        try:
            raw = input(f"[{language}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw or raw.lower() in {"quit", "exit"}:
            break
        lower = raw.lower()
        if lower.startswith("hindi:"):
            language = "hindi"
            raw = raw.split(":", 1)[1].strip()
        elif lower.startswith("gujarati:"):
            language = "gujarati"
            raw = raw.split(":", 1)[1].strip()
        if not raw:
            continue
        print(generate(tokenizer, model, language, raw, args.max_new_tokens))


if __name__ == "__main__":
    main()
