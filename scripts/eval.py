#!/usr/bin/env python3
"""Held-out exact match + chrF for the romanised converter (CUDA)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from sacrebleu.metrics import CHRF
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
    )
    parser.add_argument("--test-file", type=Path, default=ROOT / "data" / "splits" / "test.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all)")
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=ROOT / "outputs" / "test_predictions.jsonl",
    )
    return parser.parse_args()


def normalize(text: str) -> str:
    return " ".join(text.strip().split())


def language_leak(language: str, pred: str) -> bool:
    """True if Gujarati output looks Hindi (hai/hain) or vice versa (che)."""
    padded = f" {pred.lower().strip()} "
    if language == "gujarati":
        return any(token in padded for token in (" hain ", " hain?", " hai ", " hai?"))
    if language == "hindi":
        return any(token in padded for token in (" che ", " che?"))
    return False


def load_rows(path: Path, limit: int) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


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
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This GPU pack requires an NVIDIA GPU.")

    configure_cuda()

    args = parse_args()
    if not args.test_file.exists():
        raise SystemExit(
            f"Missing {args.test_file}. Run: python scripts/generate_dataset.py"
        )

    rows = load_rows(args.test_file, args.limit)
    print(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = inference_dtype(force_cpu=False)
    model = load_causal_lm(args.model, dtype, torch.device("cuda"))
    model.eval()
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    chrf = CHRF()
    strict = 0
    lowered = 0
    chrf_sum = 0.0
    leak_hits = 0
    args.predictions_out.parent.mkdir(parents=True, exist_ok=True)

    with args.predictions_out.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows, start=1):
            pred = generate(
                tokenizer,
                model,
                row["language"],
                row["english"],
                args.max_new_tokens,
            )
            gold = row["romanised"]
            if normalize(pred) == normalize(gold):
                strict += 1
            if normalize(pred).lower() == normalize(gold).lower():
                lowered += 1
            chrf_sum += chrf.sentence_score(pred, [gold]).score

            if language_leak(row["language"], pred):
                leak_hits += 1

            record = {**row, "prediction": pred}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)}")

    n = max(len(rows), 1)
    print(f"examples:            {len(rows)}")
    print(f"exact match (strict): {strict / n:.3f}")
    print(f"exact match (lower):  {lowered / n:.3f}")
    print(f"chrF:                 {chrf_sum / n:.2f}")
    print(f"language-leak rows:   {leak_hits}")
    print(f"wrote {args.predictions_out}")
    print("First-pass target from the plan: chrF around 50–70 on held-out templates.")


if __name__ == "__main__":
    main()
