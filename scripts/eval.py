#!/usr/bin/env python3
"""Held-out exact match + chrF for the romanised converter (CUDA)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from chat_format import MODEL_ID, to_messages  # noqa: E402
from runtime import configure_cuda, describe_device, inference_dtype, load_causal_lm  # noqa: E402

CONTINUE_CHECKPOINT = ROOT / "checkpoints" / "smollm2-135m-romanised-continue"
NATURAL_CHECKPOINT = ROOT / "checkpoints" / "smollm2-135m-romanised-natural"
if CONTINUE_CHECKPOINT.exists():
    DEFAULT_CHECKPOINT = CONTINUE_CHECKPOINT
elif NATURAL_CHECKPOINT.exists():
    DEFAULT_CHECKPOINT = NATURAL_CHECKPOINT
else:
    DEFAULT_CHECKPOINT = Path(MODEL_ID)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.exists() else MODEL_ID),
    )
    parser.add_argument("--test-file", type=Path, default=ROOT / "data" / "splits" / "test.jsonl")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1536,
        help="Catalog listings are long; 512 would truncate them.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all)")
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=ROOT / "outputs" / "test_predictions.jsonl",
    )
    return parser.parse_args()


def normalize(text: str) -> str:
    return " ".join(text.strip().split())


def token_prf(pred: str, gold: str) -> tuple[float, float, float]:
    """Unigram precision / recall / F1 on whitespace tokens (case-insensitive)."""
    pred_toks = normalize(pred).lower().split()
    gold_toks = normalize(gold).lower().split()
    if not pred_toks and not gold_toks:
        return 1.0, 1.0, 1.0
    if not pred_toks or not gold_toks:
        return 0.0, 0.0, 0.0
    overlap = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    if precision + recall == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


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
    configure_cuda()
    print(f"Eval device: {describe_device()}")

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
    dtype = inference_dtype()
    model = load_causal_lm(args.model, dtype, torch.device("cuda"))
    model.eval()
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    chrf = CHRF()
    lowered = 0
    chrf_sum = 0.0
    leak_hits = 0
    f1_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0
    per_lang: dict[str, dict[str, float]] = {}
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
            exact_l = normalize(pred).lower() == normalize(gold).lower()
            if exact_l:
                lowered += 1
            precision, recall, f1 = token_prf(pred, gold)
            precision_sum += precision
            recall_sum += recall
            f1_sum += f1
            chrf_score = chrf.sentence_score(pred, [gold]).score
            chrf_sum += chrf_score

            if language_leak(row["language"], pred):
                leak_hits += 1

            lang = row["language"]
            stats = per_lang.setdefault(
                lang, {"n": 0.0, "acc": 0.0, "f1": 0.0, "chrf": 0.0}
            )
            stats["n"] += 1
            stats["acc"] += 1.0 if exact_l else 0.0
            stats["f1"] += f1
            stats["chrf"] += chrf_score

            record = {
                **row,
                "prediction": pred,
                "exact_match": exact_l,
                "token_precision": precision,
                "token_recall": recall,
                "token_f1": f1,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 5 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)}")

    n = max(len(rows), 1)
    print(f"examples:            {len(rows)}")
    print(f"accuracy (exact):    {lowered / n:.3f}")
    print(f"token precision:     {precision_sum / n:.3f}")
    print(f"token recall:        {recall_sum / n:.3f}")
    print(f"token F1:            {f1_sum / n:.3f}")
    print(f"chrF:                {chrf_sum / n:.2f}")
    print(f"language-leak rows:  {leak_hits}")
    for lang, stats in sorted(per_lang.items()):
        count = max(stats["n"], 1.0)
        print(
            f"  {lang}: accuracy={stats['acc'] / count:.3f}  "
            f"F1={stats['f1'] / count:.3f}  chrF={stats['chrf'] / count:.2f}  "
            f"n={int(stats['n'])}"
        )
    print(f"wrote {args.predictions_out}")


if __name__ == "__main__":
    main()
