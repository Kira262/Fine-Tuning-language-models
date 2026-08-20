#!/usr/bin/env python3
"""Full SFT of Falcon-H1-Tiny-90M-Instruct on CPU.

Why full fine-tune, not LoRA:
  90M fits in laptop RAM. This task rewrites generation style
  (English → Gujlish/Hinglish). Falcon-H1 LoRA must skip conv1d and
  out_proj (Mamba kernel bypasses adapters), so LoRA would freeze too
  much of the hybrid mixer.

Why fp32:
  CPU AMP (bf16/fp16) is unreliable. Skip mamba-ssm / causal-conv1d;
  Transformers' PyTorch Mamba fallback runs on CPU.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from chat_format import MODEL_ID, to_messages  # noqa: E402

TOKENIZER_PROBE = ["badha", "che", "tamaru", "kyaan", "chahiye", "hain"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "splits" / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=ROOT / "data" / "splits" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "falcon-h1-tiny-romanised")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=50,
        help="Write a checkpoint every N optimizer steps.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Stop after N optimizer steps. -1 means use --epochs instead.",
    )
    return parser.parse_args()


def probe_tokenizer(tokenizer) -> None:
    print("Tokenizer fragmentation probe (English-centric vocab is expected):")
    for word in TOKENIZER_PROBE:
        pieces = tokenizer.tokenize(word)
        print(f"  {word!r:12} -> {pieces}")


def load_jsonl_as_prompt_completion(path: Path, tokenizer):
    """Build prompt/completion rows so TRL can mask the prompt.

    Falcon-H1's chat template has no `{% generation %}` markers, so
    `assistant_only_loss` cannot be patched. Prompt-completion format
    still trains only on the romanised target.
    """
    dataset = load_dataset("json", data_files=str(path), split="train")

    def attach(example):
        prompt = tokenizer.apply_chat_template(
            to_messages(example["language"], example["english"]),
            add_generation_prompt=True,
            tokenize=False,
        )
        # Match the Instruct template: assistant content, newline, <|im_end|>.
        eos = tokenizer.eos_token or ""
        completion = example["romanised"].strip() + "\n" + eos
        return {"prompt": prompt, "completion": completion}

    return dataset.map(attach, remove_columns=dataset.column_names)


def make_sft_config(args: argparse.Namespace) -> SFTConfig:
    # Transformers 5.x dropped warmup_ratio. warmup_steps may be an int, or a
    # float in [0, 1) meaning "this fraction of total steps".
    kwargs = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        "logging_steps": args.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 4,
        "bf16": False,
        "fp16": False,
        "max_length": args.max_length,
        # Falcon chat template cannot use assistant_only_loss (no {% generation %}
        # markers). Prompt-completion rows + this flag mask the user prompt.
        "completion_only_loss": True,
        "assistant_only_loss": False,
        "dataloader_num_workers": 0,
        "report_to": "none",
        "seed": 42,
        "use_cpu": True,
        "gradient_checkpointing": False,
        # Off so save_steps can be smaller than eval_steps.
        "load_best_model_at_end": False,
    }
    if args.max_steps > 0:
        kwargs["max_steps"] = args.max_steps
    valid = {item.name for item in fields(SFTConfig)}
    dropped = sorted(key for key in kwargs if key not in valid)
    if dropped:
        print(f"SFTConfig dropped unknown args for this TRL version: {dropped}")
    return SFTConfig(**{key: value for key, value in kwargs.items() if key in valid})


def make_trainer(model, tokenizer, sft_config, train_dataset, eval_dataset) -> SFTTrainer:
    kwargs = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
    }
    try:
        return SFTTrainer(**kwargs)
    except TypeError:
        kwargs.pop("processing_class")
        kwargs["tokenizer"] = tokenizer
        return SFTTrainer(**kwargs)


def main() -> None:
    args = parse_args()
    if not args.train_file.exists():
        raise SystemExit(
            f"Missing {args.train_file}. Run: python scripts/generate_dataset.py"
        )

    print(f"Loading tokenizer and model: {args.model_id}")
    if Path(args.model_id).exists():
        print("Continuing from local weights with a fresh optimizer/scheduler.")
        print("(A full HF resume would keep the old cosine LR, which is already ~0.)")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    probe_tokenizer(tokenizer)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
    model.config.use_cache = False
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params:,} (full fine-tune)")

    train_dataset = load_jsonl_as_prompt_completion(args.train_file, tokenizer)
    eval_dataset = load_jsonl_as_prompt_completion(args.val_file, tokenizer)
    print(f"train rows: {len(train_dataset)}  val rows: {len(eval_dataset)}")
    print("Example prompt:\n", train_dataset[0]["prompt"])
    print("Example completion:\n", train_dataset[0]["completion"])

    sft_config = make_sft_config(args)
    trainer = make_trainer(model, tokenizer, sft_config, train_dataset, eval_dataset)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
