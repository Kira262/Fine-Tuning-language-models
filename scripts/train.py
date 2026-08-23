#!/usr/bin/env python3
"""Full SFT of SmolLM2-135M-Instruct on NVIDIA GPU (RTX 3050/3060).

GPU only. SmolLM2 is a Llama transformer; SDPA fused attention needs CUDA.
Do not use Falcon-H1 CPU checkpoints with this script.

Why full fine-tune, not LoRA:
  135M fits in 4GB VRAM. This task rewrites generation style
  (English → Gujlish/Hinglish). Full SFT is simpler and uses the GPU.

Why fp32 master weights + bf16/fp16 compute:
  GradScaler (fp16 AMP) cannot unscale FP16 gradients. Keep parameters
  in fp32 and let the Trainer autocast the forward/backward. Ampere
  (RTX 3050) uses bf16 when PyTorch reports it; otherwise fp16.
"""

from __future__ import annotations

import argparse
import json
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
from runtime import assert_on_cuda, configure_cuda, describe_device, training_precision  # noqa: E402

TOKENIZER_PROBE = ["badha", "che", "tamaru", "kyaan", "chahiye", "hain"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="HF id or a finished local checkpoint. Use a local checkpoint to continue SFT with a fresh optimizer/LR.",
    )
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "splits" / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=ROOT / "data" / "splits" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "smollm2-135m-romanised")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    # Catalog listings in the current splits are long; 512 would truncate them.
    parser.add_argument("--max-length", type=int, default=1536)
    # Seq 1536 on a 4GB 3050: batch 4 usually fits. OOM → --batch-size 2 or 1.
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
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
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Resume an interrupted run only (keeps optimizer and cosine LR). Do not use after a finished run — LR is already ~0. To continue on new data, pass the checkpoint as --model-id instead.",
    )
    return parser.parse_args()


def probe_tokenizer(tokenizer) -> None:
    print("Tokenizer fragmentation probe (English-centric vocab is expected):")
    for word in TOKENIZER_PROBE:
        pieces = tokenizer.tokenize(word)
        print(f"  {word!r:12} -> {pieces}")


def load_jsonl_as_prompt_completion(path: Path, tokenizer):
    """Build prompt/completion rows so TRL can mask the prompt.

    SmolLM2's chat template has no `{% generation %}` markers, so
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


def make_sft_config(args: argparse.Namespace, precision: dict) -> SFTConfig:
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
        **precision,
        "max_length": args.max_length,
        # SmolLM2 chat template cannot use assistant_only_loss (no {% generation %}
        # markers). Prompt-completion rows + this flag mask the user prompt.
        "completion_only_loss": True,
        "assistant_only_loss": False,
        "report_to": "none",
        "seed": 42,
        # Collate can use a couple of CPU workers; every forward/backward is CUDA.
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "gradient_checkpointing": False,
        # Off so save_steps can be smaller than eval_steps.
        "load_best_model_at_end": False,
        "use_cpu": False,
        "no_cuda": False,
    }
    if args.max_steps > 0:
        kwargs["max_steps"] = args.max_steps
    valid = {item.name for item in fields(SFTConfig)}
    dropped = sorted(key for key in kwargs if key not in valid)
    if dropped:
        print(f"SFTConfig dropped unknown args for this TRL version: {dropped}")
    return SFTConfig(**{key: value for key, value in kwargs.items() if key in valid})


def refuse_finished_resume(path: Path) -> None:
    """A completed run has LR ~0. Continuing on new data must use --model-id."""
    state_file = path / "trainer_state.json"
    if not state_file.exists():
        return
    state = json.loads(state_file.read_text(encoding="utf-8"))
    global_step = int(state.get("global_step") or 0)
    max_steps = int(state.get("max_steps") or -1)
    if max_steps > 0 and global_step >= max_steps:
        raise SystemExit(
            f"{path} already finished ({global_step}/{max_steps} steps). "
            "Do not use --resume-from-checkpoint — the cosine LR is already ~0. "
            "Pass that folder as --model-id and train on train_continue.jsonl "
            "so a new optimizer starts and old skills are replayed."
        )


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
    configure_cuda()
    print(f"CUDA device: {describe_device()}")

    precision = training_precision()
    if precision.get("use_cpu"):
        raise SystemExit("CUDA is not available. SmolLM2 training is GPU-only.")
    print(f"Mixed precision: {precision}")

    if not args.train_file.exists():
        raise SystemExit(
            f"Missing {args.train_file}. Run: python scripts/generate_dataset.py"
        )

    print(f"Loading tokenizer and model: {args.model_id}")
    resume = None
    if args.resume_from_checkpoint is not None:
        refuse_finished_resume(args.resume_from_checkpoint)
        resume = str(args.resume_from_checkpoint)
        print(f"Resuming optimizer/scheduler from {args.resume_from_checkpoint}")
    elif Path(args.model_id).exists():
        print("Continuing from local weights with a fresh optimizer/scheduler.")
        print("(A full HF resume would keep the old cosine LR, which is already ~0.)")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    probe_tokenizer(tokenizer)

    # FP32 master weights on CUDA. Loading in fp16 + Trainer fp16=True makes
    # GradScaler raise: ValueError: Attempting to unscale FP16 gradients.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            low_cpu_mem_usage=True,
        )
    model = model.to(device="cuda", dtype=torch.float32)
    model.config.use_cache = False
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    assert_on_cuda(model, "train model")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params:,} (full fine-tune)")

    train_dataset = load_jsonl_as_prompt_completion(args.train_file, tokenizer)
    eval_dataset = load_jsonl_as_prompt_completion(args.val_file, tokenizer)
    print(f"train rows: {len(train_dataset)}  val rows: {len(eval_dataset)}")
    print("Example prompt:\n", train_dataset[0]["prompt"])
    print("Example completion:\n", train_dataset[0]["completion"][:400], "...")

    sft_config = make_sft_config(args, precision)
    trainer = make_trainer(model, tokenizer, sft_config, train_dataset, eval_dataset)
    assert_on_cuda(trainer.model, "trainer model")
    trainer.train(resume_from_checkpoint=resume)
    assert_on_cuda(trainer.model, "trainer model after train")
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
