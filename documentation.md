# Fine-tune SmolLM2-135M for English → romanised Gujarati/Hindi

This repo trains [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) to map English into **code-mixed romanised** Gujarati (Gujlish) or Hindi (Hinglish).

Example:

- English: `these are the products`
- Gujarati: `Aa badha products che`
- Hindi: `Yeh sab products hain`

That is not Devanagari/Gujarati-script translation. Grammar words become romanised Indic; product names stay English. One 135M checkpoint handles both languages via a short tag in the user message.

```
User: Gujarati: these are the products
Assistant: Aa badha products che
```

## Why this model, and why full SFT on GPU

SmolLM2-135M is a **Llama transformer decoder** (~135M, Apache-2.0). At this size the model has almost no Gujlish/Hinglish knowledge. Quality comes from a **consistent parallel dataset**, not from “world knowledge”.

Full fine-tune, not LoRA:

- 135M fits easily on an RTX 3050 (4GB). fp32 master weights plus AdamW still leave headroom for batch 16.
- The task rewrites generation style; full SFT updates every layer.
- GPU: **bf16** on Ampere (RTX 3050) when PyTorch reports it, otherwise **fp16**, with **SDPA** fused attention. There is no CPU path.

On an RTX 3050, a few thousand short sentences and 3 epochs should take **minutes**, not hours. If you OOM, drop `--batch-size` to 8.

Spelling must be locked. If the data mixes `che` and `chhe`, a 135M model oscillates. See [data/romanisation_rules.md](data/romanisation_rules.md).

The English-centric tokenizer will chop words like `badha` and `tamaru`. That is expected. Training prints a tokenisation probe so you can see it. Consistent spelling still lets SFT learn the mapping.

Do **not** load old Falcon-H1 checkpoints (`checkpoints/falcon-h1-tiny-romanised*`). Those weights are a different architecture.

## Layout

```
data/romanisation_rules.md   spelling contract (including conversational fillers)
data/seed.jsonl              hand-written gold pairs
data/natural_seed.jsonl      ~1000 conversational English sentences (Gujlish + Hinglish)
data/vocab.json              nouns / adjectives / numbers for templates
data/splits/*.jsonl          train / val / test (generated)
scripts/generate_dataset.py
scripts/train.py
scripts/infer.py
scripts/eval.py
scripts/chat_format.py       shared prompt format
```

## 1. Environment

Confirm WSL can see the GPU: `nvidia-smi`. Then install a **CUDA** PyTorch build (plain `pip install torch` is often CPU-only):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Use `cu121` instead of `cu124` if that matches the CUDA version your driver exposes.

## 2. Generate data

```bash
python scripts/generate_dataset.py
```

This merges gold seed pairs, conversational `natural_seed.jsonl` rows, catalog templates, and short expansions. It caps at 12k pairs and splits **by unique English sentence** (80/10/10) so the same source never sits in both train and test. Gujarati and Hindi of one English sentence stay in the same split. Seed, natural, and catalog rows are protected so the cap cannot drop them.

JSONL schema:

```json
{"language": "gujarati", "english": "these are the products", "romanised": "Aa badha products che"}
```

To grow the set later: add gold lines to `data/seed.jsonl` or `data/natural_seed.jsonl` (matching the rules file), or add nouns to `data/vocab.json`, then regenerate.

## 3. Train

```bash
python scripts/train.py
```

What the script does:

1. Loads the Instruct checkpoint (fp32 master weights) and trains with bf16/fp16 + SDPA on CUDA.
2. Prints how `badha`, `che`, `tamaru`, … are tokenised.
3. Wraps each row as chat `messages` (`Gujarati: …` / `Hindi: …`).
4. Runs Hugging Face TRL `SFTTrainer` for **full** SFT.

Defaults (override with flags):

- learning rate `1e-4`, cosine schedule, 5% warmup
- 3 epochs, batch size 4, gradient accumulation 4 (effective batch 16)
- `max_length=1536` (catalog listings are long; 512 would truncate them)
- `completion_only_loss=True` when your TRL version supports it, so the loss is on the assistant span, not the user prompt
- CUDA required; there is no `--cpu` flag

Checkpoint directory: `checkpoints/smollm2-135m-romanised`.

To continue from `checkpoint-800` after adding natural conversational data, load those weights with a **fresh** optimizer (cosine LR is already ~0 if you `--resume-from-checkpoint`):

```bash
python scripts/generate_dataset.py
python scripts/train.py \
  --model-id checkpoints/smollm2-135m-romanised-long/checkpoint-800 \
  --output-dir checkpoints/smollm2-135m-romanised-natural \
  --lr 5e-5 \
  --max-steps 900 \
  --save-steps 150
```

If 1536-token batches OOM on 4GB, pass `--batch-size 2` or `--batch-size 1`.

Stop early if validation loss rises — 135M memorizes fast.

## 4. Infer

After training:

```bash
python scripts/infer.py --language gujarati --text "where are the products"
python scripts/infer.py --language hindi --text "where are the products"
python scripts/infer.py
```

The last command is interactive. Prefix a line with `hindi:` or `gujarati:` to switch language.

If no checkpoint exists yet, `--model` defaults to the base Hugging Face id so you can see the untrained behaviour.

## 5. Eval

```bash
python scripts/eval.py --model checkpoints/smollm2-135m-romanised-natural
```

Reports strict exact match, lowercased exact match, chrF, and language-leak rows (Gujarati output using `hai`/`hain`, or Hindi using `che`). A realistic first target on held-out **templates** is **chrF around 50–70**. Exact match will be lower because several romanisations can be valid.

`--limit 50` is useful for a smoke test. Predictions are written to `outputs/test_predictions.jsonl`.

## If outputs are still English or garbled

Typical causes, in order:

1. Inconsistent target spelling in the data (`che` vs `chhe`).
2. Learning rate too high (drop toward `2e-5`).
3. TRL trained on the full prompt instead of the assistant span (check that `completion_only_loss` was accepted).
4. Too few gold-style examples for a pattern you care about — add seed rows, do not dump noisier synthetic data first.

Do not switch to LoRA until this SFT recipe has a clean val curve and you have looked at `outputs/test_predictions.jsonl`.
