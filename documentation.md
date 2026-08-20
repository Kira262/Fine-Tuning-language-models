# Fine-tune Falcon-H1-Tiny for English → romanised Gujarati/Hindi

This repo trains [tiiuae/Falcon-H1-Tiny-90M-Instruct](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct) to map English into **code-mixed romanised** Gujarati (Gujlish) or Hindi (Hinglish).

Example:

- English: `these are the products`
- Gujarati: `Aa badha products che`
- Hindi: `Yeh sab products hain`

That is not Devanagari/Gujarati-script translation. Grammar words become romanised Indic; product names stay English. One 90M checkpoint handles both languages via a short tag in the user message.

```
User: Gujarati: these are the products
Assistant: Aa badha products che
```

## Why this model, and why full SFT on CPU

Falcon-H1-Tiny is ~90M parameters (hybrid Transformer + Mamba). At this size the model has almost no Gujlish/Hinglish knowledge. Quality comes from a **consistent parallel dataset**, not from “world knowledge”.

Full fine-tune, not LoRA:

- 90M fits in laptop RAM (~360MB fp32 weights, plus AdamW states).
- The task rewrites generation style. Official Falcon-H1 LoRA must **exclude `conv1d` and `out_proj`** because the Mamba kernel bypasses those adapters. That freezes too much of the mixer for a new “language”.
- CPU only: use **fp32**. Do **not** install `mamba-ssm` or `causal-conv1d` (CUDA kernels). Transformers already has a PyTorch Mamba fallback.

Expect a few thousand short sentences and 3 epochs to take **1–4 hours** on a laptop CPU.

Spelling must be locked. If the data mixes `che` and `chhe`, a 90M model oscillates. See [data/romanisation_rules.md](data/romanisation_rules.md).

The English-centric tokenizer will chop words like `badha` and `tamaru`. That is expected. Training prints a tokenisation probe so you can see it. Consistent spelling still lets SFT learn the mapping.

## Layout

```
data/romanisation_rules.md   spelling contract
data/seed.jsonl              hand-written gold pairs
data/vocab.json              nouns / adjectives / numbers for templates
data/splits/*.jsonl          train / val / test (generated)
scripts/generate_dataset.py
scripts/train.py
scripts/infer.py
scripts/eval.py
scripts/chat_format.py       shared prompt format
```

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the model download is gated, accept the Falcon-LLM license on the [model card](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct) and run `huggingface-cli login`.

## 2. Generate data

```bash
python scripts/generate_dataset.py
```

This merges gold seed pairs with template expansions, caps at 8k pairs, and splits **by unique English sentence** (80/10/10) so the same source never sits in both train and test. Gujarati and Hindi of one English sentence stay in the same split.

JSONL schema:

```json
{"language": "gujarati", "english": "these are the products", "romanised": "Aa badha products che"}
```

To grow the set later: add gold lines to `data/seed.jsonl` (matching the rules file), or add nouns to `data/vocab.json`, then regenerate.

## 3. Train

```bash
python scripts/train.py
```

What the script does:

1. Loads the Instruct checkpoint in fp32 on CPU.
2. Prints how `badha`, `che`, `tamaru`, … are tokenised.
3. Wraps each row as chat `messages` (`Gujarati: …` / `Hindi: …`).
4. Runs Hugging Face TRL `SFTTrainer` for **full** SFT.

Defaults (override with flags):

- learning rate `1e-4`, cosine schedule, 5% warmup
- 3 epochs, batch size 1, gradient accumulation 8
- `max_length=128` (these sentences are short; longer context only slows CPU)
- `completion_only_loss=True` when your TRL version supports it, so the loss is on the assistant span, not the user prompt

Checkpoint directory: `checkpoints/falcon-h1-tiny-romanised`.

Stop early if validation loss rises — 90M memorizes fast.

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
python scripts/eval.py
```

Reports strict exact match, lowercased exact match, chrF, and language-leak rows (Gujarati output using `hai`/`hain`, or Hindi using `che`). A realistic first target on held-out **templates** is **chrF around 50–70**. Exact match will be lower because several romanisations can be valid.

`--limit 50` is useful for a smoke test. Predictions are written to `outputs/test_predictions.jsonl`.

## If outputs are still English or garbled

Typical causes, in order:

1. Inconsistent target spelling in the data (`che` vs `chhe`).
2. Learning rate too high (drop toward `2e-5`).
3. TRL trained on the full prompt instead of the assistant span (check that `completion_only_loss` was accepted).
4. Too few gold-style examples for a pattern you care about — add seed rows, do not dump noisier synthetic data first.

Do not switch to LoRA or ByT5 until this SFT recipe has a clean val curve and you have looked at `outputs/test_predictions.jsonl`.
