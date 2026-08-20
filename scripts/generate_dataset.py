#!/usr/bin/env python3
"""Expand seed pairs + templates into train/val/test JSONL.

Split is by unique English sentence so the same source never appears in
both train and test (Gujarati and Hindi of one sentence stay together).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ROOT / "data" / "seed.jsonl"
VOCAB_PATH = ROOT / "data" / "vocab.json"
OUT_DIR = ROOT / "data" / "splits"

# Templates keep English nouns and convert grammar. Spellings match
# data/romanisation_rules.md — do not introduce che/chhe variants here.
PLURAL_TEMPLATES = [
    {
        "en": "these are the {noun}",
        "gu": "Aa badha {noun} che",
        "hi": "Yeh sab {noun} hain",
    },
    {
        "en": "where are the {noun}",
        "gu": "{noun_cap} kyaan che?",
        "hi": "{noun_cap} kahan hain?",
    },
    {
        "en": "I want {noun}",
        "gu": "Mane {noun} joiye",
        "hi": "Mujhe {noun} chahiye",
    },
    {
        "en": "do you have {noun}",
        "gu": "Tame {noun} rakho chho?",
        "hi": "Aapke paas {noun} hain?",
    },
    {
        "en": "please show me the {noun}",
        "gu": "Please mane {noun} batavo",
        "hi": "Please mujhe {noun} dikhao",
    },
    {
        "en": "we have {noun}",
        "gu": "Amare {noun} che",
        "hi": "Hamare paas {noun} hain",
    },
    {
        "en": "search for {noun}",
        "gu": "{noun_cap} search karo",
        "hi": "{noun_cap} search karo",
    },
    {
        "en": "add {noun} to cart",
        "gu": "{noun_cap} ne cart ma add karo",
        "hi": "{noun_cap} ko cart me add karo",
    },
    {
        "en": "{noun} are out of stock",
        "gu": "{noun_cap} stock ma nathi",
        "hi": "{noun_cap} stock me nahi hain",
    },
    {
        "en": "{noun} are in stock",
        "gu": "{noun_cap} stock ma che",
        "hi": "{noun_cap} stock me hain",
    },
    {
        "en": "buy {noun}",
        "gu": "{noun_cap} kharido",
        "hi": "{noun_cap} kharido",
    },
    {
        "en": "I don't want {noun}",
        "gu": "Mane {noun} nathi joiye",
        "hi": "Mujhe {noun} nahi chahiye",
    },
    {
        "en": "send me the {noun}",
        "gu": "Mane {noun} moklo",
        "hi": "Mujhe {noun} bhejo",
    },
    {
        "en": "I like these {noun}",
        "gu": "Mane aa {noun} game che",
        "hi": "Mujhe yeh {noun} pasand hain",
    },
    {
        "en": "are the {noun} cheap",
        "gu": "{noun_cap} cheap che?",
        "hi": "Kya {noun} cheap hain?",
    },
    {
        "en": "the {noun} are good",
        "gu": "{noun_cap} sara che",
        "hi": "{noun_cap} acche hain",
    },
    {
        "en": "the {noun} are not good",
        "gu": "{noun_cap} sara nathi",
        "hi": "{noun_cap} acche nahi hain",
    },
    {
        "en": "please pack the {noun}",
        "gu": "Please {noun} pack karo",
        "hi": "Please {noun} pack karo",
    },
    {
        "en": "remove {noun} from cart",
        "gu": "{noun_cap} ne cart mathi remove karo",
        "hi": "{noun_cap} ko cart se remove karo",
    },
    {
        "en": "I need {noun}",
        "gu": "Mane {noun} joiye",
        "hi": "Mujhe {noun} chahiye",
    },
]

SINGULAR_TEMPLATES = [
    {
        "en": "this is a {noun}",
        "gu": "Aa ek {noun} che",
        "hi": "Yeh ek {noun} hai",
    },
    {
        "en": "where is the {noun}",
        "gu": "{noun_cap} kyaan che?",
        "hi": "{noun_cap} kahan hai?",
    },
    {
        "en": "I want a {noun}",
        "gu": "Mane {noun} joiye",
        "hi": "Mujhe {noun} chahiye",
    },
    {
        "en": "the {noun} is new",
        "gu": "{noun_cap} navo che",
        "hi": "{noun_cap} naya hai",
    },
    {
        "en": "the {noun} is not new",
        "gu": "{noun_cap} navo nathi",
        "hi": "{noun_cap} naya nahi hai",
    },
    {
        "en": "is this {noun} cheap",
        "gu": "Aa {noun} cheap che?",
        "hi": "Kya yeh {noun} cheap hai?",
    },
    {
        "en": "this {noun} is good",
        "gu": "Aa {noun} saru che",
        "hi": "Yeh {noun} accha hai",
    },
    {
        "en": "this {noun} is not good",
        "gu": "Aa {noun} saru nathi",
        "hi": "Yeh {noun} accha nahi hai",
    },
    {
        "en": "buy this {noun}",
        "gu": "Aa {noun} kharido",
        "hi": "Yeh {noun} kharido",
    },
    {
        "en": "please give me a {noun}",
        "gu": "Please mane {noun} aapo",
        "hi": "Please mujhe {noun} do",
    },
    {
        "en": "I need a {noun}",
        "gu": "Mane {noun} joiye",
        "hi": "Mujhe {noun} chahiye",
    },
    {
        "en": "add this {noun} to cart",
        "gu": "Aa {noun} ne cart ma add karo",
        "hi": "Is {noun} ko cart me add karo",
    },
    {
        "en": "the {noun} is heavy",
        "gu": "{noun_cap} heavy che",
        "hi": "{noun_cap} heavy hai",
    },
    {
        "en": "this {noun} is for you",
        "gu": "Aa {noun} tamaru che",
        "hi": "Yeh {noun} aapka hai",
    },
    {
        "en": "is this {noun} new",
        "gu": "Aa {noun} navo che?",
        "hi": "Kya yeh {noun} naya hai?",
    },
]

ADJ_TEMPLATES = [
    {
        "en": "this is a {adj} {noun}",
        "gu": "Aa ek {adj} {noun} che",
        "hi": "Yeh ek {adj} {noun} hai",
    },
    {
        "en": "I want a {adj} {noun}",
        "gu": "Mane {adj} {noun} joiye",
        "hi": "Mujhe {adj} {noun} chahiye",
    },
    {
        "en": "the {noun} is {adj}",
        "gu": "{noun_cap} {adj} che",
        "hi": "{noun_cap} {adj} hai",
    },
    {
        "en": "do you have a {adj} {noun}",
        "gu": "Tame {adj} {noun} rakho chho?",
        "hi": "Aapke paas {adj} {noun} hai?",
    },
    {
        "en": "please show me a {adj} {noun}",
        "gu": "Please mane {adj} {noun} batavo",
        "hi": "Please mujhe {adj} {noun} dikhao",
    },
    {
        "en": "this {noun} is too {adj}",
        "gu": "Aa {noun} ghanu {adj} che",
        "hi": "Yeh {noun} bahut {adj} hai",
    },
    {
        "en": "I like this {adj} {noun}",
        "gu": "Mane aa {adj} {noun} game che",
        "hi": "Mujhe yeh {adj} {noun} pasand hai",
    },
    {
        "en": "buy the {adj} {noun}",
        "gu": "{adj_cap} {noun} kharido",
        "hi": "{adj_cap} {noun} kharido",
    },
]

NUMBER_TEMPLATES = [
    {
        "en": "I want {num_en} {noun}",
        "gu": "Mane {num_gu} {noun} joiye",
        "hi": "Mujhe {num_hi} {noun} chahiye",
    },
    {
        "en": "give me {num_en} {noun}",
        "gu": "Mane {num_gu} {noun} aapo",
        "hi": "Mujhe {num_hi} {noun} do",
    },
    {
        "en": "we have {num_en} {noun}",
        "gu": "Amare {num_gu} {noun} che",
        "hi": "Hamare paas {num_hi} {noun} hain",
    },
    {
        "en": "do you have {num_en} {noun}",
        "gu": "Tame {num_gu} {noun} rakho chho?",
        "hi": "Aapke paas {num_hi} {noun} hain?",
    },
    {
        "en": "please send {num_en} {noun}",
        "gu": "Please {num_gu} {noun} moklo",
        "hi": "Please {num_hi} {noun} bhejo",
    },
    {
        "en": "I need {num_en} {noun}",
        "gu": "Mane {num_gu} {noun} joiye",
        "hi": "Mujhe {num_hi} {noun} chahiye",
    },
]


def cap(word: str) -> str:
    return word[:1].upper() + word[1:] if word else word


def fill(template: str, **kwargs: str) -> str:
    return template.format(**kwargs)


def pair(language: str, english: str, romanised: str) -> dict[str, str]:
    return {
        "language": language,
        "english": english,
        "romanised": romanised,
    }


def expand(vocab: dict) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(language: str, english: str, romanised: str) -> None:
        key = (language, english)
        if key in seen:
            return
        seen.add(key)
        rows.append(pair(language, english, romanised))

    for noun in vocab["nouns_plural"]:
        noun_cap = cap(noun)
        for tmpl in PLURAL_TEMPLATES:
            add("gujarati", fill(tmpl["en"], noun=noun), fill(tmpl["gu"], noun=noun, noun_cap=noun_cap))
            add("hindi", fill(tmpl["en"], noun=noun), fill(tmpl["hi"], noun=noun, noun_cap=noun_cap))

    for noun in vocab["nouns_singular"]:
        noun_cap = cap(noun)
        for tmpl in SINGULAR_TEMPLATES:
            add("gujarati", fill(tmpl["en"], noun=noun), fill(tmpl["gu"], noun=noun, noun_cap=noun_cap))
            add("hindi", fill(tmpl["en"], noun=noun), fill(tmpl["hi"], noun=noun, noun_cap=noun_cap))

    # Adjective templates on a subset of singular nouns to stay in the 3k–8k band.
    adj_nouns = vocab["nouns_singular"][:25]
    for adj in vocab["adjectives"]:
        adj_cap = cap(adj)
        for noun in adj_nouns:
            noun_cap = cap(noun)
            for tmpl in ADJ_TEMPLATES:
                add(
                    "gujarati",
                    fill(tmpl["en"], adj=adj, noun=noun),
                    fill(tmpl["gu"], adj=adj, noun=noun, noun_cap=noun_cap, adj_cap=adj_cap),
                )
                add(
                    "hindi",
                    fill(tmpl["en"], adj=adj, noun=noun),
                    fill(tmpl["hi"], adj=adj, noun=noun, noun_cap=noun_cap, adj_cap=adj_cap),
                )

    num_nouns = vocab["nouns_plural"][:25]
    for num in vocab["numbers"]:
        for noun in num_nouns:
            for tmpl in NUMBER_TEMPLATES:
                add(
                    "gujarati",
                    fill(tmpl["en"], num_en=num["en"], noun=noun),
                    fill(tmpl["gu"], num_gu=num["gu"], noun=noun),
                )
                add(
                    "hindi",
                    fill(tmpl["en"], num_en=num["en"], noun=noun),
                    fill(tmpl["hi"], num_hi=num["hi"], noun=noun),
                )

    return rows


def load_seed(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_by_english(
    rows: list[dict[str, str]],
    seed: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["english"]].append(row)

    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)

    n = len(keys)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_keys = set(keys[:n_train])
    val_keys = set(keys[n_train : n_train + n_val])
    test_keys = set(keys[n_train + n_val :])

    def collect(key_set: set[str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for key in sorted(key_set):
            out.extend(grouped[key])
        return out

    return collect(train_keys), collect(val_keys), collect(test_keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed for the split")
    parser.add_argument("--max-pairs", type=int, default=8000, help="Cap total pairs after merge")
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    seed_rows = load_seed(SEED_PATH)
    generated = expand(vocab)

    # Gold seed first so it survives the cap.
    merged: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in seed_rows + generated:
        key = (row["language"], row["english"])
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)

    if len(merged) > args.max_pairs:
        # Keep all seed rows, sample the rest by English sentence.
        seed_keys = {row["english"] for row in seed_rows}
        extra = [row for row in merged if row["english"] not in seed_keys]
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in extra:
            grouped[row["english"]].append(row)
        keys = sorted(grouped)
        rng = random.Random(args.seed)
        rng.shuffle(keys)
        kept = list(seed_rows)
        for key in keys:
            if len(kept) >= args.max_pairs:
                break
            kept.extend(grouped[key])
        merged = kept[: args.max_pairs]

    train, val, test = split_by_english(merged, seed=args.seed)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    write_jsonl(OUT_DIR / "test.jsonl", test)

    print(f"seed pairs:      {len(seed_rows)}")
    print(f"generated extra: {len(generated)}")
    print(f"merged total:    {len(merged)}")
    print(f"unique English:  {len({row['english'] for row in merged})}")
    print(f"train: {len(train)}  val: {len(val)}  test: {len(test)}")
    print(f"wrote {OUT_DIR / 'train.jsonl'}")
    print(f"wrote {OUT_DIR / 'val.jsonl'}")
    print(f"wrote {OUT_DIR / 'test.jsonl'}")


if __name__ == "__main__":
    main()
