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
NATURAL_PATH = ROOT / "data" / "natural_seed.jsonl"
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

COMPOUND_TEMPLATES = [
    {
        "en": "I want to buy {num1_en} {noun1} and {num2_en} {noun2}",
        "gu": "Mane {num1_gu} {noun1} ane {num2_gu} {noun2} joiye. Please available items batavo",
        "hi": "Mujhe {num1_hi} {noun1} aur {num2_hi} {noun2} chahiye. Please available items dikhao",
    },
    {
        "en": "I want to buy {num1_en} {noun1} and {num2_en} {noun2} can you show me the available products?",
        "gu": "Mane {num1_gu} {noun1} ane {num2_gu} {noun2} joiye\n\nPlease available items batavo",
        "hi": "Mujhe {num1_hi} {noun1} aur {num2_hi} {noun2} chahiye\n\nPlease available items dikhao",
    },
]

# Number + colour adjective + noun, plus a choice question. Keep this
# cartesian product small: colours and clothing nouns only.
COMPOUND_ADJ_TEMPLATES = [
    {
        "en": "we have {num1_en} {adj1} {noun1} and {num2_en} {adj2} {noun2}, which one would you like",
        "gu": "Amare {num1_gu} {adj1} {noun1} ane {num2_gu} {adj2} {noun2} che. Tamne kayu pasand che?",
        "hi": "Hamare paas {num1_hi} {adj1} {noun1} aur {num2_hi} {adj2} {noun2} hain. Aapko kaunsa pasand hai?",
    },
    {
        "en": "the product has {num1_en} {adj1} {noun1} and {num2_en} {adj2} {noun2} which one would you like",
        "gu": "Aa product ma {num1_gu} {adj1} {noun1} ane {num2_gu} {adj2} {noun2} che. Tamne kayu pasand che?",
        "hi": "Is product me {num1_hi} {adj1} {noun1} aur {num2_hi} {adj2} {noun2} hain. Aapko kaunsa pasand hai?",
    },
    {
        "en": "the product have {num1_en} {adj1} {noun1} and {num2_en} {adj2} {noun2} which one would you like",
        "gu": "Aa product ma {num1_gu} {adj1} {noun1} ane {num2_gu} {adj2} {noun2} che. Tamne kayu pasand che?",
        "hi": "Is product me {num1_hi} {adj1} {noun1} aur {num2_hi} {adj2} {noun2} hain. Aapko kaunsa pasand hai?",
    },
]

COMPOUND_ADJ_NOUNS = ["bracelets", "pants", "trousers", "kurtas", "shirts"]
COMPOUND_ADJ_COLORS = ["red", "blue", "black", "white"]
COMPOUND_ADJ_DIGIT_NUMS = [
    {"en": "2", "gu": "2", "hi": "2"},
    {"en": "3", "gu": "3", "hi": "3"},
    {"en": "5", "gu": "5", "hi": "5"},
]


def catalog_variants(prefix: str, colors: list[str], groups: list[str], sizes: list[str]) -> str:
    lines: list[str] = []
    sku_n = 1
    for group in groups[:2]:
        lines.append(f"  [{group}]")
        for j, color in enumerate(colors[:2]):
            sku = f"{prefix}-{sku_n:02d}"
            size = sizes[j % len(sizes)]
            lines.append(f"    {sku} — {color} | Size: {size}")
            sku_n += 1
    return "\n".join(lines)


def catalog_listing_reply(category: str, vocab: dict, language: str) -> str:
    cat_cap = cap(category)
    colors = vocab["colors"]
    color_str = ", ".join(colors[:4])
    prefix = vocab["sku_prefixes"][0]
    variants = catalog_variants(prefix, colors, vocab["design_groups"], vocab["sizes"])
    if language == "gujarati":
        menu = (
            "Tame su karvu chho?\n"
            "- Design ane features\n"
            "- Pricing ane MOQ\n"
            "- Cart ma add karo\n\n"
            "Please mane kaho kem proceed karvu"
        )
    else:
        menu = (
            "Aap kya karna chahte hain?\n"
            "- Design aur features\n"
            "- Pricing aur MOQ\n"
            "- Cart me add karo\n\n"
            "Please mujhe kaho kaise proceed karna hai"
        )
    return (
        f"*{cat_cap}*\n\n"
        f"*Available Colours:* {color_str}\n\n"
        f"*Variants:*\n{variants}\n\n"
        f"{menu}"
    )


def catalog_colours_reply(category: str, vocab: dict, language: str) -> str:
    cat_cap = cap(category)
    color_str = ", ".join(vocab["colors"][:6])
    if language == "gujarati":
        ask = "Please mane exact item ane quantity kaho"
    else:
        ask = "Please mujhe exact item aur quantity kaho"
    return f"*{cat_cap} — Available Colours*\n\n{color_str}\n\n{ask}"


def catalog_sizes_colours_reply(category: str, vocab: dict, language: str) -> str:
    cat_cap = cap(category)
    colors = vocab["colors"]
    sizes = vocab["sizes"]
    prefix = vocab["sku_prefixes"][1] if len(vocab["sku_prefixes"]) > 1 else vocab["sku_prefixes"][0]
    variants = catalog_variants(prefix, colors, vocab["design_groups"], sizes)
    if language == "gujarati":
        title = f"*{cat_cap} — Sizes ane Colours*"
        ask = "Please mane exact item ane quantity kaho"
    else:
        title = f"*{cat_cap} — Sizes aur Colours*"
        ask = "Please mujhe exact item aur quantity kaho"
    return f"{title}\n\n*Variants:*\n{variants}\n\n{ask}"


def catalog_features_reply(category: str, language: str) -> str:
    cat_cap = cap(category)
    if language == "gujarati":
        ask = "Please mane exact item ane quantity kaho"
    else:
        ask = "Please mujhe exact item aur quantity kaho"
    return (
        f"*{cat_cap} — Design & Features*\n\n"
        "*Key Features:*\n"
        "  • Premium finish\n"
        "  • Unique shapes\n"
        "  • Customisation available\n\n"
        f"{ask}"
    )


def catalog_cart_reply(category: str, vocab: dict, language: str) -> str:
    prefix = vocab["sku_prefixes"][0]
    color = vocab["colors"][0]
    group = vocab["design_groups"][0]
    if language == "gujarati":
        return (
            f"Sure! Please mane exact {category} kaho "
            f'(e.g. {prefix}-01 {color} {group}) ane quantity kaho'
        )
    return (
        f"Sure! Please mujhe exact {category} kaho "
        f'(e.g. {prefix}-01 {color} {group}) aur quantity kaho'
    )


def expand_catalog(vocab: dict) -> list[dict[str, str]]:
    """Medium catalog listings: header, colours, 3–4 SKUs, next-step menu."""
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(language: str, english: str, romanised: str) -> None:
        key = (language, english)
        if key in seen:
            return
        seen.add(key)
        rows.append(pair(language, english, romanised))

    for category in vocab["categories"]:
        listing_gu = catalog_listing_reply(category, vocab, "gujarati")
        listing_hi = catalog_listing_reply(category, vocab, "hindi")
        for en in (
            f"What are the {category}?",
            f"show me the available {category}",
            f"do you have the list of {category}?",
            f"please show me the available {category}",
        ):
            add("gujarati", en, listing_gu)
            add("hindi", en, listing_hi)

        colours_gu = catalog_colours_reply(category, vocab, "gujarati")
        colours_hi = catalog_colours_reply(category, vocab, "hindi")
        for en in (
            f"Just show me the colours for {category}",
            f"what colours do {category} come in",
        ):
            add("gujarati", en, colours_gu)
            add("hindi", en, colours_hi)

        sizes_gu = catalog_sizes_colours_reply(category, vocab, "gujarati")
        sizes_hi = catalog_sizes_colours_reply(category, vocab, "hindi")
        add("gujarati", f"Show me sizes and colours for {category}", sizes_gu)
        add("hindi", f"Show me sizes and colours for {category}", sizes_hi)

        feat_gu = catalog_features_reply(category, "gujarati")
        feat_hi = catalog_features_reply(category, "hindi")
        add("gujarati", f"Know about design and features of {category}", feat_gu)
        add("hindi", f"Know about design and features of {category}", feat_hi)

        cart_gu = catalog_cart_reply(category, vocab, "gujarati")
        cart_hi = catalog_cart_reply(category, vocab, "hindi")
        add("gujarati", f"I want to add {category} to cart", cart_gu)
        add("hindi", f"I want to add {category} to cart", cart_hi)
        add("gujarati", f"Please tell me the exact {category} item and quantity", cart_gu)
        add("hindi", f"Please tell me the exact {category} item and quantity", cart_hi)

    return rows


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

    compound_nouns = vocab["nouns_plural"][:8]
    compound_nums = vocab["numbers"][:4]
    for i, num1 in enumerate(compound_nums):
        for j, num2 in enumerate(compound_nums):
            if i == j:
                continue
            for noun1 in compound_nouns:
                for noun2 in compound_nouns:
                    if noun1 == noun2:
                        continue
                    for tmpl in COMPOUND_TEMPLATES:
                        add(
                            "gujarati",
                            fill(
                                tmpl["en"],
                                num1_en=num1["en"],
                                noun1=noun1,
                                num2_en=num2["en"],
                                noun2=noun2,
                            ),
                            fill(
                                tmpl["gu"],
                                num1_gu=num1["gu"],
                                noun1=noun1,
                                num2_gu=num2["gu"],
                                noun2=noun2,
                            ),
                        )
                        add(
                            "hindi",
                            fill(
                                tmpl["en"],
                                num1_en=num1["en"],
                                noun1=noun1,
                                num2_en=num2["en"],
                                noun2=noun2,
                            ),
                            fill(
                                tmpl["hi"],
                                num1_hi=num1["hi"],
                                noun1=noun1,
                                num2_hi=num2["hi"],
                                noun2=noun2,
                            ),
                        )

    # Number + colour + noun choice questions. Pair colours with noun
    # index instead of a full adj×adj product so this stays small.
    compound_adj_nouns = [n for n in COMPOUND_ADJ_NOUNS if n in vocab["nouns_plural"]]
    compound_adj_num_sets = [vocab["numbers"][:4], COMPOUND_ADJ_DIGIT_NUMS]
    for nums in compound_adj_num_sets:
        for i, num1 in enumerate(nums):
            for j, num2 in enumerate(nums):
                if i == j:
                    continue
                for n_i, noun1 in enumerate(compound_adj_nouns):
                    for n_j, noun2 in enumerate(compound_adj_nouns):
                        if noun1 == noun2:
                            continue
                        adj1 = COMPOUND_ADJ_COLORS[n_i % len(COMPOUND_ADJ_COLORS)]
                        adj2 = COMPOUND_ADJ_COLORS[n_j % len(COMPOUND_ADJ_COLORS)]
                        if adj1 == adj2:
                            adj2 = COMPOUND_ADJ_COLORS[(n_j + 1) % len(COMPOUND_ADJ_COLORS)]
                        for tmpl in COMPOUND_ADJ_TEMPLATES:
                            add(
                                "gujarati",
                                fill(
                                    tmpl["en"],
                                    num1_en=num1["en"],
                                    adj1=adj1,
                                    noun1=noun1,
                                    num2_en=num2["en"],
                                    adj2=adj2,
                                    noun2=noun2,
                                ),
                                fill(
                                    tmpl["gu"],
                                    num1_gu=num1["gu"],
                                    adj1=adj1,
                                    noun1=noun1,
                                    num2_gu=num2["gu"],
                                    adj2=adj2,
                                    noun2=noun2,
                                ),
                            )
                            add(
                                "hindi",
                                fill(
                                    tmpl["en"],
                                    num1_en=num1["en"],
                                    adj1=adj1,
                                    noun1=noun1,
                                    num2_en=num2["en"],
                                    adj2=adj2,
                                    noun2=noun2,
                                ),
                                fill(
                                    tmpl["hi"],
                                    num1_hi=num1["hi"],
                                    adj1=adj1,
                                    noun1=noun1,
                                    num2_hi=num2["hi"],
                                    adj2=adj2,
                                    noun2=noun2,
                                ),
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
    parser.add_argument("--max-pairs", type=int, default=12000, help="Cap total pairs after merge")
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    seed_rows = load_seed(SEED_PATH)
    natural_rows = load_seed(NATURAL_PATH) if NATURAL_PATH.exists() else []
    generated_short = expand(vocab)
    generated_catalog = expand_catalog(vocab)

    # Seed + natural + catalog first so they survive the cap; short templates fill the rest.
    merged: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in seed_rows + natural_rows + generated_catalog + generated_short:
        key = (row["language"], row["english"])
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)

    if len(merged) > args.max_pairs:
        seed_keys = {row["english"] for row in seed_rows}
        natural_keys = {row["english"] for row in natural_rows}
        catalog_keys = {row["english"] for row in generated_catalog}
        keep_keys = seed_keys | natural_keys | catalog_keys
        kept = [row for row in merged if row["english"] in keep_keys]
        extra = [row for row in merged if row["english"] not in keep_keys]
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in extra:
            grouped[row["english"]].append(row)
        keys = sorted(grouped)
        rng = random.Random(args.seed)
        rng.shuffle(keys)
        for key in keys:
            if len(kept) >= args.max_pairs:
                break
            kept.extend(grouped[key])
        merged = kept

    train, val, test = split_by_english(merged, seed=args.seed)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    write_jsonl(OUT_DIR / "test.jsonl", test)

    print(f"seed pairs:      {len(seed_rows)}")
    print(f"natural pairs:   {len(natural_rows)}")
    print(f"catalog extra:   {len(generated_catalog)}")
    print(f"short extra:     {len(generated_short)}")
    print(f"merged total:    {len(merged)}")
    print(f"unique English:  {len({row['english'] for row in merged})}")
    print(f"train: {len(train)}  val: {len(val)}  test: {len(test)}")
    print(f"wrote {OUT_DIR / 'train.jsonl'}")
    print(f"wrote {OUT_DIR / 'val.jsonl'}")
    print(f"wrote {OUT_DIR / 'test.jsonl'}")


if __name__ == "__main__":
    main()
