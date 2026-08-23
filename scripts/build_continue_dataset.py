#!/usr/bin/env python3
"""Mix new catalog rows with a replay of older short pairs.

Use this before a second SFT stage so the model keeps Gujlish/Hinglish
grammar while learning long catalog listings. Does not overwrite
data/splits/train.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_dataset as gd  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for row in rows:
        key = (row["language"], row["english"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def sample_replay(rows: list[dict[str, str]], limit: int, seed: int) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["english"], []).append(row)
    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)
    out: list[dict[str, str]] = []
    for key in keys:
        if len(out) >= limit:
            break
        out.extend(grouped[key])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog-train",
        type=Path,
        default=ROOT / "data" / "splits" / "train_catalog.jsonl",
    )
    parser.add_argument(
        "--catalog-val",
        type=Path,
        default=ROOT / "data" / "splits" / "val_catalog.jsonl",
    )
    parser.add_argument(
        "--out-train",
        type=Path,
        default=ROOT / "data" / "splits" / "train_continue.jsonl",
    )
    parser.add_argument(
        "--out-val",
        type=Path,
        default=ROOT / "data" / "splits" / "val_continue.jsonl",
    )
    parser.add_argument("--replay-limit", type=int, default=4000)
    parser.add_argument("--replay-val-limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.catalog_train.exists():
        raise SystemExit(f"Missing {args.catalog_train}. Copy the new catalog split there first.")

    vocab = json.loads(gd.VOCAB_PATH.read_text(encoding="utf-8"))
    old_pool = dedupe(gd.load_seed(gd.SEED_PATH) + gd.load_seed(gd.NATURAL_PATH) + gd.expand(vocab))
    catalog_keys = {row["english"] for row in load_jsonl(args.catalog_train)}
    old_pool = [row for row in old_pool if row["english"] not in catalog_keys]

    replay_train = sample_replay(old_pool, args.replay_limit, args.seed)
    leftover_keys = {row["english"] for row in old_pool} - {row["english"] for row in replay_train}
    leftover = [row for row in old_pool if row["english"] in leftover_keys]
    replay_val = sample_replay(leftover, args.replay_val_limit, args.seed + 1)

    catalog_train = load_jsonl(args.catalog_train)
    catalog_val = load_jsonl(args.catalog_val) if args.catalog_val.exists() else []

    train = dedupe(catalog_train + replay_train)
    val = dedupe(catalog_val + replay_val)
    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(val)

    gd.write_jsonl(args.out_train, train)
    gd.write_jsonl(args.out_val, val)
    print(f"catalog train: {len(catalog_train)}  replay train: {len(replay_train)}")
    print(f"catalog val:   {len(catalog_val)}  replay val:   {len(replay_val)}")
    print(f"wrote {args.out_train} ({len(train)} rows)")
    print(f"wrote {args.out_val} ({len(val)} rows)")


if __name__ == "__main__":
    main()
