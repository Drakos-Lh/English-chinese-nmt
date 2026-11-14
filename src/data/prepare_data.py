#!/usr/bin/env python3
"""Reproducible English-Chinese parallel-corpus preparation.

Input: ManyThings cmn-eng.zip (or extracted cmn.txt), three tab-separated fields.
Output: JSONL splits, training-only vocabularies, and preprocessing statistics.
No PyTorch dependency; validation is a subset of the outer 90% training split.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]
EN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]|[^\x00-\x7f]+", re.UNICODE)


def load_lines(path: Path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            with archive.open("cmn.txt") as fp:
                return fp.read().decode("utf-8-sig").splitlines()
    return path.read_text(encoding="utf-8-sig").splitlines()


def make_converter(mode: str):
    if mode == "none":
        return lambda text: text
    try:
        from opencc import OpenCC
    except ImportError as exc:
        raise SystemExit(
            "Simplified Chinese normalization requires OpenCC. "
            "Install it using: python -m pip install opencc-python-reimplemented "
            "(or python -m pip install opencc), then rerun. "
            "For a dependency-free inspection run use --chinese-conversion none "
            "(this does NOT perform Traditional-to-Simplified conversion)."
        ) from exc
    return OpenCC("t2s").convert


def normalize_en(text):
    return unicodedata.normalize("NFKC", text).strip().lower()


def normalize_zh(text, converter):
    return converter(unicodedata.normalize("NFKC", text).strip())


def tokenize_en(text):
    return EN_PATTERN.findall(text)


def tokenize_zh(text):
    return list(text)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_vocab(rows, key):
    counts = Counter(token for row in rows for token in row[key])
    tokens = sorted(counts, key=lambda tok: (-counts[tok], tok))
    itos = SPECIAL_TOKENS + [tok for tok in tokens if tok not in SPECIAL_TOKENS]
    return {"itos": itos, "stoi": {tok: i for i, tok in enumerate(itos)},
            "special_tokens": {tok: i for i, tok in enumerate(SPECIAL_TOKENS)},
            "token_counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("cmn-eng.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chinese-conversion", choices=["t2s", "none"], default="t2s")
    parser.add_argument("--validation-ratio", type=float, default=0.10,
                        help="Fraction of the outer 90%% training split reserved for validation.")
    args = parser.parse_args()
    if not 0 < args.validation_ratio < 1:
        parser.error("--validation-ratio must be in (0, 1)")
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    convert = make_converter(args.chinese_conversion)
    raw = load_lines(args.input)
    rows = []
    invalid = []
    for line_no, line in enumerate(raw, 1):
        fields = line.split("\t")
        if len(fields) != 3:
            invalid.append({"line": line_no, "reason": f"expected 3 fields, got {len(fields)}"})
            continue
        en, zh = normalize_en(fields[0]), normalize_zh(fields[1], convert)
        if not en or not zh:
            invalid.append({"line": line_no, "reason": "empty source or target"})
            continue
        rows.append({"source_line": line_no, "en": en, "zh": zh,
                     "en_tokens": tokenize_en(en), "zh_tokens": tokenize_zh(zh)})
    n = len(rows)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    # Explicit half-up rounding for exact, reproducible integer split sizes.
    n_outer_train = (n * 9 + 5) // 10
    train_full = rows[:n_outer_train]
    test = rows[n_outer_train:]
    n_val = int(n_outer_train * args.validation_ratio + 0.5)
    val = train_full[:n_val]
    train = train_full[n_val:]
    assert len(train) + len(val) + len(test) == n
    assert not (set(x['source_line'] for x in train_full) & set(x['source_line'] for x in test))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train_full_90", train_full), ("train", train),
                       ("val", val), ("test", test)]:
        save_jsonl(args.output_dir / f"{name}.jsonl", part)
    # Vocabularies fit only on actual model-training rows, NEVER on validation/test.
    en_vocab = make_vocab(train, "en_tokens")
    zh_vocab = make_vocab(train, "zh_tokens")
    save_json(args.output_dir / "vocab_en.json", en_vocab)
    save_json(args.output_dir / "vocab_zh.json", zh_vocab)
    en_train = set(x["en"] for x in train_full)
    en_test = set(x["en"] for x in test)
    pair_counter = Counter((x['en'], x['zh']) for x in rows)
    stats = {
        "input": str(args.input), "seed": args.seed,
        "conversion": args.chinese_conversion,
        "tokenization": {"en": "lowercase regex word/punctuation", "zh": "unicode characters"},
        "validation_ratio_within_outer_training": args.validation_ratio,
        "raw_lines": len(raw), "valid_pairs": n, "invalid_lines": invalid,
        "split_counts": {"train_full_90": len(train_full), "train": len(train),
                         "val": len(val), "test": len(test)},
        "vocab_sizes": {"en": len(en_vocab['itos']), "zh": len(zh_vocab['itos'])},
        "cross_split_source_overlap_unique_en": len(en_train & en_test),
        "cross_split_test_rows_with_source_seen_in_training": sum(x['en'] in en_train for x in test),
        "duplicate_normalized_pairs_extra_rows": sum(count - 1 for count in pair_counter.values()),
        "length_statistics": {
            split: {language: {"min": min(lengths), "max": max(lengths),
                                "mean": round(sum(lengths)/len(lengths), 3),
                                "p50": sorted(lengths)[len(lengths)//2],
                                "p95": sorted(lengths)[int((len(lengths)-1)*.95)]}
                    for language, key in [("en", "en_tokens"), ("zh", "zh_tokens")]
                    for lengths in [[len(x[key]) for x in part]]}
            for split, part in [("train", train), ("val", val), ("test", test)]
        },
        "notes": ["Teacher's 9:1 split is train_full_90 vs test.",
                  "train + val = train_full_90; do not train on val when selecting checkpoints.",
                  "Vocabularies are fit on train only; unseen tokens map to <UNK>.",
                  "Source attribution is omitted from training samples but remains in original archive."]
    }
    save_json(args.output_dir / "stats.json", stats)
    save_json(args.output_dir / "config.json", {"seed": args.seed, "conversion": args.chinese_conversion,
            "validation_ratio": args.validation_ratio, "special_tokens": SPECIAL_TOKENS,
            "source": str(args.input)})
    print(json.dumps({k: stats[k] for k in ("raw_lines", "valid_pairs", "split_counts", "vocab_sizes", "cross_split_source_overlap_unique_en", "cross_split_test_rows_with_source_seen_in_training", "duplicate_normalized_pairs_extra_rows")}, ensure_ascii=False, indent=2))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
