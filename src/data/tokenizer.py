#!/usr/bin/env python3
"""English word/punctuation and Chinese character tokenizers for Assignment 2.

Compatible with vocab_en.json and vocab_zh.json created by prepare_data.py.
Special token indices: <PAD>=0, <SOS>=1, <EOS>=2, <UNK>=3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata

EN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]|[^\x00-\x7f]+", re.UNICODE)
SPECIAL = ("<PAD>", "<SOS>", "<EOS>", "<UNK>")


class NMTTokenizer:
    """One side of a bilingual tokenizer; instantiate with language='en' or 'zh'."""

    def __init__(self, vocab_path: str | Path, language: str, chinese_conversion: str = "t2s"):
        if language not in ("en", "zh"):
            raise ValueError("language must be 'en' or 'zh'")
        if chinese_conversion not in ("t2s", "none"):
            raise ValueError("chinese_conversion must be 't2s' or 'none'")
        self.language = language
        self.chinese_conversion = chinese_conversion
        self.vocab_path = Path(vocab_path)
        vocab = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        self.itos: list[str] = vocab["itos"]
        self.stoi: dict[str, int] = vocab["stoi"]
        for i, token in enumerate(SPECIAL):
            if self.stoi.get(token) != i or self.itos[i] != token:
                raise ValueError(f"Unexpected special token at index {i}: {token}")
        if len(self.itos) != len(self.stoi):
            raise ValueError("Vocabulary mapping has inconsistent sizes")
        self.pad_id, self.sos_id, self.eos_id, self.unk_id = range(4)
        self._converter = None
        if language == "zh" and chinese_conversion == "t2s":
            try:
                from opencc import OpenCC
            except ImportError as exc:
                raise ImportError("For Chinese t2s, install: python -m pip install opencc-python-reimplemented") from exc
            self._converter = OpenCC("t2s")

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text).strip()
        if self.language == "en":
            return text.lower()
        if self._converter is not None:
            return self._converter.convert(text)
        return text

    def tokenize(self, text: str) -> list[str]:
        text = self.normalize(text)
        return EN_PATTERN.findall(text) if self.language == "en" else list(text)

    def encode_tokens(self, tokens: list[str], add_special_tokens: bool = True) -> list[int]:
        ids = [self.stoi.get(token, self.unk_id) for token in tokens]
        return [self.sos_id, *ids, self.eos_id] if add_special_tokens else ids

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.encode_tokens(self.tokenize(text), add_special_tokens)

    def ids_to_tokens(self, ids: list[int], skip_special_tokens: bool = True,
                      stop_at_eos: bool = True) -> list[str]:
        output = []
        for token_id in ids:
            token_id = int(token_id)
            if stop_at_eos and token_id == self.eos_id:
                break
            if skip_special_tokens and token_id in (self.pad_id, self.sos_id, self.eos_id):
                continue
            if token_id < 0 or token_id >= len(self.itos):
                raise ValueError(f"Token ID outside vocabulary: {token_id}")
            output.append(self.itos[token_id])
        return output

    def decode(self, ids: list[int], skip_special_tokens: bool = True,
               stop_at_eos: bool = True) -> str:
        tokens = self.ids_to_tokens(ids, skip_special_tokens, stop_at_eos)
        if self.language == "zh":
            return "".join(tokens)
        # English punctuation rendering is for readability, not exact text round-trip.
        text = " ".join(tokens)
        text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
        text = re.sub(r"([([{])\s+", r"\1", text)
        return text

    def __len__(self) -> int:
        return len(self.itos)


def self_test(data_dir: Path) -> None:
    config = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    en = NMTTokenizer(data_dir / "vocab_en.json", "en", "none")
    zh = NMTTokenizer(data_dir / "vocab_zh.json", "zh", config["conversion"])
    with (data_dir / "train.jsonl").open(encoding="utf-8") as handle:
        row = json.loads(next(handle))
    for tok, key, token_key in ((en, "en", "en_tokens"), (zh, "zh", "zh_tokens")):
        actual_tokens = tok.tokenize(row[key])
        assert actual_tokens == row[token_key], f"Tokenization mismatch: {key}"
        ids = tok.encode(row[key])
        assert ids[0] == tok.sos_id and ids[-1] == tok.eos_id
        assert tok.ids_to_tokens(ids) == actual_tokens
        assert tok.unk_id not in ids, f"Unknown training token: {key}"
        print(f"{key.upper()} text:   {row[key]}")
        print(f"{key.upper()} tokens: {actual_tokens}")
        print(f"{key.upper()} ids:    {ids}")
        print(f"{key.upper()} decode: {tok.decode(ids)}\n")
    for tok in (en, zh):
        assert tok.encode_tokens(["<definitely_unseen_token>"], False) == [tok.unk_id]
        assert tok.ids_to_tokens([tok.sos_id, tok.eos_id, tok.pad_id]) == []
    print(f"PASS | vocab sizes: en={len(en)}, zh={len(zh)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify tokenizer against prepared NMT data")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    self_test(args.data_dir)
