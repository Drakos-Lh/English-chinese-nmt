#!/usr/bin/env python3
"""Step 4.3: inspect 10 real test-set translations from the best GRU checkpoint.

From the repository root:
  python src/rnn/evaluate.py \
      --data-dir data/processed \
      --checkpoint runs/rnn/baseline_v1/best_model.pt \
      --device cuda --num-samples 10 --seed 42

Loads the *best* checkpoint, runs autoregressive greedy decoding (no teacher
forcing), prints and saves English / prediction / reference in a CSV.
This is qualitative inspection, NOT a BLEU/chrF or complete test evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import TranslationDataset
from src.data.dataloader import collate_translation_batch
from src.data.tokenizer import NMTTokenizer
from src.rnn.seq2seq import Seq2SeqGRU


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qualitative test translations using the best GRU Seq2Seq checkpoint")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/rnn/baseline_v1/best_model.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: translations_10.csv (or translations_N.csv) beside checkpoint")
    args = parser.parse_args()
    if args.num_samples < 1 or args.max_new_tokens < 1:
        parser.error("--num-samples and --max-new-tokens must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu")
    if args.output is None:
        args.output = args.checkpoint.parent / f"translations_{args.num_samples}.csv"
    return args


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[Seq2SeqGRU, dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    # Load only a checkpoint created by our own train.py (trusted file).
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict and config")
    model_config = checkpoint["config"].get("model")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint config.model is missing")
    model = Seq2SeqGRU(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    return model, checkpoint


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    en = NMTTokenizer(args.data_dir / "vocab_en.json", "en", "none")
    zh = NMTTokenizer(args.data_dir / "vocab_zh.json", "zh", "none")
    dataset = TranslationDataset(args.data_dir / "test.jsonl", en, zh)
    model, checkpoint = load_model(args.checkpoint, device)
    if checkpoint["config"].get("smoke_test"):
        raise ValueError("This checkpoint comes from a smoke test, not full training")
    if (model.encoder.embedding.num_embeddings != len(en)
            or model.tgt_vocab_size != len(zh)):
        raise ValueError("Checkpoint vocabulary sizes do not match data/processed vocabularies")
    if args.num_samples > len(dataset):
        raise ValueError(f"Requested {args.num_samples} samples but test set only has {len(dataset)}")

    # Fixed, unbiased sample indices: do not select examples based on predicted quality.
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.num_samples))
    examples = [dataset[index] for index in indices]
    batch = collate_translation_batch(examples, en.pad_id, zh.pad_id)
    src = batch["src"].to(device)
    src_mask = batch["src_mask"].to(device)
    src_lengths = batch["src_lengths"].to(device)

    with torch.inference_mode():
        generated, attention = model.greedy_decode(
            src, src_lengths, src_mask, max_new_tokens=args.max_new_tokens
        )
    generated = generated.cpu().tolist()

    rows: list[dict[str, str | int | bool]] = []
    for idx, sequence in zip(indices, generated):
        record = dataset.rows[idx]
        finished = zh.eos_id in sequence
        prediction = zh.decode(sequence)
        rows.append({
            "test_index": idx,
            "english": record["en"],
            "prediction": prediction,
            "reference": record["zh"],
            "ended_with_eos": finished,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Device: {device} | checkpoint epoch={checkpoint.get('epoch', '?')} "
          f"| best val_loss={checkpoint.get('val_loss', '?')}")
    print(f"Test set: {len(dataset)} pairs | selected: {len(rows)} | seed={args.seed}")
    for i, row in enumerate(rows, start=1):
        print(f"\n[{i:02d}] Test index: {row['test_index']}")
        print(f"  EN : {row['english']}")
        print(f"  PRED: {row['prediction']}")
        print(f"  REF : {row['reference']}")
        if not row["ended_with_eos"]:
            print(f"  NOTE: EOS not generated within {args.max_new_tokens} tokens (truncated output)")
    print(f"\nSaved: {args.output}")
    print("PASS | Checkpoint loaded, autoregressive greedy translation and CSV export")
    print("NOTE | This is qualitative inspection of selected test samples, not full test-set scoring.")


if __name__ == "__main__":
    main()
