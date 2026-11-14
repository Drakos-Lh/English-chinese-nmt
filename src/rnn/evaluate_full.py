#!/usr/bin/env python3
"""Evaluate the frozen RNN checkpoint on full test data, draw attention maps.

Run from repository root (no training or checkpoint modification):
  python src/rnn/evaluate_full.py --data-dir data/processed \
      --checkpoint runs/rnn/baseline_v1/best_model.pt --device cuda \
      --batch-size 32 --num-maps 10 --seed 42

Requires: pip install sacrebleu matplotlib
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import TranslationDataset
from src.data.dataloader import collate_translation_batch
from src.data.tokenizer import NMTTokenizer
from src.rnn.evaluate import load_model


def evaluate(args):
    try:
        import sacrebleu
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError as e:
        raise SystemExit("Missing evaluation dependency. Run: python -m pip install sacrebleu matplotlib") from e

    device = torch.device(args.device)
    en = NMTTokenizer(args.data_dir / "vocab_en.json", "en", "none")
    zh = NMTTokenizer(args.data_dir / "vocab_zh.json", "zh", "none")
    test = TranslationDataset(args.data_dir / "test.jsonl", en, zh)
    model, checkpoint = load_model(args.checkpoint, device)
    if checkpoint["config"].get("smoke_test"):
        raise ValueError("Smoke-test checkpoints must not be used for final evaluation")
    if model.encoder.embedding.num_embeddings != len(en) or model.tgt_vocab_size != len(zh):
        raise ValueError("Checkpoint vocabulary dimensions do not match the supplied vocabularies")

    if args.num_maps > len(test):
        raise ValueError("--num-maps exceeds the test-set size")
    selected = sorted(random.Random(args.seed).sample(range(len(test)), args.num_maps))
    selected_set = set(selected)
    out_dir = args.output_dir or args.checkpoint.parent
    map_dir = out_dir / "attention_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    # Avoid fixed model-dependent filenames masking older scores.
    loader = DataLoader(
        test, batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=lambda rows: collate_translation_batch(rows, en.pad_id, zh.pad_id),
    )

    # Locate a Chinese-capable font without requiring the user to install one.
    cjk_font = None
    for path in font_manager.findSystemFonts():
        if any(name in Path(path).name.lower() for name in ("notosanscjk", "notoserifcjk", "wqy", "simhei", "msyh")):
            cjk_font = font_manager.FontProperties(fname=path)
            break
    plt.rcParams["axes.unicode_minus"] = False

    predictions, references, rows = [], [], []
    n_finished = 0
    start = 0
    print(f"Evaluating {len(test)} test pairs | checkpoint epoch={checkpoint.get('epoch', '?')} | device={device}", flush=True)
    for batch_id, batch in enumerate(loader, start=1):
        src = batch["src"].to(device)
        src_mask = batch["src_mask"].to(device)
        src_lengths = batch["src_lengths"].to(device)
        with torch.inference_mode():
            generated, weights = model.greedy_decode(
                src, src_lengths, src_mask, max_new_tokens=args.max_new_tokens
            )
        generated = generated.cpu()
        weights = weights.cpu()
        for j, sequence in enumerate(generated.tolist()):
            idx = start + j
            source_row = test.rows[idx]
            pred = zh.decode(sequence)
            ref = source_row["zh"]
            finished = zh.eos_id in sequence
            n_finished += int(finished)
            rows.append({
                "test_index": idx, "english": source_row["en"],
                "prediction": pred, "reference": ref, "ended_with_eos": finished,
            })
            predictions.append(pred)
            references.append(ref)

            if idx in selected_set:
                source_len = int(batch["src_lengths"][j].item())
                # Include <SOS>/<EOS> in x-axis: they were passed to the encoder.
                src_labels = en.ids_to_tokens(batch["src"][j, :source_len].tolist(), skip_special_tokens=False, stop_at_eos=False)
                # Trim generation after first EOS, but do not display PAD after EOS.
                output_len = sequence.index(zh.eos_id) + 1 if finished else len(sequence)
                target_ids = sequence[:output_len]
                tgt_labels = zh.ids_to_tokens(target_ids, skip_special_tokens=False, stop_at_eos=False)
                attn = weights[j, :output_len, :source_len].numpy()
                if attn.shape != (len(tgt_labels), len(src_labels)):
                    raise AssertionError("Attention map shape / token labels mismatch")
                fig_w = max(7, min(22, 0.62 * len(src_labels) + 2))
                fig_h = max(4, min(24, 0.40 * len(tgt_labels) + 2))
                fig, ax = plt.subplots(figsize=(fig_w, fig_h))
                image = ax.imshow(attn, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
                ax.set_xticks(range(len(src_labels)), labels=src_labels, rotation=60, ha="right")
                ax.set_yticks(range(len(tgt_labels)), labels=tgt_labels)
                if cjk_font is not None:
                    for label in ax.get_yticklabels():
                        label.set_fontproperties(cjk_font)
                ax.set_xlabel("English source tokens (including special tokens)")
                ax.set_ylabel("Generated Chinese tokens (including EOS if generated)")
                ax.set_title(f"Attention | Test #{idx} | {'EOS' if finished else 'max length reached'}")
                fig.colorbar(image, ax=ax, label="Attention weight")
                fig.tight_layout()
                fig.savefig(map_dir / f"test_{idx:04d}.png", dpi=180, bbox_inches="tight")
                plt.close(fig)

        start += len(generated)
        if batch_id % 20 == 0 or start == len(test):
            print(f"  decoded {start}/{len(test)}", flush=True)

    if len(rows) != len(test):
        raise AssertionError("Evaluation did not cover all test rows")
    csv_path = out_dir / "translations_full_test.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # BLEU uses sacreBLEU's Chinese tokenizer; chrF is character-based.
    # These are corpus scores, not arithmetic averages of sentence scores.
    bleu_metric = sacrebleu.metrics.BLEU(tokenize="zh")
    chrf_metric = sacrebleu.metrics.CHRF()
    bleu = bleu_metric.corpus_score(predictions, [references])
    chrf = chrf_metric.corpus_score(predictions, [references])
    metrics = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_samples": len(test),
        "decoding": "greedy_autoregressive",
        "max_new_tokens": args.max_new_tokens,
        "corpus_bleu": bleu.score,
        "bleu_signature": str(bleu_metric.get_signature()),
        "corpus_chrf": chrf.score,
        "chrf_signature": str(chrf_metric.get_signature()),
        "eos_completion_rate": n_finished / len(test),
        "attention_map_test_indices": selected,
        "sacrebleu_version": sacrebleu.__version__,
    }
    (out_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BLEU (zh tokenizer): {bleu.score:.3f} | chrF: {chrf.score:.3f} | EOS rate: {n_finished}/{len(test)}")
    print(f"Saved: {csv_path}, {out_dir / 'metrics_test.json'}, {map_dir}/ ({len(selected)} maps)")
    print("NOTE | One-layer GRU with Bahdanau attention: these are decoder-to-source maps; not Transformer multi-head layer maps.")
    print("PASS | Full-test greedy decoding, corpus BLEU/chrF, attention visualizations")


def main():
    parser = argparse.ArgumentParser(description="Full RNN NMT test evaluation and attention maps")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/rnn/baseline_v1/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--num-maps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.num_maps < 1:
        parser.error("--batch-size, --max-new-tokens and --num-maps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    evaluate(args)


if __name__ == "__main__":
    main()
