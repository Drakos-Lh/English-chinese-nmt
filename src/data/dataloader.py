#!/usr/bin/env python3
"""Batch and pad English-Chinese NMT examples from TranslationDataset.

From the project root:
    python src/data/dataloader.py --data-dir data/processed --batch-size 32

Masks use True for REAL tokens and False for <PAD>. This is our project's
convention; PyTorch Transformer key_padding_mask uses the opposite polarity.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

try:  # package-style usage: from src.data.dataloader import ...
    from .dataset import TranslationDataset
    from .tokenizer import NMTTokenizer
except ImportError:  # direct invocation: python src/data/dataloader.py
    from dataset import TranslationDataset
    from tokenizer import NMTTokenizer


def collate_translation_batch(
    examples: list[dict[str, torch.Tensor]],
    src_pad_id: int = 0,
    tgt_pad_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Pad source and target independently to the longest in THIS batch.

    src/tgt      : LongTensor [batch, max_sequence_length]
    src_mask/... : BoolTensor [batch, max_sequence_length], True=real token
    src_lengths  : LongTensor [batch] (including SOS/EOS, excluding PAD)
    """
    if not examples:
        raise ValueError("Cannot collate an empty batch")
    src_sequences = [example["src"] for example in examples]
    tgt_sequences = [example["tgt"] for example in examples]
    for sequence in src_sequences + tgt_sequences:
        if sequence.ndim != 1 or sequence.dtype != torch.long or sequence.numel() < 2:
            raise ValueError("Each example must contain 1-D torch.long token IDs including SOS and EOS")

    src = pad_sequence(src_sequences, batch_first=True, padding_value=src_pad_id)
    tgt = pad_sequence(tgt_sequences, batch_first=True, padding_value=tgt_pad_id)
    src_lengths = torch.tensor([len(s) for s in src_sequences], dtype=torch.long)
    tgt_lengths = torch.tensor([len(t) for t in tgt_sequences], dtype=torch.long)
    src_mask = torch.arange(src.shape[1]).unsqueeze(0) < src_lengths.unsqueeze(1)
    tgt_mask = torch.arange(tgt.shape[1]).unsqueeze(0) < tgt_lengths.unsqueeze(1)
    return {
        "src": src,
        "tgt": tgt,
        "src_mask": src_mask,
        "tgt_mask": tgt_mask,
        "src_lengths": src_lengths,
        "tgt_lengths": tgt_lengths,
    }


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader], NMTTokenizer, NMTTokenizer]:
    """Make reproducible train/val/test loaders; shuffle training only."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0")
    data_dir = Path(data_dir)
    # Files already contain normalized text and tokens, so do not re-convert.
    en = NMTTokenizer(data_dir / "vocab_en.json", "en", "none")
    zh = NMTTokenizer(data_dir / "vocab_zh.json", "zh", "none")

    from functools import partial
    collate = partial(collate_translation_batch, src_pad_id=en.pad_id, tgt_pad_id=zh.pad_id)
    datasets = {
        split: TranslationDataset(data_dir / f"{split}.jsonl", en, zh)
        for split in ("train", "val", "test")
    }
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate,
            generator=generator if split == "train" else None,
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }
    return loaders, en, zh


def self_test(data_dir: Path, batch_size: int, seed: int, num_workers: int) -> None:
    loaders, en, zh = build_dataloaders(data_dir, batch_size, seed, num_workers)
    for split, loader in loaders.items():
        dataset = loader.dataset
        print(f"{split:5s}: {len(dataset):5d} examples | {len(loader):4d} batches")
        batch = next(iter(loader))
        src, tgt = batch["src"], batch["tgt"]
        assert src.ndim == tgt.ndim == 2
        assert src.dtype == tgt.dtype == torch.long
        assert src.shape[0] == tgt.shape[0] == min(batch_size, len(dataset))
        assert batch["src_mask"].dtype == batch["tgt_mask"].dtype == torch.bool
        assert batch["src_mask"].shape == src.shape
        assert batch["tgt_mask"].shape == tgt.shape
        for key, pad_id in (("src", en.pad_id), ("tgt", zh.pad_id)):
            ids, mask = batch[key], batch[f"{key}_mask"]
            lengths = batch[f"{key}_lengths"]
            assert torch.equal(mask, ids.ne(pad_id))
            assert torch.equal(mask.sum(dim=1), lengths)
            assert torch.all(ids[:, 0] == (en.sos_id if key == "src" else zh.sos_id))
            for i, length in enumerate(lengths.tolist()):
                assert ids[i, length - 1].item() == (en.eos_id if key == "src" else zh.eos_id)
                assert torch.all(ids[i, length:] == pad_id)
        print(f"       src={tuple(src.shape)}, tgt={tuple(tgt.shape)}; "
              f"src PAD={(~batch['src_mask']).sum().item()}, "
              f"tgt PAD={(~batch['tgt_mask']).sum().item()}")
    # Controlled variable-length test, independent of corpus composition.
    demo = [
        {"src": torch.tensor([1, 10, 2]), "tgt": torch.tensor([1, 11, 12, 2])},
        {"src": torch.tensor([1, 10, 20, 30, 2]), "tgt": torch.tensor([1, 11, 2])},
    ]
    demo_batch = collate_translation_batch(demo, en.pad_id, zh.pad_id)
    assert demo_batch["src"].tolist() == [[1, 10, 2, 0, 0], [1, 10, 20, 30, 2]]
    assert demo_batch["tgt"].tolist() == [[1, 11, 12, 2], [1, 11, 2, 0]]
    print("PASS | DataLoader, per-batch padding, valid-token masks, and lengths")
    print("NOTE | src_mask/tgt_mask: True=valid token, False=PAD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify NMT batching and padding")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    self_test(args.data_dir, args.batch_size, args.seed, args.num_workers)
