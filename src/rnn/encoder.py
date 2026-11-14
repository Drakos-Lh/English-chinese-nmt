#!/usr/bin/env python3
"""Step 3.1: unidirectional GRU encoder for English-to-Chinese NMT.

Run from the project root:
    python src/rnn/encoder.py --data-dir data/processed --batch-size 32

Input:  src [B, S], src_lengths [B] (including SOS/EOS, excluding PAD)
Output: encoder_outputs [B, S, H], encoder_hidden [num_layers, B, H]

The padded positions of encoder_outputs are zero. The last hidden state is
computed at each example's true EOS, not after its padding tokens.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class EncoderGRU(nn.Module):
    """Embedding -> dropout -> GRU, safely handling variable-length batches."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size < 4 or embedding_dim < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("Invalid encoder dimensions")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.embedding_dropout = nn.Dropout(dropout)
        # PyTorch GRU's internal dropout works only when num_layers > 1.
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )

    def forward(
        self, src: torch.Tensor, src_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if src.ndim != 2 or src.dtype != torch.long:
            raise ValueError("src must be LongTensor[B, S]")
        if src_lengths.ndim != 1 or src_lengths.shape[0] != src.shape[0]:
            raise ValueError("src_lengths must have shape [B]")
        if not torch.all((src_lengths >= 1) & (src_lengths <= src.shape[1])):
            raise ValueError("src_lengths must be between 1 and padded length")

        embedded = self.embedding_dropout(self.embedding(src))  # [B,S,E]
        # pack_padded_sequence expects CPU lengths even if src is on CUDA.
        packed = pack_padded_sequence(
            embedded,
            src_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, hidden = self.gru(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=src.shape[1]
        )
        return outputs, hidden


def self_test(data_dir: Path, batch_size: int, device: str) -> None:
    # Running encoder.py directly adds only project root to the module search path.
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.data.dataloader import build_dataloaders

    torch.manual_seed(42)
    loaders, en, _ = build_dataloaders(data_dir, batch_size=batch_size, seed=42)
    batch = next(iter(loaders["train"]))
    src, lengths = batch["src"].to(device), batch["src_lengths"]
    encoder = EncoderGRU(vocab_size=len(en), pad_id=en.pad_id).to(device)
    encoder.eval()  # disable dropout for deterministic validation
    with torch.no_grad():
        outputs, hidden = encoder(src, lengths)

    b, s = src.shape
    assert outputs.shape == (b, s, 256)
    assert hidden.shape == (1, b, 256)
    assert outputs.device == src.device
    assert torch.isfinite(outputs).all() and torch.isfinite(hidden).all()
    mask = batch["src_mask"].to(device)
    assert torch.all(outputs[~mask] == 0), "Packed GRU must zero padded outputs"
    last_real_states = outputs[torch.arange(b, device=device), lengths.to(device) - 1]
    assert torch.allclose(last_real_states, hidden[-1], atol=1e-6)

    print(f"device: {device}")
    print(f"source vocab size: {len(en)}")
    print(f"src:             {tuple(src.shape)}")
    print(f"src_lengths:     {tuple(lengths.shape)}")
    print(f"encoder_outputs: {tuple(outputs.shape)}")
    print(f"encoder_hidden:  {tuple(hidden.shape)}")
    print("PASS | EncoderGRU shapes, true-length final states and zero padded outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-test NMT GRU encoder on a real batch")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run --device cpu")
    self_test(args.data_dir, args.batch_size, args.device)
