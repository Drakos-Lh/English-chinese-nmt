#!/usr/bin/env python3
"""Step 3.3: One-step GRU decoder with Bahdanau attention.

Run from the project root:
    python src/rnn/decoder.py --device cpu
    python src/rnn/decoder.py --device cuda

One forward step takes:
    input_token:      LongTensor[B] (previous Chinese token)
    hidden:           FloatTensor[1, B, H_dec] (previous decoder state)
    encoder_outputs:  FloatTensor[B, S, H_enc]
    src_mask:         BoolTensor[B, S], True = valid source token
and returns:
    logits:           FloatTensor[B, vocab_size] (unnormalized scores)
    next_hidden:      FloatTensor[1, B, H_dec]
    attention_weights: FloatTensor[B, S]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

# Support direct execution as a script, as in earlier project steps.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from src.rnn.attention import BahdanauAttention


class DecoderGRU(nn.Module):
    """One autoregressive decoding step (embedding + attention + GRU + logits)."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        encoder_hidden_size: int = 256,
        hidden_size: int = 256,
        attention_size: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if min(vocab_size, embedding_dim, encoder_hidden_size, hidden_size, attention_size) < 1:
            raise ValueError("Vocabulary size and dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=hidden_size,
            attention_size=attention_size,
        )
        self.gru = nn.GRU(
            input_size=embedding_dim + encoder_hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size + encoder_hidden_size + embedding_dim, vocab_size)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_token.ndim != 1 or input_token.dtype != torch.long:
            raise ValueError("input_token must be LongTensor[B]")
        if hidden.ndim != 3 or hidden.shape[0] != 1:
            raise ValueError("hidden must be [1, B, H_dec] for a single-layer GRU")
        if encoder_outputs.ndim != 3:
            raise ValueError("encoder_outputs must be [B, S, H_enc]")
        batch_size = input_token.shape[0]
        if hidden.shape[1] != batch_size or encoder_outputs.shape[0] != batch_size:
            raise ValueError("Batch sizes must match")
        if src_mask.shape != encoder_outputs.shape[:2] or src_mask.dtype != torch.bool:
            raise ValueError("src_mask must be BoolTensor[B,S], True=valid token")
        if not (input_token.device == hidden.device == encoder_outputs.device == src_mask.device):
            raise ValueError("All inputs must be on the same device")

        embedded = self.dropout(self.embedding(input_token))  # [B, E]
        context, weights = self.attention(hidden, encoder_outputs, src_mask)
        gru_input = torch.cat((embedded, context), dim=-1).unsqueeze(1)  # [B,1,E+H_enc]
        gru_output, next_hidden = self.gru(gru_input, hidden)
        features = torch.cat((gru_output.squeeze(1), context, embedded), dim=-1)
        logits = self.output(features)  # [B,V], raw scores for CrossEntropyLoss
        return logits, next_hidden, weights


def self_test(device: str) -> None:
    from src.rnn.encoder import EncoderGRU

    torch.manual_seed(42)
    source = torch.tensor(
        [
            [1, 10, 11, 12, 2, 0, 0],
            [1, 20, 21, 2, 0, 0, 0],
            [1, 30, 31, 32, 33, 34, 2],
        ], dtype=torch.long, device=device,
    )
    source_lengths = source.ne(0).sum(dim=1)
    source_mask = source.ne(0)
    previous_tokens = torch.full((3,), 1, dtype=torch.long, device=device)  # <SOS>
    encoder = EncoderGRU(vocab_size=64, embedding_dim=256, hidden_size=256).to(device)
    decoder = DecoderGRU(vocab_size=2789, embedding_dim=256, hidden_size=256).to(device)
    # cuDNN GRU backward on CUDA requires training-mode forward.
    encoder.train()
    decoder.train()
    encoder_outputs, encoder_hidden = encoder(source, source_lengths)
    logits, next_hidden, weights = decoder(
        previous_tokens, encoder_hidden, encoder_outputs, source_mask
    )
    assert logits.shape == (3, 2789)
    assert next_hidden.shape == (1, 3, 256)
    assert weights.shape == (3, 7)
    assert torch.isfinite(logits).all() and torch.isfinite(next_hidden).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(3, device=device), atol=1e-6)
    assert torch.all(weights[~source_mask] == 0)
    assert logits.requires_grad

    targets = torch.tensor([5, 6, 7], device=device)
    loss = nn.functional.cross_entropy(logits, targets)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoder.parameters())
    assert any(p.grad.abs().sum().item() > 0 for p in decoder.attention.parameters())
    assert encoder.embedding.weight.grad is not None
    assert encoder.embedding.weight.grad.abs().sum().item() > 0

    print(f"device:            {device}")
    print(f"input_token:       {tuple(previous_tokens.shape)}")
    print(f"encoder_outputs:   {tuple(encoder_outputs.shape)}")
    print(f"previous_hidden:   {tuple(encoder_hidden.shape)}")
    print(f"logits:            {tuple(logits.shape)}")
    print(f"next_hidden:       {tuple(next_hidden.shape)}")
    print(f"attention_weights: {tuple(weights.shape)}")
    print("attention sums:   ", weights.sum(dim=1).detach().cpu().tolist())
    print("PASS | DecoderGRU shapes, attention mask, normalization and gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test one-step GRU attention decoder")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run with --device cpu")
    self_test(args.device)
