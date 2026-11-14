#!/usr/bin/env python3
"""Step 3.2: Bahdanau (additive) attention for GRU Seq2Seq NMT.

Project mask convention: True=valid source token; False=padding.

Run from the project root:
    python src/rnn/attention.py --device cpu
    python src/rnn/attention.py --device cuda

Inputs:
    decoder_hidden: [B, H_dec] or [L, B, H_dec] (last layer used)
    encoder_outputs: [B, S, H_enc]
    src_mask: [B, S] bool, True for valid source tokens
Outputs:
    context: [B, H_enc]
    attention_weights: [B, S]
"""
from __future__ import annotations

import argparse

import torch
from torch import nn


class BahdanauAttention(nn.Module):
    """Additive cross-attention with source-padding masking."""

    def __init__(
        self,
        encoder_hidden_size: int = 256,
        decoder_hidden_size: int = 256,
        attention_size: int = 256,
    ) -> None:
        super().__init__()
        if min(encoder_hidden_size, decoder_hidden_size, attention_size) < 1:
            raise ValueError("All hidden dimensions must be positive")
        self.encoder_projection = nn.Linear(encoder_hidden_size, attention_size, bias=False)
        self.decoder_projection = nn.Linear(decoder_hidden_size, attention_size, bias=False)
        self.score = nn.Linear(attention_size, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_outputs.ndim != 3:
            raise ValueError("encoder_outputs must have shape [B, S, H_enc]")
        if decoder_hidden.ndim == 3:
            decoder_hidden = decoder_hidden[-1]  # top GRU layer [B, H_dec]
        elif decoder_hidden.ndim != 2:
            raise ValueError("decoder_hidden must be [B, H_dec] or [L, B, H_dec]")
        batch_size, src_len, _ = encoder_outputs.shape
        if decoder_hidden.shape[0] != batch_size:
            raise ValueError("Decoder and encoder batch sizes differ")
        if src_mask.shape != (batch_size, src_len) or src_mask.dtype != torch.bool:
            raise ValueError("src_mask must be BoolTensor[B, S] with True=valid")
        if src_mask.device != encoder_outputs.device or decoder_hidden.device != encoder_outputs.device:
            raise ValueError("All inputs must be on the same device")
        if not torch.all(src_mask.any(dim=1)):
            raise ValueError("Every source sequence must contain at least one valid token")

        # Bahdanau score e_(t,i) = v^T tanh(W_enc*h_i + W_dec*s_t)
        combined = (
            self.encoder_projection(encoder_outputs)
            + self.decoder_projection(decoder_hidden).unsqueeze(1)
        )
        energies = self.score(torch.tanh(combined)).squeeze(-1)  # [B,S]
        energies = energies.masked_fill(~src_mask, float("-inf"))
        weights = torch.softmax(energies, dim=1)  # [B,S]
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)  # [B,H_enc]
        return context, weights


def self_test(device: str) -> None:
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.rnn.encoder import EncoderGRU

    torch.manual_seed(42)
    # Synthetic variable-length batch: does not require processed data.
    src = torch.tensor([
        [1, 10, 11, 12, 2, 0, 0],
        [1, 20, 21, 2, 0, 0, 0],
        [1, 30, 31, 32, 33, 34, 2],
    ], dtype=torch.long, device=device)
    lengths = torch.tensor([5, 4, 7], dtype=torch.long)
    src_mask = src.ne(0)

    encoder = EncoderGRU(vocab_size=64, embedding_dim=256, hidden_size=256).to(device)
    attention = BahdanauAttention(256, 256, 256).to(device)
    #encoder.eval()
    encoder.train()
    attention.train()
    encoder_outputs, encoder_hidden = encoder(src, lengths)
    context, weights = attention(encoder_hidden, encoder_outputs, src_mask)

    assert context.shape == (3, 256), context.shape
    assert weights.shape == (3, 7), weights.shape
    assert torch.allclose(weights.sum(dim=1), torch.ones(3, device=device), atol=1e-6)
    assert torch.all(weights[~src_mask] == 0)
    assert torch.isfinite(context).all() and torch.isfinite(weights).all()
    reconstructed = (weights.unsqueeze(-1) * encoder_outputs).sum(dim=1)
    assert torch.allclose(context, reconstructed, atol=1e-6)

    # Verify differentiability and nonzero gradients through attention parameters.
    loss = context.square().sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in attention.parameters())
    assert any(p.grad.abs().sum().item() > 0 for p in attention.parameters())
    assert encoder.embedding.weight.grad is not None

    # A fully masked row has no valid probability distribution and must be rejected.
    invalid_mask = src_mask.clone()
    invalid_mask[0, :] = False
    try:
        attention(encoder_hidden.detach(), encoder_outputs.detach(), invalid_mask)
    except ValueError:
        pass
    else:
        raise AssertionError("Fully padded source row was not rejected")

    print(f"device:            {device}")
    print(f"encoder_outputs:   {tuple(encoder_outputs.shape)}")
    print(f"decoder_hidden:    {tuple(encoder_hidden.shape)}")
    print(f"src_mask:          {tuple(src_mask.shape)}")
    print(f"context:           {tuple(context.shape)}")
    print(f"attention_weights: {tuple(weights.shape)}")
    print("weights sums:      ", weights.sum(dim=1).detach().cpu().tolist())
    print("masked weights:    ", weights[~src_mask].detach().cpu().tolist())
    print("PASS | BahdanauAttention shapes, mask, normalization, context and gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Independently test Bahdanau attention")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run with --device cpu")
    self_test(args.device)
