#!/usr/bin/env python3
"""Step 3.4: Assemble EncoderGRU + DecoderGRU (Bahdanau attention).

From the project root:
    python src/rnn/seq2seq.py --data-dir data/processed --batch-size 32 --device cpu
    python src/rnn/seq2seq.py --data-dir data/processed --batch-size 32 --device cuda

Forward uses target tokens for optional teacher forcing and returns:
    logits:    [B, T-1, target_vocab_size] (predict tgt[:, 1:])
    attention: [B, T-1, source_length]
No optimizer step or model training is performed in this self-test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rnn.encoder import EncoderGRU
from src.rnn.decoder import DecoderGRU


class Seq2SeqGRU(nn.Module):
    """One-layer GRU encoder-decoder with additive attention.

    Encoder and decoder hidden_size are equal so that the encoder's final
    hidden state can directly initialize the decoder. Both use one GRU layer.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int = 256,
        hidden_size: int = 256,
        attention_size: int = 256,
        dropout: float = 0.1,
        src_pad_id: int = 0,
        tgt_pad_id: int = 0,
        tgt_sos_id: int = 1,
        tgt_eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = EncoderGRU(
            vocab_size=src_vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            dropout=dropout,
            pad_id=src_pad_id,
        )
        self.decoder = DecoderGRU(
            vocab_size=tgt_vocab_size,
            embedding_dim=embedding_dim,
            encoder_hidden_size=hidden_size,
            hidden_size=hidden_size,
            attention_size=attention_size,
            dropout=dropout,
            pad_id=tgt_pad_id,
        )
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.tgt_sos_id = tgt_sos_id
        self.tgt_eos_id = tgt_eos_id
        self.tgt_vocab_size = tgt_vocab_size

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        src_mask: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next target tokens, given a full target sequence.

        tgt: [B,T] begins with SOS and ends with EOS, then possibly PAD.
        At step t (1..T-1), the decoder predicts tgt[:, t]. Its first input
        is tgt[:,0] (SOS). At subsequent steps, choose the previous gold token
        with probability teacher_forcing_ratio, otherwise previous argmax.

        Returns raw logits [B,T-1,V] and attention [B,T-1,S]. The training
        criterion should compare logits against tgt[:,1:], ignoring PAD ID.
        """
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be in [0,1]")
        if tgt.ndim != 2 or tgt.dtype != torch.long or tgt.shape[1] < 2:
            raise ValueError("tgt must be LongTensor[B,T] with T >= 2")
        if src.ndim != 2 or src.shape[0] != tgt.shape[0]:
            raise ValueError("src and tgt must be batches of the same size")
        if src_mask.shape != src.shape or src_mask.dtype != torch.bool:
            raise ValueError("src_mask must be BoolTensor[B,S] where True=valid token")
        if src.device != tgt.device or src.device != src_mask.device:
            raise ValueError("src, tgt, and src_mask must be on the same device")
        if not torch.all(tgt[:, 0] == self.tgt_sos_id):
            raise ValueError("Every target must begin with SOS")
        if not torch.all(src_mask.any(dim=1)):
            raise ValueError("Every source must contain at least one non-PAD token")

        encoder_outputs, hidden = self.encoder(src, src_lengths)
        current = tgt[:, 0]
        logits_steps = []
        weight_steps = []
        for t in range(1, tgt.shape[1]):
            logits, hidden, weights = self.decoder(
                current, hidden, encoder_outputs, src_mask
            )
            logits_steps.append(logits)
            weight_steps.append(weights)
            if t < tgt.shape[1] - 1:
                prediction = logits.argmax(dim=-1).detach()
                if teacher_forcing_ratio == 1.0:
                    current = tgt[:, t]
                elif teacher_forcing_ratio == 0.0:
                    current = prediction
                else:
                    use_gold = torch.rand(src.shape[0], device=src.device) < teacher_forcing_ratio
                    current = torch.where(use_gold, tgt[:, t], prediction)

        return torch.stack(logits_steps, dim=1), torch.stack(weight_steps, dim=1)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        src_mask: torch.Tensor,
        max_new_tokens: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate target tokens after SOS until EOS or max_new_tokens.

        Returns generated IDs [B,L] (does not include SOS) and attention
        weights [B,L,S]. Each sample may finish at a different step; tokens
        after its EOS are filled with PAD. Use model.eval() for inference.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if src_mask.shape != src.shape or src_mask.dtype != torch.bool:
            raise ValueError("src_mask must be BoolTensor[B,S]")
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        current = torch.full(
            (src.shape[0],), self.tgt_sos_id, device=src.device, dtype=torch.long
        )
        done = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        tokens, attentions = [], []
        for _ in range(max_new_tokens):
            logits, hidden, weights = self.decoder(current, hidden, encoder_outputs, src_mask)
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(done, self.tgt_pad_id, next_token)
            tokens.append(next_token)
            attentions.append(weights)
            done |= next_token.eq(self.tgt_eos_id)
            if bool(done.all()):
                break
            current = torch.where(done, self.tgt_eos_id, next_token)
        return torch.stack(tokens, dim=1), torch.stack(attentions, dim=1)


def self_test(data_dir: Path, batch_size: int, device: str) -> None:
    from src.data.dataloader import build_dataloaders

    torch.manual_seed(42)
    loaders, en, zh = build_dataloaders(data_dir, batch_size=batch_size, seed=42)
    raw_batch = next(iter(loaders["train"]))
    batch = {k: v.to(device) for k, v in raw_batch.items()}

    model = Seq2SeqGRU(
        src_vocab_size=len(en),
        tgt_vocab_size=len(zh),
        src_pad_id=en.pad_id,
        tgt_pad_id=zh.pad_id,
        tgt_sos_id=zh.sos_id,
        tgt_eos_id=zh.eos_id,
    ).to(device)
    # Training-mode forward is required when checking GRU backward on cuDNN.
    model.train()
    logits, attention = model(
        batch["src"], batch["src_lengths"], batch["src_mask"],
        batch["tgt"], teacher_forcing_ratio=1.0,
    )
    b, s = batch["src"].shape
    t = batch["tgt"].shape[1]
    assert logits.shape == (b, t - 1, len(zh))
    assert attention.shape == (b, t - 1, s)
    assert torch.isfinite(logits).all() and torch.isfinite(attention).all()
    assert torch.allclose(attention.sum(dim=-1), torch.ones(b, t-1, device=device), atol=1e-6)
    assert torch.all(attention.masked_select(~batch["src_mask"].unsqueeze(1)) == 0)

    # Shift targets by one time step; don't train the network to predict SOS.
    targets = batch["tgt"][:, 1:]
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, len(zh)), targets.reshape(-1), ignore_index=zh.pad_id
    )
    assert torch.isfinite(loss)
    loss.backward()  # Gradient test only: NO optimizer update / training.
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0
               for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0
               for p in model.decoder.attention.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0
               for p in model.decoder.parameters())

    # Pure inference: no target is fed to the decoder.
    model.eval()
    with torch.no_grad():
        generated, greedy_attention = model.greedy_decode(
            batch["src"][:2], batch["src_lengths"][:2],
            batch["src_mask"][:2], max_new_tokens=8,
        )
    assert generated.shape[0] == 2 and 1 <= generated.shape[1] <= 8
    assert greedy_attention.shape == (2, generated.shape[1], s)
    assert torch.isfinite(greedy_attention).all()

    print(f"device:         {device}")
    print(f"source:         {tuple(batch['src'].shape)}")
    print(f"target:         {tuple(batch['tgt'].shape)}")
    print(f"logits:         {tuple(logits.shape)}")
    print(f"attention:      {tuple(attention.shape)}")
    print(f"test loss:      {loss.item():.4f} (random initial weights)")
    print(f"greedy tokens:  {tuple(generated.shape)}")
    print("PASS | Seq2Seq forward, teacher forcing, padding mask, gradients, greedy decode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test complete GRU Seq2Seq without training")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    self_test(args.data_dir, args.batch_size, args.device)
