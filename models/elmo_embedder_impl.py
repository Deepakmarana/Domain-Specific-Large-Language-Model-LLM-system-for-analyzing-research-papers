"""
models/elmo_embedder.py
========================
ELMo — Embeddings from Language Models
Peters et al. (2018): "Deep contextualized word representations"

ELMo produces context-sensitive word vectors by combining hidden
states from a deep bidirectional LSTM language model:

    ELMo(t) = γ · Σ_j  softmax(s)_j · h_j(t)

where
    h_j(t) = concat(fwd_LSTM_j(t), bwd_LSTM_j(t))
    s_j    = learned scalar weights (task-specific)
    γ      = learned scaling factor (task-specific)

Role in this system
────────────────────
ELMo provides character-level morphological context that supplements
BERT's sub-word embeddings — especially valuable for technical
research vocabulary (e.g. "BiLSTM", "softmax", "AdaLoRA").

ELMoBERTHybrid fuses both representations via learned gating:
    α·ELMo_proj + (1−α)·BERT     (α learned per token)
"""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════
#  Bidirectional LSTM layer
# ═════════════════════════════════════════════════════════════════
class BiLMLayer(nn.Module):
    """One bidirectional LSTM layer for the ELMo language model."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.fwd  = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.bwd  = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x       : [B, L, input_size]
        returns : [B, L, 2*hidden_size]  (fwd ‖ bwd)
        """
        fwd_out, _  = self.fwd(self.drop(x))
        bwd_out, _  = self.bwd(self.drop(torch.flip(x, [1])))
        bwd_out     = torch.flip(bwd_out, [1])
        return torch.cat([fwd_out, bwd_out], dim=-1)


# ═════════════════════════════════════════════════════════════════
#  ELMo BiLM  (2-layer, mirrors original paper)
# ═════════════════════════════════════════════════════════════════
class ELMoBiLM(nn.Module):
    """
    Two-layer bidirectional LSTM language model.
    Produces L+1 hidden states: [token_embed, layer_0, layer_1]
    """

    def __init__(
        self,
        vocab_size:  int   = 30522,
        embed_dim:   int   = 128,
        hidden_size: int   = 512,
        num_layers:  int   = 2,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.embed  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.layers = nn.ModuleList([
            BiLMLayer(
                embed_dim if i == 0 else hidden_size * 2,
                hidden_size,
                dropout,
            )
            for i in range(num_layers)
        ])
        self.num_layers = num_layers
        self.out_dim    = hidden_size * 2   # bidirectional

    def forward(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        """
        Returns list of length num_layers+1:
          [embed: [B,L,E], layer0: [B,L,2H], layer1: [B,L,2H]]
        """
        states = [self.embed(input_ids)]
        h = states[0]
        for layer in self.layers:
            h = layer(h)
            states.append(h)
        return states


# ═════════════════════════════════════════════════════════════════
#  Learned scalar mix  ELMo(t) = γ · Σ softmax(s)_j · h_j(t)
# ═════════════════════════════════════════════════════════════════
class ScalarMix(nn.Module):
    """Learns task-specific weights s_j and scaling factor γ."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.s     = nn.Parameter(torch.zeros(num_layers + 1))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, layer_states: List[torch.Tensor]) -> torch.Tensor:
        D       = layer_states[-1].size(-1)
        aligned = []
        for s in layer_states:
            if s.size(-1) < D:
                s = F.pad(s, (0, D - s.size(-1)))
            elif s.size(-1) > D:
                s = s[..., :D]
            aligned.append(s)
        stacked = torch.stack(aligned, dim=0)           # [K, B, L, D]
        weights = torch.softmax(self.s, dim=0)          # [K]
        mixed   = (stacked * weights[:, None, None, None]).sum(0)
        return self.gamma * mixed                       # [B, L, D]


# ═════════════════════════════════════════════════════════════════
#  ELMoEmbedder — public API
# ═════════════════════════════════════════════════════════════════
class ELMoEmbedder(nn.Module):
    """
    Context-sensitive embeddings via a deep bidirectional LSTM.

    Parameters
    ----------
    vocab_size   : vocabulary size (default = BERT vocab, 30 522)
    embed_dim    : token embedding dimension
    hidden_size  : LSTM units per direction
    num_layers   : number of BiLSTM layers
    freeze_lm    : freeze BiLM weights (use as fixed feature extractor)
    """

    def __init__(
        self,
        vocab_size:  int   = 30522,
        embed_dim:   int   = 128,
        hidden_size: int   = 512,
        num_layers:  int   = 2,
        dropout:     float = 0.1,
        freeze_lm:   bool  = False,
    ):
        super().__init__()
        self.lm  = ELMoBiLM(vocab_size, embed_dim, hidden_size, num_layers, dropout)
        self.mix = ScalarMix(num_layers)

        if freeze_lm:
            for p in self.lm.parameters():
                p.requires_grad = False

        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info("ELMoEmbedder | %s total | %s trainable",
                 f"{total:,}", f"{trainable:,}")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids : [B, L]
        returns   : [B, L, out_dim]  — ELMo contextual embeddings
        """
        return self.mix(self.lm(input_ids))

    def embed_sentence(
        self, input_ids: torch.Tensor, pool: str = "mean"
    ) -> torch.Tensor:
        """
        Produce sentence-level vector from token embeddings.
        pool : "mean" | "max" | "cls"
        """
        tok = self.forward(input_ids)   # [B, L, D]
        if pool == "mean":
            return tok.mean(dim=1)
        elif pool == "max":
            return tok.max(dim=1).values
        elif pool == "cls":
            return tok[:, 0, :]
        else:
            raise ValueError(f"Unknown pool: {pool!r}")

    def model_info(self) -> Dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model":            "ELMo (BiLSTM)",
            "num_layers":       self.lm.num_layers,
            "hidden_dim":       self.lm.out_dim,
            "total_params":     f"{total:,}",
            "trainable_params": f"{trainable:,}",
            "size_mb":          round(total * 4 / 1024 ** 2, 1),
        }


# ═════════════════════════════════════════════════════════════════
#  ELMo–BERT Hybrid  (gated fusion)
# ═════════════════════════════════════════════════════════════════
class ELMoBERTHybrid(nn.Module):
    """
    Fuses ELMo contextual embeddings with BERT hidden states.

    Fusion modes
    ─────────────
    "concat" : out_dim = elmo_dim + bert_dim
    "add"    : out_dim = bert_dim  (projects ELMo → bert_dim first)
    "gate"   : α·ELMo_proj + (1−α)·BERT   (α learned per position)
    """

    def __init__(
        self,
        elmo_dim: int = 1024,
        bert_dim: int = 768,
        fusion:   str = "gate",
    ):
        super().__init__()
        self.fusion = fusion

        if fusion == "concat":
            self.out_dim = elmo_dim + bert_dim
        elif fusion == "add":
            self.proj    = nn.Linear(elmo_dim, bert_dim)
            self.out_dim = bert_dim
        elif fusion == "gate":
            self.proj    = nn.Linear(elmo_dim, bert_dim)
            self.gate    = nn.Linear(bert_dim * 2, 1)
            self.out_dim = bert_dim
        else:
            raise ValueError(f"Unknown fusion: {fusion!r}")

    def forward(
        self, elmo_h: torch.Tensor, bert_h: torch.Tensor
    ) -> torch.Tensor:
        """
        elmo_h : [B, L, elmo_dim]
        bert_h : [B, L, bert_dim]
        returns: [B, L, out_dim]
        """
        if self.fusion == "concat":
            return torch.cat([elmo_h, bert_h], dim=-1)

        elmo_proj = self.proj(elmo_h)

        if self.fusion == "add":
            return bert_h + elmo_proj

        # Gated: α·ELMo + (1−α)·BERT
        alpha = torch.sigmoid(
            self.gate(torch.cat([bert_h, elmo_proj], dim=-1))
        )
        return alpha * elmo_proj + (1.0 - alpha) * bert_h
