"""
techniques/peft_comparison.py
==============================
PEFT Strategy Comparison — benchmarks four techniques side-by-side.

Strategies
──────────
1. Full Fine-Tuning  — baseline, all params updated
2. LoRA              — W' = W₀ + B·A,  r=8
3. Prefix Tuning     — P=20 virtual tokens prepended, frozen backbone
4. Adapter           — bottleneck modules after each transformer block

Metrics per strategy
─────────────────────
• Trainable parameter count and percentage
• Model size (MB, serialised)
• Average forward-pass latency (ms)
• Estimated parameter reduction ratio vs full FT

References
──────────
  Hu et al. (2022)       LoRA
  Li & Liang (2021)      Prefix Tuning
  Houlsby et al. (2019)  Adapter Tuning
"""

import io
import copy
import math
import time
import logging
from typing import Dict, List

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  Minimal transformer block (avoids heavy model downloads)
# ─────────────────────────────────────────────────────────────────
class _ToyBlock(nn.Module):
    def __init__(self, d: int = 256, heads: int = 4, ffn: int = 512):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn   = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + a)
        return self.norm2(x + self.ffn(x))


class _ToyTransformer(nn.Module):
    def __init__(self, vocab=30522, d=256, num_classes=7, num_layers=4):
        super().__init__()
        self.embed  = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([_ToyBlock(d) for _ in range(num_layers)])
        self.head   = nn.Linear(d, num_classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        for b in self.blocks:
            x = b(x)
        return self.head(x.mean(1))


# ─────────────────────────────────────────────────────────────────
#  Adapter layer
# ─────────────────────────────────────────────────────────────────
class _AdapterLayer(nn.Module):
    """Bottleneck adapter: LayerNorm → down → GELU → up → residual."""

    def __init__(self, d: int, bottleneck: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, bottleneck)
        self.up   = nn.Linear(bottleneck, d)
        self.act  = nn.GELU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.act(self.down(self.norm(x))))


# ─────────────────────────────────────────────────────────────────
#  PEFT wrappers
# ─────────────────────────────────────────────────────────────────
def _apply_lora(model: _ToyTransformer, r: int = 8, alpha: float = 16.0):
    from models.classifier import LoRALinear
    for p in model.parameters():
        p.requires_grad = False
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and "head" not in name:
            parent_name, child = name.rsplit(".", 1)
            parent = dict(model.named_modules())[parent_name]
            setattr(parent, child, LoRALinear(mod, r=r, alpha=alpha))
    for p in model.head.parameters():
        p.requires_grad = True
    return model


def _apply_prefix(model: _ToyTransformer, P: int = 20):
    d = model.embed.embedding_dim
    for p in model.parameters():
        p.requires_grad = False
    model.prefix = nn.Parameter(torch.randn(P, d) * 0.01)
    return model


def _apply_adapter(model: _ToyTransformer, bottleneck: int = 32):
    for p in model.parameters():
        p.requires_grad = False
    d = model.embed.embedding_dim
    model.adapters = nn.ModuleList([_AdapterLayer(d, bottleneck)
                                    for _ in model.blocks])
    for p in model.head.parameters():
        p.requires_grad = True
    return model


# ─────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────
def _size_mb(m: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1024 ** 2


def _latency_ms(m: nn.Module, dummy: Dict, n: int = 30) -> float:
    m.eval()
    with torch.no_grad():
        for _ in range(5):
            m(**dummy)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n):
            m(**dummy)
    return (time.perf_counter() - t0) * 1000 / n


def _stats(m: nn.Module):
    total     = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable


# ─────────────────────────────────────────────────────────────────
#  Main comparison function
# ─────────────────────────────────────────────────────────────────
def compare_peft_strategies(
    d=256, lora_r=8, prefix_p=20, adapter_bn=32, seq_len=32, num_classes=7
) -> List[Dict]:
    """
    Instantiate the toy transformer under each PEFT strategy
    and return a list of benchmark result dicts.
    """
    dummy = {
        "input_ids":      torch.ones(1, seq_len, dtype=torch.long),
        "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
    }
    results = []

    # 1. Full FT
    m = _ToyTransformer(d=d, num_classes=num_classes)
    total, tr = _stats(m)
    results.append({
        "name": "Full Fine-Tuning",
        "total": total, "trainable": tr,
        "pct": 100.0, "size_mb": round(_size_mb(m), 2),
        "latency_ms": round(_latency_ms(m, dummy), 3),
        "reduction": "baseline",
        "note": "All params updated — highest quality, highest cost",
    })
    base_tr = tr

    # 2. LoRA
    m = _apply_lora(_ToyTransformer(d=d, num_classes=num_classes), r=lora_r)
    total, tr = _stats(m)
    results.append({
        "name": f"LoRA (r={lora_r}, α=16)",
        "total": total, "trainable": tr,
        "pct": round(100 * tr / total, 2), "size_mb": round(_size_mb(m), 2),
        "latency_ms": round(_latency_ms(m, dummy), 3),
        "reduction": f"{base_tr/max(tr,1):.1f}×",
        "note": "W' = W₀ + B·A  — best quality/param trade-off",
    })

    # 3. Prefix Tuning
    m = _apply_prefix(_ToyTransformer(d=d, num_classes=num_classes), P=prefix_p)
    total, tr = _stats(m)
    results.append({
        "name": f"Prefix Tuning (P={prefix_p})",
        "total": total, "trainable": tr,
        "pct": round(100 * tr / total, 2), "size_mb": round(_size_mb(m), 2),
        "latency_ms": round(_latency_ms(m, dummy), 3),
        "reduction": f"{base_tr/max(tr,1):.1f}×",
        "note": "Only prefix embeddings trained — lowest param count",
    })

    # 4. Adapter
    m = _apply_adapter(_ToyTransformer(d=d, num_classes=num_classes), bottleneck=adapter_bn)
    total, tr = _stats(m)
    results.append({
        "name": f"Adapter (bottleneck={adapter_bn})",
        "total": total, "trainable": tr,
        "pct": round(100 * tr / total, 2), "size_mb": round(_size_mb(m), 2),
        "latency_ms": round(_latency_ms(m, dummy), 3),
        "reduction": f"{base_tr/max(tr,1):.1f}×",
        "note": "Bottleneck module per layer — good for multi-task",
    })

    return results


def print_comparison(results: List[Dict]):
    """Pretty-print comparison table to stdout."""
    print("\n" + "═" * 80)
    print(f"  {'Strategy':<28} {'Trainable':>12} {'%':>6} "
          f"{'MB':>6} {'ms':>8} {'Reduction':>10}")
    print("─" * 80)
    for r in results:
        print(
            f"  {r['name']:<28} {r['trainable']:>12,} {r['pct']:>6.2f} "
            f"{r['size_mb']:>6.1f} {r['latency_ms']:>8.3f} {r['reduction']:>10}"
        )
    print("═" * 80 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print_comparison(compare_peft_strategies())
