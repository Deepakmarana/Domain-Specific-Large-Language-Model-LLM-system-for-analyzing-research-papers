"""
techniques/quantization.py
===========================
INT8 Quantisation — Dynamic and Static strategies.

Dynamic INT8
    Weights → INT8 at save time.  Activations quantised per-batch at runtime.
    No calibration data required.  ~3–4× size reduction.

Static INT8
    Both weights and activations stored as INT8 with fixed scale/zero-point
    computed from a calibration dataset (~100 samples).

Maths
    W_q = round(W / S)    S = max(|W|) / 127    (per-tensor symmetric)
    Error bound: |ΔW| ≤ S/2 per element
    FP32 = 4 bytes → INT8 = 1 byte → ~4× compression

Used by
    scripts/export_model.py   (export quantised model)
    main.py                   (efficiency benchmark)
"""

import io
import copy
import time
import logging
from typing import Dict

log = logging.getLogger(__name__)


def _model_size_mb(model) -> float:
    """Serialize state dict to buffer and return byte count in MB."""
    import torch
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024 ** 2


def _avg_latency_ms(model, dummy: Dict, n: int = 20, warmup: int = 3) -> float:
    """Average forward-pass latency in ms (CPU)."""
    import torch
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            try:
                model(**dummy)
            except Exception:
                return -1.0
    times = []
    with torch.no_grad():
        for _ in range(n):
            t0 = time.perf_counter()
            try:
                model(**dummy)
            except Exception:
                return -1.0
            times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)


class QuantizationManager:
    """
    Manages INT8 quantisation and efficiency benchmarking.
    Called from main.py and scripts/export_model.py.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    # ── Dynamic INT8 ─────────────────────────────────────────
    def dynamic_quantize(self, model):
        """
        Apply PyTorch dynamic INT8 to all nn.Linear layers.
        Returns a new quantised model; original is untouched.
        """
        import torch
        import torch.nn as nn

        q = torch.quantization.quantize_dynamic(
            copy.deepcopy(model).cpu().eval(),
            {nn.Linear},
            dtype=torch.qint8,
        )
        log.info(
            "Dynamic INT8 | %.1f MB → %.1f MB",
            _model_size_mb(model), _model_size_mb(q),
        )
        return q

    # ── Static INT8 ──────────────────────────────────────────
    def static_quantize(self, model, calibration_loader):
        """
        Post-training static INT8.
        Requires calibration_loader (DataLoader) to compute activation ranges.

        Steps
        ─────
        1. Insert QConfig observers.
        2. Run calibration data through model.
        3. Convert observers → fixed scale/zero-point INT8 ops.
        """
        import torch
        import torch.quantization as tq

        m = copy.deepcopy(model).cpu().eval()
        m.qconfig = tq.get_default_qconfig(self.cfg.quant.backend)
        tq.prepare(m, inplace=True)

        log.info("Calibrating (%d batches)…", len(calibration_loader))
        with torch.no_grad():
            for batch in calibration_loader:
                try:
                    m(**{k: v.cpu() for k, v in batch.items()})
                except Exception:
                    pass

        tq.convert(m, inplace=True)
        log.info("Static INT8 | %.1f MB", _model_size_mb(m))
        return m

    # ── Benchmark ─────────────────────────────────────────────
    def benchmark(self, model) -> Dict:
        """
        Compare FP32 vs Dynamic-INT8 across size, latency, memory.
        Called at the end of every pipeline run in main.py.
        """
        import torch

        dummy = {
            "input_ids":      torch.ones(1, 64, dtype=torch.long),
            "attention_mask": torch.ones(1, 64, dtype=torch.long),
        }

        fp32 = copy.deepcopy(model).cpu().eval()
        fp32_sz  = _model_size_mb(fp32)
        fp32_lat = _avg_latency_ms(fp32, dummy, n=10)

        int8     = self.dynamic_quantize(fp32)
        int8_sz  = _model_size_mb(int8)
        int8_lat = _avg_latency_ms(int8, dummy, n=10)

        ratio   = fp32_sz  / max(int8_sz, 1e-9)
        speedup = fp32_lat / max(int8_lat, 1e-9) if int8_lat > 0 else 0.0

        try:
            import torch
            peak_mem = (
                torch.cuda.max_memory_allocated() / 1024 ** 2
                if torch.cuda.is_available() else 0.0
            )
        except Exception:
            peak_mem = 0.0

        report = {
            "fp32_size_mb":         round(fp32_sz,  2),
            "int8_size_mb":         round(int8_sz,  2),
            "compression_ratio":    round(ratio,    2),
            "fp32_latency_ms":      round(fp32_lat, 2),
            "int8_latency_ms":      round(int8_lat, 2),
            "speedup_ratio":        round(speedup,  2),
            "peak_memory_mb":       round(peak_mem, 2),
            "memory_reduction_pct": round((1 - int8_sz / max(fp32_sz, 1e-9)) * 100, 1),
        }

        log.info(
            "Benchmark | FP32=%.1f MB  INT8=%.1f MB  (%.1f×)  "
            "lat %.1f→%.1f ms  (%.1f×)",
            fp32_sz, int8_sz, ratio, fp32_lat, int8_lat, speedup,
        )
        return report
