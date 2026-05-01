"""
scripts/export_model.py
=======================
Quantize a trained model and export it as INT8 or FP32.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from config import SystemConfig
from models.classifier import SectionClassifier
from models.summarizer import ResearchSummarizer
from techniques.quantization import QuantizationManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("export")


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def main() -> None:
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["classifier", "summarizer"], default="classifier")
    ap.add_argument("--dtype", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="outputs/checkpoints/exported")
    args = ap.parse_args()

    cfg = SystemConfig()
    if args.model == "classifier":
        wrapper = SectionClassifier(cfg)
        model = wrapper.model
    else:
        wrapper = ResearchSummarizer(cfg)
        model = wrapper.model

    if args.ckpt and Path(args.ckpt).exists():
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        log.info("Loaded checkpoint: %s", args.ckpt)

    qm = QuantizationManager(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"{args.model}_{args.dtype}.pt"

    if args.dtype == "int8":
        report = qm.benchmark(model)
        quantized = qm.dynamic_quantize(model)
        torch.save(quantized.state_dict(), out_file)
        log.info(
            "INT8: %.1f -> %.1f MB (%.1fx) saved -> %s",
            report["fp32_size_mb"],
            report["int8_size_mb"],
            report["compression_ratio"],
            out_file,
        )
    else:
        torch.save(model.state_dict(), out_file)
        log.info("FP32 saved -> %s", out_file)


if __name__ == "__main__":
    main()
