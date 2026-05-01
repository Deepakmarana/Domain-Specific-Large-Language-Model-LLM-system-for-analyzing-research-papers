"""
scripts/train_summarizer.py
===========================
Fine-tune T5-small + Prefix Tuning summariser.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from config import SystemConfig
from data.preprocess import DEMO_PAPERS, build_summary_pairs, random_split
from evaluation.metrics import EvaluationSuite
from models.summarizer import ResearchSummarizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train_sum")


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def build_demo_pairs():
    return build_summary_pairs(DEMO_PAPERS)


def main() -> None:
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/splits")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="outputs/checkpoints/summarizer")
    args = ap.parse_args()

    cfg = SystemConfig()
    cfg.summarizer.epochs = args.epochs
    cfg.summarizer.lr = args.lr

    src_p = Path(args.data) / "train_sum.json"
    if src_p.exists():
        data = json.load(open(src_p))
        sources = [d["source"] for d in data]
        targets = [d["target"] for d in data]
        vp = Path(args.data) / "val_sum.json"
        if vp.exists():
            vd = json.load(open(vp))
            vsrc = [d["source"] for d in vd]
            vtgt = [d["target"] for d in vd]
        else:
            vsrc, vtgt = sources[:1], targets[:1]
    else:
        log.warning("No summarization data found; using expanded built-in demo pairs")
        demo_pairs = build_demo_pairs()
        train_pairs, val_pairs, _ = random_split(demo_pairs, seed=cfg.seed)
        sources = [d["source"] for d in train_pairs]
        targets = [d["target"] for d in train_pairs]
        vsrc = [d["source"] for d in val_pairs]
        vtgt = [d["target"] for d in val_pairs]

    log.info("Train: %d  Val: %d", len(sources), len(vsrc))
    summ = ResearchSummarizer(cfg)
    history = summ.fine_tune(sources, targets, vsrc, vtgt)

    suite = EvaluationSuite()
    rls = [suite.rouge_l(r, summ.summarize(s)) for s, r in zip(vsrc, vtgt)]
    log.info("Val ROUGE-L F1 = %.4f", sum(rls) / max(len(rls), 1))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(summ.model.state_dict(), out / "model.pt")
    json.dump({"history": history, "val_rouge_l": rls}, open(out / "report.json", "w"), indent=2)
    log.info("Saved -> %s", out)


if __name__ == "__main__":
    main()
