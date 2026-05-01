"""
scripts/train_classifier.py
============================
Fine-tune the BERT + LoRA section classifier.

Usage
─────
    python scripts/train_classifier.py
    python scripts/train_classifier.py --epochs 5 --lora_r 8 --data data/splits
"""
import argparse, json, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from config import SystemConfig
from data.preprocess import DEMO_PAPERS, balance_classes, segment_paper, stratified_split
from evaluation.metrics import EvaluationSuite
from models.classifier import SectionClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train_clf")

def build_demo_records():
    records = []
    for paper in DEMO_PAPERS:
        records.extend(segment_paper(paper))
    return balance_classes(records, target_min=24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",    default="data/splits")
    ap.add_argument("--epochs",  type=int,   default=8)
    ap.add_argument("--lora_r",  type=int,   default=8)
    ap.add_argument("--lr",      type=float, default=2e-4)
    ap.add_argument("--out",     default="outputs/checkpoints/classifier")
    args = ap.parse_args()

    cfg = SystemConfig()
    cfg.lora.r           = args.lora_r
    cfg.classifier.epochs = args.epochs
    cfg.classifier.lr    = args.lr

    train_p = Path(args.data) / "train.json"
    if train_p.exists():
        data = json.load(open(train_p))
        train_texts  = [d["text"]  for d in data]
        train_labels = [cfg.classifier.label_names.index(d["label"]) for d in data]
        val_p = Path(args.data) / "val.json"
        if val_p.exists():
            vdata = json.load(open(val_p))
            val_texts  = [d["text"]  for d in vdata]
            val_labels = [cfg.classifier.label_names.index(d["label"]) for d in vdata]
        else:
            val_texts = train_texts[:7]; val_labels = train_labels[:7]
    else:
        log.warning("No data found — using expanded built-in demo corpus")
        demo_records = build_demo_records()
        train_data, val_data, _ = stratified_split(demo_records, seed=cfg.seed)
        train_texts  = [d["text"] for d in train_data]
        train_labels = [cfg.classifier.label_names.index(d["label"]) for d in train_data]
        val_texts    = [d["text"] for d in val_data]
        val_labels   = [cfg.classifier.label_names.index(d["label"]) for d in val_data]

    log.info("Train: %d  Val: %d", len(train_texts), len(val_texts))
    clf     = SectionClassifier(cfg)
    history = clf.fine_tune(train_texts, train_labels, val_texts, val_labels)

    suite  = EvaluationSuite()
    y_pred = [clf.classify(t)[0] for t in val_texts]
    y_true = [cfg.classifier.label_names[i] for i in val_labels]
    rep    = suite.classification(y_true, y_pred)
    log.info("Val  Acc=%.4f  Macro-F1=%.4f", rep["accuracy"], rep["macro_f1"])

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(clf.model.state_dict(), out / "model.pt")
    json.dump({"history": history, "val_metrics": rep}, open(out/"report.json","w"), indent=2)
    log.info("Saved → %s", out)

if __name__ == "__main__": main()
