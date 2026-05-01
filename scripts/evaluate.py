"""
scripts/evaluate.py
===================
Full evaluation suite across all four tasks.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import SystemConfig
from evaluation.metrics import EvaluationSuite
from models.claim_detector import ClaimDetector
from models.classifier import SectionClassifier
from models.qa_system import DomainQASystem
from models.summarizer import ResearchSummarizer
from techniques.quantization import QuantizationManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("evaluate")


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


DEMO = [
    {
        "text": "We propose AdaLoRA, a novel PEFT method that reduces trainable parameters "
                "by 97% while achieving state-of-the-art results on GLUE benchmarks.",
        "label": "abstract",
        "query": "What is the main contribution?",
    },
    {
        "text": "Experiments are conducted on GLUE, SQuAD 2.0, and an internal biomedical "
                "corpus of 50,000 annotated research abstracts.",
        "label": "experiments",
        "query": "Which datasets were used?",
    },
]


def main() -> None:
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default="outputs/results/eval.json")
    args = ap.parse_args()

    cfg = SystemConfig()
    suite = EvaluationSuite()
    samples = json.load(open(args.input)) if args.input and Path(args.input).exists() else DEMO
    report = {}

    log.info("Evaluating on %d samples", len(samples))

    log.info("--- Task 1: Classification")
    clf = SectionClassifier(cfg)
    y_true, y_pred, t0 = [], [], time.perf_counter()
    for sample in samples:
        pred, _ = clf.classify(sample["text"])
        y_true.append(sample.get("label", "abstract"))
        y_pred.append(pred)
    report["classification"] = {
        **suite.classification(y_true, y_pred),
        "avg_latency_ms": round((time.perf_counter() - t0) * 1000 / len(samples), 2),
    }

    log.info("--- Task 2: Claim Detection")
    det = ClaimDetector(cfg)
    counts = [len(det.detect(sample["text"])) for sample in samples]
    report["claim_detection"] = {"avg_claims": round(sum(counts) / max(len(counts), 1), 2)}

    log.info("--- Task 3: Summarization")
    summ = ResearchSummarizer(cfg)
    rls, t0 = [], time.perf_counter()
    for sample in samples:
        rls.append(suite.rouge_l(sample["text"][:300], summ.summarize(sample["text"])))
    report["summarization"] = {
        "avg_rouge_l": round(sum(rls) / max(len(rls), 1), 4),
        "avg_latency_ms": round((time.perf_counter() - t0) * 1000 / len(samples), 2),
    }

    log.info("--- Task 4: QA")
    qa = DomainQASystem(cfg)
    t0 = time.perf_counter()
    for sample in samples:
        qa.answer(sample.get("query", "What is the contribution?"), sample["text"])
    report["qa"] = {"avg_latency_ms": round((time.perf_counter() - t0) * 1000 / len(samples), 2)}

    log.info("--- Quantization Benchmark")
    report["efficiency"] = QuantizationManager(cfg).benchmark(clf.model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_path, "w"), indent=2)
    log.info("Report saved -> %s", out_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
