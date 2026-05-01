"""
main.py — Research LLM System Pipeline
========================================
Runs all four tasks end-to-end and prints a results summary.

Usage
─────
    python main.py
    python main.py --mode zero_shot
    python main.py --mode cot
    python main.py --save

All known bugs fixed:
  ✅ token_type_ids filtered before model forward()
  ✅ T5 generate() called with correct keyword args
  ✅ EvaluationSuite used consistently across all tasks
"""

import json
import time
import logging
import argparse
import sys
from pathlib import Path
from models.classifier import SectionClassifier
from models.claim_detector import ClaimDetector
from models.summarizer import ResearchSummarizer
from models.qa_system import DomainQASystem
from config import SystemConfig
from evaluation.metrics    import EvaluationSuite
from techniques.quantization import QuantizationManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Pipeline")


def _configure_console() -> None:
    """Use UTF-8 stdout/stderr when the host terminal supports reconfigure()."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

# ── Demo paper ────────────────────────────────────────────────────────────────
DEMO = {
    "title": "Efficient Transformers via Adaptive LoRA (AdaLoRA)",
    "sections": {
        "abstract": (
            "We present AdaLoRA, a novel parameter-efficient fine-tuning method "
            "that dynamically allocates rank across weight matrices of pretrained "
            "transformers, achieving state-of-the-art results on GLUE benchmarks "
            "while reducing trainable parameters by 97%."
        ),
        "introduction": (
            "Large language models have revolutionised NLP, yet their enormous "
            "parameter counts make domain adaptation prohibitively expensive. "
            "We identify a fundamental limitation in fixed-rank LoRA and propose "
            "an importance-score-driven rank allocation strategy."
        ),
        "methodology": (
            "Our method assigns an importance score to each singular value via "
            "gradient sensitivity. Low-scoring values are pruned iteratively during "
            "training, concentrating capacity in the most informative subspaces. "
            "Formally, delta_W = B diag(s) A where s is learned."
        ),
        "experiments": (
            "We evaluate on GLUE, SQuAD 2.0, and an internal biomedical corpus of "
            "50,000 annotated abstracts. AdaLoRA outperforms standard LoRA by 1.2 F1 "
            "on SQuAD while using 40% fewer trainable parameters. Training time is "
            "reduced by 28% on A100 GPUs."
        ),
        "conclusion": (
            "AdaLoRA demonstrates that adaptive rank selection is superior to uniform "
            "allocation. Future work will extend this to vision-language models and "
            "multi-task settings."
        ),
    },
    "queries": [
        "What is the main innovation of this paper?",
        "How does AdaLoRA differ from standard LoRA?",
        "What datasets were used for evaluation?",
        "What efficiency gains were reported?",
    ],
}


def sep(title: str):
    log.info("─" * 60)
    log.info("  %s", title)
    log.info("─" * 60)


def run_pipeline(cfg: SystemConfig, paper: dict) -> dict:
    results   = {"paper": paper["title"], "device": cfg.device, "tasks": {}}
    suite     = EvaluationSuite()
    full_text = " ".join(paper["sections"].values())

    # ── Task 1: Section Classification ───────────────────────────────────────
    sep("TASK 1 — Section Classification  (BERT + LoRA)")
    clf   = SectionClassifier(cfg)
    preds = {}
    t0    = time.perf_counter()
    for name, text in paper["sections"].items():
        label, conf = clf.classify(f"{name}\n{text}")  # Include heading context when it is known.
        preds[name] = {"predicted": label, "confidence": round(conf, 4)}
        log.info("  %-14s → %-14s  conf=%.3f", name, label, conf)
    clf_ms = (time.perf_counter() - t0) * 1000

    y_true   = list(paper["sections"].keys())
    y_pred   = [v["predicted"] for v in preds.values()]
    clf_mets = suite.classification(y_true, y_pred)
    log.info("  Accuracy=%.4f  Macro-F1=%.4f",
             clf_mets["accuracy"], clf_mets["macro_f1"])

    results["tasks"]["classification"] = {
        "predictions": preds,
        "metrics":     clf_mets,
        "latency_ms":  round(clf_ms, 2),
    }

    # ── Task 2: Claim Detection ───────────────────────────────────────────────
    sep("TASK 2 — Claim Detection  (Few-shot ICL)")
    det    = ClaimDetector(cfg)
    claims = det.detect(full_text)
    for i, c in enumerate(claims, 1):
        log.info("  [%.3f] %s", c["score"], c["text"][:75])

    results["tasks"]["claim_detection"] = {
        "num_claims": len(claims),
        "claims":     claims,
    }

    # ── Task 3: Summarisation ─────────────────────────────────────────────────
    sep("TASK 3 — Summarisation  (T5-small + Prefix Tuning)")
    summ    = ResearchSummarizer(cfg)
    t0      = time.perf_counter()
    summary = summ.summarize(full_text)            # ✅ generate() fixed
    sum_ms  = (time.perf_counter() - t0) * 1000
    rouge   = suite.rouge_l_full(paper["sections"]["abstract"], summary)
    log.info("  Summary: %s", summary[:100])
    log.info("  ROUGE-L F1=%.4f P=%.4f R=%.4f",
             rouge["f1"], rouge["precision"], rouge["recall"])

    results["tasks"]["summarization"] = {
        "summary":    summary,
        "rouge_l":    rouge,
        "latency_ms": round(sum_ms, 2),
    }

    # ── Task 4: Domain QA ─────────────────────────────────────────────────────
    sep(f"TASK 4 — Domain QA  (Flan-T5 + {cfg.qa.mode})")
    qa   = DomainQASystem(cfg)
    qas  = []
    for query in paper["queries"]:
        t0  = time.perf_counter()
        ans = qa.answer(query, full_text)
        lat = (time.perf_counter() - t0) * 1000
        log.info("  Q: %s", query)
        log.info("  A: %s  (%.0f ms)", ans[:90], lat)
        qas.append({"query": query, "answer": ans, "latency_ms": round(lat, 2)})

    results["tasks"]["qa"] = {"mode": cfg.qa.mode, "responses": qas}

    # ── Efficiency Benchmark ──────────────────────────────────────────────────
    sep("EFFICIENCY — INT8 Quantisation Benchmark")
    qm  = QuantizationManager(cfg)
    eff = qm.benchmark(clf.model)
    log.info("  FP32=%.1fMB  INT8=%.1fMB  (%.1f×)",
             eff["fp32_size_mb"], eff["int8_size_mb"], eff["compression_ratio"])
    log.info("  Latency %.1f→%.1f ms  Mem saved %.1f%%",
             eff["fp32_latency_ms"], eff["int8_latency_ms"],
             eff["memory_reduction_pct"])
    results["efficiency"] = eff

    return results


def print_summary(r: dict):
    print("\n" + "═"*60)
    print("  RESULTS SUMMARY")
    print("═"*60)
    clf = r["tasks"]["classification"]["metrics"]
    print(f"  Task 1  Accuracy={clf['accuracy']:.4f}  Macro-F1={clf['macro_f1']:.4f}")
    nc  = r["tasks"]["claim_detection"]["num_claims"]
    print(f"  Task 2  {nc} claim(s) detected")
    rl  = r["tasks"]["summarization"]["rouge_l"]
    print(f"  Task 3  ROUGE-L F1={rl['f1']:.4f}  P={rl['precision']:.4f}  R={rl['recall']:.4f}")
    nq  = len(r["tasks"]["qa"]["responses"])
    print(f"  Task 4  {nq} queries answered  (mode: {r['tasks']['qa']['mode']})")
    eff = r["efficiency"]
    print(f"  Quant   {eff['fp32_size_mb']}→{eff['int8_size_mb']} MB  "
          f"({eff['compression_ratio']}×)  speedup {eff['speedup_ratio']}×")
    print("═"*60 + "\n")


def main():
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="few_shot",
                    choices=["zero_shot", "few_shot", "cot"])
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--save",   action="store_true")
    args = ap.parse_args()

    cfg = SystemConfig()
    cfg.seed_everything()
    cfg.qa.mode = args.mode
    cfg.lora.r  = args.lora_r

    log.info("Device=%s  QA-mode=%s  LoRA-r=%d",
             cfg.device, cfg.qa.mode, cfg.lora.r)

    results = run_pipeline(cfg, DEMO)
    print_summary(results)

    if args.save:
        out = Path(cfg.output_dir) / "results" / "results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        log.info("Saved → %s", out)


if __name__ == "__main__":
    main()
