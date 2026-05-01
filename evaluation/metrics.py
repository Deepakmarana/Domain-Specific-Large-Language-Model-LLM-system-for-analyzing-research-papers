"""
evaluation/metrics.py
=====================
All metrics implemented from scratch — pure Python, no dependencies.

Exports
-------
rouge_l(ref, hyp)                   → {"f1", "precision", "recall"}
classification_report(y_true, y_pred) → full report dict
efficiency_report(...)              → size / latency / memory dict
EvaluationSuite                     → unified interface
"""

import re
import logging
from typing import Dict, List, Optional

log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════
#  LCS — space-optimised O(m·n) dynamic programming
# ═════════════════════════════════════════════════════════════════
def _lcs(x: List, y: List) -> int:
    """Return length of longest common subsequence of x and y."""
    m, n = len(x), len(y)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                curr[j] = prev[j-1] + 1
            else:
                curr[j] = max(curr[j-1], prev[j])
        prev = curr
    return prev[n]


# ═════════════════════════════════════════════════════════════════
#  ROUGE-L
#
#  ROUGE-L_P  = LCS / |hyp|          (precision)
#  ROUGE-L_R  = LCS / |ref|          (recall)
#  ROUGE-L_F  = 2·P·R / (P + R)      (F1, β=1)
# ═════════════════════════════════════════════════════════════════
def rouge_l(reference: str, hypothesis: str, beta: float = 1.0) -> Dict:
    """
    Compute ROUGE-L scores.

    Parameters
    ----------
    reference  : ground-truth text
    hypothesis : generated text
    beta       : F-measure weight (1.0 = harmonic mean)

    Returns
    -------
    {"precision": float, "recall": float, "f1": float}
    """
    def _tok(s): return re.findall(r"\b\w+\b", s.lower())

    r_tok = _tok(reference)
    h_tok = _tok(hypothesis)

    if not r_tok or not h_tok:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs(r_tok, h_tok)
    P   = lcs / len(h_tok)
    R   = lcs / len(r_tok)
    den = beta**2 * P + R
    F   = (1 + beta**2) * P * R / den if den > 1e-9 else 0.0

    return {
        "precision": round(P, 4),
        "recall":    round(R, 4),
        "f1":        round(F, 4),
    }


# ═════════════════════════════════════════════════════════════════
#  Classification metrics
# ═════════════════════════════════════════════════════════════════
def classification_report(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
) -> Dict:
    """
    Full classification report.

    Returns
    -------
    {
      "accuracy":    float,
      "macro_f1":    float,
      "weighted_f1": float,
      "per_class":   {label: {"precision", "recall", "f1", "support"}},
      "confusion_matrix": List[List[int]],
      "labels":      List[str],
    }
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    l2i = {l: i for i, l in enumerate(labels)}
    n   = len(labels)

    # Build confusion matrix
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        if t in l2i and p in l2i:
            cm[l2i[t]][l2i[p]] += 1

    # Per-class P / R / F1
    per_class: Dict[str, Dict] = {}
    for i, label in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i][c] for c in range(n)) - tp
        P  = tp / (tp + fp) if tp + fp else 0.0
        R  = tp / (tp + fn) if tp + fn else 0.0
        F  = 2 * P * R / (P + R) if P + R else 0.0
        per_class[label] = {
            "precision": round(P, 4),
            "recall":    round(R, 4),
            "f1":        round(F, 4),
            "support":   sum(cm[i]),
        }

    total   = len(y_true)
    correct = sum(cm[i][i] for i in range(n))
    acc     = correct / total if total else 0.0

    macro_f1    = sum(v["f1"] for v in per_class.values()) / n if n else 0.0
    weighted_f1 = (
        sum(per_class[l]["f1"] * per_class[l]["support"] for l in labels)
        / max(total, 1)
    )

    return {
        "accuracy":         round(acc, 4),
        "macro_f1":         round(macro_f1, 4),
        "weighted_f1":      round(weighted_f1, 4),
        "per_class":        per_class,
        "confusion_matrix": cm,
        "labels":           labels,
    }


# ═════════════════════════════════════════════════════════════════
#  Efficiency metrics
# ═════════════════════════════════════════════════════════════════
def efficiency_report(
    model_mb:     float,
    latency_ms:   float,
    memory_mb:    float,
    baseline_mb:  Optional[float] = None,
) -> Dict:
    r = {
        "model_size_mb": round(model_mb, 2),
        "latency_ms":    round(latency_ms, 2),
        "memory_mb":     round(memory_mb, 2),
    }
    if baseline_mb:
        r["compression_ratio"] = round(baseline_mb / max(model_mb, 1e-9), 2)
    return r


# ═════════════════════════════════════════════════════════════════
#  EvaluationSuite — unified interface used by main.py
# ═════════════════════════════════════════════════════════════════
class EvaluationSuite:
    """Single object for all metric computations."""

    def rouge_l(self, ref: str, hyp: str) -> float:
        scores = rouge_l(ref, hyp)
        log.info("ROUGE-L  F1=%.4f  P=%.4f  R=%.4f",
                 scores["f1"], scores["precision"], scores["recall"])
        return scores["f1"]

    def rouge_l_full(self, ref: str, hyp: str) -> Dict:
        return rouge_l(ref, hyp)

    def classification(
        self, y_true: List[str], y_pred: List[str]
    ) -> Dict:
        r = classification_report(y_true, y_pred)
        log.info(
            "Classification  acc=%.4f  macro-F1=%.4f  weighted-F1=%.4f",
            r["accuracy"], r["macro_f1"], r["weighted_f1"],
        )
        return r

    def efficiency(
        self,
        model_mb:   float,
        latency_ms: float,
        memory_mb:  float,
        baseline_mb: Optional[float] = None,
    ) -> Dict:
        return efficiency_report(model_mb, latency_ms, memory_mb, baseline_mb)
