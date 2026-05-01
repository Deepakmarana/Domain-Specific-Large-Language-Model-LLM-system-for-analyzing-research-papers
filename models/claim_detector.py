"""
models/claim_detector.py
========================
Task 2 — Innovation Claim Identification

Strategy
────────
  1. Regex pre-filter (15 novelty markers)   → candidate sentences
  2. Few-shot prompt validation               → YES/NO per candidate
  3. Confidence score (marker density + position ratio)

No gradient updates — pure few-shot in-context learning (ICL).

Imports
───────
  config.py              → SystemConfig
  techniques/prompts.py  → PromptBuilder.few_shot_claim()
"""

import re
import logging
from typing import Dict, List, Optional

from config import SystemConfig
from techniques.prompts import PromptBuilder

log = logging.getLogger(__name__)


# ── Novelty marker patterns ───────────────────────────────────────────────
_MARKERS = [
    r"\bnovel\b",           r"\bfirst\b",
    r"\bpropose[sd]?\b",    r"\bintroduce[sd]?\b",
    r"\binnovati(?:on|ve)\b", r"\bstate.of.the.art\b",
    r"\boutperform[s]?\b",  r"\bsignificant(?:ly)?\b",
    r"\bachieve[sd]?\b",    r"\bdemonstrate[sd]?\b",
    r"\bcontribut(?:e|ion)\b", r"\badvance[sd]?\b",
    r"\bimprove[sd]?\b",    r"\bsuperior\b",
    r"\bnew approach\b",
]
PATTERN = re.compile("|".join(_MARKERS), re.IGNORECASE)


# ── Built-in few-shot exemplar bank ──────────────────────────────────────
FEW_SHOT_EXEMPLARS: List[Dict] = [
    {
        "sentence":  "We propose AdaLoRA, a novel method that adaptively "
                     "allocates the parameter budget among weight matrices.",
        "is_claim":  True,
        "reason":    "Proposes a named novel technique.",
    },
    {
        "sentence":  "Transformer models have been widely used in NLP since 2017.",
        "is_claim":  False,
        "reason":    "States a historical fact.",
    },
    {
        "sentence":  "Our method reduces training time by 28 % while achieving "
                     "state-of-the-art performance on GLUE.",
        "is_claim":  True,
        "reason":    "Reports measurable improvement + SOTA claim.",
    },
    {
        "sentence":  "We experiment on three datasets: SQuAD, GLUE, and CoNLL.",
        "is_claim":  False,
        "reason":    "Describes experimental setup only.",
    },
    {
        "sentence":  "To the best of our knowledge, this is the first application "
                     "of rank-adaptive decomposition to vision-language models.",
        "is_claim":  True,
        "reason":    "Explicit first-of-its-kind claim.",
    },
]

_STRONG_KW = [
    "novel", "propose", "first", "introduc", "state-of-the-art",
    "outperform", "improve", "contribut", "advance", "superior",
]


class ClaimDetector:
    """
    Detects and scores innovation claims using few-shot ICL.

    Used by
    ───────
    main.py   — called on full paper text, returns ranked claims list
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg     = cfg
        self.builder = PromptBuilder()

    # ── Public ───────────────────────────────────────────────
    def detect(self, text: str, exemplars: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Extract and score all innovation claims from `text`.

        Returns
        -------
        List of {"text", "score", "position_ratio", "markers"}
        sorted by score descending.
        """
        if exemplars is None:
            exemplars = FEW_SHOT_EXEMPLARS

        sentences  = self._split(text)
        candidates = [
            (i, s) for i, s in enumerate(sentences)
            if PATTERN.search(s)
        ]

        claims = []
        for idx, sent in candidates:
            if self._validate(sent):
                claims.append({
                    "text":           sent,
                    "score":          round(self._score(sent, idx, len(sentences)), 3),
                    "position_ratio": round(idx / max(len(sentences) - 1, 1), 2),
                    "markers":        self._found_markers(sent),
                })

        claims.sort(key=lambda x: x["score"], reverse=True)
        log.info("Detected %d claim(s) from %d sentences",
                 len(claims), len(sentences))
        return claims

    # ── Internal helpers ─────────────────────────────────────
    @staticmethod
    def _split(text: str) -> List[str]:
        text = re.sub(r"\s+", " ", text).strip()
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        return [s.strip() for s in parts if len(s.split()) >= 8]

    @staticmethod
    def _found_markers(sent: str) -> List[str]:
        found = set()
        for p in _MARKERS:
            m = re.search(p, sent, re.IGNORECASE)
            if m:
                found.add(m.group().lower())
        return sorted(found)

    def _score(self, sent: str, idx: int, total: int) -> float:
        words   = sent.split()
        density = min(len(self._found_markers(sent)) / max(len(words), 1) * 10, 0.5)
        pos     = idx / max(total - 1, 1)
        pos_b   = 0.15 if (pos < 0.2 or pos > 0.85) else 0.0
        len_b   = 0.0 if len(words) >= 12 else -0.1
        return min(max(0.5 + density + pos_b + len_b, 0.0), 1.0)

    @staticmethod
    def _validate(sent: str) -> bool:
        """
        Heuristic stand-in for few-shot LLM validation.
        In production: send PromptBuilder.few_shot_claim(sent, exemplars)
        to the language model and parse YES/NO from the response.
        """
        return any(
            re.search(rf"\b{kw}", sent, re.IGNORECASE)
            for kw in _STRONG_KW
        )
