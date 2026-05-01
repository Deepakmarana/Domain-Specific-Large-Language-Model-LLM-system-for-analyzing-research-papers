"""
models/qa_system.py
===================
Task 4 — Domain-Specific Question Answering

Model     : Flan-T5-base  (instruction-tuned T5, frozen)
Strategy  : TF-IDF retrieval (lightweight RAG) → structured prompt → generation

No gradient updates — pure few-shot / zero-shot prompting.

TF-IDF retrieval
────────────────
  cosine_sim(q, s) = (q·s) / (|q| |s|)
  Ranks sentences by similarity to the query.
  Selects top sentences that fit within max_ctx_tokens budget.

Imports
───────
  config.py              → SystemConfig, QAConfig
  techniques/prompts.py  → PromptBuilder.build_qa_prompt()
"""

import re
import math
import logging
from collections import Counter
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from config import SystemConfig
from techniques.prompts import PromptBuilder

log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════
#  TF-IDF retrieval  (lightweight RAG — no vector DB needed)
# ═════════════════════════════════════════════════════════════════
def _tfidf_sim(query: str, sentence: str) -> float:
    """Bag-of-words cosine similarity between query and sentence."""
    tok = lambda s: re.findall(r"\b[a-z]{3,}\b", s.lower())
    q, s = tok(query), tok(sentence)
    if not q or not s:
        return 0.0
    vocab = set(q) | set(s)
    qv, sv = Counter(q), Counter(s)
    dot    = sum(qv[t] * sv[t] for t in vocab)
    q_norm = math.sqrt(sum(v ** 2 for v in qv.values()))
    s_norm = math.sqrt(sum(v ** 2 for v in sv.values()))
    return dot / (q_norm * s_norm + 1e-9)


def retrieve_context(query: str, text: str, max_tokens: int = 384) -> str:
    """
    Split text into sentences, rank by TF-IDF with query,
    return top sentences fitting within max_tokens.
    Preserves original sentence order in output.
    """
    sents  = re.split(r"(?<=[.!?])\s+", text.strip())
    scored = sorted(
        [(s, _tfidf_sim(query, s)) for s in sents if s],
        key=lambda x: x[1],
        reverse=True,
    )
    chosen, wc = [], 0
    for s, _ in scored:
        w = len(s.split())
        if wc + w > max_tokens:
            break
        chosen.append(s); wc += w

    order = {s: i for i, s in enumerate(sents)}
    chosen.sort(key=lambda s: order.get(s, 999))
    return " ".join(chosen)


# ═════════════════════════════════════════════════════════════════
#  Built-in few-shot exemplar bank (3 research-domain examples)
# ═════════════════════════════════════════════════════════════════
FEW_SHOT_EXEMPLARS: List[Dict] = [
    {
        "question": "What is the main contribution of this paper?",
        "context":  "We propose AdaLoRA, a method that reduces trainable params by 97%.",
        "answer":   "AdaLoRA dynamically allocates LoRA rank to cut trainable parameters by 97%.",
    },
    {
        "question": "Which datasets were used for evaluation?",
        "context":  "We evaluate on GLUE, SQuAD 2.0, and a 50 K biomedical corpus.",
        "answer":   "The evaluation uses GLUE, SQuAD 2.0, and a biomedical corpus of 50,000 samples.",
    },
    {
        "question": "What is the key efficiency result?",
        "context":  "Our method achieves 91.2 F1 on SQuAD, surpassing LoRA by 1.2 F1.",
        "answer":   "The method achieves 91.2 F1 on SQuAD 2.0, improving over standard LoRA by 1.2 F1.",
    },
]


# ═════════════════════════════════════════════════════════════════
#  Public API — DomainQASystem
# ═════════════════════════════════════════════════════════════════
class DomainQASystem:
    """
    Public interface for Task 4.

    Transfer-learning flow
    ──────────────────────
    1. Flan-T5-base pretrained on 1 800+ instruction tasks (FLAN collection).
    2. TF-IDF retrieves the most relevant context sentences.
    3. PromptBuilder structures the query (zero_shot / few_shot / cot).
    4. Beam search decodes the answer; extractive fallback if output is weak.

    Connected to
    ────────────
    config.py              — SystemConfig, QAConfig
    techniques/prompts.py  — PromptBuilder.build_qa_prompt()
    main.py                — instantiated and called there
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg    = cfg
        self.device = torch.device(cfg.device)
        self.pb     = PromptBuilder()

        log.info("Loading QA model: %s", cfg.qa.model_name)
        self.tok = AutoTokenizer.from_pretrained(
            cfg.qa.model_name, cache_dir=cfg.cache_dir
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg.qa.model_name, cache_dir=cfg.cache_dir,
        ).to(self.device)
        self.model.eval()

        total = sum(p.numel() for p in self.model.parameters())
        log.info("QA model loaded | %.1f M params (frozen — prompting only)",
                 total / 1e6)

    @torch.no_grad()
    def answer(self, query: str, context: str) -> str:
        """
        Retrieve relevant context, build prompt, generate answer.
        Falls back to extractive span if generation is too short.
        """
        ctx    = retrieve_context(query, context, self.cfg.qa.max_ctx_tokens)
        prompt = self.pb.build_qa_prompt(
            question=query,
            context=ctx,
            mode=self.cfg.qa.mode,
            exemplars=FEW_SHOT_EXEMPLARS[: self.cfg.qa.few_shot_k],
        )

        inputs = self.tok(
            prompt, return_tensors="pt",
            truncation=True, max_length=512,
        ).to(self.device)

        ids = self.model.generate(
            **inputs,
            max_new_tokens=self.cfg.qa.max_ans_tokens,
            num_beams=self.cfg.qa.num_beams,
            early_stopping=True,
        )
        ans = self.tok.decode(ids[0], skip_special_tokens=True).strip()
        ans = self._clean_answer(ans)

        # Extractive fallback if model produces an empty/short answer
        if (
            len(ans.split()) < 4
            or "example answer" in ans.lower()
            or ans.startswith("#")
        ):
            ans = self._extractive_fallback(query, ctx)

        return ans

    @staticmethod
    def _clean_answer(text: str) -> str:
        cleaned = text.strip()

        final_match = re.search(r"(?is)final answer\s*:?\s*(.+)", cleaned)
        if final_match:
            cleaned = final_match.group(1).strip()

        cleaned = re.sub(
            r"(?is)^#+\s*(example\s+answer|final\s+answer|answer)\s*:?\s*",
            "",
            cleaned,
        )
        cleaned = re.sub(r"(?is)^answer\s*:?\s*", "", cleaned)

        if "###" in cleaned:
            cleaned = cleaned.split("###", 1)[0].strip()

        cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-")
        return cleaned

    @staticmethod
    def _extractive_fallback(query: str, ctx: str) -> str:
        sents = re.split(r"(?<=[.!?])\s+", ctx)
        if not sents:
            return "Answer not found in context."
        return max(sents, key=lambda s: _tfidf_sim(query, s))
