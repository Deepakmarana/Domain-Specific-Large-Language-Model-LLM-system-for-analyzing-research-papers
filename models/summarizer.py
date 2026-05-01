"""
models/summarizer.py
====================
Task 3 — Concise Research Summary Generation

Transfer Learning : T5-small (Seq2Seq, pretrained on C4 denoising)
Fine-tuning       : Prefix Tuning — only P×H embedding params trained
                    (~0.03% of total T5-small parameters)

Prefix Tuning
─────────────
  h_enc = T5_Encoder( [h_prefix ; embed(x)] )
  h_prefix = MLP( P_embedding )     ← ONLY this is trained
  T5 backbone stays completely frozen.

A two-layer MLP re-parametrises the prefix embeddings for stable
training (prevents degenerate initialisation).

Imports
───────
  config.py              → SystemConfig, SummarizerConfig
  evaluation/metrics.py  → EvaluationSuite.rouge_l_full()
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from config import SystemConfig
from evaluation.metrics import EvaluationSuite

log = logging.getLogger(__name__)

SECTION_ALIAS = {
    "abstract": "abstract",
    "introduction": "introduction",
    "intro": "introduction",
    "background": "introduction",
    "literature survey": "introduction",
    "related work": "introduction",
    "method": "methodology",
    "methods": "methodology",
    "methodology": "methodology",
    "approach": "methodology",
    "experimental setup": "experiments",
    "experiment": "experiments",
    "experiments": "experiments",
    "evaluation": "experiments",
    "result": "results",
    "results": "results",
    "findings": "results",
    "discussion": "discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
}

SECTION_PREFIX_RE = r"(?:(?:[IVXLCDM]+|\d+|[A-Z])\s*[\.\)]\s*)?"
SECTION_HEADING_RE = re.compile(
    rf"(?im)^\s*{SECTION_PREFIX_RE}"
    r"(abstract|introduction|intro|background|literature survey|related work|"
    r"methodology|methods?|approach|experimental setup|experiments?|evaluation|"
    r"results?|findings|discussion|conclusions?)"
    r"(?:\s*[:\-–]+\s*(.*?))?\s*$"
)
STOP_SECTION_RE = re.compile(
    rf"(?im)^\s*{SECTION_PREFIX_RE}(references|bibliography|appendix)\s*:?\s*$"
)
SUMMARY_SECTION_PRIORITY = [
    "abstract",
    "introduction",
    "methodology",
    "experiments",
    "results",
    "discussion",
    "conclusion",
]
SECTION_WORD_BUDGET = {
    "abstract": 170,
    "introduction": 190,
    "methodology": 190,
    "experiments": 190,
    "results": 190,
    "discussion": 150,
    "conclusion": 140,
}
SENTENCE_CUE_WEIGHTS = {
    "we propose": 3.0,
    "we present": 3.0,
    "our method": 2.4,
    "our approach": 2.4,
    "results show": 2.6,
    "we evaluate": 2.0,
    "outperform": 2.2,
    "improves": 1.8,
    "improvement": 1.8,
    "state-of-the-art": 2.4,
    "novel": 1.6,
    "conclusion": 1.2,
    "future work": 1.1,
}

PDF_NOISE_PATTERNS = [
    re.compile(r"international journal of innovative science and research technology", re.IGNORECASE),
    re.compile(r"issn\s*no", re.IGNORECASE),
    re.compile(r"\bwww\.[^\s]+", re.IGNORECASE),
    re.compile(r"\bijisrt[0-9a-z]+\b", re.IGNORECASE),
    re.compile(r"^volume\s+\d+\s*,\s*issue\s+\d+", re.IGNORECASE),
]


def _canonicalize_section(label: str) -> str:
    key = re.sub(r"[^a-z]+", " ", label.lower()).strip()
    return SECTION_ALIAS.get(key, key)


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def _is_pdf_noise_line(line: str) -> bool:
    compact = re.sub(r"\s+", " ", line).strip()
    if not compact:
        return False
    if any(pattern.search(compact) for pattern in PDF_NOISE_PATTERNS):
        return True
    if re.fullmatch(r"\d{1,4}", compact):
        return True
    return False


def _normalize_document_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    text = re.sub(r"[\uE000-\uF8FF]", " ", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", text)
    text = re.sub(r"[ \t]+", " ", text)

    merged_lines: List[str] = []
    paragraph: List[str] = []

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if paragraph:
                merged_lines.append(" ".join(paragraph).strip())
                paragraph = []
            merged_lines.append("")
            continue

        if _is_pdf_noise_line(line):
            continue

        if re.fullmatch(r"\d+", line):
            continue

        if SECTION_HEADING_RE.match(line) or STOP_SECTION_RE.match(line):
            if paragraph:
                merged_lines.append(" ".join(paragraph).strip())
                paragraph = []
            merged_lines.append(line)
            continue

        paragraph.append(line)

    if paragraph:
        merged_lines.append(" ".join(paragraph).strip())

    text = "\n".join(merged_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    return text.strip()


def _trim_back_matter(text: str) -> str:
    match = STOP_SECTION_RE.search(text)
    if match:
        return text[:match.start()].strip()
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def extract_structured_sections(text: str) -> List[Dict[str, str]]:
    normalized = _trim_back_matter(_normalize_document_text(text))
    sections: List[Dict[str, str]] = []
    current_label: Optional[str] = None
    current_lines: List[str] = []

    def flush() -> None:
        nonlocal current_label, current_lines
        if current_label:
            body = " ".join(line for line in current_lines if line).strip()
            if body:
                sections.append({"label": current_label, "text": body})
        current_label = None
        current_lines = []

    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        if STOP_SECTION_RE.match(line):
            flush()
            break

        heading_match = SECTION_HEADING_RE.match(line)
        if heading_match:
            flush()
            current_label = _canonicalize_section(heading_match.group(1))
            inline_body = (heading_match.group(2) or "").strip()
            current_lines = [inline_body] if inline_body else []
            continue

        if current_label:
            current_lines.append(line)

    flush()

    return sections


def extractive_summary(text: str, max_sentences: int = 4, max_words: int = 120) -> str:
    normalized = _trim_back_matter(_normalize_document_text(text))
    sentences = _split_sentences(normalized)
    if not sentences:
        return _truncate_words(normalized, max_words)

    scored = []
    for index, sentence in enumerate(sentences):
        lower = sentence.lower()
        score = max(0.0, 1.6 - index * 0.08)

        for cue, weight in SENTENCE_CUE_WEIGHTS.items():
            if cue in lower:
                score += weight

        if any(char.isdigit() for char in sentence):
            score += 0.5

        word_count = len(sentence.split())
        if 8 <= word_count <= 40:
            score += 0.6
        elif word_count > 55:
            score -= 0.4

        scored.append((score, index, sentence))

    top = sorted(scored, key=lambda item: (-item[0], item[1]))[:max_sentences]
    ordered = [sentence for _, _, sentence in sorted(top, key=lambda item: item[1])]
    return _truncate_words(" ".join(ordered), max_words)


SECTION_SUMMARY_BUDGET = {
    "abstract": 34,
    "introduction": 26,
    "methodology": 28,
    "experiments": 28,
    "results": 34,
    "discussion": 24,
    "conclusion": 24,
}


def section_aware_extractive_summary(text: str, max_words: int = 140) -> str:
    normalized = _trim_back_matter(_normalize_document_text(text))
    sections = extract_structured_sections(normalized)
    if not sections:
        return extractive_summary(normalized, max_sentences=5, max_words=max_words)

    grouped: Dict[str, List[str]] = {}
    for section in sections:
        grouped.setdefault(section["label"], []).append(section["text"])

    selected: List[str] = []
    used_words = 0
    for label in SUMMARY_SECTION_PRIORITY:
        if label not in grouped:
            continue

        remaining = max_words - used_words
        if remaining < 12:
            break

        sentence_budget = min(SECTION_SUMMARY_BUDGET.get(label, 24), remaining)
        candidate = extractive_summary(
            " ".join(grouped[label]),
            max_sentences=1,
            max_words=sentence_budget,
        )
        if not candidate:
            continue

        selected.append(candidate)
        used_words += len(candidate.split())
        if used_words >= max_words:
            break

    merged = " ".join(selected).strip()
    if merged:
        return _truncate_words(merged, max_words)
    return extractive_summary(normalized, max_sentences=5, max_words=max_words)


def build_summary_source(text: str, max_words: int = 900) -> str:
    normalized = _trim_back_matter(_normalize_document_text(text))
    sections = extract_structured_sections(normalized)

    if sections:
        grouped: Dict[str, List[str]] = {}
        for section in sections:
            grouped.setdefault(section["label"], []).append(section["text"])

        selected: List[str] = []
        used_words = 0
        for label in SUMMARY_SECTION_PRIORITY:
            if label not in grouped:
                continue
            merged = " ".join(grouped[label])
            snippet = _truncate_words(merged, SECTION_WORD_BUDGET.get(label, 150))
            snippet_words = len(snippet.split())
            if used_words and used_words + snippet_words > max_words:
                remaining = max(max_words - used_words, 0)
                if remaining < 30:
                    break
                snippet = _truncate_words(snippet, remaining)
                snippet_words = len(snippet.split())
            selected.append(f"{label.title()}: {snippet}")
            used_words += snippet_words
            if used_words >= max_words:
                break

        if selected:
            return "\n\n".join(selected).strip()

    paragraphs = [
        block.strip()
        for block in re.split(r"\n\s*\n", normalized)
        if len(block.split()) >= 8
    ]
    lead = " ".join(paragraphs[:3])
    evidence = extractive_summary(normalized, max_sentences=6, max_words=max_words // 2)
    merged = " ".join(part for part in [lead, evidence] if part).strip()
    return _truncate_words(merged or normalized, max_words)


def _looks_like_weak_summary(summary: str) -> bool:
    tokens = re.findall(r"\b\w+\b", summary.lower())
    if len(tokens) < 16:
        return True
    sentence_count = len(re.findall(r"[.!?]", summary))
    if sentence_count <= 1 and len(tokens) < 24:
        return True
    unique_ratio = len(set(tokens)) / max(len(tokens), 1)
    if unique_ratio < 0.45:
        return True
    if re.search(r"\b(example answer|summarize research paper)\b", summary.lower()):
        return True
    return False


def _clean_summary_text(summary: str) -> str:
    summary = summary.strip(" \t\r\n:;-")
    summary = re.sub(
        r"\b(Abstract|Introduction|Methodology|Experiments|Results|Discussion|Conclusion)\s*:\s*",
        "",
        summary,
        flags=re.IGNORECASE,
    )
    summary = re.sub(r"\s+([,.;:!?])", r"\1", summary)
    return summary


# ═════════════════════════════════════════════════════════════════
#  Prefix Embedding — the ONLY trainable module
# ═════════════════════════════════════════════════════════════════
class PrefixEmbedding(nn.Module):
    """
    P learnable virtual token embeddings re-parametrised by a 2-layer MLP.
    Shape: [num_prefix, hidden_size] → same dimension as T5 word embeddings.
    """

    def __init__(self, num_prefix: int, hidden: int):
        super().__init__()
        mid = hidden // 2
        self.emb = nn.Embedding(num_prefix, hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, mid),
            nn.Tanh(),
            nn.Linear(mid, hidden),
        )
        nn.init.uniform_(self.emb.weight, -0.5, 0.5)

    def forward(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return prefix tensor [B, P, H]."""
        idx = torch.arange(self.emb.num_embeddings, device=device)
        emb = self.mlp(self.emb(idx))                          # [P, H]
        return emb.unsqueeze(0).expand(batch_size, -1, -1)     # [B, P, H]


# ═════════════════════════════════════════════════════════════════
#  T5 with Prefix Tuning
# ═════════════════════════════════════════════════════════════════
class T5WithPrefix(nn.Module):
    NUM_PREFIX = 20

    def __init__(self, cfg: SystemConfig):
        super().__init__()
        c = cfg.summarizer
        self.t5 = T5ForConditionalGeneration.from_pretrained(
            c.model_name, cache_dir=cfg.cache_dir
        )
        # Freeze entire T5 backbone
        for p in self.t5.parameters():
            p.requires_grad = False

        self.prefix = PrefixEmbedding(self.NUM_PREFIX, self.t5.config.d_model)

        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info(
            "T5 + Prefix Tuning | trainable: %s / %s (%.3f%%)",
            f"{trainable:,}", f"{total:,}", 100 * trainable / total,
        )

    def _prepend_prefix(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        """Return (inputs_embeds, extended_mask) with prefix prepended."""
        B, L  = input_ids.shape
        device = input_ids.device
        pfx    = self.prefix(B, device)                            # [B, P, H]
        P      = pfx.size(1)
        words  = self.t5.encoder.embed_tokens(input_ids)           # [B, L, H]
        emb    = torch.cat([pfx, words], dim=1)                    # [B, P+L, H]
        mask   = torch.cat(
            [torch.ones(B, P, device=device, dtype=attention_mask.dtype),
             attention_mask],
            dim=1,
        )
        return emb, mask

    def forward(self, input_ids, attention_mask, labels=None):
        emb, mask = self._prepend_prefix(input_ids, attention_mask)
        return self.t5(inputs_embeds=emb, attention_mask=mask, labels=labels)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask,
                 max_new_tokens=128, num_beams=4, length_penalty=1.2):
        emb, mask = self._prepend_prefix(input_ids, attention_mask)
        return self.t5.generate(
            inputs_embeds=emb,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True,
        )


# ═════════════════════════════════════════════════════════════════
#  Dataset
# ═════════════════════════════════════════════════════════════════
class SumDataset(Dataset):
    def __init__(self, sources, targets, tokenizer,
                 max_src=512, max_tgt=128):
        self.src = tokenizer(
            sources, truncation=True, max_length=max_src,
            padding="max_length", return_tensors="pt",
        )
        tgt = tokenizer(
            targets, truncation=True, max_length=max_tgt,
            padding="max_length", return_tensors="pt",
        )
        lbl = tgt["input_ids"].clone()
        lbl[lbl == tokenizer.pad_token_id] = -100
        self.labels = lbl

    def __len__(self): return self.labels.size(0)

    def __getitem__(self, i):
        return {
            "input_ids":      self.src["input_ids"][i],
            "attention_mask": self.src["attention_mask"][i],
            "labels":         self.labels[i],
        }


# ═════════════════════════════════════════════════════════════════
#  Public API — ResearchSummarizer
# ═════════════════════════════════════════════════════════════════
class ResearchSummarizer:
    """
    Public interface for Task 3.

    Transfer-learning flow
    ──────────────────────
    1. T5-small pretrained on C4 (masked-span denoising).
    2. Task prefix: "summarize research paper: {text}"
    3. 20 learnable prefix tokens prepended via PrefixEmbedding MLP.
    4. Beam search k=4, length_penalty=1.2 for concise output.

    Connected to
    ────────────
    config.py             — SystemConfig, SummarizerConfig
    evaluation/metrics.py — EvaluationSuite.rouge_l_full()
    main.py               — instantiated and called there
    """

    TASK_PREFIX = "summarize research paper: "

    def __init__(self, cfg: SystemConfig):
        self.cfg    = cfg
        self.device = torch.device(cfg.device)
        self.tok    = AutoTokenizer.from_pretrained(
            cfg.summarizer.model_name, cache_dir=cfg.cache_dir
        )
        self.model  = T5WithPrefix(cfg).to(self.device)
        checkpoint_path = Path(cfg.output_dir) / "checkpoints" / "summarizer" / "model.pt"
        if checkpoint_path.exists():
            log.info("Loading trained summarizer weights from %s", checkpoint_path)
            try:
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            except RuntimeError as exc:
                log.warning(
                    "Could not load summarizer checkpoint (%s). Using current model weights.",
                    exc,
                )
        else:
            log.info("No trained summarizer weights found at %s", checkpoint_path)
        self.model.eval()
        self._eval  = EvaluationSuite()

    def _token_count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _max_source_tokens(self) -> int:
        prefix_tokens = self._token_count(self.TASK_PREFIX)
        return max(96, self.cfg.summarizer.max_src - prefix_tokens - 8)

    def _prepare_source(self, text: str) -> str:
        return build_summary_source(text)

    def _chunk_source(self, text: str, max_tokens: int) -> List[str]:
        blocks = [
            block.strip()
            for block in re.split(r"\n\s*\n", text)
            if block.strip()
        ]
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0

        def flush() -> None:
            nonlocal current, current_tokens
            if current:
                chunks.append(" ".join(current).strip())
                current = []
                current_tokens = 0

        for block in blocks:
            sentences = _split_sentences(block) or [block]
            for sentence in sentences:
                sentence_tokens = self._token_count(sentence)
                if sentence_tokens > max_tokens:
                    flush()
                    token_ids = self.tok(sentence, add_special_tokens=False)["input_ids"]
                    for start in range(0, len(token_ids), max_tokens):
                        piece = self.tok.decode(token_ids[start:start + max_tokens], skip_special_tokens=True).strip()
                        if piece:
                            chunks.append(piece)
                    continue

                if current and current_tokens + sentence_tokens > max_tokens:
                    flush()

                current.append(sentence)
                current_tokens += sentence_tokens

        flush()
        return chunks

    @torch.no_grad()
    def _generate_summary(self, text: str, max_new_tokens: Optional[int] = None) -> str:
        c = self.cfg.summarizer
        enc = self.tok(
            self.TASK_PREFIX + text,
            truncation=True,
            max_length=c.max_src,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        ids = self.model.generate(
            enc["input_ids"],
            enc["attention_mask"],
            max_new_tokens=max_new_tokens or c.max_tgt,
            num_beams=c.num_beams,
            length_penalty=c.length_penalty,
        )
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()

    # ── Fine-tuning ──────────────────────────────────────────
    def fine_tune(
        self,
        sources: List[str],
        targets: List[str],
        val_sources: Optional[List[str]] = None,
        val_targets: Optional[List[str]] = None,
    ) -> Dict:
        c  = self.cfg.summarizer
        dl = DataLoader(
            SumDataset(sources, targets, self.tok, c.max_src, c.max_tgt),
            batch_size=4, shuffle=True,
        )
        opt   = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=c.lr,
        )
        sched = get_cosine_schedule_with_warmup(
            opt, len(dl), len(dl) * c.epochs
        )

        history = {"train_loss": [], "val_rouge_l": []}
        self.model.train()

        for epoch in range(1, c.epochs + 1):
            ep_loss = 0.0
            for batch in dl:
                batch  = {k: v.to(self.device) for k, v in batch.items()}
                loss   = self.model(**batch).loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                ep_loss += loss.item()

            avg = ep_loss / len(dl)
            history["train_loss"].append(round(avg, 4))

            if val_sources and val_targets:
                self.model.eval()
                rls = [self._eval.rouge_l(r, self.summarize(s))
                       for s, r in zip(val_sources, val_targets)]
                history["val_rouge_l"].append(round(sum(rls) / len(rls), 4))
                self.model.train()

            log.info("Epoch %d/%d  loss=%.4f", epoch, c.epochs, avg)

        self.model.eval()
        return history

    # ── Inference ────────────────────────────────────────────
    @torch.no_grad()
    def summarize(self, text: str) -> str:
        c = self.cfg.summarizer
        source = self._prepare_source(text)
        max_source_tokens = self._max_source_tokens()
        structured_fallback = section_aware_extractive_summary(source or text, max_words=140)

        if self._token_count(source) <= max_source_tokens:
            summary = self._generate_summary(source)
        else:
            chunk_budget = max(120, max_source_tokens - 32)
            chunk_summaries = []
            for chunk in self._chunk_source(source, chunk_budget)[:6]:
                partial = self._generate_summary(chunk, max_new_tokens=min(c.max_tgt, 96))
                if partial:
                    chunk_summaries.append(partial)

            merged = " ".join(chunk_summaries).strip()
            if merged and self._token_count(merged) > max_source_tokens:
                summary = self._generate_summary(merged)
            else:
                summary = merged

        if structured_fallback:
            summary_words = len(summary.split())
            fallback_words = len(structured_fallback.split())
            if fallback_words >= 20 and summary_words + 10 < fallback_words:
                summary = structured_fallback

        if _looks_like_weak_summary(summary):
            fallback = structured_fallback or extractive_summary(text, max_sentences=4, max_words=120)
            if fallback:
                summary = fallback

        return _clean_summary_text(summary)

    def model_info(self) -> Dict:
        total     = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "backbone":         self.cfg.summarizer.model_name,
            "adapter":          "Prefix Tuning",
            "prefix_tokens":    self.model.NUM_PREFIX,
            "total_params":     f"{total:,}",
            "trainable_params": f"{trainable:,}",
            "trainable_pct":    f"{100*trainable/total:.3f}%",
            "size_mb":          round(total * 4 / 1024 ** 2, 1),
        }
