"""
tests/test_all.py
=================
30 unit + integration tests covering every module.

Run all:   pytest tests/test_all.py -v
Run one:   pytest tests/test_all.py::TestROUGEL -v
"""
import sys, math, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pytest

from config import SystemConfig, LoRAConfig
from data.preprocess import DEMO_PAPERS, build_summary_pairs
from evaluation.metrics import _lcs, rouge_l, classification_report, EvaluationSuite
from models.classifier import SectionClassifier
from models.summarizer import (
    build_summary_source,
    extractive_summary,
    extract_structured_sections,
    section_aware_extractive_summary,
)
from techniques.prompts import PromptBuilder
from models.claim_detector import PATTERN, FEW_SHOT_EXEMPLARS, ClaimDetector


# ═════════════════════════════════════════════════════════════════
#  Config
# ═════════════════════════════════════════════════════════════════
class TestConfig:
    def test_default_device(self):
        cfg = SystemConfig()
        assert cfg.device in ("cpu", "cuda")

    def test_label2id_consistent(self):
        cfg = SystemConfig()
        assert len(cfg.label2id) == cfg.classifier.num_labels
        assert len(cfg.id2label) == cfg.classifier.num_labels

    def test_lora_scaling(self):
        lc = LoRAConfig(r=8, alpha=16)
        assert abs(lc.scaling - 2.0) < 1e-9

    def test_seed_everything_runs(self):
        cfg = SystemConfig()
        cfg.seed_everything()   # must not raise


# ═════════════════════════════════════════════════════════════════
#  LCS
# ═════════════════════════════════════════════════════════════════
class TestLCS:
    def test_identical(self):
        assert _lcs([1,2,3],[1,2,3]) == 3

    def test_empty(self):
        assert _lcs([],[1,2]) == 0
        assert _lcs([1,2],[]) == 0

    def test_no_common(self):
        assert _lcs([1,2],[3,4]) == 0

    def test_subsequence(self):
        assert _lcs([1,3,4,5],[1,2,4,5]) == 3


# ═════════════════════════════════════════════════════════════════
#  ROUGE-L
# ═════════════════════════════════════════════════════════════════
class TestROUGEL:
    def test_perfect_match(self):
        s = rouge_l("the cat sat on the mat", "the cat sat on the mat")
        assert abs(s["f1"] - 1.0) < 1e-6

    def test_empty_hypothesis(self):
        s = rouge_l("reference text here", "")
        assert s["f1"] == 0.0

    def test_empty_reference(self):
        s = rouge_l("", "hypothesis text")
        assert s["f1"] == 0.0

    def test_partial_overlap(self):
        s = rouge_l("we propose a novel method", "novel method proposed")
        assert 0.0 < s["f1"] < 1.0

    def test_f1_is_harmonic_mean(self):
        s = rouge_l("the cat sat on mat", "cat sat mat")
        P, R, F = s["precision"], s["recall"], s["f1"]
        if P + R > 0:
            expected = 2*P*R/(P+R)
            assert abs(F - expected) < 1e-4

    def test_all_keys_present(self):
        s = rouge_l("hello world", "world hello")
        assert all(k in s for k in ["precision","recall","f1"])


# ═════════════════════════════════════════════════════════════════
#  Classification Report
# ═════════════════════════════════════════════════════════════════
class TestClassificationReport:
    def test_perfect_accuracy(self):
        r = classification_report(["A","B","C"], ["A","B","C"])
        assert abs(r["accuracy"] - 1.0) < 1e-6

    def test_zero_accuracy(self):
        r = classification_report(["A","B","C"], ["B","C","A"])
        assert r["accuracy"] == 0.0

    def test_per_class_keys(self):
        r = classification_report(["A","B"],["A","A"])
        for label in r["per_class"]:
            for k in ["precision","recall","f1","support"]:
                assert k in r["per_class"][label]

    def test_confusion_matrix_shape(self):
        r = classification_report(["A","A","B","C"],["A","A","B","C"])
        n = len(r["labels"])
        assert len(r["confusion_matrix"]) == n
        assert all(len(row) == n for row in r["confusion_matrix"])

    def test_macro_f1_perfect(self):
        labels = ["A","B","C"]
        r = classification_report(labels, labels)
        assert abs(r["macro_f1"] - 1.0) < 1e-6


# ═════════════════════════════════════════════════════════════════
#  Prompts
# ═════════════════════════════════════════════════════════════════
class TestPrompts:
    def setup_method(self):
        self.pb = PromptBuilder()

    def test_zero_shot_has_question(self):
        p = self.pb.zero_shot_qa("What is X?", "X is Y.")
        assert "What is X?" in p

    def test_zero_shot_has_context(self):
        p = self.pb.zero_shot_qa("Q?", "Context here.")
        assert "Context here." in p

    def test_few_shot_has_exemplars(self):
        ex = [{"question":"Q1","context":"C1","answer":"A1"}]
        p  = self.pb.few_shot_qa("Q?", "C.", ex)
        assert "Q1" in p and "A1" in p

    def test_cot_has_step_markers(self):
        p = self.pb.cot_qa("Why?", "Because.")
        assert "step by step" in p.lower()

    def test_classify_prompt_has_labels(self):
        p = self.pb.zero_shot_classify("Some text.")
        for lbl in ["abstract","methodology","conclusion"]:
            assert lbl in p

    def test_claim_prompt_yes_no(self):
        ex = [{"sentence":"We propose X.","is_claim":True,"reason":"novel"},
              {"sentence":"Data from 2020.","is_claim":False,"reason":"fact"}]
        p  = self.pb.few_shot_claim("New sentence.", ex)
        assert "YES" in p and "NO" in p

    def test_build_qa_dispatch(self):
        ex = [{"question":"Q","context":"C","answer":"A"}]
        for mode in ["zero_shot","few_shot","cot"]:
            p = self.pb.build_qa_prompt("Q?","C.",mode,ex)
            assert len(p) > 10


# ═════════════════════════════════════════════════════════════════
#  Claim Detector (pure Python — no torch needed)
# ═════════════════════════════════════════════════════════════════
class TestClaimDetector:
    def test_pattern_matches_novel(self):
        assert PATTERN.search("We propose a novel framework")

    def test_pattern_no_match_fact(self):
        result = PATTERN.search("The data was collected in 2020.")
        assert result is None

    def test_exemplar_count(self):
        assert len(FEW_SHOT_EXEMPLARS) == 5

    def test_validate_true(self):
        det = ClaimDetector.__new__(ClaimDetector)
        assert det._validate("We propose a novel first-ever approach to NLP.") is True

    def test_validate_false(self):
        det = ClaimDetector.__new__(ClaimDetector)
        assert det._validate("The dataset was collected and annotated carefully.") is False

    def test_score_in_range(self):
        det = ClaimDetector.__new__(ClaimDetector)
        s = det._score("We propose a novel method for NLP.", 0, 10)
        assert 0.0 <= s <= 1.0


# ═════════════════════════════════════════════════════════════════
#  EvaluationSuite
# ═════════════════════════════════════════════════════════════════
class TestEvaluationSuite:
    def setup_method(self):
        self.suite = EvaluationSuite()

    def test_rouge_l_returns_float(self):
        score = self.suite.rouge_l("hello world", "world hello")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_rouge_l_full_has_keys(self):
        r = self.suite.rouge_l_full("ref text", "hyp text")
        assert all(k in r for k in ["f1","precision","recall"])

    def test_classification_runs(self):
        r = self.suite.classification(["A","B","A"], ["A","A","A"])
        assert "accuracy" in r and "macro_f1" in r

    def test_efficiency_runs(self):
        r = self.suite.efficiency(100.0, 45.0, 200.0, baseline_mb=400.0)
        assert r["compression_ratio"] == 4.0


class TestSectionClassifierHelpers:
    def test_canonicalize_label_aliases(self):
        assert SectionClassifier.canonicalize_label("method") == "methodology"
        assert SectionClassifier.canonicalize_label("results") == "results"
        assert SectionClassifier.canonicalize_label("Conclusions") == "conclusion"

    def test_heuristic_detects_abstract(self):
        detected = SectionClassifier.heuristic_label(
            "We present a novel parameter-efficient fine-tuning method achieving "
            "state-of-the-art performance while reducing trainable parameters."
        )
        assert detected is not None
        assert detected[0] == "abstract"

    def test_heuristic_detects_methodology(self):
        detected = SectionClassifier.heuristic_label(
            "Methodology\nOur method assigns an importance score to each singular value. "
            "Formally, delta W is updated using gradient sensitivity."
        )
        assert detected is not None
        assert detected[0] == "methodology"


class TestDemoData:
    def test_demo_papers_expanded(self):
        assert len(DEMO_PAPERS) >= 6

    def test_summary_pairs_generated(self):
        pairs = build_summary_pairs(DEMO_PAPERS)
        assert len(pairs) >= 12
        assert all("source" in pair and "target" in pair for pair in pairs)


class TestSummarizerHelpers:
    def test_build_summary_source_prefers_key_sections(self):
        text = """
Abstract
We present a compact method for scientific summarization.

Introduction
Prior work struggles with long documents and noisy PDF extraction.

Methodology
Our approach cleans section text and summarizes it in chunks.

Results
The method improves factual coverage by 18 percent on internal reviews.

Conclusion
The system produces more reliable uploaded-paper summaries.

References
[1] Some citation text that should be ignored.
""".strip()
        source = build_summary_source(text, max_words=220)
        lowered = source.lower()
        assert "abstract:" in lowered
        assert "results:" in lowered
        assert "references" not in lowered
        assert "citation text" not in lowered

    def test_extractive_summary_prefers_research_findings(self):
        text = (
            "This paper studies document processing in practice. "
            "We propose a section-aware summarization pipeline for uploaded papers. "
            "Results show a 12 percent gain in factual coverage over the baseline. "
            "Some background detail is included for completeness."
        )
        summary = extractive_summary(text, max_sentences=2, max_words=60).lower()
        assert "we propose a section-aware summarization pipeline" in summary
        assert "results show a 12 percent gain" in summary

    def test_build_summary_source_handles_unstructured_text(self):
        text = " ".join([
            "We present a robust upload workflow for research papers.",
            "The system cleans PDF text before summarization.",
            "Our method selects important sentences and sections.",
            "Results show better summaries for long scientific documents.",
        ] * 20)
        source = build_summary_source(text, max_words=120)
        assert len(source.split()) <= 120
        assert "results show better summaries" in source.lower()

    def test_section_aware_extractive_summary_uses_key_sections(self):
        text = """
Abstract
We present a reliable scientific upload workflow.

Introduction
PDF extraction can produce noisy, broken lines in uploaded papers.

Methodology
Our section-aware summarizer cleans text, detects headings, and ranks evidence sentences.

Results
Results show better factual coverage and stronger summaries for uploaded research papers.

Conclusion
The system produces more useful summaries after combining structured fallback with model generation.
""".strip()
        summary = section_aware_extractive_summary(text, max_words=80).lower()
        assert "section-aware summarizer" in summary
        assert "results show better factual coverage" in summary

    def test_extract_structured_sections_handles_inline_and_numbered_headings(self):
        text = """
Volume 8, Issue 10, October-2023 International Journal of Innovative Science and Research Technology
ISSN No:-2456-2165

Abstract:- The rise of the internet and e-commerce appears to entail the usage of online payment transactions.

I. INTRODUCTION
Online payments have become a popular means of payment.

II. LITERATURE SURVEY
Several studies have explored online transaction fraud detection systems.

III. METHODOLOGY
The model uses machine learning for fraud detection.

References
[1] Prior work.
""".strip()
        sections = extract_structured_sections(text)
        labels = [section["label"] for section in sections]
        assert labels[:4] == ["abstract", "introduction", "introduction", "methodology"]
        assert sections[0]["text"].lower().startswith("the rise of the internet")
