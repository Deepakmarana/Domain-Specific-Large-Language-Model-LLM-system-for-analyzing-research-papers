import json
import logging
import os
import re
import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

warnings.filterwarnings("ignore", message=r"Accessing `__path__`.*")
warnings.filterwarnings("ignore", message=r"The tied weights mapping and config.*")
warnings.filterwarnings("ignore", message=r".*unauthenticated requests.*")

import pandas as pd
import plotly.express as px
import PyPDF2
import streamlit as st

from config import SystemConfig
from evaluation.metrics import EvaluationSuite
from models.claim_detector import ClaimDetector
from models.classifier import SectionClassifier
from models.qa_system import DomainQASystem, FEW_SHOT_EXEMPLARS
from models.summarizer import ResearchSummarizer, extract_structured_sections
from techniques.prompts import PromptBuilder
from techniques.quantization import QuantizationManager

for logger_name in (
    "httpx",
    "huggingface_hub",
    "huggingface_hub.utils._http",
    "transformers",
):
    logging.getLogger(logger_name).setLevel(logging.ERROR)

st.set_page_config(
    page_title="Research LLM System",
    page_icon="R",
    layout="wide",
)

DEFAULT_TITLE = "Adaptive LoRA Research Paper"
DEFAULT_TEXT = """
Abstract
We present AdaLoRA, a novel parameter-efficient fine-tuning method that dynamically allocates rank across weight matrices of pretrained transformers, achieving state-of-the-art results on GLUE benchmarks while reducing trainable parameters by 97%.

Introduction
Large language models have revolutionized NLP, yet their enormous parameter counts make domain adaptation prohibitively expensive. We identify a fundamental limitation in fixed-rank LoRA and propose an importance-score-driven rank allocation strategy.

Methodology
Our method assigns an importance score to each singular value via gradient sensitivity. Low-scoring values are pruned iteratively during training, concentrating capacity in the most informative subspaces. Formally, delta_W = B diag(s) A where s is learned.

Experiments
We evaluate on GLUE, SQuAD 2.0, and an internal biomedical corpus of 50,000 annotated abstracts. AdaLoRA outperforms standard LoRA by 1.2 F1 on SQuAD while using 40% fewer trainable parameters. Training time is reduced by 28% on A100 GPUs.

Conclusion
AdaLoRA demonstrates that adaptive rank selection is superior to uniform allocation. Future work will extend this to vision-language models and multi-task settings.
""".strip()

DEFAULT_QUESTIONS = [
    "What is the main innovation of this paper?",
    "How does AdaLoRA differ from standard LoRA?",
    "What datasets were used for evaluation?",
    "What efficiency gains were reported?",
]

SECTION_ALIAS = {
    "abstract": "abstract",
    "introduction": "introduction",
    "intro": "introduction",
    "literature survey": "introduction",
    "related work": "introduction",
    "method": "methodology",
    "methods": "methodology",
    "methodology": "methodology",
    "approach": "methodology",
    "experiment": "experiments",
    "experiments": "experiments",
    "result": "results",
    "results": "results",
    "discussion": "discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
}

PDF_NOISE_PATTERNS = [
    re.compile(r"international journal of innovative science and research technology", re.IGNORECASE),
    re.compile(r"issn\s*no", re.IGNORECASE),
    re.compile(r"\bwww\.[^\s]+", re.IGNORECASE),
    re.compile(r"\bijisrt[0-9a-z]+\b", re.IGNORECASE),
    re.compile(r"^volume\s+\d+\s*,\s*issue\s+\d+", re.IGNORECASE),
]


def normalize_label(label: str) -> str:
    key = re.sub(r"[^a-z]+", "", label.lower())
    for alias, canonical in SECTION_ALIAS.items():
        if re.sub(r"[^a-z]+", "", alias) == key:
            return canonical
    return label.lower().strip()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    text = re.sub(r"[\uE000-\uF8FF]", " ", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", text)

    cleaned_lines: List[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        compact = re.sub(r"\s+", " ", line)
        if any(pattern.search(compact) for pattern in PDF_NOISE_PATTERNS):
            continue
        if re.fullmatch(r"\d{1,4}", compact):
            continue
        cleaned_lines.append(compact)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def build_segments(text: str) -> List[Dict]:
    normalized = normalize_text(text)
    structured_sections = extract_structured_sections(normalized)
    if structured_sections:
        return [
            {
                "segment_id": idx + 1,
                "heading": section["label"].title(),
                "text": section["text"],
                "expected_label": normalize_label(section["label"]),
            }
            for idx, section in enumerate(structured_sections)
            if section["text"].strip()
        ]

    paragraphs = [
        block.strip()
        for block in re.split(r"\n\s*\n", normalized)
        if len(block.split()) >= 8
    ]
    if len(paragraphs) > 1:
        return [
            {
                "segment_id": idx + 1,
                "heading": f"Paragraph {idx + 1}",
                "text": paragraph,
                "expected_label": None,
            }
            for idx, paragraph in enumerate(paragraphs)
        ]

    sentences = split_sentences(normalized)
    chunks: List[Dict] = []
    chunk_size = 3
    for index in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[index: index + chunk_size]).strip()
        if chunk:
            chunks.append(
                {
                    "segment_id": len(chunks) + 1,
                    "heading": f"Chunk {len(chunks) + 1}",
                    "text": chunk,
                    "expected_label": None,
                }
            )
    return chunks


def parse_questions(raw: str) -> List[str]:
    questions = [line.strip(" -\t") for line in raw.splitlines() if line.strip()]
    return questions or DEFAULT_QUESTIONS.copy()


def infer_abstract_reference(segments: List[Dict], classifier_rows: List[Dict]) -> Tuple[str, str]:
    explicit = next(
        (segment["text"] for segment in segments if segment["expected_label"] == "abstract"),
        "",
    )
    if explicit:
        return explicit, "explicit abstract"

    abstract_candidates = [
        (index, row)
        for index, row in enumerate(classifier_rows)
        if row["predicted_label"] == "abstract"
    ]
    if abstract_candidates:
        best_index, best_row = max(abstract_candidates, key=lambda item: item[1]["confidence"])
        if best_row["confidence"] >= 0.55:
            return segments[best_index]["text"], "inferred abstract candidate"

    lead_segments = [segment["text"] for segment in segments[:2] if segment["text"].strip()]
    if lead_segments:
        lead_text = " ".join(lead_segments).strip()
        if len(lead_text.split()) >= 20:
            return lead_text, "lead-section fallback"

    return "", "none"


def read_pdf(uploaded_file) -> str:
    reader = PyPDF2.PdfReader(BytesIO(uploaded_file.getvalue()))
    pages: List[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append(extracted)
    return normalize_text("\n\n".join(pages))


def read_uploaded_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".pdf":
        return read_pdf(uploaded_file)
    return normalize_text(uploaded_file.getvalue().decode("utf-8", errors="replace"))


def list_python_files() -> List[str]:
    excluded = {".venv", ".cache", "__pycache__", "research-llm-0.1.0"}
    files = []
    for path in Path(".").rglob("*.py"):
        if any(part in excluded for part in path.parts):
            continue
        files.append(str(path))
    return sorted(files)


@st.cache_resource(show_spinner="Loading cached models...")
def load_resources() -> Dict:
    cfg = SystemConfig()
    cfg.seed_everything()
    return {
        "config": cfg,
        "suite": EvaluationSuite(),
        "classifier": SectionClassifier(cfg),
        "detector": ClaimDetector(cfg),
        "summarizer": ResearchSummarizer(cfg),
        "qa": DomainQASystem(cfg),
        "quant": QuantizationManager(cfg),
    }


@st.cache_data(show_spinner="Benchmarking quantization...")
def get_quantization_report() -> Dict:
    resources = load_resources()
    return resources["quant"].benchmark(resources["classifier"].model)


def run_pipeline(title: str, text: str, questions: List[str], qa_mode: str) -> Dict:
    resources = load_resources()
    resources["config"].qa.mode = qa_mode

    segments = build_segments(text)
    if not segments:
        raise ValueError("No analyzable content was found in the supplied document.")

    classifier_rows = []
    expected_labels = []
    predicted_labels = []
    for segment in segments:
        segment_input = f"{segment['heading']}\n{segment['text']}"
        raw_label, confidence = resources["classifier"].classify(segment_input)
        predicted_label = normalize_label(raw_label)
        classifier_rows.append(
            {
                "segment": segment["heading"],
                "predicted_label": predicted_label,
                "raw_label": raw_label,
                "confidence": round(float(confidence), 4),
                "expected_label": segment["expected_label"],
                "word_count": len(segment["text"].split()),
                "preview": segment["text"][:160].strip(),
            }
        )
        if segment["expected_label"]:
            expected_labels.append(segment["expected_label"])
            predicted_labels.append(predicted_label)

    classification_metrics = None
    if expected_labels:
        classification_metrics = resources["suite"].classification(expected_labels, predicted_labels)

    claims = resources["detector"].detect(text)
    claim_rows = [
        {
            "claim_id": idx + 1,
            "score": claim["score"],
            "position_ratio": claim["position_ratio"],
            "markers": ", ".join(claim["markers"]),
            "text": claim["text"],
        }
        for idx, claim in enumerate(claims)
    ]

    summary = resources["summarizer"].summarize(text)
    abstract_text, abstract_source = infer_abstract_reference(segments, classifier_rows)
    rouge = resources["suite"].rouge_l_full(abstract_text, summary) if abstract_text else None

    answers = []
    for question in questions:
        started = time.perf_counter()
        answer = resources["qa"].answer(question, text)
        latency_ms = (time.perf_counter() - started) * 1000
        answers.append(
            {
                "question": question,
                "answer": answer,
                "latency_ms": round(latency_ms, 2),
            }
        )

    efficiency = get_quantization_report()
    avg_confidence = sum(row["confidence"] for row in classifier_rows) / max(len(classifier_rows), 1)
    avg_qa_latency = sum(row["latency_ms"] for row in answers) / max(len(answers), 1)

    return {
        "title": title.strip() or "Untitled document",
        "qa_mode": qa_mode,
        "word_count": len(text.split()),
        "segment_count": len(classifier_rows),
        "classification": {
            "segments": classifier_rows,
            "metrics": classification_metrics,
            "average_confidence": round(avg_confidence, 4),
        },
        "claims": {
            "count": len(claim_rows),
            "rows": claim_rows,
        },
        "summary": {
            "text": summary,
            "rouge_l": rouge,
            "reference_source": abstract_source,
        },
        "qa": {
            "count": len(answers),
            "average_latency_ms": round(avg_qa_latency, 2),
            "rows": answers,
        },
        "efficiency": efficiency,
    }


def render_results(results: Dict) -> None:
    st.subheader(results["title"])
    top = st.columns(5)
    top[0].metric("Segments", results["segment_count"])
    if results["classification"]["metrics"]:
        top[1].metric(
            "Classification accuracy",
            f"{results['classification']['metrics']['accuracy']:.2%}",
        )
    else:
        top[1].metric(
            "Average confidence",
            f"{results['classification']['average_confidence']:.2%}",
        )
    top[2].metric("Claims found", results["claims"]["count"])
    top[3].metric("QA answers", results["qa"]["count"])
    top[4].metric("Compression", f"{results['efficiency']['compression_ratio']:.2f}x")

    bottom = st.columns(4)
    bottom[0].metric("Words", results["word_count"])
    rouge = results["summary"]["rouge_l"]
    bottom[1].metric("ROUGE-L F1", f"{rouge['f1']:.4f}" if rouge else "N/A")
    bottom[2].metric("Avg QA latency", f"{results['qa']['average_latency_ms']:.1f} ms")
    bottom[3].metric("Memory reduction", f"{results['efficiency']['memory_reduction_pct']:.1f}%")

    st.download_button(
        "Download results JSON",
        data=json.dumps(results, indent=2),
        file_name="streamlit_results.json",
        mime="application/json",
    )

    tabs = st.tabs(
        [
            "Task 1: Classification",
            "Task 2: Claims",
            "Task 3: Summary",
            "Task 4: QA",
            "Efficiency",
            "Raw JSON",
        ]
    )

    with tabs[0]:
        df = pd.DataFrame(results["classification"]["segments"])
        st.dataframe(df, use_container_width=True, hide_index=True)
        chart = px.bar(
            df,
            x="segment",
            y="confidence",
            color="predicted_label",
            hover_data=["expected_label", "preview", "word_count"],
            title="Section confidence by segment",
        )
        chart.update_layout(yaxis_title="Confidence", xaxis_title="Segment")
        st.plotly_chart(chart, use_container_width=True)
        if results["classification"]["metrics"]:
            st.json(results["classification"]["metrics"])

    with tabs[1]:
        if results["claims"]["rows"]:
            claim_df = pd.DataFrame(results["claims"]["rows"])
            st.dataframe(claim_df, use_container_width=True, hide_index=True)
            claim_chart = px.bar(
                claim_df,
                x="claim_id",
                y="score",
                hover_data=["markers", "text"],
                title="Claim confidence scores",
            )
            claim_chart.update_layout(xaxis_title="Claim", yaxis_title="Score")
            st.plotly_chart(claim_chart, use_container_width=True)
        else:
            st.info("No innovation claims were detected in this document.")

    with tabs[2]:
        st.write(results["summary"]["text"])
        if rouge:
            rouge_cols = st.columns(3)
            rouge_cols[0].metric("ROUGE-L F1", f"{rouge['f1']:.4f}")
            rouge_cols[1].metric("Precision", f"{rouge['precision']:.4f}")
            rouge_cols[2].metric("Recall", f"{rouge['recall']:.4f}")
            st.caption(
                f"Reference used for ROUGE-L: {results['summary'].get('reference_source', 'unknown')}"
            )
        else:
            st.caption(
                "ROUGE-L is shown when an explicit or inferred abstract reference is available."
            )

    with tabs[3]:
        qa_df = pd.DataFrame(results["qa"]["rows"])
        st.dataframe(qa_df, use_container_width=True, hide_index=True)

    with tabs[4]:
        efficiency = results["efficiency"]
        eff_cols = st.columns(4)
        eff_cols[0].metric("FP32 size", f"{efficiency['fp32_size_mb']:.2f} MB")
        eff_cols[1].metric("INT8 size", f"{efficiency['int8_size_mb']:.2f} MB")
        eff_cols[2].metric("FP32 latency", f"{efficiency['fp32_latency_ms']:.2f} ms")
        eff_cols[3].metric("INT8 latency", f"{efficiency['int8_latency_ms']:.2f} ms")

        efficiency_df = pd.DataFrame(
            [
                {
                    "metric": "Model size (MB)",
                    "FP32": efficiency["fp32_size_mb"],
                    "INT8": efficiency["int8_size_mb"],
                },
                {
                    "metric": "Latency (ms)",
                    "FP32": efficiency["fp32_latency_ms"],
                    "INT8": efficiency["int8_latency_ms"],
                },
            ]
        )
        chart_df = efficiency_df.melt(id_vars="metric", var_name="precision", value_name="value")
        eff_chart = px.bar(
            chart_df,
            x="metric",
            y="value",
            color="precision",
            barmode="group",
            title="FP32 vs INT8 benchmark",
        )
        st.plotly_chart(eff_chart, use_container_width=True)

    with tabs[5]:
        st.json(results)


def run_pipeline_button(title: str, text: str, question_block: str, qa_mode: str, state_key: str) -> None:
    if st.button("Run full pipeline", key=f"run_{state_key}", type="primary"):
        if not text.strip():
            st.error("Please provide document text before running the pipeline.")
        else:
            with st.spinner("Running classification, claims, summary, QA, and efficiency checks..."):
                try:
                    results = run_pipeline(title, text, parse_questions(question_block), qa_mode)
                except Exception as exc:
                    st.exception(exc)
                else:
                    st.session_state[state_key] = results
                    st.session_state["latest_results"] = results

    if state_key in st.session_state:
        render_results(st.session_state[state_key])


with st.sidebar:
    st.title("Research LLM System")
    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Upload & Analyze",
            "Architecture",
            "Metrics",
            "Prompts",
            "Quantization",
            "File Explorer",
        ],
    )
    qa_mode = st.selectbox("QA mode", ["few_shot", "zero_shot", "cot"], index=0)
    st.caption("Models load once and stay cached across reruns.")

if page == "Overview":
    st.title("Domain-Specific Intelligent LLM System")
    left, right = st.columns([2, 1])

    with left:
        title = st.text_input("Document title", value=DEFAULT_TITLE)
        text = st.text_area("Research text", value=DEFAULT_TEXT, height=420)

    with right:
        question_block = st.text_area(
            "Questions (one per line)",
            value="\n".join(DEFAULT_QUESTIONS),
            height=220,
        )
        st.info(
            "This runs the same five areas as the CLI demo: section classification, "
            "claim detection, summarization, QA, and INT8 efficiency benchmarking."
        )

    run_pipeline_button(title, text, question_block, qa_mode, "overview_results")

elif page == "Upload & Analyze":
    st.title("Upload Research Paper")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

    if uploaded_file:
        extracted_text = read_uploaded_text(uploaded_file)
        title = st.text_input("Document title", value=Path(uploaded_file.name).stem, key="upload_title")
        info_cols = st.columns(3)
        info_cols[0].metric("Extracted words", len(extracted_text.split()))
        info_cols[1].metric("Characters", len(extracted_text))
        info_cols[2].metric("Preview chars", min(len(extracted_text), 4000))
        st.caption(
            "The box below is only a preview of the extracted upload text. "
            "The full extracted document is used when you run the pipeline."
        )
        st.text_area(
            "Extracted text preview",
            value=extracted_text[:4000],
            height=280,
            disabled=True,
        )
        with st.expander("Inspect more extracted text"):
            st.text_area(
                "Extended extracted text",
                value=extracted_text[:20000],
                height=420,
                disabled=True,
                key="upload_extracted_extended",
            )
        question_block = st.text_area(
            "Questions (one per line)",
            value="\n".join(DEFAULT_QUESTIONS),
            height=220,
            key="upload_questions",
        )
        run_pipeline_button(title, extracted_text, question_block, qa_mode, "upload_results")
    else:
        st.info("Upload a PDF or TXT file to run the full pipeline inside Streamlit.")

elif page == "Architecture":
    st.title("System Architecture")
    st.markdown(
        """
1. The app segments the paper into sections, paragraphs, or sentence chunks.
2. A cached BERT + LoRA classifier predicts section labels for each segment.
3. The claim detector scans the full document for novelty and contribution claims.
4. A prefix-tuned T5 summarizer produces a compact research summary.
5. Flan-T5 answers a list of domain questions using retrieved document context.
6. The classifier backbone is benchmarked with dynamic INT8 quantization.
7. Results are rendered as tables, charts, and downloadable JSON.
"""
    )

elif page == "Metrics":
    st.title("Latest Run Metrics")
    latest = st.session_state.get("latest_results")
    if not latest:
        st.info("Run the pipeline from Overview or Upload & Analyze to populate metrics.")
    else:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Segments", latest["segment_count"])
        metric_cols[1].metric("Claims", latest["claims"]["count"])
        metric_cols[2].metric("QA latency", f"{latest['qa']['average_latency_ms']:.1f} ms")
        metric_cols[3].metric("Compression", f"{latest['efficiency']['compression_ratio']:.2f}x")

        if latest["classification"]["metrics"]:
            st.subheader("Classification Report")
            st.json(latest["classification"]["metrics"])

        st.subheader("Efficiency Snapshot")
        st.json(latest["efficiency"])

elif page == "Prompts":
    st.title("Prompt Templates")
    builder = PromptBuilder()
    sample_context = build_segments(DEFAULT_TEXT)[0]["text"]
    prompt = builder.build_qa_prompt(
        DEFAULT_QUESTIONS[0],
        sample_context,
        qa_mode,
        FEW_SHOT_EXEMPLARS[:2],
    )
    st.caption(f"Current QA mode: {qa_mode}")
    st.code(prompt, language="text")

elif page == "Quantization":
    st.title("INT8 Quantization Benchmark")
    if st.button("Run quantization benchmark", key="run_quant_only"):
        st.session_state["quant_report"] = get_quantization_report()

    report = st.session_state.get("quant_report")
    if not report and st.session_state.get("latest_results"):
        report = st.session_state["latest_results"]["efficiency"]

    if report:
        st.json(report)
    else:
        st.info("Run the benchmark here, or run the full pipeline first.")

elif page == "File Explorer":
    st.title("Project Files")
    files = list_python_files()
    selected = st.selectbox("Select file", files)
    if selected:
        content = Path(selected).read_text(encoding="utf-8", errors="replace")
        st.code(content, language="python")

st.write("---")
st.caption("Research LLM System for low-resource research workflow analysis.")
