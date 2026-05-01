# LLM System for Research Analytics

## 📌 Overview

This project implements a **Domain-Specific Large Language Model (LLM) system** for analyzing research papers.
It automates tasks such as **classification, summarization, claim detection, and question answering** using transformer-based models.

This system is designed to work efficiently even in **low-resource environments** using optimization techniques like LoRA and quantization.

---

## 🎯 Objectives

* Automate research paper analysis
* Classify document sections (abstract, methodology, results, etc.)
* Detect innovation or contribution claims
* Generate concise summaries
* Answer user queries from research content
* Improve efficiency using lightweight LLM techniques

---

## 🧠 System Architecture

```id="arch1"
Input (PDF / Text)
        │
        ▼
Preprocessing (Cleaning & Segmentation)
        │
        ▼
Core NLP Pipeline
 ├── Section Classification (BERT + LoRA)
 ├── Claim Detection (Rule-based + Few-shot)
 ├── Summarization (T5 + Prefix Tuning)
 └── Question Answering (FLAN-T5 + Retrieval)
        │
        ▼
Evaluation Metrics
        │
        ▼
Output (Summary, Claims, QA, Classification)
```

👉 Based on your report system design 

---

## ⚙️ Technologies Used

* **Language:** Python
* **Libraries:**

  * PyTorch
  * Hugging Face Transformers
  * Scikit-learn
  * SymPy
* **Techniques:**

  * LoRA (Parameter Efficient Fine-Tuning)
  * Prefix Tuning
  * Quantization (INT8)
  * TF-IDF Retrieval

---

## 🤖 Models Used

* **BERT + LoRA** → Section classification
* **T5-small + Prefix Tuning** → Summarization
* **FLAN-T5** → Question answering
* **Rule-based + Few-shot** → Claim detection

---

## 📁 Project Structure

```id="struct1"
research_llm/
│
├── models/              # Core ML models
├── scripts/             # Training & evaluation scripts
├── techniques/          # RLHF, quantization, PEFT
├── evaluation/          # Metrics (Accuracy, F1, ROUGE)
├── tests/               # Unit tests
│
├── app.py               # Streamlit application
├── main.py              # Full pipeline runner
├── rlhf.py              # RLHF logic
├── run_rlhf.py          # RLHF execution
│
├── requirements.txt
└── README.md
```

---

## 🚀 Features

* Research paper **section classification**
* **Innovation claim detection**
* Automatic **text summarization**
* Context-based **question answering**
* Interactive **Streamlit interface**
* Efficient execution using **low-resource optimization**

---

## 📊 Evaluation Metrics

* Classification Accuracy & Macro-F1
* ROUGE-L (summarization quality)
* QA relevance
* Claim detection accuracy
* Efficiency metrics (memory, latency, compression)

---

## 📈 Results

* Classification Accuracy: **100% (validation)**
* ROUGE-L Score: **0.1652**
* QA Latency: ~**2200 ms**
* Memory Reduction: **58.4%**
* Compression Ratio: **2.4x**

👉 Results derived from your implementation 

---

## ▶️ Installation

```id="inst1"
git clone https://github.com/Deepakmarana/research_llm.git
cd research_llm

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

---

## ▶️ Usage

### Run full pipeline

```id="run1"
python main.py
```

### Run Streamlit app

```id="run2"
streamlit run app.py
```

### Run RLHF

```id="run3"
python run_rlhf.py
```

---

## 🖥️ Demo

The system supports:

* Uploading research papers (PDF/TXT)
* Generating summaries
* Detecting claims
* Answering questions interactively

---

## 📌 Future Work

* OCR support for scanned PDFs
* Improved summarization models
* Citation-aware QA system
* Full web deployment (API + UI)

---

## 👨‍💻 Author

**Marana Deepak**


---

## 📜 License

This project is developed for academic and research purposes.
