<div align="center">

# 🔬 Multimodal Domain-Specific AI Research Assistant

### RAG Pipeline + LoRA Fine-Tuning on Scientific Literature

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-BAAI%2Fbge--large-orange?logo=huggingface&logoColor=white)](https://huggingface.co/BAAI/bge-large-en-v1.5)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3%3A8b-purple)](https://ollama.com)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-red)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-yellow?logo=gradio)](https://www.gradio.app/)

*A fully local, GPU-accelerated research assistant that answers questions over a corpus of AI/NLP research papers using Hybrid RAG — no external APIs required.*

</div>

---

## 📌 Overview

This project implements a production-quality **Retrieval-Augmented Generation (RAG)** system designed to query and reason over a curated corpus of landmark NLP/AI research papers. The entire stack — document ingestion, embedding, retrieval, reranking, and answer generation — runs locally on your machine.

The system combines **dense semantic search** (BGE embeddings + ChromaDB) with **sparse keyword search** (BM25) and fuses their rankings via **Reciprocal Rank Fusion (RRF)**, followed by a **cross-encoder reranker** before generation via a local Ollama model.

---

## 🏗️ System Architecture

```
                        ┌─────────────────────────────────────────────────────────┐
                        │                     INDEXING PIPELINE                   │
                        │                                                         │
                        │  PDF Papers  ──► Docling Parser ──► Heading-Aware      │
                        │                                       Chunker           │
                        │                                          │              │
                        │                              ┌───────────▼──────────┐   │
                        │                              │   JSONL Chunks Store │   │
                        │                              └───────────┬──────────┘   │
                        │                                          │              │
                        │                         BGE Embeddings (CUDA)          │
                        │                          ┌──────────┬───┴──────────┐   │
                        │                     ChromaDB    BM25 Corpus Index   │   │
                        │                  (Dense Index)  (Sparse Index)      │   │
                        └─────────────────────────────────────────────────────┘

                        ┌─────────────────────────────────────────────────────────┐
                        │                      QUERY PIPELINE                     │
                        │                                                         │
                        │  User Query                                             │
                        │      │                                                  │
                        │      ▼                                                  │
                        │  HyDE Query Rewrite (Ollama LLM)                       │
                        │      │                                                  │
                        │      ├────────────────────────────┐                    │
                        │      ▼                            ▼                    │
                        │  Dense Retrieval            Sparse Retrieval           │
                        │  (ChromaDB BGE)             (BM25Okapi)               │
                        │      │                            │                    │
                        │      └────────────┬───────────────┘                    │
                        │                   ▼                                    │
                        │         Reciprocal Rank Fusion (RRF)                  │
                        │                   │                                    │
                        │                   ▼                                    │
                        │      Cross-Encoder Reranker (BGE-reranker-v2-m3)      │
                        │                   │                                    │
                        │                   ▼                                    │
                        │        Context Assembly + Ollama Generation            │
                        │                   │                                    │
                        │                   ▼                                    │
                        │         Streamed Answer → Gradio UI                   │
                        └─────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 📄 Intelligent PDF Ingestion
- Uses **[Docling](https://github.com/DS4SD/docling)** for structured layout extraction, table parsing, and visual structure mapping
- Custom **heading-aware chunker** with conditional sliding-window overlaps to preserve semantic context at section boundaries

### 🔍 Advanced Hybrid Retrieval
| Component | Technology |
|---|---|
| Dense Retrieval | `BAAI/bge-large-en-v1.5` embeddings → ChromaDB |
| Sparse Retrieval | BM25Okapi full-text keyword matching |
| Rank Fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | `BAAI/bge-reranker-v2-m3` cross-encoder |

### 🧠 Query Intelligence
- **HyDE (Hypothetical Document Embeddings)**: Transforms conversational queries into precise academic search terms before retrieval
- **Conversational Memory Window**: Resolves multi-turn references ("that method", "the model above")
- **Context Expansion**: Optional adjacent-chunk lookup using structural document indices

### 💻 Fully Local Generation
- Answer generation via **[Ollama](https://ollama.com)** (`qwen3:8b` by default)
- Real-time **token streaming** to the Gradio web UI
- Zero external API calls — runs entirely on your hardware

---

## 📁 Directory Structure

```
├── DATA/                           # Excluded from version control (gitignored)
│   ├── raw data/
│   │   └── papers/                 # ← Place your source PDF papers here
│   ├── PARSED DATA/                # JSONL outputs from ingestion pipeline
│   └── CHROMADB/                   # ChromaDB persistent vector store
├── src/
│   ├── config.py                   # Centralized settings (paths, models, thresholds)
│   ├── schema.py                   # Shared data classes (RAGResult, RetrievedChunk)
│   ├── pipeline_01_ingest.py       # PDF parser & heading-aware chunker
│   ├── pipeline_02_embed.py        # BGE embedding generator & ChromaDB indexer
│   ├── rag_engine.py               # Core RAG Engine (Hybrid Search + Reranker + Ollama)
│   └── app.py                      # Gradio web UI with streaming
├── .env.example                    # Template for environment variables
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── requirements.txt
└── README.md
```

---

## 📚 Supported Corpus

The system was built and tested on **29 landmark NLP/AI papers**, including:

| arXiv ID | Paper |
|---|---|
| `NIPS-2017` | **Attention Is All You Need** (Transformer) |
| `GPT-1` | **Improving Language Understanding by Generative Pre-Training** |
| `N19-1423` | **BERT: Pre-training of Deep Bidirectional Transformers** |
| `1907.11692` | **RoBERTa: A Robustly Optimized BERT Pretraining Approach** |
| `NeurIPS-2019` | **XLNet: Generalized Autoregressive Pretraining** |
| `1909.11942` | **ALBERT: A Lite BERT for Self-supervised Learning** |
| `T5` | **Exploring the Limits of Transfer Learning (T5)** |
| `NeurIPS-2020` | **Language Models are Few-Shot Learners (GPT-3)** |
| `2004.05150` | **DeBERTa: Decoding-enhanced BERT with Disentangled Attention** |
| `2005.11401` | **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** |
| `2101.03961` | **Switch Transformers: Scaling to Trillion Parameter Models** |
| `2106.09685` | **LoRA: Low-Rank Adaptation of Large Language Models** |
| `2201.11903` | **Chain-of-Thought Prompting Elicits Reasoning in LLMs** |
| `2203.02155` | **Training language models to follow instructions (InstructGPT)** |
| `2203.15556` | **FlashAttention** |
| `2204.02311` | **PaLM: Scaling Language Modeling with Pathways** |
| `2205.14135` | **Least-to-Most Prompting Enables Complex Reasoning** |
| `2210.03629` | **Scaling Instruction-Finetuned Language Models (FLAN)** |
| `2212.10560` | **Constitutional AI: Harmlessness from AI Feedback** |
| `2302.13971` | **LLaMA: Open and Efficient Foundation Language Models** |
| `2303.08774` | **GPT-4 Technical Report** |
| `2303.12712` | **Sparks of Artificial General Intelligence (GPT-4 Study)** |
| `2305.14314` | **QLoRA: Efficient Finetuning of Quantized LLMs** |
| `2305.18290` | **Direct Preference Optimization (DPO)** |
| `language-models` | **A Neural Probabilistic Language Model** (Bengio 2003) |
| `2003.10555` | **ELECTRA: Pre-training Text Encoders** |
| `2006.16668` | **Big Bird: Transformers for Longer Sequences** |
| `1909.08053` | **Sentence-BERT** |
| `1901.02860` | **Cross-lingual Language Model Pretraining (XLM)** |

> ➕ To add your own papers, see the [Contributing Guide](CONTRIBUTING.md).

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| **PDF Parsing** | [Docling](https://github.com/DS4SD/docling), PyMuPDF |
| **Embeddings** | `BAAI/bge-large-en-v1.5` (1024-dim, CUDA) |
| **Vector Store** | [ChromaDB](https://www.trychroma.com/) |
| **Sparse Search** | [rank-bm25](https://github.com/dorianbrown/rank_bm25) (BM25Okapi) |
| **Reranking** | `BAAI/bge-reranker-v2-m3` cross-encoder |
| **LLM Backend** | [Ollama](https://ollama.com) (`qwen3:8b`) |
| **Web UI** | [Gradio](https://www.gradio.app/) |
| **Deep Learning** | PyTorch, HuggingFace Transformers, Sentence-Transformers |
| **Language** | Python 3.11+ |

---

## 🚀 Setup & Installation

### Prerequisites
- **Python 3.11+**
- **NVIDIA GPU** with CUDA (recommended) — CPU fallback is supported but slow
- **[Ollama](https://ollama.com)** installed and running

### 1. Clone the Repository
```bash
git clone https://github.com/monal071/Multimodal-Domain-Specific-AI-Research-Assistant.git
cd Multimodal-Domain-Specific-AI-Research-Assistant
```

### 2. Pull the LLM
```bash
ollama pull qwen3:8b
```

### 3. Create Environment & Install Dependencies
```bash
conda create -n rag-assistant python=3.11 -y
conda activate rag-assistant
pip install -r requirements.txt
```

### 4. Configure (Optional)
```bash
cp .env.example .env
# Edit .env if you need to change the Ollama URL or model
```

---

## 🔄 Pipeline Execution

### Step 1 — Ingest PDFs
Place your research papers (`.pdf`) into `DATA/raw data/papers/`, then:
```bash
python src/pipeline_01_ingest.py
```
Parses PDFs with Docling, chunks with the heading-aware splitter, and writes `.jsonl` to `DATA/PARSED DATA/`.

### Step 2 — Build Vector Index
```bash
python src/pipeline_02_embed.py
```
Generates BGE embeddings on CUDA, stores vectors in ChromaDB, and builds the BM25 corpus.

### Step 3 — Launch the Web UI
```bash
python src/app.py
```
Opens the Gradio chat interface at **http://localhost:7861**

### Step 3 (Alternative) — CLI Mode
```bash
python src/rag_engine.py
```
Interactive terminal session. Built-in commands:
| Command | Action |
|---|---|
| `exit` | Quit the session |
| `clear` | Reset conversation history |
| `norewrite <query>` | Skip HyDE query rewriting |

---

## 🔧 Configuration

All tunable parameters live in [`src/config.py`](src/config.py):

```python
# Models
EMBED_MODEL  = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
OLLAMA_MODEL = "qwen3:8b"

# Retrieval
RETRIEVAL_TOP_K = 50   # candidates fetched before reranking
RERANK_TOP_N    = 4    # final chunks passed to LLM

# Generation
MAX_NEW_TOKENS = 2048
MAX_HISTORY    = 4     # conversation turns remembered
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `CUDA out of memory` | Reduce `EMBED_BATCH` in `config.py` (default: 16) |
| Ollama connection refused | Ensure `ollama serve` is running and check `OLLAMA_URL` |
| ChromaDB collection not found | Re-run `pipeline_02_embed.py` to rebuild the index |
| Docling fails on a PDF | Try re-exporting the PDF or use a text-layer PDF; scanned images require OCR |
| Slow reranking on CPU | Set `RERANK_DEVICE = "cpu"` and reduce `RETRIEVAL_TOP_K` to 20 |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add papers, improve pipelines, and submit pull requests.

---

<div align="center">

Built with ❤️ for the NLP / AI research community

</div>
#   R A G - P I P E L I N E - A D I T Y A - B I R L A  
 