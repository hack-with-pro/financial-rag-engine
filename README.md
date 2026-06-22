# Enterprise Financial Document RAG Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](https://www.python.org/downloads/)

A production-grade Retrieval-Augmented Generation (RAG) system purpose-built for complex financial documents. Supports PDF, Markdown, and text ingestion with table-aware chunking, hybrid retrieval, reranking, guardrails, observability tracing, evaluation, and a Streamlit UI.

## ✨ Features

- **Vision-Based PDF Parsing** — Uses LlamaParse for high-fidelity table extraction, with local `pypdf` fallback
- **Table-Aware Chunking** — Markdown-header chunker that preserves tables as atomic units with parent-child hierarchy
- **Hybrid Retrieval** — Combines dense vector search (Google `text-embedding-004`) with sparse BM25 keyword matching
- **Reciprocal Rank Fusion** — RRF-based score normalization to merge dense and sparse results
- **Cross-Encoder Reranking** — Cohere Rerank v3.5 for precision re-ordering of candidates
- **Guardrails** — Input relevance checking and output hallucination detection
- **Cited Answers** — Every answer includes source references with document, section, and page numbers
- **Confidence Scoring** — Automatic LOW / MEDIUM / HIGH confidence assessment
- **Observability** — Full pipeline tracing with latency metrics and audit logging
- **Evaluation Framework** — Built-in evaluator with test query sets
- **Local-First Design** — Falls back to local implementations when API keys are unavailable

## 🏗️ Architecture

```mermaid
graph TB
    subgraph "Phase 1 — Ingestion"
        A["📄 PDF Upload"] --> B["🔍 LlamaParse<br>(Vision-Based Parsing)"]
        B --> C["📝 Structured Markdown<br>(Tables Preserved)"]
        C --> D["🏷️ Metadata Extractor<br>(Company, FY, Report Type)"]
    end

    subgraph "Phase 2 — Chunking & Indexing"
        D --> E["✂️ Markdown-Header Chunker<br>(Table-Aware)"]
        E --> F["🧬 Parent-Child<br>Chunk Hierarchy"]
        F --> G["📊 Vector Store<br>(Dense Vectors)"]
        F --> H["🔤 BM25 Index<br>(Sparse Retrieval)"]
        F --> I["📋 Document Registry<br>(SQLite)"]
    end

    subgraph "Phase 3 — Hybrid Retrieval"
        J["❓ User Query"] --> K["🔀 Query Router<br>& Decomposer"]
        K --> L["🔍 Parallel Retrieval"]
        L --> G
        L --> H
        G --> M["⚖️ Score Normalization<br>& RRF Fusion"]
        H --> M
        M --> N["🏆 Cohere Rerank v3.5"]
        N --> O["📎 Context Assembly<br>with Citations"]
    end

    subgraph "Phase 4 — Generation & Guardrails"
        O --> P["🛡️ Input Guardrail<br>(Relevance Check)"]
        P --> Q["🤖 Gemini LLM<br>(Deterministic Prompt)"]
        Q --> R["🛡️ Output Guardrail<br>(Hallucination Detector)"]
        R --> S["📄 Cited Answer<br>+ Confidence Score"]
    end

    subgraph "Observability Layer"
        T["📊 Pipeline Tracer"] --> U["⏱️ Latency Metrics"]
        T --> V["📈 Retrieval Scores"]
        T --> W["📝 Audit Log"]
    end

    S --> X["🖥️ Streamlit UI<br>(Premium Dashboard)"]
```

## 📁 Project Structure

```
AdvancedRag/
├── app.py                    # Streamlit entry point
├── engine.py                 # Pipeline orchestrator
├── config.py                 # Settings & environment config
├── models.py                 # Data models (dataclasses)
├── document_registry.py      # SQLite document metadata store
├── ingestion/                # Document parsing & chunking
│   ├── parser.py             #   PDF/MD/TXT parsing (LlamaParse + local)
│   ├── chunker.py            #   Table-aware markdown chunking
│   └── metadata_extractor.py #   Company/fiscal metadata extraction
├── retrieval/                # Search & ranking
│   ├── vector_store.py       #   Dense vector index
│   ├── bm25_store.py         #   Sparse BM25 keyword index
│   ├── hybrid_retriever.py   #   RRF fusion of dense + sparse
│   ├── embedder.py           #   Cached embedding client
│   └── reranker.py           #   Cohere cross-encoder reranker
├── generation/               # Answer generation
│   ├── generator.py          #   Gemini LLM generation (+ local fallback)
│   ├── query_engine.py       #   Query decomposition & orchestration
│   ├── guardrails.py         #   Input/output validation
│   └── prompts.py            #   Prompt templates
├── observability/            # Tracing & logging
│   ├── tracer.py             #   Pipeline step tracer
│   └── audit_log.py          #   Query audit logger
├── evaluation/               # RAG evaluation framework
│   ├── evaluator.py          #   Evaluation runner
│   └── test_queries.json     #   Test query dataset
├── ui/                       # Streamlit UI components
│   ├── components.py         #   Chat, sidebar, answer rendering
│   └── styles.py             #   Custom CSS theme
├── utils/                    # Shared utilities
│   ├── helpers.py            #   Hashing, slugify, I/O helpers
│   └── text_processing.py    #   Tokenization & text utilities
├── tests/                    # Test suite
├── docs/                     # Documentation
│   ├── architecture.md       #   Full architecture & implementation plan
│   └── how-it-works.md       #   Narrative walkthrough of the system
├── storage/                  # Runtime data (gitignored)
├── data/                     # Document data (gitignored)
├── .env.example              # Environment variable template
├── requirements.txt          # Production dependencies
└── requirements-dev.txt      # Development dependencies (includes pytest)
```

## Local-First Behavior

The project stays usable even without external APIs:

- `LLAMA_CLOUD_API_KEY`: enables remote PDF parsing when available
- `GOOGLE_API_KEY`: enables remote embeddings and generation when available
- `COHERE_API_KEY`: enables remote reranking when available

If a remote dependency is missing, the code falls back to local implementations so development and testing still work.

## 🚀 Quick Start

**Prerequisites:** Python 3.11+

1. Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy the environment template:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

4. (Optional) Add your API keys to `.env` for full functionality.

5. Start the app:

```bash
streamlit run app.py
```

## 🧪 Verification

Install dev dependencies:

```bash
pip install -r requirements-dev.txt
```

Run tests:

```bash
pytest
```

Run the evaluator:

```bash
python evaluation/evaluator.py
```

## Storage

- Vector index: `storage/chroma_db/vectors.json`
- BM25 index: `storage/bm25_index/bm25.pkl`
- Registry: `storage/document_registry.db`
- Audit log: `storage/audit_log.jsonl`

## SDK References

- Google Gen AI Python SDK: https://googleapis.github.io/python-genai/
- Cohere rerank docs: https://docs.cohere.com/docs/rerank-overview
- Llama Cloud Python SDK: https://pypi.org/project/llama_cloud/

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
