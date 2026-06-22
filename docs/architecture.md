# Enterprise-Grade Financial Document RAG Engine

## Implementation Plan

### Problem Statement

Build a highly accurate QA system over complex financial PDFs (e.g., corporate earnings reports, 10-K filings, balance sheets). **Hallucinations are strictly unacceptable**. Data integrity — specifically the preservation of tabular data — is our absolute highest priority.

---

## Architecture Overview

```mermaid
graph TB
    subgraph "Phase 1 — Ingestion"
        A["📄 PDF Upload"] --> B["🔍 LlamaParse\n(Vision-Based Parsing)"]
        B --> C["📝 Structured Markdown\n(Tables Preserved)"]
        C --> D["🏷️ Metadata Extractor\n(Company, FY, Report Type)"]
    end

    subgraph "Phase 2 — Chunking & Indexing"
        D --> E["✂️ Markdown-Header Chunker\n(Table-Aware)"]
        E --> F["🧬 Parent-Child\nChunk Hierarchy"]
        F --> G["📊 ChromaDB\n(Dense Vectors)"]
        F --> H["🔤 BM25 Index\n(Sparse Retrieval)"]
        F --> I["📋 Document Registry\n(SQLite)"]
    end

    subgraph "Phase 3 — Hybrid Retrieval"
        J["❓ User Query"] --> K["🔀 Query Router\n& Decomposer"]
        K --> L["🔍 Parallel Retrieval"]
        L --> G
        L --> H
        G --> M["⚖️ Score Normalization\n& RRF Fusion"]
        H --> M
        M --> N["🏆 Cohere Rerank v3.5"]
        N --> O["📎 Context Assembly\nwith Citations"]
    end

    subgraph "Phase 4 — Generation & Guardrails"
        O --> P["🛡️ Input Guardrail\n(Relevance Check)"]
        P --> Q["🤖 Gemini LLM\n(Deterministic Prompt)"]
        Q --> R["🛡️ Output Guardrail\n(Hallucination Detector)"]
        R --> S["📄 Cited Answer\n+ Confidence Score"]
    end

    subgraph "Observability Layer"
        T["📊 Pipeline Tracer"] --> U["⏱️ Latency Metrics"]
        T --> V["📈 Retrieval Scores"]
        T --> W["📝 Audit Log"]
    end

    S --> X["🖥️ Streamlit UI\n(Premium Dashboard)"]
```

---

## Technical Stack

| Component | Technology | Justification |
|:---|:---|:---|
| **PDF Parsing** | LlamaParse (`llama-cloud` SDK) | Vision-capable, preserves tables as Markdown natively |
| **Embedding Model** | Google `text-embedding-004` | High-quality, cost-effective, native Gemini ecosystem |
| **Vector Store** | ChromaDB (`PersistentClient`) | Lightweight, local, zero-infra for dev; production-ready |
| **Sparse Retrieval** | `rank_bm25` (BM25Okapi) | Best-in-class keyword matching for tickers & exact terms |
| **Reranker** | Cohere Rerank v3.5 (`cohere` SDK) | Cross-encoder precision for final ranking |
| **LLM Generation** | Google Gemini 2.5 Flash (`google-genai` SDK) | Fast, accurate, cost-effective for deterministic QA |
| **Document Registry** | SQLite (via `sqlite3`) | Zero-dependency metadata store for document tracking |
| **Caching** | `diskcache` | Persistent query/embedding cache to reduce API costs |
| **UI** | Streamlit | Rapid enterprise-grade chatbot interface |
| **Observability** | Custom tracer + `logging` | Full pipeline traceability without heavy dependencies |

---

## Project Structure

```
AdvancedRag/
├── .env.example                     # API key template
├── .gitignore
├── requirements.txt
├── README.md
├── config.py                        # Central configuration & constants
├── app.py                           # Streamlit UI entry point
│
├── data/
│   ├── raw/                         # Uploaded PDFs
│   └── processed/                   # Parsed markdown outputs
│
├── ingestion/
│   ├── __init__.py
│   ├── parser.py                    # LlamaParse vision-based PDF → Markdown
│   ├── metadata_extractor.py        # Auto-extract company, FY, report type
│   └── chunker.py                   # Markdown-header + table-aware chunking
│
├── retrieval/
│   ├── __init__.py
│   ├── embedder.py                  # Google embedding wrapper + caching
│   ├── vector_store.py              # ChromaDB operations
│   ├── bm25_store.py                # BM25 index build/query/persist
│   ├── hybrid_retriever.py          # Parallel retrieval + RRF fusion
│   └── reranker.py                  # Cohere Rerank integration
│
├── generation/
│   ├── __init__.py
│   ├── query_engine.py              # Query decomposition & routing
│   ├── prompts.py                   # All prompt templates (deterministic)
│   ├── generator.py                 # Gemini LLM generation
│   └── guardrails.py               # Input/output validation & hallucination check
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py                 # RAG evaluation pipeline
│   └── test_queries.json            # Golden test set for regression
│
├── observability/
│   ├── __init__.py
│   ├── tracer.py                    # Pipeline execution tracer
│   └── audit_log.py                 # Immutable query/response audit trail
│
├── storage/
│   ├── chroma_db/                   # ChromaDB persistent data
│   ├── bm25_index/                  # Serialized BM25 index
│   ├── cache/                       # diskcache directory
│   └── document_registry.db         # SQLite document metadata
│
└── utils/
    ├── __init__.py
    ├── text_processing.py           # Tokenization, normalization helpers
    └── helpers.py                   # File I/O, hashing, misc utilities
```

---

## Phase 1: Ingestion (Vision-Based Parsing)

### 1.1 `ingestion/parser.py` — LlamaParse PDF Parser

**Purpose**: Convert dense financial PDFs into high-fidelity Markdown using vision-capable parsing.

**Key Design Decisions**:
- Uses `llama-cloud` SDK (the `llama-parse` package is deprecated)
- Selects the `agentic` tier for complex financial layouts with nested tables
- Passes custom parsing instructions to guide table extraction behavior
- Stores raw markdown output alongside a structural manifest

```python
# Core API pattern
from llama_cloud import AsyncLlamaCloud

async def parse_pdf(pdf_path: str) -> ParsedDocument:
    client = AsyncLlamaCloud()
    file_obj = await client.files.create(file=pdf_path, purpose="parse")
    result = await client.parsing.parse(
        file_id=file_obj.id,
        tier="agentic",
        expand=["markdown"],
        config={
            "parsing_instruction": (
                "This is a financial document. Preserve ALL table structures exactly. "
                "Keep column headers attached to their data rows. "
                "Represent every table in proper Markdown table syntax. "
                "Include page numbers as metadata comments."
            )
        }
    )
    return ParsedDocument(
        markdown=result.markdown,
        source_file=pdf_path,
        page_count=result.num_pages,
        parse_timestamp=datetime.utcnow()
    )
```

**Output**:
- Markdown file saved to `data/processed/{doc_hash}.md`
- Page-number annotations embedded as HTML comments: `<!-- PAGE: 5 -->`

---

### 1.2 `ingestion/metadata_extractor.py` — Automatic Metadata Extraction

**Purpose**: Use a lightweight LLM call to extract structured metadata from the first few pages of parsed markdown.

**Extracted Fields**:

| Field | Type | Example |
|:---|:---|:---|
| `company_name` | `str` | "Apple Inc." |
| `ticker_symbol` | `str` | "AAPL" |
| `fiscal_year` | `str` | "FY2025" |
| `fiscal_quarter` | `str` | "Q3" |
| `report_type` | `enum` | `10-K`, `10-Q`, `earnings_call`, `annual_report` |
| `filing_date` | `date` | "2025-07-28" |
| `currency` | `str` | "USD" |

**Implementation**: A single Gemini call with structured JSON output parsing against the first 2000 tokens of the document.

---

### 1.3 `ingestion/chunker.py` — Markdown-Aware Contextual Chunking

**Purpose**: Split parsed markdown into semantically coherent chunks that **never sever tables from their headers**.

> [!CAUTION]
> This is the single most critical component. A poorly chunked table will cause every downstream answer about that data to be wrong or hallucinated.

**Chunking Strategy (3-Layer)**:

1. **Level 1 — Section Split**: Split on Markdown headers (`#`, `##`, `###`). Each header starts a new chunk boundary candidate.

2. **Level 2 — Table Protection**: Before finalizing any split, scan for Markdown table syntax (`|---|`). If a table is detected:
   - Walk **upward** to find the nearest header or caption text
   - Walk **downward** to find the table's closing row
   - Wrap the entire block (header + caption + table + footnotes) as an **atomic unit** that cannot be split
   - Tag chunk with `chunk_type: "table"` metadata

3. **Level 3 — Size Guard**: If a chunk exceeds `MAX_CHUNK_TOKENS` (default: 1500 tokens), apply paragraph-level splitting **only on prose sections**, never on table blocks. If a table alone exceeds the limit, it remains as a single oversized chunk (better too large than severed).

**Parent-Child Hierarchy**:
- Each chunk stores a reference to its `parent_section` (the nearest `#` or `##` header above it)
- During retrieval, the parent context can be optionally injected to give the LLM broader context

**Chunk Metadata Schema**:
```python
@dataclass
class ChunkMetadata:
    chunk_id: str               # Deterministic hash of content
    doc_id: str                 # Parent document ID
    source_file: str            # Original PDF filename
    section_hierarchy: list[str] # ["Revenue", "Product Revenue", "iPhone"]
    page_numbers: list[int]     # [12, 13]
    chunk_type: str             # "prose" | "table" | "mixed"
    parent_chunk_id: str | None # For parent-child retrieval
    token_count: int
    company_name: str
    fiscal_period: str
```

---

## Phase 2: Indexing & Storage

### 2.1 `retrieval/embedder.py` — Embedding Service with Cache

**Purpose**: Wrap Google's embedding model with a persistent disk cache to avoid redundant API calls.

```python
class CachedEmbedder:
    def __init__(self):
        self.client = genai.Client()
        self.cache = diskcache.Cache("./storage/cache/embeddings")
    
    def embed(self, texts: list[str]) -> list[list[float]]:
        uncached, indices = [], []
        results = [None] * len(texts)
        
        for i, text in enumerate(texts):
            key = hashlib.sha256(text.encode()).hexdigest()
            cached = self.cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                uncached.append(text)
                indices.append(i)
        
        if uncached:
            response = self.client.models.embed_content(
                model="text-embedding-004",
                contents=uncached
            )
            for idx, emb in zip(indices, response.embeddings):
                results[idx] = emb.values
                key = hashlib.sha256(texts[idx].encode()).hexdigest()
                self.cache.set(key, emb.values)
        
        return results
```

---

### 2.2 `retrieval/vector_store.py` — ChromaDB Vector Store

**Purpose**: Manage dense vector storage with metadata filtering.

**Key Features**:
- `PersistentClient` for data durability
- Custom embedding function wrapping our `CachedEmbedder`
- Metadata-aware filtering (by `company_name`, `fiscal_period`, `chunk_type`)
- Batch upsert with deduplication via `chunk_id`

```python
class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./storage/chroma_db")
        self.collection = self.client.get_or_create_collection(
            name="financial_docs",
            embedding_function=GoogleEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"}
        )
    
    def query(self, query_text: str, n_results: int = 20,
              filters: dict = None) -> list[RetrievedChunk]:
        where_clause = self._build_where(filters) if filters else None
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"]
        )
        return self._parse_results(results)
```

---

### 2.3 `retrieval/bm25_store.py` — BM25 Sparse Index

**Purpose**: Exact keyword matching for financial tickers, metric names, and precise terminology.

**Key Features**:
- `BM25Okapi` from `rank_bm25`
- Custom financial tokenizer that preserves: tickers (`$AAPL`), percentages (`23.5%`), currency (`$1.2B`), metric names (`EPS`, `EBITDA`)
- Serialized to disk via `pickle` for persistence between sessions
- Rebuilt on new document ingestion

```python
class BM25Store:
    def __init__(self):
        self.index = None
        self.documents = []
        self.chunk_ids = []
    
    def build_index(self, chunks: list[Chunk]):
        self.documents = [c.content for c in chunks]
        self.chunk_ids = [c.metadata.chunk_id for c in chunks]
        tokenized = [self._financial_tokenize(doc) for doc in self.documents]
        self.index = BM25Okapi(tokenized)
        self._persist()
    
    def _financial_tokenize(self, text: str) -> list[str]:
        """Tokenizer that preserves financial entities."""
        # Keep $AAPL, 23.5%, $1.2B as single tokens
        # Lowercase prose tokens for matching
        # Strip markdown formatting
        ...
    
    def query(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        tokens = self._financial_tokenize(query)
        scores = self.index.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            ScoredChunk(
                chunk_id=self.chunk_ids[i],
                content=self.documents[i],
                score=float(scores[i])
            )
            for i in top_indices if scores[i] > 0
        ]
```

---

## Phase 3: Hybrid Retrieval Pipeline

### 3.1 `retrieval/hybrid_retriever.py` — Fusion Engine

**Purpose**: Combine dense (vector) and sparse (BM25) retrieval results using Reciprocal Rank Fusion (RRF).

> [!IMPORTANT]
> Raw BM25 scores are unbounded and cannot be directly compared to cosine similarity scores. We use **Reciprocal Rank Fusion (RRF)** which is rank-based, not score-based, eliminating the normalization problem entirely.

**RRF Formula**: `score(d) = Σ 1 / (k + rank_i(d))` where `k = 60` (standard constant)

```python
class HybridRetriever:
    def __init__(self, vector_store, bm25_store, reranker):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker
    
    def retrieve(self, query: str, top_k: int = 10,
                 filters: dict = None) -> list[RankedChunk]:
        # 1. Parallel retrieval (fetch more candidates than needed)
        vector_results = self.vector_store.query(query, n_results=30, filters=filters)
        bm25_results = self.bm25_store.query(query, top_k=30)
        
        # 2. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results, k=60)
        
        # 3. Take top candidates for reranking (reranker is expensive)
        candidates = fused[:50]
        
        # 4. Cohere Rerank for final precision
        reranked = self.reranker.rerank(query, candidates, top_n=top_k)
        
        return reranked
    
    def _reciprocal_rank_fusion(self, *result_lists, k=60):
        scores = defaultdict(float)
        chunk_map = {}
        for results in result_lists:
            for rank, chunk in enumerate(results):
                scores[chunk.chunk_id] += 1.0 / (k + rank + 1)
                chunk_map[chunk.chunk_id] = chunk
        sorted_ids = sorted(scores, key=scores.get, reverse=True)
        return [chunk_map[cid] for cid in sorted_ids]
```

---

### 3.2 `retrieval/reranker.py` — Cohere Rerank Integration

**Purpose**: Cross-encoder reranking for maximum precision on final candidates.

```python
class CohereReranker:
    def __init__(self):
        self.client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
    
    def rerank(self, query: str, chunks: list[Chunk],
               top_n: int = 10) -> list[RankedChunk]:
        documents = [c.content for c in chunks]
        
        response = self.client.rerank(
            model="rerank-v3.5",
            query=query,
            documents=documents,
            top_n=top_n
        )
        
        return [
            RankedChunk(
                chunk=chunks[r.index],
                relevance_score=r.relevance_score,
                original_rank=r.index
            )
            for r in response.results
        ]
```

---

## Phase 4: Generation & Guardrails

### 4.1 `generation/query_engine.py` — Query Decomposition & Routing

**Purpose**: Handle complex multi-part financial questions by decomposing them into atomic sub-queries.

**Query Types & Routing**:

| Query Type | Example | Strategy |
|:---|:---|:---|
| **Factual** | "What was Apple's revenue in Q3 FY2025?" | Direct retrieval, table-focused |
| **Comparative** | "Compare AAPL and MSFT gross margins" | Parallel retrieval per entity, merge contexts |
| **Analytical** | "What drove the YoY decline in operating income?" | Broad retrieval, prose + table chunks |
| **Temporal** | "Show revenue trend from FY2022 to FY2025" | Multi-document retrieval, time-ordered |

**Decomposition Logic**:
```python
class QueryEngine:
    def decompose(self, query: str) -> list[SubQuery]:
        """Use Gemini to decompose complex queries into atomic sub-queries."""
        prompt = f"""
        Analyze this financial question and decompose it into 
        independent sub-queries if needed. For each sub-query, 
        identify: the target entity, metric, time period, and query type.
        
        Question: {query}
        
        Output JSON array of sub-queries.
        """
        # Returns structured list of SubQuery objects
        ...
    
    async def execute(self, query: str, filters: dict = None) -> Answer:
        sub_queries = self.decompose(query)
        
        all_contexts = []
        for sq in sub_queries:
            chunks = self.retriever.retrieve(
                sq.text, top_k=sq.recommended_k, filters=filters
            )
            all_contexts.extend(chunks)
        
        # Deduplicate and assemble final context
        context = self._assemble_context(all_contexts)
        
        # Generate with guardrails
        return await self.generator.generate(query, context)
```

---

### 4.2 `generation/prompts.py` — Deterministic Prompt Templates

**Purpose**: Force the LLM to answer **only** from retrieved context with mandatory citations.

> [!WARNING]
> The system prompt is the primary defense against hallucination. Every instruction is deliberately crafted to constrain the model.

```python
SYSTEM_PROMPT = """You are a Financial Document Analysis Assistant operating under 
STRICT RULES. You are answering questions about financial documents that have been 
provided to you as context.

## ABSOLUTE RULES — VIOLATION IS UNACCEPTABLE

1. **ONLY use the provided context to answer.** You must NEVER use your pre-trained 
   knowledge about any company, financial metric, or market data. If the context 
   does not contain the answer, you MUST say: "The provided documents do not contain 
   sufficient information to answer this question."

2. **EVERY claim must have an inline citation.** Format: [Source: {filename}, 
   Section: {section}, Page: {page}]. No exceptions.

3. **NEVER infer, estimate, or calculate values** that are not explicitly stated 
   in the context. If a document states revenue of $100B and cost of $60B, you may 
   NOT state the gross profit is $40B unless that figure appears in the context.

4. **Preserve numerical precision exactly.** Report numbers exactly as they appear 
   in the source. Do not round, convert units, or reformat.

5. **Tables must be reproduced faithfully.** If the answer involves tabular data, 
   present it as a properly formatted Markdown table matching the source structure.

6. **Express uncertainty explicitly.** If the context is ambiguous or partially 
   relevant, state what you found and what is missing.

## RESPONSE FORMAT

### Answer
[Your answer with inline citations]

### Sources Used
| # | Document | Section | Page(s) |
|---|----------|---------|---------|
| 1 | {filename} | {section} | {pages} |

### Confidence Assessment
- **Level**: HIGH | MEDIUM | LOW
- **Reasoning**: [Why this confidence level]
"""

CONTEXT_TEMPLATE = """
## Retrieved Context

{context_blocks}

---

## User Question
{query}

Provide your answer following the ABSOLUTE RULES above.
"""
```

---

### 4.3 `generation/generator.py` — Gemini LLM Generation

**Purpose**: Generate deterministic, cited answers using Google Gemini.

```python
class Generator:
    def __init__(self):
        self.client = genai.Client()
        self.model = "gemini-2.5-flash"
    
    async def generate(self, query: str, context: AssembledContext) -> Answer:
        # Build context blocks with source attribution
        context_blocks = self._format_context_blocks(context.chunks)
        
        user_prompt = CONTEXT_TEMPLATE.format(
            context_blocks=context_blocks,
            query=query
        )
        
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,   # Maximum determinism
                top_p=0.95,
                max_output_tokens=4096
            )
        )
        
        return Answer(
            text=response.text,
            sources=context.sources,
            trace=context.trace
        )
```

---

### 4.4 `generation/guardrails.py` — Input/Output Validation

**Purpose**: Pre-generation and post-generation safety checks.

**Input Guardrails**:
- **Relevance Gate**: Use a lightweight Gemini call to check if the query is about finance/documents. Reject off-topic queries gracefully.
- **Injection Detection**: Check for prompt injection patterns attempting to override system instructions.

**Output Guardrails**:
- **Citation Verification**: Parse the response to verify every `[Source: ...]` citation maps to an actually-retrieved chunk. Flag uncited claims.
- **Hallucination Detector**: Cross-reference every numerical value in the response against the retrieved context. If a number appears in the answer but not in any chunk, flag it as a potential hallucination.
- **Refusal Detection**: Detect if the model said "I don't have enough information" — if so, log for review but don't suppress.

```python
class OutputGuardrail:
    def validate(self, answer: str, context_chunks: list[Chunk]) -> ValidationResult:
        issues = []
        
        # 1. Check all citations exist in context
        cited_sources = self._extract_citations(answer)
        valid_sources = {c.metadata.source_file for c in context_chunks}
        for cite in cited_sources:
            if cite.filename not in valid_sources:
                issues.append(GuardrailIssue(
                    severity="CRITICAL",
                    type="phantom_citation",
                    detail=f"Citation references '{cite.filename}' not in context"
                ))
        
        # 2. Cross-reference numbers
        answer_numbers = self._extract_numbers(answer)
        context_numbers = set()
        for chunk in context_chunks:
            context_numbers.update(self._extract_numbers(chunk.content))
        
        for num in answer_numbers:
            if num not in context_numbers:
                issues.append(GuardrailIssue(
                    severity="WARNING",
                    type="ungrounded_number",
                    detail=f"Number '{num}' not found in retrieved context"
                ))
        
        return ValidationResult(
            passed=not any(i.severity == "CRITICAL" for i in issues),
            issues=issues
        )
```

---

## Phase 5: Observability & Evaluation

### 5.1 `observability/tracer.py` — Pipeline Execution Tracer

**Purpose**: Trace every step of the pipeline with timing, scores, and metadata for debugging and optimization.

**Traced Events**:
```
[TRACE abc-123]
├── PARSE      | 3.2s  | pages=45, tables_detected=12
├── CHUNK      | 0.1s  | chunks_created=87, table_chunks=12
├── EMBED      | 0.8s  | cache_hit=62/87, api_calls=25
├── BM25       | 0.02s | candidates=30, max_score=8.4
├── VECTOR     | 0.15s | candidates=30, min_distance=0.12
├── FUSION     | 0.01s | unique_candidates=48
├── RERANK     | 0.9s  | top_score=0.97, bottom_score=0.34
├── GUARDRAIL  | 0.3s  | input=PASS
├── GENERATE   | 2.1s  | tokens_in=3200, tokens_out=450
├── GUARDRAIL  | 0.1s  | output=PASS, issues=0
└── TOTAL      | 7.68s
```

---

### 5.2 `evaluation/evaluator.py` — RAG Evaluation Pipeline

**Purpose**: Automated quality measurement against a golden test set.

**Metrics Computed**:

| Metric | What it Measures | How |
|:---|:---|:---|
| **Context Precision** | Are retrieved chunks relevant? | LLM-judge scores relevance of each chunk |
| **Context Recall** | Did we find all needed info? | Compare answer against golden answer's sources |
| **Faithfulness** | Is the answer grounded in context? | Check every claim has context support |
| **Answer Correctness** | Is the final answer right? | Compare against golden answers |
| **Citation Accuracy** | Are citations correct? | Verify source/page claims against actual chunks |
| **Table Preservation** | Are tables intact in chunks? | Structural validation of markdown tables |

**Golden Test Set** (`evaluation/test_queries.json`):
```json
[
  {
    "query": "What was Apple's total net revenue for Q3 FY2025?",
    "expected_answer": "$85.8 billion",
    "expected_sources": ["apple_10q_q3_2025.pdf"],
    "expected_sections": ["Condensed Consolidated Statements of Operations"],
    "query_type": "factual"
  }
]
```

---

## Phase 6: Streamlit UI

### 6.1 `app.py` — Premium Dashboard

**UI Layout**:

```
┌─────────────────────────────────────────────────────────┐
│  🏦 FinanceRAG Engine              [⚙️ Settings]       │
├──────────────┬──────────────────────────────────────────┤
│              │                                          │
│  📁 Documents│   💬 Chat Interface                     │
│  ──────────  │   ─────────────────                     │
│  ✅ AAPL 10-K│   🧑 What was Apple's revenue in Q3?    │
│  ✅ MSFT 10-Q│                                         │
│  📤 Upload   │   🤖 Based on the Condensed Consoli...  │
│              │      Revenue: $85.8B                     │
│  🔧 Filters  │      [Source: apple_10q.pdf, p.5]       │
│  ──────────  │                                         │
│  Company: All│      📊 Confidence: HIGH                │
│  Period: All │      ─────────────────                   │
│  Type: All   │      📎 Sources (3) ▼                   │
│              │      ⏱️ 2.3s | 📄 5 chunks retrieved    │
│  📊 Stats    │                                         │
│  ──────────  │   ┌────────────────────────────────┐    │
│  Docs: 5     │   │ Ask about your financial docs...│    │
│  Chunks: 342 │   └────────────────────────────────┘    │
│  Queries: 47 │                                         │
│              │                                         │
├──────────────┴──────────────────────────────────────────┤
│  📈 Pipeline Trace  │  📋 Retrieval Details  │  📝 Logs│
└─────────────────────────────────────────────────────────┘
```

**Key UI Features**:
- **Real-time PDF upload** with progress indicator and parse status
- **Document management sidebar** showing indexed docs with metadata
- **Pre-retrieval filters** (company, period, report type) mapped to ChromaDB `where` clauses
- **Streaming responses** via `st.write_stream()`
- **Expandable source citations** with clickable highlights
- **Pipeline trace panel** showing per-step latency and retrieval scores
- **Confidence badges** (HIGH → green, MEDIUM → amber, LOW → red)
- **Thumbs up/down feedback** per response for continuous improvement
- **Dark theme** with financial-grade typography

---

## API Keys Required

> [!IMPORTANT]
> Three API keys are needed. All have free tiers sufficient for development.

| Service | Environment Variable | Free Tier |
|:---|:---|:---|
| **LlamaCloud** (LlamaParse) | `LLAMA_CLOUD_API_KEY` | 10,000 credits/month (~1000 pages) |
| **Google AI** (Gemini + Embeddings) | `GOOGLE_API_KEY` | Generous free tier |
| **Cohere** (Reranker) | `COHERE_API_KEY` | 1,000 rerank calls/month |

---

## Implementation Order

| Step | Files | Dependency | Est. Lines |
|:---|:---|:---|:---|
| **Step 1** | `config.py`, `requirements.txt`, `.env.example`, `.gitignore` | None | ~80 |
| **Step 2** | `utils/helpers.py`, `utils/text_processing.py` | Step 1 | ~150 |
| **Step 3** | `ingestion/parser.py` | Step 1-2 | ~120 |
| **Step 4** | `ingestion/metadata_extractor.py` | Step 3 | ~80 |
| **Step 5** | `ingestion/chunker.py` | Step 2 | ~250 |
| **Step 6** | `retrieval/embedder.py` | Step 1 | ~100 |
| **Step 7** | `retrieval/vector_store.py` | Step 6 | ~150 |
| **Step 8** | `retrieval/bm25_store.py` | Step 2 | ~130 |
| **Step 9** | `retrieval/reranker.py` | Step 1 | ~60 |
| **Step 10** | `retrieval/hybrid_retriever.py` | Steps 7-9 | ~120 |
| **Step 11** | `generation/prompts.py` | None | ~80 |
| **Step 12** | `generation/guardrails.py` | Step 2 | ~180 |
| **Step 13** | `generation/query_engine.py` | Steps 10-11 | ~150 |
| **Step 14** | `generation/generator.py` | Steps 11-13 | ~120 |
| **Step 15** | `observability/tracer.py`, `observability/audit_log.py` | Step 1 | ~150 |
| **Step 16** | `evaluation/evaluator.py`, `evaluation/test_queries.json` | Steps 10, 14 | ~200 |
| **Step 17** | `app.py` (Streamlit UI) | All above | ~400 |
| **Step 18** | `README.md` | All above | ~100 |

**Total estimated**: ~2,500+ lines across 20+ files

---

## Verification Plan

### Automated Tests
1. **Unit**: Run chunker against a sample markdown with tables — verify no table is split
2. **Integration**: Ingest a sample PDF → query → verify cited answer contains correct source
3. **Evaluation**: Run `evaluator.py` against `test_queries.json` — all metrics above threshold
4. **Guardrails**: Test with deliberately hallucinated responses — verify detector catches them

### Manual Verification
1. Upload a real 10-K filing via Streamlit UI
2. Ask factual, comparative, and analytical questions
3. Verify every citation points to the correct page/section
4. Confirm tables render correctly in both chunks and answers

---

## Open Questions

> [!IMPORTANT]
> **LLM Choice**: The plan uses Google Gemini 2.5 Flash for generation. Would you prefer a different model (e.g., OpenAI GPT-4o, Anthropic Claude)? This affects the `generator.py` and `google-genai` dependency.

> [!IMPORTANT]
> **API Keys**: Do you already have API keys for LlamaCloud, Google AI, and Cohere? If not, I can include setup instructions in the README.

> [!NOTE]
> **Embedding Model**: Plan uses Google `text-embedding-004`. An alternative is OpenAI `text-embedding-3-small` for potentially higher quality at marginal cost. Preference?
