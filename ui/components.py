from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import get_settings
from utils.helpers import slugify


def save_upload(uploaded_file) -> Path:
    if uploaded_file is None:
        raise ValueError("No file was uploaded.")
    payload = uploaded_file.getbuffer()
    if len(payload) == 0:
        raise ValueError("The uploaded file is empty.")
    original_name = Path(uploaded_file.name or "document.txt").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".pdf", ".md", ".txt"}:
        raise ValueError("Unsupported file type. Upload a PDF, Markdown, or text file.")
    normalized_name = f"{slugify(Path(original_name).stem)}{suffix}"
    destination = get_settings().raw_data_dir / normalized_name
    destination.write_bytes(bytes(payload))
    return destination


def render_trace(trace: dict[str, object]) -> None:
    for event in trace.get("events", []):
        st.write(f"`{event['name']}` | {event['duration_ms']} ms | {event['metadata']}")


def render_page_shell() -> None:
    st.markdown('<div class="hero-title">FinanceRAG Engine</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-caption">Enterprise financial-document retrieval | Table-aware chunking | Citation-backed QA with guardrails</div>',
        unsafe_allow_html=True,
    )


def render_sidebar(engine, documents: list[dict[str, object]], stats: dict[str, int]) -> dict[str, str | None]:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-header">
                <div class="sidebar-header-icon">DOC</div>
                <div>
                    <div class="sidebar-header-text">Documents</div>
                    <div class="sidebar-header-sub">Upload and manage your files</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader("Upload PDF, Markdown, or text", type=["pdf", "md", "txt"])
        if uploaded_file and st.button("Ingest Document", use_container_width=True):
            try:
                file_path = save_upload(uploaded_file)
                with st.spinner("Parsing and indexing document..."):
                    result = engine.ingest_document(file_path)
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
            else:
                st.success(f"Indexed {result['source_file']} with {result['chunk_count']} chunks.")
                st.rerun()

        st.divider()
        st.markdown(
            f'<div class="stat-badge">Documents: <strong>{stats["documents"]}</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="stat-badge">Chunks: <strong>{stats["chunks"]}</strong></div>',
            unsafe_allow_html=True,
        )

        company_options = sorted({doc["company_name"] for doc in documents if doc.get("company_name")})
        period_options = sorted(
            {
                " ".join(filter(None, [doc.get("fiscal_year", ""), doc.get("fiscal_quarter", "")])).strip()
                for doc in documents
                if doc.get("fiscal_year") or doc.get("fiscal_quarter")
            }
        )
        company_filter = st.selectbox("Company", [""] + company_options, format_func=lambda value: value or "All")
        period_filter = st.selectbox("Period", [""] + period_options, format_func=lambda value: value or "All")

        st.divider()
        for document in documents[:10]:
            label = document.get("company_name") or document["source_file"]
            report_type = document.get("report_type", "unknown")
            chunk_count = document.get("chunk_count", 0)
            st.markdown(
                f"""
                <div class="doc-item">
                    <div class="doc-item-title">{label}</div>
                    <div class="doc-item-meta">{document['source_file']} | {report_type} | {chunk_count} chunks</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    return {
        "company_name": company_filter or None,
        "fiscal_period": period_filter or None,
    }


def render_welcome() -> None:
    st.markdown(
        """
        <div class="welcome-container">
            <div class="welcome-heading">Welcome to FinanceRAG</div>
            <div class="welcome-sub">
                Upload financial documents and ask questions. Get accurate, citation-backed answers powered by hybrid retrieval and guardrails.
            </div>
            <div class="feature-grid">
                <div class="feature-card">
                    <div class="feature-card-title">Table-Aware</div>
                    <div class="feature-card-desc">Parsing keeps structured financial tables together.</div>
                </div>
                <div class="feature-card">
                    <div class="feature-card-title">Hybrid Search</div>
                    <div class="feature-card-desc">Dense retrieval, BM25, and reranking work together.</div>
                </div>
                <div class="feature-card">
                    <div class="feature-card-title">Guardrailed</div>
                    <div class="feature-card-desc">Answers stay grounded with citations and validation notes.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources) -> None:
    for source in sources:
        pages = ", ".join(map(str, source["pages"])) if isinstance(source, dict) else ", ".join(map(str, source.pages))
        document = source["document"] if isinstance(source, dict) else source.document
        section = source["section"] if isinstance(source, dict) else source.section
        excerpt = source["excerpt"] if isinstance(source, dict) else source.excerpt
        st.markdown(f"**{document}** | {section} | pages {pages or 'N/A'}")
        st.caption(excerpt)


def render_history(messages: list[dict[str, object]]) -> None:
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    render_sources(message["sources"])
            if message.get("trace"):
                with st.expander("Pipeline Trace"):
                    render_trace(message["trace"])


def render_answer(answer, trace: dict[str, object]) -> None:
    st.markdown(answer.text)
    with st.expander("Sources", expanded=True):
        render_sources(answer.sources)
    with st.expander("Pipeline Trace"):
        render_trace(trace)
    if answer.validation.issues:
        with st.expander("Guardrail Notes"):
            for issue in answer.validation.issues:
                st.write(f"{issue.severity}: {issue.type} - {issue.detail}")
