from __future__ import annotations

from config import get_settings
from generation.guardrails import OutputGuardrail
from generation.prompts import CONTEXT_TEMPLATE, SYSTEM_PROMPT
from models import Answer, Chunk, SourceReference, ValidationResult
from utils.helpers import compact_excerpt
from utils.text_processing import financial_tokenize, sentence_split

try:  # pragma: no cover - optional dependency
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - optional dependency
    genai = None
    types = None


class Generator:
    def __init__(self, output_guardrail: OutputGuardrail | None = None) -> None:
        self.settings = get_settings()
        self.output_guardrail = output_guardrail or OutputGuardrail()
        self.client = None
        if genai is not None and self.settings.google_api_key and self.settings.use_remote_generation:
            try:
                self.client = genai.Client(api_key=self.settings.google_api_key)
            except Exception:
                self.client = None

    def generate(self, query: str, context_chunks: list[Chunk], trace_id: str) -> Answer:
        response_text = self._remote_generate(query, context_chunks)
        if not response_text:
            response_text = self._local_generate(query, context_chunks)
        validation = self.output_guardrail.validate(response_text, context_chunks)
        confidence = self._infer_confidence(validation, len(context_chunks))
        return Answer(
            text=response_text,
            sources=self._build_sources(context_chunks),
            confidence=confidence,
            trace_id=trace_id,
            validation=validation,
            retrieved_chunks=context_chunks,
        )

    def _remote_generate(self, query: str, context_chunks: list[Chunk]) -> str:
        if self.client is None or not context_chunks:
            return ""
        context_blocks = self._format_context_blocks(context_chunks)
        prompt = CONTEXT_TEMPLATE.format(context_blocks=context_blocks, query=query)
        try:
            config = None
            if types is not None:
                config = types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    top_p=0.95,
                    max_output_tokens=2048,
                )
            response = self.client.models.generate_content(
                model=self.settings.llm_model,
                contents=prompt,
                config=config,
            )
            return (getattr(response, "text", "") or "").strip()
        except Exception:
            return ""

    def _local_generate(self, query: str, context_chunks: list[Chunk]) -> str:
        if not context_chunks:
            return (
                "### Answer\n"
                "The provided documents do not contain sufficient information to answer this question.\n\n"
                "### Sources Used\n"
                "| # | Document | Section | Page(s) |\n"
                "|---|----------|---------|---------|\n"
                "| 1 | N/A | N/A | N/A |\n\n"
                "### Confidence Assessment\n"
                "- Level: LOW\n"
                "- Reasoning: No relevant chunks were retrieved."
            )
        query_tokens = set(financial_tokenize(query))
        evidence: list[tuple[int, str]] = []
        for chunk in context_chunks:
            candidate = self._best_local_snippet(chunk, query_tokens)
            if not candidate:
                continue
            score = len(query_tokens & set(financial_tokenize(candidate)))
            if score == 0:
                continue
            evidence.append((score, f"- {compact_excerpt(candidate)} {self._inline_citation(chunk)}"))
        snippets = [item[1] for item in sorted(evidence, key=lambda entry: entry[0], reverse=True)[:3]]
        if not snippets:
            snippets = [f"- {compact_excerpt(context_chunks[0].content)} {self._inline_citation(context_chunks[0])}"]
        sources_table = self._sources_table(context_chunks)
        return (
            "### Answer\n"
            + "\n".join(snippets)
            + "\n\n### Sources Used\n"
            + sources_table
            + "\n\n### Confidence Assessment\n"
            + "- Level: MEDIUM\n- Reasoning: The answer is extractive and grounded in the top retrieved chunks."
        )

    def _format_context_blocks(self, chunks: list[Chunk]) -> str:
        blocks: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            section = " > ".join(chunk.metadata.section_hierarchy or ["Unsectioned"])
            pages = ", ".join(str(page) for page in (chunk.metadata.page_numbers or ["N/A"]))
            blocks.append(
                f"[{index}] File: {chunk.metadata.source_file}\n"
                f"Section: {section}\n"
                f"Pages: {pages}\n"
                f"Content:\n{chunk.content}"
            )
        return "\n\n---\n\n".join(blocks)

    def _best_local_snippet(self, chunk: Chunk, query_tokens: set[str]) -> str:
        candidates = []
        for raw_line in chunk.content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("<!--"):
                continue
            if line.startswith("#"):
                continue
            if line.startswith("|") and len(query_tokens & set(financial_tokenize(line))) == 0:
                continue
            candidates.append(line)
        if not candidates:
            candidates = sentence_split(chunk.content) or [chunk.content]
        return max(candidates, key=lambda text: len(query_tokens & set(financial_tokenize(text))))

    def _inline_citation(self, chunk: Chunk) -> str:
        section = " > ".join(chunk.metadata.section_hierarchy or ["Unsectioned"])
        page = ", ".join(str(page) for page in (chunk.metadata.page_numbers or ["N/A"]))
        return f"[Source: {chunk.metadata.source_file}, Section: {section}, Page: {page}]"

    def _sources_table(self, chunks: list[Chunk]) -> str:
        rows = ["| # | Document | Section | Page(s) |", "|---|----------|---------|---------|"]
        seen: set[tuple[str, str, str]] = set()
        counter = 1
        for chunk in chunks:
            section = " > ".join(chunk.metadata.section_hierarchy or ["Unsectioned"])
            pages = ", ".join(str(page) for page in (chunk.metadata.page_numbers or ["N/A"]))
            key = (chunk.metadata.source_file, section, pages)
            if key in seen:
                continue
            seen.add(key)
            rows.append(f"| {counter} | {key[0]} | {key[1]} | {key[2]} |")
            counter += 1
        return "\n".join(rows)

    def _build_sources(self, chunks: list[Chunk]) -> list[SourceReference]:
        references: list[SourceReference] = []
        seen: set[tuple[str, str, tuple[int, ...]]] = set()
        for chunk in chunks:
            section = " > ".join(chunk.metadata.section_hierarchy or ["Unsectioned"])
            page_tuple = tuple(chunk.metadata.page_numbers)
            key = (chunk.metadata.source_file, section, page_tuple)
            if key in seen:
                continue
            seen.add(key)
            references.append(
                SourceReference(
                    document=chunk.metadata.source_file,
                    section=section,
                    pages=list(page_tuple),
                    excerpt=compact_excerpt(chunk.content),
                )
            )
        return references

    def _infer_confidence(self, validation: ValidationResult, chunk_count: int) -> str:
        critical = any(issue.severity == "CRITICAL" for issue in validation.issues)
        warnings = any(issue.severity == "WARNING" for issue in validation.issues)
        if critical or chunk_count == 0:
            return "LOW"
        if warnings or chunk_count < 2:
            return "MEDIUM"
        return "HIGH"
