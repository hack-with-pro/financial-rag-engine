from __future__ import annotations

import re

from config import get_settings
from generation.generator import Generator
from generation.guardrails import InputGuardrail
from models import Answer, Chunk, SearchResult, SubQuery, ValidationResult
from retrieval.hybrid_retriever import HybridRetriever


class QueryEngine:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: Generator,
        input_guardrail: InputGuardrail | None = None,
    ) -> None:
        self.settings = get_settings()
        self.retriever = retriever
        self.generator = generator
        self.input_guardrail = input_guardrail or InputGuardrail()

    def decompose(self, query: str) -> list[SubQuery]:
        lower = query.lower()
        tickers = re.findall(r"\b[A-Z]{2,5}\b", query)
        query_type = "factual"
        if any(term in lower for term in ("compare", "versus", "vs")):
            query_type = "comparative"
            if len(tickers) >= 2:
                return [
                    SubQuery(
                        text=f"{ticker} {query}",
                        query_type=query_type,
                        target_entity=ticker,
                        recommended_k=self.settings.retrieval_top_k,
                    )
                    for ticker in tickers[:2]
                ]
        if any(term in lower for term in ("trend", "history", "from", "through")):
            query_type = "temporal"
        elif any(term in lower for term in ("why", "drove", "driver", "impact")):
            query_type = "analytical"
        return [SubQuery(text=query, query_type=query_type, recommended_k=self.settings.retrieval_top_k)]

    def answer(self, query: str, filters: dict | None = None, tracer=None) -> Answer:
        input_validation = self.input_guardrail.validate(query)
        if tracer is not None:
            tracer.record("GUARDRAIL_INPUT", {"passed": input_validation.passed})
        if not input_validation.passed:
            return Answer(
                text=(
                    "### Answer\n"
                    "The request was rejected by the input guardrail because it appears to contain "
                    "instructions that conflict with the document QA policy.\n\n"
                    "### Sources Used\n"
                    "| # | Document | Section | Page(s) |\n"
                    "|---|----------|---------|---------|\n"
                    "| 1 | N/A | N/A | N/A |\n\n"
                    "### Confidence Assessment\n"
                    "- Level: LOW\n- Reasoning: The request was blocked before retrieval."
                ),
                sources=[],
                confidence="LOW",
                trace_id=(tracer.trace_id if tracer else "no-trace"),
                validation=input_validation,
                retrieved_chunks=[],
            )
        sub_queries = self.decompose(query)
        all_results: list[SearchResult] = []
        for sub_query in sub_queries:
            all_results.extend(
                self.retriever.retrieve(
                    sub_query.text,
                    top_k=sub_query.recommended_k,
                    filters=filters,
                    tracer=tracer,
                )
            )
        chunks = self._assemble_context(all_results)
        if tracer is not None:
            tracer.record("CONTEXT", {"chunks": len(chunks)})
        answer = self.generator.generate(query, chunks, trace_id=(tracer.trace_id if tracer else "no-trace"))
        answer.validation = self._merge_validation(answer.validation, input_validation)
        if tracer is not None:
            tracer.record(
                "GUARDRAIL_OUTPUT",
                {"passed": answer.validation.passed, "issues": len(answer.validation.issues)},
            )
        return answer

    def _assemble_context(self, results: list[SearchResult]) -> list[Chunk]:
        deduped: dict[str, Chunk] = {}
        for result in results:
            deduped.setdefault(result.chunk_id, result.chunk)
        return list(deduped.values())[: self.settings.retrieval_top_k]

    def _merge_validation(
        self,
        output_validation: ValidationResult,
        input_validation: ValidationResult,
    ) -> ValidationResult:
        issues = input_validation.issues + output_validation.issues
        return ValidationResult(
            passed=input_validation.passed and output_validation.passed,
            issues=issues,
        )
