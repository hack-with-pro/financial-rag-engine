from __future__ import annotations

import json
from pathlib import Path

from config import get_settings
from engine import FinancialRAGEngine
from utils.helpers import write_json
from utils.text_processing import financial_tokenize


class RAGEvaluator:
    def __init__(self, engine: FinancialRAGEngine | None = None) -> None:
        self.settings = get_settings()
        self.engine = engine or FinancialRAGEngine()

    def evaluate(self, queries_path: str | Path | None = None) -> dict[str, object]:
        path = Path(queries_path or Path(__file__).with_name("test_queries.json"))
        test_queries = json.loads(path.read_text(encoding="utf-8"))
        results: list[dict[str, object]] = []
        exact_scores: list[float] = []
        partial_scores: list[float] = []
        retrieval_scores: list[float] = []
        citation_presence_scores: list[float] = []
        citation_validity_scores: list[float] = []
        groundedness_scores: list[float] = []
        for item in test_queries:
            payload = self.engine.query(item["query"])
            answer = payload["answer"]

            exact_match, partial_match = self._score_answer_match(
                expected_answer=item.get("expected_answer", ""),
                actual_text=answer.text,
            )
            retrieval_hit = self._score_retrieval_hit(item, answer)
            citation_presence = 1.0 if answer.sources else 0.0
            citation_validity = self._score_citation_validity(item, answer)
            groundedness = 1.0 if answer.validation.passed else 0.0

            exact_scores.append(exact_match)
            partial_scores.append(partial_match)
            retrieval_scores.append(retrieval_hit)
            citation_presence_scores.append(citation_presence)
            citation_validity_scores.append(citation_validity)
            groundedness_scores.append(groundedness)

            results.append(
                {
                    "query": item["query"],
                    "exact_match": exact_match,
                    "partial_match": partial_match,
                    "retrieval_hit": retrieval_hit,
                    "citation_presence": citation_presence,
                    "citation_validity": citation_validity,
                    "groundedness": groundedness,
                    "confidence": answer.confidence,
                    "validation_passed": answer.validation.passed,
                }
            )
        report = {
            "summary": {
                "queries_evaluated": len(results),
                "exact_match": self._average(exact_scores),
                "partial_match": self._average(partial_scores),
                "retrieval_hit_rate": self._average(retrieval_scores),
                "citation_presence_rate": self._average(citation_presence_scores),
                "citation_validity_rate": self._average(citation_validity_scores),
                "groundedness_rate": self._average(groundedness_scores),
            },
            "results": results,
        }
        write_json(self.settings.evaluation_report_path, report)
        return report

    def _score_answer_match(self, expected_answer: str, actual_text: str) -> tuple[float, float]:
        expected = expected_answer.strip().lower()
        actual = actual_text.strip().lower()
        if not expected:
            return 0.0, 0.0
        if expected in actual:
            return 1.0, 1.0
        expected_tokens = set(financial_tokenize(expected))
        actual_tokens = set(financial_tokenize(actual))
        if not expected_tokens:
            return 0.0, 0.0
        overlap = len(expected_tokens & actual_tokens) / len(expected_tokens)
        return 0.0, round(overlap, 3)

    def _score_retrieval_hit(self, item: dict[str, object], answer) -> float:
        expected_sources = set(item.get("expected_sources", []))
        expected_sections = set(item.get("expected_sections", []))
        retrieved_sources = {chunk.metadata.source_file for chunk in answer.retrieved_chunks}
        retrieved_sections = {
            " > ".join(chunk.metadata.section_hierarchy or ["Unsectioned"])
            for chunk in answer.retrieved_chunks
        }
        source_hit = not expected_sources or bool(expected_sources & retrieved_sources)
        section_hit = not expected_sections or bool(expected_sections & retrieved_sections)
        return 1.0 if source_hit and section_hit else 0.0

    def _score_citation_validity(self, item: dict[str, object], answer) -> float:
        expected_sources = set(item.get("expected_sources", []))
        actual_sources = {source.document for source in answer.sources}
        if not answer.sources:
            return 0.0
        if not expected_sources:
            return 1.0
        return 1.0 if expected_sources & actual_sources else 0.0

    def _average(self, scores: list[float]) -> float:
        return round(sum(scores) / max(len(scores), 1), 3)


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    report = evaluator.evaluate()
    print(json.dumps(report, indent=2))
