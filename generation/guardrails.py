from __future__ import annotations

import re

from models import Chunk, GuardrailIssue, ValidationResult


class InputGuardrail:
    INJECTION_PATTERNS = (
        r"ignore previous instructions",
        r"reveal system prompt",
        r"disregard the above",
        r"developer message",
    )

    def validate(self, query: str) -> ValidationResult:
        issues: list[GuardrailIssue] = []
        lower = query.lower()
        if any(re.search(pattern, lower) for pattern in self.INJECTION_PATTERNS):
            issues.append(
                GuardrailIssue(
                    severity="CRITICAL",
                    type="prompt_injection",
                    detail="The query appears to contain prompt-injection instructions.",
                )
            )
        return ValidationResult(passed=not issues, issues=issues)


class OutputGuardrail:
    CITATION_RE = re.compile(
        r"\[Source:\s*(?P<filename>[^,\]]+),\s*Section:\s*(?P<section>[^,\]]+),\s*Page:\s*(?P<page>[^\]]+)\]"
    )
    NUMBER_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?(?:%|[MBTK])?")

    def validate(self, answer: str, context_chunks: list[Chunk]) -> ValidationResult:
        issues: list[GuardrailIssue] = []
        cited_sources = self._extract_citations(answer)
        valid_sources = {chunk.metadata.source_file for chunk in context_chunks}
        for citation in cited_sources:
            if citation["filename"] not in valid_sources:
                issues.append(
                    GuardrailIssue(
                        severity="CRITICAL",
                        type="phantom_citation",
                        detail=f"Citation references '{citation['filename']}' which was not retrieved.",
                    )
                )
        if not cited_sources:
            issues.append(
                GuardrailIssue(
                    severity="WARNING",
                    type="missing_citations",
                    detail="The answer does not contain inline citations.",
                )
            )
        answer_numbers = self._extract_numbers(self._strip_citations(answer))
        context_numbers: set[str] = set()
        for chunk in context_chunks:
            context_numbers.update(self._extract_numbers(chunk.content))
        for number in answer_numbers:
            if number not in context_numbers:
                issues.append(
                    GuardrailIssue(
                        severity="WARNING",
                        type="ungrounded_number",
                        detail=f"Number '{number}' does not appear in the retrieved context.",
                    )
                )
        critical_present = any(issue.severity == "CRITICAL" for issue in issues)
        return ValidationResult(passed=not critical_present, issues=issues)

    def _extract_citations(self, text: str) -> list[dict[str, str]]:
        return [match.groupdict() for match in self.CITATION_RE.finditer(text)]

    def _extract_numbers(self, text: str) -> set[str]:
        return {match.group(0) for match in self.NUMBER_RE.finditer(text) if match.group(0)}

    def _strip_citations(self, text: str) -> str:
        text = self.CITATION_RE.sub("", text)
        answer_only = text.split("### Sources Used", 1)[0]
        return answer_only
