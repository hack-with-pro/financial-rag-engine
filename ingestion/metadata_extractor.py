from __future__ import annotations

import json
import re

from config import get_settings
from models import ExtractedMetadata
from utils.text_processing import normalize_whitespace

try:  # pragma: no cover - optional dependency
    from google import genai
except ImportError:  # pragma: no cover - optional dependency
    genai = None


class MetadataExtractor:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        if genai is not None and self.settings.google_api_key:
            try:
                self.client = genai.Client(api_key=self.settings.google_api_key)
            except Exception:
                self.client = None

    def extract(self, markdown: str, source_file: str = "") -> ExtractedMetadata:
        remote = self._extract_with_model(markdown)
        if remote is not None:
            return remote
        return self._extract_heuristically(markdown, source_file)

    def _extract_with_model(self, markdown: str) -> ExtractedMetadata | None:
        if not self.client or not self.settings.use_remote_generation:
            return None
        preview = markdown[:4000]
        prompt = f"""
        Extract structured metadata from this financial document preview.
        Return valid JSON only with keys:
        company_name, ticker_symbol, fiscal_year, fiscal_quarter, report_type, filing_date, currency.

        Document preview:
        {preview}
        """
        try:
            response = self.client.models.generate_content(
                model=self.settings.llm_model,
                contents=prompt,
            )
            payload = json.loads((getattr(response, "text", "") or "").strip())
            return ExtractedMetadata(**payload)
        except Exception:
            return None

    def _extract_heuristically(self, markdown: str, source_file: str) -> ExtractedMetadata:
        preview = markdown[:6000]
        header_candidates = [
            normalize_whitespace(line.replace("#", "").strip())
            for line in preview.splitlines()
            if line.strip().startswith("#")
        ]
        company_name = header_candidates[0] if header_candidates else self._name_from_file(source_file)
        ticker_match = re.search(r"(?:NASDAQ|NYSE|Ticker)[:\s\-]*([A-Z]{1,5})", preview, re.IGNORECASE)
        fy_match = re.search(r"\b(FY\s?20\d{2})\b", preview, re.IGNORECASE)
        quarter_match = re.search(r"\b(Q[1-4])\b", preview, re.IGNORECASE)
        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", preview)
        currency_match = re.search(r"\b(USD|EUR|GBP|INR|JPY)\b", preview)
        report_type = "unknown"
        corpus = f"{source_file}\n{preview}".lower()
        for candidate in ("10-k", "10-q", "annual_report", "earnings_call", "annual report", "quarterly report"):
            if candidate in corpus:
                report_type = candidate.replace(" ", "_")
                break
        return ExtractedMetadata(
            company_name=company_name,
            ticker_symbol=ticker_match.group(1).upper() if ticker_match else "",
            fiscal_year=(fy_match.group(1).upper().replace(" ", "") if fy_match else ""),
            fiscal_quarter=(quarter_match.group(1).upper() if quarter_match else ""),
            report_type=report_type,
            filing_date=(date_match.group(1) if date_match else ""),
            currency=(currency_match.group(1).upper() if currency_match else ""),
        )

    def _name_from_file(self, source_file: str) -> str:
        cleaned = re.sub(r"[_\-]+", " ", source_file or "").rsplit(".", 1)[0].strip()
        return cleaned.title() if cleaned else "Unknown Company"

