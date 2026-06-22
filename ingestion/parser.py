from __future__ import annotations

import asyncio
from pathlib import Path

from config import get_settings
from models import ParsedDocument
from utils.helpers import sha256_text, slugify, utc_now_iso, write_json, write_text

try:  # pragma: no cover - optional dependency
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None

try:  # pragma: no cover - optional dependency
    from llama_cloud import AsyncLlamaCloud
except ImportError:  # pragma: no cover - optional dependency
    AsyncLlamaCloud = None


class DocumentParser:
    def __init__(self) -> None:
        self.settings = get_settings()

    def parse(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)
        if self._should_use_remote_parser(path):
            remote_result = self._run_async(self._parse_with_llama_cloud(path))
            if remote_result is not None:
                return remote_result
        return self._parse_locally(path)

    def _should_use_remote_parser(self, path: Path) -> bool:
        return (
            path.suffix.lower() == ".pdf"
            and self.settings.use_remote_parsing
            and bool(self.settings.llama_cloud_api_key)
            and AsyncLlamaCloud is not None
        )

    def _run_async(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    async def _parse_with_llama_cloud(self, path: Path) -> ParsedDocument | None:
        try:
            client = AsyncLlamaCloud(api_key=self.settings.llama_cloud_api_key)
            file_obj = await client.files.create(file=str(path), purpose="parse")
            result = await client.parsing.parse(
                file_id=file_obj.id,
                tier="agentic",
                expand=["markdown"],
                config={
                    "parsing_instruction": (
                        "This is a financial document. Preserve all tables exactly, "
                        "keep headers with the table, and include page numbers as "
                        "HTML comments in the markdown."
                    )
                },
            )
            markdown = getattr(result, "markdown", "") or ""
            page_count = int(getattr(result, "num_pages", 0) or 0)
            return self._persist_result(path, markdown, page_count, parser_mode="llama_cloud")
        except Exception:
            return None

    def _parse_locally(self, path: Path) -> ParsedDocument:
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            markdown = path.read_text(encoding="utf-8")
            return self._persist_result(path, markdown, page_count=1, parser_mode="local_text")
        if suffix == ".pdf":
            if PdfReader is None:
                raise RuntimeError(
                    "PDF parsing requires either a Llama Cloud API key or the `pypdf` package."
                )
            reader = PdfReader(str(path))
            pages: list[str] = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append(f"<!-- PAGE: {page_number} -->\n{text.strip()}\n")
            markdown = "\n\n".join(pages)
            return self._persist_result(path, markdown, page_count=len(reader.pages), parser_mode="local_pdf")
        raise ValueError(f"Unsupported file type: {path.suffix}")

    def _persist_result(
        self,
        path: Path,
        markdown: str,
        page_count: int,
        parser_mode: str,
    ) -> ParsedDocument:
        doc_key = f"{path.name}:{sha256_text(markdown)}"
        doc_id = sha256_text(doc_key)[:16]
        file_slug = slugify(path.stem)
        markdown_path = self.settings.processed_data_dir / f"{file_slug}_{doc_id}.md"
        manifest_path = self.settings.processed_data_dir / f"{file_slug}_{doc_id}.manifest.json"
        write_text(markdown_path, markdown)
        write_json(
            manifest_path,
            {
                "doc_id": doc_id,
                "source_file": path.name,
                "page_count": page_count,
                "parser_mode": parser_mode,
                "parse_timestamp": utc_now_iso(),
            },
        )
        return ParsedDocument(
            doc_id=doc_id,
            source_file=path.name,
            markdown=markdown,
            markdown_path=str(markdown_path),
            page_count=page_count,
            parse_timestamp=utc_now_iso(),
            manifest_path=str(manifest_path),
        )

