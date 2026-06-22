from __future__ import annotations

from dataclasses import dataclass

from config import get_settings
from models import Chunk, ChunkMetadata, ExtractedMetadata, ParsedDocument
from utils.helpers import sha256_text
from utils.text_processing import (
    count_tokens_approx,
    extract_page_numbers,
    header_level,
    looks_like_table_row,
    looks_like_table_separator,
    unique_preserve_order,
)


@dataclass
class _Block:
    kind: str
    content: str


class FinancialMarkdownChunker:
    def __init__(self) -> None:
        self.settings = get_settings()

    def chunk_document(
        self,
        parsed_document: ParsedDocument,
        metadata: ExtractedMetadata,
    ) -> list[Chunk]:
        sections = self._split_sections(parsed_document.markdown)
        chunks: list[Chunk] = []
        for hierarchy, section_text in sections:
            blocks = self._extract_blocks(section_text)
            chunks.extend(self._blocks_to_chunks(blocks, parsed_document, metadata, hierarchy))
        return chunks

    def _split_sections(self, markdown: str) -> list[tuple[list[str], str]]:
        lines = markdown.splitlines()
        sections: list[tuple[list[str], str]] = []
        current_hierarchy: list[str] = []
        current_lines: list[str] = []
        for line in lines:
            header = header_level(line)
            if header:
                if any(part.strip() for part in current_lines):
                    sections.append((current_hierarchy.copy(), "\n".join(current_lines).strip()))
                level, title = header
                current_hierarchy = current_hierarchy[: level - 1] + [title]
                current_lines = [line]
                continue
            current_lines.append(line)
        if any(part.strip() for part in current_lines):
            sections.append((current_hierarchy.copy(), "\n".join(current_lines).strip()))
        if not sections:
            sections.append(([], markdown))
        return sections

    def _extract_blocks(self, section_text: str) -> list[_Block]:
        lines = section_text.splitlines()
        blocks: list[_Block] = []
        prose_buffer: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            if self._is_table_start(lines, index):
                blocks.extend(self._flush_prose(prose_buffer))
                prose_buffer = []
                table_lines, index = self._consume_table(lines, index)
                blocks.append(_Block(kind="table", content="\n".join(table_lines).strip()))
                continue
            prose_buffer.append(line)
            index += 1
        blocks.extend(self._flush_prose(prose_buffer))
        return [block for block in blocks if block.content.strip()]

    def _is_table_start(self, lines: list[str], index: int) -> bool:
        if index + 1 >= len(lines):
            return False
        return looks_like_table_row(lines[index]) and looks_like_table_separator(lines[index + 1])

    def _consume_table(self, lines: list[str], start: int) -> tuple[list[str], int]:
        table_lines: list[str] = []
        index = start
        while index < len(lines):
            current = lines[index]
            if not current.strip():
                table_lines.append(current)
                index += 1
                while index < len(lines) and lines[index].strip().startswith(("*", "Note", "note", "(")):
                    table_lines.append(lines[index])
                    index += 1
                break
            if not looks_like_table_row(current) and table_lines:
                if current.strip().startswith(("*", "Note", "note", "(")):
                    table_lines.append(current)
                    index += 1
                    continue
                break
            table_lines.append(current)
            index += 1
        return table_lines, index

    def _flush_prose(self, prose_lines: list[str]) -> list[_Block]:
        text = "\n".join(prose_lines).strip()
        if not text:
            return []
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        return [_Block(kind="prose", content=paragraph) for paragraph in paragraphs]

    def _blocks_to_chunks(
        self,
        blocks: list[_Block],
        parsed_document: ParsedDocument,
        metadata: ExtractedMetadata,
        hierarchy: list[str],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_parts: list[str] = []
        current_kind = "prose"
        for block in blocks:
            block_chunks = (
                [block.content]
                if block.kind == "table"
                else self._split_large_prose(block.content)
            )
            for block_content in block_chunks:
                token_count = count_tokens_approx(block_content)
                if block.kind == "table":
                    if current_parts:
                        chunks.append(
                            self._build_chunk(
                                "\n\n".join(current_parts),
                                current_kind,
                                parsed_document,
                                metadata,
                                hierarchy,
                            )
                        )
                        current_parts = []
                    chunks.append(
                        self._build_chunk(block_content, "table", parsed_document, metadata, hierarchy)
                    )
                    continue
                projected = count_tokens_approx("\n\n".join(current_parts + [block_content]))
                if current_parts and projected > self.settings.soft_chunk_tokens:
                    chunks.append(
                        self._build_chunk(
                            "\n\n".join(current_parts),
                            current_kind,
                            parsed_document,
                            metadata,
                            hierarchy,
                        )
                    )
                    current_parts = [block_content]
                else:
                    current_parts.append(block_content)
                if token_count > self.settings.max_chunk_tokens:
                    chunks.append(
                        self._build_chunk(
                            "\n\n".join(current_parts),
                            current_kind,
                            parsed_document,
                            metadata,
                            hierarchy,
                        )
                    )
                    current_parts = []
        if current_parts:
            chunks.append(
                self._build_chunk("\n\n".join(current_parts), current_kind, parsed_document, metadata, hierarchy)
            )
        return chunks

    def _split_large_prose(self, text: str) -> list[str]:
        if count_tokens_approx(text) <= self.settings.max_chunk_tokens:
            return [text]
        sentences = text.split(". ")
        segments: list[str] = []
        current: list[str] = []
        for sentence in sentences:
            candidate = ". ".join(current + [sentence]).strip()
            if current and count_tokens_approx(candidate) > self.settings.soft_chunk_tokens:
                segments.append(". ".join(current).strip())
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            segments.append(". ".join(current).strip())
        return [segment for segment in segments if segment]

    def _build_chunk(
        self,
        content: str,
        chunk_type: str,
        parsed_document: ParsedDocument,
        metadata: ExtractedMetadata,
        hierarchy: list[str],
    ) -> Chunk:
        clean_content = content.strip()
        chunk_id = sha256_text(f"{parsed_document.doc_id}:{clean_content}")[:20]
        return Chunk(
            content=clean_content,
            metadata=ChunkMetadata(
                chunk_id=chunk_id,
                doc_id=parsed_document.doc_id,
                source_file=parsed_document.source_file,
                section_hierarchy=unique_preserve_order(hierarchy),
                page_numbers=extract_page_numbers(clean_content),
                chunk_type=chunk_type,
                parent_chunk_id=None,
                token_count=count_tokens_approx(clean_content),
                company_name=metadata.company_name,
                fiscal_period=metadata.fiscal_period,
            ),
        )
