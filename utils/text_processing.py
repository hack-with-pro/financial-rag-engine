from __future__ import annotations

import math
import re
from collections import OrderedDict
from typing import Iterable


PAGE_COMMENT_RE = re.compile(r"<!--\s*PAGE:\s*(\d+)\s*-->")
HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")
TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
TOKEN_RE = re.compile(
    r"\$?[A-Z]{1,5}(?:\.[A-Z])?|\$?\d+(?:,\d{3})*(?:\.\d+)?(?:%|[MBTK])?|"
    r"\d{4}-\d{2}-\d{2}|[A-Za-z][A-Za-z0-9&\-/]+"
)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def count_tokens_approx(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def extract_page_numbers(text: str) -> list[int]:
    pages: list[int] = []
    for match in PAGE_COMMENT_RE.finditer(text):
        page = int(match.group(1))
        if page not in pages:
            pages.append(page)
    return pages


def header_level(line: str) -> tuple[int, str] | None:
    match = HEADER_RE.match(line.strip())
    if not match:
        return None
    return len(match.group(1)), normalize_whitespace(match.group(2))


def strip_markdown(text: str) -> str:
    text = re.sub(r"`{1,3}", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = text.replace("|", " ")
    return normalize_whitespace(text)


def financial_tokenize(text: str) -> list[str]:
    clean = strip_markdown(text)
    return [token.lower() for token in TOKEN_RE.findall(clean)]


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    return list(OrderedDict.fromkeys(item for item in items if item))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def looks_like_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.count("|") >= 2 and not stripped.startswith("<!--")


def looks_like_table_separator(line: str) -> bool:
    return bool(TABLE_SEPARATOR_RE.match(line.strip()))


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", normalize_whitespace(text))
    return [part for part in parts if part]
