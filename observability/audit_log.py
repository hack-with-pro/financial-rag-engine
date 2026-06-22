from __future__ import annotations

from config import get_settings
from models import Answer
from utils.helpers import append_jsonl, utc_now_iso


class AuditLogger:
    def __init__(self) -> None:
        self.settings = get_settings()

    def log_query(self, query: str, answer: Answer, filters: dict | None = None) -> None:
        append_jsonl(
            self.settings.audit_log_path,
            {
                "timestamp": utc_now_iso(),
                "query": query,
                "filters": filters or {},
                "answer": answer.to_dict(),
            },
        )

