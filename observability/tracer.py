from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class TraceEvent:
    name: str
    duration_ms: float
    metadata: dict


class PipelineTracer:
    def __init__(self) -> None:
        self.trace_id = str(uuid.uuid4())
        self.events: list[TraceEvent] = []

    @contextmanager
    def step(self, name: str, **metadata):
        started = time.perf_counter()
        event_metadata = dict(metadata)
        try:
            yield event_metadata
        finally:
            self.events.append(
                TraceEvent(
                    name=name,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                    metadata=event_metadata,
                )
            )

    def record(self, name: str, metadata: dict | None = None) -> None:
        self.events.append(TraceEvent(name=name, duration_ms=0.0, metadata=metadata or {}))

    def to_dict(self) -> dict[str, object]:
        return {
            "trace_id": self.trace_id,
            "events": [
                {"name": event.name, "duration_ms": event.duration_ms, "metadata": event.metadata}
                for event in self.events
            ],
        }

