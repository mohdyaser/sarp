from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WorkerDecision:
    chunk_id: str
    word_start: int
    word_end: int
    decision: str
    reason: str
    evidence_spans: list[str] = field(default_factory=list)
    confidence: float | None = None
    latency_ms: int = 0
    error: str | None = None
    raw_output: str | None = None

    def selected(self, include_maybe: bool) -> bool:
        if include_maybe:
            return self.decision != "irrelevant"
        return self.decision == "relevant"
