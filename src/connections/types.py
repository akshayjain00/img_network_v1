from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

SCHEMA_VERSION = "1.0"
ConnType = Literal["bridge", "theme_cluster", "recurring_object"]


class MetaRecord(TypedDict):
    image_id: str
    relative_path: str
    captured_at: str | None  # ISO-8601 date, or None when no EXIF/mtime date


@dataclass
class ConnectionParams:
    seed: int = 7
    top_k: int = 15
    bridge_low: float = 0.55
    near_dup: float = 0.97
    near_dup_window_days: int = 1


@dataclass(frozen=True)
class Metrics:
    coherence: float
    surprise: float
    n_folders: int
    captured_at_span_days: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "coherence": self.coherence,
            "surprise": self.surprise,
            "n_folders": self.n_folders,
            "captured_at_span_days": self.captured_at_span_days,
        }


@dataclass(frozen=True)
class Evidence:
    rationale: str
    metrics: Metrics

    def to_dict(self) -> dict[str, Any]:
        return {"rationale": self.rationale, "metrics": self.metrics.to_dict()}


@dataclass(frozen=True)
class Connection:
    id: str
    type: ConnType
    label: str
    member_image_ids: list[str]
    representative_image_ids: list[str]
    score: float
    evidence: Evidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "member_image_ids": list(self.member_image_ids),
            "representative_image_ids": list(self.representative_image_ids),
            "score": self.score,
            "evidence": self.evidence.to_dict(),
        }


@dataclass
class ConnectionsResult:
    connections: list[Connection] = field(default_factory=list)
    status: Literal["ok", "no_bridges"] = (
        "ok"  # A0; 'degenerate' (clustering) is an A1 flag — spec §5.1
    )
    diagnostics: dict[str, Any] = field(default_factory=dict)
