from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class ImageFile:
    path: Path
    relative_path: str
    filename: str
    hash_sha256: str
    image_id: str


@dataclass
class DiffResult:
    new: list[ImageFile] = field(default_factory=list)
    changed: list[ImageFile] = field(default_factory=list)
    unchanged: list[ImageFile] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)
    changed_previous_ids: dict[str, str] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return {
            "new": len(self.new),
            "changed": len(self.changed),
            "deleted": len(self.deleted_ids),
            "unchanged": len(self.unchanged),
        }


@dataclass(frozen=True)
class Detection:
    object_id: str
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    bbox_center_xy: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "class": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": self.bbox_xyxy,
            "bbox_center_xy": self.bbox_center_xy,
        }


@dataclass(frozen=True)
class SearchResult:
    image_id: str
    score: float
    filename: str
    relative_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "score": self.score,
            "filename": self.filename,
            "relative_path": self.relative_path,
        }


@dataclass
class ExtractionSummary:
    scanned: int = 0
    new: int = 0
    changed: int = 0
    deleted: int = 0
    unchanged: int = 0
    processed_success: int = 0
    processed_failed: int = 0
    skipped_unchanged: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "scanned": self.scanned,
            "new": self.new,
            "changed": self.changed,
            "deleted": self.deleted,
            "unchanged": self.unchanged,
            "processed_success": self.processed_success,
            "processed_failed": self.processed_failed,
            "skipped_unchanged": self.skipped_unchanged,
        }
