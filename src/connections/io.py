from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .types import SCHEMA_VERSION, ConnectionParams, ConnectionsResult, MetaRecord


def load_aligned(data_dir: Path) -> tuple[np.ndarray, list[MetaRecord]]:
    embeddings = np.load(data_dir / "embeddings.npy")
    index = json.loads((data_dir / "embedding_index.json").read_text())
    metadata: list[MetaRecord] = []
    rows_aligned = []
    for line_no, line in enumerate((data_dir / "metadata.jsonl").read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "image_id" not in row:
            raise ValueError(f"metadata.jsonl line {line_no}: row missing 'image_id': {row!r}")
        iid = row["image_id"]
        if iid not in index:
            raise ValueError(
                f"image_id {iid!r} from metadata.jsonl is missing from embedding_index.json"
            )
        emb_idx = index[iid]
        if not isinstance(emb_idx, int) or emb_idx < 0 or emb_idx >= len(embeddings):
            raise ValueError(
                f"embedding_index[{iid!r}] = {emb_idx} is out of range for "
                f"embeddings of length {len(embeddings)}"
            )
        metadata.append(
            MetaRecord(
                image_id=iid,
                relative_path=row.get("relative_path", ""),
                captured_at=row.get("captured_at"),
            )
        )
        rows_aligned.append(embeddings[emb_idx])
    return np.asarray(rows_aligned, dtype=np.float32), metadata


def write_connections_json(
    result: ConnectionsResult, out_path: Path, *, params: ConnectionParams, generated_at: str
) -> None:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "status": result.status,
        "params": {
            "seed": params.seed,
            "top_k": params.top_k,
            "bridge_low": params.bridge_low,
            "near_dup": params.near_dup,
        },
        "connections": [c.to_dict() for c in result.connections],
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
