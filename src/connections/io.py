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
    for line in (data_dir / "metadata.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = row["image_id"]
        metadata.append(
            MetaRecord(
                image_id=iid,
                relative_path=row.get("relative_path", ""),
                captured_at=row.get("captured_at"),
            )
        )
        rows_aligned.append(embeddings[index[iid]])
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
