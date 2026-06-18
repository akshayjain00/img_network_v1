from __future__ import annotations
from pathlib import PurePosixPath
import numpy as np
from .types import ConnectionParams, MetaRecord

def l2_normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (emb / norms).astype(np.float32)

def folder_of(relative_path: str) -> str:
    return PurePosixPath(relative_path).parent.as_posix()

def bridge_pairs(emb_norm, metadata, params: ConnectionParams):
    sims = emb_norm @ emb_norm.T
    folders = [folder_of(m["relative_path"]) for m in metadata]
    out: list[tuple[int, int, float]] = []
    n = len(metadata)
    for i in range(n):
        for j in range(i + 1, n):
            if folders[i] == folders[j]:
                continue  # bridges are cross-folder; same-folder handled by suppression
            c = float(sims[i, j])
            if params.bridge_low <= c < params.near_dup:
                out.append((i, j, c))
    return out
