from __future__ import annotations
from pathlib import PurePosixPath
import numpy as np

def l2_normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (emb / norms).astype(np.float32)

def folder_of(relative_path: str) -> str:
    return PurePosixPath(relative_path).parent.as_posix()
