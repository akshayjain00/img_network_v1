from __future__ import annotations

from pathlib import Path

import numpy as np

from src.extract_clip import embed_text, load_clip
from src.io_utils import ensure_dirs, load_json, load_numpy, retry_with_backoff, setup_logging
from src.schemas import SearchResult
from src.state import load_state


def _resolve_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def search_images(
    query: str,
    k: int,
    config: dict,
    project_root: Path,
) -> list[SearchResult]:
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    logger = setup_logging(data_dir / "pipeline.log")

    state = load_state(data_dir / "processed.json")
    embedding_index = load_json(data_dir / "embedding_index.json", {})
    embeddings = load_numpy(data_dir / "embeddings.npy")

    if embeddings.size == 0:
        return []

    candidate_ids: list[str] = []
    candidate_vectors: list[np.ndarray] = []

    for image_id, record in state.get("images", {}).items():
        if record.get("status") != "complete" or record.get("deleted"):
            continue
        idx = embedding_index.get(image_id)
        if not isinstance(idx, int) or idx < 0 or idx >= len(embeddings):
            continue
        candidate_ids.append(image_id)
        candidate_vectors.append(embeddings[idx])

    if not candidate_vectors:
        return []

    matrix = np.vstack(candidate_vectors).astype(np.float64)

    device = _resolve_device()
    logger.info("Running search query with CLIP on device=%s", device)
    clip_context = retry_with_backoff(lambda: load_clip(config["models"]["clip"], device), logger)
    query_vec = embed_text(clip_context, query).astype(np.float64)

    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return []
    query_norm = query_vec / q_norm

    m_norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    m_norm = np.where(m_norm == 0, 1e-12, m_norm)
    matrix_norm = matrix / m_norm
    matrix_norm = np.nan_to_num(matrix_norm, nan=0.0, posinf=0.0, neginf=0.0)

    scores = np.einsum("ij,j->i", matrix_norm, query_norm, optimize=True)
    top_count = min(max(1, k), len(candidate_ids))
    order = np.argsort(-scores)[:top_count]

    results: list[SearchResult] = []
    for idx in order:
        image_id = candidate_ids[int(idx)]
        record = state["images"][image_id]
        results.append(
            SearchResult(
                image_id=image_id,
                score=float(scores[int(idx)]),
                filename=record.get("filename", image_id),
                relative_path=record.get("relative_path", ""),
            )
        )

    return results
