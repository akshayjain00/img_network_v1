"""HDBSCAN context clusterer for A1 recurring-entity bridges (Task 2).

This is the context-clustering substrate: it groups CLIP embeddings into
"contexts" (clusters) so that later tasks can ask whether a recurring entity
bridges *different* contexts. CLIP vectors are stored RAW (un-normalized), so
every entry point L2-normalizes via :func:`engine.l2_normalize` first.

Heavy deps (scikit-learn, umap-learn) are lazily imported INSIDE the functions
so importing this module stays cheap and never pulls them in. ``umap-learn`` is
optional and only imported on the ``use_umap=True`` branch. torch is never
imported here.
"""

from __future__ import annotations

import numpy as np

from .engine import l2_normalize


def cluster_contexts(
    embeddings: np.ndarray,
    *,
    seed: int,
    use_umap: bool = False,
) -> np.ndarray:
    """Cluster raw embeddings into contexts; return an int label per row.

    Labels are integers, with ``-1`` denoting noise (HDBSCAN convention).

    Pipeline: L2-normalize -> optional dimensionality reduction
    (UMAP when ``use_umap=True``, else PCA-50 only if dim > 50) -> HDBSCAN with
    ``min_cluster_size=3, min_samples=1, cluster_selection_method='leaf',
    allow_single_cluster=False``.

    HDBSCAN is deterministic given its input. ``seed`` feeds UMAP's
    ``random_state`` and the PCA reducer's ``random_state`` so the real-data
    (dim > 50) path is byte-identical across runs.
    """
    from sklearn.cluster import HDBSCAN

    emb = l2_normalize(np.asarray(embeddings, dtype=np.float32))

    if use_umap:
        reduced = _reduce_umap(emb, seed=seed)
    elif emb.shape[1] > 50:
        reduced = _reduce_pca(emb, seed=seed)
    else:
        reduced = emb

    clusterer = HDBSCAN(
        min_cluster_size=3,
        min_samples=1,
        cluster_selection_method="leaf",
        allow_single_cluster=False,
    )
    labels: np.ndarray = clusterer.fit_predict(reduced)
    return labels.astype(int)


def _reduce_pca(emb: np.ndarray, *, seed: int) -> np.ndarray:
    """Deterministic PCA down to 50 components for high-dim (e.g. 512-d CLIP).

    ``n_components`` is clamped to ``min(50, n_samples, n_features)`` because
    PCA cannot extract more components than that; ``random_state=seed`` keeps
    the result byte-identical across runs.
    """
    from sklearn.decomposition import PCA

    n_samples, n_features = emb.shape
    n_components = min(50, n_samples, n_features)
    pca = PCA(n_components=n_components, random_state=seed)
    return pca.fit_transform(emb).astype(np.float32)


def _reduce_umap(emb: np.ndarray, *, seed: int) -> np.ndarray:
    """UMAP reduction; only reached on ``use_umap=True``.

    ``umap-learn`` is optional (commented out in requirements). Raise a clear
    error if it is not installed.
    """
    try:
        import umap
    except ImportError as exc:  # pragma: no cover - exercised only without umap
        raise ImportError(
            "use_umap=True requires the optional 'umap-learn' package, which is "
            "not installed. Install it (pip install umap-learn) or call "
            "cluster_contexts with use_umap=False."
        ) from exc

    reducer = umap.UMAP(
        n_components=5,
        metric="cosine",
        min_dist=0.0,
        random_state=seed,
    )
    return reducer.fit_transform(emb).astype(np.float32)


def cluster_centroids(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> dict[int, np.ndarray]:
    """L2-normalized centroid per cluster over its members only.

    Noise (``-1``) is excluded. Each centroid is the mean of its members'
    L2-normalized embeddings, itself re-normalized to unit norm.
    """
    emb = l2_normalize(np.asarray(embeddings, dtype=np.float32))
    labels = np.asarray(labels)
    centroids: dict[int, np.ndarray] = {}
    for label in np.unique(labels):
        cid = int(label)
        if cid == -1:
            continue
        members = emb[labels == label]
        mean = members.mean(axis=0, keepdims=True)
        centroids[cid] = l2_normalize(mean)[0]
    return centroids


def cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    """Member count per label, including the noise label ``-1`` if present."""
    labels = np.asarray(labels)
    values, counts = np.unique(labels, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def labels_to_image_cluster_map(
    image_ids: list[str],
    labels: np.ndarray,
) -> dict[str, int]:
    """Map ``image_id -> cluster_id`` by zipping load_aligned row order.

    The Task 2 -> Task 5 adapter: ``image_ids`` are in the same row order as the
    embeddings passed to :func:`cluster_contexts`. Noise rows keep ``-1``.
    """
    labels = np.asarray(labels)
    return {image_id: int(label) for image_id, label in zip(image_ids, labels)}
