import numpy as np

from src.connections.cluster import (
    cluster_centroids,
    cluster_contexts,
    cluster_sizes,
    labels_to_image_cluster_map,
)


def _three_blobs(seed=0):
    rng = np.random.RandomState(seed)
    centers = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5]], dtype=np.float32)
    return np.vstack([c + 0.05 * rng.randn(10, 3) for c in centers]).astype(np.float32)


def test_recovers_three_clusters_each_ge_three():
    labels = cluster_contexts(_three_blobs(), seed=7)
    real = {c: n for c, n in cluster_sizes(labels).items() if c != -1}
    assert len(real) >= 3 and all(n >= 3 for n in real.values())


def test_deterministic_noise_excluded_centroids_unit_norm():
    pts = _three_blobs()
    a, b = cluster_contexts(pts, seed=7), cluster_contexts(pts, seed=7)
    assert np.array_equal(a, b)
    cents = cluster_centroids(pts, a)
    assert -1 not in cents
    assert all(abs(np.linalg.norm(v) - 1.0) < 1e-5 for v in cents.values())


def test_labels_to_image_cluster_map_uses_row_order():
    labels = np.array([0, 0, -1, 1])
    m = labels_to_image_cluster_map(["i0", "i1", "i2", "i3"], labels)
    assert m == {"i0": 0, "i1": 0, "i2": -1, "i3": 1}
