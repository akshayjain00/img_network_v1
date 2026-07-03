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


def _three_blobs_highdim(seed=0):
    """3 separable blobs in 512-d (CLIP-sized) -> exercises the REAL PCA path.

    Shape is (90, 512): 30 points per blob, each blob centered on a distinct
    axis. After l2_normalize, cluster_contexts sends this through _reduce_pca
    (dim > 50) with n_components=min(50, 90, 512)=50. With max(shape)=512 > 500
    and 50 < 0.8*90=72, sklearn 1.5.x's svd_solver='auto' selects the
    *randomized* SVD solver (confirmed by inspecting PCA._fit_svd_solver ==
    'randomized' on this exact fixture), so the test genuinely guards the
    random_state wiring: dropping random_state makes randomized SVD reseed from
    the advancing global numpy RNG and the labels differ run-to-run (verified:
    20 calls without random_state produced 20 distinct label arrays).
    """
    rng = np.random.RandomState(seed)
    dim = 512
    centers = np.zeros((3, dim), dtype=np.float32)
    centers[0, 0] = 8.0
    centers[1, 1] = 8.0
    centers[2, 2] = 8.0
    return np.vstack([c + 0.1 * rng.randn(30, dim) for c in centers]).astype(np.float32)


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


def test_highdim_pca_path_is_deterministic():
    # The 512-d (dim > 50) production path routes through _reduce_pca, whose
    # randomized SVD solver is only reproducible because of random_state=seed.
    # Two runs must be byte-identical; a regression that drops random_state from
    # the PCA call would make these labels flip run-to-run and fail this assert.
    emb = _three_blobs_highdim()
    assert emb.shape == (90, 512)  # dim > 50 -> real PCA path; max(shape) > 500 -> randomized
    a = cluster_contexts(emb, seed=7)
    b = cluster_contexts(emb, seed=7)
    assert np.array_equal(a, b)


def test_labels_to_image_cluster_map_uses_row_order():
    labels = np.array([0, 0, -1, 1])
    m = labels_to_image_cluster_map(["i0", "i1", "i2", "i3"], labels)
    assert m == {"i0": 0, "i1": 0, "i2": -1, "i3": 1}
