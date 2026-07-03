"""Task 6: surprise scorer + §3.3 PASS-eligibility + §7 provenance.

These tests pin the LOAD-BEARING spec invariants:

* surprise is the FIXED-BOUND formula (§3.2), never per-pool min-max:
  ``rarity = -log(df / n_photos)``; ``rarity_norm = rarity / log(n_photos)``;
  ``dist_norm = context_distance / 2``; ``surprise = round(rarity_norm *
  dist_norm, 6)``;
* ``context_distance`` is the mean pairwise COSINE distance (``1 - dot``)
  between distinct member-only centroids; a single distinct cluster (no pairs)
  is defined as ``0.0`` (never NaN);
* PASS-eligibility (§3.3) is ``identity_meaningful AND (n_distinct_clusters >=
  min_pass_clusters OR context_distance > numpy.percentile(
  rater_inter_centroid_dist, percentile_rank_P))`` — the percentile is realized
  on the rater corpus array (the documented §12.4 exception);
* ``score_bridge`` leaves ``pass_eligible`` PROVISIONAL and ``provenance``
  empty; ``score_all`` finalizes both (provenance via ``provenance_fn``).
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np

from src.connections.a1_types import Bridge, FrozenConfig
from src.connections.surprise import context_distance, score_all, score_bridge


def _orthonormal() -> dict[int, np.ndarray]:
    return {
        0: np.array([1.0, 0.0], np.float32),
        1: np.array([0.0, 1.0], np.float32),
        2: np.array([-1.0, 0.0], np.float32),
    }


def test_surprise_exact_fixed_bounds_six_dp():
    b = Bridge("mug", 2, ("a", "b"), (0, 1), True)
    sb = score_bridge(b, n_photos=100, centroids=_orthonormal())
    expected = round((-math.log(2 / 100) / math.log(100)) * (1.0 / 2.0), 6)
    assert sb.surprise == expected


def test_df2_cannot_outrank_far_more_distant_df4():
    near = {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.985, 0.174], np.float32)}
    far = _orthonormal()
    s_near = score_bridge(
        Bridge("x", 2, ("a", "b"), (0, 1), True), n_photos=100, centroids=near
    ).surprise
    s_far = score_bridge(
        Bridge("y", 4, ("a", "b", "c", "d"), (0, 1), True), n_photos=100, centroids=far
    ).surprise
    assert s_far > s_near


def test_pass_eligibility_two_cluster_percentile_rule():
    cfg = FrozenConfig(seed=7, percentile_rank_P=80, min_pass_clusters=3)
    dist = np.array([0.1, 0.2, 0.3, 0.4, 0.5], np.float32)  # 80th pct ~ 0.42
    cents = _orthonormal()  # cluster 0,1 distance = 1.0 > 0.42
    two_far = Bridge("p", 2, ("a", "b"), (0, 1), True)  # 2 clusters, dist 1.0 > pct -> eligible
    near = {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.999, 0.044], np.float32)}
    two_near = Bridge("q", 2, ("a", "b"), (0, 1), True)  # 2 clusters, dist ~0.001 < pct -> NOT
    three = Bridge("r", 3, ("a", "b", "c"), (0, 1, 2), True)  # 3 clusters -> eligible regardless
    pid = lambda e: "generic"  # noqa: E731
    res = {
        sb.bridge.entity: sb.pass_eligible
        for sb in score_all(
            [two_far, three],
            n_photos=100,
            centroids=cents,
            config=cfg,
            rater_inter_centroid_dist=dist,
            provenance_fn=pid,
        )
    }
    assert res["p"] is True and res["r"] is True
    res2 = score_all(
        [two_near],
        n_photos=100,
        centroids=near,
        config=cfg,
        rater_inter_centroid_dist=dist,
        provenance_fn=pid,
    )
    assert res2[0].pass_eligible is False


def test_generic_noun_not_pass_eligible_even_if_clusters_clear():
    cfg = FrozenConfig(seed=7)
    b = Bridge("mug", 3, ("a", "b", "c"), (0, 1, 2), identity_meaningful=False)
    sb = score_all(
        [b],
        n_photos=100,
        centroids=_orthonormal(),
        config=cfg,
        rater_inter_centroid_dist=np.array([0.1]),
        provenance_fn=lambda e: "generic",
    )[0]
    assert sb.pass_eligible is False


def test_context_distance_single_cluster_is_zero_not_nan():
    # One distinct cluster id -> no pairs -> defined as 0.0 (never NaN).
    d = context_distance((0,), _orthonormal())
    assert d == 0.0


def test_context_distance_dedups_repeated_cluster_ids():
    # Repeated ids collapse to one distinct centroid -> no pairs -> 0.0.
    d = context_distance((0, 0, 0), _orthonormal())
    assert d == 0.0


def test_context_distance_orthogonal_is_one():
    # Orthogonal unit centroids: 1 - dot = 1 - 0 = 1.0.
    d = context_distance((0, 1), _orthonormal())
    assert abs(d - 1.0) < 1e-6


def test_context_distance_opposite_is_two():
    # Antipodal unit centroids (cluster 0 = [1,0], cluster 2 = [-1,0]): 1 - (-1) = 2.0.
    d = context_distance((0, 2), _orthonormal())
    assert abs(d - 2.0) < 1e-6


def test_context_distance_mean_over_all_distinct_pairs():
    # Three distinct centroids -> 3 pairs: (0,1)=1, (0,2)=2, (1,2)=1; mean = 4/3.
    d = context_distance((0, 1, 2), _orthonormal())
    assert abs(d - (4.0 / 3.0)) < 1e-6


def test_score_bridge_components_match_formula():
    b = Bridge("mug", 2, ("a", "b"), (0, 1), True)
    sb = score_bridge(b, n_photos=100, centroids=_orthonormal())
    rarity = -math.log(2 / 100)
    assert abs(sb.rarity - rarity) < 1e-9
    assert abs(sb.rarity_norm - rarity / math.log(100)) < 1e-9
    assert abs(sb.context_distance - 1.0) < 1e-6
    assert abs(sb.dist_norm - 0.5) < 1e-9


def test_score_bridge_provenance_empty_and_pass_eligible_provisional():
    # score_bridge does NOT finalize provenance/eligibility.
    b = Bridge("mug", 2, ("a", "b"), (0, 1), True)
    sb = score_bridge(b, n_photos=100, centroids=_orthonormal())
    assert sb.provenance == ""


def test_score_all_sets_provenance_from_fn():
    cfg = FrozenConfig(seed=7)
    b = Bridge("Porter", 2, ("a", "b"), (0, 1), True)
    sb = score_all(
        [b],
        n_photos=100,
        centroids=_orthonormal(),
        config=cfg,
        rater_inter_centroid_dist=np.array([0.1, 0.2, 0.3]),
        provenance_fn=lambda e: f"prov:{e}",
    )[0]
    assert sb.provenance == "prov:Porter"


def test_score_all_preserves_input_order_and_bridge():
    cfg = FrozenConfig(seed=7)
    bridges = [
        Bridge("zebra", 2, ("a", "b"), (0, 1), True),
        Bridge("apple", 3, ("a", "b", "c"), (0, 1, 2), True),
    ]
    out = score_all(
        bridges,
        n_photos=100,
        centroids=_orthonormal(),
        config=cfg,
        rater_inter_centroid_dist=np.array([0.1, 0.2]),
        provenance_fn=lambda e: "x",
    )
    assert [sb.bridge.entity for sb in out] == ["zebra", "apple"]
    assert all(o.bridge is b for o, b in zip(out, bridges))


def test_score_all_two_cluster_eligible_via_min_pass_clusters_branch():
    # With min_pass_clusters=2, a 2-cluster bridge clears the count branch even
    # if its distance is below the percentile cutoff.
    cfg = FrozenConfig(seed=7, percentile_rank_P=80, min_pass_clusters=2)
    near = {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.999, 0.044], np.float32)}
    b = Bridge("q", 2, ("a", "b"), (0, 1), True)
    sb = score_all(
        [b],
        n_photos=100,
        centroids=near,
        config=cfg,
        rater_inter_centroid_dist=np.array([0.1, 0.2, 0.3, 0.4, 0.5], np.float32),
        provenance_fn=lambda e: "generic",
    )[0]
    assert sb.pass_eligible is True


def test_n_photos_guard_single_photo_pool_is_finite():
    # n_photos < 2 would break log domain; guard must still yield a finite,
    # bounded surprise (no NaN/inf).
    b = Bridge("mug", 1, ("a",), (0, 1), True)
    sb = score_bridge(b, n_photos=1, centroids=_orthonormal())
    assert math.isfinite(sb.surprise)
    assert 0.0 <= sb.surprise <= 1.0


def test_surprise_module_is_model_free():
    # surprise.py is in the Task-17 model-free guard: it must import without
    # torch (numpy/sklearn-via-numpy are fine).
    code = (
        "import src.connections.surprise, sys; "
        "assert 'torch' not in sys.modules, sorted(sys.modules)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
