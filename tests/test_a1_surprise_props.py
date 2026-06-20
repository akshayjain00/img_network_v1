"""Task 6 property tests (Hypothesis) for the fixed-bound surprise scorer.

Invariants pinned here are the spec's §3.2 guarantees, holding on ALL inputs
including degenerate (single-candidate / all-equal) pools:

* monotone increasing as ``df`` decreases (rarer -> more surprising), distance
  held fixed;
* monotone increasing in ``context_distance``, ``df`` held fixed;
* bounded in ``[0, 1]`` and finite (no NaN/inf), always;
* ``df -> n_photos`` (entity in every photo) -> surprise ``-> 0``;
* near-identical contexts (``context_distance -> 0``) -> surprise ``-> 0``.

Because the bounds are FIXED (no pool denominator), these hold for a single
candidate and for all-equal pools — there is no fitted scale to divide by.
"""

from __future__ import annotations

import math

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from src.connections.a1_types import Bridge
from src.connections.surprise import score_bridge


def _unit2(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)], np.float32)


def _two_cluster_centroids(angle: float) -> dict[int, np.ndarray]:
    # cluster 0 fixed at angle 0; cluster 1 at `angle` -> distance = 1 - cos(angle).
    return {0: _unit2(0.0), 1: _unit2(angle)}


# Distance held fixed (orthogonal -> 1.0); vary df only.
@given(
    n_photos=st.integers(min_value=4, max_value=100_000),
    df_lo=st.integers(min_value=2, max_value=50_000),
    gap=st.integers(min_value=1, max_value=50_000),
)
@settings(max_examples=200)
def test_monotone_increasing_as_df_decreases(n_photos, df_lo, gap):
    df_hi = df_lo + gap
    assume(df_hi < n_photos)  # both strictly below pool size
    cents = {0: _unit2(0.0), 1: _unit2(math.pi / 2)}  # orthogonal, distance 1.0
    s_rare = score_bridge(
        Bridge("e", df_lo, ("a",), (0, 1), True), n_photos=n_photos, centroids=cents
    )
    s_common = score_bridge(
        Bridge("e", df_hi, ("a",), (0, 1), True), n_photos=n_photos, centroids=cents
    )
    # Lower df is rarer. Assert strict monotonicity on the UNROUNDED rarity_norm
    # (strictly decreasing in df, never rounded); the 6-dp `surprise` can TIE for
    # adjacent high-df values, so it is non-strict (matches the distance test).
    assert s_rare.rarity_norm > s_common.rarity_norm
    assert s_rare.surprise >= s_common.surprise


# df held fixed; vary distance via the angle between two unit centroids.
@given(
    n_photos=st.integers(min_value=4, max_value=100_000),
    df=st.integers(min_value=2, max_value=99_999),
    a_lo=st.floats(min_value=0.01, max_value=math.pi - 0.02),
    da=st.floats(min_value=0.005, max_value=0.5),
)
@settings(max_examples=200)
def test_monotone_increasing_in_context_distance(n_photos, df, a_lo, da):
    assume(df < n_photos)
    a_hi = a_lo + da
    assume(a_hi <= math.pi)
    s_near = score_bridge(
        Bridge("e", df, ("a",), (0, 1), True),
        n_photos=n_photos,
        centroids=_two_cluster_centroids(a_lo),
    )
    s_far = score_bridge(
        Bridge("e", df, ("a",), (0, 1), True),
        n_photos=n_photos,
        centroids=_two_cluster_centroids(a_hi),
    )
    # Larger angle -> larger 1-cos distance -> >= surprise (strict given df>=2, distinct).
    assert s_far.surprise >= s_near.surprise


@given(
    n_photos=st.integers(min_value=1, max_value=100_000),
    df=st.integers(min_value=0, max_value=100_000),
    angle=st.floats(min_value=0.0, max_value=math.pi),
    n_clusters=st.integers(min_value=1, max_value=3),
)
@settings(max_examples=300)
def test_bounded_unit_interval_and_finite_on_all_pools(n_photos, df, angle, n_clusters):
    # df clamped to a valid candidate count; covers single-candidate & all-equal.
    df = max(1, min(df, n_photos))
    cents = {0: _unit2(0.0), 1: _unit2(angle), 2: _unit2(angle / 2)}
    cluster_ids = tuple(range(n_clusters))
    sb = score_bridge(
        Bridge("e", df, ("a",), cluster_ids, True), n_photos=n_photos, centroids=cents
    )
    assert math.isfinite(sb.surprise)
    assert 0.0 <= sb.surprise <= 1.0
    assert math.isfinite(sb.context_distance)
    assert 0.0 <= sb.context_distance <= 2.0


@given(n_photos=st.integers(min_value=2, max_value=100_000))
@settings(max_examples=100)
def test_df_equals_n_photos_surprise_is_zero(n_photos):
    # Entity present in every photo: df == n_photos -> rarity 0 -> surprise 0.
    cents = {0: _unit2(0.0), 1: _unit2(math.pi / 2)}
    sb = score_bridge(
        Bridge("e", n_photos, ("a",), (0, 1), True), n_photos=n_photos, centroids=cents
    )
    assert sb.surprise == 0.0


@given(
    n_photos=st.integers(min_value=4, max_value=100_000),
    df=st.integers(min_value=2, max_value=99_999),
    eps=st.floats(min_value=0.0, max_value=1e-4),
)
@settings(max_examples=100)
def test_near_identical_contexts_drive_surprise_to_zero(n_photos, df, eps):
    assume(df < n_photos)
    cents = {0: _unit2(0.0), 1: _unit2(eps)}  # distance -> 0 as eps -> 0
    sb = score_bridge(Bridge("e", df, ("a",), (0, 1), True), n_photos=n_photos, centroids=cents)
    # 1 - cos(eps) ~ eps^2/2 for small eps; surprise (scaled by dist/2) is tiny.
    assert sb.surprise < 1e-3
