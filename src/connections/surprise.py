"""Surprise scorer + §3.3 PASS-eligibility + §7 provenance (Task 6) — model-free.

This module turns each detection-floor :class:`Bridge` into a
:class:`ScoredBridge` using the FIXED-BOUND surprise formula (§3.2). The bounds
are fixed (no per-pool denominator), so the score is comparable across runs and
finite even on degenerate single-candidate / all-equal pools — there is no
fitted scale to divide by and no min-max normalization anywhere.

Surprise (§3.2), all in [0, 1]::

    rarity      = -log(df / n_photos)            # >= 0 (df <= n_photos)
    rarity_norm = rarity / log(n_photos)         # rarity divided by max rarity
    dist_norm   = context_distance / 2           # cosine distance in [0, 2]
    surprise    = round(rarity_norm * dist_norm, 6)

``context_distance`` is the mean pairwise COSINE distance (``1 - dot``) between
the entity's DISTINCT member-only centroids (Task 5 carries the qualifying
``cluster_ids``; centroids come from :func:`cluster.cluster_centroids`, already
L2-normalized). A single distinct cluster has no pairs, so its distance is
defined as ``0.0`` (never NaN).

PASS-eligibility (§3.3) is realized in :func:`score_all`::

    pass_eligible = identity_meaningful AND (
        n_distinct_clusters >= config.min_pass_clusters
        OR context_distance > percentile(rater_inter_centroid_dist, P)
    )

The percentile cutoff is the frozen rank ``config.percentile_rank_P`` REALIZED
on the rater corpus array ``rater_inter_centroid_dist`` (the documented §12.4
exception: the rank is frozen on the tuning slice, the value is computed on the
rater corpus). :func:`score_bridge` leaves ``pass_eligible`` provisional and
``provenance`` empty; :func:`score_all` finalizes both, setting
``provenance = provenance_fn(entity)`` (§7).

Model-free seam (Task-17 guard): this module imports numpy but never torch.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable

import numpy as np

from .a1_types import Bridge, FrozenConfig, ScoredBridge


def context_distance(cluster_ids: tuple[int, ...], centroids: dict[int, np.ndarray]) -> float:
    """Mean pairwise cosine distance (``1 - dot``) between distinct centroids.

    Centroids are L2-normalized (member-only) per :func:`cluster.cluster_centroids`,
    so ``1 - dot`` is the cosine distance in ``[0, 2]``. Repeated ids are
    de-duplicated. With fewer than two DISTINCT clusters there are no pairs, so
    the distance is defined as ``0.0`` (never NaN).
    """
    distinct = sorted(set(cluster_ids))
    if len(distinct) < 2:
        return 0.0

    distances = [
        1.0 - float(np.dot(centroids[a], centroids[b])) for a, b in combinations(distinct, 2)
    ]
    return float(np.mean(distances))


def score_bridge(
    bridge: Bridge,
    *,
    n_photos: int,
    centroids: dict[int, np.ndarray],
) -> ScoredBridge:
    """Score one bridge with the fixed-bound surprise formula (§3.2).

    ``provenance`` is left ``""`` and ``pass_eligible`` is PROVISIONAL (set
    ``False`` here); :func:`score_all` finalizes both. ``n_photos < 2`` would
    break the log domain (``log(n_photos) <= 0``), so it is guarded to yield a
    finite, bounded ``0.0`` surprise rather than NaN/inf.
    """
    dist = context_distance(bridge.cluster_ids, centroids)
    dist_norm = dist / 2.0

    if n_photos < 2:
        # log domain guard: no meaningful rarity scale on a <2-photo pool.
        rarity = 0.0
        rarity_norm = 0.0
        surprise = 0.0
    else:
        rarity = -math.log(bridge.df / n_photos)
        rarity_norm = rarity / math.log(n_photos)
        surprise = round(rarity_norm * dist_norm, 6)

    return ScoredBridge(
        bridge=bridge,
        rarity=rarity,
        rarity_norm=rarity_norm,
        context_distance=dist,
        dist_norm=dist_norm,
        surprise=surprise,
        provenance="",
        pass_eligible=False,
    )


def score_all(
    bridges: list[Bridge],
    *,
    n_photos: int,
    centroids: dict[int, np.ndarray],
    config: FrozenConfig,
    rater_inter_centroid_dist: np.ndarray,
    provenance_fn: Callable[[str], str],
) -> list[ScoredBridge]:
    """Finalize PASS-eligibility (§3.3) and provenance (§7) for every bridge.

    The percentile cutoff is computed once on the rater corpus array
    ``rater_inter_centroid_dist`` at the frozen rank ``config.percentile_rank_P``
    (the documented §12.4 exception). Each bridge is eligible iff::

        identity_meaningful AND (
            n_distinct_clusters >= config.min_pass_clusters
            OR context_distance > cutoff
        )

    Input order is preserved and each output keeps its source :class:`Bridge`.
    """
    cutoff = float(np.percentile(rater_inter_centroid_dist, config.percentile_rank_P))

    scored: list[ScoredBridge] = []
    for bridge in bridges:
        base = score_bridge(bridge, n_photos=n_photos, centroids=centroids)
        n_distinct = len(set(bridge.cluster_ids))
        eligible = bridge.identity_meaningful and (
            n_distinct >= config.min_pass_clusters or base.context_distance > cutoff
        )
        scored.append(
            ScoredBridge(
                bridge=base.bridge,
                rarity=base.rarity,
                rarity_norm=base.rarity_norm,
                context_distance=base.context_distance,
                dist_norm=base.dist_norm,
                surprise=base.surprise,
                provenance=provenance_fn(bridge.entity),
                pass_eligible=eligible,
            )
        )
    return scored
