"""Task 7: naive-group builder + matched 2AFC pairing + §3.8 spread probe.

These tests pin the model-free seam (numpy/build_graph only, no torch) for:

* ``build_naive_groups`` — wraps ``build_similarity_edges`` over
  ``engine.l2_normalize`` and attaches the modal ``cluster_id`` and the ordinal
  ``recency`` rank (newest ``captured_at``; ``None`` sorts oldest).
* ``match_engine_to_naive`` — greedy, deterministic matching of PASS-eligible
  bridges (surprise-desc) to no-shared-image naive groups minimizing
  covariate distance over cluster + recency only.
* ``count_constructible_matched_comparisons`` — must equal the realized ``N_c``.

Fixtures are small and hand-built so the similarity structure, modal clusters,
recency ranks, and admissibility are all unambiguous.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from src.connections.a1_match import (
    build_naive_groups,
    count_constructible_matched_comparisons,
    inter_centroid_distances,
    match_engine_to_naive,
    min_spread_ok,
)
from src.connections.a1_types import Bridge, ScoredBridge
from src.connections.types import MetaRecord

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

# Six images forming two clean, well-separated triangles in a (6, 4) matrix:
#   {i0, i1, i2} point ~along axis 0, {i3, i4, i5} point ~along axis 1.
# After L2-normalize, within-triangle cosine ~1.0 and cross-triangle ~0.0, so a
# permissive threshold yields exactly two cosine-neighbour groups.
EMB = np.array(
    [
        [1.0, 0.02, 0.0, 0.0],  # i0
        [1.0, 0.00, 0.0, 0.0],  # i1
        [0.98, 0.04, 0.0, 0.0],  # i2
        [0.0, 1.00, 0.0, 0.0],  # i3
        [0.0, 0.98, 0.04, 0.0],  # i4
        [0.0, 1.00, 0.02, 0.0],  # i5
    ],
    dtype=np.float32,
)
IMAGE_IDS = ["i0", "i1", "i2", "i3", "i4", "i5"]

# Modal cluster of triangle A is 0, of triangle B is 1. i2 is a deliberate
# minority (cluster 9) so the modal computation is exercised, not a unanimity.
IMAGE_TO_CLUSTER = {"i0": 0, "i1": 0, "i2": 9, "i3": 1, "i4": 1, "i5": 1}

# captured_at dates: triangle B is strictly newer than triangle A. i2 has a
# None date (must sort as oldest within its group, not crash).
METADATA: list[MetaRecord] = [
    {"image_id": "i0", "relative_path": "a/0.jpg", "captured_at": "2021-01-01"},
    {"image_id": "i1", "relative_path": "a/1.jpg", "captured_at": "2021-02-01"},
    {"image_id": "i2", "relative_path": "a/2.jpg", "captured_at": None},
    {"image_id": "i3", "relative_path": "b/3.jpg", "captured_at": "2024-01-01"},
    {"image_id": "i4", "relative_path": "b/4.jpg", "captured_at": "2024-02-01"},
    {"image_id": "i5", "relative_path": "b/5.jpg", "captured_at": "2024-03-01"},
]


def _scored(
    entity: str, image_ids: tuple[str, ...], surprise: float, *, eligible: bool
) -> ScoredBridge:
    """Build a ScoredBridge with the given image_ids, surprise, and eligibility."""
    bridge = Bridge(
        entity=entity,
        df=len(image_ids),
        image_ids=image_ids,
        cluster_ids=tuple(range(len(image_ids))),
        identity_meaningful=True,
    )
    return ScoredBridge(
        bridge=bridge,
        rarity=1.0,
        rarity_norm=0.5,
        context_distance=1.0,
        dist_norm=0.5,
        surprise=surprise,
        provenance="generic",
        pass_eligible=eligible,
    )


# --------------------------------------------------------------------------- #
# build_naive_groups
# --------------------------------------------------------------------------- #


def test_build_naive_groups_attaches_cluster_and_recency() -> None:
    groups = build_naive_groups(IMAGE_IDS, EMB, IMAGE_TO_CLUSTER, METADATA, top_k=5)

    # Two cosine-neighbour groups, one anchored in each triangle.
    by_anchor = {g["group_id"]: g for g in groups}
    assert len(groups) >= 2

    # Locate the group whose members are exactly triangle A and triangle B.
    tri_a = next(g for g in groups if set(g["image_ids"]) == {"i0", "i1", "i2"})
    tri_b = next(g for g in groups if set(g["image_ids"]) == {"i3", "i4", "i5"})

    # Modal cluster: triangle A is {0,0,9} -> 0; triangle B is {1,1,1} -> 1.
    assert tri_a["cluster_id"] == 0
    assert tri_b["cluster_id"] == 1

    # recency is the group's NEWEST captured_at normalized to [0, 1] over the
    # corpus range. Triangle A newest = 2021-02-01; triangle B newest =
    # 2024-03-01 (the corpus max -> 1.0). B is newer, so its recency is strictly
    # greater than A's, and both sit in [0, 1].
    assert isinstance(tri_a["recency"], float)
    assert isinstance(tri_b["recency"], float)
    assert 0.0 <= tri_a["recency"] <= 1.0
    assert 0.0 <= tri_b["recency"] <= 1.0
    assert tri_b["recency"] > tri_a["recency"]

    # group_id is stable / hashable and every group carries the four keys.
    for g in groups:
        assert set(g.keys()) == {"group_id", "image_ids", "cluster_id", "recency"}
    assert len(by_anchor) == len(groups)  # group_ids unique


def test_build_naive_groups_recency_none_sorts_oldest() -> None:
    # A group consisting only of images with None captured_at must rank as the
    # oldest (smallest recency rank) and must not raise.
    image_ids = ["i2", "i0", "i1", "i3", "i4", "i5"]
    md_none_group: list[MetaRecord] = [
        {"image_id": "i0", "relative_path": "a/0.jpg", "captured_at": None},
        {"image_id": "i1", "relative_path": "a/1.jpg", "captured_at": None},
        {"image_id": "i2", "relative_path": "a/2.jpg", "captured_at": None},
        {"image_id": "i3", "relative_path": "b/3.jpg", "captured_at": "2024-01-01"},
        {"image_id": "i4", "relative_path": "b/4.jpg", "captured_at": "2024-02-01"},
        {"image_id": "i5", "relative_path": "b/5.jpg", "captured_at": "2024-03-01"},
    ]
    groups = build_naive_groups(image_ids, EMB, IMAGE_TO_CLUSTER, md_none_group, top_k=5)
    tri_a = next(g for g in groups if set(g["image_ids"]) == {"i0", "i1", "i2"})
    tri_b = next(g for g in groups if set(g["image_ids"]) == {"i3", "i4", "i5"})
    # All-None group is oldest -> strictly smaller recency rank.
    assert tri_a["recency"] < tri_b["recency"]


# --------------------------------------------------------------------------- #
# match_engine_to_naive / count_constructible_matched_comparisons
# --------------------------------------------------------------------------- #


def test_bridge_with_no_nonshared_partner_is_leftover() -> None:
    # Only one naive group exists (triangle A). A bridge whose images are
    # exactly that group's anchor images shares an image with the ONLY group,
    # so it has no admissible partner -> dropped leftover, N_c = 0.
    groups = build_naive_groups(
        ["i0", "i1", "i2"], EMB[:3], IMAGE_TO_CLUSTER, METADATA[:3], top_k=5
    )
    assert len(groups) == 1
    shared = groups[0]["image_ids"]
    bridge = _scored("solo", (shared[0], shared[1]), surprise=0.9, eligible=True)

    pairs, n_c, dropped = match_engine_to_naive([bridge], groups, METADATA[:3], seed=7)
    assert pairs == []
    assert n_c == 0
    assert dropped == 1


def test_realized_nc_counts_only_admissible_pairs() -> None:
    groups = build_naive_groups(IMAGE_IDS, EMB, IMAGE_TO_CLUSTER, METADATA, top_k=5)
    # b_hi: images outside both groups -> admissible against either group.
    # b_lo: shares no image either -> admissible against the remaining group.
    # b_inelig: NOT pass-eligible -> never matched, never dropped, never counted.
    b_hi = _scored("hi", ("z0", "z1"), surprise=0.9, eligible=True)
    b_lo = _scored("lo", ("z2", "z3"), surprise=0.3, eligible=True)
    b_inelig = _scored("nope", ("z4", "z5"), surprise=0.99, eligible=False)

    pairs, n_c, dropped = match_engine_to_naive([b_lo, b_inelig, b_hi], groups, METADATA, seed=7)

    # Two PASS-eligible bridges, two groups -> two admissible pairs.
    assert n_c == 2
    assert len(pairs) == 2
    assert dropped == 0

    # Ineligible bridge is excluded entirely (not in pairs, not dropped).
    matched_entities = {p.engine.bridge.entity for p in pairs}
    assert matched_entities == {"hi", "lo"}

    # Surprise-desc processing order: highest-surprise bridge is matched first.
    assert pairs[0].engine.bridge.entity == "hi"

    # Each pair shares NO image_id between engine and naive group.
    for p in pairs:
        assert set(p.engine_image_ids).isdisjoint(set(p.naive_image_ids))
        # covariate_distance is a real, finite number.
        assert np.isfinite(p.covariate_distance)


def test_leftover_counted_when_groups_exhausted() -> None:
    # Three PASS-eligible bridges but only two groups -> one bridge has no
    # remaining admissible group (groups are consumed) -> dropped.
    groups = build_naive_groups(IMAGE_IDS, EMB, IMAGE_TO_CLUSTER, METADATA, top_k=5)
    bridges = [
        _scored("b1", ("z0", "z1"), surprise=0.9, eligible=True),
        _scored("b2", ("z2", "z3"), surprise=0.6, eligible=True),
        _scored("b3", ("z4", "z5"), surprise=0.3, eligible=True),
    ]
    pairs, n_c, dropped = match_engine_to_naive(bridges, groups, METADATA, seed=7)
    assert n_c == 2
    assert dropped == 1
    # The lowest-surprise bridge is the one left over.
    assert {p.engine.bridge.entity for p in pairs} == {"b1", "b2"}


def test_greedy_deterministic_under_seed() -> None:
    groups = build_naive_groups(IMAGE_IDS, EMB, IMAGE_TO_CLUSTER, METADATA, top_k=5)
    bridges = [
        _scored("b1", ("z0", "z1"), surprise=0.9, eligible=True),
        _scored("b2", ("z2", "z3"), surprise=0.5, eligible=True),
    ]
    r1 = match_engine_to_naive(bridges, groups, METADATA, seed=7)
    r2 = match_engine_to_naive(bridges, groups, METADATA, seed=7)

    p1, n1, d1 = r1
    p2, n2, d2 = r2
    assert (n1, d1) == (n2, d2)
    # Identical pairing AND ordering.
    key1 = [(p.engine.bridge.entity, p.naive_group["group_id"]) for p in p1]
    key2 = [(p.engine.bridge.entity, p.naive_group["group_id"]) for p in p2]
    assert key1 == key2


def test_constructible_count_equals_realized_nc() -> None:
    groups = build_naive_groups(IMAGE_IDS, EMB, IMAGE_TO_CLUSTER, METADATA, top_k=5)
    bridges = [
        _scored("b1", ("z0", "z1"), surprise=0.9, eligible=True),
        _scored("b2", ("z2", "z3"), surprise=0.5, eligible=True),
        _scored("b3", ("z4", "z5"), surprise=0.2, eligible=True),
        _scored("inelig", ("z6", "z7"), surprise=0.99, eligible=False),
    ]
    _, n_c, _ = match_engine_to_naive(bridges, groups, METADATA, seed=7)
    count = count_constructible_matched_comparisons(bridges, groups, METADATA, seed=7)
    assert count == n_c


def test_recency_is_a_bilateral_distance_not_newest_group_bias() -> None:
    # PIN: recency is a genuine bridge<->group distance, NOT a "prefer newest
    # group" tiebreaker. Two candidate groups TIE on cluster; one is an OLD
    # vintage, one is the NEWEST vintage. An OLD-vintage bridge must pick the
    # OLD group (matching vintage). The old (defective) code preferred the
    # newest group regardless of the bridge's vintage and would pick triangle B.

    # Both triangles share modal cluster 0, so the cluster term ties.
    cluster_tied = {"i0": 0, "i1": 0, "i2": 0, "i3": 0, "i4": 0, "i5": 0}
    # Triangle A is OLD (2010), triangle B is NEWEST (2024). Bridge images
    # (b0/b1) are an OLD vintage (2010) and disjoint from both triangles.
    md: list[MetaRecord] = [
        {"image_id": "i0", "relative_path": "a/0.jpg", "captured_at": "2010-01-01"},
        {"image_id": "i1", "relative_path": "a/1.jpg", "captured_at": "2010-02-01"},
        {"image_id": "i2", "relative_path": "a/2.jpg", "captured_at": "2010-03-01"},
        {"image_id": "i3", "relative_path": "b/3.jpg", "captured_at": "2024-01-01"},
        {"image_id": "i4", "relative_path": "b/4.jpg", "captured_at": "2024-02-01"},
        {"image_id": "i5", "relative_path": "b/5.jpg", "captured_at": "2024-03-01"},
        {"image_id": "b0", "relative_path": "x/0.jpg", "captured_at": "2010-04-01"},
        {"image_id": "b1", "relative_path": "x/1.jpg", "captured_at": "2010-05-01"},
    ]
    groups = build_naive_groups(IMAGE_IDS, EMB, cluster_tied, md, top_k=5)
    tri_a = next(g for g in groups if set(g["image_ids"]) == {"i0", "i1", "i2"})
    tri_b = next(g for g in groups if set(g["image_ids"]) == {"i3", "i4", "i5"})
    # Sanity: clusters really do tie, and B really is the newest group.
    assert tri_a["cluster_id"] == tri_b["cluster_id"] == 0
    assert tri_b["recency"] > tri_a["recency"]

    # Bridge over OLD-vintage images b0/b1, cluster 0 so it covers BOTH groups'
    # modal cluster -> cluster term is 0 for either candidate (a clean tie).
    bridge = ScoredBridge(
        bridge=Bridge(
            entity="old_bridge",
            df=2,
            image_ids=("b0", "b1"),
            cluster_ids=(0,),
            identity_meaningful=True,
        ),
        rarity=1.0,
        rarity_norm=0.5,
        context_distance=1.0,
        dist_norm=0.5,
        surprise=0.9,
        provenance="generic",
        pass_eligible=True,
    )

    pairs, n_c, dropped = match_engine_to_naive([bridge], groups, md, seed=7)
    assert n_c == 1 and dropped == 0
    # Recency as a real distance: the OLD bridge matches the OLD group, NOT the
    # newest group. (The pre-fix "prefer newest group" code would pick tri_b.)
    assert pairs[0].naive_group["group_id"] == tri_a["group_id"]


# --------------------------------------------------------------------------- #
# §3.8 spread probe
# --------------------------------------------------------------------------- #


def test_inter_centroid_distances_and_spread() -> None:
    # Two centroids at unit distance, one pair only.
    centroids = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float64)
    dists = inter_centroid_distances(centroids)
    assert dists.shape == (1,)
    assert np.isclose(dists[0], 5.0)

    # Spread of 5.0 clears a floor of 1.0 but fails a floor of 9.0.
    assert min_spread_ok(centroids, floor=1.0) is True
    assert min_spread_ok(centroids, floor=9.0) is False


# --------------------------------------------------------------------------- #
# Model-free guard (Task-17): a1_match must import without torch.
# --------------------------------------------------------------------------- #


def test_a1_match_module_is_model_free() -> None:
    code = (
        "import src.connections.a1_match, sys; "
        "assert 'torch' not in sys.modules, sorted(sys.modules)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
