"""Naive cosine-neighbour groups + matched 2AFC pairing + §3.8 spread probe.

Model-free (Task-17 guard): imports only numpy + ``build_graph`` (torch-free) +
``engine.l2_normalize`` (torch-free) + the model-free A1 dataclasses. No torch.

Producers (spec §3.8, §5.1, §6.1, §13):

* ``build_naive_groups`` — the naive baseline the feasibility fork compares
  against. Cosine-neighbour groups built from ``build_similarity_edges`` over
  L2-normalized embeddings; each group is an anchor image plus its similarity
  neighbours, carrying its modal ``cluster_id`` and a ``recency`` value in
  ``[0, 1]`` (the group's newest ``MetaRecord.captured_at`` normalized over the
  corpus captured_at range; ``None`` → oldest = ``0.0``). This is the SAME scale
  the matcher uses for an engine bridge's own recency, so the two are directly
  comparable as a covariate distance.
* ``inter_centroid_distances`` / ``min_spread_ok`` — the §3.8 minimum-spread
  probe over the rater-corpus cluster centroids.
* ``match_engine_to_naive`` — deterministic greedy matching of PASS-eligible
  bridges (surprise-desc) to no-shared-image naive partners minimizing
  covariate distance over **cluster + recency only** (no aesthetic scorer, §13);
  recency is a genuine BILATERAL distance ``|bridge_recency - group_recency|``.
* ``count_constructible_matched_comparisons`` — the value-blind §6.1
  tier-selection quantity, equal to the realized ``N_c``.
"""

from __future__ import annotations

import random
from datetime import date
from itertools import combinations
from typing import Any

import numpy as np

from src.build_graph import build_similarity_edges
from src.connections.a1_types import MatchedPair, ScoredBridge
from src.connections.engine import l2_normalize
from src.connections.types import MetaRecord

# build_similarity_edges needs a cosine threshold. We reuse A0's bridge_low
# floor (ConnectionParams.bridge_low = 0.55): permissive enough that cosine
# neighbours form groups rather than coming back empty, while still excluding
# unrelated images. The naive baseline is intentionally a loose neighbour set.
DEFAULT_NEIGHBOUR_THRESHOLD = 0.55


def _modal_cluster(members: list[str], image_to_cluster: dict[str, int]) -> int:
    """Most common cluster id among the group's members.

    Ties broken by smallest cluster id, so the result is deterministic.
    """
    counts: dict[int, int] = {}
    for image_id in members:
        cluster = image_to_cluster[image_id]
        counts[cluster] = counts.get(cluster, 0) + 1
    # Sort by (count desc, cluster_id asc) -> deterministic modal pick.
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _newest_captured_at(members: list[str], captured_at: dict[str, str | None]) -> str | None:
    """Newest (max) ISO-8601 ``captured_at`` among members; ``None`` if all None.

    ISO-8601 dates sort lexicographically, so ``max`` over the non-None strings
    yields the newest date. A group with no dated member returns ``None``.
    """
    dated: list[str] = [d for m in members if (d := captured_at[m]) is not None]
    if not dated:
        return None
    return max(dated)


def _captured_at_range(captured_at: dict[str, str | None]) -> tuple[str, str] | None:
    """Corpus (min, max) ISO-8601 ``captured_at`` over all dated images.

    ``None`` when no image carries a date (then recency is uniformly ``0.0``).
    """
    dated = sorted(d for d in captured_at.values() if d is not None)
    if not dated:
        return None
    return (dated[0], dated[-1])


def _recency_norm(newest: str | None, span: tuple[str, str] | None) -> float:
    """Normalize a "newest captured_at" to ``[0, 1]`` over the corpus range.

    A single comparable recency scale shared by BOTH an engine bridge and a
    naive group, so ``|bridge_recency - group_recency|`` is a genuine distance:

    * ``None`` (no dated member) → ``0.0`` (oldest).
    * Otherwise a linear position of ``newest`` between the corpus min/max date
      by ISO-8601 ordinal day. ``span is None`` or a zero-width span → ``0.0``.

    ISO-8601 dates are ``YYYY-MM-DD`` (lexicographic == chronological); ordinal
    days come from :meth:`datetime.date.fromisoformat`, so this is model-free.
    """
    if newest is None or span is None:
        return 0.0
    lo, hi = span
    lo_ord = date.fromisoformat(lo).toordinal()
    hi_ord = date.fromisoformat(hi).toordinal()
    if hi_ord == lo_ord:
        return 0.0
    pos = (date.fromisoformat(newest).toordinal() - lo_ord) / (hi_ord - lo_ord)
    # Clamp defensively; all real inputs already fall in range.
    return float(min(1.0, max(0.0, pos)))


def build_naive_groups(
    image_ids: list[str],
    embeddings: np.ndarray,
    image_to_cluster: dict[str, int],
    metadata: list[MetaRecord],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Build naive cosine-neighbour groups with modal cluster + recency.

    Each group is an anchor image (in input order) plus its similarity
    neighbours from ``build_similarity_edges``. Groups with identical member
    sets are de-duplicated (first anchor wins) so the baseline is not inflated
    by symmetric neighbourhoods. Returns one dict per distinct group::

        {"group_id": str, "image_ids": tuple[str, ...],
         "cluster_id": int, "recency": float}

    ``recency`` is the group's newest ``captured_at`` normalized to ``[0, 1]``
    over the corpus captured_at range (``None`` → oldest = ``0.0``) — the SAME
    scale the matcher computes for an engine bridge, so the two are directly
    comparable (see :func:`_recency_norm`).
    """
    captured_at = {m["image_id"]: m["captured_at"] for m in metadata}
    span = _captured_at_range(captured_at)

    normalized = l2_normalize(embeddings)
    edges = build_similarity_edges(
        image_ids, normalized, top_k=top_k, threshold=DEFAULT_NEIGHBOUR_THRESHOLD
    )

    # Adjacency: anchor -> set of neighbours above threshold.
    neighbours: dict[str, set[str]] = {iid: set() for iid in image_ids}
    for a, b, _w in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)

    groups: list[dict[str, Any]] = []
    seen_members: set[frozenset[str]] = set()
    for anchor in image_ids:
        if not neighbours[anchor]:
            continue  # an isolated image forms no cosine-neighbour group
        members = sorted({anchor, *neighbours[anchor]})
        key = frozenset(members)
        if key in seen_members:
            continue
        seen_members.add(key)
        group_members = tuple(members)
        newest = _newest_captured_at(members, captured_at)
        groups.append(
            {
                "group_id": anchor,
                "image_ids": group_members,
                "cluster_id": _modal_cluster(list(group_members), image_to_cluster),
                "recency": _recency_norm(newest, span),
            }
        )
    return groups


def inter_centroid_distances(centroids: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances between cluster centroids (§3.3 + §3.8).

    Returns a flat ``(n*(n-1)/2,)`` array of the upper-triangular distances.
    """
    centroids = np.asarray(centroids, dtype=np.float64)
    n = centroids.shape[0]
    if n < 2:
        return np.empty(0, dtype=np.float64)
    return np.array(
        [float(np.linalg.norm(centroids[i] - centroids[j])) for i, j in combinations(range(n), 2)],
        dtype=np.float64,
    )


def min_spread_ok(centroids: np.ndarray, *, floor: float) -> bool:
    """§3.8 spread probe: the minimum inter-centroid distance clears ``floor``."""
    dists = inter_centroid_distances(centroids)
    if dists.size == 0:
        return False
    return bool(float(dists.min()) >= floor)


def _covariate_distance(
    bridge: ScoredBridge, group: dict[str, Any], *, bridge_recency: float
) -> float:
    """Match-covariate distance over cluster + recency ONLY (§13: no aesthetics).

    Two normalized axes combined as a Euclidean distance, both in ``[0, 1]``:

    * **cluster** (primary): ``0`` when the bridge spans the group's modal
      cluster, else ``1`` (categorical mismatch).
    * **recency** (secondary): ``|bridge_recency - group_recency|`` — a genuine
      BILATERAL distance between the bridge's own recency (newest member
      ``captured_at`` on the corpus ``[0, 1]`` scale) and the group's recency on
      the SAME scale. A bridge prefers a candidate group of MATCHING vintage,
      not merely the newest group.
    """
    cluster_mismatch = 0.0 if group["cluster_id"] in bridge.bridge.cluster_ids else 1.0
    recency_term = abs(bridge_recency - group["recency"])
    return float(np.hypot(cluster_mismatch, recency_term))


def match_engine_to_naive(
    scored_bridges: list[ScoredBridge],
    naive_groups: list[dict[str, Any]],
    metadata: list[MetaRecord],
    *,
    seed: int,
) -> tuple[list[MatchedPair], int, int]:
    """Deterministic greedy matched 2AFC pairing (§5.1).

    Rank PASS-eligible bridges by ``surprise`` desc; for each, draw the unused
    naive group that (a) shares no ``image_id`` with the bridge and (b)
    minimizes covariate distance over cluster + recency only. Recency is a
    BILATERAL distance: each bridge's own recency (newest member ``captured_at``
    on the corpus ``[0, 1]`` scale, from ``metadata``) is compared against each
    candidate group's recency on the SAME scale. Ties break lexicographically on
    ``group_id``; residual ties use ``random.Random(seed)``. A bridge with no
    admissible group is a non-counting leftover (dropped).

    Returns ``(pairs, realized_N_c, dropped_count)``.
    """
    rng = random.Random(seed)
    eligible = [sb for sb in scored_bridges if sb.pass_eligible is True]
    # surprise desc; entity name as a stable secondary key for equal surprise.
    eligible.sort(key=lambda sb: (-sb.surprise, sb.bridge.entity))

    # Bridge recency lives on the SAME corpus scale as the group recency, so the
    # two are directly comparable as a covariate distance.
    captured_at = {m["image_id"]: m["captured_at"] for m in metadata}
    span = _captured_at_range(captured_at)
    used: set[str] = set()
    pairs: list[MatchedPair] = []
    dropped = 0

    for bridge in eligible:
        bridge_images = set(bridge.bridge.image_ids)
        # A bridge member missing from metadata contributes no date (treated as
        # undated); recency for an all-undated bridge is 0.0 (oldest), matching
        # the group-side convention.
        bridge_newest = _newest_captured_at(
            [iid for iid in bridge.bridge.image_ids if iid in captured_at], captured_at
        )
        bridge_recency = _recency_norm(bridge_newest, span)
        candidates = [
            g
            for g in naive_groups
            if g["group_id"] not in used and bridge_images.isdisjoint(set(g["image_ids"]))
        ]
        if not candidates:
            dropped += 1
            continue

        # Minimize covariate distance; tie -> lexicographic group_id; residual
        # tie among identical (distance, group_id) is impossible (group_id is
        # unique), but a SEED-driven shuffle is applied to the min-distance set
        # before the lexicographic sort so the resolution path is the documented
        # one and never touches global np.random.
        scored = [
            (_covariate_distance(bridge, g, bridge_recency=bridge_recency), g["group_id"], g)
            for g in candidates
        ]
        min_dist = min(s[0] for s in scored)
        tied = [s for s in scored if s[0] == min_dist]
        rng.shuffle(tied)
        tied.sort(key=lambda s: s[1])  # lexicographic group_id is the final arbiter
        chosen = tied[0][2]

        used.add(chosen["group_id"])
        pairs.append(
            MatchedPair(
                engine=bridge,
                naive_group=chosen,
                engine_image_ids=tuple(bridge.bridge.image_ids),
                naive_image_ids=tuple(chosen["image_ids"]),
                covariate_distance=tied[0][0],
            )
        )

    return pairs, len(pairs), dropped


def count_constructible_matched_comparisons(
    scored_bridges: list[ScoredBridge],
    naive_groups: list[dict[str, Any]],
    metadata: list[MetaRecord],
    *,
    seed: int,
) -> int:
    """Realized ``N_c`` — the value-blind §6.1 tier-selection quantity.

    Identical to the middle value of :func:`match_engine_to_naive` on the same
    fixture: the count of admissible no-shared-image matched comparisons.
    Recency only reorders WHICH admissible group a bridge takes, never whether a
    pair is constructible, so this still equals the realized ``N_c``.
    """
    _pairs, n_c, _dropped = match_engine_to_naive(scored_bridges, naive_groups, metadata, seed=seed)
    return n_c
