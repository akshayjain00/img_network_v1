"""Recurring-entity bridge DETECTOR (Task 5) — model-free, pure dict/set logic.

This module implements only the DETECTION FLOOR (§12.2#5): it surfaces every
entity that *could* be a hidden connection, leaving the harder PASS-eligibility
judgement (the §3.3 ``>=3``-clusters-OR-percentile rule) to the Task 6 scorer.

An entity clears the floor and is emitted as a :class:`Bridge` iff:

* it recurs: ``df = |images| >= 2``;
* it is not a common/ubiquitous tag: ``df < common_ceiling * n_photos`` (STRICT
  less-than — an entity whose ``df`` exactly equals the ceiling is suppressed);
* it spans context: ``>= 2`` DISTINCT qualifying clusters, where a cluster
  qualifies only if it is a real cluster (not noise ``-1``) AND
  ``cluster_sizes[cid] >= min_cluster_members``.

The emitted ``Bridge`` carries all of the entity's image ids and the SORTED set
of qualifying cluster ids (small/noise clusters are excluded from the carried
ids), with ``identity_meaningful = identity_fn(entity)``. It also carries the
SORTED union of the canonical entities across its member images
(``member_entities``, the §3.4 MMR entity-overlap basis), reconstructed from the
complete inverse ``entity_to_images`` map. Output is sorted by entity so the
result is fully deterministic.

The inputs are plain data (the model-free seam): the heavy upstream tasks hand
over dicts/sets, so this module imports nothing but :class:`Bridge` — no torch,
numpy, or sklearn. It is in the Task-17 model-free guard list.
"""

from __future__ import annotations

from typing import Callable

from .a1_types import Bridge


def detect_bridges(
    entity_to_images: dict[str, set[str]],
    image_to_cluster: dict[str, int],
    cluster_sizes: dict[int, int],
    *,
    identity_fn: Callable[[str], bool],
    n_photos: int,
    common_ceiling: float = 0.1,
    min_cluster_members: int = 3,
) -> list[Bridge]:
    """Return the entities that clear the detection floor, sorted by entity.

    See the module docstring for the exact floor. ``entity_to_images`` comes from
    :func:`canonicalize.entity_to_images`, ``image_to_cluster`` from
    :func:`cluster.labels_to_image_cluster_map`, and ``identity_fn`` from
    :func:`canonicalize.make_identity_fn`. PASS-eligibility is NOT computed here.
    """
    ceiling = common_ceiling * n_photos

    # Per-image canonical-entity sets, reconstructed from the (complete) inverse
    # ``entity_to_images`` map. Each emitted bridge carries the SORTED union of
    # the entities across its member images (§3.4 MMR entity-overlap basis).
    image_to_entities: dict[str, set[str]] = {}
    for ent, imgs in entity_to_images.items():
        for img in imgs:
            image_to_entities.setdefault(img, set()).add(ent)

    bridges: list[Bridge] = []
    for entity, images in entity_to_images.items():
        df = len(images)
        if df < 2 or df >= ceiling:
            continue

        # Distinct clusters this entity touches that actually qualify: a real
        # cluster (never noise -1) with at least ``min_cluster_members`` members.
        qualifying = {
            cid
            for cid in (image_to_cluster[img] for img in images if img in image_to_cluster)
            if cid != -1 and cluster_sizes.get(cid, 0) >= min_cluster_members
        }
        if len(qualifying) < 2:
            continue

        member_entities: set[str] = set()
        for img in images:
            member_entities |= image_to_entities.get(img, set())

        bridges.append(
            Bridge(
                entity=entity,
                df=df,
                image_ids=tuple(sorted(images)),
                cluster_ids=tuple(sorted(qualifying)),
                identity_meaningful=identity_fn(entity),
                member_entities=tuple(sorted(member_entities)),
            )
        )

    bridges.sort(key=lambda b: b.entity)
    return bridges
