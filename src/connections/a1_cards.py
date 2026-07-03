"""Blinded 2AFC comparison/card builder (Task 11) — model-free, leak-proof.

Turns matched engine-vs-naive pairs into the public objects a rater sees. The
only defence against the A0 un-blinding leak (gate-a-verdict.md §2) is that the
public views carry NOTHING that identifies the arm: card ids come from a seeded
global permutation, left/right order is seeded per comparison, gold trials are
mixed in and flagged, and the engine card id lives only in a never-displayed
key. Parity (identical photo count per side, §5.1a) keeps the two cards
visually symmetric.

Pure ``random.Random`` + dict/set logic (the same seeding discipline as
:mod:`a1_match`) — no torch/numpy.
"""

from __future__ import annotations

import random
from typing import Any

from .a1_types import Card, Comparison, MatchedPair, ScoredBridge


def display_label(image_ids: tuple[str, ...], canonical_by_image: dict[str, list[str]]) -> str:
    """Arm-symmetric modal canonical entity across the card's images (§5.6.2).

    The most common canonical entity over ``image_ids`` (ties broken
    lexicographically); empty string if none. Purely descriptive — it NEVER
    feeds ranking and is carried on the private ``Card.display_label`` field.
    """
    counts: dict[str, int] = {}
    for iid in image_ids:
        for ent in canonical_by_image.get(iid, []):
            counts[ent] = counts.get(ent, 0) + 1
    if not counts:
        return ""
    return min(counts, key=lambda e: (-counts[e], e))


def build_gold_pairs(
    tuning_slice_bridges: list[ScoredBridge],
    tuning_naive_groups: list[dict[str, Any]],
    *,
    k: int,
    seed: int,
) -> list[MatchedPair]:
    """Up to ``k`` gold attention-check pairs, drawn from the tuning slice (§5.5).

    Pairs the highest-surprise tuning bridges (obviously-good engine cards) with
    deliberately near-duplicate naive cosine-neighbour groups that share no image
    with the bridge. Seeded so the foil selection is reproducible.
    """
    rng = random.Random(seed)
    bridges = sorted(tuning_slice_bridges, key=lambda sb: (-sb.surprise, sb.bridge.entity))
    groups = list(tuning_naive_groups)
    rng.shuffle(groups)  # seeded foil order

    used: set[str] = set()
    pairs: list[MatchedPair] = []
    for sb in bridges:
        if len(pairs) >= k:
            break
        bridge_images = set(sb.bridge.image_ids)
        for g in groups:
            if g["group_id"] in used:
                continue
            if bridge_images.isdisjoint(g["image_ids"]):
                used.add(g["group_id"])
                pairs.append(
                    MatchedPair(
                        engine=sb,
                        naive_group=g,
                        engine_image_ids=tuple(sb.bridge.image_ids),
                        naive_image_ids=tuple(g["image_ids"]),
                        covariate_distance=0.0,
                    )
                )
                break
    return pairs


def _card(
    image_ids: tuple[str, ...],
    anonymized_card_id: str,
    canonical_by_image: dict[str, list[str]],
) -> Card:
    return Card(
        anonymized_card_id=anonymized_card_id,
        thumbnail_paths=tuple(f"viz/thumbs/{iid}.jpg" for iid in image_ids),
        image_ids=image_ids,
        display_label=display_label(image_ids, canonical_by_image),
    )


def build_comparisons(
    matched_pairs: list[MatchedPair],
    *,
    canonical_by_image: dict[str, list[str]],
    gold_pairs: list[MatchedPair],
    seed: int,
) -> tuple[list[Comparison], list[dict[str, Any]]]:
    """Build blinded comparisons + the never-displayed key.

    Returns ``(comparisons, key)``. Gold trials are mixed into the seeded
    comparison order and flagged via ``Comparison.gold_trial`` (additive to /
    excluded from ``N_c``). Each side is truncated to a single fixed photo count
    (the global min) for parity. ``key`` rows are the only record of which card
    was the engine: ``{comparison_id, engine_anonymized_card_id, left_right_seed}``.
    """
    specs: list[tuple[MatchedPair, bool]] = [(p, False) for p in matched_pairs]
    specs += [(p, True) for p in gold_pairs]
    if not specs:
        return [], []

    rng = random.Random(seed)

    # Parity: every card shows the same number of photos (the global minimum).
    n_thumbs = min(min(len(p.engine_image_ids), len(p.naive_image_ids)) for p, _ in specs)

    # Seeded comparison order (gold interleaved with real).
    order = list(range(len(specs)))
    rng.shuffle(order)
    specs = [specs[i] for i in order]

    # Seeded global card-id permutation over all 2*N cards.
    perm = list(range(2 * len(specs)))
    rng.shuffle(perm)

    comparisons: list[Comparison] = []
    key: list[dict[str, Any]] = []
    for j, (pair, gold) in enumerate(specs):
        engine_imgs = tuple(sorted(pair.engine_image_ids)[:n_thumbs])
        naive_imgs = tuple(sorted(pair.naive_image_ids)[:n_thumbs])
        engine_id = f"card_{perm[2 * j]:04d}"
        naive_id = f"card_{perm[2 * j + 1]:04d}"
        engine_card = _card(engine_imgs, engine_id, canonical_by_image)
        naive_card = _card(naive_imgs, naive_id, canonical_by_image)

        engine_pos = rng.randint(0, 1)
        cards = (engine_card, naive_card) if engine_pos == 0 else (naive_card, engine_card)
        comparison_id = f"cmp_{j:04d}"
        comparisons.append(Comparison(comparison_id=comparison_id, gold_trial=gold, cards=cards))
        key.append(
            {
                "comparison_id": comparison_id,
                "engine_anonymized_card_id": engine_id,
                "left_right_seed": engine_pos,
            }
        )
    return comparisons, key
