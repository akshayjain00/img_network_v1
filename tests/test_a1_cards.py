"""Task 11: blinded 2AFC comparison/card builder — model-free, leak-proof.

Pins §5.1a (public views expose only blinded keys), §5.5 (gold pairs drawn from
the tuning slice), and the parity + no-shared-image invariants (§12.2#8). The
never-displayed key is the only place the engine card id lives; the public
``Comparison``/``Card`` views must never carry arm, score, or ``image_ids``.
"""

from __future__ import annotations

from src.connections.a1_cards import (
    build_comparisons,
    build_gold_pairs,
    display_label,
)
from src.connections.a1_types import Bridge, MatchedPair, ScoredBridge


def _sb(entity: str, surprise: float, image_ids: tuple[str, ...]) -> ScoredBridge:
    bridge = Bridge(
        entity=entity,
        df=len(image_ids),
        image_ids=image_ids,
        cluster_ids=(0, 1),
        identity_meaningful=True,
        member_entities=(entity,),
    )
    return ScoredBridge(
        bridge=bridge,
        rarity=0.0,
        rarity_norm=0.0,
        context_distance=1.0,
        dist_norm=0.5,
        surprise=surprise,
        provenance="generic",
        pass_eligible=True,
    )


def _grp(group_id: str, image_ids: tuple[str, ...]) -> dict:
    return {"group_id": group_id, "image_ids": image_ids, "cluster_id": 0, "recency": 0.0}


def _pair(engine: ScoredBridge, group: dict) -> MatchedPair:
    return MatchedPair(
        engine=engine,
        naive_group=group,
        engine_image_ids=engine.bridge.image_ids,
        naive_image_ids=group["image_ids"],
        covariate_distance=0.0,
    )


def _real_pairs() -> list[MatchedPair]:
    return [
        _pair(_sb("mug", 0.9, ("i0", "i1")), _grp("g0", ("n0", "n1"))),
        _pair(_sb("bag", 0.8, ("i2", "i3")), _grp("g1", ("n2", "n3"))),
    ]


CANON = {
    "i0": ["mug"],
    "i1": ["mug"],
    "i2": ["bag"],
    "i3": ["bag"],
    "n0": ["wall"],
    "n1": ["wall"],
    "n2": ["floor"],
    "n3": ["floor"],
}


def test_public_comparison_exposes_only_allowed_keys():
    comps, _key = build_comparisons(_real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=1)
    pub = comps[0].public()
    assert set(pub) == {"comparison_id", "gold_trial", "cards"}
    for card in pub["cards"]:
        assert set(card) == {"anonymized_card_id", "thumbnail_paths"}
        # no arm/score/image_ids/display_label leak in the public card
        assert "image_ids" not in card and "arm" not in card and "display_label" not in card


def test_no_shared_image_id_across_the_two_cards():
    comps, _ = build_comparisons(_real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=1)
    for comp in comps:
        a, b = comp.cards
        assert set(a.image_ids).isdisjoint(b.image_ids)


def test_card_parity_identical_photo_count_both_sides():
    # An engine bridge with 3 images vs a 2-image naive group -> both cards show 2.
    pairs = [_pair(_sb("mug", 0.9, ("i0", "i1", "i2")), _grp("g0", ("n0", "n1")))]
    canon = {**CANON, "i2": ["mug"]}
    comps, _ = build_comparisons(pairs, canonical_by_image=canon, gold_pairs=[], seed=1)
    a, b = comps[0].cards
    assert len(a.image_ids) == len(b.image_ids) == 2


def test_gold_trials_flagged_and_excluded_from_nc():
    real = _real_pairs()
    gold = [_pair(_sb("golden", 0.99, ("gi0", "gi1")), _grp("gg0", ("gn0", "gn1")))]
    comps, _ = build_comparisons(real, canonical_by_image=CANON, gold_pairs=gold, seed=1)
    gold_flags = [c.gold_trial for c in comps]
    assert sum(gold_flags) == 1  # exactly the one gold comparison
    n_c = sum(1 for c in comps if not c.gold_trial)
    assert n_c == len(real)  # gold is additive, excluded from N_c


def test_gold_image_ids_drawn_only_from_tuning_slice():
    tuning_ids = {"t0", "t1", "t2", "t3", "t4", "t5"}
    tuning_bridges = [_sb("teapot", 0.95, ("t0", "t1")), _sb("kite", 0.90, ("t2", "t3"))]
    tuning_groups = [_grp("tg0", ("t4", "t5"))]
    gold = build_gold_pairs(tuning_bridges, tuning_groups, k=2, seed=1)
    assert len(gold) == 1  # only one disjoint foil group available
    for p in gold:
        assert set(p.engine_image_ids) <= tuning_ids
        assert set(p.naive_image_ids) <= tuning_ids


def test_display_label_arm_symmetric_and_not_in_public_view():
    # Same image set -> same label regardless of which arm it came from.
    assert display_label(("i0", "i1"), CANON) == "mug"
    assert display_label(("i1", "i0"), CANON) == "mug"
    comps, _ = build_comparisons(_real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=1)
    # display_label is carried privately on the Card but never in public().
    assert any(c.display_label for comp in comps for c in comp.cards)
    for comp in comps:
        for card in comp.public()["cards"]:
            assert "display_label" not in card


def test_deterministic_ids_under_seed():
    a_comps, a_key = build_comparisons(
        _real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=42
    )
    b_comps, b_key = build_comparisons(
        _real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=42
    )
    assert [c.public() for c in a_comps] == [c.public() for c in b_comps]
    assert a_key == b_key
    # the key row shape is exactly the never-displayed triple
    assert set(a_key[0]) == {"comparison_id", "engine_anonymized_card_id", "left_right_seed"}


def test_key_recovers_engine_card_position():
    comps, key = build_comparisons(_real_pairs(), canonical_by_image=CANON, gold_pairs=[], seed=7)
    by_id = {c.comparison_id: c for c in comps}
    for row in key:
        comp = by_id[row["comparison_id"]]
        engine_pos = row["left_right_seed"]
        assert comp.cards[engine_pos].anonymized_card_id == row["engine_anonymized_card_id"]
