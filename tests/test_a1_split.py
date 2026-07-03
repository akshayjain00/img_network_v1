"""Task 19 (C1): corpus tuning ⟂ rater partition — model-free.

Pins the §12.4 / Checker-C1 contract: the corpus is deterministically split (by
seed, at the image_id level) into a tuning slice and a rater slice that are
PROVABLY DISJOINT. The A0-seen ids (``exclude``) are quarantined from the rater
slice (Checker H7) and may seed the tuning slice. ``gold_eligible_bridges``
enforces that gold pairs are drawn from the tuning slice only (§5.5).
"""

from __future__ import annotations

import pytest

from src.connections.a1_split import (
    assert_disjoint,
    gold_eligible_bridges,
    partition_corpus,
)
from src.connections.a1_types import Bridge

IDS = [f"img_{k:03d}" for k in range(20)]


def test_partition_is_deterministic_under_seed():
    a = partition_corpus(IDS, seed=7, tuning_frac=0.3)
    b = partition_corpus(IDS, seed=7, tuning_frac=0.3)
    assert a == b


def test_partition_is_order_independent():
    a = partition_corpus(IDS, seed=7, tuning_frac=0.3)
    b = partition_corpus(list(reversed(IDS)), seed=7, tuning_frac=0.3)
    assert a == b


def test_partition_disjoint_and_covers_non_excluded():
    tuning, rater = partition_corpus(IDS, seed=3, tuning_frac=0.25)
    assert set(tuning).isdisjoint(rater)
    # Every id is accounted for exactly once (no exclusions here).
    assert set(tuning) | set(rater) == set(IDS)
    assert len(tuning) == round(0.25 * len(IDS))


def test_exclude_never_appears_in_rater_slice():
    exclude = {"img_000", "img_001", "img_002"}
    tuning, rater = partition_corpus(IDS, seed=5, tuning_frac=0.3, exclude=exclude)
    assert set(rater).isdisjoint(exclude)
    # The quarantined ids are dropped from the rater slice, never silently kept.
    assert set(tuning) | set(rater) | exclude == set(IDS)
    assert set(tuning).isdisjoint(rater)


def test_assert_disjoint_raises_on_overlap():
    with pytest.raises(ValueError):
        assert_disjoint(["a", "b"], ["b", "c"])
    # No raise on clean split.
    assert_disjoint(["a", "b"], ["c", "d"]) is None


def test_gold_eligible_bridges_returns_only_tuning_contained():
    tuning_ids = ["i0", "i1", "i2"]
    b_in = Bridge("mug", 2, ("i0", "i1"), (0, 1), True)
    b_out = Bridge("cup", 2, ("i1", "i9"), (0, 1), True)  # i9 not in tuning
    got = gold_eligible_bridges(tuning_ids, [b_in, b_out])
    assert [b.entity for b in got] == ["mug"]
