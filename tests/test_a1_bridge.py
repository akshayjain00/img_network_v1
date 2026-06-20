"""Task 5: bridge detector (detection floor) — model-free, pure dict/set logic.

These tests pin the brief's DETECTION FLOOR contract (§12.2#5): an entity is
emitted as a ``Bridge`` iff ``df >= 2``, ``df < common_ceiling * n_photos``
(STRICT less-than), and it spans ``>= 2`` distinct clusters each with
``cluster_sizes[cid] >= min_cluster_members`` (noise ``-1`` never qualifies).
``identity_meaningful`` is set from ``identity_fn``. Output is sorted by entity.

PASS-eligibility (the §3.3 >=3-clusters-OR-percentile rule) is explicitly NOT
decided here — that is the Task 6 scorer's job. The module is in the Task-17
model-free guard list: it must import without torch/numpy/sklearn.

Fixtures use clean, unambiguous ceilings (e.g. ``n_photos=100`` -> ceiling 10)
so the intended bridge clearly clears the ceiling and the suppressed entity
clearly exceeds it.
"""

from __future__ import annotations

import subprocess
import sys

from src.connections.bridge import detect_bridges


def test_mug_bridges_vase_single_cluster_dropped_sky_ceiling_suppressed():
    # n_photos=100 -> ceiling = 10 (strict). df=2 (mug) and df=3 (sky) both clear it,
    # so this test isolates the cluster-count floor, not the ceiling:
    #   mug:  imgs {i0,i2} -> clusters {0,2}, both size>=3  -> 2 distinct qualifying -> KEEP
    #   sky:  imgs {i0,i1,i2} -> clusters {0,1,2}, df=3 < ceiling 10 -> KEEP
    #   vase: imgs {i1} -> df=1 < 2                                  -> DROP (below df floor)
    e2i = {"mug": {"i0", "i2"}, "sky": {"i0", "i1", "i2"}, "vase": {"i1"}}
    i2c = {"i0": 0, "i1": 1, "i2": 2}
    sizes = {0: 3, 1: 3, 2: 3}
    names = {
        b.entity
        for b in detect_bridges(
            e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100, common_ceiling=0.1
        )
    }
    assert names == {"mug", "sky"}
    assert "vase" not in names  # df=1 is below the df>=2 floor


def test_single_qualifying_cluster_dropped():
    # box spans only ONE distinct cluster (0); it never reaches >=2 distinct clusters.
    e2i = {"box": {"i0", "i1"}}
    i2c = {"i0": 0, "i1": 0}
    sizes = {0: 5}
    assert detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100) == []


def test_small_cluster_does_not_qualify():
    # lamp spans clusters {0,1} but cluster 1 has only 2 members (< min_cluster_members=3),
    # so only ONE cluster qualifies -> dropped.
    e2i = {"lamp": {"i0", "i9"}}
    i2c = {"i0": 0, "i9": 1}
    sizes = {0: 4, 1: 2}
    assert detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100) == []


def test_noise_cluster_never_qualifies():
    # plant touches a real cluster (0) and a noise row (-1). Noise is never a
    # participating cluster, so only ONE qualifying cluster -> dropped.
    e2i = {"plant": {"i0", "i2"}}
    i2c = {"i0": 0, "i2": -1}
    sizes = {0: 3, -1: 7}
    assert detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100) == []


def test_common_entity_ceiling_strict():
    # hand has df=5; ceiling = 0.1 * 40 = 4.0; 5 >= 4 -> suppressed (strict <).
    e2i = {"hand": {f"i{k}" for k in range(5)}}
    i2c = {f"i{k}": k % 2 for k in range(5)}
    assert (
        detect_bridges(
            e2i, i2c, {0: 3, 1: 3}, identity_fn=lambda e: True, n_photos=40, common_ceiling=0.1
        )
        == []
    )


def test_ceiling_is_strict_less_than():
    # df exactly equal to the ceiling is suppressed: df=2, ceiling = 0.1*20 = 2.0; 2 < 2 is False.
    e2i = {"rim": {"i0", "i1"}}
    i2c = {"i0": 0, "i1": 1}
    sizes = {0: 3, 1: 3}
    assert (
        detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=20, common_ceiling=0.1)
        == []
    )
    # Bump n_photos so the ceiling (10) is strictly above df=2 -> now kept.
    kept = detect_bridges(
        e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100, common_ceiling=0.1
    )
    assert {b.entity for b in kept} == {"rim"}


def test_carries_cluster_and_image_ids_and_identity_flag():
    b = detect_bridges(
        {"mug": {"i0", "i2"}},
        {"i0": 0, "i2": 2},
        {0: 3, 2: 3},
        identity_fn=lambda e: True,
        n_photos=100,
    )[0]
    assert set(b.cluster_ids) == {0, 2}
    assert set(b.image_ids) == {"i0", "i2"}
    assert b.df == 2
    assert b.identity_meaningful is True


def test_identity_flag_from_identity_fn():
    # identity_meaningful mirrors identity_fn(entity) exactly.
    e2i = {"mug": {"i0", "i2"}, "Porter": {"i0", "i2"}}
    i2c = {"i0": 0, "i2": 2}
    sizes = {0: 3, 2: 3}
    bridges = detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: e == "Porter", n_photos=100)
    flags = {b.entity: b.identity_meaningful for b in bridges}
    assert flags == {"Porter": True, "mug": False}


def test_output_sorted_by_entity_deterministic():
    e2i = {"zebra": {"i0", "i2"}, "apple": {"i0", "i2"}, "mango": {"i0", "i2"}}
    i2c = {"i0": 0, "i2": 1}
    sizes = {0: 3, 1: 3}
    bridges = detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100)
    assert [b.entity for b in bridges] == ["apple", "mango", "zebra"]


def test_only_qualifying_cluster_ids_carried():
    # cone touches clusters {0,1,2}: 1 is too small (2 members), 2 is noise-sized but real.
    # Qualifying clusters are those with size>=3 -> {0,2}. cluster 1 must be excluded.
    e2i = {"cone": {"i0", "i1", "i2"}}
    i2c = {"i0": 0, "i1": 1, "i2": 2}
    sizes = {0: 3, 1: 2, 2: 3}
    b = detect_bridges(e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=100)[0]
    assert set(b.cluster_ids) == {0, 2}  # small cluster 1 excluded from carried ids
    assert set(b.image_ids) == {"i0", "i1", "i2"}  # all of the entity's images carried


def test_bridge_module_is_model_free():
    code = (
        "import src.connections.bridge, sys; "
        "assert 'torch' not in sys.modules, sorted(sys.modules); "
        "assert 'numpy' not in sys.modules, sorted(sys.modules); "
        "assert 'sklearn' not in sys.modules, sorted(sys.modules)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
