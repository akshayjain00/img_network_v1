"""Task 9: diversity re-ranker (MMR, full entity-overlap Jaccard) — model-free.

These tests pin the §3.4 contract: ``sim`` is the Jaccard of the two bridges'
FULL member-entity sets (not just the anchor), and ``mmr_rerank`` greedily
maximizes ``lam*surprise(i) - (1-lam)*max_{j in S} sim(i, j)`` so the surfaced
set is not dominated by one hub entity / cluster-pair — the exact A0
2-hubs -> 8/15 failure (see docs/superpowers/gate-a-verdict.md §5.3).

``hub_concentration(_, by="entity")`` measures the largest share of the selected
set that carries any single MEMBER entity (the MMR overlap basis) — the anchor
alone is a poor hub signal because every bridge has a distinct anchor. The
module is in the Task-17 model-free guard list: it must import without torch.
"""

from __future__ import annotations

import subprocess
import sys

from src.connections.a1_types import Bridge, ScoredBridge
from src.connections.diversity import (
    entity_overlap_sim,
    hub_concentration,
    mmr_rerank,
)


def _sb(
    entity: str,
    surprise: float,
    member_entities: tuple[str, ...],
    cluster_ids: tuple[int, ...] = (0, 1),
) -> ScoredBridge:
    """A minimal ScoredBridge whose only ranking-relevant fields are set."""
    bridge = Bridge(
        entity=entity,
        df=len(member_entities),
        image_ids=(f"{entity}_i0", f"{entity}_i1"),
        cluster_ids=cluster_ids,
        identity_meaningful=True,
        member_entities=member_entities,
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


# --- entity_overlap_sim: Jaccard over full member-entity sets (§3.4) ---


def test_entity_overlap_is_jaccard_over_full_member_sets():
    a = _sb("a", 0.5, ("a", "b", "c"))
    b = _sb("b", 0.5, ("b", "c", "d"))
    # |{b,c}| / |{a,b,c,d}| = 2/4
    assert entity_overlap_sim(a, b) == 0.5


def test_entity_overlap_disjoint_is_zero_identical_is_one():
    a = _sb("a", 0.5, ("a", "x"))
    b = _sb("b", 0.5, ("b", "y"))
    same = _sb("c", 0.5, ("a", "x"))
    assert entity_overlap_sim(a, b) == 0.0
    assert entity_overlap_sim(a, same) == 1.0


def test_entity_overlap_both_empty_is_zero():
    a = _sb("a", 0.5, ())
    b = _sb("b", 0.5, ())
    assert entity_overlap_sim(a, b) == 0.0


# --- mmr_rerank core invariants ---


def test_mmr_position0_is_max_surprise():
    scored = [
        _sb("a", 0.30, ("a",)),
        _sb("b", 0.91, ("b",)),
        _sb("c", 0.50, ("c",)),
    ]
    selected = mmr_rerank(scored, top_k=3)
    assert selected[0].surprise == max(s.surprise for s in scored)
    assert selected[0].bridge.entity == "b"


def test_mmr_respects_top_k_and_is_deterministic():
    scored = [_sb(f"e{k}", 0.9 - 0.01 * k, (f"e{k}",)) for k in range(8)]
    once = mmr_rerank(scored, top_k=4)
    twice = mmr_rerank(scored, top_k=4)
    assert len(once) == 4
    assert [s.bridge.entity for s in once] == [s.bridge.entity for s in twice]


def test_mmr_top_k_larger_than_pool_returns_whole_pool():
    scored = [_sb("a", 0.9, ("a",)), _sb("b", 0.8, ("b",))]
    assert len(mmr_rerank(scored, top_k=10)) == 2


# --- the A0 failure: 2 hubs -> 8/15 domination, broken by MMR ---


def test_mmr_breaks_a0_two_hub_domination():
    # 4 "hub" bridges all carry the shared hub-entity H (near-duplicates), plus
    # 4 genuinely diverse bridges. A naive top-5-by-surprise would pick 4 of the
    # hub bridges (H share = 4/5 = 0.80). MMR must diversify so H's share of the
    # selected set stays <= the 0.40 ceiling (§3.3 / §8 crit-4).
    hubs = [
        _sb("h1", 0.90, ("H", "h1")),
        _sb("h2", 0.85, ("H", "h2")),
        _sb("h3", 0.84, ("H", "h3")),
        _sb("h4", 0.83, ("H", "h4")),
    ]
    diverse = [
        _sb("d1", 0.80, ("d1",)),
        _sb("d2", 0.79, ("d2",)),
        _sb("d3", 0.78, ("d3",)),
        _sb("d4", 0.77, ("d4",)),
    ]
    scored = hubs + diverse

    # Sanity: the naive baseline this guards against really does over-concentrate.
    naive_top5 = sorted(scored, key=lambda s: -s.surprise)[:5]
    assert hub_concentration(naive_top5, by="entity") > 0.40

    selected = mmr_rerank(scored, top_k=5)
    assert selected[0].surprise == max(s.surprise for s in scored)
    assert hub_concentration(selected, by="entity") <= 0.40


def test_full_entity_overlap_penalizes_shared_secondary_entities():
    # Two high-surprise bridges with DIFFERENT anchors but 3 shared member
    # entities (x, y, z); a lower-surprise but disjoint bridge must be preferred
    # for the second slot because the full-set overlap penalizes the near-dup.
    a = _sb("a", 0.90, ("a", "x", "y", "z"))
    b = _sb("b", 0.88, ("b", "x", "y", "z"))  # Jaccard(a,b) = 3/5 = 0.6
    c = _sb("c", 0.70, ("c",))  # disjoint from both
    selected = mmr_rerank([a, b, c], top_k=2)
    entities = [s.bridge.entity for s in selected]
    assert entities == ["a", "c"]
    assert "b" not in entities


# --- hub_concentration by entity vs cluster-pair ---


def test_hub_concentration_entity_and_cluster():
    selected = [
        _sb("a", 0.9, ("H", "a"), cluster_ids=(0, 1)),
        _sb("b", 0.8, ("H", "b"), cluster_ids=(0, 1)),
        _sb("c", 0.7, ("c",), cluster_ids=(2, 3)),
        _sb("d", 0.6, ("d",), cluster_ids=(4, 5)),
    ]
    # H is in 2/4 selected -> 0.5; the (0,1) cluster-pair is also 2/4 -> 0.5.
    assert hub_concentration(selected, by="entity") == 0.5
    assert hub_concentration(selected, by="cluster") == 0.5


def test_hub_concentration_empty_is_zero():
    assert hub_concentration([], by="entity") == 0.0


def test_diversity_module_is_model_free():
    code = (
        "import src.connections.diversity, sys; "
        "assert 'torch' not in sys.modules, sorted(sys.modules)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
