"""Diversity re-ranker (Task 9) — model-free MMR over full entity-overlap.

The surprise scorer (Task 6) ranks bridges independently, so a set of
near-duplicate bridges that all share one hub entity / cluster-pair can dominate
the top-k — the exact A0 failure where 2 hub photos anchored 8 of 15 surfaced
cards (docs/superpowers/gate-a-verdict.md §5.3). Maximal Marginal Relevance
(§3.4) fixes this by trading off surprise against redundancy::

    next = argmax_i [ lam * surprise(i) - (1 - lam) * max_{j in S} sim(i, j) ]

with ``sim`` the Jaccard of the two bridges' FULL member-entity sets (not just
the anchor), so two bridges that co-occur many of the same entities penalize
each other even when their anchors differ. The re-ranker is applied to BOTH
arms (§3.4) so the baseline is treated identically. Everything here is a pure
function of the passed :class:`ScoredBridge` list — deterministic, no global
RNG, and (Task-17 guard) importable without torch.

``sim`` is symmetric and the greedy selection breaks ties by ``(-surprise,
entity)`` so the output is fully reproducible.
"""

from __future__ import annotations

from .a1_types import ScoredBridge


def entity_overlap_sim(a: ScoredBridge, b: ScoredBridge) -> float:
    """Jaccard similarity of the two bridges' full member-entity sets (§3.4).

    ``|A & B| / |A | B|``. Two bridges with no shared member entity score 0.0;
    identical member sets score 1.0. If both sets are empty the union is empty
    and the similarity is defined as 0.0 (no overlap to penalize).
    """
    set_a = set(a.bridge.member_entities)
    set_b = set(b.bridge.member_entities)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def mmr_rerank(
    scored: list[ScoredBridge],
    *,
    top_k: int,
    lam: float = 0.5,
) -> list[ScoredBridge]:
    """Greedy MMR selection of up to ``top_k`` bridges (§3.4).

    The first pick is always the maximum-surprise bridge (the selected set is
    empty, so the redundancy term is 0). Each subsequent pick maximizes
    ``lam * surprise - (1 - lam) * max_sim_to_selected``. Deterministic: ties on
    the MMR score fall back to higher surprise then lexicographic entity.
    """
    remaining = list(scored)
    selected: list[ScoredBridge] = []

    while remaining and len(selected) < top_k:
        # Pick the candidate with the largest MMR score; ties break toward
        # higher surprise, then the lexicographically smaller entity. Encoding
        # the objective as a min over (-mmr, -surprise, entity) keeps the whole
        # rule deterministic in one homogeneous key.
        def mmr_key(cand: ScoredBridge) -> tuple[float, float, str]:
            redundancy = max(
                (entity_overlap_sim(cand, s) for s in selected),
                default=0.0,
            )
            mmr = lam * cand.surprise - (1.0 - lam) * redundancy
            return (-mmr, -cand.surprise, cand.bridge.entity)

        best = min(remaining, key=mmr_key)
        selected.append(best)
        remaining.remove(best)

    return selected


def hub_concentration(selected: list[ScoredBridge], *, by: str = "entity") -> float:
    """Largest share of ``selected`` carrying a single hub, in ``[0, 1]``.

    ``by="entity"`` groups by MEMBER entity (the MMR overlap basis): the max, over
    every entity appearing in any selected bridge, of the fraction of selected
    bridges whose ``member_entities`` contain it. ``by="cluster"`` groups by the
    bridge's cluster-pair (its sorted ``cluster_ids``). Empty input -> 0.0.
    """
    if not selected:
        return 0.0

    counts: dict[object, int] = {}
    if by == "entity":
        for sb in selected:
            for ent in set(sb.bridge.member_entities):
                counts[ent] = counts.get(ent, 0) + 1
    elif by == "cluster":
        for sb in selected:
            key = tuple(sorted(sb.bridge.cluster_ids))
            counts[key] = counts.get(key, 0) + 1
    else:  # pragma: no cover - guarded by the public API
        raise ValueError(f"by must be 'entity' or 'cluster', got {by!r}")

    if not counts:
        return 0.0
    return max(counts.values()) / len(selected)
