"""A1 verdict — the full pre-registered gate (Task 13), model-free.

The PRIMARY test is a two-sided binomial on the majority-collapsed engine wins
(``scipy.stats.binomtest``). Everything else is a gate or a reported diagnostic:
gold attention + manipulation-leak checks VOID the run; a below-chance win-rate
is a KILL; a PASS additionally requires ≥2 independent (low-overlap) winning
anchors under the hub ceiling and that the win is NOT carried by world-knowledge
provenance (§8 crit-6). A world-knowledge-carried significant result is reported
as a VLM-capability result, never a wedge PASS.

scipy/statsmodels are lazy-imported so the module stays importable without
torch (Task-17 guard). The GEE secondary is guarded against non-convergence /
perfect separation: it reports ``None`` rather than blocking or contradicting
the binomial.
"""

from __future__ import annotations

import math
from typing import Any

from .a1_types import A1Verdict

ANTI_SINGLETON_MIN_WINS = 2  # an anchor must win at least this many to count (§6)


def build_gee_long_table(
    rating_logs_by_rater: dict[str, list[dict[str, Any]]],
    never_displayed_key: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row per (rater, real comparison): ``engine_chosen`` in {0, 1} (§5.3).

    Gold trials are excluded. ``engine_chosen`` is 1 iff the rater's chosen card
    id equals the never-displayed engine card id for that comparison.
    """
    engine_by_cmp = {
        row["comparison_id"]: row["engine_anonymized_card_id"] for row in never_displayed_key
    }
    table: list[dict[str, Any]] = []
    for rater_id, rows in rating_logs_by_rater.items():
        for row in rows:
            if row.get("gold_trial"):
                continue
            cmp_id = row["comparison_id"]
            engine_chosen = int(row["chosen_anonymized_card_id"] == engine_by_cmp[cmp_id])
            table.append(
                {"rater_id": rater_id, "comparison_id": cmp_id, "engine_chosen": engine_chosen}
            )
    return table


def compute_novelty(week1_cards: list[dict[str, Any]], week2_cards: list[dict[str, Any]]) -> float:
    """Fraction of week-2 cards whose (entity, cluster-pair) signature is new (§5.7)."""
    if not week2_cards:
        return 0.0

    def sig(card: dict[str, Any]) -> tuple[str, tuple[int, ...]]:
        return (card["canonical_entity"], tuple(sorted(card["cluster_pair"])))

    week1_sigs = {sig(c) for c in week1_cards}
    novel = sum(1 for c in week2_cards if sig(c) not in week1_sigs)
    return novel / len(week2_cards)


def _independent_anchor_count(
    anchor_wins: dict[str, int], anchor_photo_sets: dict[str, set[str]]
) -> int:
    """Greedy count of winning anchors that are pairwise <50% (Jaccard) overlap."""
    candidates = sorted(
        (a for a, w in anchor_wins.items() if w >= ANTI_SINGLETON_MIN_WINS),
        key=lambda a: (-anchor_wins[a], a),
    )
    selected: list[str] = []
    for anchor in candidates:
        photos = anchor_photo_sets.get(anchor, set())
        independent = True
        for chosen in selected:
            other = anchor_photo_sets.get(chosen, set())
            union = photos | other
            jaccard = len(photos & other) / len(union) if union else 0.0
            if jaccard >= 0.5:
                independent = False
                break
        if independent:
            selected.append(anchor)
    return len(selected)


def _gee_intercept(long_table: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Intercept-only GEE logistic clustered by comparison (§5.3 secondary).

    Returns ``(intercept, p)`` or ``(None, None)`` on non-convergence / perfect
    separation — never raises, never blocks the binomial.
    """
    if not long_table:
        return None, None
    try:
        import numpy as np
        import statsmodels.api as sm

        endog = np.array([row["engine_chosen"] for row in long_table], dtype=float)
        exog = np.ones((len(long_table), 1))
        groups = [row["comparison_id"] for row in long_table]
        model = sm.GEE(
            endog,
            exog,
            groups=groups,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        )
        res = model.fit()
        intercept = float(res.params[0])
        p = float(res.pvalues[0])
        if math.isnan(intercept) or math.isnan(p):
            return None, None
        return intercept, p
    except Exception:
        return None, None


def _fleiss_kappa(per_rater_tallies: dict[str, tuple[int, int]] | None) -> float:
    """Fleiss' κ over per-comparison (engine, naive) vote counts; 0.0 if degenerate."""
    if not per_rater_tallies or len(per_rater_tallies) < 2:
        return 0.0
    try:
        import numpy as np
        from statsmodels.stats.inter_rater import fleiss_kappa

        table = np.array(list(per_rater_tallies.values()), dtype=float)
        kappa = float(fleiss_kappa(table))
        return 0.0 if math.isnan(kappa) else kappa
    except Exception:
        return 0.0


def compute_a1_verdict(
    *,
    n_c: int,
    engine_majority_wins: int,
    tier_alt: float,
    gold_total: int,
    gold_correct: int,
    gold_x: float,
    manip_guess_acc: float,
    manip_threshold: float = 0.70,
    anchor_wins: dict[str, int],
    anchor_photo_sets: dict[str, set[str]],
    hub_concentration: float,
    hub_ceiling: float = 0.40,
    world_knowledge_carried: bool = False,
    provenance_breakdown: dict[str, Any] | None = None,
    long_table: list[dict[str, Any]] | None = None,
    per_rater_tallies: dict[str, tuple[int, int]] | None = None,
    novelty: float | None = None,
) -> A1Verdict:
    """Adjudicate the pre-registered A1 gate (§8). See module docstring for order."""
    from scipy.stats import binomtest
    from statsmodels.stats.proportion import proportion_confint

    win_rate = engine_majority_wins / n_c if n_c else 0.0
    binom_p = binomtest(engine_majority_wins, n_c, 0.5, alternative="two-sided").pvalue
    significant = binom_p < 0.05

    gold_ok = gold_total > 0 and gold_correct / gold_total >= gold_x
    manip_ok = manip_guess_acc < manip_threshold
    independent_anchors = _independent_anchor_count(anchor_wins, anchor_photo_sets)
    anti_singleton_ok = independent_anchors >= 2 and hub_concentration <= hub_ceiling
    underpowered = win_rate < tier_alt

    wilson_low, wilson_high = proportion_confint(engine_majority_wins, n_c, method="wilson")
    cohen_h = abs(2 * math.asin(math.sqrt(win_rate)) - 2 * math.asin(math.sqrt(0.5)))
    gee_intercept, gee_p = _gee_intercept(long_table or [])
    fleiss = _fleiss_kappa(per_rater_tallies)

    details: dict[str, Any] = {
        "win_rate": win_rate,
        "significant": significant,
        "gold_ok": gold_ok,
        "manip_ok": manip_ok,
        "independent_anchors": independent_anchors,
        "anti_singleton_ok": anti_singleton_ok,
        "underpowered_vs_tier_alt": underpowered,
    }

    if not gold_ok or not manip_ok:
        verdict = "VOID"
        details["reason"] = "gold attention floor breached" if not gold_ok else "manipulation leak"
    elif win_rate < 0.5:
        verdict = "KILL"
        details["reason"] = "naive baseline wins the majority"
    elif significant and anti_singleton_ok and not world_knowledge_carried:
        verdict = "PASS"
        details["reason"] = "significant wedge win, diverse anchors, non-world-knowledge"
    else:
        verdict = "INCONCLUSIVE"
        if not significant:
            details["reason"] = "underpowered" if underpowered else "not significant"
        elif not anti_singleton_ok:
            details["reason"] = "singleton/hub-carried; anti-singleton gate failed"
        elif world_knowledge_carried:
            details["reason"] = "significant but world-knowledge carried"

    if world_knowledge_carried and significant:
        details["world_knowledge_note"] = (
            "VLM-capability result (world-knowledge provenance), not a wedge PASS"
        )

    return A1Verdict(
        verdict=verdict,
        binom_p=float(binom_p),
        binom_k=engine_majority_wins,
        n_c=n_c,
        tier_alt=tier_alt,
        wilson_low=float(wilson_low),
        wilson_high=float(wilson_high),
        cohen_h=float(cohen_h),
        fleiss_kappa=fleiss,
        gee_intercept=gee_intercept,
        gee_p=gee_p,
        world_knowledge_carried=world_knowledge_carried,
        provenance_breakdown=provenance_breakdown or {},
        novelty=novelty,
        details=details,
    )
