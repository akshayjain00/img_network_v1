"""Task 13: A1 verdict — binomial primary + GEE secondary + gates + diagnostics.

The `_v(**kw)` table (modelled on A0's arms test) pins the ordered gate logic
(VOID -> KILL -> PASS -> INCONCLUSIVE) around a LEGITIMATE base tier (n_c=30,
24 wins -> binom p≈0.0014). Separate tests cover the GEE long-table producer,
the reported diagnostics, and the §5.7 novelty fraction.
"""

from __future__ import annotations

from typing import Any

from src.connections.a1_verdict import (
    build_gee_long_table,
    compute_a1_verdict,
    compute_novelty,
)


def _v(**kw: Any) -> str:
    base: dict[str, Any] = dict(
        n_c=30,
        engine_majority_wins=24,
        tier_alt=0.75,
        gold_total=4,
        gold_correct=4,
        gold_x=0.90,
        manip_guess_acc=0.5,
        anchor_wins={"a": 12, "b": 12},
        anchor_photo_sets={"a": {"i1"}, "b": {"i2"}},
        hub_concentration=0.3,
        world_knowledge_carried=False,
    )
    base.update(kw)
    return compute_a1_verdict(**base).verdict


def test_pass_at_legit_tier():
    assert _v() == "PASS"


def test_not_significant():
    assert _v(engine_majority_wins=17) == "INCONCLUSIVE"


def test_kill_when_naive_wins_real():
    assert _v(engine_majority_wins=10) == "KILL"


def test_void_on_gold_fail():
    assert _v(gold_correct=2) == "VOID"


def test_void_on_manipulation_leak():
    assert _v(manip_guess_acc=0.75) == "VOID"


def test_anti_singleton_fail():
    assert _v(anchor_wins={"a": 24}, anchor_photo_sets={"a": {"i1"}}) != "PASS"


def test_world_knowledge_carried_is_not_a_wedge_pass():
    v = compute_a1_verdict(
        n_c=30,
        engine_majority_wins=24,
        tier_alt=0.75,
        gold_total=4,
        gold_correct=4,
        gold_x=0.90,
        manip_guess_acc=0.5,
        anchor_wins={"a": 12, "b": 12},
        anchor_photo_sets={"a": {"i1"}, "b": {"i2"}},
        hub_concentration=0.3,
        world_knowledge_carried=True,
    )
    assert v.verdict != "PASS"
    assert "VLM-capability" in v.details.get("world_knowledge_note", "")


# --- producers / diagnostics ---

KEY = [
    {"comparison_id": "cmp_0000", "engine_anonymized_card_id": "card_0003", "left_right_seed": 0},
    {"comparison_id": "cmp_0001", "engine_anonymized_card_id": "card_0007", "left_right_seed": 1},
    {"comparison_id": "cmp_0002", "engine_anonymized_card_id": "card_0009", "left_right_seed": 0},
]


def test_build_gee_long_table_excludes_gold_and_maps_engine_chosen():
    logs = {
        "r1": [
            {
                "comparison_id": "cmp_0000",
                "chosen_anonymized_card_id": "card_0003",
                "gold_trial": False,
            },
            {
                "comparison_id": "cmp_0001",
                "chosen_anonymized_card_id": "card_0002",
                "gold_trial": False,
            },
            {
                "comparison_id": "cmp_0002",
                "chosen_anonymized_card_id": "card_0009",
                "gold_trial": True,
            },
        ]
    }
    table = build_gee_long_table(logs, KEY)
    # gold comparison cmp_0002 dropped; two real rows remain.
    assert len(table) == 2
    by_cmp = {row["comparison_id"]: row["engine_chosen"] for row in table}
    assert by_cmp["cmp_0000"] == 1  # chose the engine card
    assert by_cmp["cmp_0001"] == 0  # chose the naive card
    assert all(row["rater_id"] == "r1" for row in table)


def _passing_kwargs() -> dict[str, Any]:
    return dict(
        n_c=30,
        engine_majority_wins=24,
        tier_alt=0.75,
        gold_total=4,
        gold_correct=4,
        gold_x=0.90,
        manip_guess_acc=0.5,
        anchor_wins={"a": 12, "b": 12},
        anchor_photo_sets={"a": {"i1"}, "b": {"i2"}},
        hub_concentration=0.3,
        world_knowledge_carried=False,
    )


def test_gee_intercept_sign_on_known_table():
    # 3 raters x 20 comparisons, ~85% engine-chosen with SCATTERED per-rater
    # noise (never perfect within-comparison agreement, which would blow up the
    # exchangeable correlation) -> positive, significant intercept.
    table = []
    idx = 0
    for c in range(20):
        for r in ("r1", "r2", "r3"):
            chosen = 0 if idx % 7 == 0 else 1  # ~1/7 dissent, scattered across raters
            table.append({"rater_id": r, "comparison_id": f"cmp_{c:04d}", "engine_chosen": chosen})
            idx += 1
    v = compute_a1_verdict(long_table=table, **_passing_kwargs())
    assert v.gee_intercept is not None
    assert v.gee_intercept > 0
    assert v.gee_p is not None and v.gee_p < 0.1


def test_diagnostics_present():
    tallies = {
        "cmp_0000": (3, 0),
        "cmp_0001": (2, 1),
        "cmp_0002": (3, 0),
        "cmp_0003": (1, 2),
    }
    v = compute_a1_verdict(per_rater_tallies=tallies, **_passing_kwargs())
    assert v.wilson_low <= v.wilson_high
    assert v.cohen_h >= 0
    assert -1 <= v.fleiss_kappa <= 1


def test_novelty_over_two_fixture_card_sets():
    week1 = [
        {"canonical_entity": "mug", "cluster_pair": (0, 1)},
        {"canonical_entity": "bag", "cluster_pair": (1, 2)},
    ]
    week2 = [
        {"canonical_entity": "mug", "cluster_pair": (0, 1)},  # seen in week1
        {"canonical_entity": "bag", "cluster_pair": (1, 2)},  # seen in week1
        {"canonical_entity": "cap", "cluster_pair": (2, 3)},  # novel
        {"canonical_entity": "mug", "cluster_pair": (2, 3)},  # novel (new pair)
    ]
    assert compute_novelty(week1, week2) == 0.5
