"""Corpus tuning ⟂ rater partition (Task 19 / Checker C1) — model-free.

The pre-registration is only valid if the slice used to freeze thresholds, the
canonical map, and the gold pairs (the TUNING slice) is provably disjoint from
the slice that is bridged, matched, and rated (the RATER slice). Otherwise the
freeze is a same-data fit — the forking-paths hole A0 was killed for (§12.4).

The split is deterministic under ``seed`` and order-independent (the ids are
sorted before the seeded shuffle). The A0-seen ids (``exclude``) are quarantined
from the rater slice (Checker H7); they may still land in the tuning slice.
Pure ``random.Random`` + set logic — no torch/numpy.
"""

from __future__ import annotations

import random
from collections.abc import Set as AbstractSet

from .a1_types import Bridge


def partition_corpus(
    image_ids: list[str],
    *,
    seed: int,
    tuning_frac: float,
    exclude: AbstractSet[str] = frozenset(),
) -> tuple[list[str], list[str]]:
    """Split ``image_ids`` into ``(tuning_ids, rater_ids)`` — disjoint, seeded.

    The ids are sorted then shuffled with ``random.Random(seed)`` so the result
    is deterministic and independent of the input order. The first
    ``round(tuning_frac * n)`` shuffled ids form the tuning slice; the remainder
    form the rater slice, with any ``exclude`` id removed from it (quarantine).
    """
    shuffled = sorted(set(image_ids))
    random.Random(seed).shuffle(shuffled)

    cut = round(tuning_frac * len(shuffled))
    tuning = shuffled[:cut]
    rater = [iid for iid in shuffled[cut:] if iid not in exclude]
    return tuning, rater


def assert_disjoint(tuning_ids: list[str], rater_ids: list[str]) -> None:
    """Raise if the tuning and rater slices share any id."""
    overlap = set(tuning_ids) & set(rater_ids)
    if overlap:
        raise ValueError(f"tuning and rater slices overlap: {sorted(overlap)}")


def gold_eligible_bridges(tuning_ids: list[str], all_bridges: list[Bridge]) -> list[Bridge]:
    """Bridges whose member images lie entirely within the tuning slice (§5.5)."""
    tuning = set(tuning_ids)
    return [b for b in all_bridges if set(b.image_ids) <= tuning]
