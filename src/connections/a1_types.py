"""Single source of truth for all A1 shared shapes.

Every later A1 task imports these dataclasses/TypedDicts unchanged: the field
names, types, and the ``to_dict()``/``public()`` key sets are CONTRACTS (spec
§5.1a public views, §12.4 config, §12.6 payload). This module stays model-free
(pure dataclasses/TypedDicts — no torch/numpy/sklearn).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

A1_SCHEMA_VERSION = "a1-1.0"


class OcrSpan(TypedDict):
    text: str
    conf: float
    bbox: list[float]


class EntityRecord(TypedDict):
    image_id: str
    entities: list[str]
    ocr_text: list[OcrSpan]


@dataclass(frozen=True)
class Bridge:
    entity: str
    df: int
    image_ids: tuple[str, ...]
    cluster_ids: tuple[int, ...]
    identity_meaningful: bool
    # Sorted union of the canonical entities appearing across this bridge's
    # member images (the anchor plus co-occurring entities). This is the basis
    # for the §3.4 MMR entity-overlap vector; it is NOT part of the locked
    # ``ScoredBridge.to_dict`` payload (§12.6) and defaults to empty so the
    # 5-arg positional construction used by the earlier tasks/tests still holds.
    member_entities: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoredBridge:
    bridge: Bridge
    rarity: float
    rarity_norm: float
    context_distance: float
    dist_norm: float
    surprise: float
    provenance: str
    pass_eligible: bool

    def to_dict(self) -> dict[str, Any]:
        # Locked CLI/JSON payload contract (§12.6): exactly these 12 keys,
        # label == bridge.entity, cluster_ids/image_ids serialized as lists.
        return {
            "label": self.bridge.entity,
            "df": self.bridge.df,
            "rarity": self.rarity,
            "rarity_norm": self.rarity_norm,
            "context_distance": self.context_distance,
            "dist_norm": self.dist_norm,
            "surprise": self.surprise,
            "provenance": self.provenance,
            "cluster_ids": list(self.bridge.cluster_ids),
            "image_ids": list(self.bridge.image_ids),
            "identity_meaningful": self.bridge.identity_meaningful,
            "pass_eligible": self.pass_eligible,
        }


@dataclass(frozen=True)
class MatchedPair:
    engine: ScoredBridge
    naive_group: dict[str, Any]
    engine_image_ids: tuple[str, ...]
    naive_image_ids: tuple[str, ...]
    covariate_distance: float


@dataclass(frozen=True)
class Card:
    anonymized_card_id: str
    thumbnail_paths: tuple[str, ...]
    image_ids: tuple[str, ...]
    display_label: str

    def public(self) -> dict[str, Any]:
        # Blinding invariant (§5.1a): only the public keys are ever serialized;
        # image_ids and display_label are internal-only and never exposed.
        return {
            "anonymized_card_id": self.anonymized_card_id,
            "thumbnail_paths": list(self.thumbnail_paths),
        }


@dataclass(frozen=True)
class Comparison:
    comparison_id: str
    gold_trial: bool
    cards: tuple[Card, Card]

    def public(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "gold_trial": self.gold_trial,
            "cards": [card.public() for card in self.cards],
        }


@dataclass(frozen=True)
class FrozenConfig:
    seed: int
    hdbscan_min_cluster_size: int = 3
    hdbscan_min_samples: int = 1
    common_ceiling: float = 0.1
    min_cluster_members: int = 3
    min_pass_clusters: int = 3
    percentile_rank_P: int = 80
    hub_ceiling: float = 0.40
    mmr_lambda: float = 0.5
    naive_top_k: int = 10
    ocr_conf_floor: float = 0.5
    gold_k: int = 4
    gold_x: float = 0.90
    manip_threshold: float = 0.70
    novelty_floor: float = 0.50
    # n_c/tier_alt/tier_power are the OUTPUT of the Task 8 fork, populated in
    # Task 10; they default to 0 here.
    n_c: int = 0
    tier_alt: float = 0.0
    tier_power: float = 0.0
    fuzz_ratio: int = 90

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "hdbscan_min_cluster_size": self.hdbscan_min_cluster_size,
            "hdbscan_min_samples": self.hdbscan_min_samples,
            "common_ceiling": self.common_ceiling,
            "min_cluster_members": self.min_cluster_members,
            "min_pass_clusters": self.min_pass_clusters,
            "percentile_rank_P": self.percentile_rank_P,
            "hub_ceiling": self.hub_ceiling,
            "mmr_lambda": self.mmr_lambda,
            "naive_top_k": self.naive_top_k,
            "ocr_conf_floor": self.ocr_conf_floor,
            "gold_k": self.gold_k,
            "gold_x": self.gold_x,
            "manip_threshold": self.manip_threshold,
            "novelty_floor": self.novelty_floor,
            "n_c": self.n_c,
            "tier_alt": self.tier_alt,
            "tier_power": self.tier_power,
            "fuzz_ratio": self.fuzz_ratio,
        }


@dataclass(frozen=True)
class A1Verdict:
    verdict: str
    binom_p: float
    binom_k: int
    n_c: int
    tier_alt: float
    wilson_low: float
    wilson_high: float
    cohen_h: float
    fleiss_kappa: float
    gee_intercept: float | None
    gee_p: float | None
    world_knowledge_carried: bool
    provenance_breakdown: dict[str, Any]
    novelty: float | None
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "binom_p": self.binom_p,
            "binom_k": self.binom_k,
            "n_c": self.n_c,
            "tier_alt": self.tier_alt,
            "wilson_low": self.wilson_low,
            "wilson_high": self.wilson_high,
            "cohen_h": self.cohen_h,
            "fleiss_kappa": self.fleiss_kappa,
            "gee_intercept": self.gee_intercept,
            "gee_p": self.gee_p,
            "world_knowledge_carried": self.world_knowledge_carried,
            "provenance_breakdown": self.provenance_breakdown,
            "novelty": self.novelty,
            "details": self.details,
        }
