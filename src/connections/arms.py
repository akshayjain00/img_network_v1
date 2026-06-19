from __future__ import annotations

import numpy as np

from src.build_graph import build_similarity_edges
from src.connections.engine import folder_of
from src.connections.types import (
    Connection,
    ConnectionParams,
    Evidence,
    MetaRecord,
    Metrics,
)


def _suppressed_cross_folder_pairs(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
) -> list[tuple[str, str, float]]:
    folder = {m["image_id"]: folder_of(m["relative_path"]) for m in metadata}
    # top_k fan-out generous so suppression doesn't starve the arm; threshold = bridge_low floor.
    edges = build_similarity_edges(
        image_ids, embeddings, top_k=len(image_ids), threshold=params.bridge_low
    )
    out: list[tuple[str, str, float]] = []
    for a, b, w in edges:
        if folder[a] == folder[b]:
            continue  # same-folder suppression
        if w >= params.near_dup:
            continue  # near-dup suppression
        out.append((a, b, w))  # already weight-desc, canonical, deduped
    return out


def naive_distinct_count(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
) -> int:
    return len(_suppressed_cross_folder_pairs(image_ids, embeddings, metadata, params))


def build_naive_arm(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
    *,
    k: int = 15,
) -> list[Connection]:
    pairs = _suppressed_cross_folder_pairs(image_ids, embeddings, metadata, params)[:k]
    arm: list[Connection] = []
    for n, (a, b, w) in enumerate(pairs, start=1):
        members = sorted([a, b])
        arm.append(
            Connection(
                id=f"naive_{n:04d}",
                type="bridge",
                label="naive",
                member_image_ids=members,
                representative_image_ids=members,
                score=round(float(w), 6),
                evidence=Evidence(
                    rationale=f"naive cosine {w:.3f}",
                    metrics=Metrics(
                        coherence=round(float(w), 6),
                        surprise=1.0,
                        n_folders=2,
                        captured_at_span_days=None,
                    ),
                ),
            )
        )
    return arm


def build_random_arm(metadata: list[MetaRecord], *, n: int = 15, seed: int = 7) -> list[Connection]:
    by_folder: dict[str, list[str]] = {}
    for m in metadata:
        by_folder.setdefault(folder_of(m["relative_path"]), []).append(m["image_id"])
    folders = sorted(f for f, ids in by_folder.items() if ids)
    rng = np.random.RandomState(seed)
    seen: set[tuple[str, str]] = set()
    arm: list[Connection] = []
    attempts = 0
    while len(arm) < n and attempts < n * 200 and len(folders) >= 2:
        attempts += 1
        fa, fb = rng.choice(len(folders), size=2, replace=False)
        a = by_folder[folders[fa]][rng.randint(len(by_folder[folders[fa]]))]
        b = by_folder[folders[fb]][rng.randint(len(by_folder[folders[fb]]))]
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        members = sorted([a, b])
        arm.append(
            Connection(
                id=f"random_{len(arm) + 1:04d}",
                type="bridge",
                label="random",
                member_image_ids=members,
                representative_image_ids=members,
                score=0.0,
                evidence=Evidence(
                    rationale="random cross-folder control",
                    metrics=Metrics(0.0, 1.0, 2, None),
                ),
            )
        )
    return arm


def compute_gate_a_verdict(
    *,
    engine_valuable: int,
    engine_wrong: int,
    naive_valuable: int,
    random_valuable: int,
    naive_distinct_cards: int,
    n_per_arm: int = 15,
) -> str:
    # Down-match: thresholds are pre-registered for N=15 and never rescaled (spec §3.2).
    if naive_distinct_cards < 10:
        return "INCONCLUSIVE"
    beats_random = engine_valuable >= random_valuable + 2  # pre-registered margin (§13.1)
    beats_naive = engine_valuable > naive_valuable
    if engine_valuable < 2 or not beats_random or not beats_naive:
        return "KILL"
    if engine_valuable >= 3 and engine_wrong <= 5 and beats_random and beats_naive:
        return "PASS"
    return "TUNE_ONCE"
