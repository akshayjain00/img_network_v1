"""Task 10: full-path determinism — the scoring pipeline is byte-reproducible.

Runs the whole in-memory pipeline cluster -> bridge -> score -> mmr -> match ->
cards twice on one fixture and asserts a byte-identical serialized payload plus
an identical pre-registration hash. This is the load-bearing §12.4 guarantee:
the pre-registration commitment is only meaningful if the same inputs always
produce the same surfaced comparisons.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from src.connections.a1_cards import build_comparisons
from src.connections.a1_freeze import compute_pre_registration_hash
from src.connections.a1_match import (
    build_naive_groups,
    inter_centroid_distances,
    match_engine_to_naive,
)
from src.connections.a1_types import FrozenConfig
from src.connections.bridge import detect_bridges
from src.connections.cluster import (
    cluster_centroids,
    cluster_contexts,
    cluster_sizes,
    labels_to_image_cluster_map,
)
from src.connections.diversity import mmr_rerank
from src.connections.surprise import score_all
from src.connections.types import MetaRecord

SEED = 7
N = 40  # 4 blobs x 10 points


def _four_blobs() -> np.ndarray:
    rng = np.random.RandomState(SEED)
    centers = np.array([[6, 0, 0, 0], [0, 6, 0, 0], [0, 0, 6, 0], [0, 0, 0, 6]], dtype=np.float32)
    return np.vstack([c + 0.05 * rng.randn(10, 4) for c in centers]).astype(np.float32)


IMAGE_IDS = [f"img_{k:02d}" for k in range(N)]
EMB = _four_blobs()

# Canonical entities: three bridging entities each span blobs 0/1/2 (one image
# per blob -> 3 distinct clusters -> PASS-eligible without the percentile path);
# blob 3 (img_30..img_39) carries only filler so it stays bridge-free and yields
# a naive group disjoint from every bridge (so matching is non-vacuous).
CANON: dict[str, list[str]] = {iid: [] for iid in IMAGE_IDS}
CANON["img_00"] += ["mug"]
CANON["img_10"] += ["mug"]
CANON["img_20"] += ["mug"]
CANON["img_01"] += ["bag"]
CANON["img_11"] += ["bag"]
CANON["img_21"] += ["bag"]
CANON["img_02"] += ["cap"]
CANON["img_12"] += ["cap"]
CANON["img_22"] += ["cap"]
for k in range(30, 40):
    CANON[f"img_{k:02d}"] += ["floor"]


def _entity_to_images() -> dict[str, set[str]]:
    inv: dict[str, set[str]] = {}
    for iid, ents in CANON.items():
        for e in ents:
            inv.setdefault(e, set()).add(iid)
    return inv


METADATA: list[MetaRecord] = [
    {
        "image_id": iid,
        "relative_path": f"{iid}.jpg",
        "captured_at": f"2024-{(k % 12) + 1:02d}-01",
    }
    for k, iid in enumerate(IMAGE_IDS)
]


def _run_pipeline() -> tuple[str, int, int]:
    labels = cluster_contexts(EMB, seed=SEED)
    i2c = labels_to_image_cluster_map(IMAGE_IDS, labels)
    centroids = cluster_centroids(EMB, labels)
    sizes = cluster_sizes(labels)

    bridges = detect_bridges(
        _entity_to_images(), i2c, sizes, identity_fn=lambda e: True, n_photos=N
    )
    centroid_arr = np.array([centroids[c] for c in sorted(centroids)])
    rater_dist = inter_centroid_distances(centroid_arr)
    scored = score_all(
        bridges,
        n_photos=N,
        centroids=centroids,
        config=FrozenConfig(seed=SEED),
        rater_inter_centroid_dist=rater_dist,
        provenance_fn=lambda e: "proper_noun",
    )
    ranked = mmr_rerank(scored, top_k=10)

    naive_groups = build_naive_groups(IMAGE_IDS, EMB, i2c, METADATA, top_k=10)
    pairs, _n_c, _dropped = match_engine_to_naive(ranked, naive_groups, METADATA, seed=SEED)
    comps, key = build_comparisons(pairs, canonical_by_image=CANON, gold_pairs=[], seed=SEED)

    payload = json.dumps({"comparisons": [c.public() for c in comps], "key": key}, sort_keys=True)
    return payload, len(scored), len(comps)


def test_full_pipeline_is_byte_identical_across_runs():
    p1, n_scored, n_comps = _run_pipeline()
    p2, _, _ = _run_pipeline()
    # Non-vacuous: the fixture actually produces eligible bridges and a comparison.
    assert n_scored >= 1
    assert n_comps >= 1
    assert p1 == p2
    assert hashlib.sha256(p1.encode()).hexdigest() == hashlib.sha256(p2.encode()).hexdigest()


def test_pre_registration_hash_stable_across_freezes(tmp_path):
    emb_path = tmp_path / "embeddings.npy"
    np.save(emb_path, EMB)
    idx_path = tmp_path / "embedding_index.json"
    idx_path.write_text(json.dumps({iid: k for k, iid in enumerate(IMAGE_IDS)}, sort_keys=True))
    manifest = tmp_path / "frozen_canonical_map.json"
    manifest.write_text(json.dumps({"mugs": "mug"}, sort_keys=True))
    cfg = FrozenConfig(seed=SEED)

    kwargs = dict(
        canonical_manifest_paths=[manifest],
        embeddings_path=emb_path,
        embedding_index_path=idx_path,
        frozen_config=cfg,
    )
    assert compute_pre_registration_hash(**kwargs) == compute_pre_registration_hash(**kwargs)
