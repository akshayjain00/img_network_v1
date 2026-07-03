"""Task 10: frozen config + SHA-256 pre-registration hash — model-free.

Pins §12.4: identical inputs -> identical 64-hex hash; any threshold / manifest
/ corpus change -> a different hash; freezing is deterministic and atomic.
"""

from __future__ import annotations

import numpy as np

from src.connections.a1_freeze import (
    FROZEN_CANONICAL_MAP,
    FROZEN_CONFIG,
    compute_pre_registration_hash,
    freeze_manifests,
)
from src.connections.a1_types import FrozenConfig


def _corpus(tmp_path):
    m1 = tmp_path / "canon_a.json"
    m1.write_text('{"cofee mug": "coffee mug", "mugs": "mug"}\n')
    m2 = tmp_path / "canon_b.json"
    m2.write_text('{"Porter": "Porter"}\n')
    emb = tmp_path / "embeddings.npy"
    np.save(emb, np.arange(12, dtype=np.float32).reshape(3, 4))
    idx = tmp_path / "embedding_index.json"
    idx.write_text('{"i0": 0, "i1": 1, "i2": 2}\n')
    return [m1, m2], emb, idx


def test_identical_inputs_give_identical_64hex_hash(tmp_path):
    manifests, emb, idx = _corpus(tmp_path)
    cfg = FrozenConfig(seed=1)
    h1 = compute_pre_registration_hash(
        canonical_manifest_paths=manifests,
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=cfg,
    )
    h2 = compute_pre_registration_hash(
        canonical_manifest_paths=list(reversed(manifests)),  # order-independent
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=cfg,
    )
    assert h1 == h2
    assert len(h1) == 64
    assert all(c in "0123456789abcdef" for c in h1)


def test_threshold_change_changes_hash(tmp_path):
    manifests, emb, idx = _corpus(tmp_path)
    base = compute_pre_registration_hash(
        canonical_manifest_paths=manifests,
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=FrozenConfig(seed=1),
    )
    tuned = compute_pre_registration_hash(
        canonical_manifest_paths=manifests,
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=FrozenConfig(seed=1, common_ceiling=0.2),
    )
    assert base != tuned


def test_manifest_or_corpus_change_changes_hash(tmp_path):
    manifests, emb, idx = _corpus(tmp_path)
    cfg = FrozenConfig(seed=1)
    base = compute_pre_registration_hash(
        canonical_manifest_paths=manifests,
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=cfg,
    )
    manifests[0].write_text('{"cofee mug": "coffee mug", "mugs": "mug", "cups": "cup"}\n')
    changed = compute_pre_registration_hash(
        canonical_manifest_paths=manifests,
        embeddings_path=emb,
        embedding_index_path=idx,
        frozen_config=cfg,
    )
    assert base != changed


def test_freeze_manifests_is_deterministic_and_atomic(tmp_path):
    data = tmp_path / "data"
    cmap = {"mugs": "mug", "cofee mug": "coffee mug"}
    cfg = FrozenConfig(seed=1)
    out = freeze_manifests(data, canonical_map=cmap, config=cfg)
    assert out == data
    first = (data / FROZEN_CANONICAL_MAP).read_bytes()
    cfg_bytes = (data / FROZEN_CONFIG).read_bytes()
    # Re-freezing identical inputs yields byte-identical manifests (no temp left).
    freeze_manifests(data, canonical_map=cmap, config=cfg)
    assert (data / FROZEN_CANONICAL_MAP).read_bytes() == first
    assert (data / FROZEN_CONFIG).read_bytes() == cfg_bytes
    assert not list(data.glob("*.tmp"))
