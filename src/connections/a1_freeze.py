"""Frozen config + SHA-256 pre-registration hash (Task 10) — model-free.

The pre-registration IS the freeze: the frozen config block plus the frozen
canonical map, hashed together with the embeddings and their index, produce a
single 64-hex commitment made BEFORE any rating (§5.4, §12.4). Any later change
to a threshold, the canonical map, or the corpus changes the hash — so a
re-tuned run cannot masquerade as the pre-registered one. The hash lives here
rather than in ``io_utils`` so it is type-checked with the rest of the scoring
path (plan-level decision #2). Pure ``hashlib``/``json`` — no torch/numpy.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .a1_types import FrozenConfig

FROZEN_CANONICAL_MAP = "frozen_canonical_map.json"
FROZEN_CONFIG = "frozen_config.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (write to a temp file, then rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _config_bytes(config: FrozenConfig) -> bytes:
    return json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")


def freeze_manifests(
    data_dir: Path,
    *,
    canonical_map: dict[str, str],
    config: FrozenConfig,
) -> Path:
    """Atomically write the sorted canonical map + frozen config into ``data_dir``.

    Returns ``data_dir``. Writes are deterministic (keys sorted) so re-freezing
    identical inputs produces byte-identical manifests.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        data_dir / FROZEN_CANONICAL_MAP,
        json.dumps(canonical_map, sort_keys=True, indent=2) + "\n",
    )
    _atomic_write_text(
        data_dir / FROZEN_CONFIG,
        json.dumps(config.to_dict(), sort_keys=True, indent=2) + "\n",
    )
    return data_dir


def compute_pre_registration_hash(
    *,
    canonical_manifest_paths: list[Path],
    embeddings_path: Path,
    embedding_index_path: Path,
    frozen_config: FrozenConfig,
) -> str:
    """SHA-256 hex over the sorted manifest bytes + embeddings + index + config.

    The manifest paths are hashed in sorted order so the digest is independent
    of argument order. Returns a 64-char hex string (§12.4 pre-registration).
    """
    h = hashlib.sha256()
    for path in sorted(canonical_manifest_paths, key=str):
        h.update(Path(path).read_bytes())
    h.update(Path(embeddings_path).read_bytes())
    h.update(Path(embedding_index_path).read_bytes())
    h.update(_config_bytes(frozen_config))
    return h.hexdigest()
