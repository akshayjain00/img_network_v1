from __future__ import annotations

from typing import Any

import numpy as np

from .types import Connection


def build_rating_cards(
    engine: list[Connection], naive: list[Connection], random_arm: list[Connection], *, seed: int
) -> tuple[list[dict], list[dict]]:
    tagged: list[tuple[str, Connection]] = (
        [("engine", c) for c in engine]
        + [("naive", c) for c in naive]
        + [("random", c) for c in random_arm]
    )
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(tagged))
    public: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for new_idx, src_idx in enumerate(order):
        arm, conn = tagged[src_idx]
        cid = f"card_{new_idx:04d}"
        thumbs = [f"viz/thumbs/{m}.jpg" for m in conn.member_image_ids]
        public.append({"anonymized_card_id": cid, "thumbnail_paths": thumbs})
        key.append({"anonymized_card_id": cid, "arm": arm})
    return public, key
