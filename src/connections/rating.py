from __future__ import annotations

from pathlib import Path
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


def render_rating_html(public_cards: list[dict], out_path: Path) -> None:
    """Blinded thumbnail grid. No arm/label/score/id-structure leaks (spec §5.6, L8)."""
    blocks: list[str] = []
    for card in public_cards:
        cid = card["anonymized_card_id"]
        # thumbnail_paths are repo-relative (viz/thumbs/x.jpg); HTML lives in viz/
        # -> strip the 'viz/' prefix.
        imgs = "".join(
            f'<img src="{p[4:] if p.startswith("viz/") else p}" alt="">'
            for p in card["thumbnail_paths"]
        )
        blocks.append(f'<figure data-card="{cid}"><div class="thumbs">{imgs}</div></figure>')
    html = (
        "<!doctype html><meta charset=utf-8><title>Gate A blinded rating</title>"
        "<style>figure{display:inline-block;margin:8px;padding:6px;border:1px solid #ccc}"
        ".thumbs img{height:140px;margin:2px}</style>"
        "<h1>Rate each card: obvious / valuable / wrong</h1>"
        f"<main>{''.join(blocks)}</main>"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
