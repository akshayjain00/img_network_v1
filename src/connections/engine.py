from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal

import numpy as np

from .types import Connection, ConnectionParams, ConnectionsResult, Evidence, Metrics


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (emb / norms).astype(np.float32)


def folder_of(relative_path: str) -> str:
    return PurePosixPath(relative_path).parent.as_posix()


def bridge_pairs(emb_norm, metadata, params: ConnectionParams):
    sims = emb_norm @ emb_norm.T
    folders = [folder_of(m["relative_path"]) for m in metadata]
    out: list[tuple[int, int, float]] = []
    n = len(metadata)
    for i in range(n):
        for j in range(i + 1, n):
            if folders[i] == folders[j]:
                continue  # bridges are cross-folder; same-folder handled by suppression
            c = float(sims[i, j])
            if params.bridge_low <= c < params.near_dup:
                out.append((i, j, c))
    return out


def _surprise_two_folder() -> float:
    # 2 members in 2 distinct folders -> max folder spread. (Time-entropy added in A1.)
    return 1.0


def build_connections(embeddings, metadata, params: ConnectionParams) -> ConnectionsResult:
    emb_norm = l2_normalize(embeddings)
    pairs = bridge_pairs(emb_norm, metadata, params)
    conns: list[Connection] = []
    for i, j, cos in pairs:
        a, b = metadata[i]["image_id"], metadata[j]["image_id"]
        members = sorted([a, b])
        coherence = cos
        surprise = _surprise_two_folder()
        score = coherence * surprise
        cid_basis = "__".join(members)
        conns.append(
            Connection(
                id=f"bridge_{cid_basis}",
                type="bridge",
                label="",
                member_image_ids=members,
                representative_image_ids=members,
                score=round(score, 6),
                evidence=Evidence(
                    rationale=f"cross-folder cosine {cos:.3f}",
                    metrics=Metrics(
                        coherence=round(coherence, 6),
                        surprise=surprise,
                        n_folders=2,
                        captured_at_span_days=None,
                    ),
                ),
            )
        )
    conns.sort(key=lambda c: (-c.score, c.id))  # total order
    conns = conns[: params.top_k]
    # stable, human-facing ids after ranking
    ranked = [
        Connection(
            id=f"conn_{k + 1:04d}",
            type=c.type,
            label=c.label,
            member_image_ids=c.member_image_ids,
            representative_image_ids=c.representative_image_ids,
            score=c.score,
            evidence=c.evidence,
        )
        for k, c in enumerate(conns)
    ]
    status: Literal["ok", "no_bridges"] = "ok" if ranked else "no_bridges"
    return ConnectionsResult(
        connections=ranked, status=status, diagnostics={"n_candidates": len(pairs)}
    )
