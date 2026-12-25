from __future__ import annotations

import itertools
import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from src.io_utils import (
    atomic_write_json,
    ensure_dirs,
    link_from,
    load_json,
    load_numpy,
    read_jsonl,
)
from src.schemas import SCHEMA_VERSION
from src.state import load_state


def _canonical_object_node(class_name: str) -> str:
    normalized = "_".join(class_name.strip().lower().split())
    return f"obj_{normalized}"


def _normalize_rows(
    metadata_rows: list[dict[str, Any]], state: dict[str, Any]
) -> list[dict[str, Any]]:
    active_ids = {
        image_id
        for image_id, record in state.get("images", {}).items()
        if record.get("status") == "complete" and not record.get("deleted", False)
    }
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []

    for row in metadata_rows:
        image_id = row.get("image_id")
        if not image_id or image_id not in active_ids or image_id in seen:
            continue
        seen.add(image_id)
        rows.append(row)

    rows.sort(key=lambda x: x.get("relative_path", ""))
    return rows


def build_similarity_edges(
    image_ids: list[str],
    embeddings: np.ndarray,
    top_k: int,
    threshold: float,
) -> list[tuple[str, str, float]]:
    if len(image_ids) <= 1 or embeddings.size == 0:
        return []

    # Use float64 here to avoid numerical overflow warnings on some BLAS backends.
    safe_embeddings = embeddings.astype(np.float64, copy=False)
    norms = np.linalg.norm(safe_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    normalized = safe_embeddings / norms
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    similarity = np.einsum("id,jd->ij", normalized, normalized, optimize=True)
    similarity = np.clip(similarity, -1.0, 1.0)

    edge_weights: dict[tuple[str, str], float] = {}
    n = len(image_ids)

    for i in range(n):
        sims = similarity[i].copy()
        sims[i] = -np.inf

        order = np.argsort(-sims)
        candidates = order[: min(top_k, n - 1)]

        for j in candidates:
            score = float(sims[j])
            if score < threshold:
                continue
            a = image_ids[i]
            b = image_ids[j]
            edge_key = (a, b) if a < b else (b, a)
            if edge_key not in edge_weights or score > edge_weights[edge_key]:
                edge_weights[edge_key] = score

    max_edges = top_k * len(image_ids)
    sorted_edges = sorted(edge_weights.items(), key=lambda item: item[1], reverse=True)
    if len(sorted_edges) > max_edges:
        sorted_edges = sorted_edges[:max_edges]

    return [(a, b, w) for (a, b), w in sorted_edges]


def build_cooccur_edges(
    object_sets_per_image: list[set[str]],
    threshold: int,
) -> list[tuple[str, str, int]]:
    pair_counts: dict[tuple[str, str], int] = {}

    for object_set in object_sets_per_image:
        classes = sorted(object_set)
        for a, b in itertools.combinations(classes, 2):
            pair = (a, b)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    edges: list[tuple[str, str, int]] = []
    for (a, b), count in pair_counts.items():
        if count >= threshold:
            edges.append((a, b, count))

    edges.sort(key=lambda x: x[2], reverse=True)
    return edges


def build_graph(config: dict, project_root: Path) -> nx.Graph:
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]

    state = load_state(data_dir / "processed.json")
    metadata_rows = read_jsonl(data_dir / "metadata.jsonl")
    embeddings = load_numpy(data_dir / "embeddings.npy")
    embedding_index = load_json(data_dir / "embedding_index.json", {})

    rows = _normalize_rows(metadata_rows, state)

    graph = nx.Graph()

    object_sets_per_image: list[set[str]] = []
    contains_weights: dict[tuple[str, str], float] = {}

    for row in rows:
        image_id = row["image_id"]
        relative_path = row.get("relative_path", "")
        filename = row.get("filename", image_id)

        objects = row.get("objects", [])
        object_classes: list[str] = []

        graph.add_node(
            image_id,
            type="image",
            label=filename,
            filename=filename,
            relative_path=relative_path,
            thumbnail_path=link_from(paths["viz_dir"], paths["input_dir"] / relative_path),
            schema_version=SCHEMA_VERSION,
        )

        for obj in objects:
            class_name = str(obj.get("class", "")).strip().lower()
            if not class_name:
                continue
            object_classes.append(class_name)
            object_id = _canonical_object_node(class_name)

            if not graph.has_node(object_id):
                graph.add_node(
                    object_id,
                    type="object",
                    label=class_name,
                    schema_version=SCHEMA_VERSION,
                )

            weight = float(obj.get("confidence", 0.0))
            key = (image_id, object_id)
            if key not in contains_weights or weight > contains_weights[key]:
                contains_weights[key] = weight

        unique_classes = set(object_classes)
        object_sets_per_image.append(unique_classes)
        graph.nodes[image_id]["contains_objects"] = sorted(unique_classes)

    for (image_id, object_id), weight in contains_weights.items():
        graph.add_edge(image_id, object_id, type="CONTAINS", weight=float(weight))

    similarity_top_k = int(config["graph"]["similarity_top_k"])
    similarity_threshold = float(config["graph"]["similarity_threshold"])

    similarity_image_ids: list[str] = []
    similarity_vectors: list[np.ndarray] = []
    for row in rows:
        image_id = row["image_id"]
        idx = embedding_index.get(image_id)
        if not isinstance(idx, int):
            continue
        if idx < 0 or idx >= len(embeddings):
            continue
        similarity_image_ids.append(image_id)
        similarity_vectors.append(embeddings[idx])

    if similarity_vectors:
        sim_matrix = np.vstack(similarity_vectors).astype(np.float32)
        sim_edges = build_similarity_edges(
            image_ids=similarity_image_ids,
            embeddings=sim_matrix,
            top_k=similarity_top_k,
            threshold=similarity_threshold,
        )

        for source, target, weight in sim_edges:
            graph.add_edge(source, target, type="SIMILAR_TO", weight=float(weight))

    cooccur_threshold = int(config["graph"]["cooccur_threshold"])
    cooccur_edges = build_cooccur_edges(object_sets_per_image, cooccur_threshold)
    for class_a, class_b, count in cooccur_edges:
        node_a = _canonical_object_node(class_a)
        node_b = _canonical_object_node(class_b)
        graph.add_edge(node_a, node_b, type="CO_OCCURS", weight=int(count))

    return graph


def save_graph_pickle(graph: nx.Graph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(graph, f)


def export_graph_json(graph: nx.Graph, out_path: Path) -> None:
    nodes = []
    for node_id, data in graph.nodes(data=True):
        node = {"id": node_id}
        node.update(data)
        nodes.append(node)

    links = []
    for source, target, data in graph.edges(data=True):
        links.append(
            {
                "source": source,
                "target": target,
                "type": data.get("type", ""),
                "weight": float(data.get("weight", 0.0)),
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "nodes": nodes,
        "links": links,
    }
    atomic_write_json(out_path, payload)
