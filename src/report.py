from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.io_utils import load_json, load_numpy, now_utc_iso, read_jsonl
from src.state import load_state


def _count_input_images(input_dir: Path, formats: list[str]) -> int:
    allowed = {ext.lower() for ext in formats}
    count = 0
    for path in input_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in allowed:
            count += 1
    return count


def _artifact_info(path: Path) -> dict[str, Any]:
    return {
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def generate_status_report(config: dict, project_root: Path) -> dict[str, Any]:
    input_dir = project_root / config["paths"]["input_folder"]
    data_dir = project_root / config["paths"]["data_folder"]
    viz_dir = project_root / config["paths"]["viz_folder"]

    state = load_state(data_dir / "processed.json")
    metadata_rows = read_jsonl(data_dir / "metadata.jsonl")
    embeddings = load_numpy(data_dir / "embeddings.npy")
    graph_data = load_json(data_dir / "graph_data.json", {"nodes": [], "links": []})
    failures = read_jsonl(data_dir / "failures.jsonl")

    status_counts = Counter()
    for record in state.get("images", {}).values():
        status_counts[record.get("status", "unknown")] += 1

    node_type_counts = Counter()
    for node in graph_data.get("nodes", []):
        node_type_counts[node.get("type", "unknown")] += 1

    edge_type_counts = Counter()
    for edge in graph_data.get("links", []):
        edge_type_counts[edge.get("type", "UNKNOWN")] += 1

    object_frequency = Counter()
    for row in metadata_rows:
        classes = {
            obj.get("class", "").strip().lower()
            for obj in row.get("objects", [])
            if obj.get("class")
        }
        for class_name in classes:
            object_frequency[class_name] += 1

    report = {
        "generated_at": now_utc_iso(),
        "project_root": str(project_root),
        "input": {
            "image_file_count": _count_input_images(
                input_dir, config["processing"]["image_formats"]
            ),
            "path": str(input_dir),
        },
        "state": {
            "schema_version": state.get("schema_version"),
            "tracked_images": len(state.get("images", {})),
            "status_counts": dict(sorted(status_counts.items())),
        },
        "artifacts": {
            "processed_json": _artifact_info(data_dir / "processed.json"),
            "metadata_jsonl": _artifact_info(data_dir / "metadata.jsonl"),
            "embeddings_npy": _artifact_info(data_dir / "embeddings.npy"),
            "embedding_index_json": _artifact_info(data_dir / "embedding_index.json"),
            "graph_pkl": _artifact_info(data_dir / "graph.pkl"),
            "graph_data_json": _artifact_info(data_dir / "graph_data.json"),
            "pipeline_log": _artifact_info(data_dir / "pipeline.log"),
            "failures_jsonl": _artifact_info(data_dir / "failures.jsonl"),
            "viz_index_html": _artifact_info(viz_dir / "index.html"),
            "viz_index_search_html": _artifact_info(viz_dir / "index_search.html"),
        },
        "embeddings": {
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "finite": bool(np.isfinite(embeddings).all()) if embeddings.size else True,
        },
        "metadata": {
            "rows": len(metadata_rows),
            "top_objects": object_frequency.most_common(10),
        },
        "graph": {
            "nodes": len(graph_data.get("nodes", [])),
            "edges": len(graph_data.get("links", [])),
            "node_type_counts": dict(sorted(node_type_counts.items())),
            "edge_type_counts": dict(sorted(edge_type_counts.items())),
        },
        "failures": {
            "count": len(failures),
            "recent": failures[-5:],
        },
    }

    return report
