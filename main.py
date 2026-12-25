from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from src.build_graph import build_graph, export_graph_json, save_graph_pickle
from src.extract import run_incremental_extraction
from src.ingest import run_ingest
from src.io_utils import (
    atomic_write_json,
    ensure_dirs,
    load_json,
    load_numpy,
    now_utc_iso,
    read_jsonl,
    setup_logging,
)
from src.report import generate_status_report
from src.schemas import SCHEMA_VERSION
from src.search import search_images
from src.state import load_state
from src.visualize import render_pyvis


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("Config file must be a mapping")
    return config


def _build_and_export(config: dict, project_root: Path) -> tuple[int, int]:
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]

    graph = build_graph(config, project_root)
    save_graph_pickle(graph, data_dir / "graph.pkl")
    export_graph_json(graph, data_dir / "graph_data.json")
    return graph.number_of_nodes(), graph.number_of_edges()


def _visualize_default(config: dict, project_root: Path, out_name: str) -> Path:
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    viz_dir = paths["viz_dir"]

    graph_json = data_dir / "graph_data.json"
    if not graph_json.exists():
        _build_and_export(config, project_root)

    out_html = viz_dir / out_name
    render_pyvis(graph_json, out_html, input_dir=paths["input_dir"])
    return out_html


def validate_artifacts(config: dict, project_root: Path) -> list[str]:
    errors: list[str] = []

    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    input_dir = paths["input_dir"]

    state = load_state(data_dir / "processed.json")
    metadata = read_jsonl(data_dir / "metadata.jsonl")
    embeddings = load_numpy(data_dir / "embeddings.npy")
    embedding_index = load_json(data_dir / "embedding_index.json", {})
    graph_data = load_json(data_dir / "graph_data.json", {"nodes": [], "links": []})

    if state.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"processed.json schema_version {state.get('schema_version')} != {SCHEMA_VERSION}"
        )
    if graph_data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"graph_data.json schema_version {graph_data.get('schema_version')} != {SCHEMA_VERSION}"
        )

    active_complete_ids = {
        image_id
        for image_id, record in state.get("images", {}).items()
        if record.get("status") == "complete" and not record.get("deleted", False)
    }

    for image_id in active_complete_ids:
        record = state["images"][image_id]
        relative_path = record.get("relative_path", "")
        if not (input_dir / relative_path).exists():
            errors.append(f"Missing active image file: {relative_path}")

    seen_metadata_ids: set[str] = set()
    for row in metadata:
        row_schema = row.get("schema_version")
        if row_schema != SCHEMA_VERSION:
            errors.append(
                f"metadata row schema_version {row_schema} != {SCHEMA_VERSION} for {row.get('image_id')}"
            )

        image_id = row.get("image_id")
        if image_id in seen_metadata_ids:
            errors.append(f"Duplicate image_id in metadata.jsonl: {image_id}")
        seen_metadata_ids.add(image_id)

        if image_id not in active_complete_ids:
            errors.append(f"metadata.jsonl has non-active image_id: {image_id}")

        idx = row.get("clip_embedding_idx")
        if not isinstance(idx, int) or idx < 0 or idx >= len(embeddings):
            errors.append(f"Out-of-range clip_embedding_idx for {image_id}: {idx}")

    for image_id, idx in embedding_index.items():
        if not isinstance(idx, int) or idx < 0 or idx >= len(embeddings):
            errors.append(f"Out-of-range embedding_index for {image_id}: {idx}")

    missing_in_embedding = active_complete_ids - set(embedding_index.keys())
    if missing_in_embedding:
        errors.append(
            f"Active complete images missing from embedding_index: {sorted(missing_in_embedding)[:5]}"
        )

    missing_in_metadata = active_complete_ids - seen_metadata_ids
    if missing_in_metadata:
        errors.append(
            f"Active complete images missing from metadata.jsonl: {sorted(missing_in_metadata)[:5]}"
        )

    node_ids: set[str] = set()
    image_nodes = 0
    for node in graph_data.get("nodes", []):
        node_id = node.get("id")
        if node_id in node_ids:
            errors.append(f"Duplicate node id in graph_data.json: {node_id}")
        node_ids.add(node_id)
        if node.get("type") == "image":
            image_nodes += 1

    sim_edges = [
        edge
        for edge in graph_data.get("links", [])
        if edge.get("type") == "SIMILAR_TO"
    ]
    top_k = int(config["graph"]["similarity_top_k"])
    allowed = top_k * image_nodes
    if len(sim_edges) > allowed:
        errors.append(
            f"SIMILAR_TO edge budget exceeded: {len(sim_edges)} > {allowed}"
        )

    for edge in graph_data.get("links", []):
        if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
            errors.append(
                f"Edge references missing nodes: {edge.get('source')} -> {edge.get('target')}"
            )

    return errors


def command_ingest(config: dict, project_root: Path, dry_run: bool) -> int:
    _, diff = run_ingest(config, project_root)
    payload = {
        "dry_run": dry_run,
        "counts": diff.counts(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def command_extract(config: dict, project_root: Path) -> int:
    summary = run_incremental_extraction(config, project_root)
    print(json.dumps({"extraction_summary": summary.to_dict()}, indent=2))
    return 0


def command_build_graph(config: dict, project_root: Path) -> int:
    nodes, edges = _build_and_export(config, project_root)
    print(json.dumps({"graph": {"nodes": nodes, "edges": edges}}, indent=2))
    return 0


def command_visualize(config: dict, project_root: Path) -> int:
    out_html = _visualize_default(config, project_root, "index.html")
    print(json.dumps({"visualization": str(out_html)}, indent=2))
    return 0


def command_search(config: dict, project_root: Path, query: str, k: int) -> int:
    if k < 1:
        raise ValueError("--k must be >= 1")

    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    viz_dir = paths["viz_dir"]

    results = search_images(query=query, k=k, config=config, project_root=project_root)
    payload = {
        "query": query,
        "k": k,
        "generated_at": now_utc_iso(),
        "results": [result.to_dict() for result in results],
    }
    atomic_write_json(data_dir / "last_query.json", payload)

    graph_json = data_dir / "graph_data.json"
    if not graph_json.exists():
        _build_and_export(config, project_root)

    highlighted = [result.image_id for result in results]
    out_html = viz_dir / "index_search.html"
    render_pyvis(
        graph_json, out_html, highlight_image_ids=highlighted, input_dir=paths["input_dir"]
    )

    print(json.dumps({"search": payload, "visualization": str(out_html)}, indent=2))
    return 0


def command_validate(config: dict, project_root: Path) -> int:
    errors = validate_artifacts(config, project_root)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({"valid": True, "errors": []}, indent=2))
    return 0


def command_status(
    config: dict, project_root: Path, write: bool = False, out_path: str | None = None
) -> int:
    payload = generate_status_report(config, project_root)
    if write:
        paths = ensure_dirs(project_root, config)
        output = (
            Path(out_path)
            if out_path
            else paths["data_dir"] / "status_report.json"
        )
        if not output.is_absolute():
            output = project_root / output
        atomic_write_json(output, payload)
        payload["written_to"] = str(output)

    print(json.dumps(payload, indent=2))
    return 0


def command_connections(config: dict, project_root: Path, top_k: int, seed: int, out: str) -> int:
    from src.connections.io import load_aligned, write_connections_json
    from src.connections.engine import build_connections
    from src.connections.types import ConnectionParams
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    if not (data_dir / "embeddings.npy").exists():
        raise FileNotFoundError(f"embeddings.npy not found in {data_dir} — run extract first")
    embeddings, metadata = load_aligned(data_dir)
    params = ConnectionParams(seed=seed, top_k=top_k)
    result = build_connections(embeddings, metadata, params)
    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = data_dir / out
    write_connections_json(result, out_path, params=params, generated_at=now_utc_iso())
    print(json.dumps({"connections": len(result.connections), "status": result.status,
                      "out": str(out_path)}, indent=2))
    return 0


def command_rating(config: dict, project_root: Path, seed: int, out: str, log: str | None) -> int:
    import csv

    from src.connections.arms import build_naive_arm, build_random_arm, naive_distinct_count
    from src.connections.engine import build_connections
    from src.connections.io import load_aligned
    from src.connections.rating import build_rating_cards, render_rating_html
    from src.connections.types import ConnectionParams

    paths = ensure_dirs(project_root, config)
    data_dir, viz_dir = paths["data_dir"], paths["viz_dir"]
    embeddings, metadata = load_aligned(data_dir)
    ids = [m["image_id"] for m in metadata]
    params = ConnectionParams(seed=seed)
    engine = build_connections(embeddings, metadata, params).connections[: params.top_k]
    n = len(engine)
    naive = build_naive_arm(ids, embeddings, metadata, params, k=n)
    random_arm = build_random_arm(metadata, n=n, seed=seed)
    pub, key = build_rating_cards(engine, naive, random_arm, seed=seed)
    out_path = Path(out) if Path(out).is_absolute() else viz_dir / "rating.html"
    render_rating_html(pub, out_path)
    atomic_write_json(data_dir / "rating_key.json", {"seed": seed, "key": key})
    # committed rating-log scaffold (no image content): owner fills the 'rating' column blind
    log_path = Path(log) if log else project_root / "gate_a_rating_log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["anonymized_card_id", "arm", "rating", "timestamp"])
            for row in key:
                w.writerow([row["anonymized_card_id"], "", "", ""])  # arm blanked until reveal
    print(
        json.dumps(
            {
                "cards": len(pub),
                "engine": len(engine),
                "naive": len(naive),
                "random": len(random_arm),
                "naive_distinct": naive_distinct_count(ids, embeddings, metadata, params),
                "html": str(out_path),
                "log": str(log_path),
            },
            indent=2,
        )
    )
    return 0


def command_verdict(config: dict, project_root: Path, ratings_csv: str) -> int:
    import csv

    from src.connections.arms import compute_gate_a_verdict, naive_distinct_count
    from src.connections.io import load_aligned
    from src.connections.types import ConnectionParams

    paths = ensure_dirs(project_root, config)
    key = {
        r["anonymized_card_id"]: r["arm"]
        for r in load_json(paths["data_dir"] / "rating_key.json", {"key": []})["key"]
    }
    tally: dict[str, dict[str, int]] = {
        a: {"valuable": 0, "wrong": 0} for a in ("engine", "naive", "random")
    }
    with open(ratings_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arm = key.get(row["anonymized_card_id"])
            rating = (row.get("rating") or "").strip().lower()
            if arm in tally and rating in ("valuable", "wrong"):
                tally[arm][rating] += 1
    embeddings, metadata = load_aligned(paths["data_dir"])
    ids = [m["image_id"] for m in metadata]
    naive_distinct = naive_distinct_count(ids, embeddings, metadata, ConnectionParams())
    verdict = compute_gate_a_verdict(
        engine_valuable=tally["engine"]["valuable"],
        engine_wrong=tally["engine"]["wrong"],
        naive_valuable=tally["naive"]["valuable"],
        random_valuable=tally["random"]["valuable"],
        naive_distinct_cards=naive_distinct,
    )
    print(
        json.dumps(
            {"tally": tally, "naive_distinct": naive_distinct, "verdict": verdict}, indent=2
        )
    )
    return 0


def command_preflight(config: dict, project_root: Path) -> int:
    from src.preflight import preflight_errors, scan_corpus

    paths = ensure_dirs(project_root, config)
    report = scan_corpus(paths["input_dir"], config["processing"]["image_formats"])
    errors = preflight_errors(report)
    print(json.dumps({"preflight": report, "errors": errors}, indent=2))
    return 1 if errors else 0


def command_run(config: dict, project_root: Path) -> int:
    paths = ensure_dirs(project_root, config)
    logger = setup_logging(paths["data_dir"] / "pipeline.log")

    logger.info("Starting end-to-end run")
    extraction = run_incremental_extraction(config, project_root)
    nodes, edges = _build_and_export(config, project_root)
    out_html = _visualize_default(config, project_root, "index.html")

    payload = {
        "extraction_summary": extraction.to_dict(),
        "graph": {"nodes": nodes, "edges": edges},
        "visualization": str(out_html),
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Image knowledge graph MVP CLI")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run extract + build-graph + visualize")
    run_parser.set_defaults(handler=lambda args, config, root: command_run(config, root))

    ingest_parser = subparsers.add_parser("ingest", help="Scan and report new/changed/deleted")
    ingest_parser.add_argument("--dry-run", action="store_true", default=False)
    ingest_parser.set_defaults(
        handler=lambda args, config, root: command_ingest(config, root, args.dry_run)
    )

    extract_parser = subparsers.add_parser("extract", help="Run incremental CLIP + YOLO extraction")
    extract_parser.set_defaults(handler=lambda args, config, root: command_extract(config, root))

    graph_parser = subparsers.add_parser("build-graph", help="Rebuild graph artifacts")
    graph_parser.set_defaults(handler=lambda args, config, root: command_build_graph(config, root))

    viz_parser = subparsers.add_parser("visualize", help="Render pyvis graph HTML")
    viz_parser.set_defaults(handler=lambda args, config, root: command_visualize(config, root))

    search_parser = subparsers.add_parser("search", help="Query CLIP text search and highlight graph")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--k", type=int, default=5)
    search_parser.set_defaults(
        handler=lambda args, config, root: command_search(
            config, root, query=args.query, k=args.k
        )
    )

    validate_parser = subparsers.add_parser("validate", help="Validate generated artifacts")
    validate_parser.set_defaults(
        handler=lambda args, config, root: command_validate(config, root)
    )

    status_parser = subparsers.add_parser(
        "status", help="Show pipeline/artifact/graph status summary"
    )
    status_parser.add_argument(
        "--write",
        action="store_true",
        default=False,
        help="Write status report JSON to data/status_report.json (or --out-path).",
    )
    status_parser.add_argument(
        "--out-path",
        default=None,
        help="Optional output path for status report JSON.",
    )
    status_parser.set_defaults(
        handler=lambda args, config, root: command_status(
            config, root, write=args.write, out_path=args.out_path
        )
    )

    conn_parser = subparsers.add_parser("connections", help="Build hidden-connections (A0 bridges)")
    conn_parser.add_argument("--top-k", type=int, default=15)
    conn_parser.add_argument("--seed", type=int, default=7)
    conn_parser.add_argument("--out", default="connections.json")
    conn_parser.set_defaults(handler=lambda args, config, root: command_connections(
        config, root, top_k=args.top_k, seed=args.seed, out=args.out))

    preflight_parser = subparsers.add_parser(
        "preflight", help="Scan input corpus: extension counts, EXIF coverage, HEIC guard (L7)"
    )
    preflight_parser.set_defaults(
        handler=lambda args, config, root: command_preflight(config, root)
    )

    rating_parser = subparsers.add_parser("rating", help="Build the blinded 3-arm rating instrument")
    rating_parser.add_argument("--seed", type=int, default=7)
    rating_parser.add_argument("--out", default="rating.html")
    rating_parser.add_argument("--log", default=None)
    rating_parser.set_defaults(handler=lambda args, config, root: command_rating(
        config, root, seed=args.seed, out=args.out, log=args.log))

    verdict_parser = subparsers.add_parser("verdict", help="Apply the pre-registered Gate-A margin")
    verdict_parser.add_argument("--ratings", required=True, help="Path to the owner-filled rating-log CSV")
    verdict_parser.set_defaults(handler=lambda args, config, root: command_verdict(
        config, root, ratings_csv=args.ratings))

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    try:
        config = load_config(config_path)
        return int(args.handler(args, config, project_root))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
