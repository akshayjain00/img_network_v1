from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.device import resolve_device
from src.extract_clip import embed_images, load_clip
from src.extract_yolo import detect_objects, load_yolo
from src.image_meta import read_captured_at, write_thumbnail
from src.io_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_numpy,
    check_free_disk_gb,
    ensure_dirs,
    load_json,
    load_numpy,
    now_utc_iso,
    read_jsonl,
    retry_with_backoff,
    setup_logging,
)
from src.schemas import ExtractionSummary, SCHEMA_VERSION
from src.state import diff_state_vs_disk, load_state, save_state_atomic, scan_images


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _base_state_record(image: Any) -> dict[str, Any]:
    return {
        "filename": image.filename,
        "relative_path": image.relative_path,
        "hash_sha256": image.hash_sha256,
        "status": "pending",
        "processed_at": None,
        "embedding_idx": None,
        "deleted": False,
        "error": None,
    }


def _mark_deleted(record: dict[str, Any]) -> None:
    record["status"] = "deleted"
    record["deleted"] = True
    record["processed_at"] = now_utc_iso()
    record["embedding_idx"] = None
    record["error"] = None


def _mark_failed(record: dict[str, Any], error: str) -> None:
    record["status"] = "failed"
    record["deleted"] = False
    record["processed_at"] = now_utc_iso()
    record["embedding_idx"] = None
    record["error"] = error[:500]


def _mark_complete(record: dict[str, Any]) -> None:
    record["status"] = "complete"
    record["deleted"] = False
    record["processed_at"] = now_utc_iso()
    record["error"] = None


def run_incremental_extraction(config: dict, project_root: Path) -> ExtractionSummary:
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    input_dir = paths["input_dir"]
    viz_dir = paths["viz_dir"]

    logger = setup_logging(data_dir / "pipeline.log")

    min_free_gb = 1.0
    free_gb = check_free_disk_gb(data_dir)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space: {free_gb:.2f} GB free, need at least {min_free_gb:.2f} GB"
        )

    state_path = data_dir / "processed.json"
    metadata_path = data_dir / "metadata.jsonl"
    embeddings_path = data_dir / "embeddings.npy"
    embedding_index_path = data_dir / "embedding_index.json"
    failures_path = data_dir / "failures.jsonl"

    state = load_state(state_path)
    scanned = scan_images(input_dir, config["processing"]["image_formats"])
    diff = diff_state_vs_disk(state, scanned)

    summary = ExtractionSummary(
        scanned=len(scanned),
        new=len(diff.new),
        changed=len(diff.changed),
        deleted=len(diff.deleted_ids),
        unchanged=len(diff.unchanged),
        skipped_unchanged=len(diff.unchanged),
    )

    logger.info("Scan counts: %s", diff.counts())

    old_embeddings = load_numpy(embeddings_path)
    old_embedding_index = load_json(embedding_index_path, {})
    old_metadata_rows = read_jsonl(metadata_path)
    old_metadata_map = {row["image_id"]: row for row in old_metadata_rows if "image_id" in row}

    for deleted_id in diff.deleted_ids:
        record = state["images"].get(deleted_id)
        if record:
            _mark_deleted(record)

    for image in diff.changed:
        old_id = diff.changed_previous_ids.get(image.relative_path)
        if old_id and old_id != image.image_id:
            old_record = state["images"].get(old_id)
            if old_record:
                _mark_deleted(old_record)

    targets = sorted(diff.new + diff.changed, key=lambda x: x.relative_path)
    for image in targets:
        state["images"][image.image_id] = _base_state_record(image)

    failures: list[dict[str, Any]] = []
    valid_targets = []
    image_sizes: dict[str, tuple[int, int]] = {}
    captured_at_map: dict[str, str | None] = {}

    for image in targets:
        try:
            with Image.open(image.path) as img:
                rgb = img.convert("RGB")
                image_sizes[image.image_id] = rgb.size
                captured_at_map[image.image_id] = read_captured_at(img, image.path)
                write_thumbnail(rgb, viz_dir / "thumbs" / f"{image.image_id}.jpg")
            valid_targets.append(image)
        except Exception as exc:
            record = state["images"][image.image_id]
            _mark_failed(record, f"Image load failed: {exc}")
            summary.processed_failed += 1
            failures.append(
                {
                    "timestamp": now_utc_iso(),
                    "image_id": image.image_id,
                    "relative_path": image.relative_path,
                    "stage": "precheck",
                    "error": str(exc),
                }
            )

    clip_vectors: dict[str, np.ndarray] = {}
    clip_ready_targets: list[Any] = []

    if valid_targets:
        device = resolve_device()
        logger.info("Loading CLIP on device=%s", device)
        clip_context = retry_with_backoff(
            lambda: load_clip(config["models"]["clip"], device), logger
        )

        batch_size = int(config["processing"]["batch_size"])
        for start in tqdm(
            range(0, len(valid_targets), batch_size), desc="CLIP embeddings"
        ):
            batch = valid_targets[start : start + batch_size]
            batch_paths = [item.path for item in batch]
            try:
                vectors = embed_images(clip_context, batch_paths, len(batch_paths))
                for item, vector in zip(batch, vectors):
                    clip_vectors[item.image_id] = vector.astype(np.float32)
                    clip_ready_targets.append(item)
            except Exception as batch_exc:
                logger.warning(
                    "CLIP batch failed for %s images: %s. Retrying per-image.",
                    len(batch),
                    batch_exc,
                )
                for item in batch:
                    try:
                        vector = embed_images(clip_context, [item.path], 1)[0]
                        clip_vectors[item.image_id] = vector.astype(np.float32)
                        clip_ready_targets.append(item)
                    except Exception as image_exc:
                        record = state["images"][item.image_id]
                        _mark_failed(record, f"CLIP failed: {image_exc}")
                        summary.processed_failed += 1
                        failures.append(
                            {
                                "timestamp": now_utc_iso(),
                                "image_id": item.image_id,
                                "relative_path": item.relative_path,
                                "stage": "clip",
                                "error": str(image_exc),
                            }
                        )

        del clip_context
        gc.collect()
        _clear_cuda_cache()

    detections_map: dict[str, list[dict[str, Any]]] = {}

    if clip_ready_targets:
        device = resolve_device()
        logger.info("Loading YOLO on device=%s", device)
        yolo_context = retry_with_backoff(
            lambda: load_yolo(config["models"]["yolo"], device), logger
        )

        conf_min = float(config["processing"]["yolo_confidence"])
        for item in tqdm(clip_ready_targets, desc="YOLO detection"):
            try:
                detections = detect_objects(yolo_context, item.path, conf_min)
                typed: list[dict[str, Any]] = []
                for idx, det in enumerate(detections):
                    det_dict = det.to_dict()
                    det_dict["object_id"] = f"{item.image_id}_obj_{idx}"
                    typed.append(det_dict)
                detections_map[item.image_id] = typed
            except Exception as exc:
                record = state["images"][item.image_id]
                _mark_failed(record, f"YOLO failed: {exc}")
                clip_vectors.pop(item.image_id, None)
                summary.processed_failed += 1
                failures.append(
                    {
                        "timestamp": now_utc_iso(),
                        "image_id": item.image_id,
                        "relative_path": item.relative_path,
                        "stage": "yolo",
                        "error": str(exc),
                    }
                )

        del yolo_context
        gc.collect()
        _clear_cuda_cache()

    new_metadata: dict[str, dict[str, Any]] = {}
    for item in clip_ready_targets:
        if item.image_id not in clip_vectors or item.image_id not in detections_map:
            continue

        width, height = image_sizes.get(item.image_id, (0, 0))
        row = {
            "schema_version": SCHEMA_VERSION,
            "image_id": item.image_id,
            "filename": item.filename,
            "relative_path": item.relative_path,
            "captured_at": captured_at_map.get(item.image_id),
            "width": width,
            "height": height,
            "clip_embedding_idx": -1,
            "objects": detections_map[item.image_id],
        }
        new_metadata[item.image_id] = row

        record = state["images"][item.image_id]
        _mark_complete(record)
        summary.processed_success += 1

    active_items: list[tuple[str, dict[str, Any]]] = []
    for image_id, record in state.get("images", {}).items():
        if record.get("deleted"):
            record["embedding_idx"] = None
            continue
        if record.get("status") != "complete":
            record["embedding_idx"] = None
            continue
        active_items.append((image_id, record))

    active_items.sort(key=lambda item: item[1].get("relative_path", ""))

    rebuilt_vectors: list[np.ndarray] = []
    rebuilt_rows: list[dict[str, Any]] = []
    rebuilt_index: dict[str, int] = {}

    for image_id, record in active_items:
        if image_id in new_metadata:
            row = dict(new_metadata[image_id])
            vector = clip_vectors.get(image_id)
        else:
            row = dict(old_metadata_map.get(image_id, {}))
            old_idx = old_embedding_index.get(image_id)
            vector = None
            if isinstance(old_idx, int) and 0 <= old_idx < len(old_embeddings):
                vector = old_embeddings[old_idx].astype(np.float32)

        if not row or vector is None:
            _mark_failed(record, "Missing metadata or embedding during rebuild")
            summary.processed_failed += 1
            failures.append(
                {
                    "timestamp": now_utc_iso(),
                    "image_id": image_id,
                    "relative_path": record.get("relative_path", ""),
                    "stage": "rebuild",
                    "error": "Missing metadata or embedding during rebuild",
                }
            )
            continue

        idx = len(rebuilt_vectors)
        rebuilt_vectors.append(vector)
        rebuilt_index[image_id] = idx

        row["schema_version"] = SCHEMA_VERSION
        row["clip_embedding_idx"] = idx
        rebuilt_rows.append(row)

        record["embedding_idx"] = idx

    for image_id, record in state.get("images", {}).items():
        if image_id not in rebuilt_index and record.get("status") != "deleted":
            record["embedding_idx"] = None

    if rebuilt_vectors:
        matrix = np.vstack(rebuilt_vectors).astype(np.float32)
    else:
        matrix = np.empty((0, 512), dtype=np.float32)

    atomic_write_numpy(embeddings_path, matrix)
    atomic_write_json(embedding_index_path, rebuilt_index)
    atomic_write_jsonl(metadata_path, rebuilt_rows)

    state["schema_version"] = SCHEMA_VERSION
    save_state_atomic(state, state_path)

    for row in failures:
        append_jsonl(failures_path, row)

    logger.info("Extraction summary: %s", summary.to_dict())
    return summary
