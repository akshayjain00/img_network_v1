from __future__ import annotations

import hashlib
from pathlib import Path

from src.io_utils import atomic_write_json, load_json, now_utc_iso, require_input_dir
from src.schemas import DiffResult, ImageFile, SCHEMA_VERSION


def make_image_id(hash_sha256: str, relative_path: str) -> str:
    path_digest = hashlib.md5(relative_path.encode("utf-8")).hexdigest()[:8]
    return f"img_{hash_sha256[:16]}_{path_digest}"


def default_state() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": now_utc_iso(),
        "images": {},
    }


def load_state(path: Path) -> dict:
    state = load_json(path, default_state())
    if "images" not in state:
        state["images"] = {}
    if "schema_version" not in state:
        state["schema_version"] = SCHEMA_VERSION
    return state


def save_state_atomic(state: dict, path: Path) -> None:
    state["updated_at"] = now_utc_iso()
    atomic_write_json(path, state)


def compute_image_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def scan_images(input_dir: Path, formats: list[str]) -> list[ImageFile]:
    # A missing folder must not read as "every photo was deleted".
    require_input_dir(input_dir)
    normalized_formats = {ext.lower() for ext in formats}
    files: list[ImageFile] = []

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in normalized_formats:
            continue

        relative_path = path.relative_to(input_dir).as_posix()
        hash_sha256 = compute_image_hash(path)
        image_id = make_image_id(hash_sha256, relative_path)
        files.append(
            ImageFile(
                path=path,
                relative_path=relative_path,
                filename=path.name,
                hash_sha256=hash_sha256,
                image_id=image_id,
            )
        )

    return files


def diff_state_vs_disk(state: dict, scanned: list[ImageFile]) -> DiffResult:
    diff = DiffResult()

    active_by_path: dict[str, tuple[str, dict]] = {}
    for image_id, record in state.get("images", {}).items():
        if record.get("deleted", False):
            continue
        relative_path = record.get("relative_path")
        if relative_path:
            active_by_path[relative_path] = (image_id, record)

    scanned_by_path = {item.relative_path: item for item in scanned}

    for relative_path, image in scanned_by_path.items():
        existing = active_by_path.get(relative_path)
        if existing is None:
            diff.new.append(image)
            continue

        old_id, old_record = existing
        if old_record.get("hash_sha256") == image.hash_sha256:
            if old_record.get("status") == "complete":
                diff.unchanged.append(image)
            else:
                diff.changed.append(image)
                diff.changed_previous_ids[relative_path] = old_id
        else:
            diff.changed.append(image)
            diff.changed_previous_ids[relative_path] = old_id

    for relative_path, (old_id, _) in active_by_path.items():
        if relative_path not in scanned_by_path:
            diff.deleted_ids.append(old_id)

    return diff
