from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dirs(project_root: Path, config: dict[str, Any]) -> dict[str, Path]:
    """Resolve the configured folders and create the output ones, never the input folder."""
    input_dir = project_root / config["paths"]["input_folder"]
    data_dir = project_root / config["paths"]["data_folder"]
    viz_dir = project_root / config["paths"]["viz_folder"]
    data_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    return {
        "input_dir": input_dir,
        "data_dir": data_dir,
        "viz_dir": viz_dir,
    }


def require_input_dir(input_dir: Path) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input folder not found: {input_dir} - create it and add photos, "
            "or fix paths.input_folder in the config"
        )


def link_from(html_dir: Path, target: Path) -> str:
    """Unquoted link that opens ``target`` from a page in ``html_dir``."""
    try:
        return Path(os.path.relpath(target, html_dir)).as_posix()
    except ValueError:  # Windows: no relative path exists between two drives
        posix = target.as_posix()
        return f"file:{posix}" if posix.startswith("//") else f"file:///{posix}"


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("img_indexing")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True))
                f.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True))
        f.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def atomic_write_numpy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            np.save(f, array)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def load_numpy(path: Path) -> np.ndarray:
    if not path.exists():
        return np.empty((0, 512), dtype=np.float32)
    with path.open("rb") as f:
        return np.load(f)


def retry_with_backoff(
    fn: Callable[[], Any],
    logger: logging.Logger,
    attempts: int = 3,
    delays: tuple[int, ...] = (2, 4, 8),
) -> Any:
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - runtime resilience path
            last_exc = exc
            wait = delays[min(i, len(delays) - 1)]
            logger.warning("Attempt %s/%s failed: %s", i + 1, attempts, exc)
            if i < attempts - 1:
                time.sleep(wait)
    if last_exc is not None:
        raise last_exc


def check_free_disk_gb(path: Path) -> float:
    # shutil.disk_usage works on Windows too; os.statvfs is POSIX-only.
    return shutil.disk_usage(path).free / (1024**3)
