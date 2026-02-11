from __future__ import annotations

from pathlib import Path

from src.schemas import DiffResult
from src.state import diff_state_vs_disk, load_state, scan_images


def run_ingest(config: dict, project_root: Path) -> tuple[dict, DiffResult]:
    input_dir = project_root / config["paths"]["input_folder"]
    data_dir = project_root / config["paths"]["data_folder"]
    state_path = data_dir / "processed.json"

    state = load_state(state_path)
    scanned = scan_images(input_dir, config["processing"]["image_formats"])
    diff = diff_state_vs_disk(state, scanned)
    return state, diff
