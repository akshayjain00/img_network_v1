"""Self-check: is this machine ready to run img_network?

Usage (from the repo folder):
    uv run python scripts/doctor.py [--config config.yaml]

Prints one PASS / FAIL / INFO line per check and a final RESULT line.
Exit code 0 when nothing FAILed, 1 otherwise. Reads no photo contents and
never prints key-file contents. Makes no network calls.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
EXPECTED_PYTHON = (3, 11)
IMPORTS = [
    "torch",
    "transformers",
    "ultralytics",
    "numpy",
    "PIL",
    "networkx",
    "yaml",
    "tqdm",
    "pyvis",
    "sklearn",
    "rapidfuzz",
    "spacy",
    "scipy",
]
HEIC_EXTS = {".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".wmv", ".webm"}
KEY_FILES = [".gemini_key", ".openai_key"]

Check = tuple[str, str, str]  # (status, name, detail)


def check_python(version: tuple[int, ...] = tuple(sys.version_info[:3])) -> Check:
    shown = ".".join(str(v) for v in version)
    if tuple(version[:2]) == EXPECTED_PYTHON:
        return ("PASS", "python", shown)
    want = ".".join(str(v) for v in EXPECTED_PYTHON)
    return ("FAIL", "python", f"{shown}, expected {want}.x (run: uv sync)")


def check_imports(modules: list[str] = IMPORTS) -> list[Check]:
    results: list[Check] = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
            results.append(("PASS", f"import {name}", str(getattr(mod, "__version__", ""))))
        except Exception as exc:  # any import-time failure is a setup failure
            results.append(("FAIL", f"import {name}", f"{type(exc).__name__}: {exc}"))
    return results


def check_version_pins() -> list[Check]:
    results: list[Check] = []
    for name, ceiling in (("numpy", 2), ("transformers", 5)):
        try:
            major = int(importlib.import_module(name).__version__.split(".")[0])
        except Exception:
            continue  # already reported by check_imports
        status = "PASS" if major < ceiling else "FAIL"
        results.append((status, f"{name} < {ceiling}", f"major version {major}"))
    return results


def check_spacy_model(name: str = "en_core_web_sm") -> Check:
    try:
        import spacy

        spacy.load(name)
        return ("PASS", "spaCy model", name)
    except Exception as exc:
        return ("FAIL", "spaCy model", f"{name} not loadable: {type(exc).__name__}")


def check_device() -> Check:
    sys.path.insert(0, str(REPO))
    from src.device import resolve_device

    device = resolve_device()
    note = {"cuda": "NVIDIA GPU", "mps": "Apple GPU", "cpu": "CPU only (works, slower)"}
    return ("PASS", "device", f"{device} - {note.get(device, '')}")


def load_config(config_path: Path) -> dict[str, Any]:
    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config is not a mapping")
    return config


def count_inputs(input_dir: Path, formats: list[str]) -> dict[str, int]:
    allowed = {ext.lower() for ext in formats}
    counts = {"images": 0, "heic": 0, "videos": 0, "other": 0}
    for path in input_dir.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in allowed:
            counts["images"] += 1
        elif ext in HEIC_EXTS:
            counts["heic"] += 1
        elif ext in VIDEO_EXTS:
            counts["videos"] += 1
        else:
            counts["other"] += 1
    return counts


# Measured on macOS (2026-12-25): the graph step (src/build_graph.py) holds two N x N float64
# matrices at peak, ~2.2 x 8 bytes per photo pair (0.44 GB at 5,000 photos), and the rest of
# a CPU run peaked at ~2.07 GB resident.
GRAPH_BYTES_PER_PAIR = 17.6
BASE_RUN_GB = 2.07
SAFE_FIRST_RUN = 5_000


def graph_peak_gb(n_images: int) -> float:
    return GRAPH_BYTES_PER_PAIR * n_images * n_images / 1e9


def total_ram_bytes() -> int | None:
    try:
        import psutil  # installed with ultralytics

        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def check_library_size(n_images: int, ram_bytes: int | None) -> Check:
    need = BASE_RUN_GB + graph_peak_gb(n_images)
    if not ram_bytes:
        return ("INFO", "library size", f"{n_images} images need ~{need:.1f} GB; RAM unknown")
    ram = ram_bytes / 1e9
    headroom = max(0.5 * ram - BASE_RUN_GB, 0.0)
    fine_up_to = int((headroom * 1e9 / GRAPH_BYTES_PER_PAIR) ** 0.5)
    detail = f"{n_images} images need ~{need:.1f} GB of {ram:.0f} GB RAM"
    if need <= 0.5 * ram:
        return ("PASS", "library size", f"{detail} - fine")
    if need <= 0.9 * ram:
        return (
            "WARN",
            "library size",
            f"{detail} - run in batches (fine up to ~{fine_up_to} images per run)",
        )
    return (
        "FAIL",
        "library size",
        f"{detail} - too large as-is; run in batches of up to ~{fine_up_to} images",
    )


def check_onedrive(path: Path) -> Check:
    if any(part.lower().startswith("onedrive") for part in path.parts):
        return (
            "WARN",
            "OneDrive",
            "folder is under OneDrive: cloud-only photos are downloaded on every run",
        )
    return ("PASS", "OneDrive", "not under OneDrive")


def check_input_folder(
    config: dict[str, Any], project_root: Path = REPO, ram_bytes: int | None = None
) -> list[Check]:
    # Same resolution as src.io_utils.ensure_dirs: an absolute path wins over project_root.
    input_dir = project_root / config["paths"]["input_folder"]
    if not input_dir.is_dir():
        return [("FAIL", "input folder", f"not found: {input_dir}")]
    counts = count_inputs(input_dir, config["processing"]["image_formats"])
    results: list[Check] = []
    if counts["images"] == 0:
        results.append(("FAIL", "input folder", f"{input_dir} holds 0 supported images"))
    else:
        results.append(("PASS", "input folder", f"{input_dir} - {counts['images']} images"))
    skipped = counts["heic"] + counts["videos"] + counts["other"]
    if skipped:
        results.append(
            (
                "INFO",
                "skipped files",
                f"{counts['heic']} HEIC, {counts['videos']} video, {counts['other']} other"
                " (not processed)",
            )
        )
    if counts["images"]:
        ram = ram_bytes if ram_bytes is not None else total_ram_bytes()
        results.append(check_library_size(counts["images"], ram))
    results.append(check_onedrive(input_dir))
    return results


def check_keys(*folders: Path) -> list[Check]:
    results: list[Check] = []
    for name in KEY_FILES:
        present = any((folder / name).is_file() for folder in folders)
        detail = "present" if present else "absent - fine, main.py never reads key files"
        results.append(("INFO", f"key {name}", detail))
    return results


def check_cwd(cwd: Path) -> Check:
    if cwd.resolve() == REPO:
        return ("PASS", "working folder", "repo folder")
    return ("INFO", "working folder", f"not the repo folder; cd to {REPO} first")


def run_checks(config_path: Path, cwd: Path) -> list[Check]:
    checks: list[Check] = [check_python(), check_cwd(cwd)]
    checks += check_imports()
    checks += check_version_pins()
    checks.append(check_spacy_model())
    checks.append(check_device())
    try:
        config = load_config(config_path)
    except Exception as exc:
        checks.append(("FAIL", "config", f"{config_path}: {type(exc).__name__}: {exc}"))
    else:
        checks.append(("PASS", "config", str(config_path)))
        checks += check_input_folder(config)
    checks += check_keys(REPO, cwd)  # same places as extract_entities._read_key
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="img_network self-check")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO / config_path

    checks = run_checks(config_path, Path.cwd())
    for status, name, detail in checks:
        print(f"{status:<5} {name:<22} {detail}")
    failed = [c for c in checks if c[0] == "FAIL"]
    print(f"RESULT: {'PASS' if not failed else f'FAIL ({len(failed)} failed)'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
