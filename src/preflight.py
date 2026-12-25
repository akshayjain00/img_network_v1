# src/preflight.py
from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.ExifTags import IFD

from src.io_utils import require_input_dir

_EXIF_CAPABLE = {".jpg", ".jpeg"}  # formats that meaningfully carry EXIF dates

_DATETIME_ORIGINAL = 36867  # Exif sub-IFD: DateTimeOriginal
_DATETIME = 306  # base IFD: DateTime


def _has_exif_date(img: Image.Image) -> bool:
    try:
        exif = img.getexif()
    except Exception:
        return False
    if exif is None:
        return False
    try:
        sub = exif.get_ifd(IFD.Exif)
    except Exception:
        sub = {}
    for value in (sub.get(_DATETIME_ORIGINAL), exif.get(_DATETIME)):
        if isinstance(value, str) and value.strip():
            return True
    return False


def scan_corpus(input_dir: Path, formats: list[str]) -> dict:
    require_input_dir(input_dir)
    allowed = {ext.lower() for ext in formats}
    by_ext: dict[str, int] = {}
    recognized_paths: list[Path] = []
    total = 0
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        total += 1
        ext = path.suffix.lower()
        by_ext[ext] = by_ext.get(ext, 0) + 1
        if ext in allowed:
            recognized_paths.append(path)
    recognized = len(recognized_paths)
    unrecognized = total - recognized
    exif_capable = [p for p in recognized_paths if p.suffix.lower() in _EXIF_CAPABLE]
    dated = 0
    for p in exif_capable:
        try:
            with Image.open(p) as im:
                if _has_exif_date(im):
                    dated += 1
        except Exception:
            pass
    return {
        "total": total,
        "by_ext": by_ext,
        "recognized": recognized,
        "unrecognized": unrecognized,
        "unrecognized_fraction": (unrecognized / total) if total else 0.0,
        "heic": by_ext.get(".heic", 0) + by_ext.get(".heif", 0),
        "exif_coverage": (dated / len(exif_capable)) if exif_capable else 0.0,
    }


def preflight_errors(report: dict, *, max_unrecognized_fraction: float = 0.10) -> list[str]:
    errors: list[str] = []
    frac = report["unrecognized_fraction"]
    if frac > max_unrecognized_fraction:
        errors.append(
            f"unrecognized-file fraction {frac:.2%} exceeds limit "
            f"{max_unrecognized_fraction:.0%} ({report['unrecognized']}/{report['total']})"
        )
    if report["heic"] > 0:
        errors.append(
            f"Found {report['heic']} HEIC/HEIF files that the current image_formats "
            f"cannot ingest — add pillow-heif + .heic/.heif to ingest, or accept the logged drop"
        )
    return errors
