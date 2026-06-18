# src/image_meta.py
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from PIL import Image
from PIL.ExifTags import IFD

_DATETIME_ORIGINAL = 36867  # Exif sub-IFD: DateTimeOriginal
_DATETIME = 306  # base IFD: DateTime


def _parse_exif_datetime(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    return dt.date().isoformat()


def read_captured_at(img: Image.Image, path: Path) -> str | None:
    """ISO date from EXIF DateTimeOriginal, then DateTime, then file mtime."""
    try:
        exif = img.getexif()
    except Exception:
        exif = None
    if exif is not None:
        try:
            sub = exif.get_ifd(IFD.Exif)
        except Exception:
            sub = {}
        parsed = _parse_exif_datetime(sub.get(_DATETIME_ORIGINAL))
        if parsed:
            return parsed
        parsed = _parse_exif_datetime(exif.get(_DATETIME))
        if parsed:
            return parsed
    try:
        return date.fromtimestamp(path.stat().st_mtime).isoformat()
    except Exception:
        return None


def write_thumbnail(img: Image.Image, out_path: Path, max_px: int = 256) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = img.convert("RGB")
    thumb.thumbnail((max_px, max_px))
    thumb.save(out_path, format="JPEG", quality=85)
