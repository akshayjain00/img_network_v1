# tests/test_image_meta.py
from __future__ import annotations

import os
import time
from pathlib import Path

from PIL import Image

from src.image_meta import read_captured_at, write_thumbnail


def _img(path: Path, exif_datetime: str | None = None, size=(800, 600)):
    im = Image.new("RGB", size, "blue")
    if exif_datetime is not None:
        exif = im.getexif()
        exif[306] = exif_datetime  # base-IFD DateTime, round-trips through Pillow
        im.save(path, exif=exif)
    else:
        im.save(path)
    return path


def test_read_captured_at_from_exif_date(tmp_path):
    p = _img(tmp_path / "a.jpg", exif_datetime="2021:07:15 10:30:00")
    with Image.open(p) as im:
        assert read_captured_at(im, p) == "2021-07-15"


def test_read_captured_at_mtime_fallback(tmp_path):
    p = _img(tmp_path / "b.jpg", exif_datetime=None)
    target = time.mktime((2019, 3, 4, 12, 0, 0, 0, 0, -1))
    os.utime(p, (target, target))
    with Image.open(p) as im:
        assert read_captured_at(im, p) == "2019-03-04"


def test_write_thumbnail_shrinks_long_side(tmp_path):
    p = _img(tmp_path / "c.jpg", size=(800, 600))
    out = tmp_path / "thumbs" / "c.jpg"
    with Image.open(p) as im:
        write_thumbnail(im, out, max_px=256)
    assert out.exists()
    with Image.open(out) as t:
        assert max(t.size) <= 256
