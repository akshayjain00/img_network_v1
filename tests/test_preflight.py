from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.preflight import preflight_errors, scan_corpus

FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".gif"]


def _jpg(path: Path, with_date=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (32, 32), "red")
    if with_date:
        exif = im.getexif()
        exif[306] = "2020:01:02 03:04:05"
        im.save(path, exif=exif)
    else:
        im.save(path)


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_scan_corpus_counts_and_exif(tmp_path):
    _jpg(tmp_path / "a.jpg", with_date=True)
    _jpg(tmp_path / "sub" / "b.jpg", with_date=False)
    _touch(tmp_path / "c.heic")
    rep = scan_corpus(tmp_path, FORMATS)
    assert rep["total"] == 3 and rep["recognized"] == 2
    assert rep["heic"] == 1 and rep["by_ext"][".heic"] == 1
    assert 0.0 <= rep["exif_coverage"] <= 1.0 and rep["exif_coverage"] == 0.5


def test_preflight_errors_clean_dir_is_empty(tmp_path):
    _jpg(tmp_path / "a.jpg")
    assert preflight_errors(scan_corpus(tmp_path, FORMATS)) == []


def test_preflight_errors_high_unrecognized_fraction(tmp_path):
    _jpg(tmp_path / "a.jpg")
    for n in range(9):
        _touch(tmp_path / f"junk{n}.xyz")
    errs = preflight_errors(scan_corpus(tmp_path, FORMATS))
    assert errs and any("unrecognized" in e for e in errs)


def test_preflight_errors_flags_heic(tmp_path):
    _jpg(tmp_path / "a.jpg")
    _touch(tmp_path / "p.heic")
    errs = preflight_errors(scan_corpus(tmp_path, FORMATS))
    assert any("heic" in e.lower() for e in errs)
