"""Defects that only show on Windows, reproduced on any OS.

- os.statvfs does not exist on Windows, so the disk-space check crashed extraction.
- Previews were looked up under <repo>/input_images even when config points the
  input folder elsewhere (e.g. an existing photo library on another drive).

Guard (passes today, kept so it stays true): pyvis writes HTML with the locale
encoding (cp1252 on Windows) but JSON-escapes node text, so non-Latin filenames
do not crash `visualize`. Simulated with a Latin-1 locale.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from src.io_utils import check_free_disk_gb
from src.visualize import render_pyvis

REPO = Path(__file__).resolve().parent.parent


def _graph_json(path: Path, relative_path: str, label: str) -> Path:
    payload = {
        "nodes": [
            {
                "id": "img_1",
                "type": "image",
                "label": label,
                "filename": label,
                "relative_path": relative_path,
                "thumbnail_path": f"../input_images/{relative_path}",
                "contains_objects": ["cup"],
            },
            {"id": "obj::cup", "type": "object", "label": "cup"},
        ],
        "links": [{"source": "img_1", "target": "obj::cup", "type": "CONTAINS", "weight": 0.9}],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_free_disk_check_works_without_statvfs(monkeypatch, tmp_path):
    # Simulate Windows: no os.statvfs; shutil.disk_usage is provided natively there.
    monkeypatch.delattr(os, "statvfs", raising=False)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(10, 5, 3 * 1024**3)
    )
    assert check_free_disk_gb(tmp_path) == pytest.approx(3.0)


def test_visualize_survives_non_utf8_locale(tmp_path):
    env = dict(
        os.environ,
        LC_ALL="en_US.ISO8859-1",
        LANG="en_US.ISO8859-1",
        PYTHONUTF8="0",
        PYTHONPATH=str(REPO),
    )
    probe = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", "import locale;print(locale.getencoding())"],
        env=env,
        capture_output=True,
        text=True,
    )
    if "utf" in probe.stdout.lower():
        pytest.skip("cannot simulate a non-UTF-8 locale on this machine")

    label = "Café ☃ 雪.jpg"
    graph = _graph_json(tmp_path / "graph_data.json", label, label)
    out = tmp_path / "viz" / "index.html"
    script = (
        "import sys; from pathlib import Path; from src.visualize import render_pyvis; "
        "render_pyvis(Path(sys.argv[1]), Path(sys.argv[2]))"
    )
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script, str(graph), str(out)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "\\u96ea" in out.read_text(encoding="ascii")  # 雪, escaped by pyvis


def test_previews_come_from_configured_input_dir(tmp_path):
    library = tmp_path / "Photos Library"  # outside the project tree, with a space
    (library / "2024").mkdir(parents=True)
    Image.new("RGB", (64, 48), (200, 30, 30)).save(library / "2024" / "a.jpg")

    project = tmp_path / "project"
    graph = _graph_json(project / "data" / "graph_data.json", "2024/a.jpg", "a.jpg")
    out = project / "viz" / "index.html"

    render_pyvis(graph, out, input_dir=library)

    previews = list((out.parent / "previews").glob("*.jpg"))
    assert len(previews) == 1
    html = out.read_text(encoding="utf-8")
    assert f"previews/{previews[0].name}" in html
    # hover tooltip shows the preview too (pyvis JSON-escapes the quote as \u0027)
    assert f"src=\\u0027previews/{previews[0].name}" in html


def test_pipeline_log_is_utf8(tmp_path):
    # Windows' default cp1252 cannot encode many filenames that appear in error messages.
    import logging

    from src.io_utils import setup_logging

    logger = logging.getLogger("img_indexing")
    saved = logger.handlers[:]
    logger.handlers.clear()
    try:
        setup_logging(tmp_path / "pipeline.log")
        files = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert files and files[0].encoding == "utf-8"
    finally:
        for h in logger.handlers:
            h.close()
        logger.handlers[:] = saved
