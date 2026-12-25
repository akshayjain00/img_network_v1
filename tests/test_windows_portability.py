"""Defects that only show on Windows, reproduced on any OS.

- os.statvfs does not exist on Windows, so the disk-space check crashed extraction.
- Previews were looked up under <repo>/input_images even when config points the
  input folder elsewhere (e.g. an existing photo library on another drive).
- The fallback link to the original photo had the same assumption, and no relative
  link exists between two Windows drives.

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
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urljoin, urlparse

import pytest
from PIL import Image

from src.build_graph import build_graph, export_graph_json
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


def _node_links(html_path: Path) -> dict[str, str]:
    """The image node's links as written into the page."""
    html = html_path.read_text(encoding="utf-8")
    nodes = html.split("nodes = new vis.DataSet(", 1)[1]
    node = json.JSONDecoder().raw_decode(nodes)[0][0]
    tooltip = node["title"].split("src='", 1)[1].split("'", 1)[0]
    return {"image": node["image"], "brokenImage": node["brokenImage"], "tooltip": tooltip}


def _browser_target(html_path: Path, link: str) -> Path:
    """The file a browser would open for ``link`` on that page."""
    return Path(unquote(urlparse(urljoin(html_path.as_uri(), link)).path))


@pytest.mark.parametrize("viz_folder", ["viz", "data/trial/viz"])
@pytest.mark.parametrize("input_folder", ["OUTSIDE", "input_images"])
def test_fallback_links_open_the_original_photo(tmp_path, input_folder, viz_folder):
    project = tmp_path / "project"
    library = (
        tmp_path / "It's #1 100%20 Photos é"
        if input_folder == "OUTSIDE"
        else project / input_folder
    )
    photo = library / "2024" / "a b%41é.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"not an image")  # preview generation fails, so the fallback is used

    config = {
        "paths": {
            "input_folder": str(library) if input_folder == "OUTSIDE" else input_folder,
            "data_folder": "data",
            "viz_folder": viz_folder,
        },
        "graph": {"similarity_top_k": 5, "similarity_threshold": 0.3, "cooccur_threshold": 3},
    }
    data = project / "data"
    data.mkdir(parents=True)
    row = {"image_id": "img_1", "relative_path": "2024/a b%41é.jpg", "filename": "a.jpg"}
    (data / "metadata.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    record = {"relative_path": row["relative_path"], "status": "complete", "deleted": False}
    (data / "processed.json").write_text(
        json.dumps({"images": {"img_1": record}}), encoding="utf-8"
    )

    export_graph_json(build_graph(config, project), data / "graph_data.json")
    out = project / viz_folder / "index.html"
    render_pyvis(data / "graph_data.json", out, input_dir=library)

    links = _node_links(out)
    assert {name: _browser_target(out, link) for name, link in links.items()} == {
        "image": photo,
        "brokenImage": photo,
        "tooltip": photo,
    }
    if (input_folder, viz_folder) == ("input_images", "viz"):
        assert links["image"] == "../input_images/2024/a%20b%2541%C3%A9.jpg"  # unchanged default


@pytest.mark.parametrize(
    "photo, expected",
    [
        ("D:/My Photos/a.jpg", "file:///D:/My Photos/a.jpg"),
        ("//nas/photos/a.jpg", "file://nas/photos/a.jpg"),
    ],
)
def test_photo_on_another_drive_gets_a_file_link(monkeypatch, photo, expected):
    from src.io_utils import link_from

    def relpath(_path, _start):  # what ntpath.relpath does across drives
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(os.path, "relpath", relpath)
    assert link_from(PureWindowsPath("C:/repo/viz"), PureWindowsPath(photo)) == expected
