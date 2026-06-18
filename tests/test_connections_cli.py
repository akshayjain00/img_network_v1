import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _seed(tmp: Path):
    (tmp / "data").mkdir()
    np.save(
        tmp / "data" / "embeddings.npy",
        np.array([[1, 0, 0], [0.8, 0.6, 0], [0.6, 0.8, 0]], dtype=np.float32),
    )
    rows = [
        {"image_id": "a", "relative_path": "A/a.jpg"},
        {"image_id": "b", "relative_path": "B/b.jpg"},
        {"image_id": "c", "relative_path": "C/c.jpg"},
    ]
    (tmp / "data" / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp / "data" / "embedding_index.json").write_text(json.dumps({"a": 0, "b": 1, "c": 2}))


def _write_config(tmp: Path):
    # Absolute paths: resolution is independent of main.py's project_root (= script dir, not cwd).
    cfg = (
        "paths:\n"
        f"  input_folder: {tmp / 'input_images'}\n"
        f"  data_folder: {tmp / 'data'}\n"
        f"  viz_folder: {tmp / 'viz'}\n"
    )
    (tmp / "config.yaml").write_text(cfg)


def _run(args, cwd):
    return subprocess.run(
        [sys.executable, str(Path(__file__).parents[1] / "main.py"), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_connections_cli_writes_json_exit0(tmp_path):
    _seed(tmp_path)
    _write_config(tmp_path)
    r = _run(
        ["--config", str(tmp_path / "config.yaml"), "connections", "--out", "conn.json"], tmp_path
    )
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "data" / "conn.json").read_text())["connections"]


def test_connections_cli_missing_embeddings_nonzero(tmp_path):
    (tmp_path / "data").mkdir()
    _write_config(tmp_path)
    r = _run(["--config", str(tmp_path / "config.yaml"), "connections"], tmp_path)
    assert r.returncode != 0


def test_rating_cli_builds_instrument_exit0(tmp_path):
    _seed(tmp_path)
    _write_config(tmp_path)
    r = _run(
        [
            "--config",
            str(tmp_path / "config.yaml"),
            "rating",
            "--out",
            "viz/rating.html",
            "--log",
            str(tmp_path / "gate_a_rating_log.csv"),
        ],
        tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "viz" / "rating.html").exists()
    assert (tmp_path / "gate_a_rating_log.csv").exists()
    out = json.loads(r.stdout)
    assert out["engine"] == out["naive"] == out["random"]


def test_preflight_cli_clean_exit0(tmp_path):
    (tmp_path / "input_images").mkdir()
    Image.new("RGB", (16, 16)).save(tmp_path / "input_images" / "a.jpg")
    (tmp_path / "config.yaml").write_text(
        "processing:\n  image_formats: ['.jpg']\n"
        f"paths:\n  input_folder: {tmp_path / 'input_images'}\n"
        f"  data_folder: {tmp_path / 'data'}\n  viz_folder: {tmp_path / 'viz'}\n"
    )
    r = _run(["--config", str(tmp_path / "config.yaml"), "preflight"], tmp_path)
    assert r.returncode == 0, r.stderr
