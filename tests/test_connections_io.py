import json
from pathlib import Path

import numpy as np
import pytest

from src.connections.engine import build_connections
from src.connections.io import load_aligned, write_connections_json
from src.connections.types import ConnectionParams


def _seed_data(tmp_path: Path):
    # logical vector per image_id (what metadata[i] must map to after alignment)
    vec_a = [1, 0, 0]
    vec_b = [0.8, 0.6, 0]
    vec_c = [0.6, 0.8, 0]
    # Store embeddings.npy in a NON-identity physical order: rows are [b, c, a].
    emb = np.array([vec_b, vec_c, vec_a], dtype=np.float32)  # row0=b, row1=c, row2=a
    np.save(tmp_path / "embeddings.npy", emb)
    rows = [
        {"image_id": "a", "relative_path": "A/a.jpg"},
        {"image_id": "b", "relative_path": "B/b.jpg"},
        {"image_id": "c", "relative_path": "C/c.jpg"},
    ]
    (tmp_path / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    # NON-identity index: image_id -> physical row in embeddings.npy
    (tmp_path / "embedding_index.json").write_text(json.dumps({"a": 2, "b": 0, "c": 1}))
    # return the EXPECTED aligned embeddings, in metadata order a,b,c
    return np.array([vec_a, vec_b, vec_c], dtype=np.float32)


def test_load_aligned_parallel_arrays(tmp_path):
    expected = _seed_data(tmp_path)
    emb, md = load_aligned(tmp_path)
    assert [m["image_id"] for m in md] == ["a", "b", "c"]  # metadata file order
    assert emb.shape[0] == len(md)
    # alignment invariant: emb[i] is the vector for metadata[i], reordered via NON-identity index.
    # If load_aligned ignored embedding_index.json, emb would be disk order [b,c,a] and this fails.
    np.testing.assert_allclose(emb, expected)
    assert md[0]["captured_at"] is None  # defaulted to None when absent (value, not just key)


def test_write_connections_json_deterministic(tmp_path):
    _seed_data(tmp_path)
    emb, md = load_aligned(tmp_path)
    res = build_connections(emb, md, ConnectionParams())
    write_connections_json(res, tmp_path / "c1.json", params=ConnectionParams(), generated_at="T")
    write_connections_json(res, tmp_path / "c2.json", params=ConnectionParams(), generated_at="T")
    assert (tmp_path / "c1.json").read_bytes() == (tmp_path / "c2.json").read_bytes()


def _write(tmp: Path, rows, index):
    np.save(tmp / "embeddings.npy", np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    (tmp / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp / "embedding_index.json").write_text(json.dumps(index))


def test_load_aligned_missing_image_id_in_index_raises_descriptive(tmp_path):
    _write(tmp_path, [{"image_id": "a", "relative_path": "A/a.jpg"}], {"b": 0})
    with pytest.raises(ValueError, match="embedding_index"):
        load_aligned(tmp_path)


def test_load_aligned_index_out_of_range_raises_descriptive(tmp_path):
    _write(tmp_path, [{"image_id": "a", "relative_path": "A/a.jpg"}], {"a": 99})
    with pytest.raises(ValueError, match="out of range"):
        load_aligned(tmp_path)


def test_load_aligned_row_missing_image_id_raises_descriptive(tmp_path):
    _write(tmp_path, [{"relative_path": "A/a.jpg"}], {"a": 0})
    with pytest.raises(ValueError, match="image_id"):
        load_aligned(tmp_path)
