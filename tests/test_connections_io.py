import json, numpy as np
from pathlib import Path
from src.connections.types import ConnectionParams
from src.connections.engine import build_connections
from src.connections.io import load_aligned, write_connections_json

def _seed_data(tmp_path: Path):
    emb = np.array([[1,0,0],[0.8,0.6,0],[0.6,0.8,0]], dtype=np.float32)
    np.save(tmp_path/"embeddings.npy", emb)
    rows = [{"image_id":"a","relative_path":"A/a.jpg"},
            {"image_id":"b","relative_path":"B/b.jpg"},
            {"image_id":"c","relative_path":"C/c.jpg"}]
    (tmp_path/"metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    # embedding_index maps image_id -> row; deliberately NOT identity order
    (tmp_path/"embedding_index.json").write_text(json.dumps({"a":0,"b":1,"c":2}))
    return emb

def test_load_aligned_parallel_arrays(tmp_path):
    _seed_data(tmp_path)
    emb, md = load_aligned(tmp_path)
    assert [m["image_id"] for m in md] == ["a","b","c"]
    assert emb.shape[0] == len(md)
    assert "captured_at" in md[0]  # defaulted to None when absent

def test_write_connections_json_deterministic(tmp_path):
    _seed_data(tmp_path)
    emb, md = load_aligned(tmp_path)
    res = build_connections(emb, md, ConnectionParams())
    write_connections_json(res, tmp_path/"c1.json", params=ConnectionParams(), generated_at="T")
    write_connections_json(res, tmp_path/"c2.json", params=ConnectionParams(), generated_at="T")
    assert (tmp_path/"c1.json").read_bytes() == (tmp_path/"c2.json").read_bytes()
