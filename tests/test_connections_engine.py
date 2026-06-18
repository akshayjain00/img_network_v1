from src.connections.types import Connection, Evidence, Metrics
import numpy as np
from src.connections.engine import l2_normalize, folder_of

def test_connection_to_dict_round_trips_fields():
    c = Connection(
        id="conn_0001", type="bridge", label="",
        member_image_ids=["a", "b"], representative_image_ids=["a", "b"],
        score=0.8, evidence=Evidence(rationale="x", metrics=Metrics(0.8, 1.0, 2, 92)),
    )
    d = c.to_dict()
    assert d["id"] == "conn_0001" and d["type"] == "bridge"
    assert d["member_image_ids"] == ["a", "b"]
    assert d["evidence"]["metrics"]["coherence"] == 0.8
    assert d["score"] == 0.8

def test_l2_normalize_unit_rows_and_zero_safe():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(out[0]), 1.0)
    assert np.allclose(out[1], 0.0)  # zero row stays zero, no NaN

def test_folder_of_parent_and_root_sentinel():
    assert folder_of("trip/day1/IMG.jpg") == "trip/day1"
    assert folder_of("IMG.jpg") == "."
