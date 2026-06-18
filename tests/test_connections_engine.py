from src.connections.types import Connection, Evidence, Metrics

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
