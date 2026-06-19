import numpy as np

from src.connections.engine import bridge_pairs, build_connections, folder_of, l2_normalize
from src.connections.types import Connection, ConnectionParams, Evidence, MetaRecord, Metrics


def test_connection_to_dict_round_trips_fields():
    c = Connection(
        id="conn_0001",
        type="bridge",
        label="",
        member_image_ids=["a", "b"],
        representative_image_ids=["a", "b"],
        score=0.8,
        evidence=Evidence(rationale="x", metrics=Metrics(0.8, 1.0, 2, 92)),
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


def _meta(ids_paths):
    return [MetaRecord(image_id=i, relative_path=p, captured_at=None) for i, p in ids_paths]


def test_bridge_pairs_in_band_cross_folder_only():
    # a,b cross-folder cosine ~0.8 -> bridge; c near-dup of a (>=0.97, same-folder) -> suppressed;
    # e near-dup of a (>=0.97, cross-folder) -> suppressed by near-dup check;
    # d cross-folder but cosine ~0.3 (< low) -> not surfaced
    emb = np.array(
        [
            [1.0, 0.0, 0.0],  # a (folder A)
            [0.8, 0.6, 0.0],  # b (folder B)  cos(a,b)=0.8
            [0.999, 0.044, 0.0],  # c (folder A)  cos(a,c)~0.999 -> near-dup (same-folder guard)
            [0.3, 0.954, 0.0],  # d (folder B)  cos(a,d)=0.3 -> below band
            # e (folder C)  cos(a,e)~0.999 -> near-dup (cross-folder, c < params.near_dup)
            [0.999, 0.044, 0.0],
        ],
        dtype=np.float32,
    )
    md = _meta(
        [("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "A/c.jpg"), ("d", "B/d.jpg"), ("e", "C/e.jpg")]
    )
    pairs = bridge_pairs(l2_normalize(emb), md, ConnectionParams())
    got = {
        (min(md[i]["image_id"], md[j]["image_id"]), max(md[i]["image_id"], md[j]["image_id"]))
        for i, j, _ in pairs
    }
    assert ("a", "b") in got  # positive: in-band, cross-folder
    assert ("a", "c") not in got  # negative: same-folder pair excluded before near-dup check
    assert ("a", "d") not in got  # negative: below band
    assert ("a", "e") not in got  # negative: cross-folder near-dup suppressed


def test_build_connections_ranks_and_caps():
    # a-b cos .8, a-c cos .6, b-c cos .96
    emb = np.array([[1, 0, 0], [0.8, 0.6, 0], [0.6, 0.8, 0]], dtype=np.float32)
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "C/c.jpg")])
    params = ConnectionParams(top_k=2)
    res = build_connections(emb, md, params)
    assert res.status == "ok"
    assert len(res.connections) == 2  # capped at top_k
    assert res.connections[0].score >= res.connections[1].score  # ranked desc
    assert all(len(c.member_image_ids) == 2 for c in res.connections)


def test_build_connections_no_bridges_status_when_empty():
    emb = np.array([[1, 0, 0], [0.999, 0.044, 0]], dtype=np.float32)  # only a near-dup pair
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg")])
    res = build_connections(emb, md, ConnectionParams())
    # A0: empty bridges != clustering 'degenerate' (spec §5.1 A0 note)
    assert res.status == "no_bridges"
    assert res.connections == []


def test_build_connections_band_and_suppression_via_public_api():
    # Mirrors the L1 fixture used by test_bridge_pairs_in_band_cross_folder_only, but asserts
    # the same guarantees through the PUBLIC build_connections interface so the guarantee is
    # pinned at the seam that callers actually depend on (refactor-proof).
    #
    # Vectors (all pre-unit; l2_normalize is idempotent on unit vectors):
    #   a=[1,0,0]          folder A
    #   b=[0.8,0.6,0]      folder B  cos(a,b)=0.8  -> in-band bridge (expected to surface)
    #   c=[0.999,0.044,0]  folder A  cos(a,c)~0.999 -> same-folder near-dup (same-folder guard)
    #   d=[0.3,0.954,0]    folder B  cos(a,d)=0.3   -> below band (excluded)
    #   e=[0.999,0.044,0]  folder C  cos(a,e)~0.999 -> cross-folder near-dup (suppressed)
    emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.999, 0.044, 0.0],
            [0.3, 0.954, 0.0],
            [0.999, 0.044, 0.0],
        ],
        dtype=np.float32,
    )
    md = _meta(
        [("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "A/c.jpg"), ("d", "B/d.jpg"), ("e", "C/e.jpg")]
    )
    res = build_connections(emb, md, ConnectionParams())

    # member_image_ids is already sorted; collect as frozensets of (id1, id2) tuples
    surfaced = {tuple(conn.member_image_ids) for conn in res.connections}

    def contains_both(x: str, y: str) -> bool:
        pair = tuple(sorted([x, y]))
        return pair in surfaced

    assert ("a", "b") in surfaced  # positive: in-band cross-folder bridge IS surfaced
    assert not contains_both("a", "c")  # negative: same-folder pair excluded before near-dup check
    assert not contains_both("a", "d")  # negative: below-band pair excluded
    assert not contains_both("a", "e")  # negative: cross-folder near-dup suppressed
    assert res.status == "ok"
