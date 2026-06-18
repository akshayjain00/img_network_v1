from __future__ import annotations

import subprocess
import sys

import numpy as np

from src.connections.arms import (
    build_naive_arm,
    build_random_arm,
    compute_gate_a_verdict,
    naive_distinct_count,
)
from src.connections.types import ConnectionParams, MetaRecord


def _meta(pairs):
    return [MetaRecord(image_id=i, relative_path=p, captured_at=None) for i, p in pairs]


def test_naive_arm_excludes_same_folder_and_near_dup():
    emb = np.array(
        [
            [1.0, 0.0, 0.0],  # a  (folder A)
            [0.8, 0.6, 0.0],  # b  (folder B)  cos(a,b)=0.8  -> cross-folder, in range
            [0.999, 0.044, 0.0],  # c  (folder B)  cos(a,c)~0.999 -> near-dup, suppressed
            [0.82, 0.57, 0.0],  # d  (folder A)  cos(a,d) high but same folder as a -> suppressed
        ],
        dtype=np.float32,
    )
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "B/c.jpg"), ("d", "A/d.jpg")])
    ids = [m["image_id"] for m in md]
    arm = build_naive_arm(ids, emb, md, ConnectionParams(), k=15)
    pairs = {tuple(sorted(c.member_image_ids)) for c in arm}
    assert ("a", "b") in pairs  # cross-folder, in-band
    assert ("a", "c") not in pairs  # near-dup suppressed
    assert ("a", "d") not in pairs  # same-folder pair suppressed
    assert all(len(c.member_image_ids) == 2 for c in arm)
    assert all(c.label == "naive" for c in arm)


def test_naive_distinct_count_drives_inconclusive_signal():
    emb = np.array([[1.0, 0.0], [0.999, 0.045]], dtype=np.float32)  # only a near-dup pair
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg")])
    assert naive_distinct_count([m["image_id"] for m in md], emb, md, ConnectionParams()) == 0


def test_random_arm_cross_folder_two_member_deterministic():
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "C/c.jpg"), ("d", "A/d.jpg")])
    arm1 = build_random_arm(md, n=2, seed=7)
    arm2 = build_random_arm(md, n=2, seed=7)
    assert [c.member_image_ids for c in arm1] == [c.member_image_ids for c in arm2]  # deterministic
    assert len(arm1) == 2  # 2 distinct cross-folder pairs available; loop can't pass vacuously
    for c in arm1:
        f = {
            m["relative_path"].rsplit("/", 1)[0] for m in md if m["image_id"] in c.member_image_ids
        }
        assert len(c.member_image_ids) == 2 and len(f) == 2  # cross-folder pair
        assert c.label == "random"


def test_arms_module_is_model_free():
    code = (
        "import src.connections.arms, sys; assert 'torch' not in sys.modules, sorted(sys.modules)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _v(**kw):
    base = dict(
        engine_valuable=0,
        engine_wrong=0,
        naive_valuable=0,
        random_valuable=0,
        naive_distinct_cards=15,
    )
    base.update(kw)
    return compute_gate_a_verdict(**base)


def test_verdict_inconclusive_when_naive_down_matched():
    assert _v(engine_valuable=9, naive_distinct_cards=9) == "INCONCLUSIVE"


def test_verdict_kill_when_too_few_valuable():
    assert _v(engine_valuable=1, naive_valuable=0, random_valuable=0) == "KILL"


def test_verdict_kill_when_not_beating_random_margin():
    assert _v(engine_valuable=3, random_valuable=2, naive_valuable=0) == "KILL"  # 3 < 2+2


def test_verdict_kill_when_not_beating_naive():
    assert _v(engine_valuable=4, random_valuable=1, naive_valuable=4) == "KILL"  # not > naive


def test_verdict_pass_when_all_criteria_met():
    assert _v(engine_valuable=5, engine_wrong=2, random_valuable=1, naive_valuable=2) == "PASS"


def test_verdict_tune_once_borderline():
    assert _v(engine_valuable=2, random_valuable=0, naive_valuable=0) == "TUNE_ONCE"  # 2 valuable
    assert (
        _v(engine_valuable=6, engine_wrong=6, random_valuable=1, naive_valuable=2) == "TUNE_ONCE"
    )  # wrong>5
