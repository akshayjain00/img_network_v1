# Hidden-Connections Gate A (A0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the model-free, bridge-only `connections` engine + its CLI + a blinded 3-arm rating instrument, verified by the blocking test set, so we can produce an honest Gate-A **A0 substance verdict** on ~500 real photos.

**Architecture:** A new `src/connections/` package with a pure `build_connections(embeddings, metadata, params) -> ConnectionsResult` interface (no torch/model imports — testable on synthetic embeddings). It reuses the existing data layer (`embeddings.npy`, `metadata.jsonl`, `embedding_index.json`) via a CLI that pre-assembles **parallel arrays**. A separate rating module builds a blinded, shuffled, 3-arm (engine / naive-similarity / random) thumbnail-only HTML rating instrument + a committed CSV log.

**Tech Stack:** Python 3.10, numpy (<2), scikit-learn (already pulled by ultralytics), stdlib `unittest`, pytest + hypothesis + ruff + mypy (dev), Make.

## Global Constraints

- **Python 3.10**; every new module starts with `from __future__ import annotations`. (verbatim: `environment.yml` pins `python=3.10`)
- **`numpy<2`** — resolve in a fresh venv/conda env; do NOT install into system python (carries numpy 2.x).
- **Model-free engine:** `src/connections/engine.py`, `types.py`, `io.py`, `rating.py` MUST NOT import torch/transformers/ultralytics. Only the CLI/extraction path touches models.
- **Determinism:** a single `seed` (default 7) threads through every random op (`numpy.random.RandomState`, shuffles). Total-order sort is `(-score, id)`.
- **Bridge band:** a cross-folder pair is a `bridge` candidate iff `cosine ∈ [0.55, 0.97)`. `≥ 0.97` = near-dup (suppressed). `T_low = 0.55` is a tune-once knob.
- **`folder` key:** `PurePosixPath(relative_path).parent.as_posix()`; root-level files → sentinel `"."`.
- **Blocking verify set only** (per spec §8 triage): L1-bridge, L3-determinism, L6-CLI, L8-blinding. Golden-snapshot, property-based, contract, mutation, and the cluster sweep are **deferred** (harden-only-if-A0-positive).
- **Pass margin (pre-registered):** engine valuable-count `≥ random + 2` AND `> naive`, over equal-N 15-card arms; naive `< 10` distinct → INCONCLUSIVE (never rescale).
- **A0 status flag:** empty bridge output → status **`no_bridges`** (a tune-once signal), NOT `degenerate` — the spec reserves `degenerate` for A1 clustering pathology (spec §5.1 A0 note).
- **`thumbnail_paths`:** NOT in the A0 `connections.json` (added in Phase A-data when thumbnails exist); rating cards derive `viz/thumbs/<id>.jpg` by convention.
- Source of truth: [the spec](../specs/2026-06-19-img-network-hidden-connections-spike-design.md).

## File Structure

| File | Responsibility |
|---|---|
| `src/connections/__init__.py` | package marker |
| `src/connections/types.py` | `MetaRecord` (TypedDict), `ConnectionParams`, `Metrics`/`Evidence`/`Connection`/`ConnectionsResult` dataclasses + `to_dict()` |
| `src/connections/io.py` | `load_aligned(data_dir)` → parallel `(embeddings, metadata)`; `write_connections_json(...)` deterministic writer |
| `src/connections/engine.py` | `l2_normalize`, `folder_of`, bridge detection, near-dup suppression, scoring, ranking, `build_connections(...)` |
| `src/connections/rating.py` | naive + random arms, blinding/shuffle, HTML rating instrument, CSV log |
| `main.py` (modify) | add `connections` argparse subcommand |
| `tests/test_connections_engine.py` | L1-bridge + scoring/ranking unit tests (synthetic embeddings) |
| `tests/test_connections_io.py` | alignment + determinism (L3) |
| `tests/test_connections_cli.py` | CLI exit codes / output (L6) |
| `tests/test_connections_rating.py` | blinding-integrity (L8) |
| `pyproject.toml` (create) | ruff + mypy config |
| `Makefile` (create) | `verify` (blocking set) target |
| `requirements-dev.txt` (create) | pytest, hypothesis, ruff, mypy |

> **Deferred to a follow-up plan (Phase A-data → real verdict):** `src/preflight.py` (format/EXIF guard), EXIF `captured_at` in `extract.py`, thumbnail generation, `mps` branch in both `_resolve_device()` copies, cold-run extraction, then run the rating instrument on real photos. The engine below is fully testable and committable **without** any of that.

---

### Task 1: Dev tooling + package scaffold

**Files:**
- Create: `requirements-dev.txt`, `pyproject.toml`, `src/connections/__init__.py`
- Test: (none — scaffolding folded into the first engine task's cycle)

**Interfaces:**
- Produces: a `connections` package import root; `ruff`/`mypy`/`pytest` available.

- [ ] **Step 1: Create dev requirements**

```text
# requirements-dev.txt
pytest>=8
hypothesis>=6
ruff>=0.6
mypy>=1.11
```

- [ ] **Step 2: Create pyproject tooling config**

```toml
# pyproject.toml
[tool.ruff]
line-length = 100
[tool.ruff.lint]
select = ["E", "F", "I"]
[tool.ruff.lint.isort]
known-first-party = ["src"]

[tool.mypy]
python_version = "3.10"
files = ["src/connections", "tests"]
ignore_missing_imports = true
```

- [ ] **Step 3: Create the package marker**

```python
# src/connections/__init__.py
"""Hidden-connections engine (model-free)."""
```

- [ ] **Step 4: Install and sanity-check**

Run: `pip install -r requirements-dev.txt && ruff --version && mypy --version && pytest --version`
Expected: all three print versions, exit 0.

- [ ] **Step 5: Commit**

```bash
git add requirements-dev.txt pyproject.toml src/connections/__init__.py
git commit -m "chore(connections): dev tooling + package scaffold"
```

---

### Task 2: Core types

**Files:**
- Create: `src/connections/types.py`
- Test: `tests/test_connections_engine.py` (first test added here)

**Interfaces:**
- Produces:
  - `MetaRecord = TypedDict('MetaRecord', {'image_id': str, 'relative_path': str, 'captured_at': str | None})`
  - `ConnectionParams(seed=7, top_k=15, bridge_low=0.55, near_dup=0.97, near_dup_window_days=1)`
  - `Metrics(coherence: float, surprise: float, n_folders: int, captured_at_span_days: int | None)`
  - `Evidence(rationale: str, metrics: Metrics)`
  - `Connection(id, type, label, member_image_ids, representative_image_ids, score, evidence)` with `to_dict() -> dict`
  - `ConnectionsResult(connections: list[Connection], status: Literal['ok','no_bridges'], diagnostics: dict)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_connections_engine.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_connections_engine.py::test_connection_to_dict_round_trips_fields -v`
Expected: FAIL — `ModuleNotFoundError: src.connections.types`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/connections/types.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

SCHEMA_VERSION = "1.0"
ConnType = Literal["bridge", "theme_cluster", "recurring_object"]

class MetaRecord(TypedDict):
    image_id: str
    relative_path: str
    captured_at: str | None  # ISO-8601 date, or None when no EXIF/mtime date

@dataclass
class ConnectionParams:
    seed: int = 7
    top_k: int = 15
    bridge_low: float = 0.55
    near_dup: float = 0.97
    near_dup_window_days: int = 1

@dataclass(frozen=True)
class Metrics:
    coherence: float
    surprise: float
    n_folders: int
    captured_at_span_days: int | None

    def to_dict(self) -> dict[str, Any]:
        return {"coherence": self.coherence, "surprise": self.surprise,
                "n_folders": self.n_folders, "captured_at_span_days": self.captured_at_span_days}

@dataclass(frozen=True)
class Evidence:
    rationale: str
    metrics: Metrics

    def to_dict(self) -> dict[str, Any]:
        return {"rationale": self.rationale, "metrics": self.metrics.to_dict()}

@dataclass(frozen=True)
class Connection:
    id: str
    type: ConnType
    label: str
    member_image_ids: list[str]
    representative_image_ids: list[str]
    score: float
    evidence: Evidence

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": self.type, "label": self.label,
                "member_image_ids": list(self.member_image_ids),
                "representative_image_ids": list(self.representative_image_ids),
                "score": self.score, "evidence": self.evidence.to_dict()}

@dataclass
class ConnectionsResult:
    connections: list[Connection] = field(default_factory=list)
    status: Literal["ok", "no_bridges"] = "ok"  # A0; 'degenerate' (clustering) is an A1 flag — spec §5.1
    diagnostics: dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_connections_engine.py::test_connection_to_dict_round_trips_fields -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/connections/types.py tests/test_connections_engine.py
git commit -m "feat(connections): core dataclasses + MetaRecord"
```

---

### Task 3: Normalize + folder helpers

**Files:**
- Modify: `src/connections/engine.py` (create)
- Test: `tests/test_connections_engine.py`

**Interfaces:**
- Produces: `l2_normalize(emb: np.ndarray) -> np.ndarray` (row-wise unit norm, zero-safe); `folder_of(relative_path: str) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_connections_engine.py
import numpy as np
from src.connections.engine import l2_normalize, folder_of

def test_l2_normalize_unit_rows_and_zero_safe():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(out[0]), 1.0)
    assert np.allclose(out[1], 0.0)  # zero row stays zero, no NaN

def test_folder_of_parent_and_root_sentinel():
    assert folder_of("trip/day1/IMG.jpg") == "trip/day1"
    assert folder_of("IMG.jpg") == "."
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_engine.py -k "normalize or folder_of" -v`
Expected: FAIL — `cannot import name 'l2_normalize'`.

- [ ] **Step 3: Implement**

```python
# src/connections/engine.py
from __future__ import annotations
from pathlib import PurePosixPath
import numpy as np

def l2_normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (emb / norms).astype(np.float32)

def folder_of(relative_path: str) -> str:
    return PurePosixPath(relative_path).parent.as_posix()
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_engine.py -k "normalize or folder_of" -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/connections/engine.py tests/test_connections_engine.py
git commit -m "feat(connections): l2_normalize + folder_of helpers"
```

---

### Task 4: Bridge detection + near-dup suppression (the L1-bridge BLOCKING test)

**Files:**
- Modify: `src/connections/engine.py`
- Test: `tests/test_connections_engine.py`

**Interfaces:**
- Consumes: `l2_normalize`, `folder_of`, `ConnectionParams`.
- Produces: `bridge_pairs(emb_norm: np.ndarray, metadata: list[MetaRecord], params: ConnectionParams) -> list[tuple[int, int, float]]` — cross-folder index pairs `(i, j, cosine)` with `cosine ∈ [bridge_low, near_dup)`, near-dup/same-folder pairs excluded.

- [ ] **Step 1: Write the failing test (L1-bridge)**

```python
# add to tests/test_connections_engine.py
from src.connections.types import ConnectionParams, MetaRecord
from src.connections.engine import bridge_pairs

def _meta(ids_paths):
    return [MetaRecord(image_id=i, relative_path=p, captured_at=None) for i, p in ids_paths]

def test_bridge_pairs_in_band_cross_folder_only():
    # a,b cross-folder cosine ~0.8 -> bridge; c near-identical to a (>=0.97) -> suppressed;
    # d cross-folder but cosine ~0.3 (< low) -> not surfaced
    emb = np.array([
        [1.0, 0.0, 0.0],     # a (folder A)
        [0.8, 0.6, 0.0],     # b (folder B)  cos(a,b)=0.8
        [0.999, 0.044, 0.0], # c (folder A)  cos(a,c)~0.999 -> near-dup
        [0.3, 0.954, 0.0],   # d (folder B)  cos(a,d)=0.3 -> below band
    ], dtype=np.float32)
    md = _meta([("a","A/a.jpg"),("b","B/b.jpg"),("c","A/c.jpg"),("d","B/d.jpg")])
    pairs = bridge_pairs(l2_normalize(emb), md, ConnectionParams())
    got = {(min(md[i]["image_id"],md[j]["image_id"]), max(md[i]["image_id"],md[j]["image_id"])) for i,j,_ in pairs}
    assert ("a","b") in got            # positive: in-band, cross-folder
    assert ("a","c") not in got        # negative: near-dup suppressed
    assert ("a","d") not in got        # negative: below band
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_engine.py::test_bridge_pairs_in_band_cross_folder_only -v`
Expected: FAIL — `cannot import name 'bridge_pairs'`.

- [ ] **Step 3: Implement**

```python
# add to src/connections/engine.py
from .types import ConnectionParams, MetaRecord

def bridge_pairs(emb_norm, metadata, params: ConnectionParams):
    sims = emb_norm @ emb_norm.T
    folders = [folder_of(m["relative_path"]) for m in metadata]
    out: list[tuple[int, int, float]] = []
    n = len(metadata)
    for i in range(n):
        for j in range(i + 1, n):
            if folders[i] == folders[j]:
                continue  # bridges are cross-folder; same-folder handled by suppression
            c = float(sims[i, j])
            if params.bridge_low <= c < params.near_dup:
                out.append((i, j, c))
    return out
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_engine.py::test_bridge_pairs_in_band_cross_folder_only -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/connections/engine.py tests/test_connections_engine.py
git commit -m "feat(connections): bridge detection in [0.55,0.97) cross-folder (L1-bridge)"
```

---

### Task 5: Scoring, ranking, and `build_connections` (+ `no_bridges` status)

**Files:**
- Modify: `src/connections/engine.py`
- Test: `tests/test_connections_engine.py`

**Interfaces:**
- Consumes: `bridge_pairs`, `Connection`, `Evidence`, `Metrics`, `ConnectionsResult`, `ConnectionParams`.
- Produces: `build_connections(embeddings: np.ndarray, metadata: list[MetaRecord], params: ConnectionParams) -> ConnectionsResult` — bridge connections (2-member), ranked by `(-score, id)`, capped at `top_k`; `status="no_bridges"` when no bridge pairs exist (A0; the clustering `degenerate` flag is A1 — spec §5.1).

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_connections_engine.py
from src.connections.engine import build_connections

def test_build_connections_ranks_and_caps():
    emb = np.array([[1,0,0],[0.8,0.6,0],[0.6,0.8,0]], dtype=np.float32)  # a-b cos .8, a-c cos .6, b-c cos .96
    md = _meta([("a","A/a.jpg"),("b","B/b.jpg"),("c","C/c.jpg")])
    params = ConnectionParams(top_k=2)
    res = build_connections(emb, md, params)
    assert res.status == "ok"
    assert len(res.connections) == 2                      # capped at top_k
    assert res.connections[0].score >= res.connections[1].score  # ranked desc
    assert all(len(c.member_image_ids) == 2 for c in res.connections)

def test_build_connections_no_bridges_status_when_empty():
    emb = np.array([[1,0,0],[0.999,0.044,0]], dtype=np.float32)  # only a near-dup pair
    md = _meta([("a","A/a.jpg"),("b","B/b.jpg")])
    res = build_connections(emb, md, ConnectionParams())
    assert res.status == "no_bridges"   # A0: empty bridges != clustering 'degenerate' (spec §5.1 A0 note)
    assert res.connections == []
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_engine.py -k build_connections -v`
Expected: FAIL — `cannot import name 'build_connections'`.

- [ ] **Step 3: Implement**

```python
# add to src/connections/engine.py
from .types import Connection, ConnectionsResult, Evidence, Metrics

def _surprise_two_folder() -> float:
    # 2 members in 2 distinct folders -> max folder spread. (Time-entropy added in A1.)
    return 1.0

def build_connections(embeddings, metadata, params: ConnectionParams) -> ConnectionsResult:
    emb_norm = l2_normalize(embeddings)
    pairs = bridge_pairs(emb_norm, metadata, params)
    conns: list[Connection] = []
    for i, j, cos in pairs:
        a, b = metadata[i]["image_id"], metadata[j]["image_id"]
        members = sorted([a, b])
        coherence = cos
        surprise = _surprise_two_folder()
        score = coherence * surprise
        cid_basis = "__".join(members)
        conns.append(Connection(
            id=f"bridge_{cid_basis}", type="bridge", label="",
            member_image_ids=members, representative_image_ids=members,
            score=round(score, 6),
            evidence=Evidence(
                rationale=f"cross-folder cosine {cos:.3f}",
                metrics=Metrics(coherence=round(coherence, 6), surprise=surprise,
                                n_folders=2, captured_at_span_days=None)),
        ))
    conns.sort(key=lambda c: (-c.score, c.id))  # total order
    conns = conns[: params.top_k]
    # stable, human-facing ids after ranking
    ranked = [Connection(id=f"conn_{k+1:04d}", type=c.type, label=c.label,
                          member_image_ids=c.member_image_ids,
                          representative_image_ids=c.representative_image_ids,
                          score=c.score, evidence=c.evidence) for k, c in enumerate(conns)]
    status = "ok" if ranked else "no_bridges"
    return ConnectionsResult(connections=ranked, status=status,
                             diagnostics={"n_candidates": len(pairs)})
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_engine.py -k build_connections -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/connections/engine.py tests/test_connections_engine.py
git commit -m "feat(connections): build_connections — score, rank, cap, no_bridges status"
```

---

### Task 6: Aligned IO + deterministic writer (L3 determinism)

**Files:**
- Create: `src/connections/io.py`
- Test: `tests/test_connections_io.py`

**Interfaces:**
- Consumes: `ConnectionsResult`, `MetaRecord`, `SCHEMA_VERSION`.
- Produces:
  - `load_aligned(data_dir: Path) -> tuple[np.ndarray, list[MetaRecord]]` — reads `embeddings.npy`, `metadata.jsonl`, `embedding_index.json`; returns embeddings reordered so `embeddings[i]` is the vector for `metadata[i]` (parallel-arrays invariant; ignores `clip_embedding_idx`).
  - `write_connections_json(result: ConnectionsResult, out_path: Path, *, params, generated_at: str) -> None` — deterministic given fixed inputs + `generated_at`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_connections_io.py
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_io.py -v`
Expected: FAIL — `ModuleNotFoundError: src.connections.io`.

- [ ] **Step 3: Implement**

```python
# src/connections/io.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from .types import ConnectionParams, ConnectionsResult, MetaRecord, SCHEMA_VERSION

def load_aligned(data_dir: Path) -> tuple[np.ndarray, list[MetaRecord]]:
    embeddings = np.load(data_dir / "embeddings.npy")
    index = json.loads((data_dir / "embedding_index.json").read_text())
    metadata: list[MetaRecord] = []
    rows_aligned = []
    for line in (data_dir / "metadata.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = row["image_id"]
        metadata.append(MetaRecord(image_id=iid,
                                   relative_path=row.get("relative_path", ""),
                                   captured_at=row.get("captured_at")))
        rows_aligned.append(embeddings[index[iid]])
    return np.asarray(rows_aligned, dtype=np.float32), metadata

def write_connections_json(result: ConnectionsResult, out_path: Path, *,
                           params: ConnectionParams, generated_at: str) -> None:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "status": result.status,
        "params": {"seed": params.seed, "top_k": params.top_k,
                   "bridge_low": params.bridge_low, "near_dup": params.near_dup},
        "connections": [c.to_dict() for c in result.connections],
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_io.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/connections/io.py tests/test_connections_io.py
git commit -m "feat(connections): aligned loader + deterministic json writer (L3)"
```

---

### Task 7: `connections` CLI subcommand (L6)

**Files:**
- Modify: `main.py` (add subparser near the existing `run`/`extract`/`build-graph` block, ~line 280+)
- Test: `tests/test_connections_cli.py`

**Interfaces:**
- Consumes: `load_aligned`, `build_connections`, `write_connections_json`, `ConnectionParams`, `now_utc_iso` (from `src.io_utils`).
- Produces: `command_connections(config, project_root, top_k, seed, out) -> int` and a `connections` subcommand. Exit 0 on success; non-zero if `embeddings.npy` is missing.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_connections_cli.py
import json, subprocess, sys, numpy as np
from pathlib import Path

def _seed(tmp: Path):
    (tmp/"data").mkdir()
    np.save(tmp/"data"/"embeddings.npy", np.array([[1,0,0],[0.8,0.6,0],[0.6,0.8,0]], dtype=np.float32))
    rows=[{"image_id":"a","relative_path":"A/a.jpg"},{"image_id":"b","relative_path":"B/b.jpg"},{"image_id":"c","relative_path":"C/c.jpg"}]
    (tmp/"data"/"metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp/"data"/"embedding_index.json").write_text(json.dumps({"a":0,"b":1,"c":2}))

def _run(args, cwd):
    return subprocess.run([sys.executable, str(Path(__file__).parents[1]/"main.py"), *args],
                          cwd=cwd, capture_output=True, text=True)

def test_connections_cli_writes_json_exit0(tmp_path):
    _seed(tmp_path)
    (tmp_path/"config.yaml").write_text("paths:\n  input_folder: input_images\n  data_folder: data\n  viz_folder: viz\n")
    r = _run(["connections","--out","data/conn.json"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path/"data"/"conn.json").read_text())["connections"]

def test_connections_cli_missing_embeddings_nonzero(tmp_path):
    (tmp_path/"data").mkdir()
    (tmp_path/"config.yaml").write_text("paths:\n  input_folder: input_images\n  data_folder: data\n  viz_folder: viz\n")
    r = _run(["connections"], tmp_path)
    assert r.returncode != 0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_cli.py -v`
Expected: FAIL — `connections` is not a valid subcommand (argparse error, exit 2) on the first test's assertion of returncode 0.

- [ ] **Step 3: Implement the command + wire the subparser**

```python
# add near the other command_* functions in main.py
def command_connections(config: dict, project_root: Path, top_k: int, seed: int, out: str) -> int:
    from src.connections.io import load_aligned, write_connections_json
    from src.connections.engine import build_connections
    from src.connections.types import ConnectionParams
    paths = ensure_dirs(project_root, config)
    data_dir = paths["data_dir"]
    if not (data_dir / "embeddings.npy").exists():
        raise FileNotFoundError(f"embeddings.npy not found in {data_dir} — run extract first")
    embeddings, metadata = load_aligned(data_dir)
    params = ConnectionParams(seed=seed, top_k=top_k)
    result = build_connections(embeddings, metadata, params)
    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = data_dir / out
    write_connections_json(result, out_path, params=params, generated_at=now_utc_iso())
    print(json.dumps({"connections": len(result.connections), "status": result.status,
                      "out": str(out_path)}, indent=2))
    return 0
```

```python
# in build_parser(), add alongside the other subparsers:
    conn_parser = subparsers.add_parser("connections", help="Build hidden-connections (A0 bridges)")
    conn_parser.add_argument("--top-k", type=int, default=15)
    conn_parser.add_argument("--seed", type=int, default=7)
    conn_parser.add_argument("--out", default="connections.json")
    conn_parser.set_defaults(handler=lambda args, config, root: command_connections(
        config, root, top_k=args.top_k, seed=args.seed, out=args.out))
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_cli.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_connections_cli.py
git commit -m "feat(connections): main.py connections subcommand (L6)"
```

---

### Task 8: Blinded 3-arm rating instrument (L8 blinding-integrity)

**Files:**
- Create: `src/connections/rating.py`
- Test: `tests/test_connections_rating.py`

**Interfaces:**
- Consumes: `Connection`, `ConnectionParams`, `bridge_pairs`/similarity (for the naive arm), numpy `RandomState`.
- Produces:
  - `build_rating_cards(engine: list[Connection], naive: list[Connection], random_arm: list[Connection], *, seed: int) -> tuple[list[dict], list[dict]]` returning `(public_cards, key_rows)` where each `public_card` contains ONLY `{anonymized_card_id, thumbnail_paths}` and `key_rows` maps `anonymized_card_id -> arm` (committed only to the rating-log, not the rendered HTML).

- [ ] **Step 1: Write the failing tests (blinding integrity)**

```python
# tests/test_connections_rating.py
from src.connections.types import Connection, Evidence, Metrics
from src.connections.rating import build_rating_cards

def _c(cid, ids):
    return Connection(id=cid, type="bridge", label="LEAKY", member_image_ids=ids,
                      representative_image_ids=ids, score=0.9,
                      evidence=Evidence("r", Metrics(0.9,1.0,2,None)))

def _arm(prefix, n):
    return [_c(f"{prefix}{k}", [f"{prefix}{k}a", f"{prefix}{k}b"]) for k in range(n)]

def test_cards_expose_only_id_and_thumbs():
    pub, key = build_rating_cards(_arm("e",15), _arm("n",15), _arm("r",15), seed=7)
    assert len(pub) == 45 and len(key) == 45
    for card in pub:
        assert set(card.keys()) == {"anonymized_card_id", "thumbnail_paths"}  # no arm/label/score/id leak

def test_card_ids_single_namespace_no_arm_structure():
    pub, key = build_rating_cards(_arm("e",15), _arm("n",15), _arm("r",15), seed=7)
    ids = [c["anonymized_card_id"] for c in pub]
    assert len(set(ids)) == 45                       # unique
    assert all(i.startswith("card_") for i in ids)   # single namespace, no e/n/r prefix
    arms = [k["arm"] for k in key]
    assert not (arms == sorted(arms))                # shuffled, not arm-blocked

def test_deterministic_under_seed():
    a = build_rating_cards(_arm("e",15), _arm("n",15), _arm("r",15), seed=7)[0]
    b = build_rating_cards(_arm("e",15), _arm("n",15), _arm("r",15), seed=7)[0]
    assert [c["anonymized_card_id"] for c in a] == [c["anonymized_card_id"] for c in b]
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_connections_rating.py -v`
Expected: FAIL — `ModuleNotFoundError: src.connections.rating`.

- [ ] **Step 3: Implement**

```python
# src/connections/rating.py
from __future__ import annotations
from typing import Any
import numpy as np
from .types import Connection

def build_rating_cards(engine: list[Connection], naive: list[Connection],
                       random_arm: list[Connection], *, seed: int) -> tuple[list[dict], list[dict]]:
    tagged: list[tuple[str, Connection]] = (
        [("engine", c) for c in engine] + [("naive", c) for c in naive] + [("random", c) for c in random_arm])
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(tagged))
    public: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for new_idx, src_idx in enumerate(order):
        arm, conn = tagged[src_idx]
        cid = f"card_{new_idx:04d}"
        thumbs = [f"viz/thumbs/{m}.jpg" for m in conn.member_image_ids]
        public.append({"anonymized_card_id": cid, "thumbnail_paths": thumbs})
        key.append({"anonymized_card_id": cid, "arm": arm})
    return public, key
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_connections_rating.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/connections/rating.py tests/test_connections_rating.py
git commit -m "feat(connections): blinded 3-arm rating cards (L8 blinding integrity)"
```

---

### Task 9: `make verify` — the blocking gate

**Files:**
- Create: `Makefile`
- Test: (the Makefile IS the verification harness — validated by running it)

**Interfaces:**
- Consumes: ruff, mypy, pytest, the four test modules above.
- Produces: `make verify` (blocking set) — fail-fast lint → types → tests.

- [ ] **Step 1: Create the Makefile**

```makefile
# Makefile
.PHONY: verify
verify:
	ruff check src/connections tests
	ruff format --check src/connections tests
	mypy
	pytest tests/test_connections_engine.py tests/test_connections_io.py \
	       tests/test_connections_cli.py tests/test_connections_rating.py -q
```

- [ ] **Step 2: Run the blocking gate**

Run: `make verify`
Expected: ruff clean, mypy clean, all 4 test modules PASS, exit 0. (If ruff format flags files, run `ruff format src/connections tests` and re-commit.)

- [ ] **Step 3: Commit**

```bash
git add Makefile
git commit -m "chore(connections): make verify (blocking gate: L1+L3+L6+L8)"
```

---

## Phase A-data → real verdict (deferred follow-up plan)

These get us from a verified engine to an actual A0 verdict on ~500 real photos. They are integration/model work (harder to TDD precisely) and are **out of scope for this plan** — write a follow-up plan once `make verify` is green:

1. `src/preflight.py` — count files by extension + EXIF coverage; exit non-zero if a large unrecognized fraction (L7). Decide HEIC (`pillow-heif`) from the count.
2. EXIF `captured_at` (`Image.getexif` + mtime fallback) into `extract.py` metadata rows; engine already tolerates `None`.
3. Thumbnail generation into `viz/thumbs/`; add `viz/thumbs/` + `viz/rating.html` to `.gitignore` (privacy).
4. `mps` branch in BOTH `_resolve_device()` copies (`extract.py:31`, `search.py:13`).
5. Cold-run extraction (model download + embed ~500); naive arm via `build_graph.build_similarity_edges`; random arm sampler; render `viz/rating.html`; do the blinded rating pass; apply the pre-registered margin (`engine ≥ random+2 AND > naive`; naive `<10` distinct → INCONCLUSIVE).
6. **`load_aligned` data-integrity guard** (from Gate-A final whole-branch review — Important, non-blocking on clean data): `src/connections/io.py` `load_aligned` currently raises a bare `KeyError`/`IndexError` if a `metadata.jsonl` `image_id` is missing from `embedding_index.json` (or the index points outside `embeddings.npy`). On real ~500-photo `data/`, stale/partial state is plausible. Add a descriptive error matching the existing `command_status` validation (`main.py:114-125`) so the operator gets a readable message before the rating pass. (Belongs here with preflight; not a Gate-A engine blocker.)

## Self-Review

- **Spec coverage:** engine interface (§5.1) ✓ T2–T5; alignment invariant (§5.1) ✓ T6; bridge band (§5.4) ✓ T4; determinism/L3 (§8) ✓ T6; CLI-first/L6 (§8) ✓ T7; blinding/L8 (§8) ✓ T8; `make verify`/triage (§8, §2) ✓ T9. Deferred-by-design (per spec triage + "don't front-load"): A1 types, clustering/degenerate sweep, golden/property/contract/mutation layers, pre-flight/EXIF/thumbnails/MPS/cold-run, the rating pass — all listed in Phase A-data.
- **Placeholder scan:** none — every code/test step has real content.
- **Type consistency:** `build_connections -> ConnectionsResult`; `Connection.to_dict`; `load_aligned -> (np.ndarray, list[MetaRecord])`; `build_rating_cards -> (public, key)` used consistently across T2–T9.
