# Hidden-Connections Phase A-data → A0 Verdict Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This plan also honours Matt Pocock's `implement`/`tdd` skills: TDD the **pre-agreed testable seams** (Tasks 1–8) one vertical slice at a time (RED→GREEN→commit, never batch tests); the **cold-run + human blind rating** (Task 9) is an irreducibly manual procedure, not a TDD target.

**Goal:** Take the verified, committed model-free `connections` engine from a synthetic-only artifact to a real **Gate A (A0) substance verdict** on ~500 real photos — by adding the input-corpus plumbing (format/EXIF pre-flight, `captured_at`, thumbnails, MPS), the blinded 3-arm rating instrument's data/render path, the pre-registered margin computation, and a hardened data-integrity loader, then running the cold-run extraction and the owner's blinded rating pass.

**Architecture:** New code is split so the model-free constraint and the surgical verify-gate scope both hold. Pure/testable seams become small focused modules: a shared `src/device.py` (`resolve_device`), `src/image_meta.py` (EXIF + thumbnail helpers), `src/preflight.py` (corpus guard), and `src/connections/arms.py` (naive/random arms + Gate-A verdict). `extract.py`/`search.py` are edited only at their call sites to consume the new helpers. The rating instrument's render path extends `src/connections/rating.py`. The cold-run extraction and the human rating pass are run via the CLI on real data and are explicitly **not** automated.

**Tech Stack:** Python 3.10 syntax (`from __future__ import annotations`) on the project `.venv` (Python 3.11.15, numpy 1.26.4 `<2`); numpy, Pillow (already a runtime dep), stdlib only for the rest; pytest + ruff + mypy (dev). Cold-run only: torch + transformers + ultralytics (heavy, lazy-imported, installed just-in-time for Task 9). Make for the verify gate.

## Global Constraints

[Every task's requirements implicitly include this section. Values copied verbatim from the spec / Gate-A plan.]

- **Python 3.10 syntax**; every new module starts with `from __future__ import annotations`. Code runs on the `.venv` (Python 3.11.15); mypy `python_version = "3.10"`.
- **`numpy<2`** — the `.venv` has numpy 1.26.4. Do NOT install into system python. Run all tooling via `.venv/bin/...`; run the gate with `PATH="$(pwd)/.venv/bin:$PATH" make verify`.
- **Model-free `src/connections/`:** `engine.py`, `types.py`, `io.py`, `rating.py`, **and the new `arms.py`** MUST NOT import torch/transformers/ultralytics. `arms.py` may import `src.build_graph` (verified torch-free) and `src.connections.engine` helpers. Only the cold-run/extraction path (`extract.py`, `extract_clip.py`, `search.py`, `src/device.py`'s lazy `import torch`) touches models.
- **Surgical verify-gate scope:** `make verify` lints/types `src/connections` + an explicit file list — it deliberately excludes pre-existing `extract.py`/`report.py`. New gated code goes in new focused modules; `extract.py`/`search.py` get only minimal call-site edits. Each task that adds a new gated module/test extends the Makefile gated-paths list and the pyproject mypy `files` list so `make verify` stays green after every task.
- **Determinism:** a single `seed` (default 7) threads through every random op (`numpy.random.RandomState`). Total-order sort is `(-score, id)`.
- **Bridge band / suppression (§5.4):** cross-folder pair is a bridge iff `cosine ∈ [0.55, 0.97)`. `≥ 0.97` = near-dup (suppressed). `folder` key = `PurePosixPath(relative_path).parent.as_posix()`; root → `"."`. (Already implemented in `engine.py`; reuse `engine.folder_of`, `ConnectionParams.near_dup`.)
- **EXIF graceful degradation:** missing `captured_at` is **per-file** (`None`), never global; date-less members rank on folder separation only. `captured_at` is an ISO-8601 date string or `None`.
- **HEIC is conditional:** add `pillow-heif` + `.heic/.heif` **only if** the pre-flight reports a material HEIC fraction; otherwise scope HEIC out with a logged count. Do NOT add `pillow-heif` speculatively.
- **Rating margin (pre-registered, NEVER rescaled):** over equal-N 15-card arms — **PASS** iff `engine distinct-valuable ≥ 3` AND `engine wrong ≤ 5` AND `engine valuable ≥ random + 2` AND `engine valuable > naive`. **KILL** if `engine valuable < 2` OR fails the random/naive margin. **INCONCLUSIVE** if the naive arm yields `< 10` distinct cards (down-match) — do not rescale. Else **TUNE-ONCE**.
- **Privacy:** `viz/thumbs/` and `viz/rating.html` are local-only → add to `.gitignore`. The blinded rating-log CSV (no image content — only `anonymized_card_id, arm, rating, timestamp`) is the committed artifact.
- **`thumbnail_paths` convention:** rating cards derive `viz/thumbs/<image_id>.jpg`; thumbnails are written as `<image_id>.jpg`.
- Source of truth: [the spec](../specs/2026-06-19-img-network-hidden-connections-spike-design.md). Predecessor: [the Gate-A plan](2026-06-19-hidden-connections-gateA.md).

## File Structure

| File | Responsibility | Gated? |
|---|---|---|
| `src/connections/io.py` (modify) | `load_aligned` — add descriptive data-integrity guard (missing/out-of-range `image_id`) | yes (existing) |
| `src/device.py` (create) | `resolve_device()` — `cuda → mps → cpu`, lazy torch, shared by extract + search | **new** |
| `src/image_meta.py` (create) | `read_captured_at(img, path)` (EXIF + mtime fallback) + `write_thumbnail(img, out_path, max_px)` | **new** |
| `src/extract.py` (modify) | call `resolve_device()`; in the precheck PIL block read `captured_at` + write thumbnail; add `captured_at` to the metadata row | no (call-site edits only) |
| `src/search.py` (modify) | call `resolve_device()` (drop local copy) | no (call-site edit only) |
| `src/preflight.py` (create) | corpus format/EXIF guard: counts by extension, EXIF coverage, HEIC flag, exit non-zero on large unrecognized fraction (L7) | **new** |
| `src/connections/arms.py` (create) | `build_naive_arm`, `build_random_arm`, `compute_gate_a_verdict`, `naive_distinct_count` | **new** |
| `src/connections/rating.py` (modify) | add `render_rating_html(cards, out_path)` (no-leak HTML) + key/CSV writers | yes (existing) |
| `main.py` (modify) | add `preflight`, `rating`, `verdict` subcommands; (optional) preflight gate in `command_run` | no (additive) |
| `.gitignore` (modify) | ignore `viz/thumbs/` + `viz/rating.html` | — |
| `tests/test_connections_io.py` (modify) | guard tests (Task 1) | gated |
| `tests/test_device.py` (create) | `resolve_device` matrix (Task 2) | **new gated** |
| `tests/test_image_meta.py` (create) | EXIF/thumbnail helpers (Task 3) | **new gated** |
| `tests/test_preflight.py` (create) | corpus guard (Task 5) | **new gated** |
| `tests/test_connections_arms.py` (create) | naive/random arms + verdict (Tasks 6–7) | **new gated** |
| `tests/test_connections_rating.py` (modify) | HTML no-leak render (Task 8) | gated |
| `tests/test_connections_cli.py` (modify) | `preflight`/`rating` CLI smoke (Tasks 5, 8) | gated |
| `Makefile` (modify) | extend gated paths + pytest enumeration | — |
| `pyproject.toml` (modify) | extend mypy `files` | — |

> **Manual (Task 9, not automated):** place the ~500 photos, `pip install -r requirements.txt` into `.venv`, run the cold-run extraction (model download + embed), the Gate-0 eyeball, build `connections.json` + the rating instrument, the owner's blinded rating pass, then `verdict`. Requires the human owner and the real corpus — see the prerequisites gate at the top of Task 9.

---

### Task 1: `load_aligned` data-integrity guard (deferred Important review finding)

**Files:**
- Modify: `src/connections/io.py:12-30`
- Test: `tests/test_connections_io.py` (existing — already in the verify gate; no Makefile/pyproject change)

**Interfaces:**
- Consumes: nothing new.
- Produces: `load_aligned(data_dir)` raises a descriptive `ValueError` (mirroring `validate_artifacts`' f-string style) when a `metadata.jsonl` row lacks `image_id`, when an `image_id` is missing from `embedding_index.json`, or when its index is out of range — instead of a bare `KeyError`/`IndexError`. Return type unchanged: `tuple[np.ndarray, list[MetaRecord]]`.

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_connections_io.py
import json, numpy as np, pytest
from pathlib import Path
from src.connections.io import load_aligned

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
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_io.py -k "raises_descriptive" -v`
Expected: FAIL — bare `KeyError`/`IndexError` raised, not `ValueError` (so `pytest.raises(ValueError)` fails).

- [ ] **Step 3: Implement the guard**

Replace the loop body in `src/connections/io.py` `load_aligned` (current lines 12-30) with:

```python
def load_aligned(data_dir: Path) -> tuple[np.ndarray, list[MetaRecord]]:
    embeddings = np.load(data_dir / "embeddings.npy")
    index = json.loads((data_dir / "embedding_index.json").read_text())
    metadata: list[MetaRecord] = []
    rows_aligned = []
    for line_no, line in enumerate(
        (data_dir / "metadata.jsonl").read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if "image_id" not in row:
            raise ValueError(f"metadata.jsonl line {line_no}: row missing 'image_id': {row!r}")
        iid = row["image_id"]
        if iid not in index:
            raise ValueError(
                f"image_id {iid!r} from metadata.jsonl is missing from embedding_index.json"
            )
        emb_idx = index[iid]
        if not isinstance(emb_idx, int) or emb_idx < 0 or emb_idx >= len(embeddings):
            raise ValueError(
                f"embedding_index[{iid!r}] = {emb_idx} is out of range for "
                f"embeddings of length {len(embeddings)}"
            )
        metadata.append(
            MetaRecord(
                image_id=iid,
                relative_path=row.get("relative_path", ""),
                captured_at=row.get("captured_at"),
            )
        )
        rows_aligned.append(embeddings[emb_idx])
    return np.asarray(rows_aligned, dtype=np.float32), metadata
```

- [ ] **Step 4: Run to verify pass (+ no regression)**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_io.py -v`
Expected: PASS (new guard tests + the pre-existing alignment/determinism tests).

- [ ] **Step 5: Commit**

```bash
git add src/connections/io.py tests/test_connections_io.py
git commit -m "fix(connections): descriptive data-integrity guard in load_aligned"
```

---

### Task 2: Shared `resolve_device()` with MPS branch (seed #4)

**Files:**
- Create: `src/device.py`, `tests/test_device.py`
- Modify: `src/extract.py` (drop local `_resolve_device`, import + call shared), `src/search.py` (same), `Makefile` (gated paths + pytest), `pyproject.toml` (mypy files)

**Interfaces:**
- Produces: `resolve_device() -> str` returning `"cuda"`, `"mps"`, or `"cpu"` in that priority order; `"cpu"` if torch is unavailable or errors. Replaces the two byte-identical `_resolve_device` copies (`extract.py:31-37`, `search.py:13-19`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_device.py
from __future__ import annotations
import sys, types
import pytest
from src.device import resolve_device

class _Backends:
    class mps:
        _v = False
        @classmethod
        def is_available(cls): return cls._v

def _fake_torch(cuda: bool, mps: bool):
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    backends = types.ModuleType("torch.backends")
    backends.mps = types.SimpleNamespace(is_available=lambda: mps)
    t.backends = backends
    return t

@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"),
    (True, False, "cuda"),
    (False, True, "mps"),
    (False, False, "cpu"),
])
def test_resolve_device_priority(monkeypatch, cuda, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda, mps))
    monkeypatch.setitem(sys.modules, "torch.backends", sys.modules["torch"].backends)
    assert resolve_device() == expected

def test_resolve_device_torch_absent_returns_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    assert resolve_device() == "cpu"
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_device.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.device'`.

- [ ] **Step 3: Implement the shared helper**

```python
# src/device.py
from __future__ import annotations


def resolve_device() -> str:
    """Return the best available torch device: cuda -> mps -> cpu.

    Lazy-imports torch so model-free callers never trigger the import.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"
```

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_device.py -v`
Expected: PASS (5 cases).

- [ ] **Step 5: Refactor the two call sites to use the shared helper**

In `src/extract.py`: delete the local `_resolve_device` (lines 31-37), add `from src.device import resolve_device` to the imports, and change the call (around line 170) from `device = _resolve_device()` to `device = resolve_device()`.

In `src/search.py`: delete the local `_resolve_device` (lines 13-19), add `from src.device import resolve_device`, and change the call (around line 56) from `device = _resolve_device()` to `device = resolve_device()`.

- [ ] **Step 6: Verify the refactor imports cleanly (no behavior change)**

Run: `PATH="$(pwd)/.venv/bin:$PATH" python -c "import src.extract, src.search; print('import OK')"`
Expected: prints `import OK`, exit 0 (no `NameError` from the removed local function, no leftover reference).

- [ ] **Step 7: Wire the new module + test into the verify gate**

In `Makefile`, introduce a gated-paths variable and use it (replaces the hard-coded `src/connections tests` in the two ruff lines), and add the new test file to pytest:

```makefile
# Makefile
.PHONY: verify
GATED = src/connections src/device.py
verify:
	ruff check $(GATED) tests
	ruff format --check $(GATED) tests
	mypy
	pytest tests/test_connections_engine.py tests/test_connections_io.py \
	       tests/test_connections_cli.py tests/test_connections_rating.py \
	       tests/test_device.py -q
```

In `pyproject.toml`, extend the mypy `files` list (line 13) to add the new source module + test:

```toml
files = ["src/connections", "src/device.py", "tests/test_connections_engine.py", "tests/test_connections_io.py", "tests/test_connections_cli.py", "tests/test_connections_rating.py", "tests/test_device.py"]
```

- [ ] **Step 8: Run the full gate**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify`
Expected: ruff clean, mypy clean, all tests PASS, exit 0. (If `ruff format --check` flags files, run `ruff format $(GATED) tests` and re-stage.)

- [ ] **Step 9: Commit**

```bash
git add src/device.py tests/test_device.py src/extract.py src/search.py Makefile pyproject.toml
git commit -m "feat(device): shared resolve_device with mps branch (cuda->mps->cpu)"
```

---

### Task 3: EXIF + thumbnail helpers (`src/image_meta.py`) (seeds #2, #3)

**Files:**
- Create: `src/image_meta.py`, `tests/test_image_meta.py`
- Modify: `Makefile`, `pyproject.toml`

**Interfaces:**
- Produces:
  - `read_captured_at(img: Image.Image, path: Path) -> str | None` — ISO-8601 date (`"YYYY-MM-DD"`). Tries EXIF `DateTimeOriginal` (tag 36867, in the Exif sub-IFD), then `DateTime` (tag 306, base IFD), then file-mtime fallback. Always returns a date (mtime guarantees non-`None` for a readable file); returns `None` only if even `stat()` fails.
  - `write_thumbnail(img: Image.Image, out_path: Path, max_px: int = 256) -> None` — writes a web-safe RGB JPEG ≤ `max_px` on the long side; creates parent dirs.

> **Test-gap note (honest, per "no silent caps"):** the fixture exercises the **base `DateTime` (306)** + **mtime** branches (those round-trip cleanly through Pillow). The preferred-`DateTimeOriginal` (36867) sub-IFD branch is implemented but verified by the Task-9 cold-run observation, not a unit test — constructing a sub-IFD fixture is disproportionate for a spike.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_image_meta.py
from __future__ import annotations
import os, time
from pathlib import Path
from PIL import Image
from src.image_meta import read_captured_at, write_thumbnail

def _img(path: Path, exif_datetime: str | None = None, size=(800, 600)):
    im = Image.new("RGB", size, "blue")
    if exif_datetime is not None:
        exif = im.getexif()
        exif[306] = exif_datetime  # base-IFD DateTime, round-trips through Pillow
        im.save(path, exif=exif)
    else:
        im.save(path)
    return path

def test_read_captured_at_from_exif_date(tmp_path):
    p = _img(tmp_path / "a.jpg", exif_datetime="2021:07:15 10:30:00")
    with Image.open(p) as im:
        assert read_captured_at(im, p) == "2021-07-15"

def test_read_captured_at_mtime_fallback(tmp_path):
    p = _img(tmp_path / "b.jpg", exif_datetime=None)
    target = time.mktime((2019, 3, 4, 12, 0, 0, 0, 0, -1))
    os.utime(p, (target, target))
    with Image.open(p) as im:
        assert read_captured_at(im, p) == "2019-03-04"

def test_write_thumbnail_shrinks_long_side(tmp_path):
    p = _img(tmp_path / "c.jpg", size=(800, 600))
    out = tmp_path / "thumbs" / "c.jpg"
    with Image.open(p) as im:
        write_thumbnail(im, out, max_px=256)
    assert out.exists()
    with Image.open(out) as t:
        assert max(t.size) <= 256
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_image_meta.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.image_meta'`.

- [ ] **Step 3: Implement the helpers**

```python
# src/image_meta.py
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from PIL import Image
from PIL.ExifTags import IFD

_DATETIME_ORIGINAL = 36867  # Exif sub-IFD: DateTimeOriginal
_DATETIME = 306             # base IFD: DateTime


def _parse_exif_datetime(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    return dt.date().isoformat()


def read_captured_at(img: Image.Image, path: Path) -> str | None:
    """ISO date from EXIF DateTimeOriginal, then DateTime, then file mtime."""
    try:
        exif = img.getexif()
    except Exception:
        exif = None
    if exif is not None:
        try:
            sub = exif.get_ifd(IFD.Exif)
        except Exception:
            sub = {}
        parsed = _parse_exif_datetime(sub.get(_DATETIME_ORIGINAL))
        if parsed:
            return parsed
        parsed = _parse_exif_datetime(exif.get(_DATETIME))
        if parsed:
            return parsed
    try:
        return date.fromtimestamp(path.stat().st_mtime).isoformat()
    except Exception:
        return None


def write_thumbnail(img: Image.Image, out_path: Path, max_px: int = 256) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = img.convert("RGB")
    thumb.thumbnail((max_px, max_px))
    thumb.save(out_path, format="JPEG", quality=85)
```

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_image_meta.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Wire into the verify gate**

`Makefile` — extend `GATED` and the pytest list:

```makefile
GATED = src/connections src/device.py src/image_meta.py
```
```makefile
	pytest tests/test_connections_engine.py tests/test_connections_io.py \
	       tests/test_connections_cli.py tests/test_connections_rating.py \
	       tests/test_device.py tests/test_image_meta.py -q
```

`pyproject.toml` — add `"src/image_meta.py"` and `"tests/test_image_meta.py"` to mypy `files`.

- [ ] **Step 6: Run the gate + commit**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify` → expect exit 0.

```bash
git add src/image_meta.py tests/test_image_meta.py Makefile pyproject.toml
git commit -m "feat(image-meta): EXIF captured_at + thumbnail helpers"
```

---

### Task 4: Wire `captured_at` + thumbnails into extraction + privacy `.gitignore` (seeds #2, #3)

**Files:**
- Modify: `src/extract.py` (precheck PIL block ~L142-164; metadata row ~L254-274), `.gitignore`
- Test: a focused row-shape test via a new tiny helper is overkill here; this task is integration wiring verified by (a) a model-free import smoke and (b) Task-9's cold-run. The EXIF/thumbnail *logic* is already unit-tested in Task 3.

**Interfaces:**
- Consumes: `read_captured_at`, `write_thumbnail` (Task 3); `resolve_device` already wired (Task 2).
- Produces: extraction now (1) captures `captured_at` per image and writes it into each new `metadata.jsonl` row, and (2) writes `viz/thumbs/<image_id>.jpg`. `load_aligned`/engine already tolerate `captured_at` and the `viz/thumbs/<id>.jpg` convention.

> **Carry-forward caveat (document in the commit body):** for *unchanged* images the row is carried from `old_metadata_map` (extract.py ~L297) and will lack `captured_at` until reprocessed. The Task-9 cold-run is a from-scratch run (all images new), so every row gets `captured_at` on the verdict run. No backfill is added (YAGNI for the spike).

- [ ] **Step 1: Capture `captured_at` + thumbnail inside the open-image block**

In `src/extract.py`, add the helper import to the import block: `from src.image_meta import read_captured_at, write_thumbnail`. Add a `captured_at_map: dict[str, str | None] = {}` alongside `image_sizes` (near L144). Then, **inside** the existing `with Image.open(image.path) as img:` block (before it closes, ~L148-150), after `image_sizes[image.image_id] = rgb.size`, add:

```python
                captured_at_map[image.image_id] = read_captured_at(img, image.path)
                write_thumbnail(rgb, viz_dir / "thumbs" / f"{image.image_id}.jpg")
```

`viz_dir` must be in scope in this function. If it is not already resolved, add near the top of the function (mirroring how `data_dir` is obtained): `viz_dir = ensure_dirs(project_root, config)["viz_dir"]` — verify the exact local variable available for paths during the subagent task and reuse it rather than re-calling `ensure_dirs` if a paths dict already exists.

- [ ] **Step 2: Add `captured_at` to the metadata row**

In the metadata-row dict (`src/extract.py` ~L260-269), add the field after `"relative_path"` (mirroring the `image_sizes.get(...)` default idiom):

```python
            "captured_at": captured_at_map.get(item.image_id),
```

- [ ] **Step 3: Verify extraction module still imports cleanly**

Run: `PATH="$(pwd)/.venv/bin:$PATH" python -c "import src.extract; print('import OK')"`
Expected: prints `import OK`, exit 0.

- [ ] **Step 4: Add privacy ignores**

In `.gitignore`, under the `# Generated artifacts` block (after `viz/previews/`), add:

```gitignore
viz/thumbs/
viz/rating.html
```

- [ ] **Step 5: Confirm the ignores take effect**

Run: `git check-ignore viz/thumbs/x.jpg viz/rating.html`
Expected: both paths echoed back (they are ignored).

- [ ] **Step 6: Commit**

```bash
git add src/extract.py .gitignore
git commit -m "feat(extract): persist captured_at + write thumbnails; gitignore private viz outputs

Unchanged-image rows carry forward without captured_at until reprocessed;
the Task-9 cold-run is from-scratch so all rows get it. No backfill (spike)."
```

---

### Task 5: `src/preflight.py` corpus format/EXIF guard + `preflight` CLI (seed #1, L7)

**Files:**
- Create: `src/preflight.py`, `tests/test_preflight.py`
- Modify: `main.py` (new subcommand), `Makefile`, `pyproject.toml`, `tests/test_connections_cli.py` (CLI smoke)

**Interfaces:**
- Produces:
  - `scan_corpus(input_dir: Path, formats: list[str]) -> dict` — returns `{"total": int, "by_ext": {ext: count}, "recognized": int, "unrecognized": int, "unrecognized_fraction": float, "heic": int, "exif_coverage": float}`. `exif_coverage` = fraction of **recognized JPEG/JPEG-capable** files carrying a parseable EXIF date.
  - `preflight_errors(report: dict, *, max_unrecognized_fraction: float = 0.10) -> list[str]` — human-readable errors (empty = clean), mirroring `validate_artifacts` f-string style. Non-empty when the unrecognized fraction exceeds the threshold; a non-zero HEIC count is reported as an informational error string the operator must acknowledge.
  - `command_preflight(config, project_root) -> int` — prints the report JSON; returns `1` if `preflight_errors` is non-empty, else `0`. (Mirrors `command_validate`.)

> **Threshold pinned to a concrete number** (spec L7): `max_unrecognized_fraction = 0.10`. HEIC is flagged whenever `heic > 0` so the operator decides `pillow-heif` per the Global Constraint.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_preflight.py
from __future__ import annotations
from pathlib import Path
from PIL import Image
from src.preflight import scan_corpus, preflight_errors

FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".gif"]

def _jpg(path: Path, with_date=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (32, 32), "red")
    if with_date:
        exif = im.getexif(); exif[306] = "2020:01:02 03:04:05"
        im.save(path, exif=exif)
    else:
        im.save(path)

def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"x")

def test_scan_corpus_counts_and_exif(tmp_path):
    _jpg(tmp_path / "a.jpg", with_date=True)
    _jpg(tmp_path / "sub" / "b.jpg", with_date=False)
    _touch(tmp_path / "c.heic")
    rep = scan_corpus(tmp_path, FORMATS)
    assert rep["total"] == 3 and rep["recognized"] == 2
    assert rep["heic"] == 1 and rep["by_ext"][".heic"] == 1
    assert 0.0 <= rep["exif_coverage"] <= 1.0 and rep["exif_coverage"] == 0.5

def test_preflight_errors_clean_dir_is_empty(tmp_path):
    _jpg(tmp_path / "a.jpg")
    assert preflight_errors(scan_corpus(tmp_path, FORMATS)) == []

def test_preflight_errors_high_unrecognized_fraction(tmp_path):
    _jpg(tmp_path / "a.jpg")
    for n in range(9):
        _touch(tmp_path / f"junk{n}.xyz")
    errs = preflight_errors(scan_corpus(tmp_path, FORMATS))
    assert errs and any("unrecognized" in e for e in errs)

def test_preflight_errors_flags_heic(tmp_path):
    _jpg(tmp_path / "a.jpg"); _touch(tmp_path / "p.heic")
    errs = preflight_errors(scan_corpus(tmp_path, FORMATS))
    assert any("heic" in e.lower() for e in errs)
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_preflight.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.preflight'`.

- [ ] **Step 3: Implement**

```python
# src/preflight.py
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.image_meta import read_captured_at

_EXIF_CAPABLE = {".jpg", ".jpeg"}  # formats that meaningfully carry EXIF dates


def scan_corpus(input_dir: Path, formats: list[str]) -> dict:
    allowed = {ext.lower() for ext in formats}
    by_ext: dict[str, int] = {}
    recognized_paths: list[Path] = []
    total = 0
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        total += 1
        ext = path.suffix.lower()
        by_ext[ext] = by_ext.get(ext, 0) + 1
        if ext in allowed:
            recognized_paths.append(path)
    recognized = len(recognized_paths)
    unrecognized = total - recognized
    exif_capable = [p for p in recognized_paths if p.suffix.lower() in _EXIF_CAPABLE]
    dated = 0
    for p in exif_capable:
        try:
            with Image.open(p) as im:
                if read_captured_at(im, p) is not None:
                    dated += 1
        except Exception:
            pass
    return {
        "total": total,
        "by_ext": by_ext,
        "recognized": recognized,
        "unrecognized": unrecognized,
        "unrecognized_fraction": (unrecognized / total) if total else 0.0,
        "heic": by_ext.get(".heic", 0) + by_ext.get(".heif", 0),
        "exif_coverage": (dated / len(exif_capable)) if exif_capable else 0.0,
    }


def preflight_errors(report: dict, *, max_unrecognized_fraction: float = 0.10) -> list[str]:
    errors: list[str] = []
    frac = report["unrecognized_fraction"]
    if frac > max_unrecognized_fraction:
        errors.append(
            f"Unrecognized-file fraction {frac:.2%} exceeds limit "
            f"{max_unrecognized_fraction:.0%} ({report['unrecognized']}/{report['total']})"
        )
    if report["heic"] > 0:
        errors.append(
            f"Found {report['heic']} HEIC/HEIF files that the current image_formats "
            f"cannot ingest — add pillow-heif + .heic/.heif to ingest, or accept the logged drop"
        )
    return errors
```

> **Note for the mtime caveat:** `read_captured_at` falls back to mtime, so on any readable JPEG `exif_coverage` counts mtime-dated files too. That is intentional — it measures "can we attach *a* date," which is what the engine needs. If a pure-EXIF coverage figure is wanted later, split the helper; not needed for the A0 verdict.

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_preflight.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Add the `preflight` CLI subcommand**

In `main.py`, add the command (mirroring `command_validate`, using the lazy-import precedent of `command_connections`):

```python
def command_preflight(config: dict, project_root: Path) -> int:
    from src.preflight import preflight_errors, scan_corpus

    paths = ensure_dirs(project_root, config)
    report = scan_corpus(paths["input_dir"], config["processing"]["image_formats"])
    errors = preflight_errors(report)
    print(json.dumps({"preflight": report, "errors": errors}, indent=2))
    return 1 if errors else 0
```

Register the subparser in `build_parser()` (after `conn_parser`, before `return parser`):

```python
    preflight_parser = subparsers.add_parser(
        "preflight", help="Scan input corpus: extension counts, EXIF coverage, HEIC guard (L7)"
    )
    preflight_parser.set_defaults(
        handler=lambda args, config, root: command_preflight(config, root)
    )
```

- [ ] **Step 6: Add a CLI smoke test**

```python
# add to tests/test_connections_cli.py
from PIL import Image

def test_preflight_cli_clean_exit0(tmp_path):
    (tmp_path / "input_images").mkdir()
    Image.new("RGB", (16, 16)).save(tmp_path / "input_images" / "a.jpg")
    (tmp_path / "config.yaml").write_text(
        "processing:\n  image_formats: ['.jpg']\n"
        "paths:\n  input_folder: input_images\n  data_folder: data\n  viz_folder: viz\n"
    )
    r = _run(["preflight"], tmp_path)
    assert r.returncode == 0, r.stderr
```

- [ ] **Step 7: Wire into the gate**

`Makefile` — `GATED = src/connections src/device.py src/image_meta.py src/preflight.py`; add `tests/test_preflight.py` to the pytest list.
`pyproject.toml` — add `"src/preflight.py"` and `"tests/test_preflight.py"` to mypy `files`.

- [ ] **Step 8: Run the gate + commit**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify` → expect exit 0.

```bash
git add src/preflight.py tests/test_preflight.py main.py tests/test_connections_cli.py Makefile pyproject.toml
git commit -m "feat(preflight): corpus format/EXIF guard + preflight CLI (L7)"
```

---

### Task 6: Naive + random rating arms (`src/connections/arms.py`) (seed #5)

**Files:**
- Create: `src/connections/arms.py`, `tests/test_connections_arms.py`
- Modify: `Makefile` (pytest list only — `src/connections` is already a gated dir), `pyproject.toml` (add the new test file)

**Interfaces:**
- Consumes: `engine.folder_of`, `engine.l2_normalize`, `types.ConnectionParams`, `types.MetaRecord`, `types.Connection`/`Evidence`/`Metrics`; `src.build_graph.build_similarity_edges` (verified torch-free).
- Produces:
  - `build_naive_arm(image_ids, embeddings, metadata, params, *, k=15) -> list[Connection]` — top-`k` distinct cross-folder similarity pairs from `build_similarity_edges`, after §5.4 suppression (drop same-folder and near-dup `≥ near_dup`), ranked by raw cosine (NOT by surprise×coherence), each a 2-member `bridge`-typed `Connection` with `label="naive"`.
  - `naive_distinct_count(image_ids, embeddings, metadata, params) -> int` — count of distinct surviving cross-folder pairs (for the `< 10 → INCONCLUSIVE` down-match rule).
  - `build_random_arm(metadata, *, n=15, seed=7) -> list[Connection]` — `n` distinct uniformly-sampled cross-folder 2-member sets (matching the A0 all-2-member distribution), deterministic under `seed`, `label="random"`.

> **Naive ≠ engine (the point of the arm):** the engine ranks by `coherence × surprise` within the bridge band `[0.55, 0.97)`; the naive arm keeps the same near-dup/same-folder *suppression* but ranks by raw cosine and has no `bridge_low` floor — so it surfaces the highest-similarity cross-folder pairs. `build_similarity_edges` already returns canonical (`a<b`), deduped, weight-desc pairs; the caller only adds folder + near-dup filtering, then slices.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_connections_arms.py
from __future__ import annotations
import numpy as np
from src.connections.types import ConnectionParams, MetaRecord
from src.connections.arms import build_naive_arm, build_random_arm, naive_distinct_count

def _meta(pairs):
    return [MetaRecord(image_id=i, relative_path=p, captured_at=None) for i, p in pairs]

def test_naive_arm_excludes_same_folder_and_near_dup():
    emb = np.array([
        [1.0, 0.0, 0.0],      # a  (folder A)
        [0.8, 0.6, 0.0],      # b  (folder B)  cos(a,b)=0.8  -> cross-folder, in range
        [0.999, 0.044, 0.0],  # c  (folder B)  cos(a,c)~0.999 -> near-dup, suppressed
        [0.82, 0.57, 0.0],    # d  (folder A)  cos(a,d) high but same folder as a? a is A, d is A -> same-folder w/ a
    ], dtype=np.float32)
    md = _meta([("a", "A/a.jpg"), ("b", "B/b.jpg"), ("c", "B/c.jpg"), ("d", "A/d.jpg")])
    ids = [m["image_id"] for m in md]
    arm = build_naive_arm(ids, emb, md, ConnectionParams(), k=15)
    pairs = {tuple(sorted(c.member_image_ids)) for c in arm}
    assert ("a", "b") in pairs            # cross-folder, in-band
    assert ("a", "c") not in pairs        # near-dup suppressed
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
    for c in arm1:
        f = {m["relative_path"].rsplit("/", 1)[0] for m in md if m["image_id"] in c.member_image_ids}
        assert len(c.member_image_ids) == 2 and len(f) == 2  # cross-folder pair
        assert c.label == "random"
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_arms.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.connections.arms'`.

- [ ] **Step 3: Implement**

```python
# src/connections/arms.py
from __future__ import annotations

import numpy as np

from src.build_graph import build_similarity_edges
from src.connections.engine import folder_of
from src.connections.types import (
    Connection,
    ConnectionParams,
    Evidence,
    MetaRecord,
    Metrics,
)


def _suppressed_cross_folder_pairs(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
) -> list[tuple[str, str, float]]:
    folder = {m["image_id"]: folder_of(m["relative_path"]) for m in metadata}
    # top_k fan-out generous so suppression doesn't starve the arm; threshold = bridge_low floor.
    edges = build_similarity_edges(image_ids, embeddings, top_k=len(image_ids), threshold=params.bridge_low)
    out: list[tuple[str, str, float]] = []
    for a, b, w in edges:
        if folder[a] == folder[b]:
            continue                      # same-folder suppression
        if w >= params.near_dup:
            continue                      # near-dup suppression
        out.append((a, b, w))            # already weight-desc, canonical, deduped
    return out


def naive_distinct_count(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
) -> int:
    return len(_suppressed_cross_folder_pairs(image_ids, embeddings, metadata, params))


def build_naive_arm(
    image_ids: list[str],
    embeddings: np.ndarray,
    metadata: list[MetaRecord],
    params: ConnectionParams,
    *,
    k: int = 15,
) -> list[Connection]:
    pairs = _suppressed_cross_folder_pairs(image_ids, embeddings, metadata, params)[:k]
    arm: list[Connection] = []
    for n, (a, b, w) in enumerate(pairs, start=1):
        members = sorted([a, b])
        arm.append(
            Connection(
                id=f"naive_{n:04d}",
                type="bridge",
                label="naive",
                member_image_ids=members,
                representative_image_ids=members,
                score=round(float(w), 6),
                evidence=Evidence(
                    rationale=f"naive cosine {w:.3f}",
                    metrics=Metrics(coherence=round(float(w), 6), surprise=1.0,
                                    n_folders=2, captured_at_span_days=None),
                ),
            )
        )
    return arm


def build_random_arm(metadata: list[MetaRecord], *, n: int = 15, seed: int = 7) -> list[Connection]:
    by_folder: dict[str, list[str]] = {}
    for m in metadata:
        by_folder.setdefault(folder_of(m["relative_path"]), []).append(m["image_id"])
    folders = sorted(f for f, ids in by_folder.items() if ids)
    rng = np.random.RandomState(seed)
    seen: set[tuple[str, str]] = set()
    arm: list[Connection] = []
    attempts = 0
    while len(arm) < n and attempts < n * 200 and len(folders) >= 2:
        attempts += 1
        fa, fb = rng.choice(len(folders), size=2, replace=False)
        a = by_folder[folders[fa]][rng.randint(len(by_folder[folders[fa]]))]
        b = by_folder[folders[fb]][rng.randint(len(by_folder[folders[fb]]))]
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        members = sorted([a, b])
        arm.append(
            Connection(
                id=f"random_{len(arm) + 1:04d}",
                type="bridge",
                label="random",
                member_image_ids=members,
                representative_image_ids=members,
                score=0.0,
                evidence=Evidence(rationale="random cross-folder control",
                                  metrics=Metrics(0.0, 1.0, 2, None)),
            )
        )
    return arm
```

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_arms.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Model-free guard (subprocess — avoids cross-test torch pollution)**

```python
# add to tests/test_connections_arms.py
import subprocess, sys

def test_arms_module_is_model_free():
    code = "import src.connections.arms, sys; assert 'torch' not in sys.modules, sorted(sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
```

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_arms.py::test_arms_module_is_model_free -v` → PASS.

- [ ] **Step 6: Wire test into the gate (source is auto-covered under `src/connections`)**

`Makefile` — add `tests/test_connections_arms.py` to the pytest list.
`pyproject.toml` — add `"tests/test_connections_arms.py"` to mypy `files`.

- [ ] **Step 7: Run the gate + commit**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify` → expect exit 0.

```bash
git add src/connections/arms.py tests/test_connections_arms.py Makefile pyproject.toml
git commit -m "feat(connections): naive + random rating arms (model-free)"
```

---

### Task 7: Gate-A verdict / pre-registered margin (`compute_gate_a_verdict`) (seed #5)

**Files:**
- Modify: `src/connections/arms.py` (add the verdict function), `tests/test_connections_arms.py`

**Interfaces:**
- Produces: `compute_gate_a_verdict(*, engine_valuable, engine_wrong, naive_valuable, random_valuable, naive_distinct_cards, n_per_arm=15) -> str` returning one of `"INCONCLUSIVE" | "KILL" | "TUNE_ONCE" | "PASS"`, encoding §3.3 + §13.1 exactly. Never rescales for `n < 15`.

- [ ] **Step 1: Write the failing tests**

```python
# add to tests/test_connections_arms.py
from src.connections.arms import compute_gate_a_verdict

def _v(**kw):
    base = dict(engine_valuable=0, engine_wrong=0, naive_valuable=0,
                random_valuable=0, naive_distinct_cards=15)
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
    assert _v(engine_valuable=6, engine_wrong=6, random_valuable=1, naive_valuable=2) == "TUNE_ONCE"  # wrong>5
```

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_arms.py -k verdict -v`
Expected: FAIL — `cannot import name 'compute_gate_a_verdict'`.

- [ ] **Step 3: Implement**

```python
# add to src/connections/arms.py
def compute_gate_a_verdict(
    *,
    engine_valuable: int,
    engine_wrong: int,
    naive_valuable: int,
    random_valuable: int,
    naive_distinct_cards: int,
    n_per_arm: int = 15,
) -> str:
    # Down-match: thresholds are pre-registered for N=15 and never rescaled (spec §3.2).
    if naive_distinct_cards < 10:
        return "INCONCLUSIVE"
    beats_random = engine_valuable >= random_valuable + 2  # pre-registered margin (§13.1)
    beats_naive = engine_valuable > naive_valuable
    if engine_valuable < 2 or not beats_random or not beats_naive:
        return "KILL"
    if engine_valuable >= 3 and engine_wrong <= 5 and beats_random and beats_naive:
        return "PASS"
    return "TUNE_ONCE"
```

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_arms.py -k verdict -v`
Expected: PASS (6 assertions across the tests).

- [ ] **Step 5: Run the gate + commit**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify` → expect exit 0.

```bash
git add src/connections/arms.py tests/test_connections_arms.py
git commit -m "feat(connections): pre-registered Gate-A verdict margin (KILL/TUNE/PASS/INCONCLUSIVE)"
```

---

### Task 8: Rating instrument — no-leak HTML render + `rating`/`verdict` CLI (seed #5)

**Files:**
- Modify: `src/connections/rating.py` (add `render_rating_html`), `main.py` (`rating` + `verdict` subcommands), `tests/test_connections_rating.py`, `tests/test_connections_cli.py`, `Makefile`/`pyproject.toml` (no new files, but confirm coverage)

**Interfaces:**
- Consumes: `build_rating_cards` (existing), `build_naive_arm`/`build_random_arm`/`naive_distinct_count`/`compute_gate_a_verdict` (Tasks 6–7), `build_connections`/`load_aligned` (engine arm), `ConnectionParams`.
- Produces:
  - `render_rating_html(public_cards: list[dict], out_path: Path) -> None` — writes blinded HTML: a neutral grid of thumbnails per `anonymized_card_id`, thumbnail `src` rewritten relative to the HTML location (`viz/thumbs/x.jpg` → `thumbs/x.jpg`). The HTML contains **no** arm/label/score/type/source-id (extends L8 blinding to the rendered artifact).
  - `command_rating(config, project_root, seed, out) -> int` — assembles the 3 arms from `connections.json`'s inputs, builds cards + key, renders HTML, writes the un-blinding key + an empty rating-log CSV scaffold for the owner.
  - `command_verdict(config, project_root, ratings_csv) -> int` — joins the rated CSV to the key, tallies per-arm `valuable`/`wrong`, prints `compute_gate_a_verdict(...)`.

- [ ] **Step 1: Write the failing test (HTML no-leak)**

```python
# add to tests/test_connections_rating.py
from pathlib import Path
from src.connections.rating import build_rating_cards, render_rating_html

def test_render_html_has_no_arm_or_score_leak(tmp_path):
    pub, _key = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)
    out = tmp_path / "viz" / "rating.html"
    render_rating_html(pub, out)
    html = out.read_text()
    assert out.exists() and "card_" in html
    for leak in ("naive", "random", "engine", "LEAKY", "score", '"arm"'):
        assert leak not in html
    assert "thumbs/" in html and "viz/thumbs/" not in html  # rewritten relative to viz/rating.html
```

(`_arm`/`_c` helpers already exist in this test module from the Gate-A build; `_c` sets `label="LEAKY"`, so the leak assertion is meaningful.)

- [ ] **Step 2: Run to verify failure**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_rating.py -k render_html -v`
Expected: FAIL — `cannot import name 'render_rating_html'`.

- [ ] **Step 3: Implement the renderer**

```python
# add to src/connections/rating.py
from pathlib import Path

def render_rating_html(public_cards: list[dict], out_path: Path) -> None:
    """Blinded thumbnail grid. No arm/label/score/id-structure leaks (spec §5.6, L8)."""
    blocks: list[str] = []
    for card in public_cards:
        cid = card["anonymized_card_id"]
        # thumbnail_paths are repo-relative (viz/thumbs/x.jpg); HTML lives in viz/ -> strip the 'viz/' prefix.
        imgs = "".join(
            f'<img src="{p[4:] if p.startswith("viz/") else p}" alt="">' for p in card["thumbnail_paths"]
        )
        blocks.append(f'<figure data-card="{cid}"><div class="thumbs">{imgs}</div></figure>')
    html = (
        "<!doctype html><meta charset=utf-8><title>Gate A blinded rating</title>"
        "<style>figure{display:inline-block;margin:8px;padding:6px;border:1px solid #ccc}"
        ".thumbs img{height:140px;margin:2px}</style>"
        "<h1>Rate each card: obvious / valuable / wrong</h1>"
        f"<main>{''.join(blocks)}</main>"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
```

- [ ] **Step 4: Run to verify pass**

Run: `PATH="$(pwd)/.venv/bin:$PATH" pytest tests/test_connections_rating.py -v`
Expected: PASS (the existing L8 blinding tests + the new render no-leak test).

- [ ] **Step 5: Add the `rating` + `verdict` CLI commands**

In `main.py` (lazy imports, mirroring `command_connections`):

```python
def command_rating(config: dict, project_root: Path, seed: int, out: str) -> int:
    import csv
    from src.connections.io import load_aligned
    from src.connections.engine import build_connections
    from src.connections.types import ConnectionParams
    from src.connections.arms import build_naive_arm, build_random_arm, naive_distinct_count
    from src.connections.rating import build_rating_cards, render_rating_html

    paths = ensure_dirs(project_root, config)
    data_dir, viz_dir = paths["data_dir"], paths["viz_dir"]
    embeddings, metadata = load_aligned(data_dir)
    ids = [m["image_id"] for m in metadata]
    params = ConnectionParams(seed=seed)
    engine = build_connections(embeddings, metadata, params).connections[: params.top_k]
    naive = build_naive_arm(ids, embeddings, metadata, params, k=params.top_k)
    random_arm = build_random_arm(metadata, n=len(engine), seed=seed)
    pub, key = build_rating_cards(engine, naive, random_arm, seed=seed)
    out_path = Path(out) if Path(out).is_absolute() else viz_dir / "rating.html"
    render_rating_html(pub, out_path)
    atomic_write_json(data_dir / "rating_key.json", {"seed": seed, "key": key})
    # committed rating-log scaffold (no image content): owner fills the 'rating' column blind
    log_path = project_root / "gate_a_rating_log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["anonymized_card_id", "arm", "rating", "timestamp"])
            for row in key:
                w.writerow([row["anonymized_card_id"], "", "", ""])  # arm blanked until reveal
    print(json.dumps({"cards": len(pub), "naive_distinct": naive_distinct_count(ids, embeddings, metadata, params),
                      "html": str(out_path), "log": str(log_path)}, indent=2))
    return 0


def command_verdict(config: dict, project_root: Path, ratings_csv: str) -> int:
    import csv
    from src.connections.arms import compute_gate_a_verdict
    from src.connections.io import load_aligned
    from src.connections.engine import build_connections
    from src.connections.types import ConnectionParams
    from src.connections.arms import naive_distinct_count

    paths = ensure_dirs(project_root, config)
    key = {r["anonymized_card_id"]: r["arm"]
           for r in load_json(paths["data_dir"] / "rating_key.json", {"key": []})["key"]}
    tally: dict[str, dict[str, int]] = {a: {"valuable": 0, "wrong": 0} for a in ("engine", "naive", "random")}
    with open(ratings_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arm = key.get(row["anonymized_card_id"])
            rating = (row.get("rating") or "").strip().lower()
            if arm in tally and rating in ("valuable", "wrong"):
                tally[arm][rating] += 1
    embeddings, metadata = load_aligned(paths["data_dir"])
    ids = [m["image_id"] for m in metadata]
    naive_distinct = naive_distinct_count(ids, embeddings, metadata, ConnectionParams())
    verdict = compute_gate_a_verdict(
        engine_valuable=tally["engine"]["valuable"], engine_wrong=tally["engine"]["wrong"],
        naive_valuable=tally["naive"]["valuable"], random_valuable=tally["random"]["valuable"],
        naive_distinct_cards=naive_distinct,
    )
    print(json.dumps({"tally": tally, "naive_distinct": naive_distinct, "verdict": verdict}, indent=2))
    return 0
```

Register both subparsers in `build_parser()`:

```python
    rating_parser = subparsers.add_parser("rating", help="Build the blinded 3-arm rating instrument")
    rating_parser.add_argument("--seed", type=int, default=7)
    rating_parser.add_argument("--out", default="rating.html")
    rating_parser.set_defaults(handler=lambda args, config, root: command_rating(
        config, root, seed=args.seed, out=args.out))

    verdict_parser = subparsers.add_parser("verdict", help="Apply the pre-registered Gate-A margin")
    verdict_parser.add_argument("--ratings", required=True, help="Path to the owner-filled rating-log CSV")
    verdict_parser.set_defaults(handler=lambda args, config, root: command_verdict(
        config, root, ratings_csv=args.ratings))
```

- [ ] **Step 6: Add a CLI smoke test for `rating`**

```python
# add to tests/test_connections_cli.py  (reuses _seed/_run from the existing module)
def test_rating_cli_builds_instrument_exit0(tmp_path):
    _seed(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "processing:\n  image_formats: ['.jpg']\n"
        "paths:\n  input_folder: input_images\n  data_folder: data\n  viz_folder: viz\n"
    )
    r = _run(["rating", "--out", "viz/rating.html"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "viz" / "rating.html").exists()
    assert (tmp_path / "gate_a_rating_log.csv").exists()
```

- [ ] **Step 7: Run the gate + commit**

Run: `PATH="$(pwd)/.venv/bin:$PATH" make verify` → expect exit 0.

```bash
git add src/connections/rating.py main.py tests/test_connections_rating.py tests/test_connections_cli.py
git commit -m "feat(connections): blinded rating-instrument render + rating/verdict CLI"
```

---

### Task 9 (MANUAL — gated on the real corpus + the human owner): cold-run → A0 verdict

> **This task is NOT automated and NOT TDD.** It runs the engine on real photos and requires the owner's blinded ratings. Do not fabricate or assume results (handoff "Do NOT"). The agent's role: run the deterministic steps, prepare the instrument, hand off to the owner for the blind rating, then apply the verdict.

**Prerequisites gate (confirm with the user BEFORE starting):**
1. The ~500 photos are placed under `config.yaml` `paths.input_folder` (`input_images/`), and the user consents to local processing.
2. The user is available to perform the blinded rating pass (rate each card *obvious / valuable / wrong*, locked before arm reveal).

**Steps (run from repo root, all tooling via `.venv`):**

- [ ] **Step 1: Install the heavy model deps into `.venv` (one-time, slow)**

Run: `.venv/bin/pip install -r requirements.txt`
Expected: torch + transformers + ultralytics + pillow resolve against numpy 1.26.4 (`<2`). (First CLIP run downloads ~600MB.)

- [ ] **Step 2: Pre-flight the corpus (L7 gate; decides HEIC)**

Run: `.venv/bin/python main.py preflight`
Expected: JSON report. If `errors` is non-empty due to a material HEIC fraction, decide per the Global Constraint: either add `pillow-heif` + `.heic/.heif` to `config.yaml` `processing.image_formats` and re-run, or accept the logged drop. Exit 0 (clean) before proceeding.

- [ ] **Step 3: Cold-run extraction (model download + embed ~500; uses MPS on this M2)**

Run: `.venv/bin/python main.py extract`
Expected: `embeddings.npy` + `metadata.jsonl` (now with `captured_at`) + `embedding_index.json` written under `data/`; thumbnails under `viz/thumbs/`. Sanity: `.venv/bin/python main.py validate` exits 0.

- [ ] **Step 4: Gate-0 raw-signal eyeball (cheap tripwire, spec §11.0)**

Run: `.venv/bin/python main.py connections --out connections.json` then inspect the top bridges. If even the raw cross-folder signal is meaningless, stop and report before building the full instrument.

- [ ] **Step 5: Build the blinded rating instrument**

Run: `.venv/bin/python main.py rating`
Expected: `viz/rating.html` (gitignored), `data/rating_key.json` (gitignored), and `gate_a_rating_log.csv` (committed scaffold, `arm` column blank). Note the reported `naive_distinct` — if `< 10`, the verdict will be **INCONCLUSIVE** regardless of ratings.

- [ ] **Step 6: HAND-OFF — owner rates blind**

Open `viz/rating.html`, rate each of the 45 cards *obvious/valuable/wrong*, and fill the `rating` column in `gate_a_rating_log.csv`. Lock (commit) the ratings **before** revealing arms.

- [ ] **Step 7: Reveal arms + commit the completed log**

Populate the `arm` column from `data/rating_key.json` and commit `gate_a_rating_log.csv`.

```bash
git add gate_a_rating_log.csv
git commit -m "data(gate-a): committed blinded rating log (arms revealed post-rating)"
```

- [ ] **Step 8: Apply the pre-registered margin → the A0 verdict**

Run: `.venv/bin/python main.py verdict --ratings gate_a_rating_log.csv`
Expected: JSON with per-arm tally + `verdict ∈ {INCONCLUSIVE, KILL, TUNE_ONCE, PASS}`. Record the verdict + tallies in a short note (`docs/superpowers/gate-a-verdict.md`) and update the `img-network-direction` memory. Per §11.5: if PASS → proceed to A1 + Gate B; if TUNE-ONCE → recalibrate `T_low`/operator once and re-rate under a new seed; if KILL/INCONCLUSIVE → stop per the decision matrix.

---

## Final Manual Verification (Task 9 completion gate — do NOT declare the A0 run complete until these pass)

> Applicable items selected from the standard verification checklist. Items that don't apply to this project are listed at the end *with the reason*, so the exclusion is deliberate, not forgotten. Run all of these on the **real data in the dev environment** (the `.venv`), not synthetic fixtures — assume nothing is "done" until observed.

- [ ] **Lint + type checks (green on the final tree):** `PATH="$(pwd)/.venv/bin:$PATH" make verify` → ruff check + `ruff format --check` + mypy all clean, exit 0.
- [ ] **Full test suite + confirm the fixes landed:** the same `make verify` runs pytest (engine/io/cli/rating/device/image_meta/preflight/arms). Confirm GREEN **and** that the final-review fixes are present: rating arms are equal-N (`engine == naive == random` asserted in the rating CLI smoke) and same-folder suppression is mutation-pinned (`("a","d") not in pairs`).
- [ ] **CLI commands work + payload matches the spec contract (on real data):** run each command on the cold-run artifacts and inspect output —
  - `.venv/bin/python main.py preflight` → exit 0 (or non-zero with a clear HEIC/unrecognized message you then resolve); counts look sane vs the actual folder.
  - `.venv/bin/python main.py connections --out connections.json` → exit 0; then verify `data/connections.json` conforms to spec §5.5:
    ```bash
    .venv/bin/python - <<'PY'
    import json
    d = json.load(open("data/connections.json"))
    assert d["schema_version"] == "1.0", d["schema_version"]
    assert d["status"] in ("ok", "no_bridges"), d["status"]
    assert set(d["params"]) >= {"seed", "top_k", "bridge_low", "near_dup"}
    for c in d["connections"]:
        assert c["type"] == "bridge"
        assert 0.0 <= c["score"] <= 1.0, c["score"]
        assert set(c["representative_image_ids"]) <= set(c["member_image_ids"])
        assert len(c["member_image_ids"]) >= 2
        m = c["evidence"]["metrics"]
        assert {"coherence", "surprise", "n_folders", "captured_at_span_days"} <= set(m)
    print(f"OK: {len(d['connections'])} connections, status={d['status']}, schema valid")
    PY
    ```
  - `.venv/bin/python main.py rating` → exit 0; printed JSON shows `engine == naive == random` (equal-N) plus `naive_distinct`; `viz/rating.html`, `data/rating_key.json`, and the log CSV all exist. (`verdict` is exercised after the owner rates — Step 8.)
- [ ] **Render the rating instrument in a real browser (Playwright MCP):** open `file://<repo>/viz/rating.html` and verify —
  - `browser_snapshot`: the expected number of card `<figure>`s render (3 arms × n);
  - `browser_network_requests`: every `thumbs/*.jpg` returns 200 (broken thumbnails make cards unratable);
  - `browser_console_messages`: zero errors;
  - the live DOM contains **no blinding leak** — search the rendered text for `engine`/`naive`/`random`/`score`/`arm`/the real labels; none may appear (confirms §8 L8 holds in the actual artifact, not only the unit test).
  - *Scope:* this is a render/blinding/asset check of the **Gate-A** instrument only. The full §8 L9 Playwright E2E (interaction, drill-down, a11y) is a **Gate-B** pre-condition and stays deferred — there is no production frontend yet.
- [ ] **Run actual scenarios in the dev environment (real photos, not synthetic):** the cold-run extraction → connections → rating above ARE the real scenario. Also do the **Gate-0 eyeball** (Step 4) — visually inspect the top ~15 cross-folder pairs and a sample of `viz/thumbs/`; confirm thumbnails are the correct images and bridges are non-degenerate **before** building the full instrument.
- [ ] **Manual verification (owner):** the owner blind-rates the 45 cards (Steps 6–7) — the irreducible human verification this spike exists for — then `verdict` (Step 8) applies the pre-registered margin. Spot-check that the un-blinding key maps a few cards back to their arms correctly after the reveal.

**Not applicable to this project (excluded, with reason):**
- *Deploy to Docker* — N/A: local single-user CLI spike; no container/image or deployment target.
- *Run database migrations* — N/A: no database. Persistence is flat files (`embeddings.npy`, `metadata.jsonl`, `embedding_index.json`, `connections.json`); the only "schema" is the JSON `schema_version`, contract-checked in the CLI-payload step above.

---

## Self-Review

**1. Spec / seed coverage:**
- Seed #6 (`load_aligned` guard) → Task 1 ✓
- Seed #4 (MPS in both `_resolve_device`) → Task 2 (shared helper, the spec-sanctioned alternative) ✓
- Seed #2 (EXIF `captured_at`) + #3 (thumbnails + `.gitignore`) → Tasks 3 (helpers, TDD) + 4 (wiring) ✓
- Seed #1 (`preflight`, L7, HEIC decision) → Task 5 ✓
- Seed #5 (naive arm via `build_similarity_edges`; random arm; render `rating.html`; pre-registered margin; cold-run) → Tasks 6 (arms) + 7 (verdict) + 8 (render + CLI) + 9 (cold-run + rating pass) ✓
- Spec §3.2 down-match `< 10 → INCONCLUSIVE` ✓ Task 7; §3.3/§13.1 margin ✓ Task 7; §5.4 suppression reuse ✓ Task 6; §5.6 plain blinded renderer ✓ Task 8; §8 L8 blinding extended to HTML ✓ Task 8; §11 validation procedure ✓ Task 9.
- Deferred-by-design (per spec triage / "don't front-load"): A1 types (`theme_cluster`/`recurring_object`), clustering/`degenerate`, golden/property/contract/mutation layers, Playwright Gate-B E2E — all out of Phase A-data scope.

**2. Placeholder scan:** none — every code/test step has real, runnable content; the only deliberately-manual steps are Task 9 (real corpus + human rating), explicitly flagged.

**3. Type / name consistency:** `resolve_device() -> str` (Task 2) used in extract/search; `read_captured_at(img, path) -> str|None` + `write_thumbnail(img, out, max_px)` (Task 3) used in Task 4; `scan_corpus`/`preflight_errors` (Task 5); `build_naive_arm`/`build_random_arm`/`naive_distinct_count`/`compute_gate_a_verdict` (Tasks 6–7) consumed by Task 8's `command_rating`/`command_verdict`; `render_rating_html(public_cards, out_path)` consumes the `{anonymized_card_id, thumbnail_paths}` card shape produced by the existing `build_rating_cards`. `Connection`/`Evidence`/`Metrics`/`ConnectionParams`/`MetaRecord` used consistently with the Gate-A `types.py`.

**4. Verify-gate integrity:** every task that adds a new gated source module or test file extends BOTH the `Makefile` (gated paths + pytest enumeration) and `pyproject.toml` mypy `files` in the same task, so `make verify` is green after each commit. `extract.py`/`search.py` stay outside the gate (only call-site edits), keeping the gate surgical and avoiding pre-existing lint/type debt.
