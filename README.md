# Personal Image Knowledge Graph (MVP)

Local image knowledge graph pipeline using CLIP embeddings, YOLO object detection, NetworkX graph construction, and static pyvis visualization.

## Current Capabilities

- Incremental extraction for only new/changed images.
- Full graph rebuild from current metadata for deterministic outputs.
- Three edge types only:
  - `CONTAINS` (Image -> Object)
  - `SIMILAR_TO` (Image <-> Image)
  - `CO_OCCURS` (Object <-> Object)
- Image-node previews in graph mesh (`viz/previews/` thumbnails).
- CLI text search (`CLIP text -> image`) with highlighted output graph.
- Built-in artifact validation and pipeline status reporting.

## Project Layout

```text
img_indexing/
  main.py
  config.yaml
  requirements.txt
  environment.yml
  README.md
  .gitignore
  docs/
    LEARNINGS.md
  input_images/
  data/
  viz/
  src/
  tests/
```

## Setup

One command on macOS, Linux or Windows, after installing [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

This installs Python 3.11 (if missing), every package at the version pinned in `uv.lock`,
the dev tools, and the spaCy model `en_core_web_sm`. Then check the machine:

```bash
uv run python scripts/doctor.py
```

Windows step-by-step guide: [docs/setup/START-ON-WINDOWS.md](docs/setup/START-ON-WINDOWS.md).

Python is pinned to 3.11 because that is what the test suite runs on.
`requirements.txt` / `requirements-dev.txt` are generated from `uv.lock` (`make requirements`),
so `pip install -r requirements.txt -r requirements-dev.txt` into a Python 3.11 venv also works.
`environment.yml` (conda) defers to those files.

### Checks without make

Windows has no `make`. Each Makefile target has a plain equivalent:

| Makefile target | Plain command |
|---|---|
| `make verify` (1/4) | `uv run ruff check src/connections src/device.py src/image_meta.py src/preflight.py scripts/doctor.py tests` |
| `make verify` (2/4) | `uv run ruff format --check src/connections src/device.py src/image_meta.py src/preflight.py scripts/doctor.py tests` |
| `make verify` (3/4) | `uv run mypy` |
| `make verify` (4/4) | `uv run pytest tests -q` (the full suite; `make verify` runs a subset of these files) |
| `make doctor` | `uv run python scripts/doctor.py` |
| `make requirements` | the three `uv lock` / `uv export ...` lines in `Makefile` |

## Quickstart

Run from the repo folder. Prefix commands with `uv run`, or activate `.venv` first.
Put photos in `input_images/` (create it), or set `paths.input_folder` in the config to an
existing folder. A missing input folder is an error; it is never created for you.

```bash
uv run python main.py ingest --dry-run
python main.py run
python main.py search --query "sunset beach" --k 5
python main.py validate
python main.py status
```

## CLI Commands

- `python main.py run`
  - Extract + build graph + render `viz/index.html`.
- `python main.py ingest --dry-run`
  - Show `new/changed/deleted/unchanged` counts.
- `python main.py extract`
  - Incremental CLIP + YOLO extraction only.
- `python main.py build-graph`
  - Rebuild `data/graph.pkl` and `data/graph_data.json`.
- `python main.py visualize`
  - Render `viz/index.html` from `data/graph_data.json`.
- `python main.py search --query "..." --k 5`
  - Save `data/last_query.json` and render `viz/index_search.html` with highlighted images.
- `python main.py validate`
  - Validate schema, index alignment, references, and edge budget constraints.
- `python main.py status [--write] [--out-path PATH]`
  - Print pipeline/artifact/graph summary JSON.
  - `--write` stores it at `data/status_report.json` by default.

## Configuration

Edit `config.yaml` for model names and thresholds:

- `processing.yolo_confidence`
- `graph.similarity_top_k`
- `graph.similarity_threshold`
- `graph.cooccur_threshold`
- `paths.input_folder` (relative to the repo, or absolute), `paths.data_folder`, `paths.viz_folder`

## Data Contracts

### `data/processed.json`
- Top-level: `schema_version`, `updated_at`, `images`
- Per image: `filename`, `relative_path`, `hash_sha256`, `status`, `processed_at`, `embedding_idx`, `deleted`, `error`

### `data/metadata.jsonl`
- Per active image: `image_id`, dimensions, `clip_embedding_idx`, and object list (`class`, `confidence`, `bbox_xyxy`, `bbox_center_xy`)

### `data/embeddings.npy` + `data/embedding_index.json`
- Embeddings matrix shape `[N, 512]`, dtype `float32`
- Index map: `image_id -> row index`

### `data/entities.jsonl` (A1 entity extraction only)
- Per image: `image_id`, `entities`, `ocr_text`. Written only when every image is done.
- `data/entities.partial.jsonl` holds the finished images of an interrupted extraction, with the
  backend, model, prompt hash and options that made them. The next extraction reuses them only if
  all of those are unchanged. Otherwise it stops, changes nothing, and names both settings: go back
  to the saved settings to finish that run, or move the file away to start over (and pay for its
  images again, unless `entities.reuse.jsonl` already holds them for the new settings).
- `data/entities.reuse.jsonl` holds the images of finished extractions with the settings that made
  them. A later extraction with the same settings reuses them and pays only for new or changed
  photos. Changed settings mean every image is extracted again, and the file is then replaced.
  An image that got no usable answer is not reused: a warning counts it and the next run asks again.
  Photos are told apart by the manifest, so after changing one, rebuild the manifest with
  `main.py run` first. To force a fresh extraction, delete this file and `entities.partial.jsonl`.
- `data/entities.set-aside-<n>.jsonl` holds saved images that had left `metadata.jsonl` when a run
  finished. It is kept because it was paid for, and never read back.
- Run one extraction at a time per data folder.

### `data/graph_data.json`
- `nodes[]`: image/object nodes
- `links[]`: `CONTAINS`, `SIMILAR_TO`, `CO_OCCURS`

## Notes

- First run downloads model weights and can take longer.
- Deleted images remain tombstoned in state but are excluded from graph/search.
- Preview thumbnails are generated into `viz/previews/` during visualization.
- Learnings and resolved issues are documented in `docs/LEARNINGS.md`.
