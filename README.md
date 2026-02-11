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

### Conda

```bash
conda env create -f environment.yml
conda activate img-indexing
```

### venv + pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

Run from `/Users/akshay.jain/Desktop/AI/codex/img_indexing`.

```bash
source .venv/bin/activate
python main.py ingest --dry-run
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

## Data Contracts

### `data/processed.json`
- Top-level: `schema_version`, `updated_at`, `images`
- Per image: `filename`, `relative_path`, `hash_sha256`, `status`, `processed_at`, `embedding_idx`, `deleted`, `error`

### `data/metadata.jsonl`
- Per active image: `image_id`, dimensions, `clip_embedding_idx`, and object list (`class`, `confidence`, `bbox_xyxy`, `bbox_center_xy`)

### `data/embeddings.npy` + `data/embedding_index.json`
- Embeddings matrix shape `[N, 512]`, dtype `float32`
- Index map: `image_id -> row index`

### `data/graph_data.json`
- `nodes[]`: image/object nodes
- `links[]`: `CONTAINS`, `SIMILAR_TO`, `CO_OCCURS`

## Notes

- First run downloads model weights and can take longer.
- Deleted images remain tombstoned in state but are excluded from graph/search.
- Preview thumbnails are generated into `viz/previews/` during visualization.
- Learnings and resolved issues are documented in `docs/LEARNINGS.md`.
