# Learnings and Polish Notes

## Run Snapshot (2026-02-12)

- Input images processed: `92`
- Extraction status: `92 complete`, `0 failed`
- Embeddings shape: `(92, 512)`
- Graph size: `99 nodes`, `381 edges`
- Edge distribution:
  - `CONTAINS`: `19`
  - `SIMILAR_TO`: `362`
  - `CO_OCCURS`: `0`
- Top detected objects (unique-per-image frequency):
  - `laptop: 11`
  - `tv: 2`
  - `kite: 2`
  - `microwave: 1`
  - `refrigerator: 1`

## What Worked Well

1. Incremental extraction + full graph rebuild is a good MVP tradeoff.
2. Per-image failure isolation prevented pipeline-wide crashes.
3. Thumbnail-backed node rendering made graph exploration much more practical.
4. Validation checks caught consistency issues early.

## Root Issues Found and Fixed

1. `pyvis` option parsing failure during HTML generation.
   - Root cause: invalid `set_options()` payload format.
   - Fix: switched to valid JSON-style options payload.

2. Numerical warnings during cosine similarity computations.
   - Root cause: backend/BLAS behavior with `@` matmul path despite finite inputs.
   - Fix: switched to `numpy.einsum` for similarity and query scoring with safe normalization.

3. Fragile image URL handling in visualization.
   - Root cause: spaces/unicode characters in file names.
   - Fix: URL-encoding for image paths and thumbnail previews.

4. Hidden dead code in `main.py`.
   - Root cause: accidental leftover validation lines after `if __name__ == "__main__"`.
   - Fix: removed dead code and restored schema validation in `validate_artifacts()`.

## Practical Tuning Observations

1. For screenshot-heavy datasets, `CO_OCCURS` may stay near zero with threshold `3`.
   - Lowering `graph.cooccur_threshold` to `2` may improve object relation coverage.

2. Similarity edges dominate quickly.
   - Keep `similarity_top_k` small (`5`) and threshold near `0.30` to avoid hairball density.

3. CLIP+YOLO on CPU is workable for ~100 images.
   - Expect model loading/download overhead on first run.

## Recommended Next Improvements

1. Add lightweight dedup signal (perceptual hash) before embedding.
2. Add object-level confidence histograms to support threshold tuning.
3. Add optional temporal edges from screenshot timestamps in filenames/EXIF.
4. Add a small curated query set (`docs/eval_queries.md`) for repeatable regression checks.
