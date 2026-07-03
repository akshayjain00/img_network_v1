# A1 "Recurring-Entity Bridges" Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Every new engine seam uses superpowers:test-driven-development (red → green → commit). All subagents run on **Opus 4.8**.
>
> **Revision 2** (post adversarial maker-checker review): fixes 14 must-fix + meaningful should-fix coverage/interface gaps — provenance stratification (§8 crit-6), §3.3 PASS-eligibility percentile rule, novelty-decay, GEE long-table producer, manipulation-check + re-blind, `naive_groups`/`MatchedPair`/`display_label` producers, diagnostic stats, and verification holes. See the Loop Log at the foot.

**Goal:** Build the A1 recurring-entity-bridge engine + the engine-vs-naive 2AFC validation experiment exactly as the converged spec (`docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md`) describes, gated behind a feasibility pre-gate, and verify the whole thing end-to-end on the owner's real corpus before any rating is collected.

**Architecture:** A1 ships as **new** `src/connections/a1_*.py` modules + a thin `extract_entities.py`/`canonicalize.py`/`cluster.py`/`bridge.py`/`surprise.py`/`diversity.py` pipeline, plus **new** `a1-*` CLI subcommands in the repo-root `main.py`. The A0 package (`engine.py`, `arms.py`, `rating.py`, `io.py`, `types.py`) is **left untouched** so the 8 gated A0 test files stay green. The scoring/ranking/verdict path is **model-free** (never imports `torch`); VLM/OCR/CLIP/spaCy/sklearn live behind the extractor/embedder/clusterer seam. A single master `SEED` drives every stochastic step; manifests + canonical map + frozen config are written to `data/` (gitignored) and a SHA-256 over them is the pre-registration artifact.

**Tech Stack:** Python 3.11.15 (`.venv`); CLIP via `src/extract_clip.py` (reused); HDBSCAN via `scikit-learn>=1.3,<1.6`; canonicalization via `spacy>=3.7,<4` + `en_core_web_sm` + `rapidfuzz>=3`; statistics via `scipy` (binomtest, Cohen's h) + `statsmodels>=0.14` (GEE, Wilson CI, Fleiss κ); OCR via `ocrmac` (macOS-only, fixture-stubbed); VLM via cloud (Claude Haiku `claude-haiku-4-5-20251001` or Gemini 2.5 Flash) for one-time A1 validation. Tests: `pytest` + `hypothesis`. Static: `ruff` (E,F,I; line-length 100) + `mypy` (py3.10, `ignore_missing_imports`).

---

## Global Constraints

Every task's requirements implicitly include this section. Values copied verbatim from the spec.

- **Dependency pins (load-bearing):** `numpy>=1.24.0,<2` (numpy 2.x breaks the connections package), `transformers>=4.30.0,<5` (5.x breaks `extract_clip`). Never relax. Any new dep forcing `numpy>=2` is rejected. **`click>=8.1` is now an explicit pin** (spaCy imports `click` at module load but modern `typer` no longer declares it — a clean venv breaks without it; verified by the Checker). **`pandas` is pinned to the resolved version** (it arrives as a `statsmodels` transitive at its newest major under `numpy<2` purely by resolver chance).
- **Model-free scoring path (§5.6.1, §12.1):** `bridge.py`, `surprise.py`, `diversity.py`, `a1_match.py`, `a1_cards.py`, `a1_rating.py`, `a1_verdict.py`, `a1_freeze.py`, `a1_types.py` MUST import without `torch`. Enforced by a subprocess guard (`assert 'torch' not in sys.modules`) over **all** of them. VLM/CLIP/OCR/spaCy/sklearn code lives only behind the extractor/embedder/clusterer seam and is never imported by the scoring path.
- **Fixed-bound surprise normalization (§3.2):** `rarity_norm = rarity/log(N_photos)`, `dist_norm = context_distance/2`, `surprise = round(rarity_norm × dist_norm, 6)`. **NEVER** per-pool min-max.
- **Determinism (§12.4):** a single master `SEED` feeds the clusterer (+UMAP `random_state` if used), MMR, **matching**, and card permutation; per-trial randomness uses `random.Random(SEED + trial_index)`; **never** global `np.random`. Same input → byte-identical `connections.json` (sans `generated_at`) + identical hash, across the **full** cluster→bridge→score→mmr→match→cards path.
- **Pre-registration (§5.4, §12.4):** the frozen config block + frozen canonical map + SHA-256 over `(sorted canonical manifests, embeddings.npy, embedding_index.json, frozen config)` is the pre-registration. Thresholds + canonical map freeze on a **tuning slice** never inspected during rating. **Re-tuning §3 floors to hit `N_c` is forbidden.**
- **Corpus partition — tuning ⟂ rater (Rev 3 / Checker C1):** the acquired corpus is **deterministically split (by SEED, at the `image_id` level) into a tuning slice and a rater slice that are provably disjoint** (Task 19). The canonical-map review, threshold/percentile-`P` freezing, and gold-pair construction use the **tuning slice only**; bridge-detection→matching→comparisons (the rated set) and the realized constructible-`N_c` count use the **rater slice only**. Percentile rank `P` is frozen on the tuning slice but *realized* on the rater slice (the documented §12.4 exception). **A0's already-owner-seen 196 photos are quarantined from the rater slice** (Checker H7). Without this split the pre-registration is a same-data fit — the forking-paths void A0 was killed for.
- **Embed-once hash invariant (Rev 3 / Checker low):** `embeddings.npy` is generated **exactly once per corpus** and is an immutable input to the frozen-manifest path; **never regenerate it after the pre-registration commit** (CLIP on MPS/GPU is float-nondeterministic, so a re-embed silently changes the hash without any determinism test catching it — those use a fixed embeddings fixture). Re-embedding stays off the rating + determinism paths.
- **Tiered `N_c` (§5.4):** primary `N_c=60` @ 70% (power ≈0.84); yield-fallback `N_c=30` @ 75% (≈0.80); tier selected by the **value-blind** §6.1 constructible-matched-comparison count, frozen before rating. Below 30 → no formal gate. The dispreferred `(30, 70%)` triple (power ≈0.59) is the stat-power **negative control**, never a real tier.
- **Gate eligibility (§3.5, §3.3):** PASS-eligible iff **identity-meaningful** (proper noun / OCR text / distinctive instance) **AND** (≥3 distinct participating clusters **OR** a 2-cluster bridge whose `context_distance` exceeds the **Pth percentile of the rater corpus's inter-centroid distribution**, rank P frozen on the tuning slice). Generic-noun bridges are computed/reported but never PASS-eligible.
- **Provenance gate (§7, §8 crit-6):** every PASS-driving bridge is bucketed by provenance (`generic` / `proper_noun` / `landmark` / `brand` / `ocr_text`); a win carried **solely** by world-knowledge buckets is labelled a **VLM-capability result**, not a wedge PASS.
- **Privacy (PUBLIC repo, §6):** photos, thumbnails, embeddings, manifests, OCR/VLM output (`data/`), and the instrument HTML (`viz/a1_2afc.html`, covered by the existing `viz/*.html` glob) stay gitignored. Run `git check-ignore <path>` before generating/committing any artifact. Never commit photos/thumbnails/embeddings/manifests.
- **Gate wiring (§12.9):** `src/connections/` is already a **directory** entry in both the Makefile `GATED` list (ruff) and `[tool.mypy].files` (mypy) — so **new `src/connections/*.py` modules need NO pyproject/Makefile change**. The load-bearing additions are: **every new `tests/test_a1_*.py` must be added to BOTH the Makefile `pytest` file list AND `[tool.mypy].files`** (tests are listed file-by-file, not by directory), or `make verify` silently skips it.
- **Verification harness:** no new test runner, no new layout. Run the gate with `PATH="$(pwd)/.venv/bin:$PATH" make verify`.

---

## File Structure

**New modules (all under `src/connections/`, auto-covered by ruff `GATED` + mypy dir entry):**

| File | Responsibility | Model-free? | New deps used |
|---|---|---|---|
| `a1_types.py` | All A1 shapes: `EntityRecord`, `OcrSpan`, `Bridge`, `ScoredBridge`, `MatchedPair`, `Card`, `Comparison`, `FrozenConfig`, `A1Verdict`. Single source of shared types. | ✅ | none |
| `cluster.py` | HDBSCAN context clusterer (`leaf`, `min_cluster_size=3`) on L2-normed CLIP/PCA-50; UMAP fallback; centroids; `labels_to_image_cluster_map`. | ❌ (sklearn) | scikit-learn (umap opt) |
| `extract_entities.py` | image → `{entities, ocr_text}` via cloud VLM + `ocrmac`; writes frozen `data/entities.jsonl`. | ❌ (VLM/OCR) | anthropic (val), ocrmac (opt) |
| `canonicalize.py` | raw entities → canonical map (spaCy + rapidfuzz); `is_identity_meaningful`; `classify_provenance`. | ❌ (spaCy) | spacy, rapidfuzz |
| `bridge.py` | plain maps → candidate `Bridge`s clearing §3.3 **detection** floors. | ✅ | none |
| `surprise.py` | `Bridge` + centroids + N + rater-dist-distribution → `ScoredBridge` (§3.2 surprise, §3.3 PASS-eligibility, §7 provenance). | ✅ | numpy |
| `diversity.py` | scored bridges → MMR set (λ=0.5, **full entity-overlap Jaccard**), both arms + hub-dedup. | ✅ | numpy |
| `a1_match.py` | `build_naive_groups`; matched 2AFC pairing → `MatchedPair`; `count_constructible_matched_comparisons`; §3.8 spread probe. | ✅ | numpy |
| `a1_cards.py` | `MatchedPair`s → blinded `Comparison`/`Card` (§5.1a) + arm-symmetric `display_label` + gold trials. | ✅ | numpy |
| `a1_rating.py` | `Comparison`s → `viz/a1_2afc.html` instrument + rating-log + manipulation-check collector. | ✅ | none |
| `a1_freeze.py` | `FrozenConfig` + frozen-manifest writer + SHA-256 pre-registration hash. | ✅ | hashlib |
| `a1_verdict.py` | binomial primary + GEE secondary (+ long-table builder) + gold/manipulation/anti-singleton/MDE/provenance + Wilson/Cohen's h/Fleiss κ + novelty. | ✅ | scipy, statsmodels |

**New tests:** `test_a1_imports`, `test_a1_types`, `test_a1_cluster`, `test_a1_extract`, `test_a1_canonicalize`, `test_a1_bridge`, `test_a1_surprise`, `test_a1_surprise_props`, `test_a1_match`, `test_a1_diversity`, `test_a1_freeze`, `test_a1_cards`, `test_a1_rating`, `test_a1_verdict`, `test_a1_statpower`, `test_a1_confound`, `test_a1_determinism`, `test_a1_cli`, `test_a1_model_free` (all `tests/test_*.py`).

**New scripts (not gated; real-data/IO only — all composable logic lives in gated modules):** `scripts/a1_feasibility_probe.py`, `scripts/a1_acquire_corpus.py`, `scripts/reblind_rating.py`.

**Modified (surgically):** `requirements*.txt` (uncomment optional extras only if needed), `pyproject.toml` (`[tool.mypy].files` += each A1 **test** file), `Makefile` (pytest list += each A1 test file), `main.py` (new `a1-*` subparsers + handlers — additive, A0 untouched), `docs/` + memory.

### Plan-level decisions (documented divergences — surface at plan review)

1. **New `a1-*` CLI subcommands instead of overloading `connections`** (A0's `command_connections` + `test_connections_cli.py` pin A0 behavior; a new `a1-connections` satisfies §12.6's intent without risking the green A0 gate).
2. **SHA-256 lives in `src/connections/a1_freeze.py`, not `src/io_utils.py`** (`io_utils` has no `hashlib`; though `io_utils` directory isn't separately gated, keeping the hash in `src/connections/` guarantees it's type-checked).
3. **VLM backend = Claude Haiku by default** (`claude-haiku-4-5-20251001`), pluggable to Gemini 2.5 Flash.
4. **A0 `Metrics` is not extended** — A1 uses the new `ScoredBridge` shape.
5. **MMR `sim` = Jaccard over the full per-bridge entity-overlap set** (not just anchor entity) — the spec-faithful reading of §3.4 ("per-bridge binary entity-overlap vector").

---

## Reused A0 seams (exact signatures — verified against source)

- `src/device.py` → `resolve_device() -> str` (never raises).
- `src/extract_clip.py` → `load_clip(model_name, device) -> ClipContext`; `embed_images(context, paths: list[Path], batch_size: int) -> np.ndarray` `(N,512)` float32 **RAW**.
- `src/connections/engine.py` → `l2_normalize(emb) -> np.ndarray` (row-wise, **zero-safe**: norms==0 → 1.0). **Reuse for all cosine work.**
- `src/build_graph.py` → `build_similarity_edges(image_ids, embeddings, top_k, threshold) -> list[tuple[str,str,float]]` (cosine top-k **edges**, not groups — Task 7 wraps it).
- `src/connections/io.py` → `load_aligned(data_dir) -> tuple[np.ndarray, list[MetaRecord]]` (rows 1:1 with metadata).
- `src/connections/types.py` → `MetaRecord` TypedDict `{image_id, relative_path, captured_at: str|None}`; `SCHEMA_VERSION="1.0"`.
- `src/io_utils.py` → `atomic_write_json`, `atomic_write_jsonl`, `read_jsonl`, `load_json(path, default)`, `now_utc_iso()`. **No hashlib.**
- `src/connections/rating.py` → id convention `f"card_{i:04d}"`; thumbs `f"viz/thumbs/{m}.jpg"`; `build_rating_cards`/`render_rating_html` (pattern to mirror). Leak test forbids bare substrings `naive/random/engine/LEAKY/score/"arm"` + asserts `'thumbs/' in html and 'viz/thumbs/' not in html`.
- `tests/test_connections_engine.py::test_l2_normalize_unit_rows_and_zero_safe` — **already covers the §12.2#3 Embedder invariants** (unit rows + zero-safe); A1 reuses `engine.l2_normalize` unchanged (see N/A list).
- `main.py` → `build_parser()` (subparsers `dest="command", required=True`; each `set_defaults(handler=lambda args, config, root: ...)`; `conn_parser` at line ~448); `command_connections(config, project_root, top_k, seed, out) -> int`; `main() -> int` (catches exceptions → stderr, returns 1).
- A0 verdict model: `compute_gate_a_verdict(*, ..., n_per_arm=15) -> str` + `_v(**kw)` table-test helper (a `base` dict of passing values + per-test overrides). **Model the A1 verdict + test on this; do NOT reuse.**
- CLI test pattern: `run_cli(*args, cwd)` → `subprocess.run([sys.executable, str(root/"main.py"), *args], cwd=cwd, capture_output=True, text=True)`; **`config.yaml` must use absolute paths.**

---

# PHASE 0 — Setup

## Task 0: Dependencies — install + pin-verify under `numpy<2`/`transformers<5`

**Files:** Modify `requirements*.txt` (only if uncommenting extras). Create `tests/test_a1_imports.py`. Modify `Makefile`, `pyproject.toml`.

- [ ] **Step 1: Pin + install** — first add `click>=8.1` to `requirements.txt` (next to the `spacy` line) and pin the resolved `pandas` (e.g. `pandas>=2.2,<3` or the exact resolved version) to `requirements-dev.txt` (statsmodels transitive). Then `PATH="$(pwd)/.venv/bin:$PATH" python -m pip install -r requirements.txt -r requirements-dev.txt && PATH="$(pwd)/.venv/bin:$PATH" python -m spacy download en_core_web_sm`.
- [ ] **Step 1b: Clean-venv pin check (Checker H1)** — verify the install in a *throwaway empty venv*, not just the populated `.venv`, so the accidental incumbent `click` doesn't mask the gap: `python3.11 -m venv /tmp/a1-clean && /tmp/a1-clean/bin/pip install -r requirements.txt -r requirements-dev.txt && /tmp/a1-clean/bin/python -c "import spacy, click, pandas, sklearn, statsmodels.api"` → must import cleanly. Discard `/tmp/a1-clean` after.
- [ ] **Step 2: (macOS) OCR extra** — `PATH="$(pwd)/.venv/bin:$PATH" python -m pip install "ocrmac>=1.0" "pyobjc-framework-Vision"` (OCR is fixture-stubbed in tests; install only for the real extraction run).
- [ ] **Step 3: Write `tests/test_a1_imports.py`**

```python
"""Pins the A1 dependency environment: numpy<2, transformers<5, core A1 libs import."""
import importlib
import numpy as np
import pytest


def test_numpy_below_2():
    assert int(np.__version__.split(".")[0]) < 2, f"numpy must stay <2 (got {np.__version__})"


def test_transformers_below_5():
    t = importlib.import_module("transformers")
    assert int(t.__version__.split(".")[0]) < 5


@pytest.mark.parametrize("mod", ["sklearn", "scipy", "statsmodels.api", "rapidfuzz", "spacy", "click", "pandas"])
def test_core_a1_deps_import(mod):
    importlib.import_module(mod)


def test_spacy_english_model_present():
    importlib.import_module("spacy").load("en_core_web_sm")
```

- [ ] **Step 4: Wire** — append `tests/test_a1_imports.py` to the Makefile `pytest` list AND to `[tool.mypy].files`.
- [ ] **Step 5: Run** — `PATH="$(pwd)/.venv/bin:$PATH" python -m pytest tests/test_a1_imports.py -v` → PASS.
- [ ] **Step 6: Commit** — `git commit -m "chore(a1): install + pin-verify A1 deps under numpy<2/transformers<5"`.

---

## Task 1: A1 shared types (`a1_types.py`) + gate-wiring pattern

**Files:** Create `src/connections/a1_types.py`, `tests/test_a1_types.py`. Modify `Makefile`, `pyproject.toml` (add the test file only).

**Interfaces — Produces (consumed unchanged downstream; this is the single source of truth for shared shapes):**
- `OcrSpan` TypedDict: `{text: str, conf: float, bbox: list[float]}`
- `EntityRecord` TypedDict: `{image_id: str, entities: list[str], ocr_text: list[OcrSpan]}`
- `@dataclass(frozen=True) Bridge`: `entity: str; df: int; image_ids: tuple[str, ...]; cluster_ids: tuple[int, ...]; identity_meaningful: bool`
- `@dataclass(frozen=True) ScoredBridge`: `bridge: Bridge; rarity: float; rarity_norm: float; context_distance: float; dist_norm: float; surprise: float; provenance: str; pass_eligible: bool` + `to_dict() -> dict` returning **exactly** the keys `{"label", "df", "rarity", "rarity_norm", "context_distance", "dist_norm", "surprise", "provenance", "cluster_ids", "image_ids", "identity_meaningful", "pass_eligible"}` where `label == bridge.entity`, `cluster_ids`/`image_ids` are lists. (This is the locked CLI/payload contract — §12.6.)
- `@dataclass(frozen=True) MatchedPair`: `engine: ScoredBridge; naive_group: dict; engine_image_ids: tuple[str, ...]; naive_image_ids: tuple[str, ...]; covariate_distance: float`
- `@dataclass(frozen=True) Card`: `anonymized_card_id: str; thumbnail_paths: tuple[str, ...]; image_ids: tuple[str, ...]; display_label: str` + `public() -> dict` returning **exactly** `{anonymized_card_id, thumbnail_paths}` (`image_ids` + `display_label` are internal-only, never in the public view)
- `@dataclass(frozen=True) Comparison`: `comparison_id: str; gold_trial: bool; cards: tuple[Card, Card]` + `public() -> dict` = `{comparison_id, gold_trial, cards: [card.public(), card.public()]}`
- `@dataclass(frozen=True) FrozenConfig`: fields (all §12.4) `seed: int; hdbscan_min_cluster_size: int = 3; hdbscan_min_samples: int = 1; common_ceiling: float = 0.1; min_cluster_members: int = 3; min_pass_clusters: int = 3; percentile_rank_P: int = 80; hub_ceiling: float = 0.40; mmr_lambda: float = 0.5; naive_top_k: int = 10; ocr_conf_floor: float = 0.5; gold_k: int = 4; gold_x: float = 0.90; manip_threshold: float = 0.70; novelty_floor: float = 0.50; n_c: int = 0; tier_alt: float = 0.0; tier_power: float = 0.0; fuzz_ratio: int = 90` + `to_dict()`. (`n_c`/`tier_alt`/`tier_power` are the **output** of the Task 8 fork, populated in Task 10; the §3 floor fields are available from this task.)
- `@dataclass(frozen=True) A1Verdict`: `verdict: str; binom_p: float; binom_k: int; n_c: int; tier_alt: float; wilson_low: float; wilson_high: float; cohen_h: float; fleiss_kappa: float; gee_intercept: float | None; gee_p: float | None; world_knowledge_carried: bool; provenance_breakdown: dict; novelty: float | None; details: dict` + `to_dict()`
- `A1_SCHEMA_VERSION = "a1-1.0"`

- [ ] **Step 1: Write the failing test** (`tests/test_a1_types.py`) — pins the locked public/serialization contracts:

```python
from src.connections.a1_types import Bridge, Card, Comparison, ScoredBridge


def _sb():
    b = Bridge(entity="red mug", df=3, image_ids=("a", "b", "c"),
               cluster_ids=(0, 2, 5), identity_meaningful=True)
    return ScoredBridge(bridge=b, rarity=2.0, rarity_norm=0.4, context_distance=1.0,
                        dist_norm=0.5, surprise=0.2, provenance="generic", pass_eligible=True)


def test_card_public_view_exposes_only_id_and_thumbs():
    c = Card("card_0001", ("viz/thumbs/a.jpg",), ("a",), display_label="mug")
    assert set(c.public().keys()) == {"anonymized_card_id", "thumbnail_paths"}


def test_comparison_public_view_has_no_image_ids_label_or_arm_keys():
    c0 = Card("card_0001", ("viz/thumbs/a.jpg",), ("a",), display_label="mug")
    c1 = Card("card_0002", ("viz/thumbs/b.jpg",), ("b",), display_label="mug")
    pub = Comparison("cmp_0001", False, (c0, c1)).public()
    assert set(pub.keys()) == {"comparison_id", "gold_trial", "cards"}
    for card in pub["cards"]:
        assert set(card.keys()) == {"anonymized_card_id", "thumbnail_paths"}


def test_scored_bridge_to_dict_locks_full_payload_key_set():
    d = _sb().to_dict()
    assert set(d.keys()) == {"label", "df", "rarity", "rarity_norm", "context_distance",
                             "dist_norm", "surprise", "provenance", "cluster_ids",
                             "image_ids", "identity_meaningful", "pass_eligible"}
    assert d["label"] == "red mug" and d["surprise"] == 0.2 and d["cluster_ids"] == [0, 2, 5]
```

- [ ] **Step 2: Run → FAIL** (ImportError).
- [ ] **Step 3: Implement `a1_types.py`** exactly per the interfaces block.
- [ ] **Step 4: Wire + run** — append `tests/test_a1_types.py` to Makefile pytest list + `[tool.mypy].files`. `pytest tests/test_a1_types.py -v` → PASS; `mypy` → clean.
- [ ] **Step 5: Commit** — `git commit -m "feat(a1): shared A1 dataclasses (locked public/payload contracts)"`.

---

# PHASE 1 — Minimal pipeline to reach the ⛔ feasibility fork

## Task 2: Context clusterer (`cluster.py`)

**Files:** Create `src/connections/cluster.py`, `tests/test_a1_cluster.py`. Modify Makefile + pyproject (test file).

**Interfaces — Produces:**
- `cluster_contexts(embeddings, *, seed, use_umap=False) -> np.ndarray` — int label per row (`-1`=noise), HDBSCAN(`min_cluster_size=3, min_samples=1, cluster_selection_method='leaf', allow_single_cluster=False`) on L2-normed input (PCA-50 if dim>50); UMAP(`n_components=5, metric='cosine', min_dist=0.0, random_state=seed`) only when `use_umap=True`.
- `cluster_centroids(embeddings, labels) -> dict[int, np.ndarray]` — L2-normed centroid over members only (excludes `-1`).
- `cluster_sizes(labels) -> dict[int, int]`.
- `labels_to_image_cluster_map(image_ids: list[str], labels: np.ndarray) -> dict[str, int]` — zips `load_aligned` row order to `image_id → cluster_id` (the Task 2→Task 5 adapter; noise rows keep `-1`).

- [ ] **Step 1: Write the failing test** (`tests/test_a1_cluster.py`)

```python
import numpy as np
from src.connections.cluster import (
    cluster_centroids, cluster_contexts, cluster_sizes, labels_to_image_cluster_map,
)


def _three_blobs(seed=0):
    rng = np.random.RandomState(seed)
    centers = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5]], dtype=np.float32)
    return np.vstack([c + 0.05 * rng.randn(10, 3) for c in centers]).astype(np.float32)


def test_recovers_three_clusters_each_ge_three():
    labels = cluster_contexts(_three_blobs(), seed=7)
    real = {c: n for c, n in cluster_sizes(labels).items() if c != -1}
    assert len(real) >= 3 and all(n >= 3 for n in real.values())


def test_deterministic_noise_excluded_centroids_unit_norm():
    pts = _three_blobs()
    a, b = cluster_contexts(pts, seed=7), cluster_contexts(pts, seed=7)
    assert np.array_equal(a, b)
    cents = cluster_centroids(pts, a)
    assert -1 not in cents
    assert all(abs(np.linalg.norm(v) - 1.0) < 1e-5 for v in cents.values())


def test_labels_to_image_cluster_map_uses_row_order():
    labels = np.array([0, 0, -1, 1])
    m = labels_to_image_cluster_map(["i0", "i1", "i2", "i3"], labels)
    assert m == {"i0": 0, "i1": 0, "i2": -1, "i3": 1}
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (lazy-import sklearn/umap inside functions; PCA only when dim>50; centroids `l2_normalize`d). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): HDBSCAN context clusterer + image→cluster adapter"`.

---

## Task 3: Entity extractor seam (`extract_entities.py`)

**Files:** Create `src/connections/extract_entities.py`, `tests/test_a1_extract.py`, `tests/fixtures/a1/vlm_sample.json`, `tests/fixtures/a1/ocr_sample.json`. Modify Makefile + pyproject + `requirements.txt` (add commented `# anthropic>=0.40  # OPTIONAL A1-validation VLM`).

**Interfaces — Produces:**
- `parse_vlm_response(raw: dict) -> list[str]` (pure; garbage → `[]`, never raises).
- `parse_ocr_response(raw: list[dict], *, conf_floor=0.5) -> list[OcrSpan]` (pure; drops `conf<conf_floor`).
- `build_entity_record(image_id, vlm_raw, ocr_raw, *, conf_floor=0.5) -> EntityRecord` (pure; OCR text appended to `entities`; hallucinations kept verbatim).
- `extract_corpus(data_dir, *, vlm_fn, ocr_fn, conf_floor=0.5) -> list[EntityRecord]` (impure orchestrator; injectable backends; writes `data/entities.jsonl`).
- `claude_haiku_vlm(image_path) -> dict`, `ocrmac_ocr(image_path) -> list[dict]` (real backends, lazy-imported, behind the seam — never imported by the scoring path).

- [ ] **Step 1: Write the failing test** (canned fixtures, no network)

```python
from src.connections.extract_entities import build_entity_record, parse_ocr_response, parse_vlm_response


def test_ocr_drops_low_confidence():
    raw = [{"text": "PORTER", "conf": 0.9, "bbox": [0, 0, 1, 1]},
           {"text": "blur", "conf": 0.3, "bbox": [0, 0, 1, 1]}]
    assert [s["text"] for s in parse_ocr_response(raw, conf_floor=0.5)] == ["PORTER"]


def test_vlm_garbage_returns_empty():
    assert parse_vlm_response({"x": 1}) == [] and parse_vlm_response({}) == []


def test_build_record_merges_and_keeps_hallucination_verbatim():
    rec = build_entity_record("img_007", {"entities": ["red ceramic mug", "unicorn"]},
                              [{"text": "Grandma's Kitchen", "conf": 0.95, "bbox": [0, 0, 1, 1]}])
    assert rec["image_id"] == "img_007"
    assert {"red ceramic mug", "unicorn"} <= set(rec["entities"])
    assert rec["ocr_text"][0]["text"] == "Grandma's Kitchen"
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** pure parsers + injectable `extract_corpus`; backends lazy-imported with a "validation-only, needs API key / macOS" docstring. **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): entity extractor seam (VLM+OCR, fixture-stubbed)"`.

---

## Task 4: Tag canonicalizer + identity + provenance (`canonicalize.py`)

**Files:** Create `src/connections/canonicalize.py`, `tests/test_a1_canonicalize.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `build_canonical_map(raw_entities: list[str], *, fuzz_ratio=90) -> dict[str, str]` (mechanical, deterministic, order-stable: spaCy-lemmatize → rapidfuzz `ratio>=fuzz_ratio` → most-common form).
- `apply_canonical_map(records, cmap) -> dict[str, list[str]]` (`image_id → [canonical]`).
- `entity_to_images(canonical_by_image) -> dict[str, set[str]]`.
- `is_identity_meaningful(canonical: str, ocr_terms: set[str]) -> bool` (§3.5: proper-noun / in OCR set / multi-word distinctive → True; bare generic → False).
- `make_identity_fn(ocr_terms: set[str]) -> Callable[[str], bool]` — the 1-arg adapter for `detect_bridges` (closes over the corpus OCR set).
- `classify_provenance(canonical: str, ocr_terms: set[str]) -> str` (§7) → one of `"generic" | "proper_noun" | "landmark" | "brand" | "ocr_text"` (mechanical heuristic: in OCR set → `ocr_text`; capitalized proper noun → `proper_noun`; known-landmark/brand lexicon hooks → `landmark`/`brand`; else `generic`). World-knowledge buckets = `{proper_noun, landmark, brand, ocr_text}`.

- [ ] **Step 1: Write the failing test**

```python
from src.connections.canonicalize import (
    build_canonical_map, classify_provenance, entity_to_images, make_identity_fn,
)


def test_lemmatize_and_fuzzy_merge():
    cmap = build_canonical_map(["mugs", "mug", "mug", "cofee mug", "coffee mug", "coffee mug"])
    assert cmap["mugs"] == "mug" and cmap["cofee mug"] == "coffee mug"


def test_deterministic_order_stable():
    raw = ["mug", "mugs", "cup"]
    assert build_canonical_map(raw) == build_canonical_map(list(reversed(raw)))


def test_identity_fn_closes_over_ocr_terms():
    fn = make_identity_fn({"porter"})
    assert fn("porter") is True            # in OCR set → identity-meaningful
    assert fn("sky") is False              # bare generic noun


def test_provenance_buckets():
    assert classify_provenance("porter", {"porter"}) == "ocr_text"
    assert classify_provenance("Eiffel Tower", set()) in {"landmark", "proper_noun"}
    assert classify_provenance("mug", set()) == "generic"


def test_entity_to_images_inverts():
    inv = entity_to_images({"a": ["mug"], "b": ["mug", "sky"]})
    assert inv["mug"] == {"a", "b"}
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (mechanical merge only; spaCy lazy-imported; provenance heuristic documented). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): canonicalizer + identity + provenance classifier"`.

---

## Task 5: Bridge detector (`bridge.py`) — model-free

**Files:** Create `src/connections/bridge.py`, `tests/test_a1_bridge.py`. Modify Makefile + pyproject.

**Interfaces — Produces:** `detect_bridges(entity_to_images, image_to_cluster, cluster_sizes, *, identity_fn, n_photos, common_ceiling=0.1, min_cluster_members=3) -> list[Bridge]` — emits a `Bridge` at the **detection floor**: `df>=2`, `df < common_ceiling*n_photos`, `>=2 distinct clusters` each `>=min_cluster_members` members; sets `identity_meaningful = identity_fn(entity)`. Sorted by entity. **PASS-eligibility (≥3-clusters-OR-percentile, §3.3) is NOT decided here — it is finalized by the scorer (Task 6).** Consumes `image_to_cluster` from `cluster.labels_to_image_cluster_map`; `identity_fn` from `canonicalize.make_identity_fn`.

- [ ] **Step 1: Write the failing test** (§12.2#5)

```python
from src.connections.bridge import detect_bridges


def test_mug_bridges_vase_single_cluster_dropped_sky_ceiling_suppressed():
    e2i = {"mug": {"i0", "i2"}, "sky": {"i0", "i1", "i2"}, "vase": {"i1"}}
    i2c = {"i0": 0, "i1": 1, "i2": 2}
    sizes = {0: 3, 1: 3, 2: 3}
    names = {b.entity for b in detect_bridges(
        e2i, i2c, sizes, identity_fn=lambda e: True, n_photos=20, common_ceiling=0.1)}  # ceiling=2
    assert "mug" in names           # 2 distinct clusters, df=2 < 2? no — df=2 == ceiling → use <; df=2<2 false
    assert "vase" not in names and "sky" not in names


def test_common_entity_ceiling_strict():
    e2i = {"hand": {f"i{k}" for k in range(5)}}        # df=5
    i2c = {f"i{k}": k % 2 for k in range(5)}
    assert detect_bridges(e2i, i2c, {0: 3, 1: 3}, identity_fn=lambda e: True,
                          n_photos=40, common_ceiling=0.1) == []   # 0.1*40=4 → df=5 suppressed


def test_carries_cluster_and_image_ids_and_identity_flag():
    b = detect_bridges({"mug": {"i0", "i2"}}, {"i0": 0, "i2": 2}, {0: 3, 2: 3},
                       identity_fn=lambda e: True, n_photos=100)[0]
    assert set(b.cluster_ids) == {0, 2} and set(b.image_ids) == {"i0", "i2"} and b.identity_meaningful
```

> Implementer note: pin the ceiling comparison as `df < common_ceiling*n_photos` and choose fixture `n_photos` so the intended entity clears it (e.g. `n_photos=100` → ceiling 10 keeps `mug` df=2; `sky` df=3 needs a separate high-df fixture). Adjust the first test's `n_photos` to make `mug` pass and `sky` fail unambiguously.

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (pure dict logic; numpy not needed). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): bridge detector (detection floor, model-free)"`.

---

## Task 6: Surprise scorer + PASS-eligibility + provenance (`surprise.py`) — model-free

**Files:** Create `src/connections/surprise.py`, `tests/test_a1_surprise.py`, `tests/test_a1_surprise_props.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `context_distance(cluster_ids, centroids) -> float` — mean pairwise cosine distance (`1 - dot`) between distinct centroids ∈ [0, 2].
- `score_bridge(bridge, *, n_photos, centroids) -> ScoredBridge` — fixed-bound surprise (§3.2); `provenance` left `""` and `pass_eligible` **provisional** here.
- `score_all(bridges, *, n_photos, centroids, config, rater_inter_centroid_dist, provenance_fn) -> list[ScoredBridge]` — finalizes per §3.3 + §3.5 + §7: `pass_eligible = identity_meaningful AND (n_distinct_clusters >= config.min_pass_clusters OR context_distance > numpy.percentile(rater_inter_centroid_dist, config.percentile_rank_P))`; sets `provenance = provenance_fn(entity)`. (`rater_inter_centroid_dist` is the corpus inter-centroid distance array from `a1_match.inter_centroid_distances`; realizing the frozen rank P on it is the documented §12.4 exception.)

- [ ] **Step 1: Write exact-number + eligibility tests** (`tests/test_a1_surprise.py`)

```python
import math
import numpy as np
from src.connections.a1_types import Bridge, FrozenConfig
from src.connections.surprise import context_distance, score_all, score_bridge


def _orthonormal():
    return {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.0, 1.0], np.float32),
            2: np.array([-1.0, 0.0], np.float32)}


def test_surprise_exact_fixed_bounds_six_dp():
    b = Bridge("mug", 2, ("a", "b"), (0, 1), True)
    sb = score_bridge(b, n_photos=100, centroids=_orthonormal())
    expected = round((-math.log(2 / 100) / math.log(100)) * (1.0 / 2.0), 6)
    assert sb.surprise == expected


def test_df2_cannot_outrank_far_more_distant_df4():
    near = {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.985, 0.174], np.float32)}
    far = _orthonormal()
    s_near = score_bridge(Bridge("x", 2, ("a", "b"), (0, 1), True), n_photos=100, centroids=near).surprise
    s_far = score_bridge(Bridge("y", 4, ("a", "b", "c", "d"), (0, 1), True), n_photos=100, centroids=far).surprise
    assert s_far > s_near


def test_pass_eligibility_two_cluster_percentile_rule():
    cfg = FrozenConfig(seed=7, percentile_rank_P=80, min_pass_clusters=3)
    dist = np.array([0.1, 0.2, 0.3, 0.4, 0.5], np.float32)  # 80th pct ≈ 0.42
    cents = _orthonormal()                                   # cluster 0,1 distance = 1.0 > 0.42
    two_far = Bridge("p", 2, ("a", "b"), (0, 1), True)       # 2 clusters, distance 1.0 > pct → eligible
    near = {0: np.array([1.0, 0.0], np.float32), 1: np.array([0.999, 0.044], np.float32)}
    two_near = Bridge("q", 2, ("a", "b"), (0, 1), True)      # 2 clusters, distance ~0.001 < pct → NOT eligible
    three = Bridge("r", 3, ("a", "b", "c"), (0, 1, 2), True) # 3 clusters → eligible regardless
    pid = lambda e: "generic"
    res = {sb.bridge.entity: sb.pass_eligible for sb in score_all(
        [two_far, three], n_photos=100, centroids=cents, config=cfg,
        rater_inter_centroid_dist=dist, provenance_fn=pid)}
    assert res["p"] is True and res["r"] is True
    res2 = score_all([two_near], n_photos=100, centroids=near, config=cfg,
                     rater_inter_centroid_dist=dist, provenance_fn=pid)
    assert res2[0].pass_eligible is False


def test_generic_noun_not_pass_eligible_even_if_clusters_clear():
    cfg = FrozenConfig(seed=7)
    b = Bridge("mug", 3, ("a", "b", "c"), (0, 1, 2), identity_meaningful=False)
    sb = score_all([b], n_photos=100, centroids=_orthonormal(),
                   config=cfg, rater_inter_centroid_dist=np.array([0.1]), provenance_fn=lambda e: "generic")[0]
    assert sb.pass_eligible is False
```

- [ ] **Step 2: Write property tests** (`tests/test_a1_surprise_props.py`, Hypothesis) — monotone ↑ as `df`↓; monotone ↑ in `context_distance`; bounded `[0,1]`, finite (no NaN/inf on single-candidate/all-equal pools); `df→N`→0; near-identical contexts→0.
- [ ] **Step 3: Run → FAIL.** **Step 4: Implement** (pure math; `score_all` computes the realized percentile cutoff once). **Step 5: Wire + run both → PASS;** mypy clean. **Step 6: Commit** — `git commit -m "feat(a1): surprise scorer + §3.3 PASS-eligibility + provenance + property invariants"`.

---

## Task 7: Naive groups + matched pairing + spread probe (`a1_match.py`) — model-free

**Files:** Create `src/connections/a1_match.py`, `tests/test_a1_match.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `build_naive_groups(image_ids, embeddings, image_to_cluster, metadata, *, top_k) -> list[dict]` — wraps `build_graph.build_similarity_edges` over `engine.l2_normalize(embeddings)`; each group `{group_id, image_ids, cluster_id, recency}` where `cluster_id` from `image_to_cluster` (modal cluster of the group) and `recency` = ordinal rank of the group's newest `MetaRecord.captured_at` (None → oldest). (This is the missing producer the feasibility fork needs.)
- `inter_centroid_distances(centroids) -> np.ndarray` (the rater-corpus distribution feeding §3.3 + §3.8).
- `min_spread_ok(centroids, *, floor) -> bool` (§3.8).
- `match_engine_to_naive(scored_bridges, naive_groups, *, seed) -> tuple[list[MatchedPair], int, int]` — greedy: rank PASS-eligible bridges by `surprise` desc; draw the no-shared-image naive partner minimizing covariate distance (cluster+recency only — **no aesthetic scorer**, §13); lexicographic tie-break; residual ties via `random.Random(seed)`; unmatched = non-counting leftover. Returns (pairs, realized `N_c`, dropped count).
- `count_constructible_matched_comparisons(scored_bridges, naive_groups, *, seed) -> int` (the value-blind §6.1 tier-selection quantity = realized `N_c`).

- [ ] **Step 1: Write the failing tests** (small hand-built fixtures)

```python
import numpy as np
from src.connections.a1_match import (
    build_naive_groups, count_constructible_matched_comparisons, match_engine_to_naive,
)
# fixtures: 3 PASS-eligible ScoredBridges; naive_groups built from a 6-image embedding matrix

def test_build_naive_groups_attaches_cluster_and_recency(): ...
def test_bridge_with_no_nonshared_partner_is_leftover(): ...
def test_realized_nc_counts_only_admissible_pairs(): ...
def test_greedy_deterministic_under_seed(): ...
def test_constructible_count_equals_realized_nc(): ...
```

> Implementer fills fixtures: a `(6,4)` float32 matrix, `image_to_cluster`, `metadata` with `captured_at`. Assert: groups carry `cluster_id`+`recency`; a bridge whose only neighbours share its anchor → leftover; realized `N_c` excludes leftovers; same seed → identical pairing/order; count == realized `N_c`.

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): naive-group builder + matched 2AFC pairing + spread probe"`.

---

## Task 8: ⛔ FEASIBILITY PRE-GATE RUN (§6.1) — HARD FORK

> Reached as early as the code allows. **Do not build Tasks 9+ until this passes.** All composable glue lives in the gated modules above (cluster, canonicalize, bridge, surprise, a1_match) and is unit-tested; this script is a thin real-data caller.

**Files:** Create `scripts/a1_feasibility_probe.py`. Update `docs/superpowers/` with the result.

- [ ] **Step 1: Write `scripts/a1_feasibility_probe.py`** wiring, in order: `load_aligned(data_dir)` → `engine.l2_normalize` → `cluster_contexts(use_umap=False)` → assert `cluster_sizes` ≥5–6 clusters each ≥3 (§6) → `labels_to_image_cluster_map` → cheap (~$0.20) VLM tag pass via `extract_corpus` → `build_canonical_map` (auto, no human review yet) → `make_identity_fn(ocr_terms)` + `classify_provenance` → `detect_bridges` → `inter_centroid_distances` → `score_all(..., rater_inter_centroid_dist=that, provenance_fn=...)` → `build_naive_groups` → `count_constructible_matched_comparisons` + `min_spread_ok`. Print: cluster count/sizes, PASS-eligible bridge count, **constructible matched comparisons**, spread summary, provenance breakdown, selected tier.
- [ ] **Step 2: Run on real data** — `PATH="$(pwd)/.venv/bin:$PATH" python scripts/a1_feasibility_probe.py` (one-time owner-consented VLM batch; cost logged).
- [ ] **Step 3: Decide the fork (record in `docs/`):**
  - **≥60** → primary tier (60 @ 70%); proceed.
  - **[30, 60)** → fallback tier (30 @ 75%), labelled "detects only a large effect"; proceed.
  - **<30 OR spread<min OR <5–6 clusters** → **enlarge corpus first** (jump to Task 16, re-run) up to the pre-registered max bound; if still failing → **declare A1 INFEASIBLE-as-scoped** (deferred lever: relax §3.5 to verified same-instance generic-noun bridges) and STOP.
- [ ] **Step 4: Commit the recorded verdict** (no photos/manifests) — `git commit -m "spec(a1): feasibility pre-gate result + selected N_c tier"`.

**Pass condition:** a recorded tier (60/70% or 30/75%) backed by constructible matched comparisons ≥ tier `N_c`, spread ≥ floor, ≥5–6 clusters — OR a recorded INFEASIBLE decision.

---

# PHASE 2 — Engine completion (post-fork)

## Task 9: Diversity re-ranker (`diversity.py`) — model-free, full entity-overlap MMR

**Files:** Create `src/connections/diversity.py`, `tests/test_a1_diversity.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `entity_overlap_sim(a: ScoredBridge, b: ScoredBridge) -> float` — **Jaccard over the full member-entity sets** of the two bridges (not just the anchor) per §3.4.
- `mmr_rerank(scored, *, top_k, lam=0.5) -> list[ScoredBridge]` — `next = argmax_i [λ·surprise(i) − (1−λ)·max_{j∈S} sim(i,j)]`. Deterministic. Applied to **both arms**.
- `hub_concentration(selected, *, by='entity') -> float` (max share of one anchor entity or cluster-pair).

- [ ] **Step 1: Write the failing test seeded with the A0 failure** (2 hubs → 8/15):

```python
def test_mmr_breaks_a0_two_hub_domination():
    # 8 bridges, 6 share hub-entity H; mmr top_k must not let one hub exceed the ceiling
    selected = mmr_rerank(scored, top_k=5)
    assert hub_concentration(selected, by="entity") <= 0.40
    assert selected[0].surprise == max(s.surprise for s in scored)


def test_full_entity_overlap_penalizes_shared_secondary_entities():
    # two bridges with different anchors but many shared member entities → high sim → second deprioritized
    ...
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (~25 lines numpy). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): MMR re-ranker (full entity-overlap Jaccard) + hub ceiling"`.

---

## Task 10: Frozen config + pre-registration hash (`a1_freeze.py`) + determinism — model-free

**Files:** Create `src/connections/a1_freeze.py`, `tests/test_a1_freeze.py`, `tests/test_a1_determinism.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `freeze_manifests(data_dir, *, canonical_map, config: FrozenConfig) -> Path` (atomic writes of sorted manifests + frozen config to `data/`).
- `compute_pre_registration_hash(*, canonical_manifest_paths, embeddings_path, embedding_index_path, frozen_config) -> str` (SHA-256 hex over sorted bytes; `hashlib`).

- [ ] **Step 1: Write failing tests** — `test_a1_freeze.py`: identical inputs → identical 64-hex hash; any threshold change → different hash. `test_a1_determinism.py`: run the **full** in-memory pipeline `cluster→bridge→score→mmr→match→cards` twice on a fixture → byte-identical serialized payload (sans `generated_at`) + identical hash. (Includes the matching stage per the determinism contract.)
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (populate the Task-8 tier into `FrozenConfig` here). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): frozen config + SHA-256 pre-registration hash + full-path determinism"`.

---

## Task 11: 2AFC card/comparison builder (`a1_cards.py`) — model-free, leak-proof

**Files:** Create `src/connections/a1_cards.py`, `tests/test_a1_cards.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `display_label(image_ids, canonical_by_image) -> str` — **arm-symmetric**, mode of per-image canonical entities; **never feeds ranking** (§5.6.2). Stored in the private `Card.display_label` field (excluded from `Card.public()`); the instrument renders it from there (Task 12), not from the public comparison object.
- `build_gold_pairs(tuning_slice_bridges, tuning_naive_groups, *, k, seed) -> list[MatchedPair]` — K hand-/rule-built gold pairs **drawn from the tuning slice** (obviously-good engine vs deliberate near-dup naive); never from the rater corpus.
- `build_comparisons(matched_pairs: list[MatchedPair], *, canonical_by_image, gold_pairs, seed) -> tuple[list[Comparison], list[dict]]` → (public comparisons, never-displayed key). Identical fixed photo count per side (parity); `anonymized_card_id = f"card_{i:04d}"` over the seeded permutation; left/right seed-permuted; gold trials flagged + **additive to / excluded from** `N_c`. Never-displayed key rows: `{comparison_id, engine_anonymized_card_id, left_right_seed}`.

- [ ] **Step 1: Write the failing tests** (§12.2#8 + §5.1a + §5.5)

```python
def test_public_comparison_exposes_only_allowed_keys(): ...
def test_no_shared_image_id_across_the_two_cards(): ...      # intersection == ∅
def test_card_parity_identical_photo_count_both_sides(): ...
def test_gold_trials_flagged_and_excluded_from_nc(): ...
def test_gold_image_ids_disjoint_from_rater_corpus(): ...    # §5.5 tuning-slice provenance
def test_display_label_arm_symmetric_and_not_in_public_view(): ...
def test_deterministic_ids_under_seed(): ...
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): blinded 2AFC comparison/card builder + gold trials (parity + leak invariants)"`.

---

## Task 12: 2AFC instrument + manipulation check + re-blind (`a1_rating.py`)

**Files:** Create `src/connections/a1_rating.py`, `scripts/reblind_rating.py`, `tests/test_a1_rating.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `render_2afc_html(public_comparisons, display_labels: dict[str, str], out_path) -> None` → `viz/a1_2afc.html`; renders the arm-symmetric `display_label` per card (from the map, not the public object); thumbnail paths rewritten relative to `viz/` (`'thumbs/'`, no `'viz/thumbs/'`); persists a 2AFC choice log **and** a per-real-comparison manipulation-check question ("which card was the engine?").
- `parse_rating_log(path) -> list[dict]` → `{comparison_id, chosen_anonymized_card_id, gold_trial}` rows.
- `parse_manipulation_log(path) -> list[dict]` → `{comparison_id, guessed_engine_card_id}` rows.
- `compute_manipulation_accuracy(guesses, never_displayed_key, gold_ids: set[str]) -> float` — fraction correct on **real** comparisons only (gold excluded), comparing the guess to the never-displayed `engine_anonymized_card_id`.
- `scripts/reblind_rating.py` — re-permute arm + left/right under a **fresh recorded seed** (the §5.2 / `[[blinding-leak-reblind-before-rating]]` safeguard) with a determinism test.

- [ ] **Step 1: Write failing data-layer tests** (no Playwright)

```python
def test_2afc_html_has_no_arm_or_score_leak(tmp_path):
    html = render_and_read(...)
    for leak in ("naive", "random", "engine", "score", "arm", "surprise"):
        assert leak not in html
    assert "card_" in html and "viz/thumbs/" not in html and "thumbs/" in html


def test_no_shared_image_id_across_cards_in_payload(): ...   # intersection == ∅
def test_manipulation_accuracy_excludes_gold_and_scores_against_key(): ...
def test_reblind_changes_assignment_deterministically_under_new_seed(): ...
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (template mirrors `render_rating_html`; bare `"arm"` forbidden). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): 2AFC instrument + manipulation check + re-blind script (data-layer leak test)"`.

---

## Task 13: A1 verdict (`a1_verdict.py`) — model-free, full gate logic

**Files:** Create `src/connections/a1_verdict.py`, `tests/test_a1_verdict.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `build_gee_long_table(rating_logs_by_rater: dict[str, list[dict]], never_displayed_key: list[dict]) -> list[dict]` — one row per `(rater_id, comparison_id)` over **real** comparisons only; `engine_chosen = int(chosen_anonymized_card_id == engine_anonymized_card_id)`; gold excluded.
- `compute_novelty(week1_cards, week2_cards) -> float` — §5.7: fraction of week-2 cards whose `(canonical_entity, participating-cluster-pair)` signature is absent from week-1.
- `compute_a1_verdict(*, n_c, engine_majority_wins, tier_alt, gold_total, gold_correct, gold_x, manip_guess_acc, manip_threshold=0.70, anchor_wins: dict[str,int], anchor_photo_sets: dict[str,set[str]], hub_concentration, hub_ceiling=0.40, world_knowledge_carried=False, provenance_breakdown: dict | None = None, long_table: list[dict] | None = None, per_rater_tallies: dict | None = None, novelty: float | None = None) -> A1Verdict`.
  - **PRIMARY:** `scipy.stats.binomtest(engine_majority_wins, n_c, 0.5)` two-sided.
  - **SECONDARY (reported):** `statsmodels` GEE logistic on `long_table` (exchangeable, clustered by `comparison_id`) → `gee_intercept`/`gee_p`.
  - **Diagnostics (reported):** Wilson CI (`statsmodels...proportion_confint(method='wilson')`), Cohen's h, Fleiss' κ (from `per_rater_tallies`).
  - **Order:** VOID (gold `correct/total < gold_x` OR `manip_guess_acc >= manip_threshold`) → KILL (`wins/n_c < 0.5`) → underpowered/MDE (win-rate materially below `tier_alt`) → anti-singleton fail (≥2 distinct anchors <50%-overlap each ≥K wins; `hub_concentration <= hub_ceiling`) → **PASS** (binom `p<0.05` AND `n_c≥tier floor` AND clean gold/manip AND anti-singleton AND **not** `world_knowledge_carried`) → else INCONCLUSIVE. A `world_knowledge_carried` PASS is labelled **VLM-capability result** in `details`, not a wedge PASS.

- [ ] **Step 1: Write the `_v(**kw)` table test** (model on A0's `tests/test_connections_arms.py`) with a **legitimate** base tier:

```python
def _v(**kw):
    base = dict(n_c=30, engine_majority_wins=24, tier_alt=0.75,   # 24/30 → binom p≈0.0014; legit (30,75%) tier
                gold_total=4, gold_correct=4, gold_x=0.90, manip_guess_acc=0.5,
                anchor_wins={"a": 12, "b": 12}, anchor_photo_sets={"a": {"i1"}, "b": {"i2"}},
                hub_concentration=0.3, world_knowledge_carried=False)
    base.update(kw)
    return compute_a1_verdict(**base).verdict

def test_pass_at_legit_tier(): assert _v() == "PASS"
def test_not_significant(): assert _v(engine_majority_wins=17) == "INCONCLUSIVE"
def test_kill_when_naive_wins_real(): assert _v(engine_majority_wins=10) == "KILL"
def test_void_on_gold_fail(): assert _v(gold_correct=2) == "VOID"
def test_void_on_manipulation_leak(): assert _v(manip_guess_acc=0.75) == "VOID"
def test_anti_singleton_fail(): assert _v(anchor_wins={"a": 24}, anchor_photo_sets={"a": {"i1"}}) != "PASS"
def test_world_knowledge_carried_is_not_a_wedge_pass(): assert _v(world_knowledge_carried=True) != "PASS"
```

Plus concrete producer/diagnostic tests:

```python
def test_build_gee_long_table_excludes_gold_and_maps_engine_chosen(): ...
def test_gee_intercept_sign_on_known_table():
    # 3 raters × N_c with a strong engine-favoring majority → positive, significant intercept
    v = compute_a1_verdict(long_table=known_engine_favoring_table, **passing_kwargs)
    assert v.gee_intercept is not None and v.gee_intercept > 0 and v.gee_p < 0.1
def test_diagnostics_present(): 
    v = compute_a1_verdict(per_rater_tallies=tallies, **passing_kwargs)
    assert v.wilson_low <= v.wilson_high and v.cohen_h >= 0 and -1 <= v.fleiss_kappa <= 1
def test_novelty_over_two_fixture_card_sets():
    assert compute_novelty(week1, week2) == 0.5   # exact fraction on hand-built signatures
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** (scipy/statsmodels lazy-imported). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "feat(a1): A1 verdict (binomial+GEE+gold+manip+anti-singleton+provenance+diagnostics+novelty)"`.

---

## Task 14: Stat-power pre-flight (`tests/test_a1_statpower.py`) — §12.3b

**Files:** Create `tests/test_a1_statpower.py`. Modify Makefile + pyproject.

- [ ] **Step 1: Write the test** — run the **frozen verdict** on 1000 simulated tables per tier (`random.Random(SEED+i)`):
  - null `Bernoulli(0.5)`: PASS rate **≤5%** (Type-I) for both tiers.
  - alt at tier win-rate (70%@60, 75%@30): PASS rate **≥80%** (power).
  - **negative control:** `(30, 70%)` PASSes in **<80%** (~0.59).

```python
def test_null_type_i_below_5pct_both_tiers(): ...
def test_alt_power_ge_80pct_primary_tier(): ...
def test_alt_power_ge_80pct_fallback_tier(): ...
def test_negative_control_30_at_70pct_below_power_floor(): ...
```

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement the sim harness** (only `compute_a1_verdict` + numpy/scipy). **Step 4: Wire + run → PASS.** **Step 5: Commit** — `git commit -m "test(a1): stat-power pre-flight (Type-I≤5%, power≥80%, negative control)"`.

---

# PHASE 3 — Integration, CLI, corpus, confound

## Task 15: CLI wiring (`main.py`) — `a1-*` subcommands + CLI tests

**Files:** Modify `main.py` (additive). Create `tests/test_a1_cli.py`. Modify Makefile + pyproject.

**Interfaces (new subcommands, all `python main.py <cmd>`):**
- `extract-entities --out data/entities.jsonl` (impure; API key/macOS).
- `a1-connections --limit N --seed S --out data/connections_a1.json` → frozen `entities.jsonl` + embeddings → cluster → canonicalize(auto+frozen overrides) → bridge → `score_all` → mmr → writes A1 `connections.json` (`schema_version="a1-1.0"`, frozen `params` incl. rank P + gold K/X + tier, `hash`, per-bridge `ScoredBridge.to_dict()`) and **prints per-bridge evidence** honouring `--limit`. *Satisfies §12.6.*
- `a1-rating --seed S` → matched comparisons + cards → `viz/a1_2afc.html`.
- `a1-verdict --log <dir>` → prints the `A1Verdict` dict (builds GEE long table from the per-rater logs + never-displayed key).
- `a1-feasibility` → thin wrapper over `scripts/a1_feasibility_probe.py` logic.

- [ ] **Step 1: Write CLI subprocess tests** (mirror `run_cli`; **absolute paths** in the temp `config.yaml`): `a1-connections` on a fixture data dir writes payload+hash (exit 0) and prints ≥1 bridge; `--limit 1` prints one; missing embeddings → non-zero exit.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement handlers** near `conn_parser` (main.py:448); A0 subcommands untouched. **Step 4: Wire + run → PASS;** mypy clean; **re-run full `make verify`** → A0 still green. **Step 5: Commit** — `git commit -m "feat(a1): a1-* CLI subcommands (evidence print + --limit)"`.

---

## Task 16: Corpus acquisition + real-data dry run + freeze

**Files:** Create `scripts/a1_acquire_corpus.py`. Produces gitignored `data/` + `viz/a1_2afc.html`. Commits only the pre-registration hash + frozen config.

- [ ] **Step 1: Acquire ≥500–1000 photos** (natural form, **no month-bucketing**, §6) from the owner's Google Drive folder (resolve via the Drive MCP at run time; A0's 196-photo set was a Drive download per project memory). Stage under `input_images/` (gitignored).
- [ ] **Step 2: Embed + extract** — reuse `extract.py`/`extract_clip.py` → `data/embeddings.npy`+index; run `extract-entities` (one-time cloud VLM batch ~$1, owner-consented; cost logged).
- [ ] **Step 3: Bounded canonical-map human review** (§3.6/§12.10 6b) — review/override only PASS-eligible forms (mechanical merge rule); freeze the approved map.
- [ ] **Step 4: `git check-ignore` BEFORE generating artifacts** — `git check-ignore viz/a1_2afc.html data/embeddings.npy data/entities.jsonl input_images/` → all print (non-empty). If any is NOT ignored, STOP and fix `.gitignore`.
- [ ] **Step 5: Real-data dry run** — `python main.py a1-connections ...` → frozen manifests + cards; **commit the pre-registration hash + frozen config** — `git commit -m "spec(a1): pre-registration — frozen config + manifest hash"`. This commit **is** the pre-registration.
- [ ] **Step 6: Corpus diversity floor** — ≥5–6 clusters each ≥3 members (§6); else enlarge (bounded) + re-freeze.

---

## Task 17: Confound verification + model-free guard

**Files:** Create `tests/test_a1_confound.py`, `tests/test_a1_model_free.py`. Modify Makefile + pyproject.

- [ ] **Step 1: Confound tests** (§12.8): same-frozen-manifest hash equality across both arms in one run; **naive arm reads zero entity labels** (never touches the canonical map); hub-dedup on both arms (A0-failure fixture); arm-symmetric `display_label` (length/POS distribution equal by arm).
- [ ] **Step 2: Model-free guard** (`tests/test_a1_model_free.py`) — subprocess imports each scoring module and asserts no torch:

```python
import subprocess, sys
MODELFREE = ["bridge", "surprise", "diversity", "a1_match", "a1_cards",
             "a1_rating", "a1_verdict", "a1_freeze", "a1_types"]
def test_scoring_path_is_model_free():
    code = ("import sys, importlib; "
            + "; ".join(f"importlib.import_module('src.connections.{m}')" for m in MODELFREE)
            + "; assert 'torch' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
```

- [ ] **Step 3: Run → FAIL/adjust.** **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `git commit -m "test(a1): confound guards + model-free import guarantee (incl. a1_rating)"`.

---

# PHASE 4 — Final verification & docs

## Task 18: Final Manual Verification gate (§12.10) — run everything, conclude per spec

> **Do not claim A1 done until every row below has been executed on the dev environment and its pass condition observed.**

**Files:** Update `docs/superpowers/` (A1 build log + verdict), `MEMORY.md` + `memory/img-network-direction.md` (build status), any README touched.

- [ ] **Row 0 — Feasibility pre-gate:** confirm Task 8 recorded a tier selection backed by constructible matched comparisons ≥ tier `N_c` and spread ≥ floor (or a recorded INFEASIBLE decision).
- [ ] **Row 1 — Lint+format:** `ruff check $(GATED) tests && ruff format --check $(GATED) tests` → clean.
- [ ] **Row 2 — Types:** `mypy` (all A1 test files in `[tool.mypy].files`) → no errors.
- [ ] **Row 3 — Full suite:** `PATH="$(pwd)/.venv/bin:$PATH" make verify` → green (A0 8 files + all 19 `tests/test_a1_*.py`).
- [ ] **Row 4 — Deps under pins:** fresh `pip install -r requirements.txt -r requirements-dev.txt` → resolves under `numpy<2`, imports OK (Task 0 test green).
- [ ] **Row 5 — Manual rating-page smoke:** open gitignored `viz/a1_2afc.html` → loads; 3 trial clicks register; reload persists; **console clean**.
- [ ] **Row 5b — Privacy gitignore assertion:** `git check-ignore viz/a1_2afc.html data/<manifests>` → all ignored.
- [ ] **Row 6 — Payload vs spec:** `data/connections_a1.json` → `surprise=(rarity/logN)×(dist/2)` per bridge; `schema_version`, frozen `params` (rank P, gold K/X, tier), `hash` present; card shape == naive.
- [ ] **Row 6b — Canonical-map review:** PASS-eligible forms human-reviewed + frozen before any rated card.
- [ ] **Row 7 — Real-data dry run:** Task 16 produced manifests + cards; **pre-registration hash committed**.
- [ ] **Row 8 — Corpus diversity floor:** ≥5–6 clusters each ≥3 members.
- [ ] **Row 9 — Manual sample read:** genuine cross-context recurring entities, not near-dups/hallucinations.
- [ ] **Row 10 — 100% PASS-bridge audit:** every PASS-driving bridge's tags vs visible content → no hallucinated/wrong-instance tag drives a bridge (§5.6.5).
- [ ] **Row 11 — Anti-degeneracy spot-check:** ≥2 distinct bridges eligible; hub-concentration under ceiling.
- [ ] **Row 12 — Provenance stratification (§8 crit-6):** inspect the provenance breakdown of PASS-driving bridges; confirm the win is **not solely** world-knowledge buckets — else label a VLM-capability result, not a wedge PASS.
- [ ] **Conclude:** write the A1 build verdict to `docs/superpowers/` and update memory — state plainly whether engine + experiment are **built & verified per spec** (all rows green) or which rows failed and why.
- [ ] **Commit** — `git commit -m "docs(a1): final verification gate results + build verdict + memory"`.

**N/A (justified):** §12.2#3 **Embedder** unit test — covered by A0's existing `tests/test_connections_engine.py::test_l2_normalize_unit_rows_and_zero_safe` + `embed_images` determinism in `test_extract_clip` (A1 reuses `engine.l2_normalize`/`embed_images` unchanged). Playwright/cross-browser/responsive/a11y (cut — data-layer leak test + manual smoke suffice). Load/perf/concurrency (batch, ≤1000 photos). Local-VLM path (validated with cloud). Faces (deferred §9). Mixed-effects GLMM-as-code (GEE-by-comparison is the in-scope secondary). **Jeffreys beta-binomial robustness rule** (§5.3) — optional in the spec; intentionally not built (the exact binomial + stat-power pre-flight cover the gate); may be added later as a cheap diagnostic.

---

# REV 3 ADDENDUM — new tasks, deltas, and the HUMAN/OPS track (from the Checker checkpoint)

> These additions close the 3 critical + remaining high/medium Checker findings. **Execution order:** Task 19 (partition) is pure code and belongs in the CODE track but its *data application* is at Task 16; Task 20 extends Tasks 12/13 and is required before any rating is collected. The existing Tasks 8/12/13/16 are amended per the **Deltas** list.

## Task 19 (NEW — C1): Corpus partition — tuning ⟂ rater slice (`a1_split.py`) — model-free

**Files:** Create `src/connections/a1_split.py`, `tests/test_a1_split.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- `partition_corpus(image_ids: list[str], *, seed: int, tuning_frac: float, exclude: set[str] = frozenset()) -> tuple[list[str], list[str]]` → `(tuning_ids, rater_ids)`, deterministic under `seed`, provably disjoint; `exclude` (the A0-seen 196 `image_id`s) is removed from the **rater** slice (quarantine, Checker H7) and may seed the tuning slice.
- `assert_disjoint(tuning_ids, rater_ids) -> None` (raises if the sets intersect).
- `gold_eligible_bridges(tuning_ids, all_bridges) -> list[Bridge]` → bridges whose `image_ids ⊆ tuning_ids` (so gold pairs are tuning-slice-only, §5.5).

- [ ] **Step 1: Failing tests** — deterministic split under seed; `tuning ∩ rater == ∅`; `exclude` ids never appear in `rater_ids`; `gold_eligible_bridges` returns only tuning-contained bridges; re-running with the same seed reproduces the partition. **Step 2: Run → FAIL. Step 3: Implement** (seeded `random.Random(seed)` shuffle + slice; pure). **Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `feat(a1): corpus tuning⟂rater partition + disjointness`.

## Task 20 (NEW — C2): Multi-rater collection + ingest + majority-collapse (extends `a1_rating.py`) — model-free

**Files:** Modify `src/connections/a1_rating.py` (+ the Task 12 instrument). Create `tests/test_a1_multirater.py`. Modify Makefile + pyproject.

**Interfaces — Produces:**
- The 2AFC instrument (Task 12) exports a **per-rater** log keyed to a `rater_id` (one file per rater), with **forced binary choice**, the **per-real-trial manipulation question** ("which card was the engine?"), and **`localStorage` reload-persistence** (Checker H6 — A0's grid has none).
- `load_rater_logs(dir: Path) -> dict[str, list[dict]]` → `{rater_id: [rating rows]}` (one file per rater).
- `collapse_to_majority(logs_by_rater: dict[str, list[dict]], *, never_displayed_key) -> tuple[int, int]` → `(engine_majority_wins, n_c)` over **real** comparisons, majority vote across the **odd** rater set (no ties), dropping attention-floor-failing raters (§5.5). This is the producer of the PRIMARY binomial's input — the most load-bearing aggregation in the experiment.

- [ ] **Step 1: Failing tests** — `collapse_to_majority` over 3 fixture raters → correct `engine_majority_wins`/`n_c` (gold excluded, ties impossible at odd R); a rater below the gold attention floor is dropped; `load_rater_logs` reads one-file-per-rater; the rendered instrument HTML contains the persistence hook + the second (manipulation) question and still passes the §12.7 leak invariants (no `arm/score/engine` substrings). **Step 2: Run → FAIL. Step 3: Implement. Step 4: Wire + run → PASS;** mypy clean. **Step 5: Commit** — `feat(a1): multi-rater per-rater logs + majority-vote collapse + persistent 2AFC`.

## Deltas to existing tasks (Rev 3)

- **Task 6 (surprise) / Task 16:** add a `captured_at` **coverage check** on the rater corpus (Checker low) — if coverage is low, record whether `recency` stays a match covariate or falls back to file-mtime, frozen in config. (A0 had 100% coverage; a heterogeneous Drive pull may not.)
- **Task 8 (feasibility):** make **noise %** (HDBSCAN `-1` fraction) a **first-class probe output**; treat `>30%` noise as a feasibility signal, not just cluster-count ≥5–6 (Checker medium — the real 196 set drops 38% to noise under `leaf`). Also print the provenance breakdown. **The 196-photo run is a cheap GO/NO-GO smoke only; the binding tier decision is re-made on the real corpus (Task 16) before freeze (Checker H4).**
- **Task 12 (instrument):** superseded-in-part by **Task 20** — the instrument is forced-choice + manipulation-question + `localStorage`-persistent + per-rater export, **not** a mirror of A0's single-rater grid.
- **Task 13 (verdict):** **guard GEE against NaN / non-convergence** (perfectly-separated tables return `NaN`; realistic ones emit `IterationLimitWarning`) — report `gee_intercept/gee_p = None` with a "non-converged/separable" note, never let it block or contradict the binomial; build the GEE fixture with realistic per-rater noise (not perfect separation). Consume `collapse_to_majority`'s output for `engine_majority_wins`.
- **Task 16 (corpus):** (a) run **`python main.py preflight`** before embedding and decide HEIC handling up front (add `pillow-heif` + `.heic/.heif`, or accept + **record** the drop) — iPhone/Drive photos are commonly HEIC and A0's preflight hard-errors on them (Checker medium); (b) apply **Task 19's partition** (carve tuning ⟂ rater, quarantine A0-seen ids); (c) **re-count constructible matched comparisons AFTER the human canonical review** and before freezing the tier — if it drops below the probe-selected tier, re-select the tier *downward from the reviewed count* or enlarge the corpus; **never re-tune thresholds** (Checker H5).

## HUMAN/OPS track (parallel to the CODE track — owner: the human; gates Task 8 / rating)

> The gate's true critical path runs through these, not the code. The central node tracks them; they must clear before the points noted.

1. **VLM provisioning + consent (H2) — gates Task 8.** Provision the chosen backend's API key (Anthropic `claude-haiku-4-5-20251001` or Gemini 2.5 Flash), install + pin the SDK under `numpy<2`, and **confirm a no-train / zero-retention tier** before any personal photo egresses. Run a 1-image auth smoke before the $0.20 feasibility batch so the fork fails fast on a missing key. (Env scan: no `ANTHROPIC_API_KEY`/`GEMINI_API_KEY`; only `ANTHROPIC_BASE_URL` set — confirm what that endpoint's retention policy is.)
2. **Rater recruitment (H3) — gates rating, start NOW in parallel.** Identify 4–5 candidate raters (≥1 non-photographer, owner excluded), draft the blinding brief + gold/attention instructions, estimate per-rater time at the selected `N_c` (~63+ forced choices + manipulation questions), confirm availability. "Recruitment complete" must clear before the rater corpus is frozen. A 2-rater run is a non-gating pilot, never a PASS.
3. **Corpus acquisition + A0 quarantine (H7/H4) — gates Task 16.** Acquire ≥500–1000 photos from the Drive folder in **natural form (no month-bucketing)**; validate Drive reachability + rough count first; quarantine the A0-seen 196 ids from the rater slice. Decide whether the binding feasibility/tier decision waits for this corpus (recommended) or uses the 196 smoke.
4. **Scope/time realism:** the post-Task-8 half is dominated by human/ops work (recruitment, paid batch, canonical review, multi-rater collection, the 12-row manual gate). Confirm the **week-2 novelty pass is NOT collected for the gate** (compute from a single artifact or drop) to keep a 1-week serial dependency off the critical path.

---

## Appendix — Self-learning loop = Gate-B+ FUTURE phase (decoupled; NOT built here)

Per the user's decision, the self-learning loop is **explicitly deferred** and kept **cleanly decoupled** from A1 so it never contaminates A1's frozen pre-registration.

- **Why it cannot live inside A1:** A1's validity requires the engine config to **freeze before any rating** (§12.4) and **forbids** re-tuning to results (§5.4). A loop that adapts scoring from rater feedback is the structural opposite of pre-registration.
- **When to design it:** only **after** a genuine, significant wedge **PASS** at the powered `N_c` unlocks **Gate B**.
- **What it would be (to brainstorm later):** a feedback loop where confirmed-surprising 2AFC choices (and in-product engagement) update per-user entity-rarity priors / cluster-distance weighting / canonical-merge decisions over iterations — each cycle with its **own** held-out evaluation slice and pre-registration, so learning is measured, not assumed.
- **Next action for it:** when Gate B opens, run `superpowers:brainstorming` on "self-learning connection loop" as a *new* spec referencing this appendix. Do **not** add learning hooks to the A1 modules above.

---

## Self-Review checklist (run before execution)

1. **Spec coverage:** §3.2 surprise → T6; §3.3 floors+PASS-eligibility → T5 (detection) + T6 (eligibility percentile rule); §3.4 MMR (full entity-overlap) → T9; §3.5 identity → T4; §3.6 canonicalizer + bounded review → T4/T16; §3.8 spread → T7/T8; §4 pipeline → T2–T13; §5.1a schema → T1/T11; §5.2 blinding + manipulation check + re-blind → T12; §5.3 binomial+GEE+diagnostics → T13; §5.4 tiers → T8/T10; §5.5 gold (tuning-slice) → T11; §5.6 confound → T17; §5.7 novelty-decay → **T13 (built + tested, not conditional)**; §6 corpus → T16; §6.1 feasibility → T8; §7 provenance stratification → T4 (`classify_provenance`) + T13 (breakdown/flag) + T18 Row 12; §8 six PASS criteria incl. **crit-6 world-knowledge** → T13 verdict + T18; §12.1–§12.9 verification → each task's tests; §12.10 → T18.
2. **Placeholder scan:** the only `...` are small fixture bodies in T7/T9/T11/T12/T13 — each has its exact assertions stated in prose; the implementer fills hand-built numeric fixtures. All shared types (`MatchedPair`, `ScoredBridge.provenance`, `Card.display_label`, `A1Verdict` diagnostics, `FrozenConfig`) and all producers (`build_naive_groups`, `build_gee_long_table`, `compute_novelty`, `classify_provenance`, manipulation-check) are now defined.
3. **Type consistency:** every shape is defined once in T1 and consumed unchanged; `ScoredBridge.to_dict()` key set is locked in T1's test and is the exact CLI payload contract (T15); `anonymized_card_id`/`thumbnail_paths` match A0's `rating.py`.

---
*Loop log:*
- *Rev 3 (2026-06-20) — adversarial Checker panel (resource / logical-flaw / blind-spot lenses; central-node integration): verdict PROCEED-WITH-CHANGES. Dep stack empirically verified under numpy<2. Added Task 19 (tuning⟂rater partition — closes the C1 forking-paths void), Task 20 (multi-rater collection + majority-collapse — the missing PRIMARY-stat input), `click`/`pandas` pins + clean-venv check (H1), corpus-partition + embed-once Global Constraints, and Deltas (noise% feasibility output, GEE-NaN guard, HEIC preflight, post-review N_c recount, captured_at coverage). Documented the HUMAN/OPS track (VLM provisioning+consent, recruitment, corpus+A0 quarantine) as the gate's true critical path.*
- *Rev 1 (2026-06-20) — authored from the converged spec, grounded in recon of A0 seams.*
- *Rev 2 (2026-06-20) — adversarial maker-checker review (5 critics): applied 14 must-fix + meaningful should-fix. Built the previously-missing §8 crit-6 provenance stratification, §3.3 2-cluster percentile PASS-eligibility, §5.7 novelty-decay, GEE long-table producer, §5.2 manipulation-check + re-blind script, `build_naive_groups`, `MatchedPair`, `display_label` wiring, diagnostic stats (Wilson/Cohen's h/Fleiss κ), gold tuning-slice construction. Fixed: leak-test bare `"arm"`, model-free guard now covers `a1_rating`, determinism path includes matching, `_v` base uses a legitimate tier, Embedder test resolved as N/A (A0 coverage), Task 18 gains Row 0 + Row 12, gate-wiring instruction de-duplicated.*
