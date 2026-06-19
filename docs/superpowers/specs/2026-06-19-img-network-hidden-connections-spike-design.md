# Hidden-Connections Validation Spike — Design Spec

- **Date:** 2026-06-19
- **Status:** CONVERGED (stopped by significance rule after Loop 4). Plan-ready. Remaining items are
  implementation-time precision, not direction-changing — deferred to writing-plans / TDD, not front-loaded.
- **Project:** `img_network` (personal image knowledge-graph)
- **Review:** manager-orchestrated maker-checker; Loop 1 = 6 checkers / 57 findings → 19 consolidated recommendations (see §12 Decision Log, §14 Review Log)

---

## 1. Context

The project began as an "image knowledge-graph MVP" (CLIP + YOLO + NetworkX + pyvis). A
verified 65-agent evaluation found a **solid data layer** with mostly low/medium issues —
nothing forces a rewrite. The owner then questioned the core idea, flow, architecture, and
tech stack. Brainstorming resolved direction:

- **Goal:** start as a *personal photo tool*, with the belief there's a *real product*
  later — "needs a wedge and validation."
- **Wedge:** **"see hidden connections"** — surface themes, clusters, and cross-context
  relationships across the library you'd never find by scrolling. This is the one value
  prop that genuinely *requires* a graph rather than a grid; validating it validates the idea.
- **Direction:** **Option A** — reuse the data layer, build a thin hidden-connections
  intelligence + exploration layer, **validate cheaply before investing more.**
- **Validation data:** the owner's real photos, **≤ ~500 images**, with a **minimum-N /
  diversity floor**: ≥ ~250 images spanning multiple time periods/contexts. Below the floor,
  or for a very homogeneous set, a negative result is **"inconclusive," not "kill."**

### Competitive reality (why "connections", not "search")
Google/Apple Photos already give free semantic search, face grouping, auto-albums. immich
(104k★) / photoprism (40k★) already do self-hosted private photo management with CLIP search.
"Search/organize privately" is solved and crowded. The white space none occupy is treating
the library as a **connected graph**. **Note (logical):** the graph-vs-grid superiority is
first genuinely tested in Gate B (exploration), not Gate A (substance-as-list); §11 adds an
early cheap static-graph sanity image to probe the hairball risk sooner.

### The risk this spike exists to expose
"Hidden connections" graph-viz has a notorious failure mode: the **hairball** — impressive
once, useless after. The thesis depends on **repeat** value. The whole spike targets this.

### External skills & OSS inspiration consulted (audit trail)
- **Matt Pocock engineering skills** (github.com/mattpocock/skills): applied `codebase-design` (deep-module
  vocabulary — interface/seam/depth/leverage/locality) and `improve-codebase-architecture` (deepening lens)
  to the evaluation and to shaping the model-free `connections` seam (§5.1). `domain-modeling`, `tdd`,
  `diagnosing-bugs` reviewed; not separately applied.
- **Wider OSS search (core-idea inspiration):** immich (104k★) & photoprism (40k★) — private photo management
  *with* CLIP search (competitive framing); jina clip-as-service (13k★) + rom1504/clip-retrieval (2.8k★) — the
  embed+KNN core; towhee (3.4k★) — image-embedding pipelines; datachain (2.8k★) — typed/versioned datasets over
  unstructured data. **Borrowed:** vector-index (faiss/hnswlib) pattern deferred to scale (§6); datachain's
  versioned-dataset discipline informs the resume/atomicity stance (§9). **Not found elsewhere — our
  differentiator:** an explicit object/scene **co-occurrence + bridge graph** (the "hidden connections" wedge);
  none of the above build that.

---

## 2. Goal of the spike

Answer, on the owner's real ~500 photos:

> **Does a hidden-connections view surface something genuinely valuable to come back for,
> AND does exploring it feel good?**

This is a **validation** spike, not a product build. Deliverable = a **verdict** (+ the
reusable, verified `connections` engine if the verdict is positive). **Effort tripwire:**
~half a day (pre-committed; MPS-accelerated extraction); if exceeded before a verdict, stop
and reassess rather than polish. **Blocking-verification triage** (to trust an A0 verdict within
budget): only **L1-bridge + L3-determinism + L6-CLI + L8-blinding** are blocking; golden-snapshot,
property-based, contract, mutation, and the {3,5,8} sweep are **harden-only-if-positive** (post-tripwire).

---

## 3. Success criteria (the validation contract)

Fixed **now**, before building, so the kill decision stays honest.

### 3.1 What counts as a "hidden connection"

| Tier | Example | Counts? |
|---|---|---|
| **Obvious** | Burst shots, same album, same day, near-duplicates | ❌ No |
| **Hidden & valuable** | A recurring subject across different folders (+ months, if timestamps available); an auto-found theme you never labeled; a *bridge* linking two parts of the library thought unrelated | ✅ Yes |
| **Wrong / noise** | Coincidental or meaningless links | ❌ **Counts against** (now load-bearing — see 3.3) |

A connection rated "wrong" **solely because of a bad text label** is a *labeling defect*, not
a substance failure → routes to **tune-once**, never KILL (labels are decoupled — see §5.2).
Under the blinded rating (§3.2) labels are **stripped**, so this carve-out applies only to any
post-reveal review.

### 3.2 Blinded, control-anchored rating (debiased)
The maker rating their own labeled engine output is unfalsifiable self-grading. Instead:

- **Three arms**, **equal-N** (15 engine + 15 naive + 15 random = **45 shuffled cards**; thresholds are
  pre-registered for N=15 and are **never rescaled** — see the INCONCLUSIVE rule), interleaved & shuffled,
  **thumbnail-only** (label/rationale/score/type/id/metrics stripped; anonymized single-namespace ids — a
  seeded permutation, no per-arm structure; shuffle seed persisted in the rating-log header):
  1. **Engine** — real `connections` output.
  2. **Naive baseline** — the top-15 `build_graph.build_similarity_edges` pairs after the same §5.4
     suppression, each presented as a **2-member card** (no HDBSCAN, no surprise×coherence ranking).
     "Distinct" = distinct unordered image-pair.
  3. **Random control** — cross-folder member-sets sampled to **match the engine cards' member-count
     distribution one-for-one**.
  - **Down-match → INCONCLUSIVE:** if the naive arm yields **< 10 distinct** cards, declare Gate A
    **inconclusive** (do NOT rescale the N=15 thresholds, which are pre-registered).
- Owner rates each card *obvious / valuable / wrong* and locks ratings **before** arm labels
  are revealed. A rating-log CSV (`anonymized_card_id, arm, rating, timestamp`) is committed.
- **Tune-once** re-rates on a re-shuffled/re-blinded set under a **new persisted seed** (recorded in
  the rating-log header) so the delta is attributable to params, not card order.

### 3.3 Gate A — Substance verdict (cheap; built now)
Rate **exactly the top 15** engine cards (if fewer than 15 exist, thresholds are **not** rescaled — apply the §3.2 INCONCLUSIVE rule), plus the
interleaved control/baseline cards. **Distinctness:** near-variant connections of one theme
count once. Verdict:

- **KILL** if `< 2` distinct valuable, **or** the engine arm does **not** beat the random control
  by the pre-registered margin (**engine valuable-count ≥ random + 2**, CONFIRMED §13.1),
  **or** does not exceed the naive baseline (**engine valuable-count > naive**) → no feel can save garbage.
- **TUNE-ONCE** if `2` valuable, or `> 5` wrong of 15, or borderline-vs-control → recalibrate
  once, re-rate.
- **PASS** iff `≥ 3` DISTINCT valuable **AND** `≤ 5` wrong of 15 **AND** beats control+baseline (margins above, §13.1).

### 3.4 Gate B — Feel verdict (only if Gate A passes; Claude design — §7)
Owner judges whether exploration is **good, smooth, intuitive** — on the *connection→drill-down
concept*, not the throwaway prototype's polish. Judged with engine **and** blinded-baseline
connections in the identical UI, so "feel" measures UX, not pre-endorsed content. Gated behind
the Playwright-MCP pre-condition (§8 layer 9). **"would-reopen"** (*"would you open this again next
week?"*) is judged **here at Gate B**, after real exploration — **not** at the blinded, non-interactive
Gate A (where it would be too noisy to gate on; it may be recorded there as a non-gating note).

### 3.5 Overall verdict — TWO independent results (not a hard AND) — **CONFIRMED (Q3)**
Report Gate A and Gate B separately with a decision matrix:

| Gate A (substance) | Gate B (feel) | Decision |
|---|---|---|
| Pass | Pass | **Invest** — harden data layer, expand scope, think product |
| Pass | Fail | **Wedge real, iterate UX** (NOT kill) |
| Fail | — | **KILL** regardless of feel |

A hard AND was **not** chosen. **Scope of an n=1 positive (CONFIRMED):** authorizes continued
*personal-tool* work only; a *product* claim requires external raters.

---

## 4. Scope

### 4.1 Data the engine actually has (verified against code) — **CONFIRMED (Q1: pre-flight → EXIF + folder fallback)**
The reused `metadata.jsonl` rows (`extract.py:260-269`) contain: `schema_version, image_id,
filename, relative_path, width, height, clip_embedding_idx, objects`. There is **NO capture
timestamp**, and `src/` does **zero EXIF reads**. Therefore time-based connections
("across N months") and same-day/burst suppression have **no data source as-is**.

**Chosen (Q1 = "mixed → pre-flight first"):** Step 0, run the §9 pre-flight to count files by
extension and report how many carry EXIF `DateTimeOriginal`. Then **add EXIF**: a ~15-line
`Image.getexif` read with filesystem-mtime fallback, persist `captured_at`. The engine treats
missing `captured_at` **gracefully** (screenshots/exports have none) — those connections rank
on **folder separation only**, so `surprise` degrades cleanly per-file rather than globally.
HEIC support (`pillow-heif`) is added **only if** the pre-flight shows a material HEIC fraction;
otherwise HEIC is scoped out with a logged count.

### 4.2 Reuse (existing data layer — do not rebuild)
`src/ingest.py`, `src/extract*.py` (CLIP + YOLO), `embeddings.npy`/`metadata.jsonl`,
`src/state.py`, `src/schemas.py`, `src/io_utils.py`, **and `src/build_graph.py`** — the engine
**calls** `build_similarity_edges()` (`build_graph.py:43`) and `build_cooccur_edges()`
(`build_graph.py:89`, both pure, config-tuned) instead of reimplementing cosine-kNN /
co-occurrence. The genuinely-new code shrinks to **normalize + cluster + label + suppress + rank**.

### 4.3 Build now (Gate A) & non-goals
Build: the `connections` engine (§5) + a static-HTML **rating instrument** (§5.4).
**Non-goals:** the other ~47 evaluation findings; the production frontend / graph-rendering
stack; vector index (faiss/hnswlib); graph DB (Neo4j); multi-user/auth/deploy; `object_cooccurrence`
as a v1 connection type (dropped — see §5.3).

### 4.4 Privacy boundary
All embedding/clustering/labeling is **fully local** (CLIP text-probe uses the local model;
no network egress). For the Gate B Claude-design handoff, prefer a **non-sensitive sample
subset or blurred thumbnails** over real personal faces/homes/locations (§7).

---

## 5. Architecture & data flow

```
 [ WE BUILD NOW — Gate A ]                         [ CLAUDE DESIGN — Gate B, later ]
 reuse data layer (incl. build_graph primitives)   exploration UI / UX
   photos → extract (CLIP emb; YOLO objects A1-only)  LLD + interactive prototype
        │   + pre-flight → EXIF captured_at (§4.1)    (design-an-interface / prototype /
        ▼   + thumbnail generation (§9)               ui-ux-pro-max)  ── Playwright E2E gate
 connections engine ── connections.json ──►  judged for feel (good/smooth/intuitive)
   (embeddings, metadata) → list[Connection]
        │
        ▼
 blinded 3-arm rating instrument → owner rating pass (substance, §3.2–3.3)
```

### 5.1 The `connections` engine (the new deep module)
Clean, **model-free** interface — the deliberate fix for the evaluation's biggest lesson
(the untestable 260-line `extract` monolith):

```
build_connections(embeddings: ndarray[N,512],
                  metadata: list[MetaRecord],
                  params: ConnectionParams) -> list[Connection]
```

Takes embeddings + metadata (not images) → **testable with synthetic embeddings, no GPU/model
download** (§8). `MetaRecord` is a `TypedDict`/dataclass so the `list[dict]` surface is type-checkable.
**Alignment invariant:** the CLI pre-assembles **parallel arrays** so `embeddings[i]` is the vector
for `metadata[i]` (resolving `embedding_index.json` exactly as `build_graph.py:176-184` does);
`build_connections` does **not** consult `clip_embedding_idx`. §8 L2/L6 assert against this.

**Phase 0 — normalize (REQUIRED; reduce optional):** L2-normalize embeddings **inside**
`build_connections` (verified: `embeddings.npy` is stored *unnormalized* float32; normalization
only happens in `build_graph._normalize_rows`). **Default:** cluster **unit-norm vectors with cosine**
(no extra dependency, deterministic). UMAP dim-reduction (~10–50 dims, cosine) is a
**pre-committed-or-ruled-out lever** (like ViT-L/14); if used, pin it in §9 and flag its numba/llvmlite
build + determinism risk. Raw 512-d Euclidean clustering is magnitude-dominated and curse-of-dimensionality-prone.

**Phase 1 — cluster (A1):** density clustering with `min_cluster_size = max(3, round(0.01·N))`
(not hardcoded 5). **Degenerate-case path:** if 0 clusters, noise-fraction > 85%, or one cluster
holds > **50%** of images → **ENGINE/param failure → tune-once, NOT thesis KILL** (returns a
`degenerate` status flag, never raises); and
`recurring_object`/`bridge` detectors run **independently of clustering** so the card view is
never empty. §11 reports cluster count + noise-fraction at `min_cluster_size ∈ {3,5,8}`.

**A0 scope note (binds the plan):** clustering, the `degenerate` flag, and the "never-empty" guarantee
bind at **A1**. At **A0 (bridge-only)** there is no clustering and no fallback type yet, so an empty
bridge set yields a distinct **`no_bridges`** status (a tune-once signal — e.g. lower `T_low`), NOT
`degenerate`. Accordingly the §8.1 **L1-degenerate** test is an **A1** test (deferred); A0's blocking
test is **L1-bridge**.

### 5.2 Label (decoupled from the verdict)
Auto-label clusters from representative images + dominant YOLO classes (note: YOLOv8n's 80 COCO
classes are out-of-distribution for much personal content — food, documents, screenshots,
landscapes) and/or per-cluster CLIP text-probe against a **named candidate vocabulary** (~50–100 personal-photo
theme terms — travel, food, documents, screenshots, pets, landscapes… — hardcoded in `connections_label.py`). The rating UI shows **member thumbnails prominently**; the
text label is a **secondary hint only**, so a connection is rate-able by members alone (§3.1 guard).

### 5.3 Connection types — sequenced A0 → A1
| Type | Meaning | Phase |
|---|---|---|
| `bridge` | Two images/sub-clusters with high CLIP similarity but different context — the "didn't realize these related" moment (the purest wedge) | **A0** |
| `theme_cluster` | A cluster forming an unlabeled theme | A1 |
| `recurring_object` | Same YOLO class recurring across different folders (+ time if available) | A1 |
| ~~`object_cooccurrence`~~ | **Dropped from v1** (weak signal at this scale) | — |

**A0 (bridge-only)** is built and rated first; **KILL if even the purest signal fails.** A1
adds the rest only if A0 survives.

### 5.4 Phases 4–5: suppression & ranking (operationalized)
- **`folder` key:** `PurePosixPath(relative_path).parent.as_posix()` (full relative dir; root-level
  files → sentinel `"."`). Drives `n_distinct_folders`, the cross-folder arms, and same-folder suppression.
- **Near-duplicate (phase 4):** **CLIP cosine ≥ 0.97 within the same folder and a ±1-day window**
  (the perceptual-hash leg is **dropped for the spike** — the cosine leg uses data already on hand;
  `state.py:38` sha256 only catches byte-identical, insufficient). Suppress near-dup / same-day / same-folder pairs.
- **`coherence(C)`** = mean pairwise cosine among members (on L2-normalized embeddings),
  normalized to [0,1].
- **`surprise(C)`** = **normalized folder-entropy** of members' `folder` keys, scaled to [0,1]. If any
  member has `captured_at`, combine with **normalized time-entropy** (month buckets) as the **mean** of
  the two; **folder-only** when no member has a date. (Single pinned formula — no per-impl choice.)
- **Bridge candidate band:** a cross-folder pair is a `bridge` candidate when **cosine ∈ [0.55, 0.97)**
  (`T_low = 0.55` is a **tune-once calibration knob**, like the score operator; ≥ 0.97 is near-dup,
  suppressed). The §8.1 L1 bridge test targets this band.
- **`score`** = `coherence × surprise` (product → must be **both** tight **and** spread);
  exact operator (product vs z-scored weighted sum) is a **calibration knob** (tune-once).
- **Proxy gap (documented):** engine "surprise" = novelty-vs-folders; human "surprising" =
  novelty-vs-memory. The calibration pass aligns them.

### 5.5 Data contract — `connections.json` (the handoff seam)
Defined as dataclasses (`Connection` + `Evidence` + `Metrics`, mirroring `schemas.py`
`SCHEMA_VERSION`), with `to_dict()`. `score = coherence × surprise` (0.71 × 0.9 = 0.64).
**`thumbnail_paths` is added in Phase A-data** (when thumbnails are generated, §9); the **A0**
`connections.json` omits it and the rating cards derive `viz/thumbs/<id>.jpg` by convention.
`captured_at_span_days` lives **under `evidence.metrics`** (it is `null` when no member has a date).

```jsonc
{
  "schema_version": "1.0",
  "generated_at": "<iso>",
  "status": "ok",
  "params": { "seed": 7, "top_k": 15, "bridge_low": 0.55, "near_dup": 0.97 },
  "connections": [
    {
      "id": "conn_0001", "type": "bridge",
      "label": "(secondary hint)", "member_image_ids": ["img_a","img_b"],
      "representative_image_ids": ["img_a","img_b"],
      "score": 0.64,
      "evidence": { "rationale": "...",
        "metrics": { "coherence": 0.71, "surprise": 0.9, "n_folders": 3, "captured_at_span_days": 92 } }
    }
  ]
}
```
(Phase A-data adds `thumbnail_paths` per connection alongside the generated thumbnails.)

### 5.6 Gate A renderer = rating instrument, not interaction prototype
Deliberately plain: blinded thumbnails in a neutral grid + at most a plain anchor to a
per-connection image grid. **No** JS interaction design or styling — that is Gate B's job.
Prevents judging *feel* during the *substance* pass.

---

## 6. Tech stack decisions

Principle: decide at the **last responsible moment**.

| Layer | Decision |
|---|---|
| Language | **Keep** Python |
| Embeddings | **Keep** CLIP ViT-B/32 (must L2-normalize before clustering). ViT-L/14 via `open_clip` is a pre-committed *or* ruled-out lever, not silently "later" |
| Objects | **Keep but demote** YOLOv8n; **defer the YOLO pass entirely for the A0 bridge-only run** (full CPU pass, not free) |
| Graph | **Keep** NetworkX (in-memory); reuse `build_graph` primitives. No graph DB |
| Clustering | **Default: scikit-learn** (Agglomerative/DBSCAN — pure wheels, already pulled by ultralytics' scipy/sklearn). **HDBSCAN = optional upgrade** (Cython build-from-source risk on Apple Silicon). Always after L2-norm (dim-reduction optional per §5.1) |
| Similarity | brute-force cosine (numpy) via reused primitives. faiss/hnswlib deferred to scale |
| Device | **Add an `mps` branch** to BOTH `_resolve_device()` copies (`extract.py:31`, `search.py:13`; order cuda → mps → cpu), or extract one shared helper — CONFIRMED (Q4) |
| Spike UI | Static throwaway HTML (rating instrument) |
| Production frontend | **Deferred** to Gate B / Claude design |

---

## 7. Claude design handoff (Gate B)

- **When:** only after Gate A passes.
- **Handed over:** `connections.json` + **sanitized/blurred** sample thumbnails (privacy, §4.4)
  + the validated card→drill-down concept.
- **Tools:** `design-an-interface`, `prototype`, `ui-ux-pro-max` (optionally Figma/DesignSync).
- **Pre-condition before the owner judges feel:** the Playwright-MCP E2E gate (§8 layer 9) must
  be green (zero console errors/warnings, thumbnails load, core flows work, basic a11y).
- **Decided then:** frontend framework + graph-rendering library (Cytoscape.js / react-force-graph
  / sigma.js), visual language, interaction model.

---

## 8. Verification (first-class — the spike's verdict must be trustworthy)

Because the deliverable is a **decision**, engine correctness *and* rating honesty are equally
load-bearing. Layers 1–7 are the **Gate-A automated/static gate** (model-free engine, verified
entirely with synthetic embeddings — no GPU); layer 8 debiases the human rating; layer 9 is the
**Gate-B frontend gate**; layer 10 is the single `verify` entrypoint. Fixtures live under
`tests/fixtures` + `tests/golden` (NOT `data/`, which is gitignored). **Pin** `pytest`,
`hypothesis`, `ruff`, `mypy` (none currently in `requirements.txt`); resolve `numpy<2` in a
fresh env first (§9). The repo already uses stdlib `unittest` with synthetic numpy fixtures, so
this extends an existing bar.

| # | Layer | Gate | What / How / Tools |
|---|---|---|---|
| 1 | **Unit (synthetic embeddings)** | Gate A (blocking) | Each type/phase asserted on hand-built embeddings: `theme_cluster` recovers K planted blobs (noise → label −1); `bridge` surfaces an engineered cross-cluster high-cosine pair; `recurring_object` detects a planted class across folders/days with exact metrics; suppression removes planted near-dup/same-day pairs (negative assertion) while a genuine cross-context pair survives (over-suppression guard); ranking yields an exact permutation. `make_blobs(seed)`; assert via `adjusted_rand_score ≥ 0.95`; every test ≥1 positive **and** ≥1 negative assertion; a mutation sanity-check (flip comparator / disable suppression → suite goes red) proves teeth. |
| 2 | **Property-based** | Gate A (blocking) | Invariants: every member/representative id exists in input; representatives ⊆ members; score ∈ [0,1]; ≥2 members; len ≤ top_k; input row-order permutation doesn't change the connection SET; suppression idempotent. Hypothesis, fixed seed (derandomized in CI). |
| 3 | **Determinism (blocking) + golden snapshot (harden-only-if-positive, §2/Decision 25)** | Gate A | Two runs on identical input → byte-identical lists. Committed `tests/golden/connections.golden.json` matches after normalization (strip `generated_at`, round floats 4dp, canonicalize keys — `io_utils.atomic_write_json` uses `sort_keys=False`). Single `seed` threaded through clusterer/UMAP/`RandomState`; total-order sort `(-score, id)`. `UPDATE_GOLDENS=1` refresh with human-reviewed-diff policy. |
| 4 | **Contract / schema** | Gate A handoff (blocking) | Every connection conforms to `schema_version 1.0`: required fields/types, `score ∈ [0,1]`, representatives ⊆ members. A `validate` path for `connections.json` analogous to `main.command_validate`. Dataclasses or `jsonschema`. |
| 5 | **Static analysis / lint / types** | Gate A (blocking) | `pyproject.toml`: `ruff` (lint + isort), `ruff format --check` (or black), `mypy --strict`/pyright scoped to `src/connections*` + tests. `TypedDict`/dataclass for the metadata record so `list[dict]` is checkable. (Repo is fully annotated but has zero lint/type config.) |
| 6 | **CLI-first** | Gate A — before any HTML/frontend (blocking) | `python main.py connections [--top-k N] [--seed S] [--out connections.json]` built + verified **before** the HTML renderer and **before** any Gate B frontend (new argparse subparser mirroring `main.py:280+`). `tests/test_connections_cli.py`: exit 0 on fixture, exit ≠0 on missing `embeddings.npy`, valid JSON written, `--help` works. HTML consumes this file, never engine internals. |
| 7 | **Smoke (fast model-free + optional slow)** | Gate A fast=blocking; full=manual | (1) FAST: model-free engine smoke on ~30 synthetic records → non-empty valid `connections.json` in <1s with **no torch import**. (2) OPTIONAL: end-to-end extraction smoke on 3–5 tiny committed images (env-gated, skipped by default). Plus a pre-flight that logs scanned-vs-on-disk count by extension and **fails loudly** if many files are unrecognized (catches the silent HEIC drop at `state.py:52`). |
| 8 | **Baseline/control (debias the human verdict)** | Gate A substance verdict (blocking the verdict) | The blinded 3-arm rating of §3.2–3.3 (engine vs naive-similarity vs random), thumbnail-only, control-relative pass rule, committed CSV log; Gate-0 raw-signal eyeball (top ~30 cross-folder cosine pairs) **before** the engine is even built. Reuse `build_graph.build_similarity_edges` for the naive arm. |
| 9 | **Frontend E2E (Playwright-MCP)** | Gate B pre-condition | Before the owner judges feel: assert **zero NON-allowlisted console errors/warnings** (small allowlist: dev-mode notices, favicon/source-map 404s, third-party deprecations) via `browser_console_messages`; zero failed thumbnail requests (`browser_network_requests`); core flows via `browser_snapshot`/`browser_click` (render cards, click card, open drill-down, navigate a bridge); a11y via accessibility-tree snapshot (focusable cards, alt text) + `browser_press_key` (Tab→card, Enter/Space→activate) then assert focus moved and the drill-down opened. A defect-laden prototype fails here before contaminating "feel." Tools: `mcp__playwright__*`. |
| 10 | **Single `verify` entrypoint** | Gate A & Gate B | `make verify` runs fail-fast: ruff check → format check → mypy → full unit+property+golden+contract+CLI suite → fast model-free smoke. `make verify-frontend` runs Playwright E2E. "Engine done" ≡ `verify` green; "Gate B passes" ≡ `verify-frontend` green + owner thumbs-up. Runs on a clean clone with no real photos. |

### 8.1 Explicit required test cases (pinned in Loops 2–3)
- **L1 bridge band (BLOCKING — the A0 test named in §2, §5.4, Decision 25):** a planted cross-folder pair with cosine ∈ [0.55, 0.97) is surfaced as a `bridge` candidate; a ≥ 0.97 pair is suppressed as near-dup; a < 0.55 pair is not surfaced (positive + negative assertions).
- **L1 degenerate path:** on an all-noise / one-giant-cluster `make_blobs` fixture, `build_connections` returns the `degenerate` flag (does **not** raise, does **not** KILL) **and** still emits ≥1 non-empty `bridge`/`recurring_object` card (cluster-independent "never empty"); a healthy fixture does **not** raise the flag (positive+negative pair).
- **L1 EXIF-missing degradation:** on a fixture mixing records with/without `captured_at`, date-less members still get a finite **folder-only** surprise (no NaN/0-collapse) and are ranked; adding/removing a timestamp on ONE member does not change another member's surprise (proves per-file, not global).
- **L3 golden input:** the golden is produced by `build_connections` over a **committed synthetic fixture** (`tests/fixtures/golden_input/embeddings.npy` + `metadata.jsonl` from `make_blobs(seed)`), never over `data/` or the §11 step-1 cached real embeddings; `UPDATE_GOLDENS=1` regenerates from only that fixture (keeps L10 "clean clone" true).
- **L7 pre-flight fails loudly:** a fixture dir with a high unrecognized-extension fraction (and one with a material `.heic` fraction) makes the pre-flight exit non-zero; a clean fixture passes. Threshold pinned to a concrete number.
- **L8 blinding integrity:** given 3 arm card-lists, each emitted card payload contains **only** `{anonymized_card_id, thumbnail_paths}` (no arm/label/score/type/source-id leak); ids are a single seeded permutation (no per-arm prefix/ranges); rendered order is interleaved (runs-test / arm-sequence entropy under the seed); the shuffle seed is persisted in the rating-log header.
- **L2/L6 alignment:** member/representative-id existence checks and the CLI matrix assembly both assert the §5.1 parallel-arrays invariant.

---

## 9. Environment & "make-it-run" (only what blocks the spike)

- **Fresh env:** create a new venv/conda env (do **not** install into system python, which
  carries numpy 2.0.2). Resolve `numpy<2` + torch + clusterer in one lockstep install. `hdbscan`
  is a Cython build-from-source risk on Apple Silicon → scikit-learn is the default clusterer.
- **Pre-flight format guard (Step 0, CONFIRMED):** count files by extension + EXIF coverage; fail
  loudly if a large fraction of the directory is unrecognized; its output decides EXIF/HEIC handling.
- **EXIF read (CONFIRMED):** add `captured_at` via `Image.getexif` + mtime fallback; missing dates
  handled gracefully (folder-only surprise for those files).
- **Thumbnails:** generate web-safe 256px thumbnails into `viz/thumbs/`; cards + `connections.json`
  reference those (verified: `build_graph.py:140` points `thumbnail_path` at full-res originals).
- **HEIC (CONFIRMED, conditional):** add `pillow-heif` + `.heic/.heif` **only if** the pre-flight
  shows a material HEIC fraction; else scope out with a logged count.
- **Device/MPS (CONFIRMED):** add `mps` branch to BOTH `_resolve_device()` copies (`extract.py:31`, `search.py:13`; order cuda → mps → cpu) for M2 GPU extraction.
- **Cold-run reality:** §11 step 1 is *from-scratch* (model download ~600MB CLIP + YOLO + embed
  all ~500), not "reuse" — zero artifacts exist on disk. Embeddings computed once, cached.
- The non-atomic-write issue is **accepted** (not fixed) for the spike — a ≤500-image re-run is cheap.
- **.gitignore (privacy):** add `viz/thumbs/` and the rating-instrument HTML (e.g. `viz/rating.html`) to
  `.gitignore` — current ignores miss them, so personal-photo thumbnails would be git-trackable, conflicting
  with §4.4. Thumbnails are **local-only**.

---

## 10. Risks & open questions

- **Hairball / no repeat value** — the primary risk; the whole spike targets it.
- **Degenerate clustering** — unnormalized 512-d → all-noise; mitigated by §5.1 normalize (+optional reduce) + degenerate-path.
- **Label quality** — bad labels make good connections look wrong; mitigated by §5.2 decoupling + §3.1 guard.
- **Surprise proxy gap** — folders ≠ memory; mitigated by calibration (§5.4).
- **Embedding ceiling** — ViT-B/32 may be too coarse for surprising-yet-coherent bridges; ViT-L/14 is the first lever if substance is borderline.
- **n=1 validity** — a positive verdict authorizes personal-tool work only; product needs external raters (§13 Q3).

---

## 11. Validation procedure (how the verdict is produced)

0. **Gate-0 raw-signal eyeball:** render the top ~30 cross-folder cosine pairs (no engine yet);
   if even raw signal is meaningless, stop before building.
1. **Cold-run extraction:** download models, embed all ~500 photos (+ EXIF/thumbnails per §9);
   cache `embeddings.npy`/`metadata.jsonl`.
2. **Run `connections` engine (A0 bridge-only first)** → `connections.json` (top 15). Run `verify` (§8).
3. **Sensitivity check:** report cluster count + noise-fraction at `min_cluster_size ∈ {3,5,8}`.
4. **Build the blinded 3-arm rating instrument**; owner rates *obvious/valuable/wrong* +
   would-reopen; ratings locked before arms revealed; CSV committed.
5. **Apply Gate A logic (KILL / tune-once / pass).** If A0 passes → build A1, re-rate.
6. **If Gate A passes → Claude design prototype → run Playwright E2E gate (§8 L9) → owner judges feel (Gate B).**
7. **Combine via the §3.5 decision matrix** → invest / iterate-UX / kill.

---

## 12. Decision Log

| # | Decision | Options considered | Choice | Rationale |
|---|---|---|---|---|
| 1 | Overall direction | Proceed as-is / rebuild / pivot | **Option A** — reuse data layer, build+validate wedge cheaply | 65-agent eval: solid data layer, only low/med issues; cheapest go/no-go |
| 2 | Product framing | Pure personal / SaaS now / personal→product | **Personal tool, product north-star** | Lets validation start n=1; tension: n=1 can't validate product claim (→ Q3) |
| 3 | The wedge | better search / auto-albums / face-group / **hidden connections** | **"See hidden connections"** | Only option that *requires* a graph; the white space competitors miss |
| 4 | Validation scale | full library / subset / ≤500 | **≤~500 images** + **min-N floor ≥~250, multi-context** | Real structure yet cheap; below floor → "inconclusive" not "kill" |
| 5 | Success model | 1 gate / 2 gates OR / 2 gates AND / **2 gates, separate verdicts** | **Two gates, reported separately** (matrix, §3.5); n=1 = personal only | CONFIRMED (Q3): hard AND would let a clunky prototype kill a real wedge |
| 6 | Core stack reuse | swap stack / keep | **Keep CLIP+NetworkX**, reuse `build_graph` primitives | Wedge is graph-shaped; faiss/Neo4j premature at ≤500 |
| 7 | Clustering | k-means / HDBSCAN / Leiden-Louvain / **sklearn** | **scikit-learn default, HDBSCAN optional**, after L2-norm (dim-reduction optional, §5.1) | hdbscan Cython build risk on M2; raw 512-d collapses to noise |
| 8 | YOLO role | primary / co-equal / **demote+defer** / drop | **Demote; defer YOLO pass for A0; drop `object_cooccurrence` v1** | 80 COCO classes OOD for personal photos; CLIP carries the wedge |
| 9 | Frontend stack | decide now / **defer** | **Defer to Gate B** | Most expensive, most reversible-if-deferred decision |
| 10 | Gate B handoff | build ourselves / **Claude design** | **Hand `connections.json`+sanitized thumbs+concept to Claude design** | Keeps spike thin; + privacy boundary + Playwright pre-condition |
| 11 | **Capture timestamp** | assume exists / **add EXIF** / folder-only | **Pre-flight, then add EXIF + mtime fallback** (CONFIRMED Q1: mixed) | Verified: no date field, zero EXIF reads → "across N months" uncomputable as-is |
| 12 | **Rating method** | labeled self-rate / **blinded + control arms** | **Blinded, control-anchored** (CONFIRMED Q2) | Engine optimized on the same features that define success; n=1 confirmation bias |
| 13 | **Gate A sequencing** | all 4 types up-front / **A0(bridge)→A1**, Gate-0 eyeball | **Sequence A0→A1; drop cooccurrence; Gate-0 first** | Cheapest highest-signal test first; reuse primitives |
| 14 | **Verification** | 3 prose bullets / **multi-layer plan + `verify`** | **First-class §8 (10 layers)** | User wants verification core; verdict consumed from untested engine output |
| 15 | **Compute/effort** | CPU / **MPS + ~half day** / MPS + ~1 day | **Add MPS branch; cap ~half day** (CONFIRMED Q4) | M2 GPU idle under cuda-or-cpu-only `_resolve_device()`; bounded spike |
| 16 | Embeddings↔metadata alignment | parallel arrays / `clip_embedding_idx` lookup | **Parallel arrays** pre-aligned by the CLI; engine ignores `clip_embedding_idx` | Keeps engine model-free; mirrors the existing `build_similarity_edges` contract (Loop 2) |
| 17 | `folder` derivation | parent dir / top-level dir / full dirname | **Full relative parent dir**; root-level → sentinel `"."` | `relative_path` is the only structural field; finest cross-folder signal (Loop 2) |
| 18 | Per-arm count + pass margin | unequal+rate-normalized / **equal-N + count margin** | **15/15/15 = 45 shuffled**; engine ≥ random + 2 AND engine > naive (CONFIRMED); naive < 10 distinct → INCONCLUSIVE, no rescale (Loop 3) | Equal denominators make "beats control" computable; closes an arm-identity leak (Loop 2) |
| 19 | Golden-snapshot input | real cached embeddings / **committed synthetic fixture** | **Synthetic `make_blobs` fixture** under `tests/fixtures` | Real photos gitignored → would break the clean-clone requirement (Loop 2) |
| 20 | Perceptual-hash leg | keep phash / **drop, keep CLIP cosine ≥ 0.97** | **Drop phash** for the spike; CLIP cosine ≥ 0.97 within folder ±1-day | Fully specified, no new unpinned dependency for a throwaway spike (Loop 2) |
| 21 | Bridge candidate band | unspecified / **cosine ∈ [0.55, 0.97)** | **[0.55, 0.97)**; `T_low` a tune-once knob | A0 is the first KILL-capable deliverable; its core param must be reproducible (Loop 3) |
| 22 | `surprise(C)` formula | `1−1/n_folders` / entropy / **pinned** | **Normalized folder-entropy [0,1]**; mean with month time-entropy if dates; folder-only otherwise | Two candidate formulas diverge and feed the rated top-15 (Loop 3) |
| 23 | would-reopen placement | gate Gate A / **Gate B only** | **Gate B only**; Gate A may record it non-gating | Gate A is blinded/non-interactive; repeat-value needs real exploration (Loop 3) |
| 24 | Naive/random arm construction | unspecified / **pinned** | Naive = top-15 suppressed similarity pairs as 2-member cards; random = member-count-matched cross-folder sets | `build_similarity_edges` returns pairs not groups; verdict turns on equal-N (Loop 3) |
| 25 | Verification triage vs budget | full suite blocking / **minimal blocking set** | Blocking: L1-bridge + L3 + L6 + L8; rest harden-only-if-positive | Full suite is the long pole vs the half-day tripwire (Loop 3) |

---

## 13. Resolved clarifications (answered 2026-06-19)

1. **Photo format/EXIF → "Mixed; run pre-flight first."** Step-0 pre-flight counts extensions +
   EXIF coverage; add EXIF read w/ mtime fallback; HEIC support conditional on the count. (§4.1, §9)
2. **Blinded rating → "Yes; blinded + control arms."** Thumbnail-only, shuffled, engine vs
   naive-similarity vs random; ratings locked before reveal. (§3.2, §8 L8)
3. **Verdict → "Separate verdicts; n=1 = personal only."** Substance-pass + feel-fail → iterate UX
   (not kill); a positive n=1 authorizes personal-tool work only — product needs external raters. (§3.5)
4. **Compute/time → "Add MPS; cap ~half day."** Add `mps` branch to `_resolve_device()`; stop and
   reassess after ~half a day if no verdict. (§6, §9, §2)

### 13.1 Resolved (Loop 2, pre-registered 2026-06-19)
5. **Gate-A pass margin → "Moderate."** Pre-registered: **engine valuable-count ≥ random + 2 AND
   engine > naive** (over equal-N 15-card arms). Fixed before any data was seen, preserving the debiasing. (§3.3)

---

## 14. Review log

- **Loop 1 (2026-06-19)** — manager-orchestrated maker-checker. 6 critical checkers (blind_spots 12,
  resource 7, logic 10, verification 14, methodology 7, scope 7 = 57 findings) → manager consolidated
  to 19 recommendations (7 must / 10 should / 2 nice), 14 decision-log entries (row 15 added with the Q4 resolution), a 10-layer verification
  plan, 4 user clarifications. All technical premises verified against code. `converged: false` — broad
  multi-lens review hit diminishing returns; remaining work is user-input + a targeted re-review of the
  revised §3/§5/§8.
- **Loop 2 (2026-06-19)** — closure review (3 focused checkers: consistency, implementability,
  verification-completeness; 17 findings) → 9 must / 3 should / 3 nice + 5 new decision rows. All
  verified against code (parallel-array vs `clip_embedding_idx`; no `folder` field; two `_resolve_device`
  copies; golden-vs-clean-clone contradiction). 1 residual clarification (pass margin, §13.1).
  `converged: false` → apply + one final re-verify loop after the margin is set.
- **Loop 3 (2026-06-19)** — final re-verify (consistency + plan-readiness + fresh-eyes; all verdicts
  `minor_only`) → 2 must / 4 should / 4 nice, all small/local; readiness `ready_after_minor`. Pinned the
  bridge similarity band, the down-match→INCONCLUSIVE rule, the `surprise` formula, naive/random arm
  construction, would-reopen→Gate B, the Phase-0 cosine default, and a blocking-verification triage.
  Loop 4 confirms convergence.
- **Loop 4 (2026-06-19)** — convergence confirmation (fix-audit + plan-readiness + fresh-eyes;
  plan-readiness & fresh-eyes **clean**) → 0 must / 3 should, all stale cross-references left by the
  Loop-3 edits (unpinned L1-bridge test, §3.3 rescale wording, dim-reduction REQUIRED vs optional).
  Applied. readiness `ready_after_minor`; the significance rule then stopped further loops (see below).
- **Stopped by design (after Loop 4).** Per the significance rule: continue review loops only while
  findings change core **direction / build / architecture**. Loop 1 carried those; Loop 2 was the last
  with borderline-significant items; Loops 3–4 were parameter-precision and self-introduced cross-ref
  fixes — no longer significant. Remaining fine-grained choices are deferred to implementation (writing-plans
  / TDD) rather than front-loaded into the spec. Findings trajectory: 57 → 17 → 10 → 3 (severity falling,
  plan-readiness & fresh-eyes clean from Loop 4).
