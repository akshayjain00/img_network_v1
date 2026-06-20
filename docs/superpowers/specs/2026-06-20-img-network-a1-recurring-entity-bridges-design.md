# A1 Design — "Recurring-Entity Bridges" (the wedge-testing pass)

**Date:** 2026-06-20
**Status:** DESIGN — hardening loop in progress (Loop 1 applied)
**Supersedes:** spec `2026-06-19-img-network-hidden-connections-spike-design.md` §5.4 (surprise formula) and its entity-detection plan (YOLO/COCO-80, CLIP text-probe). Keeps §5.1/§5.3 clustering as the *context substrate* (see §3.7 inherited-vs-replaced table).
**Source context:** `docs/superpowers/gate-a-verdict.md`, `/private/tmp/img_network-handoff-A1-brainstorm-2026-06-20.md`
**Decision log:** §13. **Verification plan:** §12.

---

## 1. Why this spike exists (the problem A0 left unsolved)

A0 did **not** test the product wedge. It validated only that *CLIP-cosine cross-folder pairing beats random* — a retrieval baseline. The surprise term was **inert by construction**, not weakly supported:

- All 15 engine bridges had `surprise = 1.0`, `n_folders = 2`, `score == coherence` exactly → the engine arm was **byte-identical to naive cosine**.
- Folder-entropy is algebraically pinned at `1.0` for any 2-member/2-folder pair, so even a faithful implementation outputs `1.0` at that cardinality.
- The A0 corpus bucketed folders = EXIF capture-month, making folder-entropy and time-entropy **perfectly collinear** (`mean(x,x) = x`).
- The result was fragile besides: single rater (owner, own photos), 15-vs-**random**, Fisher p=0.169, 95% CI straddled zero, **2 rating-flips from KILL**, binding gate on **2 singleton themes**, **2 hub photos anchoring 8/15** bridges.

**Carried into A1:** the wedge is *unbuilt, not disproven*. Naive cosine is the **baseline-to-beat**; random is dead. Organizational-schema entropy is independently a **weak standalone signal** (a "blurry photos" set spanning everything scores maximal surprise). A1 must avoid recreating *any* of these failure modes — §10 lists each and where it is closed.

## 2. The wedge (what we are actually testing)

> A **hidden connection** is a **rare entity** that recurs across **embedding-distant contexts.**

The "whoa" is *"this thing ties together these unrelated parts of my life"* (e.g. *"your red ceramic mug connects 'office 2018' and 'grandma's kitchen 2024'"*). This is the **inter-cluster bridge** anchored on a **recurring entity** — chosen over (a) cluster-scoring entropy, (b) single boundary-spanning photos, (c) anomalous cross-cluster pairs, because the entity bridge is furthest from the near-dup failure: two bridged photos can be visually unalike and still connected.

**Entity scope for A1:** **objects + places + OCR-text entities first; faces deferred** (§9). **Gate-eligibility is restricted to *identity-meaningful* entities** (proper nouns, OCR-derived place/brand/event names, and distinctive instances) — see §3.5: generic-noun bridges are *computed and reported* but are not PASS-eligible without a same-instance check, because string identity on a generic noun ("mug") false-merges different physical objects.

## 3. Surprise — the new mechanism

### 3.1 The unit: the canonical entity
`df(e)` and all bridge math are computed over a **canonical entity**, not a raw VLM tag (see §3.6 + the canonicalizer stage in §4). Raw open-vocab tags fragment the same object across strings (`mug`/`cup`/`coffee mug`), which would silently collapse `rarity` and destroy bridges.

### 3.2 Formula (normalized; frozen numerics)
For a canonical entity `e` observed across the CLIP-embedding context clusters in which it appears:

```
df(e)               = # photos containing e (after canonicalization)
rarity(e)           = −log( df(e) / N_photos )
context_distance(e) = mean pairwise COSINE distance between the centroids
                      of the DISTINCT clusters in which e appears        # ∈ [0,2]

# per-candidate-pool min-max normalization so neither term dominates by scale:
rarity_norm(e)      = (rarity(e)      − min_r) / (max_r − min_r)         # ∈ [0,1]
dist_norm(e)        = (context_distance(e) − min_d) / (max_d − min_d)    # ∈ [0,1]
surprise(e)         = round( rarity_norm(e) × dist_norm(e), 6 )          # ∈ [0,1]
```

`rarity` is the IDF / *unexpectedness* axis; `context_distance` is the anti-near-dup axis; the product matches the validated *serendipity = unexpectedness × relevance* form (Adamopoulos & Tuzhilin 2014; arXiv:2308.06368). **Min-max prevents the A0-analogue collapse** where an unbounded `rarity` (~6.9 at df=1) swamps a bounded `context_distance` and the ranking degenerates to "rarest tag."

### 3.3 Degeneracy floors (pre-registered, frozen before rating)
- `df(e) ≥ 2` (so `−log` never sees df=1);
- **common-entity ceiling:** suppress any `e` with `df(e) ≥ 0.1·N` (kills `sky`/`hand`/`person` regardless of spread);
- entity appears in **≥2 distinct clusters**, each participating cluster has **≥3 members**;
- **PASS-eligibility** additionally requires **≥3 distinct participating clusters** *or* a 2-cluster bridge whose centroid distance exceeds the pre-registered **Pth percentile** of the global inter-cluster distance distribution (closes the 2-cluster/over-split near-dup re-entry, §10);
- **MMR set-diversity** (§3.4) so the surfaced set is not dominated by one cluster-pair or hub photo.

### 3.4 Diversity re-rank (MMR; both arms)
`next = argmax_i [ λ·surprise(i) − (1−λ)·max_{j∈S} sim(i,j) ]`, `λ=0.5`, `sim` = Jaccard/cosine over a per-bridge binary **entity-overlap** vector (directly penalizes bridges sharing a hub entity — the A0 2-hubs→8/15 failure). Hand-implemented (~20 lines numpy; LangChain's `maximal_marginal_relevance` is the reference — **not** added as a dep). **DPP rejected** for A1 (O(N³); no maintained lib; identical to greedy MMR at 5–30 candidates). MMR + hub-dedup are applied to **both** arms so the naive baseline is fair, not a strawman.

### 3.5 Entity-identity rule (false-merge defense; pre-registered)
Canonicalization (§3.6) fixes *fragmentation* but **not** *false-merge* (your mug vs a stranger's mug share the string "mug"). For A1 the gate is therefore restricted to entities where string/text identity is meaningful: **proper nouns, OCR-derived text (place/brand/event names), and visually-distinctive instances.** Generic-noun object bridges are computed and reported (stratified by provenance, §8) but are **not PASS-eligible** unless a visual same-instance check is added (deferred). **[Decided Loop 1: the gate is scoped to identity-meaningful entities.]**

### 3.6 Canonicalizer (lightweight for the spike)
Run offline on the frozen manifest **before** any `df`/bridge math: (1) string-normalize + spaCy lemmatize (plural→singular); (2) `rapidfuzz` dedup (ratio ≥90 → most-common form). **Embedding-synonym clustering** (`sentence-transformers` all-MiniLM-L6-v2 → small HDBSCAN over the tag vocab) is **optional/deferred** — the §3.5 scoping reduces the synonym-merge burden for the gate. Canonicalization is deterministic and produces a **candidate canonical map**, which then receives a **human review/override pass before freeze** (**[Decided Loop 1:** higher precision over speed**]**); the approved map is frozen with the config hash. The review happens on the **tuning slice only** (§12.4) so it cannot leak rater-corpus content.

### 3.7 Inherited vs replaced (clustering substrate)
| From old §5.1/§5.3 | A1 status |
|---|---|
| `theme_cluster` (≥3 members) | **kept** as the context substrate; params re-specified in §4 (UMAP→HDBSCAN, `leaf`) |
| folder-entropy / time-entropy surprise (§5.4) | **replaced** by §3.2; the old code paths must not be invoked |
| `recurring_object` | **subsumed** by the entity bridge (now VLM open-vocab, not YOLO) |
The §3.3 floors **override** any conflicting inherited threshold.

### 3.8 Minimum-spread feasibility check (A0-probe analogue)
Before freezing, compute and report the **empirical inter-centroid distance distribution** on the real corpus. Pre-register a **minimum spread** below which `context_distance` is declared inert and the wedge re-scoped — the direct analogue of the A0 feasibility probe that caught `surprise≡1.0`.

## 4. Pipeline (components, interfaces, dependencies)

| Unit | Input → Output | Depends on | Test seam | Reuse |
|---|---|---|---|---|
| **Entity extractor** | image → `{entities:[str], ocr_text:[str]}` (frozen JSON) | VLM (val: cloud; prod: local) + Apple Vision OCR | golden manifest fixture | new |
| **Tag canonicalizer** | raw entities → `canonical_entity` | spaCy + rapidfuzz (+ST optional) | golden vocab fixture | new |
| **Embedder** | image → CLIP vector (L2-normed) | A0 code | deterministic vectors | `src/extract_clip.py`, `src/device.py` |
| **Context clusterer** | vectors → clusters (≥3 members) | `UMAP(n_components=5, metric=cosine, min_dist=0, random_state=SEED)` → `sklearn.cluster.HDBSCAN(min_cluster_size=3, min_samples=1, cluster_selection_method='leaf', allow_single_cluster=False)` | determinism + ≥3-cluster fixture | `src/connections/io.py::load_aligned` |
| **Bridge detector** | `(entity→images)` + `(image→cluster_id)` maps → candidate bridges | detector takes **plain-data maps** (unit-testable w/ no live clustering) | hand-built fixture | new |
| **Surprise scorer** | bridge → `surprise` (§3.2) | scorer | exact-number + property tests | new (model-free) |
| **Diversity re-ranker** | scored bridges → MMR set | §3.4 | A0-failure fixture | new |
| **Card builder** | bridge → blinded card (`{card_id, thumbnail_paths}`) | format parity w/ naive arm | leak/parity tests | `src/connections/rating.py` |

Clustering deps (`umap-learn`, `scikit-learn≥1.3`) and canonicalizer deps (`spacy`+`en_core_web_sm`, `rapidfuzz`) are added to `requirements.txt` and **re-verified to install under the `numpy<2` / `transformers<5` pins** before the scoring path relies on them. The scoring path stays **model-free** (asserted by import guard, §12.1). The engine is exposed via the existing `connections` CLI subcommand **before** any rating UI (§12.6).

## 5. Experiment — engine vs naive, 2AFC head-to-head

### 5.1 Unit of analysis & pairing
- **One comparison = the unit.** (Delete A0's "per arm" — forced-choice has a single comparison set.)
- **Matched pairing:** each comparison pairs an engine bridge with a naive cosine-neighbour group **seeded from the same anchor photo** (or matched on cluster/recency), holding photo-attractiveness constant. Document handling of unmatched leftovers.
- **Card parity (mandatory):** identical fixed photo count per card; a **one-line label for the naive group too** (its dominant shared tag) so label *style* is not an arm tell; blinded public view exposes only `{card_id, thumbnail_paths}`.

### 5.2 Raters & blinding
- **≥3 raters incl. ≥1 non-photographer**, **blind to the hypothesis and to which arm is the engine.**
- **Owner excluded** from rating his own library (or owner ratings segregated/down-weighted, results reported with and without owner).
- **Blinding-leak safeguard:** arm + left/right order generated under a **recorded seed**; un-blinding key stored separately, never displayed during rating; if exposed before ratings lock, **re-blind under a fresh seed** (full re-permute) per `scripts/reblind_rating.py`.
- **Post-rating manipulation check:** "which card was the engine?" — if guess accuracy ≫ 50% (pre-registered bound), blinding failed → gate **void**.

### 5.3 Statistics (rater-aware; corrects A0 pseudoreplication)
- **Primary:** aggregate each rater to their **own** engine win-rate (unit = rater), then **permutation/sign test** the mean vs 50% (`scipy.stats.permutation_test`). Pooling R×N comparisons as independent draws is pseudoreplication and is **forbidden**.
- Report **Wilson** 95% CI (`statsmodels … proportion_confint(method='wilson')`), **Cohen's h**, and inter-rater **κ** (Fleiss'/Cohen's) + per-comparison split.
- **MDE honesty:** at n≈40 the detectable win-rate is ~65% (Cohen's h ~0.30); a 58% result at p=0.08 is **INCONCLUSIVE, not a fail.**
- GLMM `~ arm + (1|rater_id) + (1|pair_id)` noted as the Gate-B upgrade if rater count grows (near-saturated at 3 raters × ~15 comps).

### 5.4 Power floor (no underpowered formal PASS)
- N is sized from a pre-declared **minimum-interesting win-rate (≈60–62% → ~85–190 comparisons)**, not a round count.
- A **hard minimum N** is pre-committed; below it A1 does **not** run the formal gate — **[Decided Loop 1: enlarge the corpus first]**; a smaller run may only be reported as an explicitly **non-gating pilot**, never a PASS. Unlocking Gate B is conditional on hitting the powered N **at the frozen §3 floors** — never on an exploratory p-value. **Re-tuning §3 floors to hit N is forbidden.**

### 5.5 Discrimination control (replaces the inoperative 2AFC "ceiling")
In forced-choice, naive win-rate = 1 − engine win-rate, so "naive wins too often" cannot detect instrument failure. Instead: seed **K pre-registered gold pairs** (obviously-good engine card vs obviously-trivial near-dup naive card); **VOID only if raters fail to pick the good card on ≥X% of gold trials.** Pin K, X, and gold construction before any rating. **Naive winning the *real* comparisons is a KILL, never a void.**

### 5.6 Confound guardrail (non-negotiable; verified as code in §12.8)
1. VLM is a **feature extractor, never the connection engine** — each image processed blind to the others (enforced by the model-free import guard).
2. **Same frozen manifests feed both arms;** only the ranking algorithm varies. The naive arm reads **zero entity labels** (cosine-only).
3. Manifests + canonical map + config **freeze to disk (with SHA-256 hash) before any rating.**
4. **Rate evidence, not prose** — entity label + thumbnails + timestamps, never a VLM narrative.
5. **Hallucination audit: 100% of the photos in every PASS-driving bridge** (the 10% random audit is kept only as a corpus-quality sanity check). Any PASS-driving bridge resting on a hallucinated/wrong-instance tag is removed and the gate re-evaluated.

### 5.7 Repeat-value probe (included; operationalized)
`novelty(week2) = fraction of week-2 cards whose (canonical_entity, participating-cluster-pair) signature does NOT appear in week-1`; pre-register the floor (e.g. **≥50% non-redundant**) before week-1. **Reported as a secondary metric, not a PASS-blocking gate**, for a validation spike (removes the one-week serial dependency from the critical path). **[Decided Loop 1: secondary metric, non-gating.]**

## 6. Corpus

- **Owner's fuller real library (≥500–1000 photos)**, natural form, **no** month-bucketing.
- Folder-decoupling from A0 is **intentionally superseded** (folder-entropy is gone); the binding constraint is now **bridge yield** vs the §5.4 power floor.
- **Numeric diversity floor (verified before rating, in the §12.10 dry run):** the HDBSCAN substrate must yield **≥5–6 distinct clusters, each ≥3 members** — else the context_distance axis collapses (A0's mega-cluster degeneracy relocated to HDBSCAN).
- **Privacy:** photos, thumbnails, embeddings, manifests, OCR/VLM output, and the 2AFC instrument HTML stay **gitignored** (as A0). The public repo never receives image content.

## 7. Technology & cost — validation vs product (decoupled)

- **A1 validation:** cloud VLM (Gemini 2.5 Flash or Claude Haiku), one-time owner-consented batch, **~$1**, manifests cached + frozen. Apple Vision OCR on-device.
- **Shipped product (committed, not built here):** **local-only VLM; specific model choice deferred to a later gate** (Qwen2.5-VL / Moondream specifics live in the `img-network-direction` memory, not this spike spec). Cloud egress of users' photos is **ruled out at the architecture level.**
- **Local-vs-cloud reproducibility:** PASS-driving bridges are **stratified by provenance** (generic object vs proper-noun/landmark/brand/OCR text); if the win is carried by world-knowledge proper nouns the local model may not reproduce, the result is labelled a **VLM-capability result** pending a local-manifest re-run (§8).
- **DeepSeek-OCR rejected** (document tooling, OOD for scene text, 6.3GB, MPS-friction).

## 8. Success criteria / the gate

A1 **PASSES** iff, on the pre-registered run (all thresholds frozen on a held-out tuning slice before any rated card exists):
1. rater-aware test (§5.3) **p<0.05** with Wilson CI + Cohen's h reported; **and**
2. **N ≥ the hard power floor (§5.4)** at the frozen §3 floors (never an exploratory p); **and**
3. the **gold-pair discrimination control (§5.5)** holds and the **manipulation check (§5.2)** does not show blinding failure; **and**
4. **anti-singleton:** ≥2 **distinct anchor entities** (disjoint or <50%-overlapping photo sets, ≥1 differing cluster), each winning **≥K comparisons (K≥2)**, with the **hub-concentration ceiling** (max fraction of bridges sharing any one photo/entity) respected; **and**
5. the **100% hallucination audit (§5.6.5)** of PASS-driving bridges is clean; **and**
6. the result is **not solely carried by world-knowledge proper nouns** the local model can't reproduce (else labelled a VLM-capability result, §7).

**Secondary, reported (non-gating):** novelty-decay (§5.7); 2-cluster vs ≥3-cluster bridge fraction; per-entity win breakdown; κ.

**KILL** if naive wins the real comparisons. **INCONCLUSIVE** if underpowered or p between (report effect size + CI honestly). Only a genuine, significant PASS at the powered N unlocks **Gate B (Claude design)**.

## 9. Explicitly NOT doing (YAGNI)

Faces (deferred), DeepSeek-OCR (skip), folder/time entropy (dropped), LLM-as-connection-engine (rejected — confound), random control (dropped), DPP (MMR suffices), embedding-synonym clustering (optional/deferred), GLMM-as-code (deferred to Gate B), product UI / local-VLM path / multi-user infra (Gate B), generic-noun same-instance verification (deferred).

## 10. Open risks → where closed

| A0 / new failure mode | Closed by |
|---|---|
| surprise inert (`≡1.0`) | normalized formula §3.2 + minimum-spread probe §3.8 + property tests §12.3 |
| rarity term dominates | min-max normalization §3.2 + "df=2 can't outrank distant df=4" test §12.2 |
| entity fragmentation | canonicalizer §3.6 |
| entity false-merge | §3.5 identity scoping + provenance stratification §8 |
| 2-cluster / over-split near-dup | ≥3-cluster-or-percentile rule §3.3 + merge/split sensitivity §12 |
| hub flooding (2→8/15) | MMR §3.4 + hub-concentration ceiling §8.4 + both-arms dedup |
| underpowered "near-miss PASS" | power floor §5.4 + MDE honesty §5.3 |
| pseudoreplication | rater-level aggregation §5.3 |
| garden-of-forking-paths | held-out tuning slice + frozen config hash §5.4/§12.4 |
| blinding leak | §5.2 safeguard + re-blind |
| owner leniency / demand chars | owner excluded §5.2; raters blind to stakes |
| VLM does the magic | feature-extractor guardrail §5.6 + provenance stratification §7/§8 |
| cluster instability | UMAP→HDBSCAN(`leaf`) §4 + determinism contract §12.4 |

## 11. (reserved)

*Numbering preserved; see §12 Verification and §13 Decision Log.*

## 12. Verification

> **Status:** first-class, pre-implementation. Every item is a *gate the implementation plan must satisfy* before A1 collects a single rating. Unit/property/determinism gates are **code** (CI-runnable); the manual gate is a **human checklist** run once on the owner's real corpus. N/A items are listed with reasons.

A1 inherits the A0 harness: ruff (`E,F,I`) + `ruff format --check`, `mypy` (py3.10, `ignore_missing_imports`), `pytest` (`pythonpath=["."]`), and the `make verify` GATED allow-list. **No new test runner, no new layout** — A1 adds `src/connections` modules and `tests/test_a1_*.py` that the gates discover *only after* they are added to the GATED list, `[tool.mypy].files`, and the explicit `pytest` file list (§12.9).

### 12.1 Test taxonomy & tooling
| Layer | Tool | Scope | Runs in |
|---|---|---|---|
| Unit (per §4 stage) | `pytest` | one stage, golden fixtures, no model load | `make verify` |
| Property-based | `hypothesis` (already in `requirements-dev.txt`) | surprise-formula invariants | `make verify` |
| Determinism | `pytest` | same input → same cards + identical manifest hash | `make verify` |
| Confound | `pytest` | both arms ate same frozen manifests; hub-dedup both arms | `make verify` |
| Stat-gate logic | `pytest` | 2AFC verdict + gold-pair void + anti-singleton on known wins | `make verify` |
| CLI | `pytest`+`subprocess` (`tests/test_connections_cli.py` pattern) | `connections` payload + evidence digest | `make verify` |
| E2E (rating UI) | `playwright` (Python, **new dev dep**) | 2AFC instrument, zero console errors/warnings | `make verify-e2e` (separate; needs browser) |
| Static | `ruff`, `mypy` | A1 modules + tests | `make verify` |

**Model-free guarantee (from A0):** scoring/ranking modules (`bridge`, `surprise`, `diversity`, `arms`, A1 verdict) import without `torch` — asserted via subprocess (`assert 'torch' not in sys.modules`), mirroring `test_arms_module_is_model_free`. VLM/CLIP/canonicalizer code lives behind the extractor/embedder seam and is never imported by the scoring path.

### 12.2 Unit tests, mapped to §4 units
Each stage gets a golden-fixture test asserting **behavior through its public interface**, with hand-built numeric fixtures — no real images/network/weights in `make verify`.
1. **Entity extractor** — VLM JSON + OCR → frozen schema; garbage → `{entities:[],ocr_text:[]}` not a crash; a known hallucinated tag is preserved verbatim (extractor doesn't "fix" — the 100% PASS-bridge audit §12.8 is the catch). VLM accuracy **not** asserted here.
2. **Tag canonicalizer** — golden vocab: `mugs→mug` (lemmatize), `cofee mug→coffee mug` (fuzzy); deterministic & order-stable; canonical form is what `df(e)` uses.
3. **Embedder** — L2-normed rows, zero-vector-safe, deterministic.
4. **Context clusterer** — ~30 synthetic vectors, 3 blobs (fixed seed): UMAP→HDBSCAN(`leaf`,`min_cluster_size=3`) recovers ≥3 clusters; every surfaced cluster ≥3 members; noise (`-1`) excluded from membership; same input → same partition; centroids over members only.
5. **Bridge detector** — fixture (`mug∈{0,2}`, `sky∈all`, `vase∈{1}`): `mug` emitted (≥2 distinct clusters), `vase` not; carries cluster ids + `image_id`s; takes **plain-data maps** (no live clustering).
6. **Surprise scorer** — exact hand-computed numbers; min-max-normalized terms then product, 6 dp; rarity floor + `df≥0.1·N` ceiling both fire; **"df=2 cannot outrank a far-more-distant df=4 on rarity alone."**
7. **Diversity re-ranker** — seeded with the **exact A0 failure** (2 hubs eligible for 8/15): MMR returns no ≥2 cards dominated by one hub/cluster-pair; top-surprise still wins position 1; respects `top_k`; deterministic.
8. **Card builder** — **format parity with naive arm**: same key set in the blinded view (`{card_id, thumbnail_paths}`, mirroring `build_rating_cards`), no arm/score/label/id-structure leak; label = canonical entity; thumbs resolve to `viz/thumbs/{image_id}.jpg`.

### 12.3 Property-based invariants (Hypothesis) — `tests/test_a1_surprise_props.py`
- monotone ↑ as `df` ↓ (rarity); monotone ↑ in `context_distance`; bounded & non-negative, no NaN/inf; **near-identical contexts → surprise→0** (the property A0 lacked); **`df→N` → surprise→0**; degeneracy floors are **total** (any floor-violating input is never emitted).

### 12.4 Determinism & pre-registration artifact
- **Single master `SEED`** to clusterer (incl. UMAP `random_state`), MMR, card permutation; per-trial `random.Random(SEED+trial_index)`; never global `np.random` (A0 uses `RandomState(seed)`, seed=7).
- **Frozen config block** (all §3 thresholds, UMAP/HDBSCAN params, rarity floor, `0.1·N` ceiling, MMR λ, percentile P, naive top-k) + **frozen canonical map**.
- **Manifest hash = pre-registration commit:** SHA-256 over `(sorted canonical manifests, embeddings.npy, embedding_index.json, frozen config)` written into `connections.json` (`schema_version`, `generated_at`, `params`). The commit adding this hash + frozen config **is** the pre-registration artifact (git-timestamped before ratings exist). Atomic writers from `src/io_utils.py`.
- **Held-out tuning slice:** thresholds + canonical map are tuned/frozen on a tuning slice (or separate library) **never inspected during rating**, on yield/diversity diagnostics, not rater-facing value.
- `tests/test_a1_determinism.py` — full pipeline twice on a fixture → byte-identical `connections.json` (sans `generated_at`) + identical hash.

### 12.5 Statistical-gate logic — `tests/test_a1_verdict.py`
A **new** A1 verdict function (A0's `compute_gate_a_verdict` bakes in N=15/down-match<10 and must not be reused). Mirror A0's `_v(**kw)` table over **known per-rater win-rates**: rater-aware permutation primary; Wilson CI + Cohen's h; assert PASS/KILL/TUNE/INCONCLUSIVE fire deterministically incl. **gold-pair void**, **anti-singleton**, **MDE honesty** (58%/p=0.08 → INCONCLUSIVE). novelty-decay unit test over two fixture card sets.

### 12.6 CLI-before-UI
Extend the existing `connections` subcommand (`main.py`, `command_connections`, `tests/test_connections_cli.py`) to print, per surfaced bridge: canonical label, `rarity`, `context_distance`, `surprise`, cluster ids, member `image_id`s; `--limit N` for a 10-photo dev loop; intermediates `jq`-readable. Tests: writes payload + hash (exit 0); prints evidence for ≥1 bridge; missing inputs → non-zero exit.

### 12.7 Playwright e2e — `tests/e2e/test_a1_rating_2afc.py`
The instrument is the **2AFC** (§5), replacing A0's per-card obvious/valuable/wrong log. New dev dep `pytest-playwright` (+ one-time `playwright install chromium`, documented in README); runs under **`make verify-e2e`** (separate; `make verify` stays browser-free). Asserts: load w/o exception; exactly two cards each = thumbnail group + one-line label with **no arm/score leak** (mirror `tests/test_connections_rating.py` leak tests — no `naive/random/engine/score/arm` substrings); click records a selection; choice persists on reload (`{comparison_id, chosen_card_id, left_right}`); **zero console errors AND warnings** via an `autouse` fixture (`page.on("console")` + `page.on("pageerror")`). Instrument HTML is **gitignored** like `viz/rating.html`.

### 12.8 Confound verification — `tests/test_a1_confound.py`
- **Same-frozen-manifest:** engine + naive built from the same loaded manifest+embeddings in one run; recorded manifest hashes equal; naive arm reads **zero entity labels**. Mismatch → fail → void.
- **Hub-dedup both arms:** on the A0-failure fixture, **neither** arm returns ≥2 cards anchored on one photo/cluster-pair.
- **VLM-is-feature-extractor:** enforced structurally by the §12.1 model-free guard.

### 12.9 Gate wiring (or it bypasses CI)
`make verify` runs a **hand-maintained** file list gating only `src/connections / device.py / image_meta.py / preflight.py`. New A1 code is invisible until: (1) A1 paths added to `GATED` (ruff); (2) A1 module+test paths in `[tool.mypy].files`; (3) each `tests/test_a1_*.py` appended to the explicit `pytest` list. New deps (`umap-learn`, `scikit-learn≥1.3`, `spacy`+`en_core_web_sm`, `rapidfuzz`) re-verified to install under `numpy<2`/`transformers<5` before the scoring path relies on them.

### 12.10 Final Manual Verification gate
Run **once**, by a human, on the owner's real corpus, immediately before ratings are collected.

| # | Check | How | Pass condition |
|---|---|---|---|
| 1 | Lint+format | `ruff check $(GATED) tests && ruff format --check` | clean |
| 2 | Types | `mypy` (A1 in `[tool.mypy].files`) | no errors |
| 3 | Full suite | `make verify` (A1 unit+property+determinism+confound+verdict+CLI) | green |
| 4 | E2E | `make verify-e2e` (Playwright 2AFC) | green, **zero console errors/warnings** |
| 5 | Deps under pins | fresh install umap/sklearn/spacy/rapidfuzz | resolves under `numpy<2`, imports OK |
| 6 | Payload vs spec | open `connections.json`; diff keys/metrics vs §3–§4 | `surprise = rarity_norm × dist_norm` per bridge; `schema_version`, frozen `params`, **hash** present; card shape == naive |
| 6b | Canonical-map review | human review/override of the candidate canonical map on the **tuning slice** | approved + frozen with config hash before any rated card (§3.6) |
| 7 | Real-data dry run | `connections` on ≥500–1000-photo library → frozen manifests + cards; commit hash | completes; manifests + json written; **hash committed = pre-registration** |
| 8 | Corpus diversity floor | inspect cluster count/sizes | **≥5–6 clusters each ≥3 members** (§6) |
| 9 | Minimum-spread probe | report inter-centroid distance distribution | spread ≥ pre-registered minimum (§3.8) |
| 10 | Manual sample read | eyeball thumbnails for surfaced bridges via CLI digest | genuine cross-context recurring entities, not near-dups/hallucinations |
| 11 | 100% PASS-bridge audit | tags vs visible content for every PASS-driving bridge | no hallucinated/wrong-instance tag drives a bridge (§5.6.5) |
| 12 | Anti-degeneracy spot-check | per-entity win breakdown | ≥2 distinct bridges eligible to drive PASS; hub-concentration under ceiling (§8.4) |

**N/A (justified):** cross-browser/responsive/a11y (single-rater throwaway tool, one Chromium flow; product UI is Gate B); load/perf/concurrency (batch, single-user, ≤1000 photos); local-VLM path tests (A1 validates with cloud; local path committed-not-built, §7; scoring tested at the manifest seam independent of VLM); faces (deferred §9); GLMM-as-code (near-saturated at 3 raters; rater-aggregation primary §5.3).

## 13. Decision Log

| Decision | Options considered | Choice | Rationale |
|---|---|---|---|
| Core "surprise" mechanism | Folder/time entropy (A0); LLM-as-engine; rarity × context_distance over CLIP clusters | `surprise = rarity_norm × dist_norm` (min-max per term; `df≥0.1·N` ceiling) | A0 folder-entropy degenerate; maps to validated serendipity = unexpectedness × relevance (Adamopoulos & Tuzhilin 2014; arXiv:2308.06368); normalization stops either term dominating |
| Entity scope | faces+objects+OCR; objects+OCR; objects only | objects/places + OCR text; **gate-eligibility = identity-meaningful entities**; faces deferred | §2/§9 defer faces; OCR cheap on-device; identity scoping (§3.5) prevents generic-noun false-merge |
| VLM placement | connection engine vs blind per-image feature extractor | feature extractor only, blind per-image | §5.6 — a multi-image VLM could pre-compute connections (fatal confound); enforced by model-free import guard |
| Validation vs product VLM | cloud (Gemini/Haiku) vs local (Qwen2.5-VL) vs DeepSeek-OCR | cloud for A1 (~$1, one-time, consented); local committed-not-built; DeepSeek rejected | §7 — cloud fast/cheap to validate; cloud egress ruled out for product; DeepSeek OOD for scene text |
| Clustering | HDBSCAN on 512-d cosine; UMAP(cosine)→HDBSCAN(euclidean); k-means | UMAP(5d,cosine,min_dist=0)→HDBSCAN(`min_cluster_size=3`,`leaf`) | cosine degrades in 512-d; UMAP preserves theme structure; `leaf` avoids eom mega-clusters that yield no bridges |
| Clustering lib | `hdbscan` contrib vs `sklearn.cluster.HDBSCAN` | sklearn native + umap-learn, re-verified under numpy<2 | contrib is numpy-ABI-sensitive under the cold-run `numpy<2` pin |
| Surprise normalization | raw product; per-term min-max; log; z-score | per-term min-max then product ([0,1]) | raw product spans ~[0,6], one term dominates by scale; [0,1] is interpretable for the payload |
| Entity resolution | none; lemmatize-only; +fuzzy; +embedding-cluster; LLM pass | spaCy lemmatize + rapidfuzz dedup → **human review/override of the canonical map before freeze**; embedding-cluster deferred | **Decided Loop 1: precision over speed**; §3.5 scoping reduces synonym burden; LLM pass unnecessary at this scale |
| Diversity re-rank | MMR; DPP; SMMR | MMR λ=0.5, entity-overlap sim, both arms | DPP O(N³)/no maintained lib, ≈ greedy MMR at 5–30 candidates; entity-overlap kills A0 hub flooding |
| 2AFC stats under multi-rater | pooled binomial on comparisons; rater-aggregate + permutation; GLMM | rater-aggregate + permutation primary (Wilson CI, Cohen's h); GLMM = Gate-B upgrade | pooling = pseudoreplication (Type-I inflation); spec mandates ≥3 raters; GLMM near-saturated at 3×15 |
| Ceiling/discrimination control | naive-wins-too-often (A0); gold-pair discrimination | gold-pair control; naive-wins-real = KILL | 2AFC makes naive-rate = 1−engine-rate, so the A0 ceiling is inoperative; gold pairs detect instrument failure |
| Corpus & power | month-bucketed (A0); enlarge-first vs non-gating pilot vs lower-bar | real library ≥500–1000, **enlarge first** to hit the power floor; ≥5–6-cluster diversity floor | **Decided Loop 1**; folder constraint dropped (entropy gone); binding constraint is bridge yield; never present underpowered as PASS |
| Repeat-value probe | PASS-gate; secondary reported metric | **secondary metric (non-gating)**, operationalized (≥50% non-redundant) | **Decided Loop 1**; removes the 1-week serial dependency from a spike's critical path while keeping the hairball signal |
| Verification harness | reuse A0 3-arm rating; new 2AFC + pre-reg + golden/property/confound + Playwright | new 2AFC instrument + new verdict fn + determinism/hash pre-reg + full test suite + gate wiring | A1's gate differs from A0's; determinism makes the run pre-registerable; new paths must be wired into GATED/mypy/pytest |

---
*Loop log:*
- *Loop 1 (2026-06-20) — integrated maker (repo patterns + industry research + verification design) and checker (stats/confound/hygiene red-team); 7 must-fix + 7 should-fix + 10 recommendations applied.*
- *Loop 1 forks resolved (2026-06-20) — enlarge-corpus-first; gate scoped to identity-meaningful entities; repeat-value = secondary (non-gating); canonicalization = auto + manual map review.*
- *Loop 2 (2026-06-20) — in progress: residual blind-spot / resource-constraint / logical-flaw pass on the hardened spec.*
