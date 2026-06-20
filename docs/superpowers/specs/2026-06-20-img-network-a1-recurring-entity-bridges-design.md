# A1 Design — "Recurring-Entity Bridges" (the wedge-testing pass)

**Date:** 2026-06-20
**Status:** DESIGN — **CONVERGED** (Loops 1–3 applied; Loop 3 `converged: true`) — implementation-ready
**Supersedes:** spec `2026-06-19-img-network-hidden-connections-spike-design.md` §5.4 (surprise formula) and its entity-detection plan (YOLO/COCO-80, CLIP text-probe). Keeps §5.1/§5.3 clustering as the *context substrate* (see §3.7).
**Source context:** `docs/superpowers/gate-a-verdict.md`, `/private/tmp/img_network-handoff-A1-brainstorm-2026-06-20.md`
**Decision log:** §13. **Verification plan:** §12.

---

## 1. Why this spike exists (the problem A0 left unsolved)

A0 did **not** test the product wedge. It validated only that *CLIP-cosine cross-folder pairing beats random* — a retrieval baseline. The surprise term was **inert by construction**:

- All 15 engine bridges had `surprise = 1.0`, `n_folders = 2`, `score == coherence` exactly → engine arm **byte-identical to naive cosine**.
- Folder-entropy is algebraically pinned at `1.0` for any 2-member/2-folder pair.
- Folders = EXIF capture-month → folder-entropy and time-entropy **perfectly collinear** (`mean(x,x)=x`).
- Fragile besides: single rater (owner, own photos), 15-vs-**random**, Fisher p=0.169, CI straddled zero, **2 flips from KILL**, gate on **2 singleton themes**, **2 hub photos anchoring 8/15** bridges.

**Carried into A1:** the wedge is *unbuilt, not disproven*. Naive cosine is the **baseline-to-beat**; random is dead. Organizational-schema entropy is a **weak standalone signal**. A1 must avoid recreating *any* of these failure modes — §10 maps each to where it is closed. **Two A0 failure shapes recur and must be watched:** *inert-by-construction* (a metric that cannot vary) and *unsatisfiable-by-construction* (a gate that cannot pass) — Loop 2 caught the latter hiding in the statistics.

## 2. The wedge (what we are actually testing)

> A **hidden connection** is a **rare entity** that recurs across **embedding-distant contexts.**

The "whoa" is *"this thing ties together unrelated parts of my life"* (e.g. *"your red ceramic mug connects 'office 2018' and 'grandma's kitchen 2024'"*). The **inter-cluster bridge** anchored on a **recurring entity** — furthest from the near-dup failure (two bridged photos can be visually unalike).

**Entity scope:** **both objects/places AND faces are committed (the "do both" decision, T2)**, sequenced — **objects + places + OCR-text entities first; faces deferred** to a later pass once the cheaper version proves the bridge (§9). **Gate-eligibility is restricted to *identity-meaningful* entities** (proper nouns, OCR-derived place/brand/event names, distinctive instances) — §3.5: generic-noun bridges are computed and reported but not PASS-eligible (string identity on "mug" false-merges different objects).

## 3. Surprise — the new mechanism

### 3.1 The unit: the canonical entity
`df(e)` and all bridge math run over a **canonical entity** (§3.6), not a raw VLM tag — raw open-vocab tags fragment the same object across strings (`mug`/`cup`/`coffee mug`), collapsing `rarity` and destroying bridges.

### 3.2 Formula (normalized; FIXED theoretical bounds)
```
df(e)               = # photos containing e (after canonicalization), df ≥ 2
rarity(e)           = −log( df(e) / N_photos )                         # ∈ [0, log N]
context_distance(e) = mean pairwise COSINE distance between the centroids
                      of the DISTINCT clusters in which e appears      # ∈ [0, 2]

# FIXED theoretical-bound normalization — run-invariant, outlier-immune, no fitted denominator:
rarity_norm(e)      = rarity(e) / log(N_photos)                        # ∈ [0,1]
dist_norm(e)        = context_distance(e) / 2                          # ∈ [0,1]
surprise(e)         = round( rarity_norm(e) × dist_norm(e), 6 )        # ∈ [0,1]
```
`rarity` is the IDF / *unexpectedness* axis; `context_distance` the anti-near-dup axis; the product matches *serendipity = unexpectedness × relevance* (Adamopoulos & Tuzhilin 2014; arXiv:2308.06368).

**Fixed bounds are mandatory (NOT per-pool min-max).** Per-pool min-max makes the same physical bridge score differently across runs — silently voiding the §3.3 frozen-percentile rule, §3.8 spread probe, §5.7 novelty probe, and §12.4 config hash, all of which assume a **stable surprise scale** — and one `df=2` singleton would rescale the pool, re-creating the A0 "rarest-tag dominates" collapse. Fixed bounds also remove the divide-by-zero on degenerate/single-candidate pools. *(Within-pool rank may be reported as a non-frozen diagnostic only.)*

### 3.3 Degeneracy floors (pre-registered, frozen)
- `df(e) ≥ 2`; **common-entity ceiling:** suppress `df(e) ≥ 0.1·N` (evaluated on the **frozen corpus only**, §6.1) — kills `sky`/`hand`/`person`;
- entity in **≥2 distinct clusters**, each participating cluster **≥3 members**;
- **PASS-eligibility** additionally requires **≥3 distinct participating clusters** *or* a 2-cluster bridge whose centroid distance exceeds the **Pth percentile of the RATER corpus's own inter-centroid distribution**, where rank **P (e.g. 80th) is frozen on the tuning slice** (a rank is scale-free and leaks no per-bridge value, so realizing the cutoff on the rater corpus is a documented §12.4 exception); closes 2-cluster/over-split near-dup re-entry (§10);
- **hub-concentration ceiling:** no single anchor entity or cluster-pair may account for **> C = 40%** of surfaced engine comparisons (value frozen in §12.4; enforced at gate-eval, §8 criterion 4);
- **MMR set-diversity** (§3.4) so the surfaced set is not dominated by one cluster-pair/hub photo.

### 3.4 Diversity re-rank (MMR; both arms)
`next = argmax_i [ λ·surprise(i) − (1−λ)·max_{j∈S} sim(i,j) ]`, `λ=0.5`, `sim` = Jaccard/cosine over a per-bridge binary **entity-overlap** vector (penalizes hub-entity sharing — the A0 2-hubs→8/15 failure). Hand-implemented (~20 lines numpy; LangChain reference, **not** a dep). **DPP rejected** (O(N³); ≈ greedy MMR at 5–30 candidates). MMR + hub-dedup applied to **both** arms (fair baseline).

### 3.5 Entity-identity rule (false-merge defense; pre-registered)
Canonicalization (§3.6) fixes *fragmentation*, not *false-merge* (your mug vs a stranger's mug). The gate is restricted to entities where text identity is meaningful: **proper nouns, OCR-derived text, visually-distinctive instances.** Generic-noun bridges are computed and reported (provenance-stratified, §8) but **not PASS-eligible** without a visual same-instance check (deferred). **[Decided Loop 1: gate scoped to identity-meaningful entities.]**

### 3.6 Canonicalizer (lightweight; bounded review)
Offline on the frozen manifest **before** any `df`/bridge math: (1) string-normalize + spaCy lemmatize; (2) `rapidfuzz` dedup (ratio ≥90 → most-common form). Embedding-synonym clustering is **cut** (§9 — §3.5 scoping + rapidfuzz cover the gate-eligible subset). Produces a **candidate canonical map** that receives a **human review/override before freeze** (**[Decided Loop 1:** precision over speed**]**) on the **tuning slice only** (§12.4). **The review is bounded** to only canonical forms that can drive a **PASS-eligible** bridge (identity-meaningful, df≥2, clearing cluster floors — tens, not hundreds); the non-eligible long tail is auto-canonicalized unreviewed. The merge rule is **mechanical/pre-registered** (merge only exact-instance synonyms), not taste-driven — neutralizing the forking-paths and time-bottleneck risks. The approved map freezes with the config hash.

### 3.7 Inherited vs replaced (clustering substrate)
| From old §5.1/§5.3 | A1 status |
|---|---|
| `theme_cluster` (≥3 members) | **kept** as the context substrate; params re-specified in §4 (HDBSCAN-first; UMAP only on fallback) |
| folder/time-entropy surprise (§5.4) | **replaced** by §3.2; old code paths must not be invoked |
| `recurring_object` | **subsumed** by the entity bridge (VLM open-vocab, not YOLO) |
The §3.3 floors **override** any conflicting inherited threshold.

### 3.8 Minimum-spread feasibility check (A0-probe analogue)
Compute the **empirical inter-centroid distance distribution on the rater corpus** (the same distribution §3.3's percentile is realized against). Pre-register a **minimum spread** below which `context_distance` is declared inert and the wedge re-scoped. Runs inside the **feasibility pre-gate (§6.1)** — before any scorer/instrument is built.

## 4. Pipeline (components, interfaces, dependencies)

| Unit | Input → Output | Depends on | Test seam | Reuse |
|---|---|---|---|---|
| **Entity extractor** | image → `{entities:[str], ocr_text:[{text,conf,bbox}]}` (frozen JSON) | VLM (val: cloud; prod: local) + `ocrmac` (Apple Vision, macOS-only) | golden manifest fixture (canned OCR JSON) | new |
| **Tag canonicalizer** | raw entities → `canonical_entity` (+ bounded review) | spaCy + rapidfuzz | golden vocab fixture | new |
| **Embedder** | image → CLIP vector (L2-normed) | A0 code | deterministic vectors | `src/extract_clip.py`, `src/device.py` |
| **Context clusterer** | vectors → clusters (≥3 members) | `sklearn.cluster.HDBSCAN(min_cluster_size=3, min_samples=1, cluster_selection_method='leaf', allow_single_cluster=False)` on **L2-normed CLIP (or PCA-50d)**; **UMAP(5d,cosine,min_dist=0,random_state=SEED) only if the no-UMAP partition fails the §6 diversity / §3.8 spread floor** (UMAP is ABI-fragile under `numpy<2` → PCA fallback) | determinism + ≥3-cluster fixture | `src/connections/io.py::load_aligned` |
| **Bridge detector** | `(entity→images)` + `(image→cluster_id)` maps → candidate bridges | plain-data maps (unit-testable, no live clustering) | hand-built fixture | new |
| **Surprise scorer** | bridge → `surprise` (§3.2) | scorer | exact-number + property tests | new (model-free) |
| **Diversity re-ranker** | scored bridges → MMR set | §3.4 | A0-failure fixture | new |
| **Card builder** | bridge → blinded card (`{anonymized_card_id, thumbnail_paths}`; gold flag on the comparison, §5.1a) + display-only label (§5.1) | format parity w/ naive arm | leak/parity tests | `src/connections/rating.py` |

**Deps** (declared in `requirements.txt` / `requirements-dev.txt`; **install + import re-verification under the `numpy<2`/`transformers<5` pins is the FIRST implementation task (§12.10 row 4) — NOT yet performed; none are installed in `.venv` yet**): `scikit-learn≥1.3` (native HDBSCAN), `spacy`+`en_core_web_sm`, `rapidfuzz`; `umap-learn` only if the UMAP fallback is needed. **`statsmodels≥0.14`** (GEE secondary + Wilson) → **requirements-dev (added this pass)**; `scipy` already present (binomtest + Cohen's h); **`pingouin` not used**. **OCR = `ocrmac`** (thin pyobjc wrapper over Apple Vision `VNRecognizeTextRequest`) → frozen `{ocr_text, ocr_conf, ocr_bbox}`, confidence floor (drop `conf<0.5`) in frozen config; `ocrmac`+`pyobjc-framework-Vision` are a **darwin-only optional extra** (macOS-only, §7); the §12.2 extractor test feeds a **canned OCR JSON fixture** so `make verify` stays cross-platform. Scoring path stays **model-free** (§12.1); engine exposed via the `connections` CLI **before** any rating UI (§12.6).

## 5. Experiment — engine vs naive, 2AFC head-to-head

### 5.1 Unit of analysis & pairing
- **One comparison = the unit.** All raters rate the **same frozen set of `N_c` comparisons** (fully crossed) — §5.3.
- **Matched pairing (no shared image):** each comparison pairs an engine bridge with a naive cosine-neighbour group matched on **cluster + recency — NOT identity, NOT aesthetics** (no aesthetic scorer is built, §13; the no-shared-image + same-frozen-manifest guards already block the strongest aesthetic confound). **Deterministic construction (frozen, SEED-driven):** rank engine bridges by `surprise`; in that order **greedily** draw each one's naive partner as the cosine-neighbour group minimizing match-covariate distance **subject to `no shared image_id`**, tie-broken by lexicographic `anonymized_card_id`; a bridge with **no admissible partner is a non-counting leftover**. Compute **realized `N_c`** and the dropped count and write both to `connections.json`; if realized `N_c` is below the §5.4 tier floor, route to the non-gating pilot.
- **Card parity (mandatory):** identical fixed photo count per card; the naive label is produced by a **display-only, post-ranking labeling pass applied IDENTICALLY to both arms** (mode of per-image canonical entities) that **never feeds the naive ranking** (which stays cosine-only, §5.6.2) — same-shape labels, no confound leak; blinded public view exposes only `{anonymized_card_id, thumbnail_paths}` (§5.1a).

### 5.1a Comparison & card schema (frozen)
- **Public comparison** (what the instrument renders): `{comparison_id, gold_trial: bool, cards: [{anonymized_card_id, thumbnail_paths}, {anonymized_card_id, thumbnail_paths}]}` in seed-permuted left/right order — only these keys are exposed (`anonymized_card_id` matches the A0 builder, `src/connections/rating.py`).
- **Never-displayed key:** `{comparison_id, engine_anonymized_card_id, left_right_seed}` (stored separately, §5.2).
- **Rating log row:** `{comparison_id, chosen_anonymized_card_id, gold_trial}`.
- **Leak/parity invariants (tested §12.2#8 / §12.7):** no `naive/random/engine/score/arm` substring in the public object; `intersection(cards[0].image_ids, cards[1].image_ids) == ∅`.
- **GEE long table (§5.3 secondary):** one row per `(rater_id, comparison_id)` over **real** comparisons only, response `engine_chosen ∈ {0,1}`, clustered by `comparison_id`, **not** majority-collapsed (collapse is for the PRIMARY binomial only).

### 5.2 Raters & blinding
- **≥3 raters incl. ≥1 non-photographer**, **blind to the hypothesis and to which arm is the engine.**
- **Owner excluded** from rating his own library (or owner ratings segregated/down-weighted; results reported with and without owner).
- **Blinding-leak safeguard:** arm + left/right order under a **recorded seed**; un-blinding key stored separately, never displayed; if exposed before ratings lock, **re-blind under a fresh seed** per `scripts/reblind_rating.py`.
- **Post-rating manipulation check:** "which card was the engine?" computed on **real comparisons only** (gold excluded); if guess accuracy **≥70% (pre-registered)** → blinding failed → gate **void**.
- **Recruitment (parallel workstream, started now):** over-recruit to **4–5 raters, kept ODD** (tie-free majority vote) to survive attrition; blinding brief + gold instructions written up front; a **2-rater run is a non-gating pilot, never a PASS.**

### 5.3 Statistics (comparison-level; satisfiable AND valid)
The Loop-1 rater-level permutation was **unsatisfiable by construction** (two-sided p-floor 0.25 at 3 raters, 0.0625 at 5; `p<0.05` needs ≥6 unanimous raters) — A0's "inert by construction" mirrored. Corrected design:
- **Fully crossed:** all raters rate the same frozen `N_c` comparisons; collapse the (odd-numbered) ratings per comparison to **one Bernoulli by majority vote** (odd R → no ties). The **comparison is the unit** → no pseudoreplication.
- **PRIMARY:** exact two-sided binomial on engine-majority-wins — `scipy.stats.binomtest(k, N_c, 0.5)`. Satisfiable: `p<0.05` at **21/30 (70%)** or **27/40 (68%)** — reachable for a real effect.
- **SECONDARY/confirmatory:** population-averaged **GEE logistic** on the long (rater×comparison) table, `family=Binomial`, **exchangeable correlation clustered BY `comparison_id`** (`statsmodels.genmod.GEE`) — comparison is the resampling unit (clustering by *rater* explodes the design effect → **forbidden**). Agrees with the binomial as `N_c` grows.
- **Diagnostic only:** per-rater win-rates, **Wilson** CI (`statsmodels … proportion_confint(method='wilson')`), Cohen's h, Fleiss' κ.
- **MDE (binomial):** per the §5.4 tiered plan (power ≈0.84 at `N_c=60`/70%, or ≈0.80 at `N_c=30`/75%); a win-rate materially below the chosen-tier alt is **INCONCLUSIVE, not a fail.**
- Rater-level permutation becomes viable **only at ≥6 raters** (promotable then). *(Optional pre-registered robustness: a Jeffreys beta-binomial rule — PASS iff `P(θ>0.5 | wins)≥0.975` — fires at the same ~70% thresholds and degrades more gracefully at small `N_c`.)*

### 5.4 Power floor (no underpowered formal PASS)
- Sized in **comparisons `N_c`** (the "85–190" figure is deleted — it wrongly assumed independent draws). The `N_c`/alt/power triple is pre-registered as a **two-tier rule, frozen before rating, with the tier selected by the §6.1 *constructible-matched-comparison count* (a value-blind quantity), NOT by results** (verified with scipy; Type-I ≈0.043 at the null):
  - **Primary:** `N_c = 60` at a **70%** minimum-interesting majority win-rate → power **≈0.84**.
  - **Fallback (large-effect-only):** if constructible comparisons fall in **[30, 60)**, `N_c = 30` at a **75%** alt → power **≈0.80**; the result is explicitly labelled "detects only a large effect."
  - **Below 30:** no formal gate — **[Decided Loop 1: enlarge the corpus first]** up to a **pre-registered maximum corpus/effort bound (§6.1)**, else an explicitly **non-gating pilot**, never a PASS.
- Gate-B unlock is conditional on hitting the selected tier's `N_c` **at the frozen §3 floors** — never an exploratory p-value. **Re-tuning §3 floors to hit `N_c` is forbidden.**

### 5.5 Discrimination control (replaces the inoperative 2AFC "ceiling")
In forced-choice, naive win-rate = 1 − engine win-rate, so "naive wins too often" cannot detect instrument failure. Instead: seed **K = 3–5 gold catch-trials** (hand-built obviously-good engine card vs deliberate near-dup naive card) **drawn from the tuning slice, never the rater corpus**; **VOID if raters pick the good card on `< X%` (pre-registered, e.g. ≥90%) of gold trials.** Gold trials carry a `gold_trial` flag and are **ADDITIVE to and excluded from `N_c`** — never pooled into the primary `binomtest`, and excluded from the §5.2 manipulation check (asserted §12.5). A **per-rater attention floor** reuses gold: a rater below `X%` has their ratings dropped. Pin K, X, construction in the frozen config before rating. **Naive winning the *real* comparisons is a KILL, never a void.**

### 5.6 Confound guardrail (non-negotiable; verified as code in §12.8)
1. VLM is a **feature extractor, never the connection engine** — each image blind to the others (model-free import guard).
2. **Same frozen manifests feed both arms;** only the ranking varies. The naive arm reads **zero entity labels** (cosine-only).
3. Manifests + canonical map + config **freeze to disk (SHA-256) before any rating.**
4. **Rate evidence, not prose.**
5. **Hallucination audit: 100% of photos in every PASS-driving bridge** (10% random audit kept only as corpus sanity). Any PASS-driving bridge on a hallucinated/wrong-instance tag is removed and the gate re-evaluated.

### 5.7 Repeat-value probe (included; operationalized)
`novelty(week2) = fraction of week-2 cards whose (canonical_entity, participating-cluster-pair) signature is absent from week-1`; pre-register the floor (e.g. **≥50% non-redundant**) before week-1. **Reported as a secondary metric, not a PASS-blocking gate** **[Decided Loop 1].** Computed deterministically from the two frozen `connections.json` artifacts.

## 6. Corpus

- **Owner's fuller real library (≥500–1000 photos)**, natural form, **no** month-bucketing.
- Folder-decoupling from A0 is **intentionally superseded** (folder-entropy is gone); binding constraint is **bridge yield** vs §5.4.
- **Numeric diversity floor (verified in §6.1):** the HDBSCAN substrate must yield **≥5–6 distinct clusters, each ≥3 members** — else `context_distance` collapses (A0's mega-cluster degeneracy).
- **Privacy:** photos, thumbnails, embeddings, manifests + OCR/VLM output (under `data/`), and the 2AFC instrument HTML (`viz/a1_2afc.html`, covered by the `viz/*.html` glob added this pass) stay **gitignored**; a `git check-ignore` assertion (§12.10 row 5b) guards the PUBLIC repo before any artifact is generated. *(Fixed: the prior literal `viz/rating.html`-only rule would have leaked a new instrument filename.)*

### 6.1 Feasibility pre-gate (FIRST — before building scorer/MMR/verdict/instrument)
The binding risk is **bridge yield**: PASS-eligible bridges must clear ALL §3.3 floors *and* §3.5 identity-meaningfulness simultaneously while §6 needs ≥5–6 clusters — plausibly a small set on a personal library, and `df<0.1·N` **moves with N** so enlarging is not monotone. Therefore, **before** writing scorer/MMR/verdict/canonicalizer-review/instrument: cluster the existing A0 embeddings + a cheap (~$0.20) VLM tag pass on a few hundred photos and **count CONSTRUCTIBLE MATCHED COMPARISONS** — engine bridges that have an admissible **no-shared-image** naive partner clearing parity (§5.1), **not** raw eligible bridges (an eligible bridge whose cosine neighbours all share its anchor yields zero comparisons) — plus run the §3.8 minimum-spread probe and try **HDBSCAN without UMAP first** (§4). **Pass condition: constructible matched comparisons ≥ the selected-tier `N_c` (§5.4).** Pre-register a **maximum corpus/effort bound**; if the owner's full library still cannot reach the lowest tier, declare A1 **INFEASIBLE-as-scoped** (deferred lever: relax §3.5 to admit *verified same-instance* generic-noun bridges) rather than looping enlarge-first unbounded.

## 7. Technology & cost — validation vs product (decoupled)

- **A1 validation:** cloud VLM (Gemini 2.5 Flash or Claude Haiku), one-time owner-consented batch, **~$1**, manifests cached + frozen. Apple Vision OCR on-device via **`ocrmac` (macOS-only**; the rest of the pipeline is cross-platform and OCR is stubbed by a fixture in tests).
- **Shipped product (committed, not built here):** **cloud VLM is an ALLOWED permanent option** [Decided — verification pass: the user accepts permanent cloud cost]; a **local-only VLM remains a first-class alternative** for privacy-sensitive users. **If cloud is used in-product it requires explicit per-user consent + a zero-retention / no-train API tier** (user photos leave the device — this is the privacy tradeoff the user has accepted). The cloud-vs-local default and model choice are deferred to Gate B.
- **Confound stratification (A1 validity, independent of the product VLM choice):** PASS-driving bridges are **stratified by provenance** (generic object vs proper-noun/landmark/brand/OCR text) to confirm the A1 win is **the recurring-entity wedge, not the VLM's world knowledge**; a world-knowledge-carried win is labelled a **VLM-capability result**, not a wedge PASS (§8 crit 6).
- **DeepSeek-OCR rejected** (document tooling, OOD for scene text, 6.3GB, MPS-friction).
- **Cloud candidates evaluated (provenance):** OpenAI GPT-4o vision, Google Gemini 2.5 Flash, and Anthropic Claude Haiku were all assessed; **Gemini Flash / Claude Haiku chosen for A1 validation** (cost + data-policy). **[Sign-off resolved]** cloud is an **allowed permanent product option** (user accepts the cost); privacy handled via explicit consent + a no-train tier, with local-only kept as the alternative.

## 8. Success criteria / the gate

A1 **PASSES** iff, on the pre-registered run (all thresholds frozen on a held-out tuning slice before any rated card exists — the §3.3 percentile is frozen as a scale-free **rank P** and *realized* on the rater corpus, a documented §12.4 exception):
1. the **comparison-level exact binomial (§5.3)** on majority-vote engine wins is **p<0.05** (GEE-by-comparison concurs; Wilson CI + Cohen's h + κ reported as diagnostics); **and**
2. **`N_c` ≥ the selected-tier power floor (§5.4)** at the frozen §3 floors (never an exploratory p); **and**
3. the **gold-pair discrimination control (§5.5)** holds and the **manipulation check (§5.2)** shows no blinding failure; **and**
4. **anti-singleton:** ≥2 **distinct anchor entities** (disjoint/<50%-overlapping photo sets, ≥1 differing cluster), each winning **≥K comparisons (K≥2)**, with the **hub-concentration ceiling** respected; **and**
5. the **100% hallucination audit (§5.6.5)** of PASS-driving bridges is clean; **and**
6. the result is **not solely carried by the VLM's world knowledge** (proper nouns / landmarks / brands) rather than the recurring-entity wedge — PASS-driving bridges are provenance-stratified (§7); a world-knowledge-carried win is labelled a **VLM-capability result**, not a wedge PASS.

**Secondary, reported (non-gating):** novelty-decay (§5.7); 2-cluster vs ≥3-cluster fraction; per-entity win breakdown; κ; GEE estimate.

**KILL** if naive wins the real comparisons. **INCONCLUSIVE** if underpowered or `p` between. Only a genuine significant PASS at the powered `N_c` unlocks **Gate B**.

## 9. Explicitly NOT doing (YAGNI)

Faces (deferred), DeepSeek-OCR (skip), folder/time entropy (dropped), LLM-as-connection-engine (rejected — confound), random control (dropped), DPP (MMR suffices), embedding-synonym clustering (**cut** — §3.5 scoping + rapidfuzz cover the gate-eligible subset), **Playwright e2e (cut** — leak check stays a data-layer unit test; deferred to Gate B), mixed-effects GLMM-as-code (deferred — **GEE-by-comparison is the in-scope secondary**), product UI / local-VLM path / multi-user infra (Gate B), generic-noun same-instance verification (deferred).

## 10. Open risks → where closed

| A0 / new failure mode | Closed by |
|---|---|
| surprise inert (`≡1.0`) | normalized formula §3.2 + minimum-spread probe §3.8 + property tests §12.3 |
| **gate unsatisfiable-by-construction** | **comparison-level binomial §5.3 + stat-power pre-flight simulation §12.3b** |
| rarity term dominates | **fixed theoretical bounds (rarity/logN, dist/2) §3.2** + "df=2 can't outrank distant df=4" test §12.2 |
| normalization voids pre-registration | fixed bounds (run-invariant) §3.2 |
| entity fragmentation | canonicalizer §3.6 |
| entity false-merge | §3.5 identity scoping + provenance stratification §8 |
| 2-cluster / over-split near-dup | ≥3-cluster-or-percentile rule §3.3 + merge/split sensitivity §12 |
| hub flooding (2→8/15) | MMR §3.4 + hub-concentration ceiling §3.3 / §8 (crit 4) + both-arms dedup |
| underpowered "near-miss PASS" | comparison power floor §5.4 + MDE honesty §5.3 |
| pseudoreplication | **comparison-level majority-vote binomial + GEE-by-comparison §5.3** |
| garden-of-forking-paths | held-out tuning slice + frozen config hash §5.4/§12.4 + mechanical canonical-merge rule §3.6 |
| arm un-blinding (label/anchor) | display-only symmetric label + no-shared-image rule §5.1 + manipulation check §5.2 |
| blinding leak | §5.2 safeguard + re-blind |
| owner leniency / demand chars | owner excluded §5.2; raters blind to stakes |
| VLM does the magic | feature-extractor guardrail §5.6 + provenance stratification §7/§8 |
| cluster instability | HDBSCAN(`leaf`) + determinism contract §12.4; UMAP only on fallback w/ PCA backup |
| bridge yield < power | feasibility pre-gate §6.1 + bounded enlarge-first + INFEASIBLE-as-scoped exit |

## 11. (reserved)

*See §12 Verification and §13 Decision Log.*

## 12. Verification

> First-class, pre-implementation. Every item is a *gate the implementation plan must satisfy* before A1 collects a rating. Unit/property/determinism/stat-power gates are **code** (CI-runnable); the manual gate is a **human checklist** on the owner's real corpus. N/A items listed with reasons.

A1 inherits the A0 harness: ruff (`E,F,I`) + `ruff format --check`, `mypy` (py3.10, `ignore_missing_imports`), `pytest` (`pythonpath=["."]`), the `make verify` GATED allow-list. **No new test runner, no new layout** — A1 adds `src/connections` modules and `tests/test_a1_*.py` discovered only after they are added to GATED, `[tool.mypy].files`, and the explicit `pytest` list (§12.9).

### 12.1 Test taxonomy & tooling
| Layer | Tool | Scope | Runs in |
|---|---|---|---|
| Unit (per §4 stage) | `pytest` | one stage, golden fixtures, no model load | `make verify` |
| Property-based | `hypothesis` (in `requirements-dev.txt`) | surprise-formula invariants | `make verify` |
| Determinism | `pytest` | same input → same cards + identical manifest hash | `make verify` |
| Stat-power pre-flight | `pytest` + numpy | frozen verdict on simulated tables: null Type-I ≤5%, alt power ≥80% | `make verify` |
| Confound | `pytest` | both arms ate same frozen manifests; hub-dedup both arms | `make verify` |
| Stat-gate logic | `pytest` | binomial verdict + gold-pair void + anti-singleton on known wins | `make verify` |
| Leak check (data-layer) | `pytest` | 2AFC HTML string: no arm/score leak; no shared image_id across cards | `make verify` |
| CLI | `pytest`+`subprocess` (`tests/test_connections_cli.py` pattern) | `connections` payload + evidence digest | `make verify` |
| Static | `ruff`, `mypy` | A1 modules + tests | `make verify` |

**Model-free guarantee:** scoring/ranking modules (`bridge`, `surprise`, `diversity`, `arms`, A1 verdict) import without `torch` — subprocess `assert 'torch' not in sys.modules` (mirrors `test_arms_module_is_model_free`). VLM/CLIP/canonicalizer/OCR code lives behind the extractor/embedder seam, never imported by the scoring path. **No Playwright** (cut, §9) — the only load-bearing e2e assertion (no arm/score leak) is covered at the data layer.

### 12.2 Unit tests, mapped to §4 units
Golden-fixture tests asserting **behavior through public interfaces**; hand-built numeric fixtures — no real images/network/weights in `make verify`.
1. **Entity extractor** — VLM JSON + **canned OCR JSON fixture** → frozen schema (`{entities, ocr_text:[{text,conf,bbox}]}`); `conf<0.5` dropped; garbage → empty not crash; a known hallucinated tag preserved verbatim (the 100% PASS-bridge audit §12.8 is the catch). VLM/OCR accuracy not asserted here.
2. **Tag canonicalizer** — golden vocab: `mugs→mug`, `cofee mug→coffee mug`; deterministic & order-stable; canonical form is what `df(e)` uses; the **mechanical merge rule** (exact-instance only) is what the bounded review applies.
3. **Embedder** — L2-normed rows, zero-vector-safe, deterministic.
4. **Context clusterer** — ~30 synthetic vectors, 3 blobs (fixed seed): HDBSCAN(`leaf`,`min_cluster_size=3`) on L2-normed vectors recovers ≥3 clusters; every cluster ≥3 members; noise (`-1`) excluded from membership; same input → same partition; centroids over members only.
5. **Bridge detector** — fixture (`mug∈{0,2}`, `sky∈all`, `vase∈{1}`): `mug` emitted (≥2 distinct clusters), `vase` not; carries cluster ids + `image_id`s; takes **plain-data maps**.
6. **Surprise scorer** — exact numbers with **fixed bounds**: `surprise = (rarity/logN)×(dist/2)`, 6 dp; `df≥2` + `df≥0.1·N` ceiling fire; **"df=2 cannot outrank a far-more-distant df=4."**
7. **Diversity re-ranker** — seeded with the **exact A0 failure** (2 hubs for 8/15): MMR returns no ≥2 cards dominated by one hub/cluster-pair; top-surprise wins position 1; respects `top_k`; deterministic.
8. **Card builder** — **format parity**: same key set in the blinded view (`{anonymized_card_id, thumbnail_paths}`, §5.1a); no arm/score/label/id-structure leak; **no `image_id` in both cards of a comparison** (`intersection==∅`); display-only label produced by the **arm-symmetric** labeling fn.

### 12.3 Property-based invariants (Hypothesis) — `tests/test_a1_surprise_props.py`
monotone ↑ as `df`↓; monotone ↑ in `context_distance`; bounded & non-negative, **no NaN/inf even on a single-candidate/all-equal pool** (fixed bounds have no pool denominator → the Loop-1 div-by-zero is gone); near-identical contexts → surprise→0; `df→N` → surprise→0; degeneracy floors are **total**.

### 12.3b Stat-power pre-flight (catches the unsatisfiable-gate class in code) — `tests/test_a1_statpower.py`
Before any human rates, run the **frozen verdict** on simulated rating tables at the §5.4-selected tier: a **null** table (`Bernoulli(0.5)`) must NOT PASS in **≥95%** of 1000 sims (Type-I ≤5%); an **alternative** at the tier's minimum-interesting majority win-rate must PASS in **≥80%** (power). **Both pre-registered tiers (60/70%, 30/75%) are verified to clear the ≥80% floor; the dispreferred 30/70% triple fails this pre-flight at ~0.59 power — which is exactly the failure this test exists to catch.** This is the statistics analogue of the §3.8 minimum-spread probe and would have caught the Loop-1 unsatisfiable gate before recruiting raters.

### 12.4 Determinism & pre-registration artifact
- **Single master `SEED`** to clusterer (+UMAP `random_state` if used), MMR, card permutation; per-trial `random.Random(SEED+trial_index)`; never global `np.random`.
- **Frozen config block** (all §3 thresholds, HDBSCAN params, rarity floor, `0.1·N` ceiling, **hub-concentration ceiling C=40%**, MMR λ, percentile **rank P**, naive top-k, OCR conf floor, gold K/X, **tiered `N_c`/alt/power triple §5.4**) + **frozen canonical map** (post bounded review).
- **Manifest hash = pre-registration commit:** SHA-256 over `(sorted canonical manifests, embeddings.npy, embedding_index.json, frozen config)` in `connections.json`. The commit adding hash + frozen config **is** the pre-registration artifact. Atomic writers from `src/io_utils.py`.
- **Held-out tuning slice:** thresholds + canonical map tuned/frozen on a tuning slice never inspected during rating. **Documented exception:** the §3.3 percentile *rank* P is frozen on the tuning slice but *realized* against the rater corpus's own distance distribution (scale-free rank leaks no per-bridge value; §3.8 spread probe uses the same distribution).
- `tests/test_a1_determinism.py` — full pipeline twice on a fixture → byte-identical `connections.json` (sans `generated_at`) + identical hash.

### 12.5 Statistical-gate logic — `tests/test_a1_verdict.py`
A **new** A1 verdict (A0's `compute_gate_a_verdict` bakes in N=15/down-match<10 — not reused). Over known majority-vote tallies, assert **PASS / KILL / INCONCLUSIVE** (plus the **void** outcome from gold-pair / manipulation-check failure) fire deterministically: **PRIMARY `scipy.stats.binomtest(k, N_c, 0.5)`** (`p<0.05` at 21/30, not at 17/30≈57%); **GEE-by-comparison** concurs (fit on the §5.1a long table; assert intercept sign/significance on a known table); **gold-pair void** (gold flagged-out of `N_c` and of the manipulation check); **anti-singleton**; **MDE honesty** (a win-rate materially below the tier alt → INCONCLUSIVE). novelty-decay unit test over two fixture card sets.

### 12.6 CLI-before-UI
Extend the `connections` subcommand to print per surfaced bridge: canonical label, `rarity`, `context_distance`, `surprise = (rarity/logN)×(dist/2)`, cluster ids, member `image_id`s; `--limit N` dev loop; intermediates `jq`-readable. Tests: writes payload + hash (exit 0); prints evidence ≥1 bridge; missing inputs → non-zero exit.

### 12.7 Rating instrument (no Playwright)
The instrument is the **2AFC** (§5), replacing A0's per-card log; the A1 log row is `{comparison_id, chosen_anonymized_card_id, gold_trial}` (§5.1a). Leak/parity verified at the **data layer** (`tests/test_a1_rating.py`, extending `tests/test_connections_rating.py`'s `anonymized_card_id` substring leak tests to the 2AFC comparison object): no `naive/random/engine/score/arm` substrings; `intersection(cards[0].image_ids, cards[1].image_ids)==∅`. Instrument HTML is written to **`viz/a1_2afc.html`**, covered by the `viz/*.html` gitignore glob (the literal `viz/rating.html` rule alone would NOT have ignored a new filename — verified by the §12.10 row 5b `git check-ignore` assertion). Manual e2e is a single §12.10 checklist item (open page, 3 trial clicks, one reload, confirm persistence, console clean).

### 12.8 Confound verification — `tests/test_a1_confound.py`
- **Same-frozen-manifest:** engine + naive built from the same loaded manifest+embeddings in one run; recorded hashes equal; **naive arm reads zero entity labels**. Mismatch → fail → void.
- **Hub-dedup both arms:** on the A0-failure fixture, neither arm returns ≥2 cards anchored on one photo/cluster-pair.
- **Arm-symmetric labeling:** the display-only label fn is called with identical signature for both arms; label length/POS distribution does not differ by arm.
- **VLM-is-feature-extractor:** enforced by the §12.1 model-free guard.

### 12.9 Gate wiring (or it bypasses CI)
`make verify` runs a **hand-maintained** list gating only `src/connections / device.py / image_meta.py / preflight.py`. New A1 code is invisible until: (1) A1 paths in `GATED` (ruff); (2) A1 module+test paths in `[tool.mypy].files`; (3) each `tests/test_a1_*.py` in the explicit `pytest` list. New deps (`scikit-learn≥1.3`, `spacy`+`en_core_web_sm`, `rapidfuzz`, `statsmodels≥0.14`; `umap-learn`/`ocrmac`/`pyobjc-framework-Vision` optional) re-verified to install under `numpy<2`/`transformers<5`; `scipy`+`statsmodels` confirmed importable in the verdict path.

### 12.10 Final Manual Verification gate
Run **once**, by a human, on the owner's real corpus, immediately before ratings.

| # | Check | How | Pass condition |
|---|---|---|---|
| 0 | **Feasibility pre-gate** | §6.1: cluster A0 embeddings + cheap VLM tag pass; count **constructible matched comparisons**; run §3.8 spread probe | constructible matched comparisons **≥ selected-tier `N_c`** **and** spread ≥ minimum, else enlarge (bounded) or declare INFEASIBLE |
| 1 | Lint+format | `ruff check $(GATED) tests && ruff format --check` | clean |
| 2 | Types | `mypy` (A1 in `[tool.mypy].files`) | no errors |
| 3 | Full suite | `make verify` (unit+property+determinism+**statpower**+confound+verdict+leak+CLI) | green |
| 4 | Deps under pins | fresh install sklearn/spacy/rapidfuzz/statsmodels (+ocrmac on macOS) | resolves under `numpy<2`, imports OK |
| 5 | Manual rating-page smoke | open the gitignored 2AFC page | loads; 3 trial clicks register; reload persists; **console clean** |
| 5b | Privacy gitignore assertion | `git check-ignore viz/a1_2afc.html data/<manifests>` before generating any artifact | all ignored (non-empty output); CI fails otherwise |
| 6 | Payload vs spec | open `connections.json`; diff keys/metrics vs §3–§4 | `surprise = (rarity/logN)×(dist/2)` per bridge; `schema_version`, frozen `params` (incl. rank P, gold K/X), **hash** present; card shape == naive |
| 6b | Canonical-map review | human review/override of PASS-eligible canonical forms (tuning slice; mechanical merge rule) | approved + frozen with config hash before any rated card (§3.6) |
| 7 | Real-data dry run | `connections` on ≥500–1000-photo library → frozen manifests + cards; commit hash | completes; manifests + json written; **hash committed = pre-registration** |
| 8 | Corpus diversity floor | inspect cluster count/sizes | **≥5–6 clusters each ≥3 members** (§6) |
| 9 | Manual sample read | eyeball thumbnails via CLI digest | genuine cross-context recurring entities, not near-dups/hallucinations |
| 10 | 100% PASS-bridge audit | tags vs visible content for every PASS-driving bridge | no hallucinated/wrong-instance tag drives a bridge (§5.6.5) |
| 11 | Anti-degeneracy spot-check | per-entity win breakdown | ≥2 distinct bridges eligible; hub-concentration under ceiling (§3.3 / §8 crit 4) |

**N/A (justified):** Playwright/cross-browser/responsive/a11y (cut — single-rater throwaway tool, data-layer leak test + manual smoke suffice; product UI is Gate B); load/perf/concurrency (batch, single-user, ≤1000 photos); local-VLM path tests (A1 validates with cloud; scoring tested at the manifest seam); faces (deferred §9); mixed-effects GLMM-as-code (GEE-by-comparison is the in-scope secondary §5.3).

## 13. Decision Log

| Decision | Options considered | Choice | Rationale |
|---|---|---|---|
| Core "surprise" mechanism | folder/time entropy (A0); LLM-as-engine; rarity × context_distance over CLIP clusters | `surprise = rarity_norm × dist_norm` (fixed bounds; `df≥0.1·N` ceiling) | A0 entropy degenerate; maps to validated serendipity = unexpectedness × relevance (Adamopoulos & Tuzhilin 2014; arXiv:2308.06368) |
| Surprise normalization | per-pool min-max (Loop 1 — **verified div-by-zero + run-incomparable**); z-score; log; **fixed theoretical bounds**; within-pool rank | **fixed bounds: rarity/log N, dist/2** (product kept; rank = non-frozen diagnostic) | Loop 2: per-pool min-max voids the frozen-percentile/spread/novelty/hash pre-registration and re-creates rarest-tag dominance; fixed bounds are run-invariant, outlier-immune, NaN-free |
| Primary statistic & unit | pooled binomial (pseudoreplication); rater-aggregate + permutation (Loop 1 — **verified unsatisfiable: p-floor 0.25 @R=3**); ≥6-rater test; comparison-level fully-crossed majority-vote exact binomial | **comparison-level majority-vote `scipy.stats.binomtest`**; secondary **GEE logistic clustered by `comparison_id`**; per-rater/κ diagnostic; rater-permutation promotable @≥6 raters | Loop 2 (verified w/ scipy): rater-level test can't reach p<0.05 at ≥3 raters (A0's failure mirrored); binomial reaches p<0.05 at 70%@30 / 68%@40; majority-vote kills pseudoreplication; rater-clustering explodes the design effect |
| Entity scope | faces+objects+OCR; objects+OCR; objects only | objects/places + OCR; **gate = identity-meaningful entities**; faces deferred | §3.5 prevents generic-noun false-merge; OCR cheap on-device |
| Entity resolution | none; lemmatize-only; +fuzzy; +embedding-cluster; LLM pass | spaCy lemmatize + rapidfuzz → **bounded human review (PASS-eligible forms only; mechanical merge rule)**; embedding-cluster cut | Decided Loop 1; Loop 2 bounds the review to neutralize forking-paths + bottleneck |
| Clustering | HDBSCAN on 512-d cosine; UMAP→HDBSCAN; k-means; **HDBSCAN on L2/PCA first, UMAP on fallback** | **HDBSCAN(`leaf`,`min_cluster_size=3`) on L2-normed CLIP (PCA-50d/UMAP only if diversity/spread floor fails)** | Loop 2 YAGNI: UMAP is ABI-fragile under `numpy<2` (broke once, commit bedad08); add only if needed |
| Naive-arm label & parity | empty/generic label (tell); canonicalize naive (breaks confound); shared anchor (tell); **arm-symmetric display-only label + no shared image** | **display-only post-ranking labeling identical both arms; forbid shared `image_id` across cards** | Loop 2: `build_naive_arm` reads zero labels so the Loop-1 "dominant tag" was unimplementable without leak; closes the structural anchor tell |
| VLM placement | connection engine vs blind per-image extractor | feature extractor only, blind per-image | §5.6 — multi-image VLM could pre-compute connections (fatal confound) |
| Validation vs product VLM; OCR | cloud (Gemini/Haiku) vs local (Qwen2.5-VL); DeepSeek-OCR; **Apple Vision via `ocrmac`** | cloud for A1; local committed-not-built; **OCR = `ocrmac` (macOS-only, fixture-stubbed)**; DeepSeek rejected | §7 — cloud fast/cheap to validate; egress ruled out for product; DeepSeek OOD for scene text |
| Cloud in the PRODUCT (vs local-only) | local-only on privacy; **cloud allowed (user accepts permanent cost)** | **[Sign-off] cloud allowed as a permanent product option; local-only kept as a first-class alternative; in-product cloud requires explicit consent + a zero-retention/no-train tier** | User accepts permanent cloud cost (T2); privacy handled via consent + no-train tier, not an absolute local-only bar; A1 validation unchanged (cloud, one-time). OpenAI/Gemini/Claude all evaluated |
| Diversity re-rank | MMR; DPP; SMMR | MMR λ=0.5, entity-overlap sim, both arms | DPP O(N³)/no lib, ≈ greedy MMR at 5–30 candidates; kills A0 hub flooding |
| Corpus & power | month-bucketed (A0); enlarge-first vs non-gating pilot vs lower-bar | real library ≥500–1000, **enlarge first up to a pre-registered max bound, else INFEASIBLE-as-scoped**; ≥5–6-cluster floor; sized in **`N_c≥30`** | Decided Loop 1; Loop 2 bounds enlarge-first + adds the §6.1 feasibility pre-gate; binding constraint is bridge yield |
| Discrimination control | naive-wins-too-often (A0, inoperative); **gold-pair** | gold-pair (K=3–5, X≥90%, additive+flagged-out of `N_c`); naive-wins-real = KILL | 2AFC makes naive-rate=1−engine-rate; gold pairs detect instrument failure without biasing the primary |
| Repeat-value probe | PASS-gate; secondary metric | **secondary (non-gating)**, operationalized (≥50% non-redundant) | Decided Loop 1; removes 1-week serial dependency from the spike's critical path |
| Verification harness | reuse A0 3-arm rating; **new 2AFC + pre-reg + golden/property/statpower/confound + data-layer leak test (no Playwright)** | new 2AFC instrument + new verdict fn + determinism/hash pre-reg + stat-power pre-flight + gate wiring | A1's gate differs from A0's; determinism makes the run pre-registerable; stat-power pre-flight catches unsatisfiable gates in code |
| `N_c`/alt/power triple | (30,70%) — **VERIFIED UNSATISFIABLE** (power ≈0.59, fails own §12.3b pre-flight); (60,70%); (30,75%) | **two-tier: primary `N_c=60`@70% (power ≈0.84); yield-fallback `N_c=30`@75% (≈0.80); tier chosen by the value-blind §6.1 count, frozen pre-rating** | Loop 3 — the original triple failed the very pre-flight that exists to catch unsatisfiable gates; the tier is selected by a value-blind quantity, so it is legitimate pre-registration, not a forking path |
| Aesthetic match covariate | keep (needs an unbuilt aesthetic scorer = new component+dep+test); cheap proxy; **drop** | **DROP — match on cluster + recency only** | Loop 3 — no scorer defined/budgeted; building one is structural scope unjustified for a spike; the no-shared-image + same-frozen-manifest guards already block the strongest aesthetic confound |
| Engine→`N_c` matching algorithm | implicit (non-deterministic — breaks §12.4); **greedy under SEED**; optimal bipartite | **greedy: rank bridges by surprise, draw the no-shared-image naive partner minimizing covariate distance, lexicographic tie-break; unmatched = non-counting leftovers; recompute realized `N_c`** | Loop 3 — deterministic + implementable at 5–30 candidates and satisfies the §12.4 byte-identical contract; optimal matching adds no decision value at this scale |
| Comparison/card field naming | introduce `card_id` (touch A0 code); **keep A0's `anonymized_card_id`** | **keep `anonymized_card_id`; align the spec to it** | Loop 3 — `src/connections/rating.py` + `tests/test_connections_rating.py` already emit/assert it; aligning the spec avoids touching working, tested A0 code A1 reuses |

---
*Loop log:*
- *Loop 1 (2026-06-20) — maker (repo patterns + industry research + verification design) + checker (stats/confound/hygiene); 7 must-fix + 7 should-fix + 10 recs applied.*
- *Loop 1 forks resolved — enlarge-corpus-first; gate scoped to identity-meaningful entities; repeat-value = secondary; canonicalization = auto + bounded manual map review.*
- *Loop 2 (2026-06-20) — maker-checker (logic/stats + resource/scope + residual-gap); `converged:false`. Direction-changing fixes applied: comparison-level binomial primary (Loop-1 rater test was unsatisfiable @3 raters), fixed-bound normalization (per-pool min-max voided pre-registration), feasibility pre-gate first, cut Playwright + UMAP-by-default, naive-label/anchor leak closed, OCR=ocrmac, statsmodels added, stat-power pre-flight added.*
- *Loop 3 (2026-06-20) — maker-checker (consistency audit + significance-bar adversary + residual maker); **`converged: true`** (no structural items). Applied consistency reconciliations: tiered `N_c`/alt/power (original (30,70%) failed the spec's own §12.3b pre-flight at ~0.59 power), deterministic matching algorithm, constructible-matched-comparison feasibility count, frozen §5.1a comparison/card schema, `anonymized_card_id` alignment with A0 code, pinned hub-concentration ceiling C=40%, dropped aesthetic covariate, dropped stray TUNE state, §8.4→§8 ref fix.*
- ***Convergence (significance rule): the spec has converged*** — no remaining item changes architecture/stack/tool/mechanism/experiment; remaining work is implementation. **Status → implementation-ready.***
- *Verification pass (2026-06-20) — independent 3-auditor coverage check (spec-content + process-via-git + adversarial gap-hunter): **no design gaps**. 2 must-fix repo/spec-assertion mismatches FIXED — `viz/*.html` gitignore glob + clutter ignored (`git check-ignore` confirmed); `statsmodels` added to requirements-dev and A1 deps declared with install-verify marked pending. Recorded: faces "do both" commitment, OpenAI-evaluated provenance. **6 literal-ask divergences surfaced for user sign-off** (entropy replaced; folder/time entropy dropped; corpus time-decoupling dropped; ≥40–50/arm → tiered `N_c`; Playwright cut; cloud-for-product ruled out despite cost-openness).*
- *Sign-off (2026-06-20): tiered `N_c` **CONFIRMED**; Playwright cut **ACCEPTED**; **cloud ALLOWED as a permanent product option** (reverses the earlier local-only-for-product ruling — §7/§8/§13 updated); the other 3 divergences (entropy / folder-entropy / corpus-decoupling) confirmed as already-approved via the brainstorm. **All requirements covered; no open gaps; design phase closed.***
