# A1 design amendment — Visual same-instance channel + provenance taxonomy (rev 2, 2026-06-21)

**Status:** design, pending review. Rev 2 incorporates a multi-subagent research pass (codebase patterns, industry methods, verification engineering) and an adversarial end-to-end coherence/gap/feasibility/validity verification against the real codebase (21 material findings). Provenance of recommendations is in Appendix A.
**Amends:** `docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md` (the A1 spec): §3.2/§3.3 (correctness), §3.5 (identity), §7/§8-crit-6 (provenance/world-knowledge), §12 (verification). Anything not restated is inherited unchanged.

## 0. Why this amendment exists

A mid-build Checker found the A1 gate **unsatisfiable for a *wedge* PASS by construction**: PASS-eligibility ⟺ identity-meaningful ⟺ provenance ∈ {`proper_noun`, `ocr_text`} ⊆ `WORLD_KNOWLEDGE_BUCKETS`, so §8-crit-6 re-labels any win a "VLM-capability result." The channel that carries a genuine non-world-knowledge wedge win — recurring **visually-distinctive same instances** ("your mug, not a stranger's mug") — was deferred. Both corrected smokes confirmed it (VLM-only → 0 PASS-eligible; +OCR → 1, a false positive from a capitalized demonym).

**Decision (human, 2026-06-21):** build the deferred same-instance check **(b)** and adjudicate `ocr_text` out of world-knowledge **(c)**.
**Inherited constraints (preserved):** the A1 engine is **torch-free**; the model-free scoring path stays model-free; cloud VLM/OCR live only behind injected, lazy-imported, never-CI-tested seams.

## 1. Scope

- **Objects only.** Faces and places remain deferred.
- **Validation-only.** The verifier is a one-time, owner-consented, frozen offline batch (§7 of the parent spec). Product realization is Gate-B.

## 2. Provenance taxonomy (replaces §3.5/§7 bucketing)

Provenance is decided **per bridge**, not per entity string (E2E-C1: after clique-restriction one entity can yield a *promoted* clique bridge and a *leftover* bridge; an entity-keyed classifier cannot distinguish them and would falsely promote the leftover, re-opening the false-merge the verifier exists to defeat).

| Provenance | PASS-eligible? | World-knowledge (crit-6)? | Decided by |
|---|---|---|---|
| `visual_instance` *(new)* | **Yes** | **No** | `verify_bridges` stamping a clique-restricted Bridge (§3) |
| `ocr_text` | Yes | **No** *(carved out — (c), §6)* | distinctiveness gate **AND** read off the image |
| `proper_noun` | Yes | **Yes** | distinctiveness gate **AND** VLM-named (not in OCR set) |
| `generic` | No (unless promoted) | n/a | fails the distinctiveness gate |

- `WORLD_KNOWLEDGE_BUCKETS` = `{proper_noun, landmark, brand}` (`ocr_text` removed; `visual_instance` never a member).
- `identity_meaningful` ⟺ provenance ∈ `{visual_instance, ocr_text, proper_noun}`.
- **Exact predicates** (resolving E2E-C-med1, E2E-gap-distinctiveness): for a string-derived bridge, `provenance` = `ocr_text` iff `canonical.lower() ∈ admissible_ocr_terms ∧ distinctiveness_gate(canonical)`; else `proper_noun` iff `distinctiveness_gate(canonical)`; else `generic`. `visual_instance` is never produced here — it is stamped only by `verify_bridges` on the restricted Bridge it emits, and `score_all` honors that stamp rather than recomputing (§5).
- **Distinctiveness gate** (one mechanism, frozen, model-free — replaces the bare capitalization test): `distinctiveness_gate(s)` is True iff `s` has **≥1 capitalized token** that is **not** in any of three **frozen** exclusion sets: (i) **common words** — `wordfreq.word_frequency(token,'en') ≥ FREQ_CUTOFF` (default `1e-5`; `wordfreq` is a frozen lookup table, not a model — torch-free, deterministic, hashable by version); (ii) a **curated demonym/adjective list** (`Indian`, `French`, …); (iii) a **curated document/UI-field list** (`Flight`, `Date`, `Boarding Pass`, `Amount`, …). Per-token semantics: a multi-token phrase passes iff at least one of its capitalized tokens survives all three exclusions (so `traditional Indian saree` → all capitalized tokens excluded → fails → `generic`; `Little Kook` → `Kook` survives → passes). spaCy **NER is explicitly NOT used** (empirically unreliable on decontextualized phrases, already rejected in Task 8a). `wordfreq` version + both curated lists are frozen into the pre-registration hash (§4, §6).
- **`ocr_text` carve-out is a binding, argued decision** (E2E-val-crit6, promoting §8's flagged risk): on-scene physical text *read off the image* is evidence the photographer/scene produced, not the VLM's world-knowledge recall of a named landmark — so it is wedge-eligible and **not** world-knowledge under §8-crit-6's own enumeration ("proper nouns / landmarks / brands"). The claim is narrowed: only **on-scene physical text** qualifies (already enforced by the OCR admissibility + watermark/document exclusion, §4).

## 3. The same-instance verifier (`same_instance.py`, new model-free module)

**Candidate set + cost cap.** Only `generic` bridges that clear the detection floor (≥2 clusters, ≥3 members/cluster, under `common_ceiling`). At most `MAX_VERIFY_CANDIDATES` bridges by descending `surprise` then `df`; truncation is **logged** (no silent caps). **Cost model (honest):** total verify calls ≈ `Σ_bridges [ C(m,2) clamped to MAX_VERIFY_PAIRS_PER_BRIDGE ] × 2` (the ×2 is the mandatory position-swap). Each call sends two images downscaled to ≤512px at `detail:low` (reusing the extraction backend's pattern), so per-call cost is small; the caps bound the worst case. On the real ≥500–1000 corpus expect low-thousands of calls (single-digit dollars), not "cents" — pre-register the caps with the budget in mind.

**Representative selection (deterministic).** For each cluster the representative is the entity-containing image minimizing **cosine distance (`1−dot`) to the L2-normalized cluster centroid** (same `embeddings.npy` the engine uses), distances **rounded to 6 dp** before a lexicographic `image_id` tiebreak (E2E-gap-rep). Seeded, reproducible, pinned in a determinism test.

**Edge predicate — symmetrized (position-swap).** For an unordered cluster-representative pair, call `verify_fn` in **both orders** (`(a,b)` and `(b,a)`); an **edge exists iff both directions return `same_instance=True` with `confidence ≥ τ`** (industry: VLM judges flip verdict ~33% on order swap — symmetrization is mandatory, not optional). This replaces the ambiguous "unanimity" phrasing (E2E-gap-edge).

**Clique selection — deterministic total order.** Build the graph over the m cluster-representatives with the symmetric edges above; take the **largest mutually-same-instance clique with ≥2 clusters**. Ties broken by a **frozen total order** (E2E-val-tiebreak): (1) max recomputed `context_distance`; (2) lexicographically smallest sorted `cluster_ids` tuple; (3) smallest sorted `image_ids`. No clique ≥2 → not promoted.

**Promotion = a new restricted Bridge (the only write-path).** `Bridge` is frozen and `detect_bridges` sets `identity_meaningful=False` for generics, so promotion cannot mutate (E2E-C2/H-writepath). `verify_bridges` **emits a brand-new frozen `Bridge`** restricted to the clique: `cluster_ids` = clique clusters; `image_ids` = the entity's images **within** those clusters (this is the verified evidence set the card builder renders, E2E-gap-Nc); `df` = count of those images (**noise-cluster images excluded**, consistent with detection, E2E-C3); `identity_meaningful=True`. It **replaces** the generic candidate in the bridge list. Provenance is carried per-bridge via a `{(entity, frozenset(cluster_ids)) → 'visual_instance'}` stamp that `score_all` honors (§5). **`verify_bridges` restricts footprint only; `score_all` remains the single owner of the §3.2 surprise formula** — so df/`context_distance` are recomputed automatically when the restricted Bridge flows through (E2E-low-ownership, resolving the "impossible recompute" concern).

**Promotion ⇒ identity, not surprise.** A promoted bridge must still clear the §3.2/§3.3 surprise eligibility. Verification defeats false-merge; surprise defeats boringness.

**`verify_fn` contract (injected seam — matches `vlm_fn`/`ocr_fn`).** `VerifyFn = Callable[[Path, Path, str], dict]` → `{same_instance: bool, confidence: float, reason: str, distinguishing_features: str}`. The `distinguishing_features` field forces the model to articulate *perceptual* discriminators (wear, markings) rather than category membership — a category-only answer is a negative signal. A pure `parse_verify_response` (malformed → `same_instance=False`, never raises). The lazy cloud backend `verify_same_instance` sends **both full images** downscaled to ≤512px at `detail:low` (no crops → no detector → torch-free), `temperature=0` documented as variance-minimizing **not** deterministic; reproducibility comes from the **frozen output cache**, never live re-query (§6). It must **retry transient errors** (rate-limit/5xx, like the existing `gemini_vlm` backend); a **persistently failing pair → no edge, logged** (never silently cached as a verdict), so the frozen batch stays sound and a systematic outage surfaces as zero-promotion (§3 zero-promotion path) rather than corrupt edges. Never in `make verify`. **Geometric pre-filters (SuperPoint/SuperGlue) and crop embeddings (DINOv2/CLIP) are rejected** — they require torch and, per research, similarity ≠ identity anyway.

**Multiplicity control (E2E-val-multiplicity).** Searching the largest clique over m(m−1)/2 edges amplifies the per-*bridge* false-promotion rate. Calibration (§6) measures the quantity that actually gates — the **per-bridge false-promotion rate as a function of clique size** — and `τ` is pre-registered to bound it (optionally a stricter `τ` for larger cliques). Symmetrization already cuts per-edge FP.

**Zero-promotion is a normal, logged outcome (E2E-gap-empty).** `verify_bridges` always returns `(promoted_bridges, provenance_stamp, evidence)`, possibly empty, never raises. A run with zero `visual_instance` promotions routes to the §6.1 INFEASIBLE-as-scoped / non-gating path with a logged reason, distinct from a crash.

## 4. Correctness prerequisites (land before freeze)

1. **§3.3 metric bug (confirmed).** `a1_match.inter_centroid_distances` is euclidean while `surprise.context_distance` is cosine → the percentile path is effectively dead. Fix → cosine on both sides; Hypothesis property test pins same-metric.
2. **OCR-term admissibility filter** (intrinsic to (c)). At the `OcrSpan → entity/ocr_terms` boundary drop pure-numeric, date/time, currency, ID-like alphanumeric codes, punctuation-only, single-char, `<min_len`, `<2` alpha. Without it the OCR channel is a noise generator.
3. **Device-watermark / document-text exclusion.** Frozen denylist + patterns (camera/phone-model strings e.g. `Galaxy S23`; boarding-pass/receipt fields) at the same boundary, so watermarks never become `ocr_text` and the verifier never runs on them.
4. **Pre-registration hash — a NEW deliverable, not "add a field"** (E2E-H-nohash): the §12.4 hash does not exist yet (`io.py` only stamps `schema_version`). This amendment **builds** it: define `freeze_hash()` = SHA-256 over an ordered, explicit artifact set — `FrozenConfig.to_dict()`; the VLM extraction model-version-string (not alias) + prompt; the OCR backend id; the verify model-version + prompt + decode; the `wordfreq` version + curated distinctiveness lists; the watermark denylist; the canonical-merge rule. Pin with a stability test (any silent edit fails CI).
5. **§3.8 min-spread floor.** After fix 1 lands, **re-run the §3.8 probe to read the cosine inter-centroid distribution** and pre-register `min_spread_floor` from *that* (not by converting the euclidean `0.15`). All previously-reported spread/percentile numbers are euclidean-scale and void (E2E-med-spread).
6. **Distinctiveness gate** (§2) — `wordfreq` + curated lists, frozen.

## 5. Pipeline integration

```
extract (VLM + OCR → admissibility + watermark filter)
  → canonicalize
  → detect_bridges            (keeps generic bridges; identity_meaningful=False for them — verified)
  → verify_bridges  [NEW]     (generic candidates → symmetric edges → largest clique →
                               emits restricted visual_instance Bridges, replacing the generics;
                               returns provenance stamp keyed on (entity, frozenset(cluster_ids)))
  → score_all                 (honors the visual_instance stamp; otherwise classify_provenance via the
                               §2 taxonomy; surprise/df recomputed from the (restricted) Bridge;
                               pass_eligible on the new buckets; world_knowledge_carried for §8-crit-6)
  → match_engine_to_naive / count_constructible_matched_comparisons (promoted bridges flow through
                               UNCHANGED; restricted image_ids are the rendered evidence set)
```

**Exact seams (verified against the code):**
- **`same_instance.py`** (new): `verify_bridges(generic_bridges, e2i, image_to_cluster, centroids, embeddings, image_paths, *, verify_fn, tau, max_candidates, max_pairs, seed) → (promoted_bridges: list[Bridge], visual_instance_stamp: dict, evidence: list)`. Independently testable; numpy-only, torch-free (subprocess guard test).
- **`a1_types.Bridge`** unchanged in shape; promoted instances are reconstructed (frozen). **`FrozenConfig`** gains the *single authoritative* new-field list (E2E-med-fieldlist, reconciling former §5/§6): `verify_model`, `verify_prompt_hash`, `tau_same_instance`, `max_verify_candidates`, `max_verify_pairs_per_bridge`, `representative_selection_seed`, `min_spread_floor`, `ocr_admissibility` params, `watermark_denylist`, `distinctiveness_freq_cutoff`, `distinctiveness_demonym_list`, `distinctiveness_field_list`, `wordfreq_version`. New provenance literal `visual_instance`. Each field appended to the hand-written `to_dict()` in declaration order; the key-set pin test updated.
- **`surprise.score_all`** gains `visual_instance_stamp` (or per-bridge provenance override) and honors it before calling `classify_provenance`; eligibility uses the §2 buckets; `world_knowledge_carried` computed over PASS-driving provenance.
- **`canonicalize`** — `classify_provenance` gains the distinctiveness gate; `WORLD_KNOWLEDGE_BUCKETS` updated; `is_identity_meaningful` reflects the new set.
- **`a1_match.inter_centroid_distances`** → cosine (fix 1).
- **`extract_entities`** → OCR admissibility + watermark/document exclusion (fixes 2–3).
- **Probe / Task-15 CLI** → wire `verify_fn`, build the stamp before scoring, report the new provenance breakdown + `n_visual_instance_promotions`.

## 6. Validation, calibration & pre-registration

- **Frozen before any rated card** (into the §4.4 hash): everything in §3/§4.
- **Tuning ⟂ rater split (Task 19).** `τ`, the distinctiveness cutoffs, caps, and `min_spread_floor` are frozen on the **held-out tuning slice**; verifier outputs on the rater corpus are computed once and frozen.
- **Reproducibility = the frozen cache, not temp=0** (E2E-val-repro). Produce the tuning-slice calibration outputs **and** the rater-corpus verify outputs in a **single frozen batch under one recorded model-snapshot id**; pin that id in the hash; never live-re-query during a pre-registered run.
- **Verifier calibration — operationally defined** (E2E-val-calib + research): the owner hand-labels a gold set of object pairs on the tuning slice, **≥150 pairs balanced to 30–40% SAME**. Report accuracy + per-class precision/recall/F1 + **Cohen's κ** (acceptance bar **κ ≥ 0.6**). Set `τ` **precision-first** by sweeping confidence for a target **per-bridge** false-promotion rate. Elicited VLM confidence is treated as a **calibratable signal, not trusted at face value** — the sweep is what gives `τ` meaning; if confidence is found uninformative (precision flat across the sweep), fall back to the binary symmetric-edge vote at a fixed `τ=0` and report that. **Infeasibility rule:** if the tuning slice cannot furnish the minimum balanced pairs, calibration is declared infeasible and the channel is **deferred** (logged), not run uncalibrated.
- **NEW HUMAN/OPS gating dependency.** The ≥150-pair verifier calibration is an **owner-labeled** artifact that gates the channel — it has lead time and must be added to the HUMAN/OPS track alongside corpus acquisition + rater recruitment. It is **separate** from the §5.5 rater-discrimination gold and from rater recruitment (the owner labels it; raters never see it). Sequence: corpus → tuning⟂rater partition → owner labels calibration pairs on the tuning slice → freeze `τ` → frozen verify batch → rating.
- **Card rendering & blinding parity (experiment integration).** A promoted `visual_instance` bridge becomes a 2AFC card via the **inherited frozen card schema (parent §5.1a)** — it MUST be format-identical to `proper_noun`/`ocr_text`/naive cards and reveal neither its provenance nor its arm. The card's evidence is exactly the restricted `image_ids` (the verified clique photos); the verifier's `reason`/`distinguishing_features` are stored as audit evidence and **never rendered to raters**. The new channel adds **no new card field**, so the parent **§12.7 leak/parity substring tests apply unchanged** and MUST include a `visual_instance` card in their corpus. `world_knowledge_carried` and provenance live only in the never-displayed key/manifest, never the card.
- **§8-crit-6 restated — binding gate vs robustness diagnostic.** The **binding** crit-6 condition is that the PASS is **not *solely* world-knowledge**: it must be carried by the non-world-knowledge buckets `visual_instance ∪ ocr_text` (a win carried *solely* by `proper_noun`/`landmark`/`brand` is a VLM-capability result, not a wedge PASS). `world_knowledge_carried` (Task 13) computes this. **Reported, non-gating diagnostic:** does the win also **replicate on the `visual_instance` stratum alone** (the strongest "hidden *visual* connection" reading)? Pre-register the three provenance strata; GEE-by-comparison with stratum as a factor extends §5.3. A claim of a *pure visual* wedge additionally requires crit-4's **≥2 distinct `visual_instance` anchor entities**.
- **Percentile value-leak re-audit** (E2E-val-leak): promoted `visual_instance` bridges use the same frozen rank-`P` realized on the rater corpus as all other bridges; this amendment **explicitly extends the documented §12.4 value-leak exception to cover the new channel** (rather than forbidding m=2 cliques, which would gut recall), and re-audits it in the pre-registration note.
- **Feasibility re-run — expectations.** After §3–§4 land, re-run the §6.1 smoke to validate the **machinery** (verifier runs, clique promotion correct, deterministic, no crashes, sane provenance breakdown). The 196-set is screenshot-contaminated + small; few `visual_instance` bridges are expected. **The binding feasibility/tier decision remains the real ≥500–1000 corpus.** The smoke proves the pipeline, not the wedge.

## 7. Verification (core deliverable — layered; each layer gates the next)

`make verify` stays offline/model-free; the live-VLM eval is out-of-band. New module/tests must be added to the GATED list, the explicit pytest list, and `[tool.mypy].files` (else invisible to CI).

**Layer 0 — Static (in `make verify`).** ruff (`E,F,I` + add `B`,`SIM`); `ruff format --check`; mypy strict on `same_instance.py`; **`import-linter` contract** forbidding `torch/transformers/sklearn/open_clip` imports in `same_instance`,`bridge`,`surprise`,`a1_match`,`canonicalize`,`a1_types` (a *static* layering guard complementing the runtime subprocess guard — catches transitive violations). `bandit -ll` on the VLM-key-reading backend (in CI, not `make verify`).

**Layer 1 — Unit: types + parsers (in `make verify`).** `test_a1_same_instance_imports.py` — subprocess guard (`torch`/`sklearn` not in `sys.modules`; numpy allowed), mirroring `test_bridge_module_is_model_free`. `parse_verify_response` totality — parametrized garbage (`None`, `[]`, missing keys, wrong types, `confidence>1`) → `same_instance=False`, never raises.

**Layer 2 — Contract / Golden (in `make verify`).** `FrozenConfig` key-set pin (fails on any added/removed field); `A1_SCHEMA_VERSION` bump assertion; **`freeze_hash()` stability test** (SHA-256 tripwire over prompt+model+decode+config+lists); **syrupy** snapshot over one injected-fixture run yielding one promoted `ScoredBridge` (catches shape drift); the locked `to_dict()` 12-key contract for the new provenance.

**Layer 3 — Unit: clique + promotion (in `make verify`).** Injected fake `verify_fn` variants (`_always_same`, `_always_different`, a non-transitive matrix, an asymmetric/order-flipping fake). Assert: symmetric-edge predicate (order-flip → no edge); largest-clique with the frozen tiebreak (two equal-size cliques → deterministic pick); clique<2 → no promotion; restricted Bridge has clique-only `cluster_ids`/`image_ids`, df excludes noise; **leftover bridge of the same entity is NOT promoted** (the E2E-C1 regression); promotion sets `identity_meaningful=True` but eligibility still requires the surprise floor.

**Layer 4 — Property (Hypothesis, in `make verify`).** Cosine distance symmetry / self-zero / bounded `[0,2]` (pins fix 1); clique maximality (no outside cluster addable); promotion monotonicity (restricted surprise ≥ pre-promotion only via the formula, not asserted falsely); restricted-footprint accesses only clique centroid keys; distinctiveness gate (multi-word generic, demonym, document-field, common word → `generic`; genuine name → eligible); OCR admissibility (numeric/date/ID/punct/single-char/watermark → dropped).

**Layer 5 — CLI / integration (in `make verify`).** `subprocess.run` the probe/CLI on a tiny canned-fixture corpus with an injected `verify_fn`; parse stdout; assert provenance breakdown + `n_visual_instance_promotions` present and in range, and `A1_SCHEMA_VERSION` stamped. CLI-before-API: the pipeline is exercised end-to-end through the script before any product surface exists.

**Out-of-band (gated by `LIVE_VLM_EVAL=1`, never in CI).** **DeepEval `GEval`** accuracy eval of `verify_fn` against the ≥150-pair calibration gold (real `openai_vlm`); report the confusion matrix + κ; this is how `τ` is set. After first green, record **vcrpy / pytest-recording** cassettes so reruns replay from disk without network. Optional **promptfoo** for verify-prompt A/B.

**Instrument E2E — SEPARATE SCOPE (recommended; not this channel).** This channel is backend/model-free with **no frontend**, so Playwright does **not** apply to it. The future `viz/a1_2afc.html` 2AFC instrument (Task 11/12) — the parent spec §12.7 chose "no Playwright; verify at the data layer." We **recommend upgrading** that to a Playwright MCP E2E pass behind a separate `make verify-instrument` target (path-filtered to `viz/`): (1) forced-choice (submit disabled until a card is chosen); (2) single-selection toggle; (3) **no blinding leak** — `page.content()` must not contain `gold_trial`/`engine`/`naive`/`pass_eligible`; (4) reload persistence (completed comparisons not reshown); (5) **zero console errors/warnings** on load and interaction; (6) manipulation-check gold label not visible to the rater. Does not gate the scoring pipeline.

**Manual gate (Final Verification, parent §12.10).** After all layers + the live eval + the calibration: run lint/types/full `make verify`, CLI-payload-vs-spec, the instrument E2E (when built), and a manual review of the §5.6.5 hallucination audit on PASS-driving `visual_instance` bridges (the verification evidence + `distinguishing_features` are inspected). N/A items listed with reasons.

## 8. Open risks (residual after the E2E pass)

- **One-representative-per-cluster** can miss intra-cluster instance variation; v1 judges the centroid-nearest view. Revisit if real-corpus recall is poor.
- **Small / occluded objects in full images.** Sending full images (torch-free, no crops) means a tiny or occluded `{entity}` is hard for the VLM to judge as same-instance. This is expected to *surface as low calibration κ → channel deferred* (the §6 infeasibility rule) rather than as silent false promotions — but it is the most likely reason the channel fails to calibrate, and is the strongest argument for the (rejected, torch-bound) crop path if v1 calibration is poor.
- **Single-word brands that are also common words** (`Porter`) may be dropped by the frequency cutoff; accepted — the wedge rides on `visual_instance`, and `proper_noun` is WK-flagged regardless.
- **Calibration set may be unconstructible** on a small tuning slice → the §6 infeasibility rule defers the channel rather than running uncalibrated.
- **Clique-search multiplicity** is mitigated (symmetrization + per-bridge-rate calibration) but not eliminated; `MAX_VERIFY_PAIRS_PER_BRIDGE` caps m, logged.
- **The carve-out + "perceptual-instance is not world-knowledge"** is a spec-philosophy stance (§2); if a reviewer disputes it, it is the binding decision to revisit before the rater run.

## 9. Not doing (YAGNI)

Faces; places/scenes; object detection/cropping; local vision models / torch (DINOv2, CLIP crops, SuperPoint/SuperGlue geometric pre-filter — all rejected: torch + similarity≠identity); per-product cloud-cost optimization (Gate B); subset recovery beyond the largest clique; multi-representative-per-cluster voting; self-learning/threshold adaptation (voids pre-registration); NER for distinctiveness (rejected — `wordfreq` instead).

## 10. Decision log (key choices)

| # | Decision | Options considered | Choice | Rationale |
|---|---|---|---|---|
| 1 | Channel scope | objects-only / +faces / +places | **objects-only** | Matches §3.5's "your mug vs a stranger's" example; defers face privacy + face-embedding models; places largely subsumed by whole-image clustering. Cleanest first wedge proof. |
| 2 | Verify mechanism | cloud-VLM pairwise / crop-embeddings (DINOv2,CLIP) / classical features (SuperGlue) | **cloud-VLM pairwise** | Torch-free, reuses funded VLM, perceptual same-instance = non-world-knowledge. Embeddings: similarity≠identity (research). Classical: needs crops+torch, fails low-texture/deformable. |
| 3 | Integration | replace string-identity / 2nd-stage verifier promoting `generic` | **verifier promotes generic** | Preserves the built+verified pipeline; is literally the "visual same-instance check" §3.5 deferred. |
| 4 | Provenance keying | per-entity-string / per-bridge | **per-bridge (verify stamps a restricted Bridge)** | E2E-C1: entity-keyed provenance falsely promotes the leftover bridge of the same entity, re-opening the false-merge the verifier exists to defeat. |
| 5 | `ocr_text` world-knowledge | keep in WKB / carve out | **carve out (binding, argued)** | On-scene physical text is scene-produced evidence, not VLM world-knowledge recall; §7/§8-crit-6 enumerate WK as proper-noun/landmark/brand. Required for gate satisfiability. |
| 6 | Distinctiveness mechanism | spaCy NER / curated list only / `wordfreq` + curated | **`wordfreq` + curated demonym/field lists** | NER empirically unreliable on decontextualized phrases (Task 8a, rejected). `wordfreq` is a frozen lookup table — model-free, deterministic, hashable. Curated lists catch demonyms/document-fields `wordfreq` won't. |
| 7 | Edge predicate | single call order / symmetrized both orders | **symmetrized (edge iff both orders agree at `τ`)** | VLM judges flip verdict ~33% on order swap (research); symmetrization cuts per-edge false-positives. |
| 8 | Subset rule | all-or-nothing whole bridge / connected component / largest clique | **largest clique + frozen total tiebreak** | Recovers valid sub-bridges (recall) where only some clusters match; clique = mutually-verified (precision); frozen tiebreak preserves byte-determinism (E2E-val-tiebreak). |
| 9 | Reproducibility | `temp=0` determinism / frozen output cache | **frozen cache, single batch, pinned snapshot id** | `temp=0` is not deterministic on GPU (research); the cache is the only real reproducibility mechanism (E2E-val-repro). |
| 10 | m=2 percentile value-leak | forbid m=2 (require ≥3 clusters) / extend the §12.4 exception | **extend the documented exception** | Forbidding m=2 guts recall (the common case); promoted bridges use the same frozen rank-`P` realized on the rater corpus as every other bridge — re-audited, not new (E2E-val-leak). |
| 11 | Verifier calibration | ad-hoc / ≥150 balanced + κ≥0.6 precision-first + infeasibility-defer | **the latter** | The judge is a measurement instrument; a balanced gold set + Cohen's κ guards against LLM agreeableness bias; defer the channel rather than run it uncalibrated (research + E2E-val-calib). |
| 12 | Multiplicity control | per-pair `τ` only / calibrate per-bridge false-promotion rate | **per-bridge rate (clique-size-aware `τ`)** | Searching the largest clique over m(m−1)/2 edges amplifies the per-bridge false-merge rate; calibrate the quantity that actually gates (E2E-val-multiplicity). |
| 13 | Verifier input | crop the object (detector + torch) / full images | **full images, downscaled (≤512px, detail:low)** | Torch-free (no detector); cost controlled by reusing the existing downscale + low-detail pattern. |
| 14 | Frontend E2E | none / this channel / future instrument only | **instrument-scope only (recommended for the 2AFC instrument)** | This channel is backend/model-free with no frontend; the recommendation upgrades the parent §12.7 "no Playwright" choice for the instrument task. |
| 15 | Pre-registration hash | "add fields to the §12.4 hash" / build the hash | **build it (new deliverable)** | The §12.4 hash does not exist yet (`io.py` only stamps `schema_version`); it must be defined + tested here (E2E-H-nohash). |
| 16 | Clean-wedge gate definition | `visual_instance`-alone must carry it / non-WK buckets (`visual_instance ∪ ocr_text`) carry it | **binding = non-WK buckets; `visual_instance`-alone is a reported diagnostic** | `ocr_text` is non-world-knowledge in our taxonomy (choice #5), so requiring `visual_instance`-alone would contradict it; the strong visual-only reading is still reported as a robustness diagnostic (Loop-2). |

## Appendix A — Research & verification provenance

- **Codebase patterns** (`.superpowers/sdd/research-codebase-patterns.md`, returned inline): exact injected-seam/parser/backend conventions; `detect_bridges` keeps generics; `score_all` eligibility shape; FrozenConfig `to_dict()` pattern; per-module subprocess model-free guards; canned-fixture + Hypothesis patterns; **the §12.4 hash is unbuilt**; **no A1 frontend exists** (so Playwright is instrument-scope only).
- **Industry methods** (`.superpowers/sdd/research-industry-methods.md`): similarity≠identity (DINOv2/VLM limits) → reject crop-embeddings/geometric pre-filter; **mandatory position-swap**; temp≤0.1 + cached outputs; **balanced calibration ≥150 pairs / 30–40% SAME / Cohen's κ ≥ 0.6 / precision-first**; SHA-256 freeze of prompt+model-version+decode; **`wordfreq`** for distinctiveness; **Stratum-A-alone** clean-wedge requirement; structured `distinguishing_features`.
- **Verification engineering** (`.superpowers/sdd/research-verification-strategy.md`): the layered plan + tools (import-linter, syrupy, bandit, DeepEval, vcrpy/pytest-recording, Hypothesis, ruff B/SIM); CI-vs-out-of-band split; the separate-scope Playwright instrument plan.
- **E2E verification pass** (workflow `wf_0084d02c-0f2`, 21 material findings): per-bridge provenance write-path (C1/C2/H); df/footprint recompute ownership (C3/low); clique determinism tiebreak (val); per-bridge multiplicity (val); freeze-hash is a new build (H); FrozenConfig field reconciliation (med); min_spread cosine re-registration (med); representative tiebreak (med); symmetric edge predicate (med); reproducibility = cache (med); ocr_text carve-out as argued decision (val); N_c wiring of restricted bridges (H); calibration operationalization (val); zero-promotion logged outcome (med).
