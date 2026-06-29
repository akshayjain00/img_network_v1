# A1 Same-Instance Visual Verifier — design spec (reconciled)

**Date:** 2026-06-22
**Status:** design, pending review → plan
**Parent spec:** `docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md` (extends §3.5's *deferred* "visual same-instance check"); inherits §3.2/§3.3, §5 experiment, §8 gate, §12 verification.
**Decision basis:** mid-build Checker (gate-unsatisfiable finding) → human decision **(b)+(c)** → brainstorm (objects-only, cloud-VLM verifier) → subagent codebase + industry research → **reconciliation** of this (human-blessed) design with an independent review track's hardening (per-bridge provenance, clique recovery, decision log, layered verification, `wordfreq`, cost caps). Hardening provenance: Appendix A.

---

## 1. Purpose (plain, then precise)

**Plain:** The product's magic is noticing the *same specific personal thing* — your red mug, your jacket — across unrelated moments, and saying "these are linked." Today the engine counts connections only from *famous things it recognizes* or *text it reads off an image*; neither proves personal recurrence. This spec adds the missing skill: **check that a recurring object is the same physical instance**, so a genuine personal connection can finally count.

**Precise:** The Checker proved the gate is **unsatisfiable for a wedge PASS as built**: `pass_eligible ⟺ identity_meaningful ⟺ provenance ∈ {proper_noun, ocr_text} ⊆ WORLD_KNOWLEDGE_BUCKETS`, so §8 crit-6 relabels any win a "VLM-capability result." The only channel carrying a non-world-knowledge wedge win — *visually-distinctive same instances* — was deferred (§3.5, §9). This spec builds it.

## 2. Scope & non-goals

**In scope:** objects only; a second-stage **verifier that promotes** a `generic` bridge to PASS-eligible iff its instances are verified the same physical object; the provenance change (b)+(c); a hybrid **DINOv2 pre-screen → cloud-VLM ensemble**; an OCR admissibility + distinctiveness filter; the validation-methodology tightenings.

**Non-goals (deferred):** faces, places; the *product* path (validation only — a one-time, frozen, offline batch; product cloud-vs-local is Gate-B); training/fine-tuning; CLIP instance matching (**rejected** — CUTE benchmark contra-indicates); replacing the string-identity pipeline (this *adds* a stage).

**Standing constraints:** **torch-free at inference** (ONNX runtime only — no `torch` dependency); the `same_instance.py` core orchestrator is **model-free** (numpy-only; the ONNX/VLM backends live behind injected seams); deterministic + pre-registered; canned fixtures keep `make verify` cross-platform.

## 3. Provenance taxonomy — the (b)+(c) change, decided **per bridge**

Today `identity_meaningful ⟺ provenance ∈ {proper_noun, ocr_text} ⊆ WORLD_KNOWLEDGE_BUCKETS`. New taxonomy:

| Provenance | PASS-eligible? | World-knowledge (crit-6)? | Decided by |
|---|---|---|---|
| `visual_instance` *(new)* | **Yes** | **No** | `verify_bridges` stamping a clique-restricted bridge (§4.5/§5) |
| `ocr_text` | Yes | **No** *(carved out — (c))* | distinctiveness gate **AND** read off the image |
| `proper_noun` | Yes | **Yes** | distinctiveness gate **AND** VLM-named (not in OCR set) |
| `generic` | No (unless promoted) | n/a | fails the distinctiveness gate; verifier is its only route |

- `WORLD_KNOWLEDGE_BUCKETS` = `{proper_noun, landmark, brand}` (remove `ocr_text`; never add `visual_instance`). [`canonicalize.py:43`]
- **Provenance is keyed PER-BRIDGE, not per entity-string** (hardening — this is the critical fix vs the original draft's `set[str]`): after clique-restriction one entity can yield a *promoted* clique bridge and a *leftover* bridge; an entity-keyed classifier cannot tell them apart and would falsely promote the leftover, re-opening the false-merge the verifier exists to defeat. `verify_bridges` stamps `visual_instance` on the specific restricted bridge via a `{(entity, frozenset(cluster_ids)) → 'visual_instance'}` map that `score_all` honors; it never recomputes provenance from the bare entity for promoted bridges.
- **Distinctiveness gate** (shared by `ocr_text`/`proper_noun`; model-free, frozen — hardening): a string is a *distinctive name* iff it has ≥1 capitalized token not in any frozen exclusion set — (i) **common words** (`wordfreq.word_frequency(token,'en') ≥ FREQ_CUTOFF`, default `1e-5`; `wordfreq` is a frozen table, torch-free, hashable by version), (ii) **demonyms/adjectives** (`Indian`,`French`), (iii) **document/UI-field labels** (`Flight`,`Date`,`Boarding Pass`). So `traditional Indian saree`→`generic`; `Little Kook`→eligible; the layered OCR filter (§6) drops structured noise *before* this. spaCy **NER is NOT used** (empirically unreliable; rejected).
- `A1Verdict.world_knowledge_carried` (Task 13, unbuilt) = a PASS driven *solely* by world-knowledge buckets. **Binding crit-6 gate** = PASS carried by the non-WK buckets `visual_instance ∪ ocr_text` (a win *solely* `proper_noun`/`landmark`/`brand` = VLM-capability result). **Reported, non-gating diagnostic:** does it also replicate on `visual_instance` *alone* (the strongest "hidden *visual* connection" reading; a pure-visual claim also needs crit-4's ≥2 distinct `visual_instance` anchors)? [`a1_types.py:166`]

## 4. The verifier — architecture

```
detect_bridges → [candidate gate] → [DINOv2-ONNX crop pre-screen] → [VLM ensemble] → promote(clique) → score_all
 (keeps generic;  generic + floor +    reject obvious non-matches      order-swap +    largest mutually-  (visual_instance
  identity=False)  temporal-gap +      (lenient, reject-only, on CROPS) self-consistency same clique →      eligible, not
                   cost caps                                            CoT + scene-blind restricted bridge   world-knowledge)
```

### 4.1 Candidate selection, temporal guardrail, cost caps
- **Candidates:** only `generic` bridges that clear the detection floor (≥2 clusters, ≥3 members/cluster, under the common-ceiling). `detect_bridges` keeps these (tagged `identity_meaningful=False`) — verified against the code.
- **Cost cap (hardening):** at most `MAX_VERIFY_CANDIDATES` bridges by descending `surprise`, then `df`, then **lexicographic `entity`** (final tiebreak preserves byte-determinism); truncation **logged** (no silent caps). And `MAX_VERIFY_CLUSTERS_PER_BRIDGE`: if a bridge spans more clusters, verify the top-M deterministically (descending member count, then `cluster_id`) and test **all** `C(M,2)` pairs — capping *clusters* (not pairs) keeps the clique's edge graph **complete** and well-defined.
- **Temporal guardrail (research) — per-edge:** an edge between two clusters requires their representatives' `captured_at` to differ by **≥ a pre-registered `min_time_gap`** — distinguishes a *hidden connection across time* (the wedge) from a *same-session near-duplicate burst* (noise). Applied per cluster-pair (not as a whole-bridge span, which would let a same-day pair survive inside a wider bridge); a pair within the gap, or with **missing `captured_at`**, yields **no edge** (conservative). Folded into the §4.5 edge predicate.

### 4.2 Object localization (for the pre-screen)
DINOv2 must compare **crops of the object**, not whole images (whole-image cosine is background-dominated → would wrongly reject cross-scene recurrences).
- **v1 (recommended):** **VLM grounding at verify-time**, scoped to candidate-bridge images only (~tens): a lightweight grounding call returns the named entity's bbox per representative image; crop deterministically. Reuses the funded VLM, no detector model; the DINOv2 *similarity* signal stays independent of the VLM *judgment* even though the box is VLM-sourced.
- **Alternative (not v1):** an ONNX open-vocab detector (YOLO-World / GroundingDINO ONNX) for fully VLM-independent crops. *Open item §13.*

### 4.3 DINOv2-ONNX crop pre-screen (reject-only, lenient, precision-safe)
- Embed each crop with **DINOv2** via `onnxruntime` (torch-free at inference; ONNX weights from HuggingFace) — **behind the injected `prescreen_fn` seam**, lazy, never in `make verify`. Cosine-compare crops across the cluster-pair.
- **Reject-only + lenient:** may only **drop** a candidate when cross-crop cosine is *clearly low* (below a pre-registered lenient floor); it never promotes. A false reject costs recall (acceptable — precision-first); it can never fabricate a match. The VLM ensemble holds the precision guarantee.
- **Rejected (research):** CLIP cosine (CUTE contra-indicates); deep metric learning/fine-tuning (in-domain training + torch). SuperGlue/LoFTR/SIFT = *consider-later* (low-texture failure; ONNX paths exist), not v1.

### 4.4 VLM ensemble (the precision gate)
For each surviving cluster-pair, an **ensemble** judges representative pairs:
- **Order-swap (1a):** judge A→B *and* B→A; disagreement ⇒ not-same (neutralizes ~30% position bias).
- **Self-consistency (1b):** N=3–5 independent samples; **unanimity** required (precision-first).
- **CoT + mandatory distinguishing-feature enumeration (1c):** structured JSON forces instance-level reasoning (wear, markings) over category conflation; auditable.
- **Scene-blind (1d):** "judge ONLY the named object; ignore background/scene/people" (kills the "same living room ⇒ same mug" confound).
- **Rubric-anchored confidence (1e):** an anchored level scale, not free-form 0–1 (verbalized confidence is miscalibrated — treated as a *calibratable* signal, not trusted at face value; if uninformative, fall back to the binary unanimous vote).
- **Images-first, labeled "Image 1/2", instruction after (1f).**
- **Frozen** prompt + model + decode → §12.4 hash. Backend must **retry transient errors** (rate-limit/5xx, like `gemini_vlm`); a persistently failing pair → **no edge, logged** (never cached as a verdict), so the frozen batch stays sound and a systematic outage surfaces as zero-promotion, not corrupt edges.

### 4.5 Promotion rule — precision-first, with clique recovery (hardening)
Build a graph over the cluster-representatives; an **edge exists iff** (a) the pair's representatives are ≥ `min_time_gap` apart with both `captured_at` present (§4.1), (b) the DINOv2 pre-screen did not reject the pair, **and** (c) the ensemble returns **unanimous SAME at ≥ τ** across all `2·N` samples (both orders × N self-consistency samples) (τ frozen, tuned on the tuning slice). **Promote the largest clique of mutually-same-instance clusters with ≥2 members** (the original "all cluster-pairs unanimous" rule is the special case where the clique = all clusters; clique recovery additionally rescues a valid 2-cluster wedge hidden inside an m≥3 bridge where some clusters differ). Ties broken by a **frozen total order**: (1) max recomputed `context_distance`; (2) lex-smallest sorted `cluster_ids`; (3) smallest sorted `image_ids`. No clique ≥2 → not promoted.
- **Promotion = a new restricted `Bridge` + a stamp (the only write-path); `score_all` is the sole scorer.** `Bridge` is frozen, so `verify_bridges` **rebuilds** a new `Bridge` restricted to the clique — `cluster_ids` = clique clusters; `image_ids` = the entity's images **within** those clusters (the verified evidence set); `df` = count of those images (**noise-cluster images excluded**, consistent with detection); `identity_meaningful=True` — and records `(entity, frozenset(cluster_ids)) → 'visual_instance'` in the stamp. It **replaces** the full-footprint generic candidate in the list handed to `score_all`. `score_all` then honors the stamp to set `provenance='visual_instance'` and computes `pass_eligible` itself (= `identity_meaningful` **AND** the §3.2/§3.3 surprise floor — next bullet), rebuilding the `ScoredBridge` field-by-field (`surprise.py:137-148`). `verify_bridges` never sets a score or `pass_eligible`. **Leftover (non-clique) clusters are dropped in v1** (keeps eligible/reported sets disjoint, no double-counting; the dropped generic recurrence was never eligible). When the clique is the full footprint (always for m=2 success — the common case) there is no leftover.
- **Promotion ⇒ identity, not surprise:** a promoted bridge must still clear the §3.2/§3.3 surprise eligibility. Verification defeats false-merge; surprise defeats boringness.
- **Multiplicity (hardening):** the largest-clique search over `C(M,2)` edges amplifies the per-*bridge* false-promotion rate; calibration (§8) measures and bounds the **per-bridge** false-promotion rate as a function of clique size (clique-size-aware `τ` if needed) — not just the per-pair rate.
- **Zero-promotion is a normal, logged outcome:** `verify_bridges` always returns `(promoted restricted bridges, per-bridge stamp, evidence)`, possibly empty, never raises; a zero-promotion run routes to the §6.1 INFEASIBLE-as-scoped / non-gating path with a logged reason (distinct from a crash).
- Promoted bridges carry their evidence (boxes, DINOv2 cosines, per-sample verdicts + features) for the §5.6.5 hallucination/manual audit.

## 5. Integration & interfaces (exact shapes — from codebase exploration)

Mirror the existing `extract_entities.py` injected-seam / pure-parser / canned-fixture conventions.
- `VerifyFn = Callable[[Path, Path, str], dict[str, Any]]`, `LocateFn`, `PrescreenFn` — siblings of `VlmFn`/`OcrFn` (`extract_entities.py:32`).
- **Pure** `parse_verify_response(raw) -> dict` — `{same_instance, confidence, features}`; malformed → `{same_instance: False, confidence: 0.0}` (precision-first; guard `bool`-vs-`float` like `parse_ocr_response:99`); never raises.
- **Pure** `decide_clique(pairwise_raws, *, tau) -> frozenset[int]` — the symmetric-edge graph → largest clique with the frozen tiebreak (replaces the original entity-set `decide_same_instance`).
- **Deterministic** orchestrator `verify_bridges(generic_bridges, e2i, image_to_cluster, centroids, embeddings, metadata, image_paths, *, verify_fn, locate_fn, prescreen_fn, tau, max_candidates, max_clusters_per_bridge, min_time_gap, seed) -> (promoted_bridges: list[Bridge], visual_instance_stamp: dict, evidence: list)`. **Representative selection (deterministic):** the entity-containing image minimizing cosine distance to the L2-normalized cluster centroid (same `embeddings.npy`), distances **rounded to 6 dp** before a lexicographic `image_id` tiebreak. Iterates in sorted order. Returns a **per-bridge stamp**, never a bare `set[str]`.
- `score_all` gains `visual_instance_stamp` and **honors it** before `classify_provenance`; surprise/`df`/`context_distance` recompute automatically from the restricted bridge (so `verify_bridges` restricts the footprint only; `score_all` stays the single owner of the §3.2 formula). `world_knowledge_carried` computed over PASS-driving provenance.
- **`FrozenConfig`** new fields (single authoritative list): `verify_model`, `verify_prompt_hash`, `ensemble_n`, `tau_same_instance`, `locate_model`, `locate_prompt_hash`, `dinov2_model_id`, `dinov2_lenient_floor`, `min_time_gap`, `max_verify_candidates`, `max_verify_clusters_per_bridge`, `representative_selection_seed`, `min_spread_floor`, `ocr_admissibility` params, `watermark_denylist`, `distinctiveness_freq_cutoff`, `distinctiveness_demonym_list`, `distinctiveness_field_list`, `wordfreq_version`. New provenance literal `visual_instance`. Each appended to the hand-written `to_dict()` in declaration order; key-set pin test updated.
- Lazy backends: `claude_haiku_verify(image_a, image_b, entity) -> dict` (two base64 blocks, frozen pairwise prompt, downscaled ≤512px; "VALIDATION ONLY; not exercised by tests"; lazy `anthropic`); `dinov2_onnx_prescreen(crop_a, crop_b) -> float` (lazy `onnxruntime`); the localization backend.
- `tests/test_a1_verify.py` — parser totality, `decide_clique` (unanimous-high promotes; disagree/any-low/asymmetric does not; largest-clique tiebreak; leftover not promoted), orchestrator with canned `verify_fn`/`locate_fn`/`prescreen_fn`; fixtures under `tests/fixtures/a1/`.

## 6. OCR admissibility + distinctiveness filter (closes Checker #2/#4; torch-free)

A layered filter at the `OcrSpan → identity-set` boundary (deps present: `re`, `Pillow`, `rapidfuzz`, `wordfreq`):
1. **Structured-noise regex blocklist** — dates/times, pure-numeric/IDs, currency, order/transaction numbers.
2. **Min-token-length + min-alpha-ratio** — drops single chars/punctuation/symbol-heavy (`:`,`+`,`1`,`Q`).
3. **EXIF screenshot detection** (`PIL.getexif` Software/Make absent or screenshot signature) → drop screenshot/UI OCR.
4. **Bbox UI-zone rejection** — status-bar/notification/navigation zones (`OcrSpan.bbox`, `a1_types.py:17`).
5. **Device-watermark blocklist** — phone-model burn-in (e.g. the `Galaxy S23` confound).
6. **Distinctiveness gate (hardening)** — surviving OCR text is `ocr_text`-provenance only if it passes §3's distinctiveness gate (capitalized ∧ not common-word/demonym/field via `wordfreq`+curated lists). This closes the residual `Flight`/`Date`/`Boarding Pass` leak that the structural layers (1–5) don't catch.

**Rejected:** spaCy `EntityRuler` (NER false-positives on decontextualized OCR fragments).

## 7. Correctness prerequisites (other Checker fixes — land before the binding run)
- **§3.3 metric bug (confirmed):** make `a1_match.inter_centroid_distances` **cosine** to match `surprise.context_distance`; same-metric Hypothesis property test.
- **Freeze-hash is a NEW deliverable** (hardening — it does not exist yet; `io.py` only stamps `schema_version`): build `freeze_hash()` = SHA-256 over an ordered artifact set — `FrozenConfig.to_dict()`; VLM extract+verify model-version-string (not alias)+prompt+decode+N+order-swap; the **localization grounding model+prompt** (it determines the boxes→crops→pre-screen→eligibility, so it must be frozen too); DINOv2 model id + crop method + lenient floor; τ; temporal gap; OCR filter rules + `wordfreq` version + curated lists; canonical-merge rule. Stability tripwire test.
- **Capitalization precision:** exclude capitalized demonyms/adjectives so `traditional Indian saree` stays `generic` (the §3 distinctiveness gate).
- **§3.8 min-spread floor:** after the §3.3 fix, **re-run the §3.8 probe on the cosine distribution** and pre-register the floor from *that* (not by converting the euclidean `0.15`); prior spread/percentile numbers are euclidean-scale and void.

## 8. Validation methodology (research — confirms Rev-3 plan; new tightenings bold)
2AFC canonical (eliminates response-criterion bias) ✓; power floor 80%, exact binomial ✓. New:
- **≥1 *naive non-owner* rater** — the owner recognizes their own objects from memory, not visual evidence (recall bias).
- **Inter-rater reliability gate Krippendorff-α / Fleiss-κ ≥ 0.6** — below = genuine ambiguity → do not promote.
- **Gold + attention-check items** in the deck; **rater-side left/right position counterbalancing**; **Dawid–Skene** calibration cross-check on majority vote (treat rating *sessions* as the unit where relevant); **OSF pre-registration** before any rating (complements the internal freeze).
- **Verifier calibration — operationally defined (hardening):** the owner hand-labels a gold set of object pairs on the tuning slice, **≥150 pairs balanced to 30–40% SAME**; report accuracy + per-class P/R/F1 + **Cohen's κ ≥ 0.6**; set `τ` precision-first by sweeping for a target **per-bridge** false-promotion rate. **Infeasibility rule:** if the tuning slice can't furnish the minimum balanced pairs → channel **deferred** (logged), not run uncalibrated. This is a **NEW owner-labeled HUMAN/OPS gating dependency** (lead time) — separate from the §5.5 rater-discrimination gold and from rater recruitment.
- **Card / blinding parity (hardening):** a promoted `visual_instance` bridge renders via the inherited frozen card schema (parent §5.1a), **format-identical and leak-free** vs other arms; its evidence is the restricted `image_ids`; `reason`/`features`/provenance live only in the never-displayed key. The parent **§12.7 leak/parity tests apply unchanged and must include a `visual_instance` card**.
- **Percentile value-leak re-audit (hardening):** promoted bridges use the same frozen rank-`P` realized on the rater corpus as all bridges; the documented §12.4 value-leak exception is **explicitly extended** to cover the new channel (rather than forbidding m=2 cliques, which would gut recall).
- Thresholds (τ, DINOv2 floor, temporal gap, N) tuned on the **tuning slice, disjoint from the rater corpus** (Task 19).

## 9. Pre-registration & freezing
Everything determining eligibility enters the §12.4 hash (§7): VLM extract+verify {model, prompt, decode, N, order-swap}, DINOv2 {model id, crop method, lenient floor}, τ, temporal gap, OCR-filter+distinctiveness rules, the §3.8 floor. **Reproducibility = the frozen output cache, not `temp=0`** (which isn't deterministic on GPU): produce calibration (tuning-slice) **and** rater-corpus verify outputs in a **single frozen batch under one recorded model-snapshot id**, pinned in the hash; never live-re-query during a pre-registered run. The cache must hold the **entire** stochastic-step output so the stage replays exactly: the **localization boxes** (the VLM grounding is itself a stochastic call — caching the boxes is what makes the downstream DINOv2 pre-screen reproducible), the **DINOv2 crop cosines**, and **all `2·N` per-sample ensemble verdicts** (not just the final edge decision). Given the frozen cache, the clique/promotion/scoring logic is pure and byte-deterministic.

## 10. Cost & determinism
Honest cost ≈ ensemble `Σ_bridges C(min(m, MAX_VERIFY_CLUSTERS_PER_BRIDGE), 2) × order-swap(2) × N(3)` VLM calls (minus DINOv2-pre-screened easy negatives) **+ localization** `Σ_bridges min(m, MAX_VERIFY_CLUSTERS_PER_BRIDGE)` grounding calls (one per representative) **+ DINOv2 embeds** (local, ONNX, ~free); tens of candidates on the smoke → low-thousands of VLM calls on the real corpus = a few dollars, one-time. Each VLM image downscaled ≤512px. All representative selection, ordering, iteration, and the clique tiebreak are seeded/sorted/frozen → byte-reproducible (the cache is the reproducibility mechanism for the stochastic VLM).

## 11. Verification (core deliverable — layered; each layer gates the next)
`make verify` stays offline/model-free; the live-VLM eval and the ONNX path are out-of-band. New module/tests added to the GATED list, the explicit pytest list, and `[tool.mypy].files`.

- **Layer 0 — Static (in `make verify`).** ruff (`E,F,I`+`B`,`SIM`); `ruff format --check`; mypy strict on new modules; **`import-linter` contract** forbidding `torch`/`transformers`/`onnxruntime`/`sklearn` in the core `same_instance`,`bridge`,`surprise`,`a1_match`,`canonicalize`,`a1_types` (the ONNX/VLM backends are isolated behind seams) — a static layering guard complementing the runtime subprocess guard. `bandit -ll` on key-reading backends (CI, not `make verify`).
- **Layer 1 — Unit: types + parsers (in `make verify`).** `test_a1_verify_imports.py` subprocess guard (`torch`/`onnxruntime`/`sklearn` not in `sys.modules`; numpy allowed). `parse_verify_response` totality (garbage → `same_instance=False`, never raises).
- **Layer 2 — Contract / Golden (in `make verify`).** `FrozenConfig` key-set pin; `A1_SCHEMA_VERSION` bump assertion; **`freeze_hash()` stability tripwire**; **syrupy** snapshot of one injected-fixture promoted `ScoredBridge`; the locked `to_dict()` contract.
- **Layer 3 — Unit: clique + promotion (in `make verify`).** Canned `verify_fn`/`locate_fn`/`prescreen_fn` variants (`_always_same`, `_always_different`, non-transitive, order-flipping). Assert: symmetric edge (order-flip → no edge); largest clique + frozen tiebreak (two equal cliques → deterministic pick); clique<2 → no promotion; restricted bridge has clique-only `cluster_ids`/`image_ids`, df excludes noise; **leftover bridge of the same entity NOT promoted** (the regression); promotion sets identity but eligibility still needs the surprise floor; pre-screen reject → no promotion.
- **Layer 4 — Property (Hypothesis, in `make verify`).** Cosine symmetry/self-zero/bounded `[0,2]` (pins §7 metric fix); clique maximality; restricted-footprint accesses only clique centroid keys; distinctiveness gate (multi-word generic/demonym/field/common → `generic`; genuine name → eligible); OCR admissibility (numeric/date/ID/punct/single-char/watermark → dropped).
- **Layer 5 — CLI / integration (in `make verify`).** `subprocess.run` the probe/CLI on a tiny canned-fixture corpus with injected backends; assert provenance breakdown + `n_visual_instance_promotions` present/in-range + `A1_SCHEMA_VERSION` stamped. CLI-before-API: the pipeline is exercised end-to-end through the script before any product surface.
- **Out-of-band (gated `LIVE_VLM_EVAL=1`, never CI).** **DeepEval `GEval`** accuracy eval of the ensemble vs the ≥150-pair calibration gold (real backend) → confusion matrix + κ → sets `τ`. The **DINOv2 ONNX path** behind a separate gated test (model download). After first green, record **vcrpy/pytest-recording** cassettes for deterministic replay; optional **promptfoo** for prompt A/B.
- **Instrument E2E — SEPARATE SCOPE (recommended; not this channel).** This channel is backend/model-free with no frontend. For the future `viz/a1_2afc.html` 2AFC instrument (Task 11/12; parent §12.7 chose "no Playwright") we recommend a Playwright MCP E2E behind a separate `make verify-instrument` (path-filtered to `viz/`): forced-choice; single-selection; **no blinding leak** (`page.content()` ∌ `gold_trial`/`engine`/`naive`/`pass_eligible`/`visual_instance`); reload persistence; **zero console errors/warnings**; gold/manipulation label not visible. Does not gate the scoring pipeline.
- **Manual gate (parent §12.10).** Full `make verify` + live eval + calibration; CLI-payload-vs-spec; instrument E2E (when built); manual review of the §5.6.5 hallucination audit on PASS-driving `visual_instance` bridges (boxes + `features` inspected). N/A items listed with reasons.

**Tools to adopt:** `import-linter` (layering), `syrupy` (golden), `bandit` (key-scan), Hypothesis (extend), DeepEval (judge eval), `vcrpy`/`pytest-recording` (replay), `wordfreq` (distinctiveness), `onnxruntime` (DINOv2 inference, behind seam).

## 12. Explicitly NOT doing (YAGNI)
Faces/places; product cloud-vs-local; training/fine-tuning; CLIP instance matching; SIFT/ORB/LoFTR/SuperGlue (consider-later); replacing string identity; subset recovery beyond the largest clique; multi-representative-per-cluster voting; geometric pre-filters needing torch; NER for distinctiveness; a learning loop (Gate-B+).

## 13. Resolved decisions (was: open items — all decided 2026-06-22)
1. **Localization (§4.2): DECIDED — ship VLM-grounding v1.** The ONNX open-vocab detector is the documented fallback, to be adopted only if the §15 localization↔judgment correlation proves material in calibration. v1 reuses the funded VLM, adds no detector model.
2. **Tuning values: DECIDED — deferred to the tuning slice** (gated on the real ≥500–1000 corpus + the Task-19 partition), using the sourcing methods already specified: `τ` from the calibration gold-pair sweep at a target precision (§8); `min_time_gap` from the corpus `captured_at` distribution (§4.1); the DINOv2 lenient floor from known same/different crop-cosines on the calibration set (§4.3); `ensemble_n`∈[3,5], `FREQ_CUTOFF`, and cost caps from the tuning slice. They stay placeholders until then — setting them earlier is exactly the forking-paths cheating §9 prevents.
3. **OSF pre-registration: DECIDED — out-of-scope for A1.** The internal freeze-hash (§9) is A1's pre-registration mechanism (sufficient for the internal go/no-go gate). Revisit OSF only if the result is later published or needs outsider-verifiable rigor — accepting it would make the approach public.

## 14. Decision log (key choices)

| # | Decision | Options considered | Choice | Rationale |
|---|---|---|---|---|
| 1 | Channel scope | objects-only / +faces / +places | **objects-only** | Matches §3.5's example; defers face privacy+models; places ≈ subsumed by clustering. |
| 2 | Verify mechanism | crop-embeddings only / classical features / cloud-VLM / **hybrid** | **DINOv2-ONNX pre-screen → VLM ensemble** | VLM ensemble = perceptual non-WK precision gate; DINOv2 cheap reject-only pre-screen; similarity≠identity kills embedding-only. |
| 3 | DINOv2 in v1 | exclude (pure VLM) / include (ONNX) | **include (human call)** | Cuts easy negatives cheaply; torch-free at inference via ONNX; reject-only so it can't fabricate matches. |
| 4 | VLM judging | single call / **ensemble** | **order-swap + self-consistency N + CoT + scene-blind + rubric-confidence** | Neutralizes ~30% position bias, scene-confound, miscalibrated confidence; unanimity = precision-first. |
| 5 | Integration | replace string-identity / 2nd-stage promote-generic | **promote generic** | Preserves built+verified pipeline; literally the deferred §3.5 check. |
| 6 | Provenance keying | per-entity `set[str]` / **per-bridge stamp** | **per-bridge** | Entity-keyed falsely promotes the leftover bridge after partial match → re-opens false-merge (E2E-critical hardening). |
| 7 | Subset rule | whole-bridge all-or-nothing / **largest clique** | **largest clique + frozen tiebreak** | Recovers a valid 2-cluster wedge inside an m≥3 partial match (recall); whole-bridge is the clique=all special case. |
| 8 | `ocr_text` world-knowledge | keep in WKB / **carve out** | **carve out (argued, binding)** | On-scene text = scene evidence, not VLM world-knowledge recall; §7/crit-6 enumerate WK as proper-noun/landmark/brand. |
| 9 | Distinctiveness | NER / curated-only / **`wordfreq`+curated** | **`wordfreq`+curated demonym/field** | NER unreliable (rejected); `wordfreq` is a frozen, model-free, hashable table; curated lists catch demonyms/fields. |
| 10 | Crit-6 gate | `visual_instance`-alone / **non-WK buckets** | **binding = `visual_instance ∪ ocr_text`; visual-alone = diagnostic** | `ocr_text` is non-WK (choice 8), so visual-alone would contradict it; visual-only reported as a robustness diagnostic. |
| 11 | Temporal | none / **min `captured_at` gap** | **min gap (pre-registered)** | Separates hidden-connection-across-time from same-session near-dup burst. |
| 12 | Localization | whole-image / **crop via VLM grounding** / ONNX detector | **VLM grounding v1** (detector noted) | DINOv2 needs crops; whole-image cosine rejects cross-scene recurrences; grounding adds no detector model. |
| 13 | Reproducibility | `temp=0` / **frozen cache** | **frozen cache, single batch, pinned snapshot id** | `temp=0` not deterministic on GPU; cache is the only real reproducibility. |
| 14 | m=2 percentile leak | forbid m=2 / **extend §12.4 exception** | **extend exception** | Forbidding m=2 guts recall; promoted bridges use the same frozen rank-`P` as all bridges. |
| 15 | Calibration | ad-hoc / **≥150 balanced + κ≥0.6 + infeasibility-defer** | **the latter** | Judge is a measurement instrument; balanced set + κ guard agreeableness bias; defer if unconstructible. |
| 16 | Multiplicity | per-pair τ / **per-bridge rate** | **per-bridge false-promotion rate (clique-size-aware τ)** | Clique search over `C(M,2)` edges amplifies per-bridge FP. |
| 17 | Per-bridge cap | cap pairs / **cap clusters** | **cap clusters, all pairs among them** | Capping pairs → incomplete edge graph → ill-defined clique; capping clusters → complete subgraph. |
| 18 | Leftover clusters | re-form generic bridge / **drop in v1** | **drop in v1** | Keeps eligible/reported sets disjoint, no double-counting; leftover was never eligible. |
| 19 | Freeze-hash | add fields to existing hash / **build it** | **build it (new deliverable)** | The §12.4 hash doesn't exist yet (`io.py` only stamps `schema_version`). |
| 20 | OCR distinctiveness | structural filter only / **+ wordfreq gate** | **add the distinctiveness gate** | Structural layers don't catch capitalized common words (`Flight`/`Date`). |
| 21 | Frontend E2E | none / this channel / **future instrument only** | **instrument-scope only (recommended)** | This channel has no frontend; upgrades parent §12.7 "no Playwright". |
| 22 | Tuning-value sourcing | set now / **defer to the tuning slice** | **defer (set on the tuning slice, methods in §6/§8)** | Setting τ/floor/gap/N by looking at the grading data = forking-paths p-hacking (§9); the real corpus + Task-19 split don't exist yet (human-decided 2026-06-22). |
| 23 | OSF public pre-registration | in-scope now / HUMAN-OPS / **out-of-scope** | **out-of-scope (internal freeze-hash only)** | The freeze-hash (§9) keeps us honest for an internal go/no-go; OSF's public write-up exposes the approach and is only worth it if publishing externally (human-decided 2026-06-22). |

## 15. Open risks (residual)
- **One-representative-per-cluster** can miss intra-cluster instance variation; v1 judges the centroid-nearest crop.
- **Small/occluded objects** → low calibration κ → channel deferred (the §8 infeasibility rule); the strongest argument for the ONNX-detector localization if v1 calibrates poorly.
- **VLM grounding boxes** may be wrong → bad DINOv2 crops → false rejects (recall, not precision — pre-screen is reject-only).
- **Localization↔judgment correlation:** the v1 grounding box is VLM-sourced, so the DINOv2 pre-screen's crop is not *fully* independent of the VLM (a shared localization error could bias both). The pre-screen being reject-only bounds the damage to recall; full independence is the ONNX-detector localization (§4.2 alternative, §13 open item) if this proves material.
- **Single-word brands that are also common words** (`Porter`) dropped by the frequency cutoff; accepted (wedge rides on `visual_instance`; `proper_noun` is WK-flagged).
- **`wordfreq` is English-only:** romanized regional terms (`alphonso`,`dhaniya`) → distinctive (usually correct; rare false positives on secondary channels only) — mitigate via the curated list at freeze.
- **Leftover-cluster drop** loses a generic recurrence over ≥2 non-clique clusters from reporting; accepted in v1.
- **Privacy:** the verifier adds no new egress — pairs of already-consented corpus photos within the §7 one-time batch.

## Appendix A — Hardening provenance (independent review track)
Folded from the `2026-06-21` review track (4 review loops + a 21-finding adversarial E2E pass): per-bridge provenance write-path (fixes the `set[str]` collision); clique/subset recovery + deterministic tiebreak; cluster (not pair) cap; leftover-cluster disposition; candidate-cap entity tiebreak; deterministic representative selection (cosine-to-centroid, rounded); reproducibility = frozen cache; freeze-hash as a new build; min_spread cosine re-registration; calibration operationalized (≥150/κ≥0.6/infeasibility-defer); crit-6 binding-gate-vs-diagnostic; card/blinding parity; percentile value-leak re-audit; zero-promotion logged; `wordfreq` distinctiveness gate; the layered verification §11 (import-linter, syrupy, DeepEval, vcrpy, Playwright instrument); honest cost model; the decision log. Industry research (DINOv2/CLIP same-instance limits, VLM-judge position-swap/self-consistency, Cohen's κ calibration, Dawid-Skene, OSF) is cited inline.
