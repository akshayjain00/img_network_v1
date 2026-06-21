# A1 Same-Instance Visual Verifier — design spec

**Date:** 2026-06-22
**Status:** design, pending review → plan
**Parent spec:** `docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md` (this extends §3.5's *deferred* "visual same-instance check")
**Decision basis:** mid-build Checker (gate-unsatisfiable finding) → human decision **(b)+(c)** → brainstorm (objects-only, cloud-VLM verifier) → subagent codebase + industry research synthesis (2026-06-22).

---

## 1. Purpose (in plain words, then precisely)

**Plain:** The product's magic is noticing that the *same specific personal thing* — your red mug, your jacket — shows up across unrelated moments, and saying "these are linked." Today the engine can only count connections from *famous things it recognizes* or *text it reads off an image*. Neither proves the personal recurrence we care about. This spec adds the missing skill: **check that a recurring object is the same physical instance**, so a genuine personal connection can finally count.

**Precisely:** The mid-build Checker proved the gate is **unsatisfiable for a wedge PASS as built**: `pass_eligible ⟺ identity_meaningful ⟺ provenance ∈ {proper_noun, ocr_text} ⊆ WORLD_KNOWLEDGE_BUCKETS`, so §8 crit-6 relabels any win a "VLM-capability result," never a wedge PASS. The only channel that carries a non-world-knowledge wedge win — *visually-distinctive same instances* — was deferred (§3.5, §9). This spec builds it.

## 2. Scope & non-goals

**In scope:** objects only; a second-stage **verifier that promotes** a `generic` bridge to PASS-eligible iff its instances are verified the same physical object; the provenance-taxonomy change (b)+(c); a hybrid **DINOv2 pre-screen → cloud-VLM ensemble** mechanism; an OCR admissibility filter; the validation-methodology tightenings the research surfaced.

**Non-goals (YAGNI / deferred):** faces and places (deferred, per original §3.5); the *product* path (validation only — a one-time, frozen, offline batch; product cloud-vs-local is Gate-B); training/fine-tuning any model; CLIP-based instance matching (**rejected** — CUTE benchmark contra-indicates for same-instance); replacing the existing string-identity pipeline (this *adds* a stage).

**Standing constraints:** torch-**free at inference** (ONNX runtime only, no torch dependency); deterministic + pre-registered; tested via canned fixtures so `make verify` stays cross-platform.

## 3. Provenance taxonomy (the (b)+(c) change)

Today `identity_meaningful ⟺ provenance ∈ {proper_noun, ocr_text} ⊆ WORLD_KNOWLEDGE_BUCKETS`. New taxonomy:

| Provenance | PASS-eligible? | World-knowledge (crit-6)? | Rationale |
|---|---|---|---|
| `visual_instance` *(new)* | **Yes** | **No** | Perceptual same-instance match — the true wedge |
| `ocr_text` | Yes | **No** *(carved out — (c))* | Text *read off the image* is not the VLM's world-knowledge — per §7/§8-crit-6's own enumeration (proper-nouns/landmarks/brands) |
| `proper_noun` | Yes | **Yes** | VLM naming a known entity = world-knowledge; reported, but a win carried *solely* by it is a VLM-capability result |
| `generic` | No (unless promoted to `visual_instance`) | n/a | False-merge risk; the verifier is its only path to eligibility |

- `WORLD_KNOWLEDGE_BUCKETS` becomes `{proper_noun, landmark, brand}` (remove `ocr_text`; never add `visual_instance`). [`canonicalize.py:43`]
- `A1Verdict.world_knowledge_carried` (Task 13, unbuilt) = a PASS driven *solely* by world-knowledge buckets. With `visual_instance`/`ocr_text` carved out, a genuine wedge PASS is now structurally possible. [`a1_types.py:166`]

## 4. The verifier — architecture

```
detect_bridges → [candidate gate] → [DINOv2-ONNX crop pre-screen] → [VLM ensemble] → promote → score_all
 (tags identity)  generic + floor +   reject obvious non-matches      order-swap +    generic→         (visual_instance
                  temporal-gap        (lenient, reject-only)          self-consistency visual_instance   is eligible,
                                                                       CoT + scene-blind                  not world-knowledge)
```

### 4.1 Candidate selection + temporal guardrail
- **Candidates:** only `generic`-provenance bridges that already clear the detection floor (recur across ≥2 clusters, ≥3 members, under the common-ceiling). Bounds cost: ~tens on the smoke.
- **Temporal guardrail (ADOPT — research):** require the two bridged photos to be separated by a **pre-registered minimum time gap** (`captured_at` is available). This distinguishes a *"hidden connection across time"* (our wedge) from a *"same photo-session near-duplicate"* (noise). A near-duplicate burst is not a hidden connection.

### 4.2 Object localization (needed for the pre-screen)
DINOv2 must compare **crops of the object**, not whole images — whole-image cosine is background-dominated and would wrongly reject cross-scene recurrences (the exact signal we seek).
- **v1 (recommended):** **VLM grounding at verify-time**, scoped to candidate-bridge images only (~tens): a lightweight grounding call returns the named entity's bounding box per representative image; crop deterministically. Reuses the funded VLM, adds no detector model, and the DINOv2 *similarity* signal stays independent of the VLM *judgment* even though the box is VLM-sourced.
- **Alternative (noted, not v1):** an ONNX open-vocabulary detector (YOLO-World / GroundingDINO ONNX) for fully VLM-independent crops — more accurate/independent but a second new model. *Open item for review (§13).*

### 4.3 DINOv2-ONNX crop pre-screen (reject-only, lenient, precision-safe)
- Embed each crop with **DINOv2** via `onnxruntime` (torch-free at inference; ONNX weights from HuggingFace). Cosine-compare crops across the cluster-pair.
- **Reject-only + lenient:** the pre-screen may only **drop** a candidate when cross-crop cosine is *clearly low* (below a pre-registered lenient floor). It never promotes. A false reject costs recall (acceptable — precision-first); it can never fabricate a match. The VLM ensemble holds the precision guarantee.
- **Rejected alternatives (research):** CLIP cosine (CUTE contra-indicates for instance); deep metric learning / fine-tuning (needs in-domain training + torch). SuperGlue/LoFTR/SIFT noted as *consider-later* (low-texture failure modes; ONNX paths exist) — not v1.

### 4.4 VLM ensemble (the precision gate)
For each surviving cluster-pair, judge `m−1` representative pairs (reference = entity's most-frequent cluster). Each pair judged by an **ensemble**, all research-backed:
- **Order-swap (1a):** judge A→B *and* B→A; disagreement ⇒ not-same (neutralizes documented ~30% position bias).
- **Self-consistency (1b):** N=3–5 independent samples; **unanimity** required (implements precision-first).
- **CoT + mandatory distinguishing-feature enumeration (1c):** structured JSON forces instance-level reasoning (wear, markings) over category conflation; reasoning is auditable.
- **Scene-blind instruction (1d):** "judge ONLY the named object; ignore background/scene/people" (kills the "same living room ⇒ same mug" leniency/scene-confound bias).
- **Rubric-anchored confidence (1e):** an anchored level scale, not a free-form 0–1 (verbalized VLM confidence is miscalibrated).
- **Images-first, labeled "Image 1/2", instruction after (1f):** Anthropic-documented.
- **Frozen** prompt + model + decode params → enters the §12.4 pre-registration hash.

### 4.5 Promotion rule (precision-first)
A bridge becomes `visual_instance` (PASS-eligible) **iff** the DINOv2 pre-screen did not reject it **and** every cluster-pair's ensemble returns **unanimous SAME at ≥ τ rubric-confidence** (τ frozen, tuned on the tuning slice). A false same-instance promotion fabricates a fake connection and breaks the false-merge defense — hence unanimity. Promoted bridges carry their evidence (boxes, DINOv2 cosines, per-sample verdicts + reasons) for the §5.6.5 hallucination/manual audit.

## 5. Integration & interfaces (exact shapes — from codebase exploration)

All mirror the existing `extract_entities.py` injected-seam / pure-parser / canned-fixture conventions.
- `VerifyFn = Callable[[Path, Path, str], dict[str, Any]]` (sibling of `VlmFn`/`OcrFn`, `extract_entities.py:32`).
- **Pure** `parse_verify_response(raw) -> dict` — pulls `{same_instance: bool, confidence: float, features: [...]}`; any malformed shape → `{same_instance: False, confidence: 0.0}` (precision-first default; guard `bool`-vs-`float` like `parse_ocr_response:99`). Never raises.
- **Pure** `decide_same_instance(pairwise_raws, *, tau) -> bool` — the unanimity rule over the ensemble's raw replies.
- **Deterministic** orchestrator `verify_bridges(bridges, data_dir, input_dir, metadata, *, verify_fn, locate_fn, prescreen_fn, tau, min_time_gap, seed) -> set[str]` — resolves representatives (centroid-nearest, tie by `image_id`), localizes, pre-screens, calls the ensemble, returns promoted entity set + evidence. Iterates in sorted order.
- Promotion rewrites the **frozen** `ScoredBridge` → new instance with `provenance="visual_instance"`, `pass_eligible=True` (mirror the field-by-field rebuild at `surprise.py:137-148`).
- Lazy backend `claude_haiku_verify(image_a, image_b, entity) -> dict` — two base64 image blocks + frozen pairwise prompt; docstring "VALIDATION ONLY; not exercised by tests"; lazy-imports `anthropic`.
- `tests/test_a1_verify.py` — parser tests (inline good/garbage), decision-fn tests (unanimous-high promotes; any-low/False/disagree does not), orchestrator test with a canned `verify_fn`/`locate_fn`/`prescreen_fn`; fixtures under `tests/fixtures/a1/`.

## 6. OCR admissibility filter (closes Checker findings #2/#4; torch-free)

A layered filter at the `OcrSpan → identity-set` boundary, deps already present (`re`, `Pillow`, `rapidfuzz`):
1. **Structured-noise regex blocklist** — dates/times, pure-numeric/IDs, currency, order/transaction numbers.
2. **Min-token-length + min-alpha-ratio** — drops single chars/punctuation/symbol-heavy strings (`:`, `+`, `1`, `Q`).
3. **EXIF screenshot detection** (`PIL.getexif` Software/Make absent or screenshot signature) → drop screenshot/UI OCR.
4. **Bbox UI-zone rejection** — status-bar/notification/navigation zones (bbox already in `OcrSpan`, `a1_types.py:17`).
5. **Device-watermark blocklist** — phone-model burn-in strings (e.g. the `Galaxy S23` confound).

**Rejected:** spaCy `EntityRuler` for this (NER false-positives on decontextualized OCR fragments — consistent with the earlier NER rejection).

## 7. Correctness prerequisites (other Checker fixes — must land before the binding run)
- **§3.3 metric bug (confirmed):** make `a1_match.inter_centroid_distances` **cosine** to match `surprise.context_distance`; add a same-metric property test.
- **Freeze-hash:** pin VLM **extraction + verification** model/prompt/decode **and** the DINOv2 model id + pre-screen/τ thresholds + temporal gap + OCR filter rules into the §12.4 pre-registration hash.
- **Capitalization precision:** exclude capitalized demonyms/adjectives (`Indian`) so `traditional Indian saree` stays `generic` (and must earn eligibility via the verifier).
- **§3.8 min-spread floor:** pre-register the number on the corrected cosine scale.

## 8. Validation methodology adoptions (research — mostly confirms Rev-3 plan; new tightenings bolded)
2AFC is canonical (eliminates response-criterion bias) ✓. Power floor 80%, exact binomial ✓. New:
- **≥1 *naive non-owner* rater** — the owner recognizes their own objects from memory, not visual evidence (recall bias). Critical for validity.
- **Inter-rater reliability gate Krippendorff-α / Fleiss-κ ≥ 0.6** — below = genuine ambiguity → do not promote (`krippendorff`, `statsmodels`, `sklearn`).
- **Gold + attention-check items** embedded in the rating deck.
- **Dawid–Skene** as a calibration cross-check on majority vote (`crowd-kit`); treat rating *sessions*, not the person, as the unit where relevant.
- **Rater-side left/right position counterbalancing** in the 2AFC instrument.
- **OSF pre-registration** before any rating (stretch; complements the internal freeze) — garden-of-forking-paths defense.
- Thresholds (τ, DINOv2 floor, temporal gap) tuned on the **tuning slice, disjoint from the rater corpus** (Task 19).

## 9. Pre-registration & freezing
Everything that determines eligibility enters the §12.4 hash: VLM extract+verify {model, prompt, decode, N, order-swap}, DINOv2 {model id, crop method, lenient floor}, τ, temporal gap, OCR filter rules, the §3.8 floor. Verifier results cached + frozen like the rest of the manifest.

## 10. Cost & determinism
Ensemble cost ≈ candidates(tens) × cluster-pairs(~2) × order-swap(2) × N(3) ≈ hundreds of calls on the smoke → low thousands on the real corpus = a few dollars, one-time. DINOv2 pre-screen cuts the easy negatives. All representative selection, ordering, and iteration are seeded/sorted → reproducible.

## 11. Testing
Canned fixtures drive `verify_fn`/`locate_fn`/`prescreen_fn`; no network/weights in `make verify`. The DINOv2 ONNX path is exercised only behind an optional/gated test (model download), never in the core gate — `make verify` stays cross-platform. Real backends are VALIDATION-ONLY and unit-untested (as with the VLM/OCR backends).

## 12. Explicitly NOT doing (YAGNI)
Faces/places; product cloud-vs-local; any training/fine-tuning; CLIP instance matching; SIFT/ORB/LoFTR/SuperGlue (consider-later only); replacing string identity; a learning loop (deferred to Gate-B+ per the parent plan).

## 13. Open items for review
1. **Localization method (§4.2):** v1 recommends VLM grounding at verify-time (candidate images only). Alternative: an ONNX open-vocab detector for full VLM-independence (heavier). **Your call.**
2. **DINOv2 lenient floor + τ + temporal gap + N** are tuning parameters — pre-registered values to be set on the tuning slice; placeholders until then.
3. Whether OSF pre-registration (§8) is in-scope now or a HUMAN/OPS item.
