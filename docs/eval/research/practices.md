What this is: A citation-first log of 2024–2026 industry and research practice on five requirements of the A1 specs (entity resolution, same-instance verification, determinism, link-quality evaluation, 3D graph rendering).
Who it's for: Whoever decides which sections of the two A1 design specs to change.
What to do with it: Read the "Verdict" list first, then use the per-topic tables to find the spec section (§) each finding would change; re-open the cited URL before acting on any single row.
Status: draft

# Current practice vs the A1 specs — five requirements
Date: 2026-11-17 (all sources fetched 2026-11-17)

Spec shorthand used below:
- **B** = `docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md`
- **V** = `docs/superpowers/specs/2026-06-22-img-network-a1-same-instance-verifier-design.md`

Every claim carries a `[n]` reference to the Sources list. Anything that is my inference rather than a statement in a source is marked `[inference]`. Anything I could not open is in "Could not verify" and is not relied on.

## What the specs currently require

| Topic | Requirement today | Where |
|---|---|---|
| T1 Entity resolution | String-normalize + spaCy lemmatize, then `rapidfuzz` ratio ≥ 90 → most-common form; embedding-synonym clustering cut; bounded human review of gate-eligible forms; gate limited to proper nouns / OCR text / distinctive instances. OCR text passes a 6-layer admissibility + distinctiveness filter. | B §3.1, §3.5, §3.6; V §6 |
| T2 Same-instance verification | VLM grounding box → DINOv2-ONNX crop cosine as a lenient reject-only pre-screen → VLM ensemble (order-swap, N=3–5 self-consistency, unanimity, scene-blind, CoT) as the precision gate → largest-clique promotion. Local-feature matching "consider later". | V §4.1–§4.5 |
| T3 Determinism | Single master SEED; frozen config; SHA-256 over manifests + embeddings + config as the pre-registration commit; byte-identical rerun test. VLM reproducibility = frozen output cache under one recorded model-snapshot id, not temperature 0. Cloud VLM named as Gemini 2.5 Flash or Claude Haiku. | B §12.4, §7; V §9, §10 |
| T4 Evaluation | 2AFC, ≥3 blind raters (odd), majority vote per comparison, exact binomial primary, GEE secondary, Wilson CI diagnostic, N_c 60 (or 30) power tiers. Verifier: owner gold set ≥150 pairs balanced 30–40% SAME, Cohen's κ ≥ 0.6, inter-rater α/κ ≥ 0.6, OSF pre-registration. | B §5.1–§5.4; V §8 |
| T5 3D graph rendering | Not in either spec (no rendering section; only the 2AFC rating HTML is mentioned). | not in spec |

## Sources fetched

T1
1. https://arxiv.org/abs/2603.11051 — OpenSanctions Pairs (2026): 755,540 labelled pairs; rule-based matcher 91.3% F1, GPT-4o 99.0%, local DeepSeek-R1-Distill-Qwen-14B 98.2%; concludes pairwise matching is near a practical ceiling and attention should shift to blocking and other pipeline components.
2. https://arxiv.org/abs/2506.02509 — In-context clustering ER / LLM-CER (2025): LLM clusters sets of records directly instead of pairwise calls; set size, diversity and record order affect quality.
3. https://arxiv.org/abs/2310.11244 — Entity Matching using LLMs (2023, revised later): no single best prompt; prompt must be tuned per model/dataset combination.
4. https://arxiv.org/abs/2404.03868 — Extract-Define-Canonicalize (2024): open extraction then post-hoc canonicalization.
5. https://arxiv.org/html/2510.11297v1 — Are LLMs Effective KG Constructors? (2025): dedup and coreference are core steps; "human verification remains essential" for gold-standard graphs.
6. https://moj-analytical-services.github.io/splink/topic_guides/blocking/blocking_rules.html — Splink docs (current, Splink 5): a longer list of strict blocking rules beats a short list of loose ones; one rule misses true matches.
7. https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html — RapidFuzz docs: `fuzz.ratio` is the normalized Indel (character-edit) similarity; token-based variants exist.
8. https://microsoft.github.io/graphrag/index/default_dataflow/ — GraphRAG default dataflow: entities merged only when title and type are identical.
9. https://github.com/getzep/graphiti — Graphiti README: LLM structured-output dedup of entities; reliability varies on small/local models; a decision-model dedupe threshold defaults to 0.7.

T2
10. https://vrg.fel.cvut.cz/ilias/ — ILIAS project page and live leaderboard (CVPR 2025 benchmark, table updated with 2025 models).
11. https://arxiv.org/abs/2502.11748 — ILIAS abstract (2025), read via the arXiv API.
12. https://arxiv.org/html/2501.04670v3 — MMVM / "Are They the Same?" (2025).
13. https://arxiv.org/html/2502.12084v4 — VLM2-Bench (2025).
14. https://arxiv.org/html/2512.23592v2 — TWIN / FGVQA "Same or Not?" (Dec 2025, v2 Feb 2026).
15. https://arxiv.org/html/2406.07791v9 — Position bias in LLM-as-a-judge (2024, v9 Nov 2025).
16. https://github.com/cvg/LightGlue — LightGlue repo (ICCV 2023).
17. https://arxiv.org/abs/2406.09756 — MASt3R (2024).
18. https://github.com/Parskatt/RoMa — RoMa repo (CVPR 2024).
19. https://ai.google.dev/gemini-api/docs/image-understanding — Gemini image-understanding docs (current).
20. https://platform.claude.com/docs/en/build-with-claude/vision — Claude vision docs (current).
21. https://github.com/facebookresearch/sam3 — SAM 3 repo (2025; SAM 3.1 update dated 03/27/2026).
22. https://github.com/IDEA-Research/GroundingDINO — Grounding DINO repo.
23. https://arxiv.org/abs/2604.05039 — ID-Sim (Apr 2026), abstract only.
24. https://arxiv.org/abs/2508.10104 and https://github.com/facebookresearch/dinov3 — DINOv3 (Aug 2025).

T3
25. https://platform.claude.com/docs/en/about-claude/glossary — Anthropic glossary (current).
26. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ — Thinking Machines (Sep 2025).
27. https://arxiv.org/abs/2408.04667 — Non-Determinism of "Deterministic" LLM Settings (2024, v5).
28. https://arxiv.org/abs/2506.09501 — Numerical sources of nondeterminism in LLM inference (2025).
29. https://ai.google.dev/gemini-api/docs/deprecations — Gemini deprecations (current).
30. https://ai.google.dev/api/generate-content — Gemini generation-config reference (current).
31. https://ai.google.dev/gemini-api/docs/models — Gemini model version name patterns (current).
32. https://platform.claude.com/docs/en/about-claude/model-deprecations — Claude model deprecations (current).
33. https://docs.pytorch.org/docs/2.15/notes/randomness.html — PyTorch 2.15 reproducibility note (2026).
34. https://umap-learn.readthedocs.io/en/latest/reproducibility.html — UMAP 0.6 reproducibility page.
35. https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html — scikit-learn 1.9.1 HDBSCAN.
36. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html — scikit-learn 1.9.1 PCA.
37. https://www.cos.io/initiatives/prereg — Center for Open Science preregistration page.
38. https://vcrpy.readthedocs.io/en/latest/ — VCR.py record/replay docs.

T4
39. https://www.vldb.org/pvldb/vol17/p2392-marchesin.pdf — Efficient and Reliable Estimation of KG Accuracy (PVLDB 2024), first 6 pages read.
40. https://arxiv.org/abs/2502.18961 — Credible Intervals for KG Accuracy Estimation (2025), abstract.
41. https://arxiv.org/html/2404.05622v1 — How to Evaluate Entity Resolution Systems (2024).
42. https://github.com/OlivierBinette/er-evaluation — ER-Evaluation package README.
43. https://arxiv.org/html/2406.12624v6 — Judging the Judges: alignment and vulnerabilities (2024, v6).
44. https://en.wikipedia.org/wiki/Krippendorff%27s_alpha — secondary source quoting Krippendorff's customary thresholds.

T5
45. https://github.com/vasturiano/3d-force-graph — 3d-force-graph README.
46. https://github.com/vasturiano/react-force-graph — react-force-graph README.
47. https://github.com/jacomyal/sigma.js and https://www.sigmajs.org/get-started/quickstart/ — sigma.js (docs now cover v4).
48. https://github.com/cosmosgl/graph — cosmos.gl README.
49. https://github.com/graphistry/pygraphistry — PyGraphistry README.
50. https://github.com/anvaka/ngraph.forcelayout — ngraph.forcelayout README.
51. https://drops.dagstuhl.de/storage/00lipics/lipics-vol357-gd2025/LIPIcs.GD.2025.11/LIPIcs.GD.2025.11.pdf — Graph perception in immersive environments (Graph Drawing 2025), first 6 pages read.
52. https://arxiv.org/abs/2001.06462 — Mental Maps in Immersive Network Visualization (2020), abstract.
53. https://arxiv.org/abs/2301.11516 — Embodied interaction in network visualization (2023), abstract.

## Findings

### T1 — Cross-image entity resolution

| Finding | vs spec | Would change | Stance |
|---|---|---|---|
| `fuzz.ratio` is a character-edit similarity [7], so a ≥90 cut merges spelling variants only. The spec's own motivating example (`mug`/`cup`/`coffee mug`, B §3.1) cannot merge under it `[inference]`. | Conflict (internal) | B §3.6, B §3.1 | Adopt: either add a synonym step for gate-eligible forms or restate what §3.6 is expected to fix. |
| LLM pairwise matching reaches 99.0% F1 against 91.3% for a production rule matcher; a local 14B model reaches 98.2%; the authors say matching is near ceiling and the remaining leverage is in blocking and clustering [1]. | Conflict (spec has no LLM matcher) | B §3.6 | Consider: LLM match only on candidate pairs that survive blocking, within the already-bounded review set. |
| Good blocking uses several strict rules rather than one loose rule, because any single rule misses true matches [6]. | Partial conflict (single rule) | B §3.6 | Consider: add a second key (lemma-equal, token-set) to generate candidates. |
| LLM matcher prompts do not transfer; they must be tuned per model and dataset [3]. | Agrees with freeze-on-tuning-slice discipline | B §12.4 | Adopt if an LLM matcher is added: prompt enters the hash. |
| A mainstream graph pipeline merges only on identical title + type by default [8]; another uses LLM structured-output dedup and warns it is unreliable on small local models [9]. | Agrees (lightweight default is normal); caution for local-VLM product path | B §3.6, B §7 | Skip embedding clustering for now; note the local-model risk. |
| LLM-built graphs still need human verification for gold quality [5]. | Agrees with bounded human review | B §3.6 | Keep. |
| In-context clustering cuts LLM calls versus pairwise but is sensitive to set size and record order [2]. | Not in spec | B §3.6 | Skip at this corpus size (order sensitivity adds a determinism burden). |

### T2 — Same-instance verification

| Finding | vs spec | Would change | Stance |
|---|---|---|---|
| On the ILIAS instance-retrieval leaderboard, frozen DINOv3-L scores 31.1 / 26.5 mAP@1k (5M / 100M distractors) against DINOv2-L at 18.5 / 15.3 and SigLIP2-L@512 at 25.3 / 20.8 [10]. | Conflict with the DINOv2 choice | V §4.3 | Consider swapping the pre-screen backbone; check licence and ONNX export first (not verified). |
| ILIAS finds local descriptors in re-ranking "still a key ingredient", especially under severe background clutter [11]. | Conflict with "SuperGlue/LoFTR consider-later" | V §4.3, V §4.5 | Consider a local-feature check as a second independent signal on crops. |
| LightGlue code and weights are Apache-2.0, but SuperPoint carries a restrictive licence; ALIKED is BSD-3 and DISK Apache [16]. | Not addressed | V §4.3 | Adopt as a constraint if local features are added (use ALIKED or DISK). |
| Domain-fine-tuned retrieval models excel in-domain and fail on general instances [11]. | Agrees with rejecting metric learning | V §4.3 | Keep. |
| VLMs are weak at "same instance?": GPT-4o scores 42.65% overall on MMVM [12]; GPT-4o sits about 35 points below human on VLM2-Bench, and models do worse on objects than on people [13]; Gemini 2.5 Flash ranges roughly 68–92% across FGVQA same-or-not columns [14]. | Agrees with the caution, but challenges the VLM as the sole precision gate | V §4.4, V §8 | Adopt: treat the §8 calibration gate as a hard blocker and report per-category accuracy. |
| Position bias in pairwise LLM judging is systematic, varies by judge and task, and is strongest when the quality gap is small [15]. | Agrees with order-swap | V §4.4 | Keep. |
| Gemini natively returns `box_2d` as `[ymin, xmin, ymax, xmax]` normalized to 0–1000 [19]; Claude returns absolute pixel coordinates relative to the resized image [20]. | Agrees with VLM grounding; adds a per-provider crop rule | V §4.2 | Adopt: freeze the coordinate convention per backend in the hash. |
| SAM 3 segments all instances of an open-vocabulary concept from a short text phrase [21]; Grounding DINO is Apache-2.0 open-set detection [22]. | Updates the "alternative" list | V §4.2, V §13 | Consider SAM 3 as the VLM-independent localizer. |
| Dense matchers (MASt3R [17], RoMa [18]) are robust to extreme viewpoint change and give per-match certainty. | Not in spec | V §4.3 | Skip for v1 (heavy, torch). |

### T3 — Determinism and reproducibility

| Finding | vs spec | Would change | Stance |
|---|---|---|---|
| Vendors and studies agree temperature 0 is not deterministic: Anthropic states it outright [25]; 1,000 identical temperature-0 requests gave 80 distinct completions [26]; accuracy varied up to 15% across identical "deterministic" runs [27]; batch size and GPU count alone change outputs [28]. | Agrees | V §9 | Keep "cache, not temp=0". |
| `gemini-2.5-flash` is deprecated; from 1 December 2026 all API requests to it are automatically routed to `gemini-3.5-flash-lite` [29]. | Conflict: the named validation model silently becomes a different model | B §7, V §9 | Adopt: rename the model, record the model version returned in each response, and state that the frozen cache is the only replay path. |
| The Gemini `temperature` field "is no longer supported and is silently ignored on Gemini 3.6 Flash and newer models"; `seed` is an optional decoding seed [30]. | Conflict with "frozen decode" as a controllable setting | V §4.4, V §9 | Adopt: hash requested and effective decode params; do not assume temperature is honoured. |
| Claude 3.5 Haiku was retired 19 Feb 2026; `claude-haiku-4-5-20251001` is active with retirement "not sooner than October 15, 2026" [32]. Gemini `latest` aliases can be repointed with two weeks' notice [31]. | Spec says only "Claude Haiku" | B §7 | Adopt: pin a dated model ID, never an alias. |
| PyTorch does not guarantee identical results across releases, platforms, or CPU vs GPU, even with identical seeds [33]. | Agrees with hashing `embeddings.npy` rather than recomputing | B §12.4 | Keep; scope the byte-identity test to "same machine, same versions". |
| scikit-learn `HDBSCAN` exposes no `random_state` parameter [35]; `PCA` uses `random_state` only for the arpack/randomized solvers [36]; UMAP is exactly reproducible with a fixed `random_state`, which forces single-thread layout in the compatibility path [34]. | Partial conflict: "SEED to clusterer" is a no-op for HDBSCAN `[inference]`, and the PCA-50d step has no solver or seed specified | B §4, B §12.4 | Adopt: specify `svd_solver='full'` or a seed for PCA; correct the wording. |
| Preregistration means fixing the plan before data collection or analysis and reporting changes transparently [37]. Record/replay of HTTP interactions is a standard deterministic-test pattern [38]. | Agrees | B §12.4, V §8, V §9 | Keep. |

### T4 — Evaluating link quality with little ground truth

| Finding | vs spec | Would change | Stance |
|---|---|---|---|
| For accuracy estimated from a small annotated sample, Wilson intervals beat Wald (no zero-width or overshooting intervals) and can be adjusted for clustered or stratified sampling [39]. | Agrees | B §5.3 | Keep. |
| Naive pairwise precision computed on a benchmark set is over-optimistic; representative entity-centric sampling with weighting is recommended, and an open package gives pairwise P/R, B-cubed and cluster metrics with uncertainty [41][42]. | Conflict: the gold set balanced to 30–40% SAME is not representative, so P/R on it is not corpus precision `[inference]` | V §8 | Adopt: reweight to the real SAME prevalence, or add a small random-sample precision estimate. |
| The specs define no cluster-quality metric (pairwise or B-cubed) for the canonical map itself [42]. | Gap | B §3.6, B §8 | Consider on the bounded review set only. |
| Customary reliability thresholds: α ≥ 0.800 reliable, 0.667–0.800 tentative only, below 0.667 discard [44]. | Conflict: the spec gate of ≥ 0.6 sits below the customary floor | V §8 | Consider raising to 0.667 or labelling 0.6–0.667 as tentative. |
| Only the largest LLM judges align reasonably with humans, they remain behind inter-human agreement, and percent agreement hides large score differences [43]. | Agrees with human raters and chance-corrected agreement | B §5.2, V §8 | Skip LLM-as-judge as a rater substitute; allowed as a non-gating pre-check. |
| Bayesian credible intervals are proposed as easier to interpret than confidence intervals for graph accuracy [40]. | Not in spec | B §5.3 | Skip for the gate; optional in reporting. |

### T5 — 3D graph rendering (not in spec)

| Finding | vs spec | Would change | Stance |
|---|---|---|---|
| 3d-force-graph renders with ThreeJS/WebGL, uses d3-force-3d or ngraph for physics, has a `numDimensions` setting (1, 2 or 3), is MIT, and its own "larger graph" example is ~4k elements [45]. | n/a | New section | Consider for a 3D view at ~1k–5k nodes. |
| react-force-graph ships 2D, 3D, VR and AR components with identical interfaces [46]. | n/a | New section | Adopt if React: the 2D/3D decision becomes reversible. |
| sigma.js is 2D WebGL on graphology, aimed at "thousands of nodes and edges" [47]. | n/a | New section | Consider as the 2D default. |
| cosmos.gl computes layout and rendering on the GPU and handles hundreds of thousands of points and links in real time (MIT) [48]. | n/a | New section | Consider only if the graph nears 50k nodes. |
| PyGraphistry targets Graphistry Hub or self-hosted GPU servers [49]. | Conflict with local-first privacy (B §6) | — | Skip. |
| ngraph.forcelayout works in any dimension but memory cost grows exponentially per added dimension [50]. | n/a | New section | Note as a cost of 3D layout. |
| Evidence on 3D: a 2025 review states there is "no general superiority" of stereoscopic 3D over 2D and that results depend on graph, task and interaction [51]; an immersive study found better structure interpretation for larger networks but 2D better for spatial-memory tasks [52]; embodiment helped only for a whole-graph task [53]. All three concern immersive or stereoscopic 3D, not flat-screen 3D. | n/a | New section | Default to 2D; offer 3D as an optional toggle, not the primary view. |

## Verdict

1. **Fix the model pinning first (B §7, V §9).** The named validation model, Gemini 2.5 Flash, is deprecated and is silently rerouted to a different model from 1 December 2026, and newer Gemini models ignore `temperature` [29][30]. The spec's cache-based design survives this, but the model name, the "frozen decode" wording and the snapshot check need rewriting.
2. **Strengthen the visual evidence around the VLM gate (V §4.3, §4.4, §8).** Published benchmarks put frontier VLMs well below humans on same-instance judgement [12][13][14], while retrieval research still finds local-feature verification essential under clutter [11] and DINOv3 clearly ahead of DINOv2 [10].
3. **Close the canonicalizer gap (B §3.6).** A character-edit threshold cannot merge synonyms [7], and current practice puts an LLM matcher behind blocking with near-ceiling accuracy [1].
4. **Tidy two evaluation thresholds (V §8).** The balanced gold set needs prevalence reweighting before its precision is quoted [41], and the 0.6 agreement gate is below the customary 0.667 floor [44].
5. **3D rendering has no spec section.** If one is added, the evidence supports 2D as default with 3D optional [51][52].

## Could not verify

- OpenAI `seed` / `system_fingerprint` documentation (both URLs returned HTTP 403).
- Hugging Face docs for OWLv2, Grounding DINO and Florence-2 (HTTP 403); Florence-2 not opened at all.
- OSF preregistration page (JavaScript-only); COS page [37] used instead.
- DINOv3 licence terms and ONNX export path; DINOv2 vs DINOv3 behaviour on small object crops specifically.
- ILIAS full paper text (abstract and project page only); ID-Sim beyond its abstract.
- Any study comparing flat-screen (non-stereoscopic) 3D with 2D node-link views; any measured frame-rate benchmark for these libraries at 50k nodes; deck.gl graph-layers capabilities (page opened, no usable detail).
- Sample-size guidance specific to very small corpora; 2AFC methodology literature; Dawid–Skene practice; LLM-as-judge validity for image-pair or graph-link judging specifically.
- Inlier-count thresholds for local-feature same-instance decisions.
- Claude model-ID versioning page (fetch returned an empty shell); whether current Claude models restrict sampling parameters.
- Krippendorff thresholds come from a secondary source [44], not the original text.

## Caveat
Point-in-time snapshot — web sources can change or disappear; re-verify before relying on this after ~a few months. The model-deprecation rows [29][30][32] are the most time-sensitive and should be re-checked on the day the spec is edited.
