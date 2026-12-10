```text
What this is:      The research findings from the November 2026 state review, as one decision table.
Who it's for:      The project owner, who knows the A1 specs and is deciding which sections to change.
What to do with it: Apply the "adopt" rows to the named spec sections before any binding run; park the rest.
Status:            reviewed (blind-checked status claims; research rows are single-agent, sources opened 2026-11-17)
```

# Recommendations from research

Entry point for this folder is [status.html](status.html). This file is the third of four.

**Conclusion: six changes are worth adopting now, and none of them needs another design loop.** Four fix things the specs already get wrong against today's facts. Two decide the viewer question cheaply.

Spec shorthand:
- **B** = `docs/superpowers/specs/2026-06-20-img-network-a1-recurring-entity-bridges-design.md`
- **V** = `docs/superpowers/specs/2026-06-22-img-network-a1-same-instance-verifier-design.md`
- **HC** = `docs/superpowers/specs/2026-06-19-img-network-hidden-connections-spike-design.md`

Full source lists: [research/practices.md](research/practices.md) (53 sources) and [research/existing-solutions.md](research/existing-solutions.md) (35 sources).

## Adopt

| # | Recommendation | Source | Spec section it changes | Stance | Reason |
|---|---|---|---|---|---|
| 1 | Re-pin the cloud vision model to a dated model ID and record it in the frozen config. The named model, Gemini 2.5 Flash, is deprecated and silently reroutes to a different model from 1 December 2026. | [Gemini deprecations](https://ai.google.dev/gemini-api/docs/deprecations), [Claude model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | B §7, V §9 | adopt | A "frozen" run would otherwise change model without any error. |
| 2 | Replace "frozen decode at temperature 0" with "cache every model response and replay the cache". Hash both the requested and the effective parameters. | [Defeating nondeterminism in LLM inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), [Gemini generate-content API](https://ai.google.dev/api/generate-content) | V §4.4, V §9, B §12.4 | adopt | Temperature 0 is not repeatable, and newer Gemini models ignore the setting. The code today has no cache at all (see status.html, stage 5). |
| 3 | Filter junk text before it can become a bridge: single characters, punctuation, dates, UI words. | Verification check V-6 in this review; V §6 already specifies the filter | V §6 (promote from "prerequisite" to "first task") | adopt | The top-scoring bridges on real data today are `1`, `-`, `+`, `:` and `Q`. |
| 4 | Fix the claim that the name-merger joins synonyms. A character-similarity threshold of 90 merges spelling variants only; it cannot join "mug" and "cup". Either drop the claim or add a small matcher on the human-review set. | [RapidFuzz fuzz docs](https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html), [LLM entity matching, 2026](https://arxiv.org/abs/2603.11051) | B §3.1 vs B §3.6 | adopt | The spec's stated goal and its mechanism disagree. Dropping the claim costs nothing. |
| 5 | Make 2D the default graph view and 3D an optional toggle. Use one viewer library that offers both. | [Graph Drawing 2025 review](https://drops.dagstuhl.de/storage/00lipics/lipics-vol357-gd2025/LIPIcs.GD.2025.11/LIPIcs.GD.2025.11.pdf), [react-force-graph](https://github.com/vasturiano/react-force-graph) | HC §7 (viewer choice, currently deferred to Gate B); no 3D section exists in any spec | adopt | The review found no general advantage for 3D. A 2D/3D switch makes the choice reversible. |
| 6 | Reuse an existing viewer instead of writing one. `3d-force-graph` (MIT licence) takes a nodes-and-links file and shows photo thumbnails as nodes. | [3d-force-graph](https://github.com/vasturiano/3d-force-graph) | HC §7 | adopt | The current graph export already has nodes and links. This is the cheapest visible win in the project. |

## Consider

| # | Recommendation | Source | Spec section it changes | Stance | Reason |
|---|---|---|---|---|---|
| 7 | Add a second, picture-based check beside the vision-model vote: local feature matching on the two crops. | [Instance retrieval re-ranking, 2025](https://arxiv.org/abs/2502.11748), [LightGlue](https://github.com/cvg/LightGlue) | V §4.3, V §4.5 | consider | Research still finds it essential in cluttered scenes. Only worth building after bridges are shown to exist. |
| 8 | Treat the same-object calibration as a hard blocker, and report accuracy per object type. | [Visual matching benchmark, 2025](https://arxiv.org/html/2501.04670v3), [same-or-not benchmark, 2025](https://arxiv.org/html/2512.23592v2) | V §4.4, V §8 | consider | A leading model scored 42.65% on one same-object benchmark. A vote of weak judges is still weak. |
| 9 | Swap the DINOv2 pre-screen for DINOv3. | [ILIAS leaderboard](https://vrg.fel.cvut.cz/ilias/) | V §4.3 | consider | 31.1 vs 18.5 on instance retrieval. Licence and export format were not verified. |
| 10 | Raise the rater-agreement bar from 0.6 to 0.667, or label results between the two "tentative". | [Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha) (secondary source) | V §8 | consider | 0.6 sits below the customary floor. Source is secondary, so not an "adopt". |
| 11 | Re-weight the balanced answer key to the real share of "same" pairs before quoting precision. | [Entity-resolution evaluation, 2024](https://arxiv.org/html/2404.05622v1) | V §8 | consider | A 30–40% "same" key overstates precision when real "same" pairs are rare. |
| 12 | Check the licence of any feature extractor added with LightGlue. SuperPoint is restrictive; ALIKED and DISK are permissive. | [LightGlue repo](https://github.com/cvg/LightGlue) | V §4.3 | consider | Only matters if row 7 is taken up. |
| 13 | State the PCA solver or seed explicitly. The clustering step itself takes no seed. | [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html) | B §4, B §12.4 | consider | Reruns were identical in this review (check V-5), so this is tidiness, not a live bug. |

## Skip

| # | Recommendation | Source | Spec section it changes | Stance | Reason |
|---|---|---|---|---|---|
| 14 | Adopt a text-to-graph toolkit (GraphRAG, LlamaIndex PropertyGraph, Neo4j builder). | [GraphRAG dataflow](https://microsoft.github.io/graphrag/index/default_dataflow/) | B §3.6 | skip | They link things by matching names, which is the exact weakness found here. |
| 15 | Replace the project with a photo manager (Immich, LibrePhotos). | [Immich](https://github.com/immich-app/immich), [LibrePhotos](https://github.com/LibrePhotos/librephotos) | none | skip | They stop at tagging and face grouping. Neither builds links between photos through objects. |
| 16 | Use a vision model as the rater instead of people. | [LLM judges vs humans](https://arxiv.org/html/2406.12624v6) | B §5.2, V §8 | skip | Even large models trail human agreement. |
| 17 | Use a hosted graph service (Graphistry). | [PyGraphistry](https://github.com/graphistry/pygraphistry) | B §6 | skip | Photos would leave the laptop. |
| 18 | GPU graph engine (cosmos.gl). | [cosmos.gl](https://github.com/cosmosgl/graph) | HC §7 | skip | Built for hundreds of thousands of points. This graph has 230. |

## What the research did not settle

- No tool was found that checks whether an object in one photo is the same physical object in another. Only faces get that treatment. This is the project's one original idea and also its hardest part.
- The nearest academic match, the "PhotoGraph" paper, could not be read (PDF text not extractable). It is worth a manual read before any verifier is built.
- No study comparing flat-screen 3D against 2D graph views was found. The 3D evidence above comes from headset studies.
