What this is: A point-in-time survey of open-source projects and products that already do some of the chain "personal photos -> per-image entities -> cross-image knowledge graph -> interactive graph view".
Who it's for: The img_network owner, who knows the project's A1 "recurring-entity bridges" design but has not surveyed outside tools.
What to do with it: Use it to decide build vs reuse per pipeline stage; re-open the cited URL before depending on any single row.
Status: draft

# Which existing tools already do photos -> entities -> cross-image graph -> 3D view?

Date: 2026-11-17 (all sources accessed 2026-11-17)

## Verdict

Nothing found does the whole chain end to end for a local personal photo library. The closest whole-pipeline example is an AWS sample (Rekognition + Neptune + Bedrock) that is cloud-only [S20]; the closest local products (Immich, LibrePhotos) stop after stage 2 and have no graph [S1][S2][S3][S4]. Same-physical-instance linking exists only for faces. No surveyed tool verifies that an object in photo A is the same physical object as in photo B.

## How the evidence was gathered

- Licence (SPDX), last-push date and latest release were read from GitHub's API for each repository on 2026-11-17. The repo URL is cited.
- Feature claims come from the repo README or the docs page cited. Where a page did not state something, the row says "not stated".
- Stage numbering: 1 ingest, 2 entity extraction, 3 cross-image graph, 4 interactive graph view.

## Sources fetched

- [S1] https://github.com/immich-app/immich — README feature table: "Search by metadata, objects, faces, and CLIP", "Facial recognition and clustering". AGPL-3.0. Release v3.4.1 on 2026-11-11.
- [S2] https://docs.immich.app/features/facial-recognition — face embeddings clustered with a DBSCAN-derived incremental algorithm into "people"; page covers faces only; no graph view in the UI.
- [S3] https://docs.immich.app/features/searching — CLIP contextual search, "Text in images" (OCR), people, places, tags. No relationship or graph view mentioned.
- [S4] https://github.com/LibrePhotos/librephotos — "automatic face recognition, object detection, and semantic search"; InsightFace + hdbscan face clustering; captions by LFM2.5-VL; event albums. MIT. Release 1.6.0 on 2026-11-09.
- [S5] https://github.com/photoprism/photoprism — "Automatically labels your pictures based on content and location, and recognizes the faces". README badge says AGPL 3.0; LICENSE file text is GNU AGPL v3; GitHub's licence detector returns NOASSERTION; README adds trademark and Terms of Service language and paid membership features. Release 261029 on 2026-10-29.
- [S6] https://github.com/ente/ente — README: "Face detection. Semantic search." AGPL-3.0. Pushed 2026-11-16. (Repo now resolves at ente/ente, not ente-io/ente.)
- [S7] https://support.google.com/photos/answer/6128838 — face groups for people and pets; may also group by "photos being taken close together in time" and "the same clothing across photos when a face isn't visible". No graph view mentioned.
- [S8] https://github.com/HKUDS/RAG-Anything — "Multimodal Knowledge Graph - Automatic entity extraction and cross-modal relationship discovery"; image processor produces a VLM description plus entity info. Cross-file entity merging, visual instance matching and graph visualisation are not stated on the page. MIT. Release v1.4.4 on 2026-10-28.
- [S9] https://github.com/HKUDS/LightRAG — WebUI to "insert, query, and visualize LightRAG knowledge"; 2026.05 note "Merge RagAnything into LightRAG". MIT. Release v1.5.8rc1 on 2026-11-15.
- [S10] https://github.com/microsoft/graphrag — "extract meaningful, structured data from unstructured text using the power of LLMs". Text only per README. MIT. Release v3.3.0 on 2026-10-08.
- [S11] https://developers.llamaindex.ai/python/framework/module_guides/indexing/lpg_index_guide/ — PropertyGraphIndex runs `kg_extractors` on text chunks; image input and visualisation not mentioned. Repo https://github.com/run-llama/llama_index is MIT, pushed 2026-11-14.
- [S12] https://github.com/neo4j-labs/llm-graph-builder — "Transform unstructured data (PDFs, DOCs, TXTs, YouTube videos, web pages, etc.) into a structured Knowledge Graph stored in Neo4j"; graphs viewable in Neo4j Bloom. Apache-2.0. Release v0.8.7 on 2026-07-23.
- [S13] https://github.com/topoteretes/cognee — agent memory platform with a graph visualisation guide; README evidence is about text ingestion. Apache-2.0. Release v1.6.8 on 2026-11-12.
- [S14] https://github.com/getzep/graphiti — "temporal context graphs for AI agents"; episodes with provenance. No image handling in README. Apache-2.0. Release v0.31.2 on 2026-10-20.
- [S15] https://github.com/Graphify-Labs/graphify — maps "code, docs, PDFs, images, videos" into a knowledge graph; images go through a model-based semantic pass; output `graph.html` "click nodes, filter, search". Apache-2.0. Release v0.9.111 on 2026-11-15.
- [S16] https://github.com/vasturiano/3d-force-graph — 3D force-directed graph on ThreeJS/WebGL; has an "Images as nodes" example and `nodeThreeObject`. MIT. Pushed 2026-11-05 (no GitHub release objects).
- [S17] https://github.com/vasturiano/react-force-graph — "React component for 2D, 3D, VR and AR force directed graphs". MIT. Pushed 2026-09-29.
- [S18] https://github.com/jacomyal/sigma.js — WebGL graph rendering for "thousands of nodes and edges", built on graphology. MIT. Release sigma@4.0.6 on 2026-11-10.
- [S19] https://github.com/cosmosgl/graph — "GPU-accelerated force graph layout and rendering" (WebGL, luma.gl). MIT. Release v3.6.0 on 2026-11-04. Product page https://cosmograph.app/ — runs in the browser, React library and notebook widget; pricing and licence not stated on the page.
- [S20] https://aws.amazon.com/blogs/machine-learning/build-an-intelligent-photo-search-using-amazon-rekognition-amazon-neptune-and-amazon-bedrock — dated 24 Feb 2026. Rekognition faces + labels; Neptune nodes for people, labels, categories; edges include `appears_with` and `co_occurs_with` built as images are processed; family and manager edges are hand-configured JSON; Bedrock captions. Built on AWS managed services via CDK. No interactive graph viewer described.
- [S21] https://memgraph.com/blog/from-pixels-to-knowledge-demo — dated 29 May 2025. Car photos -> Gemini extracts JSON features -> CLIP embeddings -> Memgraph nodes (Car, Manufacturer, Color) -> two-hop "relevance expansion". Category-level attributes, not instances.
- [S22] https://github.com/apple/embedding-atlas — interactive embedding map with clustering and labelling, density contours, nearest-neighbour search, image column viewer, Jupyter widget. MIT. Release v0.26.0 on 2026-10-15.
- [S23] https://github.com/Renumics/spotlight — interactive exploration of image/audio/text dataframes with embeddings. MIT. Release v1.8.2 on 2026-08-03.
- [S24] https://github.com/voxel51/fiftyone and https://docs.voxel51.com/brain/index.html — embeddings panel, similarity index, uniqueness, near and exact duplicate detection. Instance identity not addressed in the portion read. Apache-2.0. Release v1.22.1 on 2026-09-29.
- [S25] https://www.tensorflow.org/tensorboard/tensorboard_projector_plugin — Embedding Projector visualises high-dimensional embeddings with search and neighbour highlighting. Repo https://github.com/tensorflow/tensorboard is Apache-2.0, pushed 2026-11-04.
- [S26] https://github.com/graphistry/pygraphistry — Python client for GPU visual graph analytics; depends on a Graphistry server (Hub, cloud marketplace or self-hosted). Client is BSD-3-Clause. Release 0.62.1 on 2026-11-12.
- [S27] https://github.com/gephi/gephi-lite — web graph explorer using sigma.js + graphology. GPL-3.0. Release 2026-11-06.
- [S28] https://obsidian.md/help/plugins/graph — nodes are notes, edges are internal links; attachments can be shown as nodes. 2D/3D not stated.
- [S29] https://github.com/cvg/LightGlue — "matches sparse local features across image pairs"; SuperPoint, DISK, ALIKED, SIFT weights; also in Hugging Face Transformers. Apache-2.0. Pushed 2026-10-25.
- [S30] https://github.com/WildlifeDatasets/wildlife-tools — "An open-source toolkit for animal re-identification": deep embeddings with cosine similarity plus local features with LightGlue matching, with caching. MIT. Recency not shown on the page.
- [S31] https://arxiv.org/abs/2503.00359 — "Solving Instance Detection from an Open-World Perspective" (CVPR 2025): pretrained foundation models "are not specifically optimized for instance-level feature matching".
- [S32] https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch — scene graph detection on custom images with JSON output and visualisation. MIT. Pushed 2026-01-06. Graph is within one image.
- [S33] https://github.com/concept-graphs/concept-graphs — open-vocabulary 3D scene graphs; README mentions RGB-D video input and Pytorch3D. MIT. Pushed 2025-10-16.
- [S34] https://github.com/openclaw/photoscrawl — "Local-first Apple Photos crawler" building a `photos.sqlite` archive. Read from README excerpt only; licence and features not checked in depth.
- [S35] https://github.com/rom1504/clip-retrieval — CLIP embedding, index and kNN front end. MIT. Pushed 2026-03-28.

## Findings

### Stage coverage

| Name | 1 ingest | 2 entities | 3 cross-image graph | 4 graph view |
|---|---|---|---|---|
| AWS Rekognition + Neptune sample [S20] | yes (S3) | faces, labels, captions | yes: `appears_with`, `co_occurs_with` | not described |
| Immich [S1][S2][S3] | yes | faces, CLIP, OCR, places, tags | faces only, as "people" albums | no |
| LibrePhotos [S4] | yes | faces, objects, captions, places | faces only | no |
| PhotoPrism [S5] | yes | labels, faces, places | faces only | no |
| Google Photos [S7] | yes | faces, pets | face groups (plus time and clothing cues) | no |
| RAG-Anything / LightRAG [S8][S9] | documents and images | VLM description -> entities | text-name graph; cross-file merge not stated | LightRAG WebUI |
| Memgraph demo [S21] | car photos | Gemini JSON + CLIP | attribute graph | not described |
| graphify [S15] | any folder incl. images | model-based semantic pass | concept graph | `graph.html` |
| 3d-force-graph [S16] | no | no | no | yes, 3D, images as nodes |
| Embedding Atlas [S22] | dataframe | no | no (similarity map) | 2D map, not a graph |

### What reuses cleanly

- Stage 4 is the only stage with a drop-in. 3d-force-graph renders image thumbnails as nodes and takes a nodes/links JSON, which is the shape the project already writes to `data/graph_data.json` [S16].
- For 2D at larger scale, sigma.js and cosmos.gl are both MIT [S18][S19].
- Embedding Atlas is a ready diagnostic view of the CLIP space and its clusters, which is the "context substrate" in the A1 design [S22].

### What does not reuse

- Photo managers are closed pipelines. Their entity output is per-photo tags and face clusters, and none exposes a cross-photo entity graph [S1][S2][S3][S4][S5].
- GraphRAG-family toolkits build graphs from text. GraphRAG and the LlamaIndex PropertyGraph guide describe text input only [S10][S11]. RAG-Anything handles images by generating a description and entities from it [S8].
- These toolkits link entities by name. That is the same false-merge risk the A1 spec section 3.5 already scopes out ("your mug vs a stranger's mug").
- Scene-graph models produce relations inside one image [S32]. ConceptGraphs does associate objects across views but targets RGB-D video [S33].

### The same-instance gap

- Faces: solved in Immich and LibrePhotos by embedding clustering [S2][S4].
- Objects: no surveyed tool checks physical identity across photos. FiftyOne offers similarity and near-duplicate detection, which is image-level likeness [S24].
- Building blocks exist. LightGlue matches local features between two images [S29]. wildlife-tools packages embedding retrieval plus LightGlue verification for animal individuals [S30]. The CVPR 2025 paper warns that off-the-shelf foundation-model features are not tuned for instance matching [S31].

## Verdict

Reuse a viewer for stage 4 and keep building stages 2 and 3. The project's wedge (a rare entity recurring across embedding-distant clusters, with a surprise score) is not implemented by any tool surveyed. The deferred "visual same-instance check" would have to be assembled from LightGlue-style matching; nothing ships it for household objects.

## Could not verify

- PhotoGraph paper (https://ceur-ws.org/Vol-4321/paper_5.pdf): the PDF downloaded but its text could not be extracted here. A search snippet described it as a claim-based knowledge graph for personal photos using a VLM and InsightFace. [uncertain] Treat as a lead; no code repository was found.
- Apple Photos (https://support.apple.com/guide/iphone/find-photos-of-people-pets-and-places-iph9c7ee918c/ios): only navigation loaded; article body not retrieved. Memories features not verified.
- Nomic Atlas: docs URL tried returned 404. The SDK repo https://github.com/nomic-ai/nomic opened; GitHub reports no licence and no LICENSE file appears in the root listing; last push 2025-11-11. Hosted-vs-local behaviour not verified.
- Neo4j Bloom (https://neo4j.com/product/bloom/): the page loaded did not describe licence, pricing or dimensionality.
- Cosmograph pricing and licence: not stated on the page opened.
- Graphistry server licensing and free-tier terms: only the BSD-3-Clause Python client was verified.
- AWS sample repository (github.com/aws-samples/sample-serverless-image-captioning-neptune): named in the blog but not opened; licence unknown.
- Ente on-device ML details, Cognee image ingestion, Graphiti image support: not stated in the READMEs read.
- Microsoft Florence-2 GitHub repo: the path tried returned 404.
- ConceptGraphs "posed RGB-D" requirement: README confirms RGB-D video only for the refactored branch.

## Caveat

Point-in-time snapshot — web sources can change or disappear; re-verify before relying on this after ~a few months.
