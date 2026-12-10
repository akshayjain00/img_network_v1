```text
What this is:      The live status board of the November 2026 read-only review of img_network.
Who it's for:      Anyone resuming or auditing the review; assumes no prior context.
What to do with it: Read "Pending / next", then the verification log; decisions are in DECISIONS.md.
Status:            final
```

# BOARD — current state & handoff
# Mutable, single-writer (orchestrator). Reference decisions by ID (see D-NNN); do not restate them.
# Done-test: a fresh zero-context agent can continue from this file alone.
Updated: 2026-11-17 (orchestrator) — review complete

## Mode
PARALLEL for Step 3 only (4 independent read-only evidence agents, breadth, none writes the board); SEQUENTIAL otherwise. See D-006.

## Task
Read-only evaluation of img_network. EVALUATE and DECIDE only — no implementation, refactor or fix. Deliverables: docs/eval/{status.html, critique.md, recommendations.md, way-forward.md}. Subagent budget: 5 total (4 evidence + 1 blind checker).

## Roster
- orchestrator (me) — synthesis + sole writer of DECISIONS / BOARD / deliverables
- A roadmap-archaeologist (done) — original roadmap + every revision, dated, with path+SHA
- B implementation-auditor (done) — component map on f52b97a with works/partial/stub/missing
- C existing-solutions-researcher (done) — OSS/products doing image → entities → KG → 3D view
- D practices-researcher (done) — entity resolution, same-instance verification, determinism, KG eval, 3D rendering
- E blind-checker (done) — 18 bare claims: 16 hold, 2 partly, 0 refuted → D-016

## Pending / next
All seven steps of the brief are complete. Nothing is in flight.
1. If resumed: the owner's next action is in docs/eval/way-forward.md (Step 1: merge the 5 side-branch commits, make setup repeatable). This review implemented none of it.
2. Open items this review could not close: extraction + search not run (D-011); cloud-VLM run-to-run noise (D-014); ignored-file comparison between the two clones (D-003).

## Deliverables (entry point first)
- docs/eval/status.html — START HERE: pipeline map, plan-vs-built timeline, pending list, 43-item status table
- docs/eval/critique.md · docs/eval/recommendations.md · docs/eval/way-forward.md
- docs/eval/research/existing-solutions.md · docs/eval/research/practices.md (subagent research logs)

## Shared context (facts the work depends on)
Branch table — every SHA from `git rev-parse` this session (2026-11-17, after `git fetch --all --prune`):

| Ref | SHA | Tip date | Ahead / behind default (codex) | Uniquely contains |
|---|---|---|---|---|
| origin/codex/image-kg-mvp (default) | fabd92fe7ffea79f6728bc1b747a16052d727a9b | 2026-07-03 | — | nothing unique; merge commits fabd92f, 0faa7e4 only |
| origin/claude/continue-and-proceed-9otdad | f52b97af7c85a65627293c651cea3e421513cbf8 | 2026-07-04 | 5 ahead / 2 behind (merges) | CODE+TESTS: a1_split, a1_cards, a1_freeze, a1_verdict, Florence-2 backend in extract_entities + 6 test files (1,329 insertions, 14 files). No PR. |
| origin/design/a1-recurring-entity-bridges | 50489e195792847c67939ac1442f8e447557632c | 2026-06-29 | 0 ahead / 3 behind | nothing unique (newest spec commit, but also on codex + continue) |
| origin/claude/zen-bohr-gniupd | f6ca11ae9248eeab6d4f50259482258a71a6ecdd | 2026-06-21 | 2 ahead / 21 behind | 2 superseded duplicate commits (D-005) |
| origin/design/hidden-connections-spike | b5ea9c3adf9eaf182d0e8171fefdec814bc594a5 | 2026-06-19 | 0 ahead / 40 behind | nothing unique (merged via PR #1) |
| Desktop clone HEAD | 13604a7758cbcfd9ec0eaa0ea974fe1d446e2ccd | 2026-06-2x | 0 ahead / 4 behind | nothing unique (D-003) |

- Newest code: D-001. Newest spec: D-002. Clone hygiene: D-003, D-004.
- PRs (gh pr list --state all): #1 spike→codex merged 2026-06-19; #2 design/a1→codex merged 2026-07-03; #3 continue-and-proceed→codex merged 2026-07-03. No open PRs.
- Git-ignored local-only material in dev clone: data/ (connections.json, entities.jsonl, embeddings.npy, metadata.jsonl, rating_key.json, …), input_images/ (20 month folders), viz/ (roadmap.html, spec-review.html, rating.html, thumbs), .openai_key, .gemini_key, yolov8n.pt. See D-007.
- Dev clone has no .venv; system python is 3.9.6; `uv` is installed. Desktop clone has a .venv (not to be touched).

## Learnings / caveats
- The default branch is NOT the newest code: 5 A1 commits sit unmerged with no PR (D-001).
- Makefile `verify` target lists an explicit subset of test files; a "make verify passes" claim does not cover all tests.

## Subagent report log
(each report summarised here before the orchestrator acts on it)

### B — implementation auditor (received 2026-11-17, static read of f52b97a, nothing run by B)
- Two layers confirmed: MVP (CLIP+YOLO → NetworkX → 2D pyvis) and `src/connections/` research layer. 26 test files / 159 `def test_`.
- ONE end-to-end command exists and it is MVP-only: `python main.py run` (main.py:368).
- A0: `main.py connections|rating|verdict` wired. Engine "surprise" is constant 1.0 (engine.py:36-38), so engine arm ≡ naive arm.
- A1: NO CLI entry point. `scripts/a1_feasibility_probe.py` wires cluster → OpenAI VLM + ocrmac → canonicalize → bridge → surprise → naive groups and prints counts. `diversity`, `a1_split`, `a1_cards`, `a1_freeze`, `a1_verdict` have zero importers outside tests/.
- Bridge = same canonical STRING in ≥2 images across ≥2 clusters (bridge.py:36-95); no pixel/embedding comparison. Same-instance verifier: no code. 3D rendering: no code.
- Freeze hash does not bind behaviour (HDBSCAN params hard-coded; VLM calls set no temperature/seed).
- `openai`, `ocrmac` in no requirements file. `make verify` omits test_graph/test_state/test_report.
- B's predictions to test by running: (1) `main.py verdict` on the committed CSV prints PASS while the doc says INCONCLUSIVE; (2) capitalised generic strings pass as bridges; (3) README conda setup pulls transformers 5 and fails 196/196 while exiting 0.
- Local run evidence: data/ shows extract ran 2026-06-19 (196/196 after one 196/196 failure), connections 15, rating 30 cards 2-arm, entities.jsonl 196 rows 2026-06-21; no graph_data.json / viz/index.html — `run` never completed locally.

### A — roadmap archaeologist (received 2026-11-17)
- Roadmap versions: v0 MVP (91c584d, 2026-02-12) → v1 Hidden-Connections spike spec (be1a397→f10ed4b, 06-19) with Gate-0 → Gate A (A0, A1) → Gate B → invest → v1c A0 verdict (9cb495c, b5ea9c3) → v2 A1 recurring-entity bridges spec (91691fe→640eed5, 06-20) + plan Rev 3 (d0113f3, Tasks 0–20) → v3 same-instance verifier spec (33a8d5a→50489e1, 06-22→06-29). 43 planned items R-01…R-43 returned with path+SHA.
- NO 3D mesh / 3D graph view was ever planned in any git source or local viz file; only "graph mesh" wording in README (pyvis). Graph-library choice deferred to Gate B (HC-spec §7).
- Gates: Gate A/A0 verdict "formally INCONCLUSIVE-by-floor" (196 < 250 floor), engine 14/15 vs random 10/15, Fisher p=0.169, run 2-arm not the pre-registered 3-arm. A1 feasibility: local untracked `.superpowers/sdd/progress.md` says 0 genuine PASS-eligible bridges after fix, 1 (false positive) with OCR. A1 gate, SI calibration, Gate B: no verdict recorded.
- Spec loops: HC-spec 6 commits/493 lines; A1-spec 6/322; SI-spec 6/190; deleted channel spec 4/169; plans 803/1279/810 lines.
- Gaps: no plan for the verifier; no committed A1 feasibility result; README never updated since 91c584d; real ≥500–1000 corpus not acquired; no raters recruited.

### C — existing-solutions researcher (received 2026-11-17; file docs/eval/research/existing-solutions.md, 35 sources)
- Nothing does the whole chain locally. Photo managers (Immich AGPL-3.0, LibrePhotos MIT) stop at extraction + face clustering. GraphRAG-family tools link entities by text name only.
- No tool verifies same physical OBJECT instance across photos; only faces. Parts exist: LightGlue (Apache-2.0), wildlife-tools pattern (MIT).
- Viewer is off-the-shelf: 3d-force-graph (MIT, images-as-nodes), sigma.js (MIT, 2D), cosmos.gl (MIT).

### D — practices researcher (received 2026-11-17; file docs/eval/research/practices.md, 53 sources)
- Named validation model Gemini 2.5 Flash is deprecated and auto-reroutes from 2026-12-01; newer Gemini ignores temperature → spec B §7 / V §9 need re-pinning.
- Frontier VLMs score far below humans on same-instance matching; local-feature verification still a key ingredient; DINOv3 well ahead of DINOv2 on instance retrieval → V §4.3–4.5, §8.
- rapidfuzz ratio ≥90 cannot merge synonyms the spec says it must (B §3.1 vs §3.6).
- κ/α gate of 0.6 is below the customary 0.667 floor; balanced gold set needs prevalence reweighting (V §8).
- 3D: no general superiority over 2D; make 2D default, 3D a toggle.

### Agreement / conflict between A and B (to verify by running — Step 5)
- AGREE: no 3D anywhere; verifier is spec-only; A1 downstream (cards/freeze/verdict) has no data path.
- B says `main.py verdict` would print PASS; A quotes the doc saying `compute_gate_a_verdict` was "intentionally not used". Not a conflict, but I will run it (check V-2).

## Verification log (orchestrator, 2026-11-17) — see D-009…D-014
Env: `.venv` py3.11; S = session scratchpad (not durable). Outputs never written to repo data/ or viz/.
| # | Check | Command | Result |
|---|---|---|---|
| T-1 | Full test suite | `.venv/bin/python -m pytest tests -q -p no:cacheprovider` | 168 passed (first run 163/5 before spaCy model) |
| T-2 | Project gate | `PATH=.venv/bin:$PATH make verify` | FAIL: mypy 1 error extract_entities.py:412; ruff ok |
| V-0 | Pipeline stage 1 on 12 real photos | `main.py --config S/run1/config.yaml run` | BLOCKED: huggingface.co 403 corporate policy (D-011); exit 1 |
| V-1 | Stages 2-4 on real 196-photo data | `main.py --config S/run2/config.yaml build-graph / visualize / validate / status` | 230 nodes, 1,049 edges (CONTAINS 319, SIMILAR_TO 705, CO_OCCURS 25); index.html 314 KB, vis-network, 2D; valid:true |
| V-2 | A0 numbers recomputed | python over gate_a_rating_log.csv + data/rating_key.json, scipy fisher_exact | 14 vs 10 valuable, p=0.1686 — matches doc |
| V-3 | A0 determinism | `main.py connections --out c1.json` twice + diff vs data/connections.json | identical ×2 and identical to June output |
| V-4 | A0 shipped verdict command | `main.py verdict --ratings gate_a_rating_log.csv` | prints PASS; doc says formally INCONCLUSIVE |
| V-5 | A1 chain replay + determinism | `python S/a1_chain.py` (probe steps on cached entities.jsonl) | 22 clusters / 91 bridges / 1 PASS-eligible / 1 constructible; rerun identical |
| V-6 | "Bridge = same object?" | visual check of the PASS-eligible bridge; top-surprise list; synthetic "Table" | FALSIFIED — category/string match, punctuation bridges |
| V-7 | Unrelated images, no shared string | synthetic | 0 bridges (holds) |
| V-8 | VLM stability | Jaccard of two June runs | 0.125 median, confounded by prompt change (D-014) |
