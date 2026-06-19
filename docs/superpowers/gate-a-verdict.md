# Gate-A (A0) Verdict — Hidden-Connections Spike

- **Date:** 2026-06-19
- **Branch:** `design/hidden-connections-spike` (unmerged; spike)
- **Milestone:** Gate-A, A0 (smallest real-data read on the owner's own photos)
- **Status:** **Exploratory PASS-like** on the pre-registered 2-arm rule — **but formally INCONCLUSIVE-by-floor** (196 photos < the pre-registered ~250 floor) **and the cleared rule validates only a retrieval baseline, not the product wedge.** See §5.

---

## 1. TL;DR
The blinded 2-arm read came back **PASS-like** by its pre-registered rule (engine beat random on "valuable" by +4, and valuable engine cards spanned all 4 fixed themes ≥3). The numbers were **independently re-verified** (exact match) and the **engine≡naive proof was re-confirmed** (all 15 bridges have `surprise=1.0`). However an adversarial review (3 independent critics, all rating their objection HIGH severity) establishes three things the PASS does **not** mean:

1. **No statistical separation.** Neither endpoint reaches p<0.05; the verdict is **2 rating-flips from collapsing to KILL**.
2. **The instrument is lenient.** The random control arm scored **67% "valuable"** — a too-lax bar driven by a single owner rating his own photos. The cleaner (but underpowered) signal is the **wrong-rate: engine 0/15 vs random 3/15**.
3. **The wedge was not tested.** Because `surprise=1.0` makes the engine arm **byte-identical to a naive CLIP-cosine arm**, "the surprise/cluster engine beats naive" has **zero evidence**. A0 validated *"CLIP-cosine cross-folder pairing beats random"* — a retrieval baseline — only.

**Net:** keep the cosine retrieval baseline; do **not** read this as a green light for the spec's surprise engine. Next step is re-scoped (§6).

## 2. What was tested
- **Corpus:** 196 of the owner's personal JPGs, re-bucketed by EXIF capture-month into 20 folders (Dec 2023 – Jun 2026). 100% EXIF coverage. Below the pre-registered ~250 floor ⇒ exploratory.
- **Arms (blinded, 15 each = 30 cards):**
  - **engine** = top-15 CLIP-cosine cross-folder image-pair "bridges" (`data/connections.json`).
  - **random** = 15 seeded random cross-folder image-pairs.
- **Instrument:** owner rated each card `obvious / valuable / wrong` on the images alone.
- **⚠️ Integrity note (process):** the un-blinding key was accidentally surfaced in-session during pre-registration. The instrument was **re-blinded** (`scripts/reblind_rating.py`, new seed 419, image content re-permuted across fixed card slots, full derangement — 0 slots retained their pair) before the owner rated. Ratings were collected on the re-blinded instrument.

## 3. Results (independently re-verified — exact match)
| Arm | valuable | obvious | wrong | n |
|---|---|---|---|---|
| **engine** | 14 (93%) | 1 | **0** | 15 |
| **random** | 10 (67%) | 2 | **3** | 15 |

- Raw valuable margin: **+4** (bar: ≥+2).
- distinct-valuable (fixed month-pair themes with ≥1 valuable engine card): **4 / 4** (bar: ≥3).
- Themes (fixed, pre-registered): **A** 2025-05↔2025-08 (11 cards), **B** 2024-09↔2025-10 (2), **C** 2025-01↔2026-01 (1), **D** 2024-09↔2025-02 (1).
- `engine cards == connections.json member_image_ids`: **True** (engine≡naive proof holds).

## 4. Pre-registered read → outcome
Rule (fixed before ratings): **PASS-like** iff `distinct-valuable ≥ 3` AND `engine valuable ≥ random valuable + 2`; **KILL-like** iff `distinct-valuable < 2` OR margin `< +2`; else BORDERLINE/TUNE.
→ distinct=4 (≥3 ✓) AND margin +4 (≥+2 ✓) ⇒ **PASS-like**. Always carried as **INCONCLUSIVE-by-floor** (196 < ~250). `compute_gate_a_verdict` was intentionally *not* used (it requires the naive arm, degenerate-equal to engine at A0).

## 5. Critical caveats (why PASS-like is not "the engine works")
Adversarial review (3 independent Opus critics; full transcript in the workflow run, summarized here):

### 5.1 Statistical — no significance, 2-flip fragility (HIGH)
- Valuable margin +4: **Fisher exact two-tailed p=0.169** (one-tailed 0.084), two-prop z=1.83 (p=0.068), 95% CI on rate diff **[-0.003, +0.537] (straddles 0)**, Cohen's h=0.71.
- Wrong-rate 0-vs-3: **Fisher two-tailed p=0.224** (one-tailed 0.112).
- **Binding gate is `distinct-valuable≥3`, and it rests on two SINGLETON themes** (C=card_0011, D=card_0008). Flipping those 2 ratings (13% of the engine arm) drops distinct to 2 ⇒ KILL. **Minimum flips to overturn the PASS = 2 of 15.**

### 5.2 Instrument validity — lenient bar (HIGH)
- **Random at 67% valuable** ⇒ "valuable" is behaving as a default, not a discriminator (single owner, own photos, single session, demand characteristics; recognition reads as "valuable"). Under a lenient-rater null (q=0.8) a +4 margin occurs ~5.3% of the time by chance — not safely below 5%.
- Engine's 93% is at a ceiling (headroom ≤ +1 card), so 93% vs 67% **overstates** separation.
- **The wrong-rate (0 vs 3) is the more trustworthy signal** — rejecting a shown pair fights acquiescence rather than riding it — but is itself underpowered at n=15/arm.

### 5.3 Construct validity — wrong construct measured (HIGH; **reframes the decision**)
- Every engine bridge has `surprise=1.0`, `n_folders=2`, `score==coherence==cosine`. The engine arm is **byte-identical to a naive top-15 cosine arm**. So the measured "engine − naive" effect is **exactly 0 by construction** — the spec's wedge has **no evidence**, not weak evidence.
- The PASS'd theme structure is **degenerate**: 11 of 15 engine bridges are one theme, and **2 hub images** (`img_3ec2de750e6c89c1`, `img_9cc17ec4278ba6f0`) anchor **8 of those 11**. The "11-card theme" is ~2 hub photos matched to neighbors — i.e. near-duplicate retrieval, the trivial behavior surprise was meant to suppress.

### 5.4 Process — key leak (mitigated)
The un-blinding key was surfaced before rating; mitigated by a full re-blind (§2). Residual risk is low (image content re-permuted; only weak month-pair signal survived), but recorded for honesty.

## 6. Recommendation / decide-next
A0 has **graduated the naive cosine retrieval into the baseline-to-beat** and given a directional (not significant) hint that it's worth keeping. It has **not** tested the product wedge. Before building A1 machinery:

- **(Gate condition) Feasibility probe first — cheap & decisive:** does the engine produce **non-degenerate** bridges (`n_members≥3` and/or `n_folders≥3`) on a larger, more-diverse corpus? If `surprise` is structurally pinned at 1.0 on real photo data, the entropy term is **algebraically inert and the spec needs revisiting** before any further build.
- **If feasible → A1, re-scoped:**
  1. Run **engine-ranked vs NAIVE-cosine-ranked** head-to-head on the same corpus (random is a strawman for the wedge).
  2. Make surprise/clustering non-degenerate (≥3-member / ≥3-folder bridges so the multiplier varies).
  3. **Harden the instrument before any FORMAL gate:** 2AFC or anchored Likert; pre-register a random-arm "valuable" ceiling (e.g. ≤30%) that voids the gate if breached; ≥3 raters incl. a non-photographer; blind raters to project stakes; report inter-rater κ.
  4. **Power & pre-register stats:** ≥40–50 pairs/arm for ~80% power at the observed effect; require Fisher/permutation **p<0.05** in addition to the margin; harden the diversity gate so a theme needs **≥2 independent cards** (no singleton-carried PASS) and de-duplicate hub images.
  5. **Corpus:** cross the ~250 floor AND deliberately raise diversity — ≥5–6 genuinely distinct capture clusters, each with enough photos for ≥3 non-redundant cross-folder bridges.
- **Gate B (Claude design)** only after a genuine, significant, wedge-testing pass — **not** off this exploratory read.

## 7. Reproducibility
- Read: `scripts/gate_a_2arm_read.py <ratings.csv>` (model-free; pre-registers the theme rule; validated on synthetic PASS/KILL fixtures).
- Re-blind: `scripts/reblind_rating.py` (seed 419).
- Data: `gate_a_rating_log.csv` (revealed arms + ratings), `data/rating_key.json` (seed 419, `reblinded:true`), `data/connections.json` (15 bridges, all `surprise=1.0`).
- Independent verification + adversarial critique: workflow `gate-a-verify-critique` (4 Opus agents).

## 8. Feasibility probe (2026-06-19) — the degeneracy is algorithmic by design; a bigger corpus cannot help
Chosen follow-up: a cheap probe of whether the 2-member/`surprise=1.0` degeneracy is a data artifact (fixable with a bigger/diverse corpus) or an algorithmic ceiling. **Algorithmic, decisively — established from code + spec, no new data:**

1. **The A0 engine is pairwise-only, no clustering.** `engine.bridge_pairs` enumerates cross-folder *pairs*; `build_connections` emits only 2-member bridges; `_surprise_two_folder()` is a literal `return 1.0`. Grep finds **no `hdbscan`/cluster/entropy code in `src/`**. Per spec §5.1 ("Phase 1 — cluster (**A1**)") and §5.3 (`theme_cluster`/`recurring_object` are **A1**), clustering and real entropy are explicitly A1 features — the engine behaves exactly as designed. ⇒ **no corpus can make the current engine emit non-degenerate bridges.**
2. **The spec's `surprise` is mathematically inert for the bridge type.** Spec §5.4 defines `surprise` = normalized **folder-entropy** (mean with time-entropy when dated). For a 2-member/2-folder pair, folder-entropy is **maximal ≡ 1.0 by definition** — so every bridge gets `surprise=1.0`, `score = coherence × 1.0 = cosine`, and the engine ranking is **identical to naive cosine even with a faithful surprise implementation.** The wedge (surprise re-ranking beating cosine) can only manifest with **≥3-member clusters** where entropy varies.
3. **Our corpus compounded it: folders ≡ capture-months.** The originally-flat 196 photos were re-bucketed by EXIF month to create cross-folder pairs at all; that makes folder-entropy and time-entropy **collinear**, so even A1's time-entropy component would stay pinned on this corpus. For `surprise` to add signal beyond folder structure, A1 needs folders that mean something **independent of capture-time** (albums / events / locations).

**Implication (refines §6):** "get a bigger corpus" is the *wrong* lever — it yields only more 2-member cosine pairs. **The wedge is unbuilt, not disproven.** To make it testable, A1 must: (a) build the clustering stage so connections can have ≥3 members and `surprise` varies; (b) implement the real folder+time entropy per §5.4; (c) run on a corpus whose folder structure is **not** just capture-month; then (d) compare engine (surprise-ranked) vs naive (cosine-ranked) head-to-head. Only then is the comparison non-vacuous.
