"""A1 ⛔ feasibility pre-gate probe (Task 8) — thin real-data caller.

Sequences the GATED, already-tested A1 engine seams over the A0 196-photo set to
read out the §6.1 tier-selection quantity (CONSTRUCTIBLE MATCHED COMPARISONS) and
the surrounding feasibility signals. This script holds NO logic of its own — the
composable pieces all live in ``src/connections/*`` and are unit-tested there; we
only sequence them and print a report.

This is a SMOKE on the A0 196 set: nothing here is frozen or pre-registered. The
binding tier decision is taken later on the real >=500-1000 corpus. OCR is ON
(macOS Vision via ocrmac); on-image text feeds the §3.5 identity set.

Run:
    PATH="$(pwd)/.venv/bin:$PATH" python scripts/a1_feasibility_probe.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.connections import a1_match, bridge, canonicalize, cluster, surprise
from src.connections.a1_types import FrozenConfig
from src.connections.engine import l2_normalize
from src.connections.extract_entities import extract_corpus, ocrmac_ocr, openai_vlm
from src.connections.io import load_aligned

SEED = 7
PROVISIONAL_MIN_SPREAD = 0.15  # provisional only — NOT frozen (binding on real corpus)


def main() -> None:
    config = FrozenConfig(seed=SEED)

    # 1. Load + normalize the A0 corpus.
    embeddings, metadata = load_aligned(Path("data"))
    image_ids = [m["image_id"] for m in metadata]
    n_photos = len(metadata)
    normed = l2_normalize(embeddings)

    # 2. Cluster contexts (HDBSCAN, deterministic; no UMAP for the smoke).
    labels = cluster.cluster_contexts(normed, seed=SEED, use_umap=False)
    sizes = cluster.cluster_sizes(labels)
    n_noise = sizes.get(-1, 0)
    noise_pct = 100.0 * n_noise / n_photos
    centroids = cluster.cluster_centroids(embeddings, labels)
    real_cluster_ids = sorted(cid for cid in sizes if cid != -1)
    n_clusters = len(real_cluster_ids)

    # 3. image_id -> cluster_id map (metadata row order == embedding row order).
    image_to_cluster = cluster.labels_to_image_cluster_map(image_ids, labels)

    # 4. Extract entities via the OpenAI VLM + on-device macOS Vision OCR (ocrmac).
    #    High-conf OCR text is appended to entities by build_entity_record and
    #    retained as ocr_text spans (which seed the §3.5 identity ocr_terms below).
    records = extract_corpus(
        Path("data"),
        Path("input_images"),
        vlm_fn=openai_vlm,
        ocr_fn=ocrmac_ocr,
        conf_floor=0.5,
    )
    record_dicts = [dict(r) for r in records]
    all_raw_entities = [e for r in record_dicts for e in r["entities"]]
    n_raw = len(set(all_raw_entities))
    n_ocr_spans = sum(len(r["ocr_text"]) for r in record_dicts)
    n_images_with_ocr = sum(1 for r in record_dicts if r["ocr_text"])

    # 5. Canonicalize + invert.
    cmap = canonicalize.build_canonical_map(all_raw_entities)
    canonical_by_image = canonicalize.apply_canonical_map(record_dicts, cmap)
    e2i = canonicalize.entity_to_images(canonical_by_image)
    n_canonical = len(e2i)

    # 6. Identity + provenance closures. ocr_terms = the corpus's on-image text
    #    (lowercased), the §3.5 channel by which OCR-derived names are identity-
    #    meaningful. NOTE: matched as canonical.lower() in ocr_terms; an OCR term
    #    whose canonical surface shifts under lemmatize/fuzzy-merge is still caught
    #    by the capitalization channel WHEN its canonical surface keeps an
    #    uppercase token (place/brand text usually does). Narrow residual gap:
    #    an all-lowercase canonical whose lemma also drifts is missed by both.
    ocr_terms: set[str] = {
        span["text"].lower() for r in record_dicts for span in r["ocr_text"]
    }
    identity_fn = canonicalize.make_identity_fn(ocr_terms)
    provenance_fn = lambda e: canonicalize.classify_provenance(e, ocr_terms)  # noqa: E731

    # 7. Detect bridges (model-free detection floor).
    bridges = bridge.detect_bridges(
        e2i,
        image_to_cluster,
        sizes,
        identity_fn=identity_fn,
        n_photos=n_photos,
        common_ceiling=0.1,
        min_cluster_members=3,
    )

    # 8. Spread probe over the rater-corpus centroids.
    #    inter_centroid_distances / min_spread_ok take a stacked 2D array;
    #    cluster.cluster_centroids returns a dict, so stack it in id order.
    centroid_matrix = (
        np.stack([centroids[cid] for cid in real_cluster_ids])
        if real_cluster_ids
        else np.empty((0, embeddings.shape[1]), dtype=np.float32)
    )
    rater_dist = a1_match.inter_centroid_distances(centroid_matrix)
    spread_ok = a1_match.min_spread_ok(centroid_matrix, floor=PROVISIONAL_MIN_SPREAD)

    # 9. Score surprise + finalize PASS-eligibility (centroids dict feeds the scorer).
    scored = surprise.score_all(
        bridges,
        n_photos=n_photos,
        centroids=centroids,
        config=config,
        rater_inter_centroid_dist=rater_dist,
        provenance_fn=provenance_fn,
    )
    pass_eligible = [sb for sb in scored if sb.pass_eligible]

    # provenance breakdown over ALL scored bridges.
    prov_counts: dict[str, int] = {}
    for sb in scored:
        prov_counts[sb.provenance] = prov_counts.get(sb.provenance, 0) + 1

    # 10. Naive baseline groups.
    naive_groups = a1_match.build_naive_groups(
        image_ids, embeddings, image_to_cluster, metadata, top_k=10
    )

    # 11. Constructible matched comparisons (the §6.1 quantity == realized N_c).
    constructible = a1_match.count_constructible_matched_comparisons(
        pass_eligible, naive_groups, metadata, seed=SEED
    )

    # Tier read.
    if constructible >= 60:
        tier = 'primary tier 60@70%'
    elif constructible >= 30:
        tier = 'fallback 30@75%'
    else:
        tier = 'below floor on the 196-smoke (would need the real >=500-1000 corpus)'

    # ---- Report ----
    print("=" * 64)
    print("A1 FEASIBILITY PRE-GATE PROBE (Task 8) — 196-photo A0 smoke")
    print("=" * 64)
    print(f"n_photos                  : {n_photos}")
    print(f"#clusters (real)          : {n_clusters}")
    print(f"cluster sizes             : {{ {', '.join(f'{c}:{sizes[c]}' for c in real_cluster_ids)} }}")
    print(f"noise (label==-1)         : {n_noise} ({noise_pct:.1f}%)")
    print(f"#raw entities (distinct)  : {n_raw}")
    print(f"#OCR spans (conf>=0.5)    : {n_ocr_spans} over {n_images_with_ocr}/{n_photos} images")
    print(f"#OCR terms (identity set) : {len(ocr_terms)}")
    print(f"#canonical entities       : {n_canonical}")
    print(f"#bridges (detection floor): {len(bridges)}")
    print(f"#PASS-eligible bridges    : {len(pass_eligible)}")
    print(f"provenance breakdown      : {prov_counts}")
    if rater_dist.size:
        print(
            f"inter-centroid spread     : min={rater_dist.min():.4f} "
            f"median={np.median(rater_dist):.4f} max={rater_dist.max():.4f}"
        )
    else:
        print("inter-centroid spread     : (n/a — <2 clusters)")
    print(f"min_spread_ok (floor={PROVISIONAL_MIN_SPREAD}, PROVISIONAL): {spread_ok}")
    print(f"#naive groups             : {len(naive_groups)}")
    print(f">>> CONSTRUCTIBLE MATCHED COMPARISONS : {constructible}")
    print(f">>> TIER READ : {tier}")
    print("NOTE: OCR ON (macOS Vision via ocrmac). On-image text feeds the §3.5 "
          "identity set. Still a SMOKE on the A0 196 set — binding tier on the real corpus.")
    print("=" * 64)


if __name__ == "__main__":
    main()
