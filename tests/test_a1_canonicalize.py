"""Task 4: tag canonicalizer + identity + provenance — mechanical, deterministic.

These tests pin the brief's contract: lemmatize+fuzzy merge is deterministic and
order-stable, the identity closure behaves per §3.5, provenance buckets are a
mechanical heuristic, and the entity->images inversion is correct. spaCy and
rapidfuzz are exercised here (lazy-imported inside the module), but no network,
weights, or API key is touched.
"""

from __future__ import annotations

from src.connections.canonicalize import (
    apply_canonical_map,
    build_canonical_map,
    classify_provenance,
    entity_to_images,
    is_identity_meaningful,
    make_identity_fn,
)


def test_lemmatize_and_fuzzy_merge():
    cmap = build_canonical_map(["mugs", "mug", "mug", "cofee mug", "coffee mug", "coffee mug"])
    assert cmap["mugs"] == "mug" and cmap["cofee mug"] == "coffee mug"


def test_deterministic_order_stable():
    raw = ["mug", "mugs", "cup"]
    assert build_canonical_map(raw) == build_canonical_map(list(reversed(raw)))


def test_identity_fn_closes_over_ocr_terms():
    fn = make_identity_fn({"porter"})
    assert fn("porter") is True  # in OCR set -> identity-meaningful
    assert fn("sky") is False  # bare generic noun


def test_provenance_buckets():
    assert classify_provenance("porter", {"porter"}) == "ocr_text"
    assert classify_provenance("Eiffel Tower", set()) in {"landmark", "proper_noun"}
    assert classify_provenance("mug", set()) == "generic"
    # Provenance side of the §3.5 gap: a multi-word all-lowercase generic is
    # "generic", NOT "proper_noun" (the removed multi-word fallback admitted it).
    assert classify_provenance("wooden table", set()) == "generic"


def test_entity_to_images_inverts():
    inv = entity_to_images({"a": ["mug"], "b": ["mug", "sky"]})
    assert inv["mug"] == {"a", "b"}


def test_apply_canonical_map_maps_each_image_to_canonical_forms():
    # "coffee mug" has the majority surface form, so it wins the cluster.
    cmap = build_canonical_map(["mugs", "mug", "cofee mug", "coffee mug", "coffee mug"])
    records = [
        {"image_id": "a", "entities": ["mugs", "sky"], "ocr_text": []},
        {"image_id": "b", "entities": ["cofee mug"], "ocr_text": []},
    ]
    by_image = apply_canonical_map(records, cmap)
    assert by_image["a"] == ["mug", "sky"]  # mugs -> mug; unknown sky kept verbatim
    assert by_image["b"] == ["coffee mug"]  # cofee mug -> coffee mug (most-common form)


def test_canonical_path_preserves_capitalization_signal():
    # Regression guard: the provenance classifier keys off SURFACE CAPITALIZATION,
    # so the merge must NOT lowercase the canonical form. Run the classifier on a
    # real build_canonical_map OUTPUT (not a hand-written literal): the capitalized
    # surface form is the majority here, so it must win the cluster and survive as
    # "Eiffel Tower" -> proper_noun. If canonicalization ever lowercased the
    # canonical form, this would collapse to "generic" and fail.
    cmap = build_canonical_map(["Eiffel Tower", "eiffel tower", "Eiffel Tower"])
    assert cmap["Eiffel Tower"] == "Eiffel Tower"  # casing preserved through merge
    assert classify_provenance(cmap["Eiffel Tower"], set()) == "proper_noun"


def test_is_identity_meaningful_per_section_3_5():
    ocr = {"porter"}
    assert is_identity_meaningful("porter", ocr) is True  # in OCR set
    assert is_identity_meaningful("Eiffel Tower", set()) is True  # capitalized proper noun
    assert is_identity_meaningful("Porter", set()) is True  # capitalized proper noun
    assert is_identity_meaningful("mug", set()) is False  # bare generic noun
    assert is_identity_meaningful("sky", set()) is False  # bare generic noun
    # Multi-word ALL-LOWERCASE phrases are generic, not proper nouns: per §3.5 a
    # generic common-noun phrase is not identity-meaningful until the deferred
    # visual same-instance check. (Pins the removed `len(tokens) > 1` defect.)
    assert is_identity_meaningful("wooden table", set()) is False
    assert is_identity_meaningful("green trees", set()) is False
    assert is_identity_meaningful("red ceramic mug", set()) is False  # §3.5's own example
    assert is_identity_meaningful("stone wall", set()) is False
    # OCR channel is unaffected: a multi-word generic literally read off the image
    # is still identity-meaningful (OCR membership overrides the proper-noun test).
    assert is_identity_meaningful("wooden table", {"wooden table"}) is True
