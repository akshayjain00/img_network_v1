"""Tag canonicalizer + identity + provenance classifier for A1 (Task 4).

This module turns the raw, noisy entity strings produced by the extractor
(Task 3) into a stable vocabulary the bridge detector can count on:

* :func:`build_canonical_map` is a MECHANICAL, deterministic, order-stable
  merge of exact-instance synonyms: spaCy lemmatizes each surface form, rapidfuzz
  collapses near-duplicate lemmas (``ratio >= fuzz_ratio``), and the most-common
  original surface form wins each cluster (ties broken lexicographically). It
  merges typos/plurals (``mugs`` -> ``mug``, ``cofee mug`` -> ``coffee mug``); it
  does NOT cluster semantically (``mug`` and ``cup`` stay distinct).
* :func:`apply_canonical_map` / :func:`entity_to_images` reshape an
  ``EntityRecord`` corpus into ``image_id -> [canonical]`` and its inverse
  ``canonical -> {image_id}``.
* :func:`is_identity_meaningful` / :func:`make_identity_fn` implement the §3.5
  identity gate (the 1-arg closure is the adapter the bridge detector calls).
* :func:`classify_provenance` is the §7 world-knowledge bucketer.

Design notes:

* spaCy and rapidfuzz are LAZY-IMPORTED inside the functions that need them
  (model load is slow) and the loaded ``en_core_web_sm`` pipeline is cached at
  module level. The module therefore imports cheaply and never pulls torch
  (spaCy core does not, and we do NOT add spacy-transformers).
* The identity/provenance heuristic keys off SURFACE CAPITALIZATION of the
  original string ALONE — any capitalized token marks a proper noun — with the
  corpus OCR set as the robust secondary channel. The earlier "multi-word phrase"
  fallback was a defect: it admitted every all-lowercase multi-word generic
  (``wooden table``, ``red ceramic mug``) as identity-meaningful, corrupting the
  §3.5 gate; it is removed. spaCy NER was evaluated as an alternative signal and
  REJECTED — on decontextualized entity phrases it both misses genuine names and
  false-positives generics — so the identity/provenance path stays model-free
  (no NER, no network) and fully deterministic. The signal is VLM-casing-dependent
  (a lowercase genuine name reads as generic); OCR is the robust channel.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

# World-knowledge provenance buckets (§7); everything else is "generic".
WORLD_KNOWLEDGE_BUCKETS = frozenset({"proper_noun", "landmark", "brand", "ocr_text"})

_NLP_CACHE: Any = None


def _nlp() -> Any:
    """Load and cache the ``en_core_web_sm`` pipeline (spaCy lazy-imported here)."""
    global _NLP_CACHE
    if _NLP_CACHE is None:
        import spacy  # lazy: model load is slow; keep the import out of module scope

        _NLP_CACHE = spacy.load("en_core_web_sm")
    return _NLP_CACHE


def _lemmatize(text: str) -> str:
    """Lowercased, lemmatized normal form of a surface string (for merge keying)."""
    doc = _nlp()(text)
    lemma = " ".join(token.lemma_.lower() for token in doc).strip()
    return lemma or text.strip().lower()


def build_canonical_map(raw_entities: list[str], *, fuzz_ratio: int = 90) -> dict[str, str]:
    """Map each raw surface form to its canonical form; mechanical and order-stable.

    Pipeline: lemmatize each surface form, then greedily cluster lemmas whose
    rapidfuzz ``ratio`` is ``>= fuzz_ratio`` (exact-instance synonyms only — typos
    and plurals, NOT semantic relatives). The canonical surface form of a cluster
    is the most-common ORIGINAL surface form among its members, ties broken
    lexicographically. Processing is driven by sorted lemmas, so the result is
    identical regardless of input order:
    ``build_canonical_map(raw) == build_canonical_map(list(reversed(raw)))``.
    """
    from rapidfuzz import fuzz  # lazy: keep the import out of module scope

    surfaces = [e for e in raw_entities if e and e.strip()]
    if not surfaces:
        return {}

    # Distinct lemmas in deterministic (sorted) order -> order-independent clusters.
    lemma_by_surface = {s: _lemmatize(s) for s in surfaces}
    distinct_lemmas = sorted(set(lemma_by_surface.values()))

    # Greedy fuzzy clustering of lemmas, each cluster keyed by its first (sorted) lemma.
    clusters: list[list[str]] = []
    for lemma in distinct_lemmas:
        for cluster in clusters:
            if fuzz.ratio(lemma, cluster[0]) >= fuzz_ratio:
                cluster.append(lemma)
                break
        else:
            clusters.append([lemma])

    # Map each lemma to its cluster index, then pick a canonical surface per cluster.
    cluster_of_lemma = {lemma: idx for idx, cluster in enumerate(clusters) for lemma in cluster}
    surfaces_per_cluster: list[list[str]] = [[] for _ in clusters]
    for surface in surfaces:
        surfaces_per_cluster[cluster_of_lemma[lemma_by_surface[surface]]].append(surface)

    canonical_per_cluster: list[str] = []
    for member_surfaces in surfaces_per_cluster:
        counts = Counter(member_surfaces)
        # Most common surface wins; tie -> lexicographically smallest.
        canonical = min(counts, key=lambda s: (-counts[s], s))
        canonical_per_cluster.append(canonical)

    return {
        surface: canonical_per_cluster[cluster_of_lemma[lemma_by_surface[surface]]]
        for surface in surfaces
    }


def apply_canonical_map(
    records: list[dict[str, Any]], cmap: dict[str, str]
) -> dict[str, list[str]]:
    """Reshape an ``EntityRecord`` corpus into ``image_id -> [canonical entity]``.

    Each record's entities are rewritten through ``cmap`` (surface forms absent
    from the map are kept verbatim), preserving per-image order and dropping
    intra-image duplicates that collapse to the same canonical form.
    """
    by_image: dict[str, list[str]] = {}
    for record in records:
        canonicals: list[str] = []
        seen: set[str] = set()
        for entity in record["entities"]:
            canonical = cmap.get(entity, entity)
            if canonical not in seen:
                seen.add(canonical)
                canonicals.append(canonical)
        by_image[record["image_id"]] = canonicals
    return by_image


def entity_to_images(canonical_by_image: dict[str, list[str]]) -> dict[str, set[str]]:
    """Invert ``image_id -> [canonical]`` into ``canonical -> {image_id}``."""
    inverted: dict[str, set[str]] = {}
    for image_id, canonicals in canonical_by_image.items():
        for canonical in canonicals:
            inverted.setdefault(canonical, set()).add(image_id)
    return inverted


def _is_proper_noun_surface(canonical: str) -> bool:
    """True if the surface form reads as a proper noun: any capitalized token.

    Mechanical, deterministic, model-free: a token whose first character is
    uppercase (``Porter``, ``Air India``, ``Eiffel Tower``) marks a proper noun.
    A purely lowercase phrase — single word (``mug``) OR multi-word (``wooden
    table``, ``red ceramic mug``) — is NOT a proper noun: per §3.5 a generic
    common-noun phrase is not identity-meaningful until the deferred visual
    same-instance check. (The earlier ``len(tokens) > 1`` fallback wrongly
    admitted every multi-word generic and is removed.)
    """
    return any(token[:1].isupper() for token in canonical.split())


def is_identity_meaningful(canonical: str, ocr_terms: set[str]) -> bool:
    """§3.5 identity gate: True for proper-noun / on-image-text entities.

    An entity is identity-meaningful if it appears in the corpus OCR set (its
    text was literally read off the image), or if its surface form reads as a
    proper noun (a capitalized token). A generic common-noun phrase — single
    word (``mug``, ``sky``) or multi-word (``wooden table``) — is NOT
    identity-meaningful.
    """
    if canonical.lower() in ocr_terms:
        return True
    return _is_proper_noun_surface(canonical)


def make_identity_fn(ocr_terms: set[str]) -> Callable[[str], bool]:
    """Return the 1-arg identity predicate ``detect_bridges`` expects.

    Closes over the corpus OCR set so the bridge detector can ask
    ``identity_fn(canonical)`` without re-threading ``ocr_terms`` everywhere.
    """

    def identity_fn(canonical: str) -> bool:
        return is_identity_meaningful(canonical, ocr_terms)

    return identity_fn


def classify_provenance(canonical: str, ocr_terms: set[str]) -> str:
    """§7 world-knowledge bucket for an entity; mechanical, deterministic heuristic.

    Priority: text read off the image (``ocr_terms``) -> ``"ocr_text"``; a
    proper-noun surface form (a capitalized token) -> ``"proper_noun"``;
    everything else -> ``"generic"``. Returns one of
    ``{"generic", "proper_noun", "landmark", "brand", "ocr_text"}``; the
    ``landmark``/``brand`` buckets are reserved for an optional lexicon and are
    intentionally not emitted here (YAGNI — proper-noun detection suffices).
    """
    if canonical.lower() in ocr_terms:
        return "ocr_text"
    if _is_proper_noun_surface(canonical):
        return "proper_noun"
    return "generic"
