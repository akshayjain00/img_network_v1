"""Entity extractor seam for A1 recurring-entity bridges (Task 3).

This is the image -> ``EntityRecord`` seam: a cloud VLM proposes entities and an
OCR backend reads on-image text, and we merge them into the shared
:class:`~src.connections.a1_types.EntityRecord` shape (``{image_id, entities,
ocr_text}``).

Design:

* The parsers (:func:`parse_vlm_response`, :func:`parse_ocr_response`,
  :func:`build_entity_record`) are PURE and total: malformed/garbage input
  yields ``[]`` and never raises. Hallucinated VLM entities are kept VERBATIM —
  the downstream 100%-PASS-bridge audit is the catch, NOT this parser.
* :func:`extract_corpus` is the impure orchestrator. The VLM/OCR backends are
  INJECTED (``vlm_fn``/``ocr_fn``), so tests drive it with canned fixtures and
  never touch the network, model weights, or an API key.
* The real backends (:func:`claude_haiku_vlm`, :func:`ocrmac_ocr`) lazy-import
  ``anthropic``/``ocrmac`` INSIDE the function body so this module imports
  cheaply and never pulls torch or a hard cloud/OCR dependency. They are
  validation-only and are NOT exercised by tests (see their docstrings).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Callable

from src.connections.a1_types import EntityRecord, OcrSpan
from src.io_utils import atomic_write_jsonl, read_jsonl

VlmFn = Callable[[Path], dict[str, Any]]
OcrFn = Callable[[Path], list[dict[str, Any]]]

_METADATA_FILENAME = "metadata.jsonl"
_ENTITIES_FILENAME = "entities.jsonl"

# Validation-only real backend constants.
_HAIKU_MODEL = "claude-haiku-4-5-20251001"
_VLM_PROMPT = (
    "List every distinct physical object, place, brand, and notable visual "
    "element you see in this image. Respond with ONLY a JSON object of the form "
    '{"entities": ["...", "..."]} and nothing else.'
)

# OpenAI vision backend constants (Task 8 feasibility smoke).
_OPENAI_MODEL = "gpt-4o-mini"
_GEMINI_MODEL = "gemini-2.5-flash"
_OPENAI_MAX_PX = 512
_OPENAI_PROMPT = (
    "List the distinct, concrete visual entities in this photo — physical "
    "objects, places, landmarks, and brands — as a JSON object "
    '{"entities": [...]} of short noun phrases. Name specific, recognizable '
    "instances explicitly (a brand, place, or product name) and be specific "
    "(e.g. 'ceramic mug' not 'mug'), but DO NOT hallucinate things you don't "
    "see. Do NOT transcribe on-image text — that is captured separately."
)


def parse_vlm_response(raw: dict[str, Any]) -> list[str]:
    """Pull the entity list out of a VLM response; garbage -> ``[]``, never raises.

    Accepts the canonical ``{"entities": [...]}`` shape. Any other shape — a
    dict without ``entities``, a non-dict, a non-list ``entities`` value, or a
    list with non-string members — yields ``[]``. Strings are stripped and
    empties dropped; entity text (including hallucinations) is otherwise kept
    VERBATIM.
    """
    if not isinstance(raw, dict):
        return []
    entities = raw.get("entities")
    if not isinstance(entities, list):
        return []
    return [e.strip() for e in entities if isinstance(e, str) and e.strip()]


def parse_ocr_response(raw: list[dict[str, Any]], *, conf_floor: float = 0.5) -> list[OcrSpan]:
    """Normalize an OCR backend response to ``OcrSpan``s; garbage -> ``[]``, never raises.

    Each well-formed span needs a string ``text``, a numeric ``conf``, and a
    ``bbox`` list of numbers. Spans with ``conf < conf_floor`` are dropped, as
    are malformed entries. The result is order-preserving. ``text`` is coerced
    to a NATIVE ``str``: a backend may return a ``str`` look-alike that passes
    ``isinstance(_, str)`` but is not the native type (macOS Vision via ocrmac
    returns ``objc.pyobjc_unicode``), which the downstream spaCy tokenizer
    rejects with ``expected str``.
    """
    if not isinstance(raw, list):
        return []
    spans: list[OcrSpan] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        conf = item.get("conf")
        bbox = item.get("bbox")
        if not isinstance(text, str):
            continue
        if not isinstance(conf, (int, float)) or isinstance(conf, bool):
            continue
        if not isinstance(bbox, list) or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool) for c in bbox
        ):
            continue
        if float(conf) < conf_floor:
            continue
        spans.append(OcrSpan(text=str(text), conf=float(conf), bbox=[float(c) for c in bbox]))
    return spans


def build_entity_record(
    image_id: str,
    vlm_raw: dict[str, Any],
    ocr_raw: list[dict[str, Any]],
    *,
    conf_floor: float = 0.5,
) -> EntityRecord:
    """Merge VLM entities + OCR text into an ``EntityRecord``; pure, never raises.

    The high-confidence OCR text is appended to ``entities`` (so on-image text
    participates in bridging) and also retained as structured ``ocr_text``
    spans. VLM hallucinations are kept VERBATIM — this parser does not filter
    them; the downstream bridge audit is the catch.
    """
    entities = parse_vlm_response(vlm_raw)
    ocr_spans = parse_ocr_response(ocr_raw, conf_floor=conf_floor)
    merged = entities + [span["text"] for span in ocr_spans]
    return EntityRecord(image_id=image_id, entities=merged, ocr_text=ocr_spans)


def extract_corpus(
    data_dir: Path,
    input_dir: Path,
    *,
    vlm_fn: VlmFn,
    ocr_fn: OcrFn,
    conf_floor: float = 0.5,
) -> list[EntityRecord]:
    """Run the (injected) VLM+OCR backends over the A0 manifest's images.

    Impure orchestrator: enumerates images via the A0 manifest
    ``data_dir / 'metadata.jsonl'`` (in manifest order, deterministic), resolves
    each image at ``input_dir / row['relative_path']``, and builds one
    ``EntityRecord`` per row via the injected ``vlm_fn``/``ocr_fn``. The record's
    ``image_id`` is REUSED VERBATIM from the manifest row (never recomputed) so
    it joins to A0's clusters/embeddings downstream (Task 8 feasibility). The
    records are written to ``data_dir / 'entities.jsonl'`` via the atomic JSONL
    writer and also returned.

    The backends are injected so tests drive this with canned fixtures; the real
    cloud/OCR backends are never called here.
    """
    data_dir = Path(data_dir)
    input_dir = Path(input_dir)
    records: list[EntityRecord] = []
    for row in read_jsonl(data_dir / _METADATA_FILENAME):
        image_path = input_dir / row["relative_path"]
        record = build_entity_record(
            row["image_id"],
            vlm_fn(image_path),
            ocr_fn(image_path),
            conf_floor=conf_floor,
        )
        records.append(record)
    atomic_write_jsonl(data_dir / _ENTITIES_FILENAME, [dict(r) for r in records])
    return records


def claude_haiku_vlm(image_path: Path) -> dict[str, Any]:
    """Real cloud-VLM backend — VALIDATION ONLY; not exercised by tests.

    Lazy-imports ``anthropic`` inside the function so this module imports cheaply
    and carries no hard cloud dependency. Sends the base64-encoded image to the
    Claude Haiku model and prompts for a JSON entity list, returning the parsed
    ``{"entities": [...]}`` dict.

    Requires a provisioned ``ANTHROPIC_API_KEY``, which is NOT available in this
    environment (it lives on a separate HUMAN/OPS validation track). Do not call
    from tests or the model-free scoring path.
    """
    import json

    import anthropic  # lazy: optional A1-validation dep, no hard requirement

    image_path = Path(image_path)
    media_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    image_b64 = base64.standard_b64encode(image_path.read_bytes()).decode("ascii")

    client = anthropic.Anthropic()
    message = client.messages.create(
        model=_HAIKU_MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": _VLM_PROMPT},
                ],
            }
        ],
    )
    text = "".join(block.text for block in message.content if block.type == "text")
    return json.loads(text)


def openai_vlm(image_path: Path) -> dict[str, Any]:
    """Real OpenAI vision backend (gpt-4o-mini) — Task 8 feasibility smoke glue.

    Lazy-imports ``openai`` inside the function so this module imports cheaply and
    carries no hard cloud dependency. Reads the key from ``.openai_key`` (stripped),
    downscales the image to ``<= _OPENAI_MAX_PX`` on its long edge, base64-encodes
    it as PNG, and calls chat completions with the image at ``detail: "low"`` (cost
    control) in JSON response mode. Returns a ``{"entities": [...]}`` dict so the
    existing :func:`parse_vlm_response` handles it.

    Behind the injected-backend seam: never imported by the model-free scoring
    path and never exercised by the unit tests; its real test is the Task 8 smoke.
    """
    import io
    import json

    from openai import OpenAI  # lazy: optional A1-validation dep, no hard requirement
    from PIL import Image  # lazy: only the validation backend downscales images

    key = Path(".openai_key").read_text().strip()

    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
        rgb.thumbnail((_OPENAI_MAX_PX, _OPENAI_MAX_PX))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    image_b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")

    client = OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=_OPENAI_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _OPENAI_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}",
                            "detail": "low",
                        },
                    },
                ],
            }
        ],
    )
    return json.loads(response.choices[0].message.content or "{}")


def gemini_vlm(image_path: Path) -> dict[str, Any]:
    """Real Gemini 2.5 Flash vision backend (stdlib REST) — Task 8 feasibility fallback.

    Uses ``urllib`` (stdlib) against the Generative Language API, so it adds no SDK
    dependency and is immune to SDK API drift. Reads the key from ``.gemini_key``
    (stripped), downscales to ``<= _OPENAI_MAX_PX``, sends the image inline in JSON
    response mode, and returns a ``{"entities": [...]}`` dict for the existing
    :func:`parse_vlm_response`. The key travels in the ``x-goog-api-key`` header
    (not the URL). Behind the injected-backend seam; never on the model-free scoring
    path; its real test is the Task 8 smoke.
    """
    import io
    import json
    import re
    import time
    import urllib.error
    import urllib.request

    from PIL import Image  # lazy: only the validation backend downscales images

    key = Path(".gemini_key").read_text().strip()

    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
        rgb.thumbnail((_OPENAI_MAX_PX, _OPENAI_MAX_PX))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    image_b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{_GEMINI_MODEL}:generateContent"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": _OPENAI_PROMPT},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {"response_mime_type": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    payload: dict[str, Any] = {}
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310 (trusted endpoint)
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 503) and attempt < 5:
                # honour Gemini's "Please retry in Ns" hint (free-tier RPM window)
                detail = exc.read().decode("utf-8", "replace")
                match = re.search(r"retry in ([0-9.]+)s", detail)
                delay = min(float(match.group(1)) + 1.0, 45.0) if match else min(2**attempt, 30)
                time.sleep(delay)
                continue
            raise
    text = payload["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def ocrmac_ocr(image_path: Path) -> list[dict[str, Any]]:
    """Real macOS Vision OCR backend — VALIDATION ONLY; not exercised by tests.

    Lazy-imports ``ocrmac`` inside the function so this module imports cheaply
    and carries no hard OCR dependency. Returns a list of
    ``{"text", "conf", "bbox"}`` dicts (the :func:`parse_ocr_response` shape).

    Requires macOS Vision via the optional ``ocrmac`` package, which is NOT
    available in this environment (it lives on a separate HUMAN/OPS validation
    track). Do not call from tests or the model-free scoring path.
    """
    from ocrmac import ocrmac  # lazy: optional macOS-only dep, no hard requirement

    annotations = ocrmac.OCR(str(image_path)).recognize()
    return [
        {"text": text, "conf": float(conf), "bbox": list(bbox)} for text, conf, bbox in annotations
    ]
