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
* The real backends (:func:`claude_haiku_vlm`, :func:`ocrmac_ocr`, and the
  local no-cloud :func:`florence2_vlm`/:func:`florence2_ocr` pair) lazy-import
  ``anthropic``/``ocrmac``/``torch`` INSIDE the function body so this module
  imports cheaply and never pulls torch or a hard cloud/OCR dependency. They are
  validation-only and are NOT exercised by tests (see their docstrings). The
  Florence-2 pair needs no API key and no photo egress — it removes the cloud
  provisioning/consent gate from the feasibility run and is deterministic for a
  pinned model version.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Callable

from src.connections.a1_types import EntityRecord, OcrSpan
from src.io_utils import atomic_write_jsonl, read_jsonl

VlmFn = Callable[[Path], dict[str, Any]]
OcrFn = Callable[[Path], list[dict[str, Any]]]

_METADATA_FILENAME = "metadata.jsonl"
_ENTITIES_FILENAME = "entities.jsonl"
_PROGRESS_FILENAME = "entities.partial.jsonl"  # finished images of an unfinished run
_REPO_ROOT = Path(__file__).resolve().parents[2]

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

# Florence-2 local backend constants (no-cloud alternative to the VLM backends;
# adopted from pixlstash's local-inference approach). MIT-licensed model.
_FLORENCE_MODEL = "microsoft/Florence-2-base"
_FLORENCE_ENTITY_TASK = "<DENSE_REGION_CAPTION>"
_FLORENCE_OCR_TASK = "<OCR_WITH_REGION>"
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


def florence_labels_to_entities(payload: Any, task: str) -> dict[str, Any]:
    """Convert a Florence-2 post-processed payload to the canonical VLM shape.

    Florence-2's ``post_process_generation`` returns ``{task: {"labels": [...],
    "bboxes"/"quad_boxes": [...]}}``. This pulls the labels, strips whitespace
    and the model's ``</s>`` markers, and de-duplicates preserving order, so the
    result feeds :func:`parse_vlm_response` unchanged. Garbage input yields
    ``{"entities": []}``; never raises.
    """
    if not isinstance(payload, dict):
        return {"entities": []}
    inner = payload.get(task)
    if not isinstance(inner, dict) or not isinstance(inner.get("labels"), list):
        return {"entities": []}
    entities: list[str] = []
    for label in inner["labels"]:
        if not isinstance(label, str):
            continue
        text = label.replace("</s>", "").strip()
        if text and text not in entities:
            entities.append(text)
    return {"entities": entities}


def florence_ocr_to_spans(payload: Any) -> list[dict[str, Any]]:
    """Convert a Florence-2 ``<OCR_WITH_REGION>`` payload to OCR-span dicts.

    Returns ``{"text", "conf", "bbox"}`` dicts in the :func:`parse_ocr_response`
    shape. Florence-2 reports no per-span confidence, so ``conf`` is fixed at
    ``1.0`` (a detection IS the confidence signal — spans it doesn't trust are
    simply not emitted). Garbage input yields ``[]``; never raises.
    """
    if not isinstance(payload, dict):
        return []
    inner = payload.get(_FLORENCE_OCR_TASK)
    if not isinstance(inner, dict):
        return []
    labels = inner.get("labels")
    boxes = inner.get("quad_boxes")
    if not isinstance(labels, list) or not isinstance(boxes, list):
        return []
    spans: list[dict[str, Any]] = []
    for label, box in zip(labels, boxes):
        if not isinstance(label, str) or not isinstance(box, list):
            continue
        text = label.replace("</s>", "").strip()
        if not text:
            continue
        spans.append({"text": text, "conf": 1.0, "bbox": [float(c) for c in box]})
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


def _load_progress(path: Path) -> dict[str, dict[str, Any]]:
    """Saved images by id, skipping any line an interruption left half-written."""
    saved: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
                saved[row["image_id"]] = {
                    "image_id": row["image_id"],
                    "entities": row["entities"],
                    "ocr": row["ocr"],
                }
            except (ValueError, KeyError, TypeError):
                continue
    return saved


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

    Backend calls can cost money, so each image is saved to
    ``entities.partial.jsonl`` as soon as it finishes. After an interruption, the
    next call reuses those images (whichever backend produced them) and only runs
    the rest; delete that file to start over. OCR is saved before ``conf_floor``
    is applied, so the current floor always holds. ``entities.jsonl`` is replaced
    only once every image is done, and a run after that extracts afresh.

    The backends are injected so tests drive this with canned fixtures; the real
    cloud/OCR backends are never called here.
    """
    data_dir = Path(data_dir)
    input_dir = Path(input_dir)
    progress_path = data_dir / _PROGRESS_FILENAME
    records: list[EntityRecord] = []
    saved = _load_progress(progress_path)
    # Rewrite first, so new lines never follow a half-written one.
    atomic_write_jsonl(progress_path, list(saved.values()))
    with progress_path.open("a", encoding="utf-8") as progress:
        for row in read_jsonl(data_dir / _METADATA_FILENAME):
            image_id = row["image_id"]
            done = saved.pop(image_id, None)
            if done is None:
                image_path = input_dir / row["relative_path"]
                done = {
                    "image_id": image_id,
                    "entities": parse_vlm_response(vlm_fn(image_path)),
                    "ocr": parse_ocr_response(ocr_fn(image_path), conf_floor=float("-inf")),
                }
                progress.write(json.dumps(done) + "\n")
                progress.flush()
                os.fsync(progress.fileno())
            records.append(build_entity_record(image_id, done, done["ocr"], conf_floor=conf_floor))
    atomic_write_jsonl(data_dir / _ENTITIES_FILENAME, [dict(r) for r in records])
    if saved:  # images not in this manifest: keep them for a manifest that has them
        atomic_write_jsonl(progress_path, list(saved.values()))
    else:
        progress_path.unlink()
    return records


def _read_key(name: str) -> str:
    """Read a key file from the repo folder, else from the current directory."""
    in_repo = _REPO_ROOT / name
    path = in_repo if in_repo.is_file() else Path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Key file not found: {in_repo}")
    return path.read_text().strip()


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
    carries no hard cloud dependency. Reads the key with :func:`_read_key`,
    downscales the image to ``<= _OPENAI_MAX_PX`` on its long edge, base64-encodes
    it as PNG, and calls chat completions with the image at ``detail: "low"`` (cost
    control) in JSON response mode. Returns a ``{"entities": [...]}`` dict so the
    existing :func:`parse_vlm_response` handles it.

    Behind the injected-backend seam: never imported by the model-free scoring
    path and never exercised by the unit tests; its real test is the Task 8 smoke.
    """
    import io

    from openai import OpenAI  # lazy: optional A1-validation dep, no hard requirement
    from PIL import Image  # lazy: only the validation backend downscales images

    key = _read_key(".openai_key")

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
    dependency and is immune to SDK API drift. Reads the key with
    :func:`_read_key`, downscales to ``<= _OPENAI_MAX_PX``, sends the image inline in JSON
    response mode, and returns a ``{"entities": [...]}`` dict for the existing
    :func:`parse_vlm_response`. The key travels in the ``x-goog-api-key`` header
    (not the URL). Behind the injected-backend seam; never on the model-free scoring
    path; its real test is the Task 8 smoke.
    """
    import io
    import re
    import time
    import urllib.error
    import urllib.request

    from PIL import Image  # lazy: only the validation backend downscales images

    key = _read_key(".gemini_key")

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


_FLORENCE_CACHE: tuple[Any, Any] | None = None


def _florence2() -> tuple[Any, Any]:
    """Load-once (model, processor) for the Florence-2 local backends.

    Lazy-imports torch/transformers inside the function; downloads the
    MIT-licensed ``microsoft/Florence-2-base`` weights from HuggingFace Hub on
    first use (like the CLIP extractor). ``trust_remote_code`` is required —
    Florence-2 ships its modelling code with the checkpoint.
    """
    global _FLORENCE_CACHE
    if _FLORENCE_CACHE is None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        from src.device import resolve_device

        device = resolve_device()
        # Any: transformers' stub types .to() as taking a PreTrainedModel, not a device string.
        model: Any = AutoModelForCausalLM.from_pretrained(_FLORENCE_MODEL, trust_remote_code=True)
        model = model.to(device)
        model.eval()
        processor = AutoProcessor.from_pretrained(_FLORENCE_MODEL, trust_remote_code=True)
        _FLORENCE_CACHE = (model, processor)
    return _FLORENCE_CACHE


def _florence_run(image_path: Path, task: str) -> dict[str, Any]:
    """Run one Florence-2 task on one image; returns the post-processed payload.

    Greedy-beam, no sampling — the output is deterministic for a given model
    version, so an entities.jsonl built with this backend is reproducible (the
    property the cloud backends cannot offer).
    """
    import torch
    from PIL import Image

    model, processor = _florence2()
    device = next(model.parameters()).device
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    inputs = processor(text=task, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
        )
    text = processor.batch_decode(generated, skip_special_tokens=False)[0]
    result: dict[str, Any] = processor.post_process_generation(
        text, task=task, image_size=(image.width, image.height)
    )
    return result


def florence2_vlm(image_path: Path) -> dict[str, Any]:
    """Local Florence-2 entity backend — no API key, no photo egress.

    The no-cloud alternative to :func:`claude_haiku_vlm`/:func:`openai_vlm`
    (adopted from pixlstash's local-ONNX-tagger approach): dense region captions
    become the entity list via :func:`florence_labels_to_entities`. Deterministic
    for a pinned model version. Behind the injected-backend seam; not exercised
    by unit tests (its real test is the Task 8 smoke).
    """
    return florence_labels_to_entities(
        _florence_run(image_path, _FLORENCE_ENTITY_TASK), _FLORENCE_ENTITY_TASK
    )


def florence2_ocr(image_path: Path) -> list[dict[str, Any]]:
    """Local Florence-2 OCR backend — the cross-platform ocrmac replacement.

    ``<OCR_WITH_REGION>`` spans via :func:`florence_ocr_to_spans` (``conf=1.0``;
    Florence-2 reports no per-span confidence). Unlike :func:`ocrmac_ocr` this
    runs anywhere torch runs, so the §3.5 OCR identity channel is no longer
    macOS-only. Behind the injected-backend seam; not exercised by unit tests.
    """
    return florence_ocr_to_spans(_florence_run(image_path, _FLORENCE_OCR_TASK))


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
