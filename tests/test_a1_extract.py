"""Task 3: entity extractor seam — fixture-stubbed, no network/weights/API key.

Tests inject canned ``vlm_fn``/``ocr_fn`` into ``extract_corpus``; the real
cloud-VLM/OCR backends are never exercised here.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.connections.extract_entities import (
    build_entity_record,
    extract_corpus,
    florence_labels_to_entities,
    florence_ocr_to_spans,
    parse_ocr_response,
    parse_vlm_response,
)

FIXTURES = Path(__file__).parent / "fixtures" / "a1"


def _load(name: str):
    with (FIXTURES / name).open(encoding="utf-8") as f:
        return json.load(f)


def test_ocr_drops_low_confidence():
    raw = [
        {"text": "PORTER", "conf": 0.9, "bbox": [0, 0, 1, 1]},
        {"text": "blur", "conf": 0.3, "bbox": [0, 0, 1, 1]},
    ]
    assert [s["text"] for s in parse_ocr_response(raw, conf_floor=0.5)] == ["PORTER"]


def test_ocr_text_coerced_to_native_str():
    # macOS Vision (ocrmac) returns objc.pyobjc_unicode: it passes
    # isinstance(_, str) but is not the native type, and the downstream spaCy
    # tokenizer rejects it with "expected str". A str subclass reproduces the
    # shape (isinstance True, type() is not str); the parser must coerce.
    class StrLike(str):
        pass

    span = parse_ocr_response([{"text": StrLike("PORTER"), "conf": 0.9, "bbox": [0, 0, 1, 1]}])[0]
    assert span["text"] == "PORTER" and type(span["text"]) is str


def test_vlm_garbage_returns_empty():
    assert parse_vlm_response({"x": 1}) == [] and parse_vlm_response({}) == []


def test_vlm_garbage_never_raises():
    for bad in [None, [], "nonsense", 42, {"entities": "not-a-list"}, {"entities": [1, 2]}]:
        assert parse_vlm_response(bad) == []  # type: ignore[arg-type]


def test_build_record_merges_and_keeps_hallucination_verbatim():
    rec = build_entity_record(
        "img_007",
        {"entities": ["red ceramic mug", "unicorn"]},
        [{"text": "Grandma's Kitchen", "conf": 0.95, "bbox": [0, 0, 1, 1]}],
    )
    assert rec["image_id"] == "img_007"
    assert {"red ceramic mug", "unicorn"} <= set(rec["entities"])
    assert rec["ocr_text"][0]["text"] == "Grandma's Kitchen"


def test_build_record_appends_ocr_text_to_entities():
    rec = build_entity_record(
        "img_001",
        {"entities": ["mug"]},
        [{"text": "Grandma's Kitchen", "conf": 0.95, "bbox": [0, 0, 1, 1]}],
    )
    assert "Grandma's Kitchen" in rec["entities"]


def test_build_record_drops_low_conf_ocr_from_entities_and_spans():
    rec = build_entity_record(
        "img_002",
        {"entities": ["mug"]},
        [
            {"text": "KEEP", "conf": 0.9, "bbox": [0, 0, 1, 1]},
            {"text": "drop", "conf": 0.2, "bbox": [0, 0, 1, 1]},
        ],
    )
    assert "KEEP" in rec["entities"]
    assert "drop" not in rec["entities"]
    assert [s["text"] for s in rec["ocr_text"]] == ["KEEP"]


def test_florence_labels_dedupe_strip_and_feed_parse_vlm_response():
    payload = {
        "<DENSE_REGION_CAPTION>": {
            "labels": ["red ceramic mug</s>", " red ceramic mug ", "wooden table", 42],
            "bboxes": [[0, 0, 1, 1]] * 4,
        }
    }
    shaped = florence_labels_to_entities(payload, "<DENSE_REGION_CAPTION>")
    # canonical {"entities": [...]} shape, deduped, </s> stripped, non-str dropped
    assert shaped == {"entities": ["red ceramic mug", "wooden table"]}
    assert parse_vlm_response(shaped) == ["red ceramic mug", "wooden table"]


def test_florence_labels_garbage_never_raises():
    for bad in [None, [], "x", 7, {}, {"<OD>": {"labels": "not-a-list"}}]:
        assert florence_labels_to_entities(bad, "<OD>") == {"entities": []}


def test_florence_ocr_spans_shape_and_conf_pass_floor():
    payload = {
        "<OCR_WITH_REGION>": {
            "labels": ["</s>PORTER", "  ", "Grandma's Kitchen"],
            "quad_boxes": [[0, 0, 1, 0, 1, 1, 0, 1], [0] * 8, [2, 2, 3, 2, 3, 3, 2, 3]],
        }
    }
    spans = parse_ocr_response(florence_ocr_to_spans(payload), conf_floor=0.5)
    # conf fixed at 1.0 clears the default floor; blank label dropped.
    assert [s["text"] for s in spans] == ["PORTER", "Grandma's Kitchen"]
    assert all(s["conf"] == 1.0 for s in spans)
    assert spans[0]["bbox"] == [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]


def test_florence_ocr_garbage_never_raises():
    for bad in [None, [], "x", {}, {"<OCR_WITH_REGION>": {"labels": ["a"]}}]:
        assert florence_ocr_to_spans(bad) == []


def test_extract_corpus_enumerates_via_manifest_and_writes_jsonl(tmp_path: Path):
    # A0 manifest: rows carry the A0 image_id + relative_path (NOT a file stem).
    data_dir = tmp_path / "data"
    input_dir = tmp_path / "input_images"
    data_dir.mkdir()
    manifest = [
        {"image_id": "img_e7323f3e77b8b119_54018465", "relative_path": "2023-12/a.jpg"},
        {"image_id": "img_031b1d6396c63456_a49e701e", "relative_path": "2024-02/b.png"},
    ]
    (data_dir / "metadata.jsonl").write_text(
        "\n".join(json.dumps(row) for row in manifest) + "\n", encoding="utf-8"
    )
    for row in manifest:
        img_path = input_dir / row["relative_path"]
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"")  # stub backends take a path, not bytes

    vlm_payload = _load("vlm_sample.json")
    ocr_payload = _load("ocr_sample.json")

    seen_paths: list[Path] = []

    def vlm_fn(path: Path) -> dict:
        seen_paths.append(path)
        return vlm_payload

    def ocr_fn(_path: Path) -> list[dict]:
        return ocr_payload

    records = extract_corpus(data_dir, input_dir, vlm_fn=vlm_fn, ocr_fn=ocr_fn, conf_floor=0.5)

    # image_id is the MANIFEST id (reused verbatim), in manifest order — not a stem.
    assert [r["image_id"] for r in records] == [
        "img_e7323f3e77b8b119_54018465",
        "img_031b1d6396c63456_a49e701e",
    ]
    # backends were called with images resolved under input_dir / relative_path.
    assert seen_paths == [input_dir / "2023-12/a.jpg", input_dir / "2024-02/b.png"]
    assert "unicorn" in records[0]["entities"]  # hallucination kept verbatim
    assert "Grandma's Kitchen" in records[0]["entities"]  # high-conf OCR merged
    assert "blur" not in records[0]["entities"]  # low-conf OCR dropped

    out = data_dir / "entities.jsonl"
    assert out.exists()
    written = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert [r["image_id"] for r in written] == [
        "img_e7323f3e77b8b119_54018465",
        "img_031b1d6396c63456_a49e701e",
    ]
