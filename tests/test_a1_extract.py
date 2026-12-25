"""Task 3: entity extractor seam — fixture-stubbed, no network/weights/API key.

Tests inject canned ``vlm_fn``/``ocr_fn`` into ``extract_corpus``; the real
cloud-VLM/OCR backends are never exercised here.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from src.connections import extract_entities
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


# --- key files: found from any working directory (fakes only, no real API call) ---


def _photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    Image.new("RGB", (8, 8)).save(path)
    return path


def _openai_key_used(monkeypatch, photo: Path) -> str:
    """Run openai_vlm against a fake ``openai`` module; return the key it was given."""
    used: list[str] = []

    class FakeOpenAI:
        def __init__(self, api_key: str):
            used.append(api_key)
            message = types.SimpleNamespace(content='{"entities": ["mug"]}')
            response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **_kw: response)
            )

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake)
    assert extract_entities.openai_vlm(photo) == {"entities": ["mug"]}
    return used[0]


def _gemini_key_used(monkeypatch, photo: Path) -> str:
    """Run gemini_vlm against a fake ``urlopen``; return the key header it sent."""
    used: list[str] = []

    def fake_urlopen(req, timeout):
        used.append(req.get_header("X-goog-api-key"))
        text = json.dumps({"entities": ["mug"]})
        payload = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert extract_entities.gemini_vlm(photo) == {"entities": ["mug"]}
    return used[0]


KEY_BACKENDS = [(".openai_key", _openai_key_used), (".gemini_key", _gemini_key_used)]


@pytest.fixture
def repo_and_cwd(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """A stand-in repo root, and a different current working directory."""
    repo, cwd = tmp_path / "repo", tmp_path / "elsewhere"
    repo.mkdir()
    cwd.mkdir()
    monkeypatch.setattr(extract_entities, "_REPO_ROOT", repo, raising=False)
    monkeypatch.chdir(cwd)
    return repo, cwd


@pytest.mark.parametrize("name, key_used", KEY_BACKENDS)
def test_key_in_repo_is_found_from_another_directory(
    name, key_used, repo_and_cwd, tmp_path, monkeypatch
):
    repo, _cwd = repo_and_cwd
    (repo / name).write_text("repo-key\n", encoding="utf-8")
    assert key_used(monkeypatch, _photo(tmp_path)) == "repo-key"


@pytest.mark.parametrize("name, key_used", KEY_BACKENDS)
def test_repo_key_wins_over_working_directory_key(
    name, key_used, repo_and_cwd, tmp_path, monkeypatch
):
    repo, cwd = repo_and_cwd
    (repo / name).write_text("repo-key", encoding="utf-8")
    (cwd / name).write_text("cwd-key", encoding="utf-8")
    assert key_used(monkeypatch, _photo(tmp_path)) == "repo-key"


@pytest.mark.parametrize("name, key_used", KEY_BACKENDS)
def test_key_only_in_working_directory_still_works(
    name, key_used, repo_and_cwd, tmp_path, monkeypatch
):
    _repo, cwd = repo_and_cwd
    (cwd / name).write_text("cwd-key", encoding="utf-8")
    assert key_used(monkeypatch, _photo(tmp_path)) == "cwd-key"


def test_missing_key_error_names_the_repo_path(repo_and_cwd, tmp_path, monkeypatch):
    repo, _cwd = repo_and_cwd
    with pytest.raises(FileNotFoundError) as err:
        _openai_key_used(monkeypatch, _photo(tmp_path))
    assert str(repo / ".openai_key") in str(err.value)


# --- extract_corpus: an interrupted run keeps its finished images ---

IDS = ["a", "b", "c", "d"]


def _manifest(tmp_path: Path, ids: list[str] = IDS) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    rows = [json.dumps({"image_id": i, "relative_path": f"{i}.jpg"}) for i in ids]
    (data_dir / "metadata.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return data_dir, tmp_path / "input_images"


class FakeVlm:
    """Counts calls; raises KeyboardInterrupt (Ctrl-C) on reaching ``stop_at``."""

    def __init__(self, stop_at: str | None = None):
        self.stop_at = stop_at
        self.calls: list[str] = []

    def __call__(self, path: Path) -> dict:
        if path.stem == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append(path.stem)
        return {"entities": [f"thing-{path.stem}"]}


def _fake_ocr(path: Path) -> list[dict]:
    return [
        {"text": f"SIGN {path.stem}", "conf": 0.9, "bbox": [0, 0, 1, 1]},
        {"text": f"faint {path.stem}", "conf": 0.3, "bbox": [0, 0, 1, 1]},
    ]


def _extract(dirs: tuple[Path, Path], vlm, **kw):
    return extract_corpus(*dirs, vlm_fn=vlm, ocr_fn=_fake_ocr, **kw)


def _interrupt(dirs: tuple[Path, Path], stop_at: str) -> None:
    with pytest.raises(KeyboardInterrupt):
        _extract(dirs, FakeVlm(stop_at=stop_at))


def _uninterrupted(tmp_path: Path, **kw):
    other = tmp_path / "uninterrupted"
    other.mkdir()
    return _extract(_manifest(other), FakeVlm(), **kw)


def _written(data_dir: Path) -> list[dict]:
    lines = (data_dir / "entities.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_resume_after_interruption_only_calls_unfinished_images(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")
    resumed = FakeVlm()
    records = _extract(dirs, resumed)
    assert resumed.calls == ["c", "d"]
    assert records == _uninterrupted(tmp_path)
    assert _written(dirs[0]) == records


def test_repeated_interruptions_keep_all_finished_images(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "b")
    _interrupt(dirs, "d")
    resumed = FakeVlm()
    assert _extract(dirs, resumed) == _uninterrupted(tmp_path)
    assert resumed.calls == ["d"]


def test_hard_kill_keeps_finished_images(tmp_path: Path):
    # os._exit skips every cleanup and buffer flush, like a killed process.
    dirs = _manifest(tmp_path)
    script = (
        "import os, sys; from pathlib import Path\n"
        "from src.connections.extract_entities import extract_corpus\n"
        "vlm = lambda p: os._exit(9) if p.stem == 'c' else {'entities': ['thing-' + p.stem]}\n"
        "extract_corpus(Path(sys.argv[1]), Path(sys.argv[2]), vlm_fn=vlm, ocr_fn=lambda p: [])\n"
    )
    repo = Path(__file__).resolve().parents[1]
    killed = subprocess.run([sys.executable, "-c", script, *map(str, dirs)], cwd=repo)
    assert killed.returncode == 9
    resumed = FakeVlm()
    _extract(dirs, resumed)
    assert resumed.calls == ["c", "d"]


@pytest.mark.parametrize("cut", [1, 20])  # only the newline lost / half a record lost
def test_resume_survives_a_half_written_last_line(tmp_path: Path, cut: int):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")
    progress = dirs[0] / "entities.partial.jsonl"
    progress.write_bytes(progress.read_bytes()[:-cut])
    # Interrupt again first: a new record must not be glued onto the broken line.
    _interrupt(dirs, "d")
    resumed = FakeVlm()
    assert _extract(dirs, resumed) == _uninterrupted(tmp_path)
    assert resumed.calls == ["d"]


def test_interrupted_rerun_leaves_previous_results_untouched(tmp_path: Path):
    dirs = _manifest(tmp_path)
    before = _extract(dirs, FakeVlm())
    _interrupt(dirs, "c")
    assert _written(dirs[0]) == before


def test_rerun_after_a_finished_run_extracts_afresh(tmp_path: Path):
    # As before: a finished run is not a cache, so a new backend or prompt takes effect.
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    rerun = FakeVlm()
    _extract(dirs, rerun)
    assert rerun.calls == IDS


def test_resume_applies_the_current_conf_floor_to_saved_images(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")  # saved while running at the default floor (0.5)
    records = _extract(dirs, FakeVlm(), conf_floor=0.2)
    assert records == _uninterrupted(tmp_path, conf_floor=0.2)
    assert "faint a" in records[0]["entities"]


def test_saved_image_missing_from_manifest_is_not_lost(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")
    _manifest(tmp_path, ["a"])  # the manifest temporarily lacks b
    assert [r["image_id"] for r in _extract(dirs, FakeVlm())] == ["a"]
    _manifest(tmp_path)
    resumed = FakeVlm()
    _extract(dirs, resumed)
    assert "b" not in resumed.calls
