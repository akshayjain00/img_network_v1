"""Task 3: entity extractor seam — fixture-stubbed, no network/weights/API key.

Tests inject canned ``vlm_fn``/``ocr_fn`` into ``extract_corpus``; the real
cloud-VLM/OCR backends are never exercised here.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import traceback
import types
import urllib.request
from pathlib import Path
from typing import Any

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

    def __init__(self, stop_at: str | None = None, model: str = "OLD"):
        self.stop_at = stop_at
        self.model = model
        self.calls: list[str] = []

    def settings(self) -> dict:
        return {"backend": "fake", "model": self.model}

    def __call__(self, path: Path) -> dict:
        if path.stem == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append(path.stem)
        return {"entities": [f"{self.model}:{path.stem}"]}


@extract_entities.with_settings(lambda: {"backend": "fake-ocr"})
def _fake_ocr(path: Path) -> list[dict]:
    return [
        {"text": f"SIGN {path.stem}", "conf": 0.9, "bbox": [0, 0, 1, 1]},
        {"text": f"faint {path.stem}", "conf": 0.3, "bbox": [0, 0, 1, 1]},
    ]


def _extract(dirs: tuple[Path, Path], vlm, **kw):
    return extract_corpus(*dirs, vlm_fn=vlm, ocr_fn=_fake_ocr, **kw)


def _interrupt(dirs: tuple[Path, Path], stop_at: str, model: str = "OLD") -> None:
    with pytest.raises(KeyboardInterrupt):
        _extract(dirs, FakeVlm(stop_at=stop_at, model=model))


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
        "vlm = lambda p: os._exit(9) if p.stem == 'c' else {'entities': ['OLD:' + p.stem]}\n"
        "ocr = lambda p: []\n"
        "vlm.settings = lambda: {'backend': 'fake', 'model': 'OLD'}\n"
        "ocr.settings = lambda: {'backend': 'fake-ocr'}\n"
        "extract_corpus(Path(sys.argv[1]), Path(sys.argv[2]), vlm_fn=vlm, ocr_fn=ocr)\n"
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
    _interrupt(dirs, "c", model="NEW")
    assert _written(dirs[0]) == before


def test_rerun_after_a_finished_run_reuses_it(tmp_path: Path):
    dirs = _manifest(tmp_path)
    first = _extract(dirs, FakeVlm())
    rerun = FakeVlm()
    assert _extract(dirs, rerun) == first
    assert rerun.calls == []
    assert _written(dirs[0]) == first


def test_rerun_with_other_settings_extracts_afresh(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    rerun = FakeVlm(model="NEW")
    records = _extract(dirs, rerun)
    assert rerun.calls == IDS
    assert [r["entities"][0] for r in records] == [f"NEW:{i}" for i in IDS]


def test_rerun_with_other_ocr_settings_extracts_afresh(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())

    @extract_entities.with_settings(lambda: {"backend": "other"})
    def other_ocr(path: Path) -> list[dict]:
        return []

    rerun = FakeVlm()
    extract_corpus(*dirs, vlm_fn=rerun, ocr_fn=other_ocr)
    assert rerun.calls == IDS


def test_undeclared_settings_are_never_reused(tmp_path: Path):
    dirs = _manifest(tmp_path)
    calls: list[str] = []

    def bare(path: Path) -> dict:
        calls.append(path.stem)
        return {"entities": [path.stem]}

    _extract(dirs, bare)
    _extract(dirs, bare)
    assert calls == IDS * 2


def test_undeclared_run_keeps_the_reusable_images_of_an_earlier_one(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    _extract(dirs, lambda path: {"entities": [path.stem]})
    rerun = FakeVlm()
    _extract(dirs, rerun)
    assert rerun.calls == []


def test_kill_between_final_write_and_reuse_file_loses_nothing(tmp_path: Path, monkeypatch):
    dirs = _manifest(tmp_path)
    real_replace = os.replace

    def replace(src, dst):
        if Path(dst).name == "entities.reuse.jsonl":
            raise KeyboardInterrupt
        real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _extract(dirs, FakeVlm())
    assert len(_written(dirs[0])) == 4
    later = FakeVlm()
    assert _extract(dirs, later) == _uninterrupted(tmp_path)
    assert later.calls == []


def test_finished_run_only_pays_for_new_images(tmp_path: Path):
    dirs = _manifest(tmp_path, ["a", "b"])
    _extract(dirs, FakeVlm())
    _manifest(tmp_path)
    rerun = FakeVlm()
    assert _extract(dirs, rerun) == _uninterrupted(tmp_path)
    assert rerun.calls == ["c", "d"]


def test_image_that_leaves_and_returns_is_not_paid_for_again(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    _manifest(tmp_path, ["a"])
    assert [r["image_id"] for r in _extract(dirs, FakeVlm())] == ["a"]
    _manifest(tmp_path)
    back = FakeVlm()
    assert _extract(dirs, back) == _uninterrupted(tmp_path)
    assert back.calls == []


def test_interruption_of_a_reusing_run_keeps_old_and_new_images(tmp_path: Path):
    dirs = _manifest(tmp_path, ["a", "b"])
    _extract(dirs, FakeVlm())
    _manifest(tmp_path)
    stopped = FakeVlm(stop_at="d")
    with pytest.raises(KeyboardInterrupt):
        _extract(dirs, stopped)
    assert stopped.calls == ["c"]  # a and b come from the finished run
    resumed = FakeVlm()
    assert _extract(dirs, resumed) == _uninterrupted(tmp_path)
    assert resumed.calls == ["d"]


def test_reuse_of_a_finished_run_applies_the_current_conf_floor(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    rerun = FakeVlm()
    assert _extract(dirs, rerun, conf_floor=0.2) == _uninterrupted(tmp_path, conf_floor=0.2)
    assert rerun.calls == []


def test_resume_applies_the_current_conf_floor_to_saved_images(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")  # saved while running at the default floor (0.5)
    records = _extract(dirs, FakeVlm(), conf_floor=0.2)
    assert records == _uninterrupted(tmp_path, conf_floor=0.2)
    assert "faint a" in records[0]["entities"]


class OneOddReply(FakeVlm):
    """Gives an unusable (or empty) reply for the image ``bad``."""

    def __init__(self, reply, bad: str = "a", **kw):
        super().__init__(**kw)
        self.reply, self.bad = reply, bad

    def __call__(self, path: Path) -> dict:
        good = super().__call__(path)
        return self.reply if path.stem == self.bad else good


@pytest.mark.parametrize("reply", [{}, {"entities": "text"}, None])
def test_an_unusable_reply_is_not_reused(tmp_path: Path, reply):
    dirs = _manifest(tmp_path)
    with pytest.warns(UserWarning, match="1 image"):
        records = _extract(dirs, OneOddReply(reply))
    assert len(records) == 4
    rerun = FakeVlm()
    assert _extract(dirs, rerun) == _uninterrupted(tmp_path)
    assert rerun.calls == ["a"]


def test_an_unusable_ocr_reply_is_not_reused(tmp_path: Path):
    dirs = _manifest(tmp_path)

    @extract_entities.with_settings(lambda: {"backend": "fake-ocr"})
    def broken_ocr(path: Path) -> Any:
        return None if path.stem == "b" else _fake_ocr(path)

    with pytest.warns(UserWarning, match="1 image"):
        extract_corpus(*dirs, vlm_fn=FakeVlm(), ocr_fn=broken_ocr)
    rerun = FakeVlm()
    assert _extract(dirs, rerun) == _uninterrupted(tmp_path)
    assert rerun.calls == ["b"]


def test_an_unusable_reply_is_asked_again_when_an_interrupted_run_resumes(tmp_path: Path):
    dirs = _manifest(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _extract(dirs, OneOddReply({}, stop_at="c"))
    resumed = FakeVlm()
    assert _extract(dirs, resumed) == _uninterrupted(tmp_path)
    assert resumed.calls == ["a", "c", "d"]


def test_a_valid_empty_answer_is_reused(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, OneOddReply({"entities": []}))
    rerun = FakeVlm()
    _extract(dirs, rerun)
    assert rerun.calls == []


def test_a_run_without_images_keeps_the_reusable_ones(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    (dirs[0] / "metadata.jsonl").unlink()
    _extract(dirs, FakeVlm(model="NEW"))
    _manifest(tmp_path)
    back = FakeVlm()
    _extract(dirs, back)
    assert back.calls == []


def test_the_start_over_advice_does_not_overstate_the_cost(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _extract(dirs, FakeVlm())
    _interrupt(dirs, "c", model="NEW")
    with pytest.raises(RuntimeError) as err:
        _extract(dirs, FakeVlm())
    assert "every image" not in str(err.value) and "entities.reuse.jsonl" in str(err.value)
    _progress(dirs[0]).rename(tmp_path / "moved.jsonl")
    again = FakeVlm()
    _extract(dirs, again)
    assert again.calls == []


# --- saved results are reused only with the settings that made them ---


def _progress(data_dir: Path) -> Path:
    return data_dir / "entities.partial.jsonl"


def _assert_refused(dirs: tuple[Path, Path], vlm: FakeVlm, *names: str, ocr_fn=_fake_ocr) -> None:
    """The run stops before any backend call, changes no file, and says why."""
    before = {p: p.read_bytes() for p in dirs[0].iterdir()}
    with pytest.raises(RuntimeError) as err:
        extract_corpus(*dirs, vlm_fn=vlm, ocr_fn=ocr_fn)
    assert vlm.calls == []
    assert {p: p.read_bytes() for p in dirs[0].iterdir()} == before
    for text in (str(_progress(dirs[0])), *names):
        assert text in str(err.value)


def test_changed_vlm_settings_never_mix(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c", model="OLD")
    _assert_refused(dirs, FakeVlm(model="NEW"), "OLD", "NEW")
    # Both ways out work: restore the old settings, or move the file and start over.
    kept = _progress(dirs[0]).read_bytes()
    assert _extract(dirs, FakeVlm(model="OLD"))[3]["entities"][0] == "OLD:d"
    _progress(dirs[0]).write_bytes(kept)
    _progress(dirs[0]).rename(tmp_path / "moved.jsonl")
    fresh = FakeVlm(model="NEW")
    records = _extract(dirs, fresh)
    assert fresh.calls == IDS
    assert [r["entities"][0] for r in records] == ["NEW:a", "NEW:b", "NEW:c", "NEW:d"]


def test_changed_ocr_settings_never_mix(tmp_path: Path):
    @extract_entities.with_settings(lambda: {"backend": "other-ocr"})
    def other_ocr(_path: Path) -> list[dict]:
        return []

    dirs = _manifest(tmp_path)
    _interrupt(dirs, "c")
    _assert_refused(dirs, FakeVlm(), "fake-ocr", "other-ocr", ocr_fn=other_ocr)


def test_partial_file_without_settings_is_refused(tmp_path: Path):
    # The format written before settings were recorded.
    dirs = _manifest(tmp_path)
    row = {"image_id": "a", "entities": ["paid"], "ocr": []}
    _progress(dirs[0]).write_text(json.dumps(row) + "\n", encoding="utf-8")
    _assert_refused(dirs, FakeVlm(), "not recorded", "OLD")


def test_partial_file_with_nothing_saved_does_not_block_new_settings(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "a", model="OLD")
    fresh = FakeVlm(model="NEW")
    _extract(dirs, fresh)
    assert fresh.calls == IDS


def test_backend_that_declares_no_settings_cannot_resume(tmp_path: Path):
    dirs = _manifest(tmp_path)

    def undeclared(path: Path) -> dict:
        if path.stem == "c":
            raise KeyboardInterrupt
        return {"entities": []}

    for _ in range(2):  # the first run saves a and b; the second cannot tell what made them
        with pytest.raises((KeyboardInterrupt, RuntimeError)) as err:
            _extract(dirs, undeclared)
    assert err.type is RuntimeError


def test_rows_unused_by_a_finished_run_are_set_aside_not_reused(tmp_path: Path):
    dirs = _manifest(tmp_path)
    _interrupt(dirs, "d")  # a, b and c are saved
    paid = _progress(dirs[0]).read_text(encoding="utf-8")
    _manifest(tmp_path, ["a"])
    with pytest.warns(UserWarning, match="set-aside-1"):
        _extract(dirs, FakeVlm())
    assert not _progress(dirs[0]).exists()
    aside = (dirs[0] / "entities.set-aside-1.jsonl").read_text(encoding="utf-8")
    assert set(paid.splitlines()) <= set(aside.splitlines())  # nothing paid for is lost

    _manifest(tmp_path)
    later = FakeVlm()
    _extract(dirs, later)
    assert later.calls == ["b", "c", "d"]  # a finished; the set-aside rows are not read back

    # A second set-aside does not overwrite the first.
    _interrupt(dirs, "d", model="NEW")
    _manifest(tmp_path, ["a"])
    with pytest.warns(UserWarning, match="set-aside-2"):
        _extract(dirs, FakeVlm(model="NEW"))
    assert (dirs[0] / "entities.set-aside-1.jsonl").read_text(encoding="utf-8") == aside


@pytest.mark.parametrize("model", ["OLD", "NEW"])
def test_kill_after_final_write_does_not_revive_the_finished_run(
    tmp_path: Path, monkeypatch, model: str
):
    dirs = _manifest(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", _raise_interrupt)
        with pytest.raises(KeyboardInterrupt):
            _extract(dirs, FakeVlm())
    assert _progress(dirs[0]).exists()
    assert len(_written(dirs[0])) == 4
    later = FakeVlm(model=model)
    records = _extract(dirs, later)
    assert later.calls == ([] if model == "OLD" else IDS)
    assert [r["entities"][0] for r in records] == [f"{model}:{i}" for i in IDS]


def _raise_interrupt(*_args, **_kw):
    raise KeyboardInterrupt


def test_failed_final_write_loses_nothing(tmp_path: Path, monkeypatch):
    dirs = _manifest(tmp_path)
    before = _extract(dirs, FakeVlm(model="BEFORE"))
    real_replace = os.replace

    def replace(src, dst):  # stop at the last instant before the new file appears
        if Path(dst).name == "entities.jsonl":
            raise KeyboardInterrupt
        real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _extract(dirs, FakeVlm())
    assert _written(dirs[0]) == before
    resumed = FakeVlm()
    records = _extract(dirs, resumed)
    assert resumed.calls == []
    assert records == _uninterrupted(tmp_path)
    assert _written(dirs[0]) == records


def test_duplicate_manifest_id_is_extracted_once(tmp_path: Path):
    dirs = _manifest(tmp_path, ["a", "b", "a"])
    vlm = FakeVlm()
    assert [r["image_id"] for r in _extract(dirs, vlm)] == ["a", "b", "a"]
    assert vlm.calls == ["a", "b"]


REAL_BACKENDS = [
    extract_entities.claude_haiku_vlm,
    extract_entities.openai_vlm,
    extract_entities.gemini_vlm,
    extract_entities.florence2_vlm,
    extract_entities.florence2_ocr,
    extract_entities.ocrmac_ocr,
]


def _constants_used(fn) -> set[str]:
    """Module constants (models, prompts, options) a backend uses, helpers included."""
    found: set[str] = set()
    for name in fn.__code__.co_names:
        value = getattr(extract_entities, name, None)
        if isinstance(value, types.FunctionType) and value.__module__ == fn.__module__:
            found |= _constants_used(value)
        elif name.isupper() and isinstance(value, (str, int, dict)):
            found.add(name)
    return found


@pytest.mark.parametrize("backend", REAL_BACKENDS, ids=lambda fn: fn.__name__)
def test_every_constant_a_backend_uses_is_part_of_its_settings(backend, monkeypatch):
    # Fails when someone adds a model, prompt or option without recording it.
    original = backend.settings()
    assert original["backend"] == backend.__name__
    assert json.loads(json.dumps(original)) == original
    constants = _constants_used(backend)
    assert constants or backend is extract_entities.ocrmac_ocr
    for name in constants:
        value = getattr(extract_entities, name)
        changed = {**value, "extra": 1} if isinstance(value, dict) else value * 2
        with monkeypatch.context() as m:
            m.setattr(extract_entities, name, changed)
            assert backend.settings() != original, name


def test_ocrmac_settings_follow_the_macos_version(monkeypatch):
    # Text recognition is part of macOS, so an update can change its output.
    before = extract_entities.ocrmac_ocr.settings()
    monkeypatch.setattr("platform.mac_ver", lambda: ("99.9", ("", "", ""), ""))
    assert extract_entities.ocrmac_ocr.settings() != before


# --- a key is never shown ---

KEY = "SECRET" + "KEY1"
MALFORMED_KEYS = {
    "two_lines": f"{KEY}\n{KEY}\n".encode(),
    "space": f"{KEY} {KEY}".encode(),
    "control_character": f"{KEY}\x00".encode(),
    "not_ascii": f"{KEY}\u00e9".encode(),
    "utf16": KEY.encode("utf-16"),
    "invalid_utf8": KEY.encode() + b"\xff",
    "empty": b"",
    "blank": b" \n",
}


def _all_text(exc: BaseException | None) -> str:
    """Full traceback, plus message and data of every chained exception."""
    assert exc is not None
    text = "".join(traceback.format_exception(exc))
    while exc is not None:
        text += repr(exc) + repr(vars(exc)) + repr(exc.args)
        exc = exc.__cause__ or exc.__context__
    return text


@pytest.mark.parametrize("name, key_used", KEY_BACKENDS)
@pytest.mark.parametrize("content", MALFORMED_KEYS.values(), ids=MALFORMED_KEYS)
def test_malformed_key_file_is_named_but_never_shown(
    name, key_used, content, repo_and_cwd, tmp_path, monkeypatch, capfd, caplog
):
    repo, _cwd = repo_and_cwd
    (repo / name).write_bytes(content)
    caplog.set_level(0)
    with pytest.raises(ValueError) as err:
        key_used(monkeypatch, _photo(tmp_path))
    assert str(repo / name) in str(err.value)
    shown = _all_text(err.value) + caplog.text + "".join(capfd.readouterr())
    assert KEY not in shown and repr(KEY.encode("utf-16-le"))[2:-1] not in shown


@pytest.mark.parametrize("name, key_used", KEY_BACKENDS)
def test_good_key_is_never_printed_or_logged(
    name, key_used, repo_and_cwd, tmp_path, monkeypatch, capfd, caplog
):
    repo, _cwd = repo_and_cwd
    (repo / name).write_bytes(f"{KEY}\r\n".encode())
    caplog.set_level(0)
    assert key_used(monkeypatch, _photo(tmp_path)) == KEY
    assert KEY not in caplog.text + "".join(capfd.readouterr())
