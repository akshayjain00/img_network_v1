from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "doctor", Path(__file__).resolve().parent.parent / "scripts" / "doctor.py"
)
assert _SPEC and _SPEC.loader
doctor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(doctor)

FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".gif"]


def _config(input_folder: str) -> dict:
    return {"paths": {"input_folder": input_folder}, "processing": {"image_formats": FORMATS}}


def _library(root: Path) -> Path:
    (root / "2023" / "trip").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "a.JPG")  # upper-case extension still counts
    Image.new("RGB", (8, 8)).save(root / "2023" / "trip" / "b.png")
    (root / "2023" / "c.HEIC").write_bytes(b"x")
    (root / "2023" / "clip.mp4").write_bytes(b"x")
    (root / "notes.txt").write_text("x", encoding="utf-8")
    return root


def test_python_check():
    assert doctor.check_python((3, 11, 9))[0] == "PASS"
    assert doctor.check_python((3, 12, 1))[0] == "FAIL"


def test_counts_recurse_and_classify(tmp_path):
    counts = doctor.count_inputs(_library(tmp_path / "lib"), FORMATS)
    assert counts == {"images": 2, "heic": 1, "videos": 1, "other": 1}


def test_absolute_input_folder_outside_repo(tmp_path):
    lib = _library(tmp_path / "My Photos")
    results = doctor.check_input_folder(_config(str(lib)), project_root=tmp_path / "repo")
    assert results[0][0] == "PASS" and "2 images" in results[0][2]
    assert results[1] == ("INFO", "skipped files", "1 HEIC, 1 video, 1 other (not processed)")


def test_missing_or_empty_input_folder_fails(tmp_path):
    assert doctor.check_input_folder(_config("nope"), project_root=tmp_path)[0][0] == "FAIL"
    (tmp_path / "empty").mkdir()
    assert doctor.check_input_folder(_config("empty"), project_root=tmp_path)[0][0] == "FAIL"


def test_keys_reported_without_contents(tmp_path):
    (tmp_path / ".gemini_key").write_text("SECRET-VALUE", encoding="utf-8")
    results = doctor.check_keys(tmp_path)
    assert ("INFO", "key .gemini_key", "present") in results
    assert all("SECRET" not in detail for _, _, detail in results)
    assert results[1][2].startswith("absent")


def test_main_exit_codes(tmp_path, capsys):
    lib = _library(tmp_path / "lib")
    good = tmp_path / "good.yaml"
    good.write_text(
        f"paths:\n  input_folder: '{lib.as_posix()}'\nprocessing:\n  image_formats: {FORMATS}\n",
        encoding="utf-8",
    )
    assert doctor.main(["--config", str(good)]) == 0
    assert capsys.readouterr().out.strip().endswith("RESULT: PASS")

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        f"paths:\n  input_folder: '{(tmp_path / 'missing').as_posix()}'\n"
        f"processing:\n  image_formats: {FORMATS}\n",
        encoding="utf-8",
    )
    assert doctor.main(["--config", str(bad)]) == 1
    assert "RESULT: FAIL (1 failed)" in capsys.readouterr().out
