from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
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


GB = 1_000_000_000


def test_graph_memory_estimate_matches_measured_peak():
    # Measured on macOS: graph step peaks at ~0.44 GB for 5,000 photos (2.2 x the N*N matrix).
    assert doctor.graph_peak_gb(5_000) == pytest.approx(0.44, abs=0.01)
    assert doctor.graph_peak_gb(10_000) == pytest.approx(1.76, abs=0.01)
    assert doctor.graph_peak_gb(20_000) == pytest.approx(7.04, abs=0.01)


def test_size_verdicts_against_ram():
    ram = 16 * GB
    assert doctor.check_library_size(5_000, ram)[0] == "PASS"
    assert "fine" in doctor.check_library_size(5_000, ram)[2]
    batches = doctor.check_library_size(20_000, ram)  # ~9.1 GB of 16
    assert batches[0] == "WARN" and "run in batches" in batches[2]
    too_large = doctor.check_library_size(30_000, ram)  # ~17.9 GB of 16
    assert too_large[0] == "FAIL" and "too large as-is" in too_large[2]
    assert doctor.check_library_size(5_000, None)[0] == "INFO"  # RAM unknown


def test_input_folder_reports_size_verdict(tmp_path):
    lib = _library(tmp_path / "lib")
    results = doctor.check_input_folder(_config(str(lib)), project_root=tmp_path, ram_bytes=8 * GB)
    assert "library size" in [name for _, name, _ in results]


def test_onedrive_path_warns(tmp_path):
    assert doctor.check_onedrive(Path("C:/Users/A/OneDrive/Pictures"))[0] == "WARN"
    assert doctor.check_onedrive(Path("C:/Users/A/OneDrive - Contoso/Pictures"))[0] == "WARN"
    assert doctor.check_onedrive(Path("D:/Photos/onedrive-export-not"))[0] == "WARN"
    assert doctor.check_onedrive(Path("D:/Photos/2023"))[0] == "PASS"
    lib = _library(tmp_path / "OneDrive" / "Pictures")
    results = doctor.check_input_folder(_config(str(lib)), project_root=tmp_path, ram_bytes=8 * GB)
    assert any(status == "WARN" and name == "OneDrive" for status, name, _ in results)


def test_key_in_repo_is_reported_from_another_directory(tmp_path, monkeypatch):
    repo, cwd = tmp_path / "repo", tmp_path / "elsewhere"
    repo.mkdir()
    cwd.mkdir()
    (repo / ".openai_key").write_text("SECRET-VALUE", encoding="utf-8")
    monkeypatch.setattr(doctor, "REPO", repo)
    monkeypatch.setattr(doctor, "check_imports", lambda: [])
    monkeypatch.setattr(doctor, "check_version_pins", lambda: [])
    checks = doctor.run_checks(tmp_path / "none.yaml", cwd)
    assert ("INFO", "key .openai_key", "present") in checks
