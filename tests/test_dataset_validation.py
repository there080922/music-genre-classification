import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import dataset_validation
from feature_extraction import SEGMENT_SAMPLES


def test_validate_dataset_checks_audio_duration_and_group_counts(
    tmp_path, monkeypatch
):
    for genre in ("blues", "rock"):
        folder = tmp_path / genre
        folder.mkdir()
        for file_number in range(5):
            (folder / f"{genre}_{file_number}.wav").touch()

    monkeypatch.setattr(
        dataset_validation,
        "load_audio",
        lambda path: np.zeros(SEGMENT_SAMPLES),
    )
    monkeypatch.setattr(
        dataset_validation.sf,
        "info",
        lambda path: SimpleNamespace(
            duration=3.0,
            samplerate=22050,
        ),
    )

    report = dataset_validation.validate_dataset(tmp_path)

    assert report["genre_count"] == 2
    assert report["checked_files"] == 10
    assert report["valid_files"] == 10
    assert report["invalid_count"] == 0
    assert report["segment_count"] == 10
    assert all(item["status"] == "valid" for item in report["files"])
    assert all(item["sample_rate_hz"] == 22050 for item in report["files"])
    assert report["trainable"] is True


def test_validate_dataset_reports_unsupported_and_short_audio(
    tmp_path, monkeypatch
):
    genre = tmp_path / "blues"
    genre.mkdir()
    (genre / "short.wav").touch()
    (genre / "corrupt.wav").touch()
    (genre / "unsupported.mp3").touch()

    def load_audio(path):
        if path.stem == "corrupt":
            raise RuntimeError("Audio tidak dapat dibaca.")
        return np.zeros(SEGMENT_SAMPLES - 1)

    monkeypatch.setattr(
        dataset_validation,
        "load_audio",
        load_audio,
    )
    monkeypatch.setattr(
        dataset_validation.sf,
        "info",
        lambda path: SimpleNamespace(
            duration=3.0,
            samplerate=44100,
        ),
    )

    report = dataset_validation.validate_dataset(tmp_path)

    assert report["valid_files"] == 0
    assert report["invalid_count"] == 3
    assert report["trainable"] is False
    assert any(
        "minimal 3 detik" in item["masalah"]
        for item in report["invalid_files"]
    )
    assert any(
        "tidak dapat dibaca" in item["masalah"]
        for item in report["invalid_files"]
    )
    assert len(report["files"]) == 3


def test_validate_dataset_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        dataset_validation.validate_dataset(tmp_path / "missing")


def test_validate_dataset_rejects_file_ids_reused_between_genres(
    tmp_path, monkeypatch
):
    for genre in ("blues", "rock"):
        folder = tmp_path / genre
        folder.mkdir()
        (folder / "shared-name.wav").touch()
    monkeypatch.setattr(
        dataset_validation,
        "load_audio",
        lambda path: np.zeros(SEGMENT_SAMPLES),
    )
    monkeypatch.setattr(
        dataset_validation.sf,
        "info",
        lambda path: SimpleNamespace(
            duration=3.0,
            samplerate=22050,
        ),
    )

    report = dataset_validation.validate_dataset(tmp_path)

    assert report["trainable"] is False
    assert any("ID grup" in issue for issue in report["issues"])
