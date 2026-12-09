import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import extract_dataset


def test_extract_dataset_writes_segment_features_and_respects_force(
    tmp_path, monkeypatch
):
    dataset_path = tmp_path / "dataset"
    genre_path = dataset_path / "jazz"
    genre_path.mkdir(parents=True)
    (genre_path / "jazz.00001.wav").touch()
    output_path = tmp_path / "outputs" / "features.csv"
    error_path = tmp_path / "outputs" / "skipped.csv"

    monkeypatch.setattr(
        extract_dataset,
        "load_audio",
        lambda path: np.zeros(10),
    )
    monkeypatch.setattr(
        extract_dataset,
        "normalize_audio",
        lambda audio: audio,
    )
    monkeypatch.setattr(
        extract_dataset,
        "split_segments",
        lambda audio: [np.zeros(4), np.ones(4)],
    )
    monkeypatch.setattr(
        extract_dataset,
        "extract_features",
        lambda segment: (
            np.zeros(40),
            np.zeros(24),
            np.ones(64) * segment[0],
        ),
    )

    first_report = extract_dataset.extract_dataset(
        dataset_path,
        output_path,
        error_path,
    )
    with output_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert first_report["processed_files"] == 1
    assert first_report["segments_generated"] == 2
    assert [row["segment"] for row in rows] == ["1", "2"]
    assert {row["genre"] for row in rows} == {"jazz"}

    second_report = extract_dataset.extract_dataset(
        dataset_path,
        output_path,
        error_path,
    )
    assert second_report["processed_files"] == 0
    with output_path.open("r", newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2

    rebuilt_report = extract_dataset.extract_dataset(
        dataset_path,
        output_path,
        error_path,
        force=True,
    )
    assert rebuilt_report["processed_files"] == 1
    report_path = output_path.parent / "preprocessing_report.json"
    assert json.loads(report_path.read_text(encoding="utf-8")) == rebuilt_report
