import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import training
from training import (
    evaluate_all_experiments,
    evaluate_late_fusion,
    save_experiment_confusion_matrices,
    train_late_fusion,
    validate_training_data,
)


def create_feature_data():
    random = np.random.default_rng(42)
    rows = []
    for genre in ("blues", "rock"):
        offset = 1.0 if genre == "rock" else -1.0
        for file_number in range(10):
            row = {
                "file_id": f"{genre}_{file_number}",
                "genre": genre,
            }
            row.update(
                {
                    f"mfcc_{index:02d}": float(value + offset)
                    for index, value in enumerate(
                        random.normal(size=40), start=1
                    )
                }
            )
            row.update(
                {
                    f"chroma_{index:02d}": float(value + offset)
                    for index, value in enumerate(
                        random.normal(size=24), start=1
                    )
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_save_experiment_confusion_matrices():
    summaries = [
        {
            "experiment": "mfcc_linear",
            "labels": ["blues", "rock"],
            "confusion_matrix": [[3, 1], [2, 4]],
        },
        {
            "experiment": "late_fusion_rbf",
            "labels": ["blues", "rock"],
            "confusion_matrix": [[4, 0], [1, 5]],
        },
    ]
    with tempfile.TemporaryDirectory() as temporary_directory:
        results_dir = Path(temporary_directory)
        output_paths = save_experiment_confusion_matrices(
            results_dir,
            summaries,
        )

        assert [path.name for path in output_paths] == [
            "confusion_matrix_mfcc_linear.csv",
            "confusion_matrix_late_fusion_rbf.csv",
        ]
        matrix = pd.read_csv(output_paths[0], index_col=0)
        assert matrix.index.tolist() == ["blues", "rock"]
        assert matrix.columns.tolist() == ["blues", "rock"]
        assert matrix.to_numpy().tolist() == [[3, 1], [2, 4]]


def test_evaluate_all_experiments_includes_late_fusion_for_each_kernel(
    monkeypatch,
):
    monkeypatch.setattr(
        training,
        "evaluate_experiment",
        lambda data, feature, kernel, folds, parameters=None: {
            "experiment": f"{feature}_{kernel}"
        },
    )
    monkeypatch.setattr(
        training,
        "evaluate_late_fusion",
        lambda data, folds, kernel, parameters=None: {
            "experiment": f"late_fusion_{kernel}"
        },
    )

    summaries = evaluate_all_experiments(None, None)

    assert len(summaries) == 12
    assert [item["experiment"] for item in summaries[-3:]] == [
        "late_fusion_linear",
        "late_fusion_rbf",
        "late_fusion_poly",
    ]


def test_late_fusion_trains_and_evaluates_requested_kernel():
    data = create_feature_data()
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    summary = evaluate_late_fusion(data, folds, "linear")
    artifact = train_late_fusion(data, "poly")

    assert summary["experiment"] == "late_fusion_linear"
    assert summary["kernel"] == "linear"
    assert artifact["kernel"] == "poly"
    assert artifact["model_mfcc"].kernel == "poly"
    assert artifact["model_chroma"].kernel == "poly"


def test_validate_training_data_rejects_file_ids_shared_by_genres():
    data = create_feature_data()
    data.loc[data.index[-1], "file_id"] = data.loc[data.index[0], "file_id"]

    with pytest.raises(ValueError, match="hanya dimiliki satu genre"):
        validate_training_data(data)


def test_run_training_saves_candidates_and_records_experiment_history(
    tmp_path, monkeypatch
):
    data = create_feature_data()
    features_path = tmp_path / "features.csv"
    data.to_csv(features_path, index=False)
    candidate_root = tmp_path / "models" / "candidates"
    results_dir = tmp_path / "results"
    registry_path = tmp_path / "models" / "registry.sqlite3"

    summaries = [
        {
            "experiment": "mfcc_linear",
            "feature": "mfcc",
            "fusion_method": "none",
            "kernel": "linear",
            "parameters": {"C": 1.0},
            "parameters_json": '{"C": 1.0}',
            "accuracy": 0.8,
            "accuracy_std": 0.01,
            "precision": 0.8,
            "precision_std": 0.01,
            "recall": 0.8,
            "recall_std": 0.01,
            "f1": 0.8,
            "f1_std": 0.01,
            "f1_weighted": 0.8,
            "f1_weighted_std": 0.01,
            "macro_f1": 0.8,
            "macro_f1_std": 0.01,
            "training_seconds": 1.0,
            "fold_scores": [
                {"fold": 1, "accuracy": 0.8, "f1": 0.8}
            ],
            "labels": ["blues", "rock"],
            "confusion_matrix": [[8, 2], [2, 8]],
        },
        {
            "experiment": "chroma_rbf",
            "feature": "chroma",
            "fusion_method": "none",
            "kernel": "rbf",
            "parameters": {"C": 10.0, "gamma": "scale"},
            "parameters_json": '{"C": 10.0, "gamma": "scale"}',
            "accuracy": 0.7,
            "accuracy_std": 0.02,
            "precision": 0.7,
            "precision_std": 0.02,
            "recall": 0.7,
            "recall_std": 0.02,
            "f1": 0.7,
            "f1_std": 0.02,
            "f1_weighted": 0.7,
            "f1_weighted_std": 0.02,
            "macro_f1": 0.7,
            "macro_f1_std": 0.02,
            "training_seconds": 1.0,
            "fold_scores": [
                {"fold": 1, "accuracy": 0.7, "f1": 0.7}
            ],
            "labels": ["blues", "rock"],
            "confusion_matrix": [[7, 3], [3, 7]],
        },
    ]
    monkeypatch.setattr(
        training,
        "evaluate_all_experiments",
        lambda *args, **kwargs: summaries,
    )
    monkeypatch.setattr(
        training,
        "train_full_model",
        lambda data, feature, kernel, parameters=None: {
            "type": "early",
            "feature": feature,
            "scaler": "test-scaler",
            "model": "test-model",
        },
    )

    artifact, comparison = training.run_training(
        features_path,
        candidate_root / "latest_best_candidate.joblib",
        results_dir,
        candidate_dir=candidate_root,
        registry_path=registry_path,
        dataset_path=tmp_path / "dataset",
    )

    assert artifact["experiment"] == "mfcc_linear"
    assert len(comparison) == 2
    assert (candidate_root / "latest_best_candidate.joblib").is_file()
    assert len(list(candidate_root.glob("runs/*/*.joblib"))) == 2
    registry = training.ModelRegistry(registry_path)
    assert len(registry.list_runs()) == 1
    assert len(registry.list_candidates()) == 2
    assert (results_dir / "fold_scores.csv").is_file()


def test_run_training_refuses_to_write_to_active_model_path(tmp_path):
    active_model_path = ROOT / "genre-app" / "models" / "genre_model.joblib"

    with pytest.raises(ValueError, match="tidak boleh menimpa model aktif"):
        training.run_training(
            tmp_path / "missing_features.csv",
            active_model_path,
            tmp_path / "results",
        )
