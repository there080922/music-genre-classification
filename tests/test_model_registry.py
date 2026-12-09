import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_registry import ModelRegistry


def create_artifact(experiment, macro_f1):
    features = np.array([
        np.zeros(40),
        np.full(40, 0.2),
        np.full(40, 0.8),
        np.ones(40),
    ])
    labels = np.array(["blues", "blues", "rock", "rock"])
    scaler = StandardScaler().fit(features)
    model = SVC(probability=True, random_state=42).fit(
        scaler.transform(features),
        labels,
    )
    return {
        "type": "early",
        "feature": "mfcc",
        "scaler": scaler,
        "model": model,
        "experiment": experiment,
        "evaluation": {
            "f1": macro_f1,
            "macro_f1": macro_f1,
        },
    }


def register_candidate(registry, run_id, candidate_path, macro_f1):
    registry.record_run(
        run_id=run_id,
        dataset_path="dataset",
        features_path="features.csv",
        results_path="comparison.csv",
        started_at="2025-01-01T00:00:00+00:00",
        candidates=[
            {
                "candidate_id": f"{run_id}:mfcc_linear",
                "experiment": "mfcc_linear",
                "feature": "mfcc",
                "fusion_method": "none",
                "kernel": "linear",
                "parameters": {"C": 1.0},
                "metrics": {"macro_f1": macro_f1},
                "model_path": candidate_path,
            }
        ],
    )


def test_candidate_activation_backup_and_rollback_are_explicit(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.sqlite3")
    candidate_path = tmp_path / "candidate.joblib"
    active_path = tmp_path / "active.joblib"
    backups_dir = tmp_path / "backups"
    joblib.dump(create_artifact("candidate", 0.85), candidate_path)
    joblib.dump(create_artifact("active", 0.65), active_path)
    register_candidate(registry, "run-1", candidate_path, 0.85)

    backup_path = registry.activate_candidate(
        "run-1:mfcc_linear",
        active_path,
        backups_dir,
        minimum_macro_f1=0.70,
    )

    assert backup_path is not None and backup_path.is_file()
    assert joblib.load(active_path)["experiment"] == "candidate"
    assert joblib.load(backup_path)["experiment"] == "active"

    with pytest.raises(ValueError, match="di bawah ambang"):
        registry.activate_candidate(
            "run-1:mfcc_linear",
            active_path,
            backups_dir,
            minimum_macro_f1=0.90,
        )
    assert joblib.load(active_path)["experiment"] == "candidate"

    registry.rollback_model(backup_path, active_path, backups_dir)
    assert joblib.load(active_path)["experiment"] == "active"
    assert [event["action"] for event in registry.list_model_events()] == [
        "rollback",
        "activate",
    ]
    assert len(registry.list_backups()) == 2


def test_invalid_candidate_does_not_replace_active_model(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.sqlite3")
    candidate_path = tmp_path / "invalid.joblib"
    active_path = tmp_path / "active.joblib"
    joblib.dump({"not": "a model"}, candidate_path)
    joblib.dump(create_artifact("active", 0.65), active_path)
    register_candidate(registry, "run-2", candidate_path, 0.85)

    with pytest.raises(ValueError, match="Format artefak"):
        registry.activate_candidate(
            "run-2:mfcc_linear",
            active_path,
            tmp_path / "backups",
        )

    assert joblib.load(active_path)["experiment"] == "active"
    assert registry.list_model_events() == []


def test_legacy_comparison_is_kept_as_history_without_activatable_model(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.sqlite3")

    registry.record_legacy_results(
        run_id="legacy-run",
        dataset_path="dataset",
        features_path="features.csv",
        results_path="comparison.csv",
        results=[
            {
                "experiment": "mfcc_linear",
                "feature": "mfcc",
                "kernel": "linear",
                "f1": 0.75,
            }
        ],
    )

    runs = registry.list_runs()
    assert runs[0]["run_id"] == "legacy-run"
    assert runs[0]["status"] == "legacy"
    assert runs[0]["experiment_count"] == 1
    assert registry.list_candidates() == []
