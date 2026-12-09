import json
import math
import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import joblib


def _timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _validate_artifact(artifact):
    if not isinstance(artifact, dict) or artifact.get("type") not in {"early", "late"}:
        raise ValueError("Format artefak model tidak dikenal.")
    if artifact["type"] == "early":
        required = {"feature", "scaler", "model"}
        estimators = ((artifact.get("scaler"), "transform"),)
        classifiers = (artifact.get("model"),)
    else:
        required = {
            "scaler_mfcc",
            "model_mfcc",
            "scaler_chroma",
            "model_chroma",
        }
        estimators = (
            (artifact.get("scaler_mfcc"), "transform"),
            (artifact.get("scaler_chroma"), "transform"),
        )
        classifiers = (
            artifact.get("model_mfcc"),
            artifact.get("model_chroma"),
        )
    if not required.issubset(artifact):
        raise ValueError("Artefak model tidak memiliki komponen preprocessing/model.")
    if any(
        not callable(getattr(estimator, method, None))
        for estimator, method in estimators
    ):
        raise ValueError("Scaler kandidat tidak dapat melakukan transformasi.")
    if any(not hasattr(estimator, "n_features_in_") for estimator, _ in estimators):
        raise ValueError("Scaler kandidat belum dilatih.")
    if any(
        not callable(getattr(classifier, "predict_proba", None))
        or not hasattr(classifier, "classes_")
        or not hasattr(classifier, "n_features_in_")
        for classifier in classifiers
    ):
        raise ValueError("Classifier kandidat belum terlatih atau tidak mendukung probabilitas.")
    if artifact["type"] == "early":
        feature_dimensions = {"mfcc": 40, "chroma": 24, "fusion": 64}
        expected_dimensions = feature_dimensions.get(artifact["feature"])
        if (
            expected_dimensions is None
            or estimators[0][0].n_features_in_ != expected_dimensions
            or classifiers[0].n_features_in_ != expected_dimensions
        ):
            raise ValueError("Dimensi fitur kandidat tidak cocok dengan model.")
    elif (
        estimators[0][0].n_features_in_ != 40
        or classifiers[0].n_features_in_ != 40
        or estimators[1][0].n_features_in_ != 24
        or classifiers[1].n_features_in_ != 24
    ):
        raise ValueError("Dimensi MFCC/Chroma kandidat Late Fusion tidak sesuai.")
    if artifact["type"] == "late":
        if list(classifiers[0].classes_) != list(classifiers[1].classes_):
            raise ValueError("Urutan kelas model Late Fusion tidak sama.")
    evaluation = artifact.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("Kandidat belum memiliki hasil evaluasi.")
    macro_f1 = evaluation.get("macro_f1", evaluation.get("f1"))
    if not isinstance(macro_f1, (int, float)) or not math.isfinite(macro_f1):
        raise ValueError("Nilai Macro F1 kandidat tidak valid.")
    if not 0 <= macro_f1 <= 1:
        raise ValueError("Nilai Macro F1 harus berada pada rentang 0 sampai 1.")


class ModelRegistry:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    dataset_path TEXT NOT NULL,
                    features_path TEXT NOT NULL,
                    results_path TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    experiment TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    fusion_method TEXT NOT NULL,
                    kernel TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    model_path TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    candidate_id TEXT,
                    artifact_path TEXT NOT NULL,
                    backup_path TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def record_run(
        self,
        run_id,
        dataset_path,
        features_path,
        results_path,
        candidates,
        started_at,
    ):
        completed_at = _timestamp()
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO experiment_runs
                    (run_id, dataset_path, features_path, results_path,
                     started_at, completed_at, status)
                VALUES (?, ?, ?, ?, ?, ?, 'completed')
                """,
                (
                    run_id,
                    str(dataset_path),
                    str(features_path),
                    str(results_path),
                    started_at,
                    completed_at,
                ),
            )
            connection.executemany(
                """
                INSERT INTO experiment_candidates
                    (candidate_id, run_id, experiment, feature, fusion_method,
                     kernel, parameters_json, metrics_json, model_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item["candidate_id"],
                        run_id,
                        item["experiment"],
                        item["feature"],
                        item["fusion_method"],
                        item["kernel"],
                        json.dumps(item["parameters"], sort_keys=True),
                        json.dumps(item["metrics"], sort_keys=True),
                        str(item["model_path"]),
                        completed_at,
                    )
                    for item in candidates
                ],
            )
        return completed_at

    def record_legacy_results(
        self, run_id, dataset_path, features_path, results_path, results
    ):
        now = _timestamp()
        candidates = []
        for item in results:
            metrics = {
                key: item[key]
                for key in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "macro_f1",
                )
                if key in item
            }
            if "macro_f1" not in metrics and "f1" in metrics:
                metrics["macro_f1"] = metrics["f1"]
            candidates.append(
                (
                    f"{run_id}:{item['experiment']}",
                    run_id,
                    str(item["experiment"]),
                    str(item.get("feature", "unknown")),
                    str(item.get("fusion_method", "unknown")),
                    str(item.get("kernel", "unknown")),
                    json.dumps(item.get("parameters", {}), sort_keys=True),
                    json.dumps(metrics, sort_keys=True),
                    None,
                    now,
                )
            )
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO experiment_runs
                    (run_id, dataset_path, features_path, results_path,
                     started_at, completed_at, status)
                VALUES (?, ?, ?, ?, ?, ?, 'legacy')
                """,
                (
                    run_id,
                    str(dataset_path),
                    str(features_path),
                    str(results_path),
                    now,
                    now,
                ),
            )
            connection.executemany(
                """
                INSERT INTO experiment_candidates
                    (candidate_id, run_id, experiment, feature, fusion_method,
                     kernel, parameters_json, metrics_json, model_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                candidates,
            )

    def has_runs(self):
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM experiment_runs LIMIT 1"
            ).fetchone()
        return row is not None

    def list_runs(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT runs.*, COUNT(candidates.candidate_id) AS experiment_count
                FROM experiment_runs AS runs
                LEFT JOIN experiment_candidates AS candidates
                    ON candidates.run_id = runs.run_id
                GROUP BY runs.run_id
                ORDER BY runs.completed_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def list_candidates(self, run_id=None):
        query = """
            SELECT * FROM experiment_candidates
            WHERE model_path IS NOT NULL
        """
        parameters = ()
        if run_id is not None:
            query += " AND run_id = ?"
            parameters = (run_id,)
        query += " ORDER BY created_at DESC, experiment"
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def get_candidate(self, candidate_id):
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM experiment_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return None if row is None else dict(row)

    def list_model_events(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM model_events ORDER BY id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_backups(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT backup_path, created_at, action, artifact_path
                FROM model_events
                WHERE backup_path IS NOT NULL
                ORDER BY id DESC
                """
            ).fetchall()
        return [
            dict(row)
            for row in rows
            if Path(row["backup_path"]).is_file()
        ]

    def _record_model_event(
        self, action, candidate_id, artifact_path, backup_path
    ):
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO model_events
                    (action, candidate_id, artifact_path, backup_path, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    action,
                    candidate_id,
                    str(artifact_path),
                    None if backup_path is None else str(backup_path),
                    _timestamp(),
                ),
            )
            return cursor.lastrowid

    @staticmethod
    def _install_model(source_path, active_path):
        source_path = Path(source_path)
        active_path = Path(active_path)
        active_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = active_path.with_name(
            f".{active_path.name}.{uuid4().hex}.tmp"
        )
        try:
            shutil.copyfile(source_path, temporary_path)
            _validate_artifact(joblib.load(temporary_path))
            os.utime(temporary_path, None)
            os.replace(temporary_path, active_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def activate_candidate(
        self,
        candidate_id,
        active_path,
        backups_dir,
        minimum_macro_f1=0.0,
    ):
        if (
            not isinstance(minimum_macro_f1, (int, float))
            or not math.isfinite(minimum_macro_f1)
            or not 0 <= minimum_macro_f1 <= 1
        ):
            raise ValueError("Ambang Macro F1 harus berada pada rentang 0 sampai 1.")
        candidate = self.get_candidate(candidate_id)
        if candidate is None or not candidate["model_path"]:
            raise ValueError("Kandidat model tidak ditemukan.")
        candidate_path = Path(candidate["model_path"])
        if not candidate_path.is_file():
            raise FileNotFoundError(f"File kandidat tidak ditemukan: {candidate_path}")

        metrics = json.loads(candidate["metrics_json"])
        score = metrics.get("macro_f1", metrics.get("f1"))
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Kandidat belum memiliki Macro F1 yang valid.")
        if score < minimum_macro_f1:
            raise ValueError(
                f"Macro F1 kandidat {score:.4f} di bawah ambang "
                f"{minimum_macro_f1:.4f}."
            )
        _validate_artifact(joblib.load(candidate_path))

        active_path = Path(active_path)
        active_path.parent.mkdir(parents=True, exist_ok=True)
        backups_dir = Path(backups_dir)
        backup_path = None
        if active_path.is_file():
            backups_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backups_dir / (
                f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}_"
                f"{uuid4().hex[:8]}_active.joblib"
            )
            shutil.copy2(active_path, backup_path)

        self._install_model(candidate_path, active_path)
        try:
            self._record_model_event(
                "activate",
                candidate_id,
                candidate_path,
                backup_path,
            )
        except sqlite3.Error:
            if backup_path is not None:
                self._install_model(backup_path, active_path)
            elif active_path.exists():
                active_path.unlink()
            raise
        return backup_path

    def rollback_model(self, backup_path, active_path, backups_dir):
        backup_path = Path(backup_path)
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT 1 FROM model_events
                WHERE backup_path = ? LIMIT 1
                """,
                (str(backup_path),),
            ).fetchone()
        if row is None or not backup_path.is_file():
            raise ValueError("Cadangan model tidak ditemukan di registry.")
        _validate_artifact(joblib.load(backup_path))

        active_path = Path(active_path)
        backups_dir = Path(backups_dir)
        current_backup = None
        if active_path.is_file():
            backups_dir.mkdir(parents=True, exist_ok=True)
            current_backup = backups_dir / (
                f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}_"
                f"{uuid4().hex[:8]}_before_rollback.joblib"
            )
            shutil.copy2(active_path, current_backup)

        self._install_model(backup_path, active_path)
        try:
            self._record_model_event(
                "rollback",
                None,
                backup_path,
                current_backup,
            )
        except sqlite3.Error:
            if current_backup is not None:
                self._install_model(current_backup, active_path)
            elif active_path.exists():
                active_path.unlink()
            raise
