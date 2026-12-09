import argparse
import json
import math
import shutil
import time
from pathlib import Path
from datetime import datetime
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from model_registry import ModelRegistry


FEATURE_SETS = ("mfcc", "chroma", "fusion")
KERNELS = ("linear", "rbf", "poly")
ALL_FEATURE_SETS = FEATURE_SETS + ("late_fusion",)


def get_feature_columns(data, feature_set):
    mfcc = [f"mfcc_{index:02d}" for index in range(1, 41)]
    chroma = [f"chroma_{index:02d}" for index in range(1, 25)]
    mfcc = [column for column in mfcc if column in data.columns]
    chroma = [column for column in chroma if column in data.columns]
    if feature_set == "mfcc":
        columns = mfcc
    elif feature_set == "chroma":
        columns = chroma
    else:
        columns = mfcc + chroma
    if len(columns) not in (40, 24, 64):
        raise ValueError(
            f"Dimensi {feature_set} tidak sesuai: "
            f"diharapkan 40/24/64, ditemukan {len(columns)}"
        )
    return columns


def validate_training_data(data):
    required = {"file_id", "genre"}
    if not required.issubset(data.columns):
        raise ValueError("CSV harus memiliki kolom file_id dan genre.")
    if data.empty:
        raise ValueError("Dataset fitur masih kosong.")
    if data[list(required)].isna().any().any():
        raise ValueError("Kolom file_id dan genre tidak boleh kosong.")

    file_genre_counts = (
        data.assign(
            _file_id=data["file_id"].astype(str),
            _genre=data["genre"].astype(str),
        )
        .groupby("_file_id")["_genre"]
        .nunique()
    )
    duplicate_ids = file_genre_counts[file_genre_counts > 1].index.tolist()
    if duplicate_ids:
        raise ValueError(
            "Setiap file_id harus hanya dimiliki satu genre. Konflik: "
            + ", ".join(duplicate_ids)
        )

    genre_count = data["genre"].astype(str).nunique()
    if genre_count < 2:
        raise ValueError("Dataset harus memiliki minimal dua genre.")
    files_per_genre = (
        data.assign(
            _genre=data["genre"].astype(str),
            _file_id=data["file_id"].astype(str),
        )
        .groupby("_genre")["_file_id"]
        .nunique()
    )
    insufficient = files_per_genre[files_per_genre < 5]
    if not insufficient.empty:
        details = ", ".join(
            f"{genre}: {count}" for genre, count in insufficient.items()
        )
        raise ValueError(
            "Setiap genre memerlukan minimal 5 file audio unik untuk 5-fold. "
            f"Jumlah saat ini: {details}."
        )


def model_parameters(kernel, parameters=None):
    parameters = parameters or {}
    defaults = {"linear": 1.0, "rbf": 10.0, "poly": 1.0}
    if kernel not in KERNELS:
        raise ValueError(f"Kernel SVM tidak didukung: {kernel}")
    result = {"C": float(parameters.get("C", defaults[kernel]))}
    if not math.isfinite(result["C"]) or result["C"] <= 0:
        raise ValueError("Parameter C harus lebih besar dari 0.")
    if kernel in {"rbf", "poly"}:
        gamma = parameters.get("gamma", "scale")
        if isinstance(gamma, str) and gamma not in {"scale", "auto"}:
            try:
                gamma = float(gamma)
            except ValueError as error:
                raise ValueError(
                    "Gamma harus 'scale', 'auto', atau angka positif."
                ) from error
        if isinstance(gamma, (int, float)) and (
            not math.isfinite(gamma) or gamma <= 0
        ):
            raise ValueError("Parameter gamma harus angka finite di atas 0.")
        result["gamma"] = gamma
    if kernel == "poly":
        result["degree"] = int(parameters.get("degree", 3))
        result["coef0"] = float(parameters.get("coef0", 0.0))
        if result["degree"] < 1:
            raise ValueError("Degree Polynomial minimal 1.")
        if not math.isfinite(result["coef0"]):
            raise ValueError("Parameter coef0 harus finite.")
    return result


def build_model(kernel, probability=True, parameters=None):
    return SVC(
        kernel=kernel,
        probability=probability,
        random_state=42,
        **model_parameters(kernel, parameters),
    )


def _fold_metrics(targets, predictions):
    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision_score(
            targets, predictions, average="macro", zero_division=0
        ),
        "recall": recall_score(
            targets, predictions, average="macro", zero_division=0
        ),
        "f1": f1_score(
            targets, predictions, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            targets, predictions, average="weighted", zero_division=0
        ),
    }


def _summarize_experiment(
    experiment,
    feature,
    kernel,
    fusion_method,
    parameters,
    fold_scores,
    labels,
    all_targets,
    all_predictions,
    training_seconds,
):
    metric_names = ("accuracy", "precision", "recall", "f1", "f1_weighted")
    summary = {
        name: float(np.mean([score[name] for score in fold_scores]))
        for name in metric_names
    }
    summary.update({
        f"{name}_std": float(np.std([score[name] for score in fold_scores]))
        for name in metric_names
    })
    summary.update({
        "experiment": experiment,
        "feature": feature,
        "fusion_method": fusion_method,
        "kernel": kernel,
        "parameters": parameters,
        "parameters_json": json.dumps(parameters, sort_keys=True),
        "macro_f1": summary["f1"],
        "macro_f1_std": summary["f1_std"],
        "training_seconds": float(training_seconds),
        "fold_scores": fold_scores,
        "labels": labels,
        "confusion_matrix": confusion_matrix(
            all_targets,
            all_predictions,
            labels=labels,
        ).tolist(),
    })
    return summary


def evaluate_experiment(data, feature_set, kernel, folds, parameters=None):
    started = time.perf_counter()
    parameters = model_parameters(kernel, parameters)
    feature_columns = get_feature_columns(data, feature_set)
    X = data[feature_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values
    groups = data["file_id"].astype(str).values

    fold_scores = []
    all_targets = []
    all_predictions = []
    for fold_number, (train_index, test_index) in enumerate(
        folds.split(X, y, groups), start=1
    ):
        print(f"  Fold {fold_number}/5: melatih model...", flush=True)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_index])
        X_test = scaler.transform(X[test_index])

        model = build_model(kernel, probability=False, parameters=parameters)
        model.fit(X_train, y[train_index])
        predictions = model.predict(X_test)
        all_targets.extend(y[test_index])
        all_predictions.extend(predictions)

        fold_scores.append(
            {"fold": fold_number, **_fold_metrics(y[test_index], predictions)}
        )
        print(f"  Fold {fold_number}/5 selesai.", flush=True)

    fusion_method = "early" if feature_set == "fusion" else "none"
    return _summarize_experiment(
        experiment=f"{feature_set}_{kernel}",
        feature=feature_set,
        kernel=kernel,
        fusion_method=fusion_method,
        parameters=parameters,
        fold_scores=fold_scores,
        labels=sorted(np.unique(y).tolist()),
        all_targets=all_targets,
        all_predictions=all_predictions,
        training_seconds=time.perf_counter() - started,
    )


def evaluate_late_fusion(data, folds, kernel="rbf", parameters=None):
    started = time.perf_counter()
    parameters = model_parameters(kernel, parameters)
    mfcc_columns = get_feature_columns(data, "mfcc")
    chroma_columns = get_feature_columns(data, "chroma")
    X_mfcc = data[mfcc_columns].apply(pd.to_numeric, errors="raise").values
    X_chroma = data[chroma_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values
    groups = data["file_id"].astype(str).values

    scores = []
    all_targets = []
    all_predictions = []
    for fold_number, (train_index, test_index) in enumerate(
        folds.split(X_mfcc, y, groups), start=1
    ):
        print(f"  Fold {fold_number}/5: melatih Late Fusion...", flush=True)
        scaler_mfcc = StandardScaler()
        scaler_chroma = StandardScaler()
        X_mfcc_train = scaler_mfcc.fit_transform(X_mfcc[train_index])
        X_mfcc_test = scaler_mfcc.transform(X_mfcc[test_index])
        X_chroma_train = scaler_chroma.fit_transform(X_chroma[train_index])
        X_chroma_test = scaler_chroma.transform(X_chroma[test_index])

        model_mfcc = build_model(kernel, parameters=parameters)
        model_chroma = build_model(kernel, parameters=parameters)
        model_mfcc.fit(X_mfcc_train, y[train_index])
        model_chroma.fit(X_chroma_train, y[train_index])

        probability_mfcc = model_mfcc.predict_proba(X_mfcc_test)
        probability_chroma = model_chroma.predict_proba(X_chroma_test)
        if list(model_mfcc.classes_) != list(model_chroma.classes_):
            raise ValueError("Urutan kelas model late fusion tidak sama.")
        final_probability = (probability_mfcc + probability_chroma) / 2.0
        predictions = model_mfcc.classes_[np.argmax(final_probability, axis=1)]
        all_targets.extend(y[test_index])
        all_predictions.extend(predictions)

        scores.append(
            {"fold": fold_number, **_fold_metrics(y[test_index], predictions)}
        )
        print(f"  Fold {fold_number}/5 selesai.", flush=True)

    return _summarize_experiment(
        experiment=f"late_fusion_{kernel}",
        feature="late_fusion",
        kernel=kernel,
        fusion_method="late",
        parameters=parameters,
        fold_scores=scores,
        labels=sorted(np.unique(y).tolist()),
        all_targets=all_targets,
        all_predictions=all_predictions,
        training_seconds=time.perf_counter() - started,
    )


def save_confusion_matrix(results_dir, summary):
    results_dir.mkdir(parents=True, exist_ok=True)
    matrix = pd.DataFrame(
        summary["confusion_matrix"],
        index=summary["labels"],
        columns=summary["labels"],
    )
    matrix.index.name = "Genre aktual"
    matrix.columns.name = "Genre prediksi"
    output_path = results_dir / "best_confusion_matrix.csv"
    matrix.to_csv(output_path)
    return output_path


def save_experiment_confusion_matrices(results_dir, summaries):
    results_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for summary in summaries:
        matrix = pd.DataFrame(
            summary["confusion_matrix"],
            index=summary["labels"],
            columns=summary["labels"],
        )
        matrix.index.name = "Genre aktual"
        matrix.columns.name = "Genre prediksi"
        output_path = (
            results_dir / f"confusion_matrix_{summary['experiment']}.csv"
        )
        matrix.to_csv(output_path)
        output_paths.append(output_path)
    return output_paths


def evaluate_all_experiments(
    data,
    folds,
    feature_sets=None,
    kernels=None,
    parameters=None,
):
    feature_sets = (
        list(ALL_FEATURE_SETS) if feature_sets is None else list(feature_sets)
    )
    kernels = list(KERNELS) if kernels is None else list(kernels)
    if not feature_sets or not kernels:
        raise ValueError("Pilih minimal satu kombinasi fitur dan kernel.")
    invalid_features = set(feature_sets) - set(ALL_FEATURE_SETS)
    invalid_kernels = set(kernels) - set(KERNELS)
    if invalid_features or invalid_kernels:
        raise ValueError(
            f"Konfigurasi eksperimen tidak didukung: fitur={sorted(invalid_features)}, "
            f"kernel={sorted(invalid_kernels)}."
        )
    summaries = []
    total_experiments = len(feature_sets) * len(kernels)
    experiment_number = 0
    for feature_set in feature_sets:
        for kernel in kernels:
            experiment_number += 1
            experiment_name = f"{feature_set}_{kernel}"
            print(
                f"Eksperimen {experiment_number}/{total_experiments}: "
                f"{experiment_name}",
                flush=True,
            )
            if feature_set == "late_fusion":
                summary = evaluate_late_fusion(
                    data, folds, kernel, parameters=parameters
                )
            else:
                summary = evaluate_experiment(
                    data,
                    feature_set,
                    kernel,
                    folds,
                    parameters=parameters,
                )
            summaries.append(summary)
    return summaries


def evaluate_all_confusions(features_path, results_dir):
    data = pd.read_csv(features_path)
    validate_training_data(data)

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    summaries = evaluate_all_experiments(data, folds)
    output_paths = save_experiment_confusion_matrices(results_dir, summaries)
    for output_path in output_paths:
        print(f"Confusion matrix disimpan ke: {output_path}")
    return output_paths


def evaluate_best_confusion(features_path, results_dir):
    data = pd.read_csv(features_path)
    validate_training_data(data)
    comparison_path = results_dir / "model_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    valid = comparison.dropna(subset=["f1"])
    if valid.empty:
        raise ValueError("Hasil evaluasi belum berisi model yang dapat dibandingkan.")

    score_column = "macro_f1" if "macro_f1" in valid else "f1"
    best = valid.loc[valid[score_column].idxmax()]
    parameters = {}
    if "parameters_json" in best and pd.notna(best["parameters_json"]):
        parameters = json.loads(best["parameters_json"])
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Menghitung confusion matrix untuk {best['experiment']}...")
    if best["feature"] == "late_fusion":
        summary = evaluate_late_fusion(
            data,
            folds,
            str(best["kernel"]),
            parameters=parameters,
        )
    else:
        summary = evaluate_experiment(
            data,
            str(best["feature"]),
            str(best["kernel"]),
            folds,
            parameters=parameters,
        )

    output_path = save_confusion_matrix(results_dir, summary)
    print(pd.DataFrame(
        summary["confusion_matrix"],
        index=summary["labels"],
        columns=summary["labels"],
    ).to_string())
    print(f"Confusion matrix disimpan ke: {output_path}")
    return output_path


def train_full_model(data, feature_set, kernel, parameters=None):
    feature_columns = get_feature_columns(data, feature_set)
    X = data[feature_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = build_model(kernel, parameters=parameters)
    model.fit(X_scaled, y)

    return {
        "type": "early",
        "feature": feature_set,
        "scaler": scaler,
        "model": model,
        "classes": [str(value) for value in model.classes_],
        "kernel": kernel,
        "parameters_config": model_parameters(kernel, parameters),
        "parameters": model.get_params(),
    }


def train_late_fusion(data, kernel="rbf", parameters=None):
    mfcc_columns = get_feature_columns(data, "mfcc")
    chroma_columns = get_feature_columns(data, "chroma")
    y = data["genre"].astype(str).values

    scaler_mfcc = StandardScaler()
    scaler_chroma = StandardScaler()
    X_mfcc = scaler_mfcc.fit_transform(
        data[mfcc_columns].apply(pd.to_numeric, errors="raise").values
    )
    X_chroma = scaler_chroma.fit_transform(
        data[chroma_columns].apply(pd.to_numeric, errors="raise").values
    )

    model_mfcc = build_model(kernel, parameters=parameters)
    model_chroma = build_model(kernel, parameters=parameters)
    model_mfcc.fit(X_mfcc, y)
    model_chroma.fit(X_chroma, y)

    return {
        "type": "late",
        "scaler_mfcc": scaler_mfcc,
        "model_mfcc": model_mfcc,
        "scaler_chroma": scaler_chroma,
        "model_chroma": model_chroma,
        "classes": [str(value) for value in model_mfcc.classes_],
        "kernel": kernel,
        "parameters_config": model_parameters(kernel, parameters),
    }


def run_training(
    features_path,
    model_output,
    results_dir,
    candidate_dir=None,
    registry_path=None,
    dataset_path=None,
    feature_sets=None,
    kernels=None,
    parameters=None,
):
    features_path = Path(features_path)
    model_output = Path(model_output)
    results_dir = Path(results_dir)
    parameters = parameters or {}
    root = Path(__file__).resolve().parent.parent
    active_model_path = root / "genre-app" / "models" / "genre_model.joblib"
    if model_output.resolve() == active_model_path.resolve():
        raise ValueError(
            "Training tidak boleh menimpa model aktif. Simpan sebagai kandidat "
            "dan aktifkan melalui Manajemen Model."
        )

    data = pd.read_csv(features_path)
    validate_training_data(data)

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    run_id = (
        datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:8]
    )
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    summaries = evaluate_all_experiments(
        data,
        folds,
        feature_sets=feature_sets,
        kernels=kernels,
        parameters=parameters,
    )

    candidate_root = Path(candidate_dir or model_output.parent)
    run_candidates_dir = candidate_root / "runs" / run_id
    run_candidates_dir.mkdir(parents=True, exist_ok=True)
    candidate_records = []
    for candidate_number, summary in enumerate(summaries, start=1):
        print(
            f"Menyimpan kandidat {candidate_number}/{len(summaries)}: "
            f"{summary['experiment']}",
            flush=True,
        )
        candidate_started = time.perf_counter()
        if summary["feature"] == "late_fusion":
            artifact = train_late_fusion(
                data,
                summary["kernel"],
                parameters=summary["parameters"],
            )
        else:
            artifact = train_full_model(
                data,
                summary["feature"],
                summary["kernel"],
                parameters=summary["parameters"],
            )
        summary["candidate_training_seconds"] = (
            time.perf_counter() - candidate_started
        )
        summary["training_seconds"] += summary["candidate_training_seconds"]
        artifact["experiment"] = summary["experiment"]
        artifact["evaluation"] = {
            key: value
            for key, value in summary.items()
            if key not in {"labels", "confusion_matrix"}
        }
        artifact["run_id"] = run_id
        candidate_path = run_candidates_dir / f"{summary['experiment']}.joblib"
        joblib.dump(artifact, candidate_path)
        summary["candidate_model_path"] = str(candidate_path)
        candidate_records.append(
            {
                "candidate_id": f"{run_id}:{summary['experiment']}",
                "experiment": summary["experiment"],
                "feature": summary["feature"],
                "fusion_method": summary["fusion_method"],
                "kernel": summary["kernel"],
                "parameters": summary["parameters"],
                "metrics": {
                    key: value
                    for key, value in summary.items()
                    if key
                    in {
                        "accuracy",
                        "accuracy_std",
                        "precision",
                        "precision_std",
                        "recall",
                        "recall_std",
                        "f1",
                        "f1_std",
                        "f1_weighted",
                        "f1_weighted_std",
                        "macro_f1",
                        "macro_f1_std",
                        "candidate_training_seconds",
                        "training_seconds",
                    }
                },
                "model_path": candidate_path,
            }
        )

    run_results_dir = results_dir / "runs" / run_id
    run_results_dir.mkdir(parents=True, exist_ok=True)
    save_experiment_confusion_matrices(run_results_dir, summaries)
    comparison = pd.DataFrame([
        {
            key: value
            for key, value in summary.items()
            if key not in {"fold_scores", "labels", "confusion_matrix", "parameters"}
        }
        for summary in summaries
    ])
    comparison_path = run_results_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    fold_rows = []
    for summary in summaries:
        for fold_score in summary["fold_scores"]:
            fold_rows.append({
                "experiment": summary["experiment"],
                "feature": summary["feature"],
                "fusion_method": summary["fusion_method"],
                "kernel": summary["kernel"],
                "parameters_json": summary["parameters_json"],
                **fold_score,
            })
    pd.DataFrame(fold_rows).to_csv(
        run_results_dir / "fold_scores.csv",
        index=False,
    )

    score_column = "macro_f1" if "macro_f1" in comparison else "f1"
    valid = comparison.dropna(subset=[score_column])
    if valid.empty:
        raise ValueError("Tidak ada eksperimen dengan hasil evaluasi yang valid.")
    best = valid.loc[valid[score_column].idxmax()]
    best_summary = next(
        summary
        for summary in summaries
        if summary["experiment"] == best["experiment"]
    )
    save_confusion_matrix(run_results_dir, best_summary)
    best_feature = str(best["feature"])
    best_kernel = str(best["kernel"])
    model_output.parent.mkdir(parents=True, exist_ok=True)
    best_candidate_path = Path(best["candidate_model_path"])
    shutil.copyfile(best_candidate_path, model_output)
    artifact = joblib.load(best_candidate_path)

    metadata = {
        "run_id": run_id,
        "best_experiment": artifact["experiment"],
        "best_feature": best_feature,
        "best_kernel": best_kernel,
        "candidate_model_path": str(best_candidate_path),
        "latest_best_candidate_path": str(model_output),
        "active_model_unchanged": True,
        "comparison_path": str(comparison_path),
    }
    (run_results_dir / "best_model.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    for result_file in run_results_dir.iterdir():
        if result_file.is_file():
            shutil.copy2(result_file, results_dir / result_file.name)

    registry_path = Path(
        registry_path
        or (candidate_root.parent / "experiment_registry.sqlite3")
    )
    registry = ModelRegistry(registry_path)
    registry.record_run(
        run_id=run_id,
        dataset_path=dataset_path or features_path.parent,
        features_path=features_path,
        results_path=comparison_path,
        candidates=candidate_records,
        started_at=started_at,
    )

    print(comparison.round(4).to_string(index=False))
    print(f"\nModel terbaik: {artifact['experiment']}")
    print(f"Kandidat terbaik disimpan ke: {best_candidate_path}")
    print("Model aktif tidak berubah; aktivasi harus dilakukan operator.")
    return artifact, comparison


def parse_args():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=Path,
        default=root / "outputs" / "features.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=(
            root
            / "genre-app"
            / "models"
            / "candidates"
            / "latest_best_candidate.joblib"
        ),
        help="Lokasi alias kandidat terbaik; tidak boleh menunjuk ke model aktif.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=root / "genre-app" / "models" / "candidates",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=root / "genre-app" / "models" / "experiment_registry.sqlite3",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=root / "dataset" / "genres_original",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=ALL_FEATURE_SETS,
        default=None,
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=KERNELS,
        default=None,
    )
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--coef0", type=float, default=0.0)
    parser.add_argument(
        "--results",
        type=Path,
        default=root / "results" / "evaluation",
    )
    parser.add_argument(
        "--confusion-only",
        action="store_true",
        help="Hitung ulang confusion matrix out-of-fold untuk model terbaik tersimpan.",
    )
    parser.add_argument(
        "--confusion-all",
        action="store_true",
        help="Hitung ulang confusion matrix out-of-fold untuk semua eksperimen.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.confusion_only:
        evaluate_best_confusion(arguments.features, arguments.results)
    elif arguments.confusion_all:
        evaluate_all_confusions(arguments.features, arguments.results)
    else:
        parameters = {
            "gamma": arguments.gamma,
            "degree": arguments.degree,
            "coef0": arguments.coef0,
        }
        if arguments.C is not None:
            parameters["C"] = arguments.C
        run_training(
            arguments.features,
            arguments.model,
            arguments.results,
            candidate_dir=arguments.candidate_dir,
            registry_path=arguments.registry,
            dataset_path=arguments.dataset,
            feature_sets=arguments.feature_sets,
            kernels=arguments.kernels,
            parameters=parameters,
        )
