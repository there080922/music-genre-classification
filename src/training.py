import argparse
import json
from pathlib import Path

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


FEATURE_SETS = ("mfcc", "chroma", "fusion")
KERNELS = ("linear", "rbf", "poly")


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


def build_model(kernel):
    if kernel == "linear":
        return SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    if kernel == "rbf":
        return SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    return SVC(
        kernel="poly",
        C=1.0,
        degree=3,
        gamma="scale",
        coef0=0.0,
        probability=True,
        random_state=42,
    )


def evaluate_experiment(data, feature_set, kernel, folds):
    feature_columns = get_feature_columns(data, feature_set)
    X = data[feature_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values
    groups = data["file_id"].astype(str).values

    fold_scores = []
    all_targets = []
    all_predictions = []
    for train_index, test_index in folds.split(X, y, groups):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_index])
        X_test = scaler.transform(X[test_index])

        model = build_model(kernel)
        model.fit(X_train, y[train_index])
        predictions = model.predict(X_test)
        all_targets.extend(y[test_index])
        all_predictions.extend(predictions)

        fold_scores.append({
            "accuracy": accuracy_score(y[test_index], predictions),
            "precision": precision_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
            "recall": recall_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
            "f1": f1_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
        })

    summary = {
        key: float(np.mean([score[key] for score in fold_scores]))
        for key in ("accuracy", "precision", "recall", "f1")
    }
    summary["experiment"] = f"{feature_set}_{kernel}"
    summary["feature"] = feature_set
    summary["kernel"] = kernel
    summary["fold_scores"] = fold_scores
    summary["labels"] = sorted(np.unique(y).tolist())
    summary["confusion_matrix"] = confusion_matrix(
        all_targets,
        all_predictions,
        labels=summary["labels"],
    ).tolist()
    return summary


def evaluate_late_fusion(data, folds):
    mfcc_columns = get_feature_columns(data, "mfcc")
    chroma_columns = get_feature_columns(data, "chroma")
    X_mfcc = data[mfcc_columns].apply(pd.to_numeric, errors="raise").values
    X_chroma = data[chroma_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values
    groups = data["file_id"].astype(str).values

    scores = []
    all_targets = []
    all_predictions = []
    for train_index, test_index in folds.split(X_mfcc, y, groups):
        scaler_mfcc = StandardScaler()
        scaler_chroma = StandardScaler()
        X_mfcc_train = scaler_mfcc.fit_transform(X_mfcc[train_index])
        X_mfcc_test = scaler_mfcc.transform(X_mfcc[test_index])
        X_chroma_train = scaler_chroma.fit_transform(X_chroma[train_index])
        X_chroma_test = scaler_chroma.transform(X_chroma[test_index])

        model_mfcc = build_model("rbf")
        model_chroma = build_model("rbf")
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

        scores.append({
            "accuracy": accuracy_score(y[test_index], predictions),
            "precision": precision_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
            "recall": recall_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
            "f1": f1_score(
                y[test_index], predictions, average="macro", zero_division=0
            ),
        })

    summary = {
        key: float(np.mean([score[key] for score in scores]))
        for key in ("accuracy", "precision", "recall", "f1")
    }
    summary.update({
        "experiment": "late_fusion_rbf",
        "feature": "late_fusion",
        "kernel": "rbf",
        "fold_scores": scores,
        "labels": sorted(np.unique(y).tolist()),
        "confusion_matrix": confusion_matrix(
            all_targets,
            all_predictions,
            labels=sorted(np.unique(y).tolist()),
        ).tolist(),
    })
    return summary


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


def evaluate_best_confusion(features_path, results_dir):
    data = pd.read_csv(features_path)
    comparison_path = results_dir / "model_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    valid = comparison.dropna(subset=["f1"])
    if valid.empty:
        raise ValueError("Hasil evaluasi belum berisi model yang dapat dibandingkan.")

    best = valid.loc[valid["f1"].idxmax()]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Menghitung confusion matrix untuk {best['experiment']}...")
    if best["feature"] == "late_fusion":
        summary = evaluate_late_fusion(data, folds)
    else:
        summary = evaluate_experiment(
            data,
            str(best["feature"]),
            str(best["kernel"]),
            folds,
        )

    output_path = save_confusion_matrix(results_dir, summary)
    print(pd.DataFrame(
        summary["confusion_matrix"],
        index=summary["labels"],
        columns=summary["labels"],
    ).to_string())
    print(f"Confusion matrix disimpan ke: {output_path}")
    return output_path


def train_full_model(data, feature_set, kernel):
    feature_columns = get_feature_columns(data, feature_set)
    X = data[feature_columns].apply(pd.to_numeric, errors="raise").values
    y = data["genre"].astype(str).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = build_model(kernel)
    model.fit(X_scaled, y)

    return {
        "type": "early",
        "feature": feature_set,
        "scaler": scaler,
        "model": model,
        "classes": [str(value) for value in model.classes_],
        "kernel": kernel,
        "parameters": model.get_params(),
    }


def train_late_fusion(data):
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

    model_mfcc = build_model("rbf")
    model_chroma = build_model("rbf")
    model_mfcc.fit(X_mfcc, y)
    model_chroma.fit(X_chroma, y)

    return {
        "type": "late",
        "scaler_mfcc": scaler_mfcc,
        "model_mfcc": model_mfcc,
        "scaler_chroma": scaler_chroma,
        "model_chroma": model_chroma,
        "classes": [str(value) for value in model_mfcc.classes_],
    }


def run_training(features_path, model_output, results_dir):
    data = pd.read_csv(features_path)
    required = {"file_id", "genre"}
    if not required.issubset(data.columns):
        raise ValueError("CSV harus memiliki kolom file_id dan genre.")

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    summaries = []

    for feature_set in FEATURE_SETS:
        for kernel in KERNELS:
            print(f"Melatih eksperimen: {feature_set} + {kernel}")
            summaries.append(
                evaluate_experiment(data, feature_set, kernel, folds)
            )

    print("Melatih eksperimen late fusion")
    summaries.append(evaluate_late_fusion(data, folds))

    results_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame([
        {
            key: value
            for key, value in summary.items()
            if key not in {"fold_scores", "labels", "confusion_matrix"}
        }
        for summary in summaries
    ])
    comparison_path = results_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    valid = comparison.dropna(subset=["f1"])
    best = valid.loc[valid["f1"].idxmax()]
    best_summary = next(
        summary
        for summary in summaries
        if summary["experiment"] == best["experiment"]
    )
    save_confusion_matrix(results_dir, best_summary)
    best_feature = str(best["feature"])
    best_kernel = str(best["kernel"])

    if best_feature == "late_fusion":
        artifact = train_late_fusion(data)
    else:
        artifact = train_full_model(data, best_feature, best_kernel)

    artifact["experiment"] = str(best["experiment"])
    artifact["evaluation"] = best.to_dict()

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_output)

    metadata = {
        "best_experiment": artifact["experiment"],
        "best_feature": best_feature,
        "best_kernel": best_kernel,
        "model_path": str(model_output),
        "comparison_path": str(comparison_path),
    }
    (results_dir / "best_model.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(comparison.round(4).to_string(index=False))
    print(f"\nModel terbaik: {artifact['experiment']}")
    print(f"Model disimpan ke: {model_output}")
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
        default=root / "genre-app" / "models" / "genre_model.joblib",
    )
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
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.confusion_only:
        evaluate_best_confusion(arguments.features, arguments.results)
    else:
        run_training(arguments.features, arguments.model, arguments.results)
