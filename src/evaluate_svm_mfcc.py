
import pandas as pd
import os

from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Membaca dataset
df = pd.read_csv("outputs/features_with_folds.csv")

# Memilih fitur MFCC
mfcc_columns = [f"mfcc_{i:02d}" for i in range(1, 41)]

X = df[mfcc_columns]
y = df["genre"]
groups = df["file_id"]
folds = df["fold"]

# Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# Parameter tuning
param_grid = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10, 100]
    },
    {
        "svm__kernel": ["poly"],
        "svm__C": [0.1, 1, 10],
        "svm__degree": [2, 3, 4],
        "svm__gamma": ["scale", "auto"],
        "svm__coef0": [0, 1]
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1]
    }
]

inner_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

os.makedirs("outputs/evaluation_mfcc", exist_ok=True)

all_reports = []
all_matrices = []

# Evaluasi setiap outer fold
for fold in sorted(folds.unique()):

    print(f"\nEvaluasi Fold {fold + 1}")

    train_idx = folds != fold
    test_idx = folds == fold

    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    groups_train = groups.loc[train_idx]

    # Mencari parameter terbaik
    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    # Prediksi data test
    predictions = search.best_estimator_.predict(X_test)

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df["fold"] = fold + 1
    report_df.to_csv(
        f"outputs/evaluation_mfcc/report_fold_{fold + 1}.csv"
    )

    all_reports.append(report_df)

    # Confusion matrix
    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_df.to_csv(
        f"outputs/evaluation_mfcc/confusion_fold_{fold + 1}.csv"
    )

    print("Parameter terbaik:", search.best_params_)
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

print("\nEvaluasi selesai.")
print("Hasil tersimpan di outputs/evaluation_mfcc/")
