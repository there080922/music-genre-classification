
import os
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

# 1. Membaca dataset
df = pd.read_csv("outputs/features_with_folds.csv")

# 2. Memilih fitur MFCC
mfcc_columns = [f"mfcc_{i:02d}" for i in range(1, 41)]

X = df[mfcc_columns]
y = df["genre"]
groups = df["file_id"]
folds = df["fold"]

# 3. Pipeline standardisasi dan SVM
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# 4. Kombinasi hyperparameter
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

# 5. Inner cross-validation
inner_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# 6. Menyiapkan folder hasil
os.makedirs("outputs/tuning_mfcc", exist_ok=True)

results = []

# 7. Outer cross-validation
for fold in sorted(folds.unique()):

    print(f"\nMemproses Outer Fold {fold + 1}...")

    train_idx = folds != fold
    test_idx = folds == fold

    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    groups_train = groups.loc[train_idx]

    # 8. Pencarian parameter terbaik
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    # 9. Evaluasi pada outer test
    best_model = grid_search.best_estimator_
    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("Parameter terbaik:", grid_search.best_params_)
    print(f"Inner Macro F1: {grid_search.best_score_:.4f}")
    print(f"Outer Accuracy: {accuracy:.4f}")
    print(f"Outer Macro F1: {macro_f1:.4f}")

    results.append({
        "fold": fold + 1,
        "best_params": str(grid_search.best_params_),
        "inner_macro_f1": grid_search.best_score_,
        "outer_accuracy": accuracy,
        "outer_macro_f1": macro_f1
    })

# 10. Menyimpan hasil
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/tuning_mfcc/results.csv",
    index=False
)

print("\n===== RINGKASAN HASIL TUNING MFCC =====")
print(results_df)

print("\nRata-rata Outer Accuracy:",
      results_df["outer_accuracy"].mean())

print("Rata-rata Outer Macro F1:",
      results_df["outer_macro_f1"].mean())

print("Standar Deviasi Outer Macro F1:",
      results_df["outer_macro_f1"].std())

print("\nHasil tersimpan di outputs/tuning_mfcc/results.csv")
