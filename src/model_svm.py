import pandas as pd

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Daftar kernel SVM
kernels = {
    "Linear": SVC(kernel="linear"),
    "Polynomial": SVC(kernel="poly", degree=3),
    "RBF": SVC(kernel="rbf")
}

# Menyimpan hasil evaluasi setiap fold
results = []

print("EVALUASI SVM MENGGUNAKAN 5-FOLD CROSS VALIDATION")
print("=" * 55)

for fold in range(1, 6):

    print(f"\nMemproses Fold {fold}...")

    # Membaca data train dan test
    train_data = pd.read_csv(
        f"outputs/cross_validation/fold_{fold}_train.csv"
    )

    test_data = pd.read_csv(
        f"outputs/cross_validation/fold_{fold}_test.csv"
    )

    # Memilih fitur MFCC
    mfcc_columns = [
        column for column in train_data.columns
        if column.startswith("mfcc_")
    ]

    X_train = train_data[mfcc_columns]
    y_train = train_data["genre"]

    X_test = test_data[mfcc_columns]
    y_test = test_data["genre"]

    # Melatih dan mengevaluasi setiap kernel
    for kernel_name, model_template in kernels.items():

        # Membuat model baru untuk setiap fold
        model = SVC(
            kernel=model_template.kernel,
            degree=model_template.degree
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # Menghitung metrik evaluasi
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        results.append({
            "fold": fold,
            "kernel": kernel_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print(
            f"  {kernel_name:<12} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Macro F1: {f1:.4f}"
        )


# Mengubah hasil menjadi DataFrame
results_df = pd.DataFrame(results)

# Menghitung rata-rata dan standar deviasi setiap kernel
summary = results_df.groupby("kernel").agg({
    "accuracy": ["mean", "std"],
    "precision": ["mean", "std"],
    "recall": ["mean", "std"],
    "f1_score": ["mean", "std"]
})

# Menyimpan hasil
output_path = "outputs/svm_mfcc_5fold_results.csv"
results_df.to_csv(output_path, index=False)

summary.to_csv("outputs/svm_mfcc_5fold_summary.csv")

print("\n" + "=" * 55)
print("RATA-RATA DAN STANDAR DEVIASI HASIL 5-FOLD")
print("=" * 55)

print(summary.round(4))

print("\nHasil evaluasi disimpan di:")
print(output_path)