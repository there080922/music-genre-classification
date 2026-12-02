
import csv
from pathlib import Path

from standardization import (
    fit_standardizer,
    transform_standardizer
)


# Lokasi dataset yang sudah memiliki nomor fold
INPUT_PATH = Path("outputs/features_with_folds.csv")

# Lokasi penyimpanan hasil cross validation
OUTPUT_DIR = Path("outputs/cross_validation")

# Jumlah fold
N_SPLITS = 5

# Kolom yang bukan merupakan fitur
METADATA_COLUMNS = [
    "file_id",
    "genre",
    "segment",
    "fold"
]


def read_dataset():
    """Membaca dataset hasil pembagian fold."""

    with open(INPUT_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset masih kosong.")

    # Mengambil nama kolom fitur
    feature_columns = [
        column for column in rows[0].keys()
        if column not in METADATA_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("Kolom fitur tidak ditemukan.")

    return rows, feature_columns


def convert_features(rows, feature_columns):
    """Mengubah nilai fitur dari string menjadi float."""

    features = []

    for row in rows:
        feature_row = [
            float(row[column])
            for column in feature_columns
        ]

        features.append(feature_row)

    return features


def save_dataset(rows, standardized_features, feature_columns, output_path):
    """Menyimpan data beserta fitur yang sudah distandardisasi."""

    headers = METADATA_COLUMNS + feature_columns

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()

        for row, features in zip(rows, standardized_features):
            output_row = {
                "file_id": row["file_id"],
                "genre": row["genre"],
                "segment": row["segment"],
                "fold": row["fold"]
            }

            for index, column in enumerate(feature_columns):
                output_row[column] = features[index]

            writer.writerow(output_row)


def main():
    rows, feature_columns = read_dataset()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("PROSES 5-FOLD CROSS VALIDATION")
    print("--------------------------------")

    print("Jumlah seluruh data :", len(rows))
    print("Jumlah fitur        :", len(feature_columns))
    print("Jumlah fold         :", N_SPLITS)

    for fold_number in range(N_SPLITS):

        # Memisahkan data latih dan data uji
        test_rows = [
            row for row in rows
            if int(row["fold"]) == fold_number
        ]

        train_rows = [
            row for row in rows
            if int(row["fold"]) != fold_number
        ]

        # Memeriksa agar file audio tidak tercampur
        train_files = {
            row["file_id"] for row in train_rows
        }

        test_files = {
            row["file_id"] for row in test_rows
        }

        overlap = train_files.intersection(test_files)

        if overlap:
            raise ValueError(
                "Terdapat file audio yang masuk ke data latih dan uji."
            )

        # Mengubah fitur menjadi angka
        train_features = convert_features(
            train_rows, feature_columns
        )

        test_features = convert_features(
            test_rows, feature_columns
        )

        # Menghitung mean dan standar deviasi dari data latih
        means, stds = fit_standardizer(train_features)

        # Menerapkan standardisasi ke data latih dan data uji
        scaled_train = transform_standardizer(
            train_features, means, stds
        )

        scaled_test = transform_standardizer(
            test_features, means, stds
        )

        # Menyimpan hasil setiap fold
        train_path = OUTPUT_DIR / f"fold_{fold_number + 1}_train.csv"
        test_path = OUTPUT_DIR / f"fold_{fold_number + 1}_test.csv"

        save_dataset(
            train_rows,
            scaled_train,
            feature_columns,
            train_path
        )

        save_dataset(
            test_rows,
            scaled_test,
            feature_columns,
            test_path
        )

        print(f"\nFold {fold_number + 1}")
        print("Data latih :", len(train_rows), "segmen")
        print("Data uji   :", len(test_rows), "segmen")
        print("File latih :", len(train_files))
        print("File uji   :", len(test_files))
        print("Irisan file:", len(overlap))
        print("Status     : berhasil")

    print("\nSELURUH PROSES SELESAI")
    print("Lokasi hasil:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
