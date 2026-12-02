
import csv
import random
from collections import defaultdict

# Lokasi file hasil ekstraksi
INPUT_PATH = "outputs/features.csv"

# Jumlah fold
N_SPLITS = 5

# Agar pembagian bisa diulang dengan hasil yang sama
RANDOM_SEED = 42


def create_group_folds(rows):
    # Mengelompokkan file berdasarkan genre
    genre_groups = defaultdict(set)

    for row in rows:
        genre = row["genre"]
        file_id = row["file_id"]

        genre_groups[genre].add(file_id)

    # Menyimpan fold untuk setiap file audio
    file_folds = {}

    random.seed(RANDOM_SEED)

    for genre, file_ids in genre_groups.items():

        file_ids = sorted(file_ids)
        random.shuffle(file_ids)

        for index, file_id in enumerate(file_ids):
            fold_number = index % N_SPLITS
            file_folds[file_id] = fold_number

    return file_folds


def main():
    # Membaca CSV hasil ekstraksi
    with open(INPUT_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        print("Dataset masih kosong.")
        return

    # Membuat pembagian fold berdasarkan file_id
    file_folds = create_group_folds(rows)

    # Menambahkan nomor fold pada setiap baris
    output_path = "outputs/features_with_folds.csv"

    headers = list(rows[0].keys()) + ["fold"]

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()

        for row in rows:
            row["fold"] = file_folds[row["file_id"]]
            writer.writerow(row)

    # Menampilkan ringkasan
    print("\nHASIL PEMBAGIAN DATASET")
    print("------------------------------")
    print("Jumlah data       :", len(rows))
    print("Jumlah file audio :", len(file_folds))
    print("Jumlah fold       :", N_SPLITS)

    print("\nDISTRIBUSI DATA PER FOLD")

    for fold_number in range(N_SPLITS):
        fold_rows = [
            row for row in rows
            if int(row["fold"]) == fold_number
        ]

        unique_files = {
            row["file_id"] for row in fold_rows
        }

        print(
            f"Fold {fold_number + 1}: "
            f"{len(fold_rows)} segmen, "
            f"{len(unique_files)} file audio"
        )

    print("\nFile hasil pembagian:", output_path)


if __name__ == "__main__":
    main()
