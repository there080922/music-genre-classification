import csv
from pathlib import Path

from feature_extraction import (
    load_audio,
    normalize_audio,
    split_segments,
    extract_features,
)


ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "dataset"
DATASET_PATH = (
    DATASET_ROOT / "genres_original"
    if (DATASET_ROOT / "genres_original").exists()
    else DATASET_ROOT
)
OUTPUT_PATH = ROOT / "outputs" / "features.csv"
ERROR_PATH = ROOT / "outputs" / "skipped_files.csv"
MAX_FILES = None


def create_headers():
    headers = ["file_id", "genre", "segment"]
    headers += [f"mfcc_{index:02d}" for index in range(1, 41)]
    headers += [f"chroma_{index:02d}" for index in range(1, 25)]
    return headers


def get_completed_files():
    if not OUTPUT_PATH.exists():
        return set()
    with open(OUTPUT_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if "file_id" not in (reader.fieldnames or []):
            raise ValueError("Format features.csv tidak sesuai.")
        return {row["file_id"] for row in reader}


def log_error(file_id, genre, error):
    file_exists = ERROR_PATH.exists() and ERROR_PATH.stat().st_size > 0
    with open(ERROR_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["file_id", "genre", "error"])
        writer.writerow([file_id, genre, str(error)])


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}\n"
            "Unduh GTZAN ke dataset/genres_original."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    completed = get_completed_files()
    file_exists = OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0

    print("JUMLAH FILE YANG SUDAH ADA:", len(completed))
    processed_files = 0
    processed_segments = 0
    skipped_files = 0

    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(create_headers())

        for genre_folder in sorted(
            folder for folder in DATASET_PATH.iterdir() if folder.is_dir()
        ):
            genre = genre_folder.name
            for audio_path in sorted(genre_folder.glob("*.[wW][aA][vV]")):
                file_id = audio_path.stem
                if file_id in completed:
                    continue
                if MAX_FILES is not None and processed_files >= MAX_FILES:
                    break

                print(f"\nMemproses: {audio_path.name}")
                try:
                    audio = normalize_audio(load_audio(audio_path))
                    segments = split_segments(audio)
                    if not segments:
                        raise ValueError("Tidak ada segmen 3 detik.")

                    rows = []
                    for segment_index, segment in enumerate(segments, start=1):
                        mfcc, chroma, fusion = extract_features(segment)
                        rows.append(
                            [file_id, genre, segment_index]
                            + fusion.tolist()
                        )

                    writer.writerows(rows)
                    csv_file.flush()
                    completed.add(file_id)
                    processed_files += 1
                    processed_segments += len(rows)
                    print("Jumlah segmen:", len(rows))
                    print("Status: berhasil")
                except Exception as error:
                    print("Status: gagal")
                    print("Penyebab:", error)
                    log_error(file_id, genre, error)
                    skipped_files += 1

    print("\nHASIL EKSTRAKSI")
    print("File baru berhasil diproses:", processed_files)
    print("File dilewati:", skipped_files)
    print("Segmen baru:", processed_segments)
    print("Lokasi CSV:", OUTPUT_PATH)
    print("Catatan file gagal:", ERROR_PATH)


if __name__ == "__main__":
    main()
