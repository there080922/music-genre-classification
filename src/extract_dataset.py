import argparse
import csv
import json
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


def create_headers():
    headers = ["file_id", "genre", "segment"]
    headers += [f"mfcc_{index:02d}" for index in range(1, 41)]
    headers += [f"chroma_{index:02d}" for index in range(1, 25)]
    return headers


def get_completed_files(output_path=OUTPUT_PATH):
    output_path = Path(output_path)
    if not output_path.exists():
        return set()
    with open(output_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if "file_id" not in (reader.fieldnames or []):
            raise ValueError(f"Format {output_path.name} tidak sesuai.")
        return {row["file_id"] for row in reader}


def log_error(file_id, genre, error, error_path=ERROR_PATH):
    error_path = Path(error_path)
    file_exists = error_path.exists() and error_path.stat().st_size > 0
    with open(error_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["file_id", "genre", "error"])
        writer.writerow([file_id, genre, str(error)])


def extract_dataset(
    dataset_path=DATASET_PATH,
    output_path=OUTPUT_PATH,
    error_path=ERROR_PATH,
    force=False,
):
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    error_path = Path(error_path)
    report_path = output_path.parent / "preprocessing_report.json"
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}\n"
            "Unduh GTZAN ke dataset/genres_original."
        )

    if force:
        for generated_path in (output_path, error_path, report_path):
            if generated_path.exists():
                generated_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path.parent.mkdir(parents=True, exist_ok=True)
    completed = get_completed_files(output_path)
    file_exists = output_path.exists() and output_path.stat().st_size > 0

    print("JUMLAH FILE YANG SUDAH ADA:", len(completed))
    dataset_files = []
    for genre_folder in sorted(
        folder for folder in dataset_path.iterdir() if folder.is_dir()
    ):
        dataset_files.extend(
            (genre_folder, audio_path)
            for audio_path in sorted(genre_folder.glob("*.[wW][aA][vV]"))
        )

    processed_files = 0
    processed_segments = 0
    skipped_files = 0

    with open(output_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(create_headers())

        for genre_folder, audio_path in dataset_files:
            genre = genre_folder.name
            file_id = audio_path.stem
            if file_id in completed:
                continue

            print(f"\nMemproses: {audio_path.name}", flush=True)
            try:
                audio = normalize_audio(load_audio(audio_path))
                segments = split_segments(audio)
                if not segments:
                    raise ValueError("Tidak ada segmen 3 detik.")

                rows = []
                for segment_index, segment in enumerate(segments, start=1):
                    _, _, fusion = extract_features(segment)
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
                log_error(file_id, genre, error, error_path)
                skipped_files += 1

    report = {
        "dataset_path": str(dataset_path.resolve()),
        "output_path": str(output_path.resolve()),
        "total_audio_files": len(dataset_files),
        "processed_files": processed_files,
        "skipped_files": skipped_files,
        "segments_generated": processed_segments,
        "status": "completed_with_errors" if skipped_files else "completed",
    }
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nHASIL EKSTRAKSI")
    print("Total file WAV:", len(dataset_files))
    print("File baru berhasil diproses:", processed_files)
    print("File dilewati:", skipped_files)
    print("Segmen baru:", processed_segments)
    print("Lokasi CSV:", output_path)
    print("Catatan file gagal:", error_path)
    print("Ringkasan preprocessing:", report_path)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--errors", type=Path, default=ERROR_PATH)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Hapus fitur dan log gagal yang telah dibuat sebelum ekstraksi ulang.",
    )
    arguments = parser.parse_args()
    extract_dataset(
        arguments.dataset,
        arguments.output,
        arguments.errors,
        arguments.force,
    )


if __name__ == "__main__":
    main()
