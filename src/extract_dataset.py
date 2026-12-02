
import wave
import csv
from pathlib import Path

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio
from feature_fusion import extract_combined_features


# Lokasi dataset dan hasil penyimpanan
DATASET_PATH = Path("dataset/genres_original")
OUTPUT_PATH = Path("outputs/features.csv")
ERROR_PATH = Path("outputs/skipped_files.csv")

# None = seluruh dataset
# Angka tertentu = membatasi jumlah file baru yang diproses pada satu kali jalan
MAX_FILES = None


def create_headers():
    headers = ["file_id", "genre", "segment"]

    headers += [f"mfcc_{i:02d}" for i in range(1, 41)]
    headers += [f"chroma_{i:02d}" for i in range(1, 25)]

    return headers


def get_completed_files():
    """Membaca file_id yang sudah tersimpan di CSV."""
    completed = set()

    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
        with open(OUTPUT_PATH, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if "file_id" not in (reader.fieldnames or []):
                raise ValueError("Format features.csv tidak sesuai.")

            for row in reader:
                completed.add(row["file_id"])

    return completed


def log_error(file_id, genre, error):
    """Mencatat file yang gagal diproses."""
    file_exists = ERROR_PATH.exists() and ERROR_PATH.stat().st_size > 0

    with open(ERROR_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["file_id", "genre", "error"])

        writer.writerow([file_id, genre, str(error)])


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    headers = create_headers()

    # Cari file yang sudah selesai diproses
    completed_files = get_completed_files()

    print("JUMLAH FILE YANG SUDAH ADA:", len(completed_files))
    print("Memulai atau melanjutkan ekstraksi...\n")

    # Tambahkan data, jangan menghapus CSV lama
    file_exists = OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0

    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        if not file_exists:
            writer.writerow(headers)

        processed_files = 0
        processed_segments = 0
        skipped_files = 0

        genre_folders = sorted(
            folder for folder in DATASET_PATH.iterdir()
            if folder.is_dir()
        )

        stop_processing = False

        for genre_folder in genre_folders:
            genre = genre_folder.name
            audio_files = sorted(genre_folder.glob("*.wav"))

            for audio_path in audio_files:

                file_id = audio_path.stem

                # Lewati file yang sudah selesai
                if file_id in completed_files:
                    continue

                if MAX_FILES is not None and processed_files >= MAX_FILES:
                    stop_processing = True
                    break

                print(f"\nMemproses: {audio_path.name}")

                try:
                    # Membaca audio
                    audio = read_audio(str(audio_path))
                    samples = audio["samples"][0]

                    # Normalisasi
                    normalized = normalize_audio(samples)

                    # Segmentasi
                    segments = segment_audio(normalized)

                    if not segments:
                        raise ValueError("Tidak ada segmen audio.")

                    # Tampung hasil fitur sementara
                    file_rows = []

                    for segment_index, segment in enumerate(segments, start=1):
                        _, _, combined_vector = (
                            extract_combined_features(segment)
                        )

                        if len(combined_vector) != 64:
                            raise ValueError(
                                "Jumlah fitur tidak sama dengan 64."
                            )

                        row = [
                            file_id,
                            genre,
                            segment_index
                        ] + combined_vector

                        file_rows.append(row)

                    # Simpan setelah semua segmen berhasil
                    writer.writerows(file_rows)
                    csv_file.flush()

                    completed_files.add(file_id)
                    processed_files += 1
                    processed_segments += len(file_rows)

                    print("Jumlah segmen:", len(file_rows))
                    print("Status: berhasil")

                except (OSError, EOFError, ValueError, IndexError, wave.Error) as error:
                    print("Status: gagal")
                    print("Penyebab:", error)

                    log_error(file_id, genre, error)
                    skipped_files += 1

            if stop_processing:
                break

    print("\nHASIL EKSTRAKSI")
    print("------------------------------")
    print("File baru berhasil diproses:", processed_files)
    print("File dilewati              :", skipped_files)
    print("Segmen baru                 :", processed_segments)
    print("Jumlah fitur per segmen     : 64")
    print("Total file tersimpan        :", len(completed_files))
    print("Lokasi CSV                  :", OUTPUT_PATH)
    print("Catatan file gagal          :", ERROR_PATH)


if __name__ == "__main__":
    main()
