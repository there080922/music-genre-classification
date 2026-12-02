
from pathlib import Path
from inspect_audio import read_audio


# Konfigurasi segmentasi
SAMPLE_RATE = 22050
SEGMENT_DURATION = 3

# Jumlah sampel dalam satu segmen
SAMPLES_PER_SEGMENT = SAMPLE_RATE * SEGMENT_DURATION


def segment_audio(audio_samples):
    """
    Membagi audio menjadi beberapa segmen berdurasi 3 detik.
    Sisa audio yang kurang dari 3 detik diabaikan.
    """

    segments = []

    total_samples = len(audio_samples)

    # Menghitung jumlah segmen lengkap
    total_segments = total_samples // SAMPLES_PER_SEGMENT

    for i in range(total_segments):
        start = i * SAMPLES_PER_SEGMENT
        end = start + SAMPLES_PER_SEGMENT

        segment = audio_samples[start:end]
        segments.append(segment)

    return segments


def main():
    dataset_path = Path("dataset/genres_original")

    # Mengambil satu file audio untuk percobaan
    audio_files = sorted(dataset_path.glob("*/*.wav"))

    if not audio_files:
        print("File WAV tidak ditemukan!")
        return

    audio_path = audio_files[0]

    print("FILE AUDIO")
    print("------------------------------")
    print("Nama file :", audio_path.name)
    print("Genre     :", audio_path.parent.name)

    # Membaca audio
    audio = read_audio(audio_path)

    # Mengambil channel pertama (mono)
    samples = audio["samples"][0]

    # Memastikan sample rate sesuai
    if audio["sample_rate"] != SAMPLE_RATE:
        print("Sample rate tidak sesuai!")
        print("Ditemukan:", audio["sample_rate"], "Hz")
        print("Diharapkan:", SAMPLE_RATE, "Hz")
        return

    # Melakukan segmentasi
    segments = segment_audio(samples)

    print("\nHASIL SEGMENTASI")
    print("------------------------------")
    print("Total sampel audio :", len(samples))
    print("Sampel per segmen  :", SAMPLES_PER_SEGMENT)
    print("Jumlah segmen      :", len(segments))

    for i, segment in enumerate(segments):
        print(
            f"Segmen {i + 1}: "
            f"{len(segment)} sampel, "
            f"{len(segment) / SAMPLE_RATE:.2f} detik"
        )


if __name__ == "__main__":
    main()
