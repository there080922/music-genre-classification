
from pathlib import Path
from inspect_audio import read_audio
from normalization import normalize_audio

SAMPLE_RATE = 22050
SEGMENT_DURATION = 3
SAMPLES_PER_SEGMENT = SAMPLE_RATE * SEGMENT_DURATION


def segment_audio(samples):
    segments = []

    total_segments = len(samples) // SAMPLES_PER_SEGMENT

    for i in range(total_segments):
        start = i * SAMPLES_PER_SEGMENT
        end = start + SAMPLES_PER_SEGMENT

        segment = samples[start:end]
        segments.append(segment)

    return segments


def main():
    dataset_path = Path("dataset/genres_original")
    audio_files = sorted(dataset_path.glob("*/*.wav"))

    if not audio_files:
        print("File WAV tidak ditemukan!")
        return

    audio_path = audio_files[0]

    # 1. Membaca audio
    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # 2. Memeriksa sample rate
    if audio["sample_rate"] != SAMPLE_RATE:
        print("Sample rate tidak sesuai!")
        return

    # 3. Normalisasi seluruh audio
    normalized_samples = normalize_audio(samples)

    # 4. Segmentasi audio
    segments = segment_audio(normalized_samples)

    # 5. Menampilkan hasil
    print("HASIL PREPROCESSING AUDIO")
    print("------------------------------")
    print("Nama file          :", audio_path.name)
    print("Genre              :", audio_path.parent.name)
    print("Sample rate        :", SAMPLE_RATE, "Hz")
    print("Durasi audio       :", round(len(samples) / SAMPLE_RATE, 2), "detik")
    print("Jumlah segmen      :", len(segments))

    print("\nDETAIL SEGMEN")
    print("------------------------------")

    for i, segment in enumerate(segments):
        print(
            f"Segmen {i + 1}: "
            f"{len(segment)} sampel, "
            f"{len(segment) / SAMPLE_RATE:.2f} detik"
        )

    print("\nCONTOH SAMPEL SEGMEN PERTAMA")
    print("------------------------------")
    print(segments[0][:10])


if __name__ == "__main__":
    main()
