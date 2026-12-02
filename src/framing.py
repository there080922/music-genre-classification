
from pathlib import Path
from inspect_audio import read_audio
from normalization import normalize_audio

SAMPLE_RATE = 22050
SEGMENT_DURATION = 3

FRAME_LENGTH = 2048
HOP_LENGTH = 512


def segment_audio(samples):
    samples_per_segment = SAMPLE_RATE * SEGMENT_DURATION
    segments = []

    total_segments = len(samples) // samples_per_segment

    for i in range(total_segments):
        start = i * samples_per_segment
        end = start + samples_per_segment
        segments.append(samples[start:end])

    return segments


def framing(samples):
    frames = []

    start = 0

    while start + FRAME_LENGTH <= len(samples):
        end = start + FRAME_LENGTH

        frame = samples[start:end]
        frames.append(frame)

        start += HOP_LENGTH

    return frames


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

    # 2. Normalisasi audio
    normalized_samples = normalize_audio(samples)

    # 3. Membagi audio menjadi segmen 3 detik
    segments = segment_audio(normalized_samples)

    if not segments:
        print("Tidak ada segmen audio!")
        return

    # 4. Mengambil segmen pertama
    first_segment = segments[0]

    # 5. Melakukan framing
    frames = framing(first_segment)

    # 6. Menampilkan hasil
    print("HASIL FRAMING")
    print("------------------------------")
    print("Nama file       :", audio_path.name)
    print("Segmen          : 1")
    print("Jumlah sampel   :", len(first_segment))
    print("Frame length    :", FRAME_LENGTH)
    print("Hop length      :", HOP_LENGTH)
    print("Jumlah frame    :", len(frames))

    print("\nDETAIL FRAME")
    print("------------------------------")

    for i, frame in enumerate(frames[:5]):
        print(f"Frame {i + 1}: {len(frame)} sampel")

    print("\nCONTOH 10 SAMPEL FRAME PERTAMA")
    print("------------------------------")
    print(frames[0][:10])


if __name__ == "__main__":
    main()
