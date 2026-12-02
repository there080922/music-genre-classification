
import math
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
        frames.append(samples[start:end])
        start += HOP_LENGTH

    return frames


def hann_window(frame_length):
    window = []

    for n in range(frame_length):
        value = 0.5 * (
            1 - math.cos((2 * math.pi * n) / (frame_length - 1))
        )
        window.append(value)

    return window


def apply_window(frame, window):
    windowed_frame = []

    for i in range(len(frame)):
        result = frame[i] * window[i]
        windowed_frame.append(result)

    return windowed_frame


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

    # 2. Normalisasi
    normalized_samples = normalize_audio(samples)

    # 3. Segmentasi
    segments = segment_audio(normalized_samples)

    # 4. Mengambil segmen pertama
    first_segment = segments[0]

    # 5. Framing
    frames = framing(first_segment)

    # 6. Membuat Hann Window
    window = hann_window(FRAME_LENGTH)

    # 7. Menerapkan windowing pada frame pertama
    first_frame = frames[0]
    windowed_frame = apply_window(first_frame, window)

    print("HASIL WINDOWING")
    print("------------------------------")
    print("Nama file          :", audio_path.name)
    print("Jumlah frame       :", len(frames))
    print("Sampel per frame   :", len(first_frame))
    print("Jumlah nilai window:", len(window))

    print("\nCONTOH PERBANDINGAN")
    print("------------------------------")

    for i in range(10):
        print(
            f"Sampel {i + 1}: "
            f"Asli = {first_frame[i]:.6f}, "
            f"Window = {window[i]:.6f}, "
            f"Hasil = {windowed_frame[i]:.6f}"
        )


if __name__ == "__main__":
    main()
