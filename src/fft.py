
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
        frames.append(samples[start:start + FRAME_LENGTH])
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
    return [
        frame[i] * window[i]
        for i in range(len(frame))
    ]


def fft(samples):
    n = len(samples)

    # Radix-2 FFT membutuhkan jumlah sampel pangkat dua
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Jumlah sampel harus berupa pangkat dua!")

    # Ubah sampel menjadi bilangan kompleks
    result = [complex(sample, 0) for sample in samples]

    # Bit reversal
    j = 0

    for i in range(1, n):
        bit = n >> 1

        while j & bit:
            j ^= bit
            bit >>= 1

        j ^= bit

        if i < j:
            result[i], result[j] = result[j], result[i]

    # Proses butterfly
    size = 2

    while size <= n:
        half_size = size // 2

        angle = -2 * math.pi / size
        w_step = complex(math.cos(angle), math.sin(angle))

        for start in range(0, n, size):
            w = complex(1, 0)

            for k in range(half_size):
                even = result[start + k]
                odd = result[start + k + half_size] * w

                result[start + k] = even + odd
                result[start + k + half_size] = even - odd

                w *= w_step

        size *= 2

    return result


def calculate_magnitude(fft_result):
    magnitudes = []

    # Untuk sinyal real, cukup gunakan setengah spektrum
    for value in fft_result[:len(fft_result) // 2 + 1]:
        magnitude = math.sqrt(
            value.real ** 2 + value.imag ** 2
        )
        magnitudes.append(magnitude)

    return magnitudes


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

    # 6. Windowing
    window = hann_window(FRAME_LENGTH)
    windowed_frame = apply_window(frames[0], window)

    # 7. FFT
    fft_result = fft(windowed_frame)

    # 8. Menghitung magnitudo
    magnitudes = calculate_magnitude(fft_result)

    print("HASIL FFT")
    print("------------------------------")
    print("Nama file          :", audio_path.name)
    print("Jumlah sampel      :", len(windowed_frame))
    print("Jumlah hasil FFT   :", len(fft_result))
    print("Jumlah magnitudo   :", len(magnitudes))

    print("\nCONTOH MAGNITUDO")
    print("------------------------------")

    for i in range(10):
        frequency = i * SAMPLE_RATE / FRAME_LENGTH

        print(
            f"Bin {i}: "
            f"Frekuensi = {frequency:.2f} Hz, "
            f"Magnitudo = {magnitudes[i]:.6f}"
        )

    # Mencari bin dengan magnitudo terbesar, selain DC
    dominant_bin = max(
        range(1, len(magnitudes)),
        key=lambda i: magnitudes[i]
    )

    dominant_frequency = (
        dominant_bin * SAMPLE_RATE / FRAME_LENGTH
    )

    print("\nFREKUENSI DOMINAN")
    print("------------------------------")
    print("Bin              :", dominant_bin)
    print("Frekuensi        :", round(dominant_frequency, 2), "Hz")
    print("Magnitudo        :", round(magnitudes[dominant_bin], 6))


if __name__ == "__main__":
    main()
