
import math
from pathlib import Path

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window, apply_window
from fft import fft, calculate_magnitude


# KONFIGURASI
SAMPLE_RATE = 22050
FRAME_LENGTH = 2048
N_MEL_FILTERS = 40


# Mengubah frekuensi Hz menjadi skala Mel
def hz_to_mel(frequency):
    return 2595 * math.log10(1 + frequency / 700)


# Mengubah skala Mel menjadi frekuensi Hz
def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


# Membuat Mel Filter Bank
def build_mel_filterbank(sample_rate, n_fft, n_filters):
    min_freq = 0
    max_freq = sample_rate / 2

    # Mengubah batas frekuensi ke skala Mel
    min_mel = hz_to_mel(min_freq)
    max_mel = hz_to_mel(max_freq)

    # Membuat n_filters + 2 titik Mel
    mel_points = []

    for i in range(n_filters + 2):
        mel = min_mel + (
            (max_mel - min_mel) * i / (n_filters + 1)
        )
        mel_points.append(mel)

    # Mengubah titik Mel kembali ke Hz
    hz_points = [mel_to_hz(mel) for mel in mel_points]

    # Mengubah frekuensi menjadi indeks bin FFT
    bin_points = []

    for frequency in hz_points:
        index = int((n_fft + 1) * frequency / sample_rate)
        index = min(index, n_fft // 2)
        bin_points.append(index)

    # Membentuk filter segitiga
    filters = []

    for i in range(n_filters):
        left = bin_points[i]
        center = bin_points[i + 1]
        right = bin_points[i + 2]

        weights = []

        for k in range(n_fft // 2 + 1):
            if left <= k <= center and center > left:
                weight = (k - left) / (center - left)

            elif center < k <= right and right > center:
                weight = (right - k) / (right - center)

            else:
                weight = 0

            weights.append(weight)

        filters.append(weights)

    return filters


# Menghitung energi setiap filter Mel
def apply_mel_filterbank(power_spectrum, filters):
    mel_energies = []

    for filter_weights in filters:
        energy = 0

        for power, weight in zip(power_spectrum, filter_weights):
            energy += power * weight

        mel_energies.append(energy)

    return mel_energies


def main():
    # Mengambil satu file audio untuk pengujian
    dataset_path = Path("dataset/genres_original")
    audio_path = dataset_path / "blues" / "blues.00000.wav"

    # Membaca audio
    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi audio
    normalized = normalize_audio(samples)

    # Segmentasi audio
    segments = segment_audio(normalized)

    # Framing segmen pertama
    frames = framing(segments[0])

    # Windowing frame pertama
    window = hann_window(FRAME_LENGTH)
    windowed_frame = apply_window(frames[0], window)

    # FFT
    fft_result = fft(windowed_frame)
    magnitudes = calculate_magnitude(fft_result)

    # Mengubah magnitudo menjadi power spectrum
    power_spectrum = [value ** 2 for value in magnitudes]

    # Membuat Mel Filter Bank
    filters = build_mel_filterbank(
        SAMPLE_RATE,
        FRAME_LENGTH,
        N_MEL_FILTERS
    )

    # Menghitung energi Mel
    mel_energies = apply_mel_filterbank(
        power_spectrum,
        filters
    )

    # Menampilkan hasil
    print("HASIL MEL FILTER BANK")
    print("------------------------------")
    print("Nama file          :", audio_path.name)
    print("Jumlah frame       :", len(frames))
    print("Jumlah bin FFT     :", len(power_spectrum))
    print("Jumlah filter Mel  :", len(filters))
    print("Jumlah energi Mel  :", len(mel_energies))

    print("\nENERGI SETIAP FILTER MEL")

    for i, energy in enumerate(mel_energies):
        print(f"Filter {i + 1:02d}: {energy:.6f}")


if __name__ == "__main__":
    main()
