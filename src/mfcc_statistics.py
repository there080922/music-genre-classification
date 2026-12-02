
import math

from mfcc import (
    calculate_mfcc_frame,
    SAMPLE_RATE,
    FRAME_LENGTH,
    N_MEL_FILTERS,
    N_MFCC
)

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window
from mel_filterbank import build_mel_filterbank


# Menghitung mean
def calculate_mean(values):
    return sum(values) / len(values)


# Menghitung standard deviation populasi
def calculate_std(values):
    mean = calculate_mean(values)

    variance = sum(
        (value - mean) ** 2
        for value in values
    ) / len(values)

    return math.sqrt(variance)


# Menghitung statistik dari matriks MFCC
def calculate_mfcc_statistics(mfcc_matrix):

    n_coefficients = len(mfcc_matrix[0])

    mean_features = []
    std_features = []

    for j in range(n_coefficients):

        # Mengambil nilai koefisien ke-j
        values = [
            frame[j]
            for frame in mfcc_matrix
        ]

        mean_value = calculate_mean(values)
        std_value = calculate_std(values)

        mean_features.append(mean_value)
        std_features.append(std_value)

    # Menggabungkan mean dan standard deviation
    feature_vector = mean_features + std_features

    return mean_features, std_features, feature_vector


def main():

    # Membaca audio
    audio_path = "dataset/genres_original/blues/blues.00000.wav"

    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi dan segmentasi
    normalized = normalize_audio(samples)
    segments = segment_audio(normalized)

    # Menggunakan segmen pertama
    frames = framing(segments[0])

    # Membuat window dan Mel Filter Bank
    window = hann_window(FRAME_LENGTH)

    filters = build_mel_filterbank(
        SAMPLE_RATE,
        FRAME_LENGTH,
        N_MEL_FILTERS
    )

    # Menghitung MFCC untuk seluruh frame
    mfcc_matrix = []

    for frame in frames:
        mfcc_features = calculate_mfcc_frame(
            frame,
            window,
            filters
        )

        mfcc_matrix.append(mfcc_features)

    # Menghitung statistik MFCC
    mean_features, std_features, feature_vector = (
        calculate_mfcc_statistics(mfcc_matrix)
    )

    # Menampilkan hasil
    print("HASIL STATISTIK MFCC")
    print("------------------------------")
    print("Jumlah frame       :", len(mfcc_matrix))
    print("MFCC per frame     :", len(mfcc_matrix[0]))
    print("Jumlah Mean        :", len(mean_features))
    print("Jumlah Std         :", len(std_features))
    print("Total fitur        :", len(feature_vector))

    print("\nNILAI MEAN MFCC")

    for i, value in enumerate(mean_features):
        print(f"Mean MFCC {i + 1:02d}: {value:.6f}")

    print("\nNILAI STANDARD DEVIATION MFCC")

    for i, value in enumerate(std_features):
        print(f"Std MFCC {i + 1:02d}: {value:.6f}")

    print("\nCONTOH VEKTOR FITUR")
    print(feature_vector)


if __name__ == "__main__":
    main()
