
from mfcc_statistics import calculate_mfcc_statistics
from chroma_statistics import extract_chroma_statistics

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window
from mfcc import (
    calculate_mfcc_frame,
    SAMPLE_RATE,
    FRAME_LENGTH,
    N_MEL_FILTERS
)
from mel_filterbank import build_mel_filterbank


def extract_combined_features(segment):
    """
    Menggabungkan fitur MFCC dan Chroma
    dari satu segmen audio.
    """

    # Proses ekstraksi MFCC
    frames = framing(segment)
    window = hann_window(FRAME_LENGTH)

    filters = build_mel_filterbank(
        SAMPLE_RATE,
        FRAME_LENGTH,
        N_MEL_FILTERS
    )

    mfcc_matrix = []

    for frame in frames:
        windowed_frame = [
            sample * weight
            for sample, weight in zip(frame, window)
        ]

        mfcc_features = calculate_mfcc_frame(
            frame,
            window,
            filters
        )

        mfcc_matrix.append(mfcc_features)

    mfcc_means, mfcc_stds, mfcc_vector = (
        calculate_mfcc_statistics(mfcc_matrix)
    )

    # Proses ekstraksi Chroma
    _, chroma_means, chroma_stds, chroma_vector = (
        extract_chroma_statistics(segment)
    )

    # Menggabungkan kedua vektor fitur
    combined_vector = mfcc_vector + chroma_vector

    return mfcc_vector, chroma_vector, combined_vector


def main():
    audio_path = "dataset/genres_original/blues/blues.00000.wav"

    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    normalized = normalize_audio(samples)
    segments = segment_audio(normalized)

    first_segment = segments[0]

    mfcc_vector, chroma_vector, combined_vector = (
        extract_combined_features(first_segment)
    )

    print("HASIL PENGGABUNGAN FITUR")
    print("------------------------------")
    print("Nama file            : blues.00000.wav")
    print("Jumlah fitur MFCC    :", len(mfcc_vector))
    print("Jumlah fitur Chroma  :", len(chroma_vector))
    print("Jumlah fitur gabungan:", len(combined_vector))

    print("\n10 NILAI PERTAMA MFCC")
    for i, value in enumerate(mfcc_vector[:10]):
        print(f"Fitur {i + 1:02d}: {value:.6f}")

    print("\n10 NILAI PERTAMA CHROMA")
    for i, value in enumerate(chroma_vector[:10]):
        print(f"Fitur {i + 1:02d}: {value:.6f}")

    print("\n10 NILAI PERTAMA FITUR GABUNGAN")
    for i, value in enumerate(combined_vector[:10]):
        print(f"Fitur {i + 1:02d}: {value:.6f}")


if __name__ == "__main__":
    main()
